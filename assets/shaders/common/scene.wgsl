// Shared voxel scene traversal.
//
// This module owns the `scene_words` binding and everything that decodes it,
// so every pass that needs to query or trace the world includes it instead of
// carrying its own copy. It is a direct transliteration of `SceneView` in
// `render/src/scene.rs`; that type is exercised against `S64::query` for every
// voxel of a chunk, so the tests there are what keep this file honest. Change
// one, change both.
//
// Buffer layout (u32 words):
//   0            chunk_count
//   1            hash_capacity (power of two, 0 when the scene is empty)
//   2            hash_base
//   3            payload_base
//   hash table   hash_capacity * 4: [coord.x, coord.y, coord.z, offset + 1]
//   payload      S64 words, low half then high half
//
// WGSL has no 64-bit integers, so S64 words are carried as a vec2<u32> of
// (low, high) halves and the bit arithmetic is split by hand.

@group(0) @binding(1) var<storage, read> scene_words: array<u32>;

const SCENE_ROOT_CHILD_AXIS: i32 = 16;
const SCENE_LEAF_AXIS: i32 = 4;
const SCENE_CHUNK_AXIS: i32 = 32;
const SCENE_NO_CHUNK: u32 = 0xFFFFFFFFu;
const SCENE_UNIFORM_LEAF_FLAG_HI: u32 = 0x80000000u;

const SCENE_HASH_X: u32 = 0x9E3779B1u;
const SCENE_HASH_Y: u32 = 0x85EBCA6Bu;
const SCENE_HASH_Z: u32 = 0xC2B2AE35u;

/// Maximum traversal steps. Because empty space is skipped a whole chunk,
/// root child, or leaf at a time, this bounds a far longer ray than the same
/// number of single-voxel steps would.
const SCENE_MAX_STEPS: u32 = 192u;

fn scene_chunk_count() -> u32 {
    return scene_words[0];
}

fn scene_is_empty() -> bool {
    return scene_words[0] == 0u;
}

fn scene_hash_capacity() -> u32 {
    return scene_words[1];
}

fn scene_hash_base() -> u32 {
    return scene_words[2];
}

fn scene_payload_base() -> u32 {
    return scene_words[3];
}

/// One S64 word as (low, high). Must match `SceneView::s64_word`.
fn s64_word(index: u32) -> vec2<u32> {
    let base = scene_payload_base() + index * 2u;
    return vec2<u32>(scene_words[base], scene_words[base + 1u]);
}

/// Chunk coordinate hash. Must match `chunk_hash` in `render/src/scene.rs`.
fn chunk_hash(coord: vec3<i32>) -> u32 {
    let x = u32(coord.x) * SCENE_HASH_X;
    let y = u32(coord.y) * SCENE_HASH_Y;
    let z = u32(coord.z) * SCENE_HASH_Z;
    var mixed = x ^ y ^ z;
    mixed = mixed ^ (mixed >> 15u);
    return (mixed * 0x2545F491u) ^ (mixed >> 13u);
}

/// Payload word offset for a chunk, or SCENE_NO_CHUNK when it is not resident.
/// Open-addressed with linear probing; the table is sized at twice the chunk
/// count so a miss terminates on the first empty slot in practice.
fn chunk_payload_offset(coord: vec3<i32>) -> u32 {
    let capacity = scene_hash_capacity();
    if (capacity == 0u) {
        return SCENE_NO_CHUNK;
    }
    let mask = capacity - 1u;
    var index = chunk_hash(coord) & mask;
    for (var probe = 0u; probe < capacity; probe += 1u) {
        let slot = scene_hash_base() + index * 4u;
        let biased = scene_words[slot + 3u];
        if (biased == 0u) {
            return SCENE_NO_CHUNK;
        }
        if (i32(scene_words[slot]) == coord.x
            && i32(scene_words[slot + 1u]) == coord.y
            && i32(scene_words[slot + 2u]) == coord.z)
        {
            return biased - 1u;
        }
        index = (index + 1u) & mask;
    }
    return SCENE_NO_CHUNK;
}

/// Population count of a 64-bit mask below `bit`, as (low, high) halves.
/// `1u << 32u` is undefined in WGSL, so the two halves are handled apart.
fn rank64(mask: vec2<u32>, bit: i32) -> u32 {
    if (bit == 0) {
        return 0u;
    }
    if (bit < 32) {
        let prefix = (1u << u32(bit)) - 1u;
        return countOneBits(mask.x & prefix);
    }
    if (bit == 32) {
        return countOneBits(mask.x);
    }
    let prefix = (1u << u32(bit - 32)) - 1u;
    return countOneBits(mask.x) + countOneBits(mask.y & prefix);
}

fn test_bit64(mask: vec2<u32>, bit: i32) -> bool {
    if (bit < 32) {
        return (mask.x & (1u << u32(bit))) != 0u;
    }
    return (mask.y & (1u << u32(bit - 32))) != 0u;
}

/// Floor division by a power of two, valid for negative inputs.
fn floor_div_pow2(value: i32, divisor: i32) -> i32 {
    return value >> u32(firstTrailingBit(u32(divisor)));
}

fn scene_chunk_of(world: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(
        floor_div_pow2(world.x, SCENE_CHUNK_AXIS),
        floor_div_pow2(world.y, SCENE_CHUNK_AXIS),
        floor_div_pow2(world.z, SCENE_CHUNK_AXIS),
    );
}

/// A voxel sample: the material (0 = empty) plus the edge length of the empty
/// aligned cube the position sits in, so the caller can skip it in one step.
struct SceneSample {
    material: u32,
    skip: i32,
}

/// The chunk a ray last resolved.
///
/// Traversal used to hash the chunk coordinate and walk an open-addressed
/// probe on every single step, then re-read the chunk header, even though a
/// ray crosses far more steps than chunks and the answer cannot change until
/// it leaves the chunk. This is the inner loop of every pass in the graph.
struct ChunkCache {
    coord: vec3<i32>,
    offset: u32,
    /// Zero until the first lookup. `coord` alone cannot mean "nothing cached",
    /// because every coordinate is a legitimate chunk.
    primed: u32,
}

fn empty_chunk_cache() -> ChunkCache {
    return ChunkCache(vec3<i32>(0, 0, 0), SCENE_NO_CHUNK, 0u);
}

/// Payload offset for the chunk containing `world`, reusing `cache` while the
/// position stays inside the chunk the last lookup resolved.
fn cached_payload_offset(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> u32 {
    let coord = scene_chunk_of(world);
    if ((*cache).primed == 0u || any(coord != (*cache).coord)) {
        (*cache).coord = coord;
        (*cache).offset = chunk_payload_offset(coord);
        (*cache).primed = 1u;
    }
    return (*cache).offset;
}

/// Decode one voxel of a resident chunk. `local` is the position inside it.
fn sample_chunk(offset: u32, local: vec3<i32>) -> SceneSample {
    let header = s64_word(offset);
    let root_mask = header.x & 0xFFu;
    // branch_count occupies bits 8..31, i.e. the whole top of the low half.
    let branch_count = header.x >> 8u;
    let leaf_count = header.y & 0x00FFFFFFu;

    let root_index = (local.x / SCENE_ROOT_CHILD_AXIS)
        + (local.y / SCENE_ROOT_CHILD_AXIS) * 2
        + (local.z / SCENE_ROOT_CHILD_AXIS) * 4;
    if ((root_mask & (1u << u32(root_index))) == 0u) {
        return SceneSample(0u, SCENE_ROOT_CHILD_AXIS);
    }
    var root_prefix = 0u;
    if (root_index > 0) {
        root_prefix = (1u << u32(root_index)) - 1u;
    }
    let branch_rank = countOneBits(root_mask & root_prefix);

    let branch_word = offset + 1u + branch_rank * 2u;
    let branch_mask = s64_word(branch_word);
    let leaf_base = s64_word(branch_word + 1u).x;

    let leaf_index = ((local.x % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS)
        + ((local.y % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS) * 4
        + ((local.z % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS) * 16;
    if (!test_bit64(branch_mask, leaf_index)) {
        return SceneSample(0u, SCENE_LEAF_AXIS);
    }
    let leaf_rank = rank64(branch_mask, leaf_index);

    let leaves_start = offset + 1u + branch_count * 2u;
    let descriptor = s64_word(leaves_start + leaf_base + leaf_rank);
    if ((descriptor.y & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
        return SceneSample(descriptor.x & 0xFFFFu, 1);
    }

    let payload_start = leaves_start + leaf_count;
    let voxel_index = (local.x % SCENE_LEAF_AXIS)
        + (local.y % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS
        + (local.z % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS * SCENE_LEAF_AXIS;
    let word = s64_word(payload_start + descriptor.x + u32(voxel_index / 4));
    let shift = u32((voxel_index % 4) * 16);
    let material = (word.x >> shift) & 0xFFFFu;
    if (material == 0u) {
        // Mixed leaves store their empty voxels too.
        return SceneSample(0u, 1);
    }
    return SceneSample(material, 1);
}

/// Sample the scene at a world voxel, reusing `cache`. Mirrors
/// `SceneView::sample`.
fn sample_scene_cached(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> SceneSample {
    if (scene_is_empty()) {
        return SceneSample(0u, SCENE_CHUNK_AXIS);
    }
    let offset = cached_payload_offset(world, cache);
    if (offset == SCENE_NO_CHUNK) {
        return SceneSample(0u, SCENE_CHUNK_AXIS);
    }
    // Chunks are 32 wide, so masking the low five bits is the floor remainder
    // even for negative world coordinates.
    return sample_chunk(offset, world & vec3<i32>(SCENE_CHUNK_AXIS - 1));
}

/// Single sample, for callers with no ray to amortise a cache over.
fn sample_scene(world: vec3<i32>) -> SceneSample {
    var cache = empty_chunk_cache();
    return sample_scene_cached(world, &cache);
}

fn voxel_occupied(world: vec3<i32>) -> bool {
    return sample_scene(world).material != 0u;
}

struct RayHit {
    hit: bool,
    voxel: vec3<i32>,
    normal: vec3<i32>,
    distance: f32,
    material: u32,
}

fn scene_ray_miss() -> RayHit {
    return RayHit(false, vec3<i32>(0, 0, 0), vec3<i32>(0, 0, 0), 0.0, 0u);
}

fn axis_sign(component: f32) -> i32 {
    if (component > 0.0) { return 1; }
    if (component < 0.0) { return -1; }
    return 0;
}

/// Hierarchical ray march.
///
/// Each step samples the scene once and then advances to the far face of the
/// empty aligned cube that sample reported — a whole absent chunk (32), an
/// empty root child (16), or an empty leaf (4) — instead of stepping one voxel
/// at a time through air. Every level of the S64 hierarchy is aligned to its
/// own size in world space, so the containing cube is a bit mask away.
fn trace_scene(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    var t = 0.0;
    var normal = vec3<i32>(0, 0, 0);
    // One chunk lookup per chunk crossed, rather than one per step. Every step
    // used to hash the chunk coordinate and walk an open-addressed probe before
    // it could read a single voxel, and a ray crosses far more steps than
    // chunks — this is the inner loop of every pass in the graph.
    var cache = empty_chunk_cache();

    for (var i = 0u; i < SCENE_MAX_STEPS; i += 1u) {
        // Sample just inside the cell the ray is entering.
        let probe = origin + dir * (t + 1e-3);
        let voxel = vec3<i32>(floor(probe));
        let sample = sample_scene_cached(voxel, &cache);
        if (sample.material != 0u) {
            return RayHit(true, voxel, normal, t, sample.material);
        }

        // Aligned min corner of the empty cube. `skip` is always a power of
        // two, so masking off the low bits floors correctly for negatives.
        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);

        // Distance along the ray to each exit plane of that cube.
        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(f32(cell.x), f32(cell.x + sample.skip), dir.x > 0.0);
            t_axis.x = (bound - origin.x) / dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(f32(cell.y), f32(cell.y + sample.skip), dir.y > 0.0);
            t_axis.y = (bound - origin.y) / dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(f32(cell.z), f32(cell.z + sample.skip), dir.z > 0.0);
            t_axis.z = (bound - origin.z) / dir.z;
        }

        var t_next = 0.0;
        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            normal = vec3<i32>(-step_sign.x, 0, 0);
            t_next = t_axis.x;
        } else if (t_axis.y <= t_axis.z) {
            normal = vec3<i32>(0, -step_sign.y, 0);
            t_next = t_axis.y;
        } else {
            normal = vec3<i32>(0, 0, -step_sign.z);
            t_next = t_axis.z;
        }

        // Guarantee forward progress even if the probe landed exactly on a
        // boundary, so a degenerate ray burns steps rather than looping.
        t = max(t_next, t + 1e-4);
        if (t > max_distance) {
            break;
        }
    }

    return scene_ray_miss();
}

fn face_id(normal: vec3<i32>) -> u32 {
    if (normal.x > 0) { return 0u; }
    if (normal.x < 0) { return 1u; }
    if (normal.y > 0) { return 2u; }
    if (normal.y < 0) { return 3u; }
    if (normal.z > 0) { return 4u; }
    return 5u;
}
