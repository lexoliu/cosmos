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
//   1            hash_capacity (power of two, possibly retained when empty)
//   2            hash_base (independent of the payload position)
//   3            payload_base
//   4..10        resident voxel bounds (min inclusive, max exclusive)
//   10..12       empty chunk layers at the low and high faces
//   12..         camera index (compact branches or a 4³ chunk window)
//   hash table   hash_capacity * 4: [coord.x, coord.y, coord.z, offset + 1]
//   payload      S64 words, low half then high half
//
// S64 header word (vec2<u32>):
//   x[0..8]      root_mask (8 bits, one per 16^3 octant)
//   x[8..12]     branch_count (0..=8)
//   x[12..24]    leaf_count (0..=512)
//   x[24..26]    stored_lod (0 = L2, 1 = L1, 2 = L0)
//   y[0..16]     chunk dominant MaterialId
//
// WGSL has no 64-bit integers, so S64 words are carried as a vec2<u32> of
// (low, high) halves and the bit arithmetic is split by hand.

@group(0) @binding(1) var<storage, read> scene_words: array<vec2<u32>>;

/// GPU-aligned dynamic VoxelBody instance descriptor (192 bytes).
/// Mirrors `DynamicBodyGpu` in `render/src/dynamic_bodies.rs`.
struct DynamicBodyGpu {
    pos_rel_radius: vec4<f32>,
    rotation: vec4<f32>,
    inv_rotation: vec4<f32>,
    prev_pos_rel_pad: vec4<f32>,
    prev_rotation: vec4<f32>,
    world_aabb_min: vec4<f32>,
    world_aabb_max: vec4<f32>,
    local_aabb_min: vec4<f32>,
    local_aabb_max: vec4<f32>,
    chunk_min_id: vec4<i32>,
    grid_dims_flags: vec4<u32>,
    payload_meta: vec4<u32>,
}

/// GPU-aligned flat BVH node over active dynamic bodies (48 bytes).
/// Mirrors `DynamicBvhNodeGpu` in `render/src/dynamic_bodies.rs`.
struct DynamicBvhNodeGpu {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    node_info: vec4<u32>,
}

@group(0) @binding(16) var<storage, read> dynamic_bodies: array<DynamicBodyGpu>;
@group(0) @binding(17) var<storage, read> dynamic_bvh_nodes: array<DynamicBvhNodeGpu>;
@group(0) @binding(18) var<storage, read> dynamic_s64_words: array<u32>;

// A complete directory removes the tree walk. Only the subset without
// partial liquid, grass, porous foliage or detached terrain can also
// omit intersections inside a voxel.
override COMPACT_INDEX: bool = false;
override WHOLE_VOXELS: bool = false;

const SCENE_NO_BODY: u32 = 0xFFFFFFFFu;
const DYNAMIC_BODY_FLAG_ACTIVE: u32 = 1u;
const DYNAMIC_BODY_FLAG_CAST_SHADOWS: u32 = 2u;
const DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS: u32 = 4u;
const DYNAMIC_BODY_FLAG_MULTI_CHUNK: u32 = 8u;

const BVH_NODE_LEAF: u32 = 2u;

const DYN_MAX_STEPS: u32 = 256u;

const SCENE_ROOT_CHILD_AXIS: i32 = 16;
const SCENE_LEAF_AXIS: i32 = 4;
const SCENE_CHUNK_AXIS: i32 = 32;
const SCENE_NO_CHUNK: u32 = 0xFFFFFFFFu;
const SCENE_UNIFORM_LEAF_FLAG_HI: u32 = 0x80000000u;

const SCENE_LOD_L2: u32 = 0u;
const SCENE_LOD_L1: u32 = 1u;
const SCENE_LOD_L0: u32 = 2u;
const SCENE_L2_MAX_DISTANCE: f32 = 256.0;
const SCENE_L1_MAX_DISTANCE: f32 = 1024.0;

const SCENE_HASH_X: u32 = 0x9E3779B1u;
const SCENE_HASH_Y: u32 = 0x85EBCA6Bu;
const SCENE_HASH_Z: u32 = 0xC2B2AE35u;

/// Maximum traversal steps. Empty chunks skip 32 m and L0/L1 cells skip 16 m /
/// 4 m, so 512 steps comfortably traverse a 4 km diagonal horizon.
const SCENE_MAX_STEPS: u32 = 512u;

fn scene_chunk_count() -> u32 {
    return scene_words[0].x;
}

fn scene_is_empty() -> bool {
    return scene_words[0].x == 0u;
}

fn scene_hash_capacity() -> u32 {
    return scene_words[0].y;
}

fn scene_hash_base() -> u32 {
    return scene_words[1].x >> 1u;
}

fn scene_payload_base() -> u32 {
    return scene_words[1].y >> 1u;
}

fn scene_aabb_min_i() -> vec3<i32> {
    return vec3<i32>(i32(scene_words[2].x), i32(scene_words[2].y), i32(scene_words[3].x));
}

fn scene_aabb_max_i() -> vec3<i32> {
    return vec3<i32>(i32(scene_words[3].y), i32(scene_words[4].x), i32(scene_words[4].y));
}

// Ten bits per axis of padding outside all occupied chunks.
fn air_layers(packed: u32) -> vec3<i32> {
    return vec3<i32>((vec3<u32>(packed) >> vec3<u32>(0u, 10u, 20u)) & vec3<u32>(1023u)) * SCENE_CHUNK_AXIS;
}

fn occupied_min() -> vec3<i32> {
    return scene_aabb_min_i() + air_layers(scene_words[5].x);
}

fn occupied_max() -> vec3<i32> {
    return scene_aabb_max_i() - air_layers(scene_words[5].y);
}

// Test this plane only at a cell boundary. Clipping an occupied
// interval to a rounded exit distance would change its optical depth.
// An L0 lookup may expand an occupied leaf to its 16 m parent.
fn sky_exit(origin: vec3<f32>, dir: vec3<f32>, end: f32) -> f32 {
    let n = params.sky_plane.xyz;
    let rate = dot(n, dir);
    if (rate <= 1e-4) {
        return end;
    }
    let cell = vec3<i32>(floor(origin));
    let delta = vec3<f32>(cell - scene_camera_voxel()) + fract(origin);
    let reach = f32(SCENE_ROOT_CHILD_AXIS - SCENE_LEAF_AXIS) * dot(abs(n), vec3<f32>(1.0));
    let top = params.sky_plane.w + select(0.0, reach, end > SCENE_L1_MAX_DISTANCE);
    // Include the roundoff of both projections and the parametric
    // boundary crossing, even for an almost parallel ray.
    let margin = 16.0 * 1.1920929e-7 * (1.0 + dot(abs(delta), abs(n)) + end + abs(top));
    return min(end, (top + margin - dot(n, delta)) / rate);
}

/// Four 16-bit material slots fit in a single aligned S64 word.
fn scene_lane(base: u32, lane: u32) -> u32 {
    return extract_u16_lane(scene_words[base + (lane >> 2u)], lane & 3u);
}

/// Extract one 16-bit lane (0..4) from a 64-bit word carried as (low, high).
fn extract_u16_lane(word: vec2<u32>, lane: u32) -> u32 {
    let half_word = select(word.x, word.y, lane >= 2u);
    return (half_word >> ((lane & 1u) * 16u)) & 0xFFFFu;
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
    if (capacity == 0u || scene_is_empty()) {
        return SCENE_NO_CHUNK;
    }
    let mask = capacity - 1u;
    var index = chunk_hash(coord) & mask;
    for (var probe = 0u; probe < capacity; probe += 1u) {
        let slot = scene_hash_base() + index * 2u;
        // One aligned hash bucket. Read the three coordinates together so
        // the comparisons do not serialize the component loads.
        let a = scene_words[slot];
        let b = scene_words[slot + 1u];
        let key = vec3<i32>(vec3<u32>(a, b.x));
        let biased = b.y;
        if (biased == 0u || all(key == coord)) {
            // Empty slots have zero bias. Subtracting one maps them to SCENE_NO_CHUNK.
            return biased - 1u;
        }
        index = (index + 1u) & mask;
    }
    return SCENE_NO_CHUNK;
}

/// Count set bits below the selected lane without shifting by a word width.
fn rank64(mask: vec2<u32>, bit: i32) -> u32 {
    let hi = bit >= 32;
    let prefix = (1u << (u32(bit) & 31u)) - 1u;
    return countOneBits(select(mask.x, mask.y, hi) & prefix)
        + select(0u, countOneBits(mask.x), hi);
}

fn test_bit64(mask: vec2<u32>, bit: i32) -> bool {
    let half_mask = select(mask.x, mask.y, bit >= 32);
    return (half_mask & (1u << (u32(bit) & 31u))) != 0u;
}

fn scene_chunk_of(world: vec3<i32>) -> vec3<i32> {
    // Arithmetic right shift by 5 is exact floor division by SCENE_CHUNK_AXIS (32) for signed i32.
    return world >> vec3<u32>(5u, 5u, 5u);
}

/// Distance-driven minimum S64 LOD band (spec 05).
fn lod_for_distance(distance: f32) -> u32 {
    if (distance <= SCENE_L2_MAX_DISTANCE) {
        return SCENE_LOD_L2;
    }
    if (distance <= SCENE_L1_MAX_DISTANCE) {
        return SCENE_LOD_L1;
    }
    return SCENE_LOD_L0;
}

/// A voxel sample: the material (0 = empty) plus the edge length of the empty
/// aligned cube the position sits in, so the caller can skip it in one step.
struct SceneSample {
    material: u32,
    skip: i32,
    // Occupied height in the local vertical. Only partial liquids truncate a cell.
    fill: f32,
    // Mixed leaves can also carry a mask of uniform 4×4×1 layers.
    layers: u32,
}

// Diffuse rays often take several steps in a mixed 4×4×4 leaf. Keep
// its payload address and uniform-octant mask in those kernels only.
// Long refractive paths need the registers for their interface state.
override CACHE_MIXED_LEAVES: bool = false;

/// Cache the absolute S64 word address of the chunk for the march.
struct ChunkCache {
    coord: vec3<i32>,
    address: u32,
    leaf_key: u32,
    payload: u32,
    uniform_bits: u32,
}

fn empty_chunk_cache() -> ChunkCache {
    // A signed voxel coordinate shifted right by five can never reach i32::MAX.
    return ChunkCache(vec3<i32>(0x7FFFFFFF), SCENE_NO_CHUNK, SCENE_NO_CHUNK, 0u, 0u);
}

fn cached_chunk_address(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> u32 {
    let coord = scene_chunk_of(world);
    if (any(coord != (*cache).coord)) {
        (*cache).coord = coord;
        if (CACHE_MIXED_LEAVES) {
            (*cache).leaf_key = SCENE_NO_CHUNK;
        }
        let offset = chunk_payload_offset(coord);
        let address = scene_payload_base() + offset;
        (*cache).address = select(address, SCENE_NO_CHUNK, offset == SCENE_NO_CHUNK);
    }
    return (*cache).address;
}

fn sample_mixed_leaf(payload: u32, uniform_bits: u32, local: vec3<i32>) -> SceneSample {
    let lx = u32(local.x);
    let ly = u32(local.y);
    let lz = u32(local.z);
    let voxel_index = (lx & 3u) | ((ly & 3u) << 2u) | ((lz & 3u) << 4u);
    let material = scene_lane(payload, voxel_index);
    // The upper half of the descriptor records x,y,z uniform octants.
    let octant = ((lx >> 1u) & 1u) | (ly & 2u) | ((lz & 2u) << 1u);
    let uniform_block = (uniform_bits & (0x10000u << octant)) != 0u;
    return SceneSample(material, select(1, 2, uniform_block), 1.0, uniform_bits >> 24u);
}

/// Decode at max(stored_lod, min_lod) for a voxel local to this chunk.
fn sample_chunk_lod(address: u32, local: vec3<i32>, min_lod: u32,
                    cache: ptr<function, ChunkCache>) -> SceneSample {
    // A chunk has eight leaves per axis. The key is invalidated on a
    // chunk crossing and may never override a coarser requested LOD.
    let key = dot(vec3<u32>(local) >> vec3<u32>(2u), vec3<u32>(1u, 8u, 64u));
    if (CACHE_MIXED_LEAVES && min_lod == SCENE_LOD_L2 && (*cache).leaf_key == key) {
        return sample_mixed_leaf((*cache).payload, (*cache).uniform_bits, local);
    }
    let hx = scene_words[address].x;
    let root_mask = hx & 0xFFu;
    if (root_mask == 0u) {
        return SceneSample(0u, SCENE_CHUNK_AXIS, 1.0, 0u);
    }
    let branch_count = (hx >> 8u) & 0xFu;
    let leaf_count = (hx >> 12u) & 0xFFFu;
    let stored_lod = (hx >> 24u) & 0x3u;
    let effective_lod = max(stored_lod, min_lod);

    let lx = u32(local.x);
    let ly = u32(local.y);
    let lz = u32(local.z);
    let root_index = (lx >> 4u) | ((ly >> 4u) << 1u) | ((lz >> 4u) << 2u);
    if ((root_mask & (1u << root_index)) == 0u) {
        return SceneSample(0u, SCENE_ROOT_CHILD_AXIS, 1.0, 0u);
    }

    // Each branch holds two S64 words after the one-word header.
    // The child mask comes first, then the leaf base and dominant material.
    let root_prefix = (1u << root_index) - 1u;
    let branch_rank = countOneBits(root_mask & root_prefix);
    let branch_addr = address + 1u + 2u * branch_rank;
    if (effective_lod >= SCENE_LOD_L0) {
        var mat = 0u;
        if (stored_lod == SCENE_LOD_L0) {
            mat = scene_lane(address + 1u, root_index);
        } else {
            mat = scene_words[branch_addr + 1u].y & 0xFFFFu;
        }
        return SceneSample(mat, select(1, SCENE_ROOT_CHILD_AXIS, mat == 0u), 1.0, 0u);
    }

    // The whole branch is resident. Fetch its base alongside both mask halves.
    let branch_mask = scene_words[branch_addr];
    let leaf_base = scene_words[branch_addr + 1u].x;

    let leaf_index = i32(((lx & 15u) >> 2u) | (((ly & 15u) >> 2u) << 2u) | (((lz & 15u) >> 2u) << 4u));
    if (!test_bit64(branch_mask, leaf_index)) {
        // A 2x2x2 block of leaves fits in one 32-bit half of the mask.
        // Its offsets are 0,1,4,5,16,17,20,21. The high bits of X and
        // Y select the block and the high bit of Z selects the word.
        let bits = select(branch_mask.x, branch_mask.y, leaf_index >= 32);
        let block = 0x00330033u << (u32(leaf_index) & 10u);
        let span = select(SCENE_LEAF_AXIS, SCENE_LEAF_AXIS * 2, (bits & block) == 0u);
        return SceneSample(0u, span, 1.0, 0u);
    }
    let leaf = leaf_base + rank64(branch_mask, leaf_index);
    let leaves_start = address + 1u + 2u * branch_count;
    let desc_addr = leaves_start + leaf;
    if (effective_lod == SCENE_LOD_L1) {
        var mat = 0u;
        if (stored_lod == SCENE_LOD_L1) {
            mat = scene_lane(leaves_start, leaf);
        } else {
            mat = scene_words[desc_addr].y & 0xFFFFu;
        }
        return SceneSample(mat, select(1, SCENE_LEAF_AXIS, mat == 0u), 1.0, 0u);
    }

    let desc_hi = scene_words[desc_addr].y;
    let desc_lo = scene_words[desc_addr].x;
    if ((desc_hi & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
        let mat = desc_lo & 0xFFFFu;
        return SceneSample(mat, SCENE_LEAF_AXIS, 1.0, 0u);
    }

    let payload = leaves_start + leaf_count + desc_lo;
    if (CACHE_MIXED_LEAVES) {
        (*cache).leaf_key = key;
        (*cache).payload = payload;
        (*cache).uniform_bits = desc_hi;
    }
    return sample_mixed_leaf(payload, desc_hi, local);
}

// The first two pages are common to every box. Page 0 is an absent
// chunk and page 1 an absent branch in an occupied chunk. The dense
// table of branch headers starts immediately after these pages.
fn sample_compact(world: vec3<i32>, min_lod: u32) -> SceneSample {
    let start = scene_aabb_min_i();
    let extent = vec3<u32>(scene_aabb_max_i() - start);
    let pos = vec3<u32>(world - start);
    if (any(pos >= extent)) {
        return SceneSample(0u, SCENE_CHUNK_AXIS, 1.0, 0u);
    }
    let size = extent >> vec3<u32>(5u);
    let chunk = dot(pos >> vec3<u32>(5u), vec3<u32>(1u, size.x, size.x * size.y));
    let cell = vec3<u32>(world);
    let root = dot((cell >> vec3<u32>(4u)) & vec3<u32>(1u), vec3<u32>(1u, 2u, 4u));
    let base = 6u; // 12 u32 header words, addressed in pairs
    let branch = scene_words[base + 2u * 32u + chunk * 8u + root];
    let page = branch.x & 0xffffu;
    if (min_lod == SCENE_LOD_L0) {
        let mat = branch.x >> 16u;
        let span = select(SCENE_ROOT_CHILD_AXIS, SCENE_CHUNK_AXIS, page == 0u);
        return SceneSample(mat, select(1, span, mat == 0u), 1.0, 0u);
    }
    let index = dot((cell >> vec3<u32>(2u)) & vec3<u32>(3u), vec3<u32>(1u, 4u, 16u));
    let pair = scene_words[base + 32u * page + (index >> 1u)];
    let entry = select(pair.x, pair.y, (index & 1u) != 0u);
    let constant = (entry & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u;
    let span = i32((entry >> 16u) & 63u);
    let mat = entry & 0x7ffu;
    let coarse = min_lod == SCENE_LOD_L1;
    // Mixed leaves carry the dominant id, a six-bit relative payload
    // and both S64 masks. Uniform lanes read a safe, unused header word
    // to keep neighbouring rays on the same instruction stream.
    let payload = branch.y + (((entry >> 11u) & 63u) << 4u);
    let sample = sample_mixed_leaf(select(payload, 0u, constant), entry >> 1u, world);
    let coarse_skip = select(1, SCENE_LEAF_AXIS, mat == 0u);
    return SceneSample(
        select(select(sample.material, mat, coarse), entry & 0xffffu, constant),
        select(select(sample.skip, coarse_skip, coarse), span, constant),
        1.0, select(sample.layers, 0u, constant || coarse),
    );
}

fn sample_terrain(
    world: vec3<i32>,
    cache: ptr<function, ChunkCache>,
    min_lod: u32,
) -> SceneSample {
    if (COMPACT_INDEX || (params.scene_flags & SCENE_COMPACT) != 0u) {
        return sample_compact(world, min_lod);
    }
    let local = world & vec3<i32>(SCENE_CHUNK_AXIS - 1);
    // The 4³ window is centred on the closest chunk boundary. Divide
    // before adding the half-chunk bias to keep the high coordinates exact.
    let first = ((scene_camera_voxel() >> vec3<u32>(4u)) - 3i) >> vec3<u32>(1u);
    let chunk = scene_chunk_of(world);
    if ((params.scene_flags & SCENE_NEAR_FIELD) != 0u && min_lod != SCENE_LOD_L0
        && all(vec3<u32>(chunk - first) < vec3<u32>(4u))) {
        let page = dot(vec3<u32>(chunk) & vec3<u32>(3u), vec3<u32>(1u, 4u, 16u));
        let key = dot(vec3<u32>(local) >> vec3<u32>(2u), vec3<u32>(1u, 8u, 64u));
        let leaf = scene_words[6u + 512u * page + key];
        if ((leaf.y & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
            let span = i32(leaf.y & ~SCENE_UNIFORM_LEAF_FLAG_HI);
            return SceneSample(leaf.x, span, 1.0, 0u);
        }
        if (min_lod == SCENE_LOD_L1) {
            // The mixed descriptor already contains the dominant material.
            let mat = leaf.y & 0xFFFFu;
            return SceneSample(mat, select(1, SCENE_LEAF_AXIS, mat == 0u), 1.0, 0u);
        }
        return sample_mixed_leaf(leaf.x, leaf.y, local);
    }
    let address = cached_chunk_address(world, cache);
    if (address == SCENE_NO_CHUNK) {
        return SceneSample(0u, SCENE_CHUNK_AXIS, 1.0, 0u);
    }
    return sample_chunk_lod(address, local, min_lod, cache);
}

// A constant palette entry describes a continuous volume unless it
// encodes a partial liquid. Every such cell has its own free surface.
fn sample_volume(
    world: vec3<i32>,
    cache: ptr<function, ChunkCache>,
    min_lod: u32,
) -> SceneSample {
    let sample = sample_terrain(world, cache, min_lod);
    if (!WHOLE_VOXELS && sample.material >= params.first_liquid_layer) {
        // Render-only liquid entries store the optical material and negative
        // occupied height. Game probes always return the original species.
        let layer = material_of(sample.material).subsurface_color_pad;
        if (layer.w < 0.0) {
            return SceneSample(u32(layer.x), 1, -layer.w, 0u);
        }
    }
    return sample;
}

// Solid surfaces can carry voxel-local detail even in a uniform leaf.
fn sample_scene_cached_lod(world: vec3<i32>, cache: ptr<function, ChunkCache>, min_lod: u32) -> SceneSample {
    var sample = sample_volume(world, cache, min_lod);
    if (sample.material != 0u && (sample.material != params.water_material_id || min_lod != SCENE_LOD_L2)) {
        sample.skip = 1;
    }
    return sample;
}

/// Sample the scene at a world voxel, reusing `cache`. Mirrors `SceneView::sample`.
fn sample_scene_cached(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> SceneSample {
    return sample_scene_cached_lod(world, cache, SCENE_LOD_L2);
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
    local_normal: vec3<i32>,
    normal: vec3<f32>,
    distance: f32,
    material: u32,
    body_index: u32,
}

fn scene_ray_miss() -> RayHit {
    return RayHit(
        false,
        vec3<i32>(0, 0, 0),
        vec3<i32>(0, 0, 0),
        vec3<f32>(0.0, 0.0, 0.0),
        0.0,
        0u,
        SCENE_NO_BODY,
    );
}

fn axis_sign(component: f32) -> i32 {
    if (component > 0.0) { return 1; }
    if (component < 0.0) { return -1; }
    return 0;
}

fn scene_camera_origin() -> vec3<f32> {
    return vec3<f32>(
        f32(params.camera_x) + params.camera_frac_x,
        f32(params.camera_y) + params.camera_frac_y,
        f32(params.camera_z) + params.camera_frac_z,
    );
}

/// Rotate a 3D vector by unit quaternion `(x, y, z, w)`.
/// Mirrors `quat_rotate` in `render/src/dynamic_bodies.rs`.
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

/// Previous-frame camera-relative world position of a surface point on
/// `dynamic_bodies[body_index]`, for body-relative motion vectors.
fn dynamic_body_prev_pos_rel(body_index: u32, curr_point_rel: vec3<f32>) -> vec3<f32> {
    let body = dynamic_bodies[body_index];
    let local = quat_rotate(body.inv_rotation, curr_point_rel - body.pos_rel_radius.xyz);
    return body.prev_pos_rel_pad.xyz + quat_rotate(body.prev_rotation, local);
}

/// Exact world-space displacement (`curr - prev`, metres) of a surface point on
/// `dynamic_bodies[body_index]` between the previous frame and current frame.
fn dynamic_body_world_displacement(body_index: u32, curr_point_rel: vec3<f32>) -> vec3<f32> {
    return curr_point_rel - dynamic_body_prev_pos_rel(body_index, curr_point_rel);
}

/// One 64-bit S64 word from `dynamic_s64_words` as `(low, high)`.
fn dyn_s64_word(index: u32) -> vec2<u32> {
    let base = index * 2u;
    return vec2<u32>(dynamic_s64_words[base], dynamic_s64_words[base + 1u]);
}

/// Decode one L2 voxel of a dynamic body chunk at `offset` in `dynamic_s64_words`.
/// Mirrors `DynamicBodySceneView::sample_s64_chunk` in `render/src/dynamic_bodies.rs`.
fn sample_dyn_s64_chunk(offset: u32, local: vec3<i32>) -> SceneSample {
    let header = dyn_s64_word(offset);
    let root_mask = header.x & 0xFFu;
    let branch_count = (header.x >> 8u) & 0xFu;
    let leaf_count = (header.x >> 12u) & 0xFFFu;

    let root_index = (local.x / SCENE_ROOT_CHILD_AXIS)
        + (local.y / SCENE_ROOT_CHILD_AXIS) * 2
        + (local.z / SCENE_ROOT_CHILD_AXIS) * 4;
    if ((root_mask & (1u << u32(root_index))) == 0u) {
        return SceneSample(0u, SCENE_ROOT_CHILD_AXIS, 1.0, 0u);
    }

    var root_prefix = 0u;
    if (root_index > 0) {
        root_prefix = (1u << u32(root_index)) - 1u;
    }
    let branch_rank = countOneBits(root_mask & root_prefix);

    let branch_word = offset + 1u + branch_rank * 2u;
    let branch_mask = dyn_s64_word(branch_word);
    let leaf_base = dyn_s64_word(branch_word + 1u).x;

    let leaf_index = ((local.x % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS)
        + ((local.y % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS) * 4
        + ((local.z % SCENE_ROOT_CHILD_AXIS) / SCENE_LEAF_AXIS) * 16;
    if (!test_bit64(branch_mask, leaf_index)) {
        return SceneSample(0u, SCENE_LEAF_AXIS, 1.0, 0u);
    }
    let leaf_rank = rank64(branch_mask, leaf_index);
    let leaves_start = offset + 1u + branch_count * 2u;
    let descriptor = dyn_s64_word(leaves_start + leaf_base + leaf_rank);
    if ((descriptor.y & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
        return SceneSample(descriptor.x & 0xFFFFu, 1, 1.0, 0u);
    }

    let payload_start = leaves_start + leaf_count;
    let voxel_index = (local.x % SCENE_LEAF_AXIS)
        + (local.y % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS
        + (local.z % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS * SCENE_LEAF_AXIS;
    let word = dyn_s64_word(payload_start + descriptor.x + u32(voxel_index / 4));
    let material = extract_u16_lane(word, u32(voxel_index % 4));
    if (material == 0u) {
        return SceneSample(0u, 1, 1.0, 0u);
    }
    return SceneSample(material, 1, 1.0, 0u);
}

/// Sample a voxel inside a dynamic body's local grid (single-chunk fast path or
/// O(1) dense 3D chunk offset table for multi-chunk bodies).
fn sample_dynamic_body_voxel(body: DynamicBodyGpu, local_voxel: vec3<i32>) -> SceneSample {
    let chunk_coord = scene_chunk_of(local_voxel);
    let rel_chunk = chunk_coord - body.chunk_min_id.xyz;
    let dims = vec3<i32>(body.grid_dims_flags.xyz);
    if (any(rel_chunk < vec3<i32>(0, 0, 0)) || any(rel_chunk >= dims)) {
        return SceneSample(0u, SCENE_CHUNK_AXIS, 1.0, 0u);
    }

    var chunk_offset = body.payload_meta.x;
    if ((body.grid_dims_flags.w & DYNAMIC_BODY_FLAG_MULTI_CHUNK) != 0u) {
        let slot = u32(rel_chunk.x + rel_chunk.y * dims.x + rel_chunk.z * dims.x * dims.y);
        let biased = dynamic_s64_words[body.payload_meta.x * 2u + slot];
        if (biased == 0u) {
            return SceneSample(0u, SCENE_CHUNK_AXIS, 1.0, 0u);
        }
        chunk_offset = biased - 1u;
    }

    let local = local_voxel & vec3<i32>(SCENE_CHUNK_AXIS - 1);
    return sample_dyn_s64_chunk(chunk_offset, local);
}

struct AabbHit {
    hit: bool,
    t_enter: f32,
    t_exit: f32,
    entry_normal: vec3<i32>,
}

// Reuse one reciprocal per ray axis for the whole BVH and the voxel walk.
// Rays may cross a very long box even when their tilt is negligible inside
// a single cell, so keep the two parallelism thresholds distinct.
struct RaySlopes {
    slabs: vec3<f32>,
    cells: vec3<f32>,
}

fn ray_slopes(dir: vec3<f32>) -> RaySlopes {
    let crosses = abs(dir) >= vec3<f32>(1e-8);
    let inv = vec3<f32>(1.0) / select(vec3<f32>(1.0), dir, crosses);
    return RaySlopes(
        select(vec3<f32>(0.0), inv, crosses),
        select(vec3<f32>(0.0), inv, abs(dir) > vec3<f32>(1e-6)),
    );
}

// Resolve simultaneous crossings in X, Y, Z order on entry and exit.
fn crossing_normal(t: f32, times: vec3<f32>, positive: vec3<bool>) -> vec3<i32> {
    let x = t == times.x;
    let y = !x && t == times.y;
    let mask = vec3<bool>(x, y, !x && !y);
    let sign_n = select(vec3<i32>(1), vec3<i32>(-1), positive);
    return select(vec3<i32>(0), sign_n, mask);
}

fn intersect_aabb(
    inv: vec3<f32>,
    lo: vec3<f32>,
    hi: vec3<f32>,
    limit: f32,
) -> AabbHit {
    let parallel = inv == vec3<f32>(0.0);
    let a = lo * inv;
    let b = hi * inv;
    // A parallel ray on either slab plane is inside. Do not form 0 * infinity.
    let outside = (lo > vec3<f32>(0.0)) | (hi < vec3<f32>(0.0));
    let near = select(min(a, b), vec3<f32>(-1e30), parallel);
    let far = select(max(a, b), vec3<f32>(1e30), parallel);
    let first = max(near.x, max(near.y, near.z));
    let enter = max(first, 0.0);
    let leave = min(limit, min(far.x, min(far.y, far.z)));
    let hit = !any(parallel & outside) && leave >= enter;
    let normal = crossing_normal(first, near, inv > vec3<f32>(0.0));
    return AabbHit(hit, enter, leave, normal);
}

// A severed crown retains the material frame of its original grid.
fn terrain_source(body: DynamicBodyGpu) -> vec3<i32> {
    let delta = vec3<f32>(body.prev_pos_rel_pad.w, body.world_aabb_min.w, body.world_aabb_max.w);
    return scene_camera_voxel() + vec3<i32>(delta);
}

const BODY_SURFACE: u32 = 0u;
const BODY_PICK: u32 = 1u;
const BODY_DIFFUSE: u32 = 2u;
const BODY_RECHECK: u32 = 3u;
const BODY_SHADOW: u32 = 4u;
const BODY_SHADOW_DETAIL: u32 = 5u;

/// Transform a camera-relative ray into `body`'s local S64 space and march its
/// hierarchical voxel tree up to `best_t`.
fn trace_single_dynamic_body(
    body_index: u32,
    body: DynamicBodyGpu,
    ray_origin_rel: vec3<f32>,
    dir: vec3<f32>,
    best_t: f32,
    mode: u32,
    optical_depth: ptr<function, vec3<f32>>,
) -> RayHit {
    let scale = select(1.0, body.local_aabb_min.w, body.local_aabb_min.w > 1e-4);
    let inv_scale = 1.0 / scale;
    let rel = ray_origin_rel - body.pos_rel_radius.xyz;
    let local_origin = quat_rotate(body.inv_rotation, rel) * inv_scale;
    let local_dir = quat_rotate(body.inv_rotation, dir);
    let best_t_local = best_t * inv_scale;
    let lmin = body.local_aabb_min.xyz;
    let lmax = body.local_aabb_max.xyz;
    let slopes = ray_slopes(local_dir);
    let aabb = intersect_aabb(slopes.slabs, lmin - local_origin, lmax - local_origin, best_t_local);
    if (!aabb.hit) {
        return scene_ray_miss();
    }

    let t_limit = min(aabb.t_exit, best_t_local);
    var t = aabb.t_enter;
    if (t >= t_limit) {
        return scene_ray_miss();
    }

    let lmin_i = vec3<i32>(floor(lmin));
    let lmax_i = vec3<i32>(ceil(lmax)) - vec3<i32>(1, 1, 1);
    let origin_cell = vec3<i32>(floor(local_origin));
    let origin_frac = local_origin - vec3<f32>(origin_cell);
    let inv_dir = slopes.cells;
    var normal = aabb.entry_normal;
    var detail_count = 0u;

    for (var i = 0u; i < DYN_MAX_STEPS; i += 1u) {
        let eps = min(1e-4, 0.5 * max(t_limit - t, 0.0));
        let probe = local_origin + local_dir * (t + eps);
        var voxel = vec3<i32>(floor(probe));
        if (i == 0u) {
            voxel = clamp(voxel, lmin_i, lmax_i);
        } else if (any(voxel < lmin_i) || any(voxel > lmax_i)) {
            break;
        }

        let sample = sample_dynamic_body_voxel(body, voxel);
        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, origin_cell, origin_frac, local_dir, inv_dir);
        if (sample.material != 0u) {
            let leaf = !WHOLE_VOXELS && body.payload_meta.w != 0u && material_is_porous_foliage(sample.material);
            if (leaf && mode >= BODY_SHADOW) {
                if (mode == BODY_SHADOW_DETAIL && detail_count < 2u
                        && t * scale < FOLIAGE_SHADOW_DETAIL_MAX_DIST) {
                    detail_count += 1u;
                    let source = terrain_source(body);
                    *optical_depth += scale * foliage_optical_depth(
                        source + voxel, source + origin_cell, origin_frac, local_dir, inv_dir,
                        t, t_limit, sample.material,
                    );
                } else {
                    let length_m = max(min(crossing.distance, t_limit) - t, 0.0) * scale;
                    *optical_depth += length_m * shadow_extinction(
                        sample.material, material_opacity_of(sample.material), 1.0,
                    );
                }
            } else {
                var hit_normal = normal;
                var hit_t = t;
                // ReSTIR has already sampled porosity on the outgoing ray.
                // Its reuse test only vetoes opaque blockers.
                var solid = mode != BODY_RECHECK || material_opacity_of(sample.material) >= 0.99;
                if (leaf && mode == BODY_DIFFUSE && t * scale < FOLIAGE_DETAIL_MAX_DIST) {
                    solid = t > 0.0 && diffuse_leaf_hit(terrain_source(body) + voxel,
                        origin_frac, local_dir, t, sample.material);
                } else if (leaf && mode == BODY_SURFACE && t * scale < FOLIAGE_DETAIL_MAX_DIST) {
                    let source = terrain_source(body);
                    let micro = trace_foliage_voxel_hit(
                        source + voxel, source + origin_cell, origin_frac, local_dir, inv_dir,
                        t, normal, t_limit, sample.material,
                    );
                    solid = micro.hit;
                    hit_normal = micro.local_normal;
                    hit_t = micro.distance;
                }
                if (solid) {
                    if (all(hit_normal == vec3<i32>(0))) {
                        hit_normal = default_face_normal(local_dir, vec3<i32>(sign(local_dir)));
                    }
                    let world_normal = normalize(quat_rotate(body.rotation, vec3<f32>(hit_normal)));
                    return RayHit(true, voxel, hit_normal, world_normal, hit_t * scale, sample.material, body_index);
                }
            }
        }
        normal = crossing.normal;
        t = max(crossing.distance, t + 1e-4);
        if (t >= t_limit) {
            break;
        }
    }

    return scene_ray_miss();
}

/// Traverse the flat BVH of active dynamic bodies in pre-order, returning the
/// closest surface or the first opaque blocker along a shadow ray.
fn trace_dynamic_bvh(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
    mode: u32,
    optical_depth: ptr<function, vec3<f32>>,
) -> RayHit {
    let shadow = mode >= BODY_RECHECK;
    let required_flags = DYNAMIC_BODY_FLAG_ACTIVE | select(0u, DYNAMIC_BODY_FLAG_CAST_SHADOWS, shadow);
    if ((params.scene_flags & SCENE_DYNAMIC_BODIES) == 0u) {
        return scene_ray_miss();
    }
    let ray_origin_rel = origin - scene_camera_origin();
    var best = scene_ray_miss();
    var best_t = max_distance;
    // Every missing node points past its entire subtree. The root carries
    // the active length even when the backing buffer still holds more nodes.
    let inv = ray_slopes(dir).slabs;
    let end = dynamic_bvh_nodes[0].node_info.w;
    var index = 0u;
    while (index < end) {
        let node = dynamic_bvh_nodes[index];
        index = node.node_info.w;
        let box_hit = intersect_aabb(
            inv,
            node.aabb_min.xyz - ray_origin_rel,
            node.aabb_max.xyz - ray_origin_rel,
            best_t,
        );
        if (!box_hit.hit) {
            continue;
        }

        if (node.node_info.z == BVH_NODE_LEAF) {
            let first = node.node_info.x;
            let count = node.node_info.y;
            for (var i = 0u; i < count; i += 1u) {
                let body_idx = first + i;
                let body = dynamic_bodies[body_idx];
                if ((body.grid_dims_flags.w & required_flags) != required_flags) {
                    continue;
                }
                let hit = trace_single_dynamic_body(body_idx, body, ray_origin_rel, dir, best_t, mode, optical_depth);
                if (hit.hit) {
                    best = hit;
                    best_t = hit.distance;
                    if (shadow) {
                        return best;
                    }
                }
            }
        } else {
            index = node.node_info.x;
        }
    }
    return best;
}

fn trace_dynamic_bodies(origin: vec3<f32>, dir: vec3<f32>, limit: f32, mode: u32) -> RayHit {
    var depth = vec3<f32>(0.0);
    return trace_dynamic_bvh(origin, dir, limit, mode, &depth);
}

fn dynamic_transmittance(origin: vec3<f32>, dir: vec3<f32>, limit: f32, detailed: bool) -> vec3<f32> {
    if ((params.scene_flags & SCENE_DYNAMIC_BODIES) == 0u) {
        return vec3<f32>(1.0);
    }
    var depth = vec3<f32>(0.0);
    let mode = select(BODY_SHADOW, BODY_SHADOW_DETAIL, detailed);
    if (trace_dynamic_bvh(origin, dir, limit, mode, &depth).hit) {
        return vec3<f32>(0.0);
    }
    return exp(-depth);
}

/// Sub-voxel resolution along each axis for porous foliage clusters (`8^3`, 12.5 cm micro-voxels).
const FOLIAGE_SUB_RES: i32 = 8;
const FOLIAGE_SUB_MAX_STEPS: u32 = 24u;
/// Shadow-ray micro-DDA sub-resolution (`4^3`, 25 cm clusters — soft-disc solar
/// penumbra integrates over larger footprints while cutting shadow micro-steps 2.5x).
const FOLIAGE_SHADOW_SUB_RES: i32 = 4;
const FOLIAGE_SHADOW_SUB_MAX_STEPS: u32 = 12u;
/// Distance beyond which porous foliage collapses to whole-voxel / analytic canopy transmittance.
const FOLIAGE_DETAIL_MAX_DIST: f32 = 64.0;
const FOLIAGE_SHADOW_DETAIL_MAX_DIST: f32 = 10.0;

/// Smooth continuous C0 triangle wave in `[-1, 1]` with unit period (3 vector ALU ops, zero trig/hash).
fn foliage_tri3(v: vec3<f32>) -> vec3<f32> {
    return abs(fract(v) - vec3<f32>(0.5)) * 4.0 - vec3<f32>(1.0);
}

fn scene_camera_voxel() -> vec3<i32> {
    return vec3<i32>(params.camera_x, params.camera_y, params.camera_z);
}

// The generator chooses its growth axis from the integer voxel, before
// adding the sub-voxel hit point. Keep this frame fixed as the camera moves.
fn surface_voxel(voxel: vec3<i32>) -> vec3<i32> {
    let local = vec3<i32>(params.camera_voxel_from_center) + (voxel - scene_camera_voxel());
    return select(voxel, local, params.radial_frame != 0u);
}

fn voxel_radial(voxel: vec3<i32>) -> vec3<f32> {
    if (params.radial_frame == 0u) {
        return params.local_up;
    }
    let r = params.camera_voxel_from_center + vec3<f32>(voxel - scene_camera_voxel());
    return select(r, params.local_up, all(r == vec3<f32>(0.0)));
}

// Match radial_cardinal_up in the generator, including its tie order.
// The signed permutation preserves the metre grid and the tangent handedness.
fn growth_frame(r: vec3<f32>) -> mat3x3<f32> {
    let d = abs(r);
    let x = vec3<f32>(1.0, 0.0, 0.0);
    let y = vec3<f32>(0.0, 1.0, 0.0);
    let z = vec3<f32>(0.0, 0.0, 1.0);
    if (d.x >= max(d.y, d.z)) {
        return mat3x3<f32>(-sign(r.x) * y, sign(r.x) * x, z);
    }
    if (d.y >= d.z) {
        return mat3x3<f32>(x, sign(r.y) * y, sign(r.y) * z);
    }
    return mat3x3<f32>(x, sign(r.z) * z, -sign(r.z) * y);
}

fn wind_displacement(p: vec3<f32>, up: vec3<f32>, time_s: f32) -> vec3<f32> {
    let wind = vec3<f32>(params.wind_x, params.wind_y, params.wind_z);
    let tangent = wind - dot(wind, up) * up;
    let speed = length(tangent);
    if (speed <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let w_dir = tangent / speed;
    let strength = params.wind_strength * speed / length(wind);
    let w_perp = cross(w_dir, up);
    let along = dot(p, w_dir);
    let across = dot(p, w_perp);
    let height = dot(p, up);
    // Traveling low-frequency wind gust envelope across the forest canopy.
    let gust = 0.65 + 0.35 * sin(time_s * 0.55 - along * 0.08 + across * 0.04);
    let amp = strength * gust;

    let phase_sway = time_s * 2.0 - along * 0.42 + height * 0.24;
    let phase_flutter = time_s * 3.8 + along * 1.15 - across * 0.95 + height * 0.72;
    let sway_along = (sin(phase_sway) * 0.16 + sin(phase_flutter) * 0.05) * amp;
    let sway_across = (cos(phase_sway * 0.87 + 1.2) * 0.08 + cos(phase_flutter * 1.13) * 0.035) * amp;
    let sway_y = sin(phase_sway * 1.35 + 0.6) * 0.035 * amp;

    let horiz = w_dir * sway_along + w_perp * sway_across;
    return horiz + up * sway_y;
}

// Every transport pass samples the same metre-wide moving cluster.
// Keep the wave phase continuous across the 512 m microtexture wrap.
fn foliage_wind_offset_at(voxel: vec3<i32>, time_s: f32) -> vec3<f32> {
    if (time_s <= 0.0 || params.wind_strength <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let center = vec3<f32>(surface_voxel(voxel)) + vec3<f32>(0.5);
    return wind_displacement(center, normalize(voxel_radial(voxel)), time_s);
}

// Use a power-of-two period to preserve sub-centimetre precision in
// planet space. All material and density waves close on the same tile.
const FOLIAGE_TILE_M = 512;
fn foliage_point(voxel: vec3<i32>, offset: vec3<f32>) -> vec3<f32> {
    let anchor = surface_voxel(voxel) & vec3<i32>(FOLIAGE_TILE_M - 1);
    return vec3<f32>(anchor) + offset - foliage_wind_offset_at(voxel, params.time_s);
}

// Nearest whole cycles per tile to the 0.65 and 1.40 cycles/m bands.
const FOLIAGE_FREQUENCY = vec2<f32>(333.0, 717.0) / f32(FOLIAGE_TILE_M);

fn foliage_density(p: vec3<f32>, footprint: f32) -> f32 {
    let a1 = p * FOLIAGE_FREQUENCY.x;
    let g1 = dot(foliage_tri3(a1), foliage_tri3(a1.yzx + vec3<f32>(0.25, 0.37, 0.19)));
    let a2 = p * FOLIAGE_FREQUENCY.y + vec3<f32>(0.31, 0.67, 0.13);
    let g2 = dot(foliage_tri3(a2), foliage_tri3(a2.zxy + vec3<f32>(0.41, 0.17, 0.59)));
    // Filter each band from four to two pixels per period. Ray tests
    // use the unfiltered density at the centre of the occupied microcell.
    let fade = 1.0 - smoothstep(vec2<f32>(0.25), vec2<f32>(0.5), FOLIAGE_FREQUENCY * footprint);
    return (g1 * 0.68 * fade.x + g2 * 0.32 * fade.y) * 0.25 + 0.5;
}

fn foliage_micro_solid_at(p: vec3<f32>, threshold: f32) -> bool {
    return foliage_density(p, 0.0) >= threshold;
}

fn foliage_threshold_for_opacity(opacity: f32) -> f32 {
    return mix(0.65, 0.43, clamp(opacity, 0.0, 1.0));
}

fn default_face_normal(dir: vec3<f32>, step_sign: vec3<i32>) -> vec3<i32> {
    let ad = abs(dir);
    if (ad.x >= ad.y && ad.x >= ad.z) {
        return vec3<i32>(-step_sign.x, 0, 0);
    }
    if (ad.y >= ad.z) {
        return vec3<i32>(0, -step_sign.y, 0);
    }
    return vec3<i32>(0, 0, -step_sign.z);
}

// Keep the same X/Y/Z tie order as the terrain grid. A vector update
// lets lanes crossing different faces advance together.
fn advance_foliage(sub: ptr<function, vec3<i32>>, p: ptr<function, vec3<f32>>,
                    times: ptr<function, vec3<f32>>, delta: vec3<f32>, step_p: vec3<f32>,
                    normal: vec3<i32>, resolution: i32) -> bool {
    let axes = normal != vec3<i32>(0);
    *times += select(vec3<f32>(0.0), delta, axes);
    *sub -= normal;
    *p += select(vec3<f32>(0.0), step_p, axes);
    // A negative subcell index also falls outside the unsigned range.
    return all(vec3<u32>(*sub) < vec3<u32>(u32(resolution)));
}

/// Exact division-free Amanatides-Woo micro-DDA through an 8x8x8 porous foliage voxel.
/// Returns a hit on the first solid leaf micro-voxel, or a miss if the ray
/// passes cleanly through open air gaps inside the voxel.
fn trace_foliage_voxel_hit(
    voxel: vec3<i32>,
    origin_cell: vec3<i32>,
    origin_frac: vec3<f32>,
    dir: vec3<f32>,
    inv_dir: vec3<f32>,
    t_enter: f32,
    entry_normal: vec3<i32>,
    max_distance: f32,
    material: u32,
) -> RayHit {
    let inv_sub = 1.0 / f32(FOLIAGE_SUB_RES);
    let v_rel = vec3<f32>(voxel - origin_cell);
    let enter_local = clamp(
        origin_frac + dir * t_enter - v_rel,
        vec3<f32>(0.0),
        vec3<f32>(0.99999),
    );
    var sub = clamp(
        vec3<i32>(floor(enter_local * f32(FOLIAGE_SUB_RES))),
        vec3<i32>(0),
        vec3<i32>(FOLIAGE_SUB_RES - 1),
    );
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let step_p = vec3<f32>(step_sign) * inv_sub;
    let threshold = foliage_threshold_for_opacity(material_opacity_of(material));

    // Hoist wind displacement once per 1 m voxel (wind gust/sway wavelength >> 1 m).
    var p = foliage_point(voxel, (vec3<f32>(sub) + vec3<f32>(0.5)) * inv_sub);

    let t_delta = vec3<f32>(
        select(1e30, abs(inv_sub * inv_dir.x), abs(dir.x) > 1e-6),
        select(1e30, abs(inv_sub * inv_dir.y), abs(dir.y) > 1e-6),
        select(1e30, abs(inv_sub * inv_dir.z), abs(dir.z) > 1e-6),
    );
    var t_axis = vec3<f32>(
        select(
            1e30,
            (v_rel.x + f32(select(sub.x, sub.x + 1, dir.x > 0.0)) * inv_sub - origin_frac.x) * inv_dir.x,
            abs(dir.x) > 1e-6,
        ),
        select(
            1e30,
            (v_rel.y + f32(select(sub.y, sub.y + 1, dir.y > 0.0)) * inv_sub - origin_frac.y) * inv_dir.y,
            abs(dir.y) > 1e-6,
        ),
        select(
            1e30,
            (v_rel.z + f32(select(sub.z, sub.z + 1, dir.z > 0.0)) * inv_sub - origin_frac.z) * inv_dir.z,
            abs(dir.z) > 1e-6,
        ),
    );

    var t_curr = t_enter;
    var sub_n = entry_normal;

    for (var s = 0u; s < FOLIAGE_SUB_MAX_STEPS; s += 1u) {
        if (foliage_micro_solid_at(p, threshold)) {
            var hit_n = sub_n;
            if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                hit_n = default_face_normal(dir, step_sign);
            }
            return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t_curr, material, SCENE_NO_BODY);
        }

        let next = min(t_axis.x, min(t_axis.y, t_axis.z));
        t_curr = max(next, t_curr);
        if (t_curr > max_distance) {
            break;
        }
        sub_n = crossing_normal(next, t_axis, dir > vec3<f32>(0.0));
        if (!advance_foliage(&sub, &p, &t_axis, t_delta, step_p, sub_n, FOLIAGE_SUB_RES)) {
            break;
        }
    }

    return scene_ray_miss();
}


// Beer-Lambert extinction per metre for a canopy with the registered leaf
// absorption and projected leaf area. Isotropic leaf angles project half
// their area along a ray (G = 0.5).
fn canopy_extinction(absorption: vec3<f32>, opacity: f32) -> vec3<f32> {
    return absorption * opacity + vec3<f32>(0.5 * opacity);
}


/// Integrated optical depth through the solid part of one porous voxel.
fn foliage_optical_depth(
    voxel: vec3<i32>,
    origin_cell: vec3<i32>,
    origin_frac: vec3<f32>,
    dir: vec3<f32>,
    inv_dir: vec3<f32>,
    t_enter: f32,
    max_distance: f32,
    material: u32,
) -> vec3<f32> {
    let inv_sub = 1.0 / f32(FOLIAGE_SHADOW_SUB_RES);
    let v_rel = vec3<f32>(voxel - origin_cell);
    let enter_local = clamp(
        origin_frac + dir * t_enter - v_rel,
        vec3<f32>(0.0),
        vec3<f32>(0.99999),
    );
    var sub = clamp(
        vec3<i32>(floor(enter_local * f32(FOLIAGE_SHADOW_SUB_RES))),
        vec3<i32>(0),
        vec3<i32>(FOLIAGE_SHADOW_SUB_RES - 1),
    );
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let step_p = vec3<f32>(step_sign) * inv_sub;
    let threshold = foliage_threshold_for_opacity(material_opacity_of(material));

    var p = foliage_point(voxel, (vec3<f32>(sub) + vec3<f32>(0.5)) * inv_sub);

    let t_delta = vec3<f32>(
        select(1e30, abs(inv_sub * inv_dir.x), abs(dir.x) > 1e-6),
        select(1e30, abs(inv_sub * inv_dir.y), abs(dir.y) > 1e-6),
        select(1e30, abs(inv_sub * inv_dir.z), abs(dir.z) > 1e-6),
    );
    var t_axis = vec3<f32>(
        select(
            1e30,
            (v_rel.x + f32(select(sub.x, sub.x + 1, dir.x > 0.0)) * inv_sub - origin_frac.x) * inv_dir.x,
            abs(dir.x) > 1e-6,
        ),
        select(
            1e30,
            (v_rel.y + f32(select(sub.y, sub.y + 1, dir.y > 0.0)) * inv_sub - origin_frac.y) * inv_dir.y,
            abs(dir.y) > 1e-6,
        ),
        select(
            1e30,
            (v_rel.z + f32(select(sub.z, sub.z + 1, dir.z > 0.0)) * inv_sub - origin_frac.z) * inv_dir.z,
            abs(dir.z) > 1e-6,
        ),
    );

    var t_curr = t_enter;
    var solid_dist = 0.0;

    for (var s = 0u; s < FOLIAGE_SHADOW_SUB_MAX_STEPS; s += 1u) {
        let next = min(t_axis.x, min(t_axis.y, t_axis.z));
        let t_next = max(next, t_curr);
        let seg_end = min(t_next, max_distance);
        if (foliage_micro_solid_at(p, threshold)) {
            solid_dist += max(seg_end - t_curr, 0.0);
            if (solid_dist >= 1.25) {
                break;
            }
        }

        if (t_next > max_distance) {
            break;
        }
        t_curr = t_next;

        let normal = crossing_normal(next, t_axis, dir > vec3<f32>(0.0));
        if (!advance_foliage(&sub, &p, &t_axis, t_delta, step_p, normal, FOLIAGE_SHADOW_SUB_RES)) {
            break;
        }
    }

    // The micro-DDA already measured the distance within solid leaves.
    return solid_dist * (material_absorption_of(material) * 2.0 + vec3<f32>(1.0));
}

// Short grass grows inside the lowest 16 cm of an empty cell. A pair
// of oblique families of vertical planes covers all azimuths. Crossings
// are solved analytically so even a narrow blade has a stable silhouette.
const MEADOW_HEIGHT = 0.16;
const MEADOW_RANGE = 10.0;

fn blade_height(y: f32) -> f32 {
    // Ignore the half-float rounding band at the soil/air boundary.
    let h = fract(y);
    return select(0.0, h, h > 0.002 && h <= MEADOW_HEIGHT);
}

fn meadow_flex(h: f32) -> f32 {
    // Quadratic cantilever, scaled from canopy movement to short grass.
    let f = h / MEADOW_HEIGHT;
    return 0.25 * f * f;
}

// A stable clump contains a tall central shoot and a pair of spreading
// leaves. The two coordinates identify the clump, never the camera.
fn meadow_clump(x: f32, row: i32, h: f32, bend: f32) -> bool {
    let cell = i32(floor(x));
    var bits = (u32(cell) * 0x9E3779B1u) ^ (u32(row) * 0x85EBCA77u);
    bits = (bits ^ (bits >> 16u)) * 0x45D9F3Bu;
    bits ^= bits >> 16u;
    let seed = unpack4x8unorm(bits);
    let t = h / (MEADOW_HEIGHT * (0.32 + 0.68 * seed.x));
    let width = (0.032 + 0.028 * seed.y) * (1.0 - t);
    let leaf = fract(x) - (0.25 + seed.z * 0.5) - (seed.w - 0.5) * 0.35 * t - bend;
    let fan = abs(leaf) - t * (0.26 + seed.y * 0.24);
    return abs(leaf) < width || (abs(fan) < width && t < 0.82);
}

fn trace_meadow(
    origin_cell: vec3<i32>, origin_frac: vec3<f32>, dir: vec3<f32>,
    cell: vec3<i32>, span: i32, entry: f32, exit: f32, cache: ptr<function, ChunkCache>,
) -> RayHit {
    let basis = growth_frame(voxel_radial(cell));
    let up = basis[1];
    let base = cell + vec3<i32>(min(up, vec3<f32>(0.0))) * -span;
    let h0 = dot(vec3<f32>(origin_cell - base) + origin_frac, up);
    let slope = dot(dir, up);
    let a = h0 + slope * entry;
    let b = h0 + slope * exit;
    if (min(a, b) >= MEADOW_HEIGHT || max(a, b) <= 0.002) {
        return scene_ray_miss();
    }
    // Reject stone, water and barren ground before evaluating wind.
    let below = cell - vec3<i32>(up);
    var material = 0u;
    if (span == 1) {
        material = sample_scene_cached(below, cache).material;
        if (material_surface_class(material) != 3u) {
            return scene_ray_miss();
        }
    }
    var start = entry;
    var stop = exit;
    if (abs(slope) > 1e-6) {
        let lo = (0.002 - h0) / slope;
        let hi = (MEADOW_HEIGHT - h0) / slope;
        start = max(start, min(lo, hi));
        stop = min(stop, max(lo, hi));
    }
    // If both ends of the blade interval are over the same
    // uniform region, one soil test covers every clump along it.
    if (span > 1) {
        let near = origin_cell + vec3<i32>(floor(origin_frac + dir * start)) - vec3<i32>(up);
        let far = origin_cell + vec3<i32>(floor(origin_frac + dir * stop)) - vec3<i32>(up);
        let sample = sample_scene_cached(near, cache);
        let extent = uniform_extent(sample, near);
        if (all(((near ^ far) & ~(extent - 1i)) == vec3<i32>(0)) && material_surface_class(sample.material) != 3u) {
            return scene_ray_miss();
        }
    }
    // Eight clumps per metre. Rotate the lattice off the voxel grid.
    let p = (vec3<f32>(surface_voxel(origin_cell)) + origin_frac) * basis;
    let d = dir * basis;
    let axis = vec2<f32>(0.6, 0.8);
    let cross_axis = vec2<f32>(-0.8, 0.6);
    var uv = vec2<f32>(dot(p.xz, axis), dot(p.xz, cross_axis)) * 8.0;
    var delta = vec2<f32>(dot(d.xz, axis), dot(d.xz, cross_axis)) * 8.0;
    var wind = vec2<f32>(0.0);
    if (span == 1) {
        wind = (foliage_wind_offset_at(below, params.time_s) * basis).xz;
    }
    var result = scene_ray_miss();
    for (var family = 0; family < 2; family += 1) {
        // Slight lean also gives a finite projected area when looking down.
        let speed = delta.y + slope * 2.0;
        let origin = uv.y + h0 * 2.0;
        if (abs(speed) > 1e-5) {
            let sign_v = sign(speed);
            let first_row = floor((origin + speed * start) * sign_v) + 1.0;
            var row = first_row * sign_v;
            // Only the closest metre of a grazing slab can occlude the base.
            for (var i = 0; i < 9; i += 1) {
                let t = (row - origin) / speed;
                if (t >= stop) { break; }
                let h = h0 + slope * t;
                let height_limit = MEADOW_HEIGHT * (1.0 - smoothstep(5.0, MEADOW_RANGE, t));
                if (h < height_limit) {
                    var root = below;
                    if (span != 1) {
                        // A single empty S64 node may straddle several columns.
                        root = origin_cell + vec3<i32>(floor(origin_frac + dir * t)) - vec3<i32>(up);
                        material = sample_scene_cached(root, cache).material;
                        if (material_surface_class(material) != 3u) {
                            row += sign_v;
                            continue;
                        }
                        wind = (foliage_wind_offset_at(root, params.time_s) * basis).xz;
                    }
                    let lateral = select(axis, cross_axis, family == 1);
                    let bend = dot(wind, lateral) * (8.0 * meadow_flex(h));
                    if (meadow_clump(uv.x + delta.x * t, i32(row) + family * 7919, h, bend)) {
                        stop = t;
                        result = RayHit(true, root, vec3<i32>(up), up, t, material, SCENE_NO_BODY);
                        break;
                    }
                }
                row += sign_v;
            }
        }
        uv = uv.yx;
        delta = delta.yx;
    }
    return result;
}

// Cross one aligned S64 cell. Resolve a tie on X, then Y, then Z,
// so the same surface is sampled by visibility and radiance paths.
struct CellExit {
    distance: f32,
    normal: vec3<i32>,
}

fn cell_exit(cell: vec3<i32>, size: i32, base: vec3<i32>, frac: vec3<f32>,
             dir: vec3<f32>, inv_dir: vec3<f32>) -> CellExit {
    return extent_exit(cell, vec3<i32>(size), base, frac, dir, inv_dir);
}

fn adjacent_voxel(cell: vec3<i32>, size: i32, rel: vec3<f32>, base: vec3<i32>,
                  normal: vec3<i32>) -> vec3<i32> {
    return adjacent_extent(cell, vec3<i32>(size), rel, base, normal);
}

fn extent_exit(cell: vec3<i32>, size: vec3<i32>, base: vec3<i32>, frac: vec3<f32>,
               dir: vec3<f32>, inv_dir: vec3<f32>) -> CellExit {
    let positive = dir > vec3<f32>(0.0);
    let bound = select(cell, cell + size, positive);
    let planes = (vec3<f32>(bound - base) - frac) * inv_dir;
    let times = select(vec3<f32>(1e30), planes, abs(dir) > vec3<f32>(1e-6));
    let t = min(times.x, min(times.y, times.z));
    return CellExit(t, crossing_normal(t, times, positive));
}

fn adjacent_extent(cell: vec3<i32>, size: vec3<i32>, rel: vec3<f32>, base: vec3<i32>,
                   normal: vec3<i32>) -> vec3<i32> {
    let last = cell + size - 1i;
    let on_face = clamp(base + vec3<i32>(floor(rel)), cell, last);
    let across = select(cell - vec3<i32>(1), last + vec3<i32>(1), normal < vec3<i32>(0));
    return select(on_face, across, normal != vec3<i32>(0));
}

// Bits 0..4 identify full layers and bits 4..6 select the
// perpendicular axis. A partial liquid always has a zero layer mask.
fn uniform_extent(sample: SceneSample, voxel: vec3<i32>) -> vec3<i32> {
    let axis = (sample.layers >> 4u) & 3u;
    let layer = u32(voxel[axis]) & 3u;
    let normal = vec3<u32>(0u, 1u, 2u) == vec3<u32>(axis);
    let slab = select(vec3<i32>(SCENE_LEAF_AXIS), vec3<i32>(1), normal);
    let uniform_layer = (sample.layers & (1u << layer)) != 0u;
    return select(vec3<i32>(sample.skip), slab, uniform_layer && sample.skip == 1);
}

// Clip a ray segment in a one-metre cell against its free surface. Local
// vertical uses the same radial cardinal face as the fluid solver.
fn liquid_interval(fill: f32, up: vec3<f32>, from_corner: vec3<f32>, dir: vec3<f32>,
                   enter: f32, leave: f32) -> vec2<f32> {
    let height = 0.5 + dot(from_corner - 0.5, up);
    let rate = dot(dir, up);
    if (abs(rate) < 1e-7) {
        return vec2<f32>(enter, select(enter, leave, height < fill));
    }
    let boundary = (fill - height) / rate;
    if (rate < 0.0) {
        return vec2<f32>(max(enter, boundary), leave);
    }
    return vec2<f32>(enter, min(leave, boundary));
}

fn material_at_point(pos: vec3<f32>) -> u32 {
    let voxel = vec3<i32>(floor(pos));
    let sample = sample_scene(voxel);
    if (sample.fill < 1.0) {
        let up = growth_frame(voxel_radial(voxel))[1];
        if (0.5 + dot(fract(pos) - 0.5, up) >= sample.fill) {
            return 0u;
        }
    }
    return sample.material;
}

fn trace_liquid_layer(sample: SceneSample, voxel: vec3<i32>, origin_cell: vec3<i32>,
                      frac: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, enter: f32,
                      limit: f32, face: vec3<i32>) -> RayHit {
    let leave = min(limit, cell_exit(voxel, 1, origin_cell, frac, dir, inv).distance);
    let up = growth_frame(voxel_radial(voxel))[1];
    let segment = liquid_interval(sample.fill, up, vec3<f32>(origin_cell - voxel) + frac, dir, enter, leave);
    if (segment.x >= segment.y) {
        return scene_ray_miss();
    }
    var n = select(face, vec3<i32>(up), segment.x > enter);
    if (all(n == vec3<i32>(0))) {
        n = default_face_normal(dir, vec3<i32>(sign(dir)));
    }
    return RayHit(true, voxel, n, vec3<f32>(n), segment.x, sample.material, SCENE_NO_BODY);
}

fn occupied_distance(fill: f32, voxel: vec3<i32>, from_corner: vec3<f32>, dir: vec3<f32>,
                     enter: f32, leave: f32) -> f32 {
    if (fill >= 1.0) {
        return max(leave - enter, 0.0);
    }
    let up = growth_frame(voxel_radial(voxel))[1];
    let segment = liquid_interval(fill, up, from_corner, dir, enter, leave);
    return max(segment.y - segment.x, 0.0);
}

// A segment crosses at most its projected length plus a fractional
// cell on each axis. Count the starting cell as well.
fn segment_cell_limit(segment: vec3<f32>) -> u32 {
    return u32(dot(abs(segment), vec3<f32>(1.0))) + 4u;
}

const MAX_WATER_TRACE_DIST: f32 = 64.0;
// A hit with material zero is an exit into air. A miss means the ray
// exhausted its optical range inside the starting medium. Contiguous
// voxels of a single medium have no internal optical boundaries.
fn trace_medium_static(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32, medium: u32) -> RayHit {
    let base = vec3<i32>(floor(origin));
    let frac = fract(origin);
    let inv = 1.0 / select(vec3<f32>(1.0), dir, abs(dir) > vec3<f32>(1e-6));
    var t = 0.0;
    var voxel = base;
    var normal = default_face_normal(dir, vec3<i32>(sign(dir)));
    var cache = empty_chunk_cache();
    let steps = segment_cell_limit(dir * max_dist);
    for (var i = 0u; i < steps; i += 1u) {
        let sample = sample_volume(voxel, &cache, SCENE_LOD_L2);
        if (sample.fill < 1.0) {
            let up = growth_frame(voxel_radial(voxel))[1];
            let exit = cell_exit(voxel, 1, base, frac, dir, inv).distance;
            let segment = liquid_interval(sample.fill, up, vec3<f32>(base - voxel) + frac, dir, t, exit);
            if (segment.x > t || segment.y <= t) {
                // A neighbouring column ends below the ray.
                return RayHit(true, voxel, normal, vec3<f32>(normal), t, 0u, SCENE_NO_BODY);
            }
            if (sample.material == medium && segment.y < exit && segment.y <= max_dist) {
                return RayHit(true, voxel, vec3<i32>(-up), -up, segment.y, 0u, SCENE_NO_BODY);
            }
        }
        if (sample.material != medium) {
            return RayHit(true, voxel, normal, vec3<f32>(normal), t, sample.material, SCENE_NO_BODY);
        }
        // Resolve edges in the same order as primary and shadow rays. Stepping
        // by a fixed epsilon could skip a narrow cell near a grazing corner.
        let span = uniform_extent(sample, voxel);
        let cell = voxel & ~(span - 1i);
        let crossing = extent_exit(cell, span, base, frac, dir, inv);
        t = max(t, crossing.distance);
        if (t > max_dist) {
            break;
        }
        normal = crossing.normal;
        voxel = adjacent_extent(cell, span, frac + dir * t, base, normal);
    }
    var miss = scene_ray_miss();
    miss.distance = max_dist;
    return miss;
}

// The two static walks end differently on a miss. In either case a
// moving body can still be the first surface anywhere up to max_dist.
fn nearest_surface(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32, terrain: RayHit) -> RayHit {
    let limit = select(max_dist, terrain.distance, terrain.hit);
    let body = trace_dynamic_bodies(origin, dir, limit, BODY_SURFACE);
    if (body.hit) {
        return body;
    }
    return terrain;
}

fn trace_medium(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32, medium: u32) -> RayHit {
    let terrain = trace_medium_static(origin, dir, max_dist, medium);
    return nearest_surface(origin, dir, max_dist, terrain);
}

fn trace_water_medium(origin: vec3<f32>, dir: vec3<f32>, max_dist: f32) -> RayHit {
    return trace_medium(origin, dir, max_dist, params.water_material_id);
}

/// Hierarchical visual march. Secondary diffuse rays use trace_static_scene_gi.
fn trace_static_scene(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    // Near grass can protrude into an empty chunk. Keep its full
    // range and return the resident exit for distant terrain on a miss.
    let far = select(occupied_min(), occupied_max(), dir > vec3<f32>(0.0));
    let bound = (vec3<f32>(far - origin_cell) - origin_frac) * slopes.slabs;
    let exit = select(bound, vec3<f32>(1e30), slopes.slabs == vec3<f32>(0.0));
    let occupied_end = min(exit.x, min(exit.y, exit.z));
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let turf = !WHOLE_VOXELS && (params.scene_flags & SCENE_NO_TURF) == 0u;
    let meadow = select(0.0, MEADOW_RANGE, turf);
    let stop = max(meadow, min(occupied_end, sky_exit(origin, dir, t_limit)));
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var normal = scene_box.entry_normal;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();

    for (var i = 0u; i < SCENE_MAX_STEPS; i += 1u) {
        let min_lod = lod_for_distance(t);
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);
        if (sample.fill < 1.0) {
            let hit = trace_liquid_layer(sample, voxel, origin_cell, origin_frac, dir, inv_dir, t, t_limit, normal);
            if (hit.hit) {
                return hit;
            }
        } else if (sample.material != 0u) {
            if (
                t < FOLIAGE_DETAIL_MAX_DIST
                    && min_lod == SCENE_LOD_L2
                    && !WHOLE_VOXELS && material_is_porous_foliage(sample.material)
            ) {
                let leaf_hit = trace_foliage_voxel_hit(
                    voxel,
                    origin_cell,
                    origin_frac,
                    dir,
                    inv_dir,
                    t,
                    normal,
                    t_limit,
                    sample.material,
                );
                if (leaf_hit.hit) {
                    return leaf_hit;
                }
            } else {
                var hit_n = normal;
                if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                    hit_n = default_face_normal(dir, step_sign);
                }
                return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
            }
        }

        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, origin_cell, origin_frac, dir, inv_dir);

        if (turf && sample.material == 0u && t < MEADOW_RANGE) {
            let leave = min(crossing.distance, t_limit);
            let blade = trace_meadow(origin_cell, origin_frac, dir, cell, sample.skip,
                                     t, min(leave, MEADOW_RANGE), &cache);
            if (blade.hit) {
                return blade;
            }
        }

        t = max(t, crossing.distance);
        if (t >= stop || t > t_limit) {
            break;
        }
        normal = crossing.normal;
        voxel = adjacent_voxel(cell, sample.skip, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    // Record the extent of resident empty space for the distant terrain pass.
    var miss = scene_ray_miss();
    miss.distance = select(0.0, scene_box.t_exit, scene_box.t_enter <= 0.0);
    return miss;
}

/// Fast opaque-occluder-only visibility ray for ReSTIR GI spatial shifts
/// (blocks wall/cave-ceiling light leaks without stalling on porous foliage).
fn trace_static_scene_gi_opaque(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> bool {
    if (scene_is_empty()) {
        return false;
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return false;
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();

    for (var i = 0u; i < 12u; i += 1u) {
        let min_lod = select(SCENE_LOD_L2, SCENE_LOD_L1, t > 8.0);
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);
        if (sample.material != 0u && material_opacity_of(sample.material) >= 0.99) {
            if (sample.fill >= 1.0 || trace_liquid_layer(sample, voxel, origin_cell, origin_frac,
                                                       dir, inv_dir, t, t_limit, vec3<i32>(0)).hit) {
                return true;
            }
        }

        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, origin_cell, origin_frac, dir, inv_dir);

        t = max(t, crossing.distance);
        if (t > t_limit) {
            break;
        }
        voxel = adjacent_voxel(cell, sample.skip, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    return false;
}

// Use the same wind-displaced subcell for a diffuse bounce on either grid.
fn diffuse_leaf_hit(voxel: vec3<i32>, frac: vec3<f32>, dir: vec3<f32>, t: f32, material: u32) -> bool {
    let p = foliage_point(voxel, fract(frac + dir * (t + 0.45)));
    return foliage_micro_solid_at(p, foliage_threshold_for_opacity(material_opacity_of(material)));
}

/// Static GI march. Resolve near foliage with a wind-displaced occupancy
/// sample and switch to four-metre cells beyond 16 m.
fn trace_static_scene_gi(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var normal = scene_box.entry_normal;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();

    for (var i = 0u; i < 32u; i += 1u) {
        let min_lod = select(SCENE_LOD_L2, SCENE_LOD_L1, t > 16.0);
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);
        if (sample.fill < 1.0) {
            let hit = trace_liquid_layer(sample, voxel, origin_cell, origin_frac, dir, inv_dir, t, t_limit, normal);
            if (hit.hit) {
                return hit;
            }
        } else if (sample.material != 0u) {
            let leaf = t < FOLIAGE_DETAIL_MAX_DIST && material_is_porous_foliage(sample.material);
            if (!leaf || (i > 0u && diffuse_leaf_hit(voxel, origin_frac, dir, t, sample.material))) {
                var hit_n = normal;
                if (all(hit_n == vec3<i32>(0))) {
                    hit_n = default_face_normal(dir, step_sign);
                }
                return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
            }
        }

        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, origin_cell, origin_frac, dir, inv_dir);

        t = max(t, crossing.distance);
        if (t > t_limit) {
            break;
        }
        normal = crossing.normal;
        voxel = adjacent_voxel(cell, sample.skip, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    return scene_ray_miss();
}

/// Exact-L2 static visibility ray march for emissive voxel lights and whole-voxel
/// targeting. Dedicated function without foliage micro-DDA to keep shader register
/// pressure minimal in `restir_di.wgsl` and `gi.wgsl`.
fn trace_static_scene_vis(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32, through_water: bool) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var normal = scene_box.entry_normal;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();

    for (var i = 0u; i < 128u; i += 1u) {
        let sample = sample_scene_cached_lod(voxel, &cache, lod_for_distance(t));
        let solid = sample.material != 0u && !(through_water && sample.material == params.water_material_id);
        if (solid && sample.fill < 1.0) {
            let hit = trace_liquid_layer(sample, voxel, origin_cell, origin_frac, dir, inv_dir, t, t_limit, normal);
            if (hit.hit) {
                return hit;
            }
        } else if (solid) {
            var hit_n = normal;
            if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                hit_n = default_face_normal(dir, step_sign);
            }
            return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
        }

        let cell = voxel & vec3<i32>(~(sample.skip - 1));
        let crossing = cell_exit(cell, sample.skip, origin_cell, origin_frac, dir, inv_dir);

        t = max(t, crossing.distance);
        if (t > t_limit) {
            break;
        }
        normal = crossing.normal;
        voxel = adjacent_voxel(cell, sample.skip, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    return scene_ray_miss();
}

/// Clip the dynamic ray to the first static hit.
fn trace_scene_gi(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    let static_hit = trace_static_scene_gi(origin, dir, max_distance);
    let dyn_limit = select(max_distance, static_hit.distance, static_hit.hit);
    let dyn_hit = trace_dynamic_bodies(origin, dir, dyn_limit, BODY_DIFFUSE);
    if (dyn_hit.hit) {
        return dyn_hit;
    }
    return static_hit;
}

/// Unified scene ray march intersecting both static world chunks and rotated
/// dynamic VoxelBody instances, returning the closest hit.
fn trace_scene(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    let terrain = trace_static_scene(origin, dir, max_distance);
    return nearest_surface(origin, dir, max_distance, terrain);
}

/// Whole-voxel scene ray march for interaction targeting so players target whole
/// leaf blocks reliably without clicking through sub-voxel foliage gaps.
fn trace_scene_solid(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32, through_water: bool) -> RayHit {
    let static_hit = trace_static_scene_vis(origin, dir, max_distance, through_water);
    let dyn_limit = select(max_distance, static_hit.distance, static_hit.hit);
    let dyn_hit = trace_dynamic_bodies(origin, dir, dyn_limit, BODY_PICK);
    if (dyn_hit.hit) {
        return dyn_hit;
    }
    return static_hit;
}

// Use the same optical depth for local emitters, the sun and sky.
fn shadow_extinction(material: u32, opacity: f32, canopy_scale: f32) -> vec3<f32> {
    if (is_liquid_water(material)) {
        return water_extinction();
    }
    if (is_crystal(material)) {
        return crystal_extinction(material);
    }
    let absorption = material_absorption_of(material);
    if (material_is_porous_foliage(material)) {
        return canopy_extinction(absorption, opacity) * canopy_scale;
    }
    return select(vec3<f32>(opacity * 0.85), absorption, any(absorption > vec3<f32>(1e-5)));
}

/// Physical RGB shadow transmittance through static terrain, porous 3D foliage
/// clusters, translucent media (glass/ice/water), and shadow-casting dynamic bodies.
/// When `detailed_foliage` is false (e.g. half-res volumetric shafts or diffuse sky
/// probes), foliage uses analytic Beer-Lambert canopy extinction without micro-DDA.
fn trace_shadow_transmittance_impl(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
    detailed_foliage: bool,
    coarse_lod: bool,
) -> vec3<f32> {
    var moving = vec3<f32>(1.0);
    if (!coarse_lod) {
        moving = dynamic_transmittance(origin, dir, max_distance, detailed_foliage);
        if (!any(moving > vec3<f32>(0.0))) {
            return vec3<f32>(0.0);
        }
    }
    if (scene_is_empty()) {
        return moving;
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = occupied_min();
    let aabb_max_i = occupied_max();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return moving;
    }
    let t_limit = scene_box.t_exit;
    let stop = sky_exit(origin, dir, t_limit);
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();
    var optical_depth = vec3<f32>(0.0);
    var detailed_foliage_voxels = 0u;
    let max_steps = select(96u, 32u, coarse_lod);

    for (var i = 0u; i < max_steps; i += 1u) {
        let min_lod = select(
            select(lod_for_distance(t), SCENE_LOD_L1, t > 24.0),
            select(SCENE_LOD_L2, SCENE_LOD_L1, t > 8.0),
            coarse_lod,
        );
        var sample = sample_volume(voxel, &cache, min_lod);

        // Fast-out on opaque occluders before computing exit planes.
        var opacity = 0.0;
        if (sample.material != 0u) {
            if (detailed_foliage && material_is_porous_foliage(sample.material) && min_lod == SCENE_LOD_L2) {
                sample.skip = 1;
            }
            opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99 && sample.fill >= 1.0) {
                return vec3<f32>(0.0);
            }
        }

        // L1 resolves to a single medium throughout a 4 m cell.
        let span = max(sample.skip, select(1, SCENE_LEAF_AXIS, min_lod == SCENE_LOD_L1 && sample.fill == 1.0));
        let cell = voxel & vec3<i32>(~(span - 1));
        let crossing = cell_exit(cell, span, origin_cell, origin_frac, dir, inv_dir);

        if (sample.material != 0u) {
            let step_m = occupied_distance(sample.fill, voxel, vec3<f32>(origin_cell - voxel) + origin_frac,
                                           dir, t, min(crossing.distance, t_limit));
            if (opacity >= 0.99 && step_m > 0.0) {
                return vec3<f32>(0.0);
            }
            let is_foliage = material_is_porous_foliage(sample.material);
            if (
                detailed_foliage
                    && is_foliage
                    && detailed_foliage_voxels < 2u
                    && t < FOLIAGE_SHADOW_DETAIL_MAX_DIST
                    && min_lod == SCENE_LOD_L2
            ) {
                detailed_foliage_voxels += 1u;
                optical_depth += foliage_optical_depth(
                    voxel,
                    origin_cell,
                    origin_frac,
                    dir,
                    inv_dir,
                    t,
                    t_limit,
                    sample.material,
                );
            } else {
                optical_depth += step_m * shadow_extinction(sample.material, opacity, 1.0);
            }
            // Beer-Lambert: defer the exponential until the entire path is known.
            if (all(optical_depth > vec3<f32>(-log(select(0.005, 0.02, coarse_lod))))) {
                return vec3<f32>(0.0);
            }
        }

        t = max(t, crossing.distance);
        if (t >= stop) {
            break;
        }
        voxel = adjacent_voxel(cell, span, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    return moving * exp(-optical_depth);
}

/// Physical RGB shadow transmittance with near-field porous 3D foliage dappling.
fn trace_shadow_transmittance(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> vec3<f32> {
    return trace_shadow_transmittance_impl(origin, dir, max_distance, true, false);
}

/// Fast static-only RGB shadow transmittance using analytic Beer-Lambert canopy
/// extinction and porosity-calibrated L1 stepping beyond 12 m (max 24 steps).
fn trace_shadow_transmittance_coarse(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
) -> vec3<f32> {
    return trace_static_optics(origin, dir, max_distance, 24u, 12.0, -log(0.005));
}

// Secondary illumination of a moving surface includes the rest of the body.
fn bounce_visibility(body_index: u32, origin: vec3<f32>, dir: vec3<f32>, limit: f32) -> vec3<f32> {
    let tr = trace_shadow_transmittance_coarse(origin, dir, limit);
    if (body_index != SCENE_NO_BODY && any(tr > vec3<f32>(0.0))) {
        return tr * dynamic_transmittance(origin, dir, limit, false);
    }
    return tr;
}

// Volumetric shafts use the same extinction law over a shorter detailed path.
fn trace_shadow_transmittance_volumetric(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
) -> vec3<f32> {
    return trace_static_optics(origin, dir, max_distance, 16u, 6.0, -log(0.02));
}

// Offset by half a millimetre near the origin, or the next representable
// coordinate at large radii. A centimetre bias would cross a thin film.
fn offset_interface(p: vec3<f32>, side: vec3<f32>) -> vec3<f32> {
    return p + side * max(vec3<f32>(0.0005), abs(p) * 6e-8);
}

// Preserve metre detail to the far end of the segment.
fn trace_segment_transmittance(origin: vec3<f32>, dir: vec3<f32>, dist: f32) -> vec3<f32> {
    let steps = segment_cell_limit(dir * dist);
    return trace_static_optics(origin, dir, dist, steps, dist, -log(0.005));
}

fn trace_static_optics(
    origin: vec3<f32>, dir: vec3<f32>, max_distance: f32,
    max_steps: u32, detail_range: f32, opaque_depth: f32,
) -> vec3<f32> {
    if (scene_is_empty()) {
        return vec3<f32>(1.0);
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = occupied_min();
    let aabb_max_i = occupied_max();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let slopes = ray_slopes(dir);
    let scene_box = intersect_aabb(slopes.slabs, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return vec3<f32>(1.0);
    }
    let t_limit = scene_box.t_exit;
    let stop = sky_exit(origin, dir, t_limit);
    let inv_dir = slopes.cells;
    var t = scene_box.t_enter;
    var voxel = origin_cell;
    if (t > 0.0) {
        voxel = clamp(
            origin_cell + vec3<i32>(floor(origin_frac + dir * (t + 1e-3))),
            aabb_min_i,
            aabb_max_i - vec3<i32>(1, 1, 1),
        );
    }
    var cache = empty_chunk_cache();
    var optical_depth = vec3<f32>(0.0);

    for (var i = 0u; i < max_steps; i += 1u) {
        let min_lod = select(SCENE_LOD_L2, SCENE_LOD_L1, t > detail_range);
        let sample = sample_volume(voxel, &cache, min_lod);

        var opacity = 0.0;
        if (sample.material != 0u) {
            opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99 && sample.fill >= 1.0) {
                return vec3<f32>(0.0);
            }
        }

        // L1 resolves to a single medium throughout a 4 m cell.
        let span = max(sample.skip, select(1, SCENE_LEAF_AXIS, min_lod == SCENE_LOD_L1 && sample.fill == 1.0));
        let cell = voxel & vec3<i32>(~(span - 1));
        let crossing = cell_exit(cell, span, origin_cell, origin_frac, dir, inv_dir);

        if (sample.material != 0u) {
            let step_m = occupied_distance(sample.fill, voxel, vec3<f32>(origin_cell - voxel) + origin_frac,
                                           dir, t, min(crossing.distance, t_limit));
            if (opacity >= 0.99 && step_m > 0.0) {
                return vec3<f32>(0.0);
            }
            let foliage_scale = select(1.0, 0.38, min_lod == SCENE_LOD_L1);
            optical_depth += step_m * shadow_extinction(sample.material, opacity, foliage_scale);
            if (all(optical_depth > vec3<f32>(opaque_depth))) {
                return vec3<f32>(0.0);
            }
        }

        t = max(t, crossing.distance);
        if (t >= stop) {
            break;
        }
        voxel = adjacent_voxel(cell, span, origin_frac + dir * t, origin_cell, crossing.normal);
    }

    return exp(-optical_depth);
}

/// Binary shadow visibility wrapper for legacy callers.
fn trace_shadow(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> bool {
    let tr = trace_shadow_transmittance_coarse(origin, dir, max_distance);
    return max(max(tr.r, tr.g), tr.b) < 0.5;
}

fn face_id(normal: vec3<i32>) -> u32 {
    if (normal.x > 0) { return 0u; }
    if (normal.x < 0) { return 1u; }
    if (normal.y > 0) { return 2u; }
    if (normal.y < 0) { return 3u; }
    if (normal.z > 0) { return 4u; }
    return 5u;
}
