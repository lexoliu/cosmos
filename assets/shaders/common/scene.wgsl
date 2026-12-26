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
// S64 header word (vec2<u32>):
//   x[0..8]      root_mask (8 bits, one per 16^3 octant)
//   x[8..12]     branch_count (0..=8)
//   x[12..24]    leaf_count (0..=512)
//   x[24..26]    stored_lod (0 = L2, 1 = L1, 2 = L0)
//   y[0..16]     chunk dominant MaterialId
//
// WGSL has no 64-bit integers, so S64 words are carried as a vec2<u32> of
// (low, high) halves and the bit arithmetic is split by hand.

@group(0) @binding(1) var<storage, read> scene_words: array<u32>;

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

const SCENE_NO_BODY: u32 = 0xFFFFFFFFu;
const DYNAMIC_BODY_FLAG_ACTIVE: u32 = 1u;
const DYNAMIC_BODY_FLAG_CAST_SHADOWS: u32 = 2u;
const DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS: u32 = 4u;
const DYNAMIC_BODY_FLAG_MULTI_CHUNK: u32 = 8u;

const BVH_NODE_EMPTY: u32 = 0u;
const BVH_NODE_INTERIOR: u32 = 1u;
const BVH_NODE_LEAF: u32 = 2u;

const DYN_MAX_STEPS: u32 = 256u;

const SCENE_ROOT_CHILD_AXIS: i32 = 16;
const SCENE_LEAF_AXIS: i32 = 4;
const SCENE_CHUNK_AXIS: i32 = 32;
const SCENE_NO_CHUNK: u32 = 0xFFFFFFFFu;
const SCENE_UNCACHED: u32 = 0xFFFFFFFEu;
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

fn scene_aabb_min_i() -> vec3<i32> {
    return vec3<i32>(i32(scene_words[4]), i32(scene_words[5]), i32(scene_words[6]));
}

fn scene_aabb_max_i() -> vec3<i32> {
    return vec3<i32>(i32(scene_words[7]), i32(scene_words[8]), i32(scene_words[9]));
}

/// One S64 word as (low, high). Must match `SceneView::s64_word`.
fn s64_word(index: u32) -> vec2<u32> {
    let base = scene_payload_base() + index * 2u;
    return vec2<u32>(scene_words[base], scene_words[base + 1u]);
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
}

/// Compact 4-register chunk lookup cache for a marching ray.
/// Keeps register pressure minimal for high Turing/RDNA/Apple SM occupancy.
struct ChunkCache {
    coord: vec3<i32>,
    offset: u32,
}

fn empty_chunk_cache() -> ChunkCache {
    return ChunkCache(vec3<i32>(0, 0, 0), SCENE_UNCACHED);
}

/// Payload offset for the chunk containing `world`, caching the last lookup
/// across steps inside the same 32^3 chunk.
fn cached_payload_offset(world: vec3<i32>, cache: ptr<function, ChunkCache>) -> u32 {
    let coord = scene_chunk_of(world);
    if ((*cache).offset == SCENE_UNCACHED || any(coord != (*cache).coord)) {
        (*cache).coord = coord;
        (*cache).offset = chunk_payload_offset(coord);
    }
    return (*cache).offset;
}

/// Decode one sample of a resident chunk at `max(stored_lod, min_lod)`.
/// Uses unsigned bit shifts/masks on `local in [0, 31]^3` and single-word
/// `scene_words` fetches wherever only one 32-bit half is needed.
fn sample_chunk_lod(offset: u32, local: vec3<i32>, min_lod: u32) -> SceneSample {
    let pbase = scene_payload_base();
    let hx = scene_words[pbase + offset * 2u];
    let root_mask = hx & 0xFFu;
    let branch_count = (hx >> 8u) & 0xFu;
    let leaf_count = (hx >> 12u) & 0xFFFu;
    let stored_lod = (hx >> 24u) & 0x3u;
    let effective_lod = max(stored_lod, min_lod);

    let lx = u32(local.x);
    let ly = u32(local.y);
    let lz = u32(local.z);
    let root_index = (lx >> 4u) | ((ly >> 4u) << 1u) | ((lz >> 4u) << 2u);
    if ((root_mask & (1u << root_index)) == 0u) {
        return SceneSample(0u, SCENE_ROOT_CHILD_AXIS);
    }

    if (effective_lod >= SCENE_LOD_L0) {
        var mat = 0u;
        if (stored_lod == SCENE_LOD_L0) {
            let word = s64_word(offset + 1u + (root_index >> 2u));
            mat = extract_u16_lane(word, root_index & 3u);
        } else {
            let root_prefix = (1u << root_index) - 1u;
            let branch_rank = countOneBits(root_mask & root_prefix);
            mat = scene_words[pbase + (offset + 1u + (branch_rank << 1u) + 1u) * 2u + 1u] & 0xFFFFu;
        }
        if (mat == 0u) {
            return SceneSample(0u, SCENE_ROOT_CHILD_AXIS);
        }
        return SceneSample(mat, 1);
    }

    let root_prefix = (1u << root_index) - 1u;
    let branch_rank = countOneBits(root_mask & root_prefix);

    let branch_word = offset + 1u + (branch_rank << 1u);
    let branch_addr = pbase + branch_word * 2u;
    let branch_mask = vec2<u32>(scene_words[branch_addr], scene_words[branch_addr + 1u]);

    let leaf_index = i32(((lx & 15u) >> 2u) | (((ly & 15u) >> 2u) << 2u) | (((lz & 15u) >> 2u) << 4u));
    if (!test_bit64(branch_mask, leaf_index)) {
        return SceneSample(0u, SCENE_LEAF_AXIS);
    }
    let leaf_base = scene_words[branch_addr + 2u];
    let leaf_rank = rank64(branch_mask, leaf_index);
    let leaves_start = offset + 1u + (branch_count << 1u);

    if (effective_lod == SCENE_LOD_L1) {
        var mat = 0u;
        if (stored_lod == SCENE_LOD_L1) {
            let global_leaf = leaf_base + leaf_rank;
            let word = s64_word(leaves_start + (global_leaf >> 2u));
            mat = extract_u16_lane(word, global_leaf & 3u);
        } else {
            mat = scene_words[pbase + (leaves_start + leaf_base + leaf_rank) * 2u + 1u] & 0xFFFFu;
        }
        if (mat == 0u) {
            return SceneSample(0u, SCENE_LEAF_AXIS);
        }
        return SceneSample(mat, 1);
    }

    let desc_addr = pbase + (leaves_start + leaf_base + leaf_rank) * 2u;
    let desc_hi = scene_words[desc_addr + 1u];
    let desc_lo = scene_words[desc_addr];
    if ((desc_hi & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
        let mat = desc_lo & 0xFFFFu;
        // A whole uniform water leaf is one continuous optical medium.
        return SceneSample(mat, select(1, SCENE_LEAF_AXIS, mat == params.water_material_id));
    }

    let payload_start = leaves_start + leaf_count;
    let voxel_index = (lx & 3u) | ((ly & 3u) << 2u) | ((lz & 3u) << 4u);
    let u32_word = scene_words[pbase + (payload_start + desc_lo + (voxel_index >> 2u)) * 2u + ((voxel_index >> 1u) & 1u)];
    let material = (u32_word >> ((voxel_index & 1u) * 16u)) & 0xFFFFu;
    return SceneSample(material, 1);
}

/// Decode one voxel of a resident chunk at its finest stored detail.
fn sample_chunk(offset: u32, local: vec3<i32>) -> SceneSample {
    return sample_chunk_lod(offset, local, SCENE_LOD_L2);
}

/// Sample the scene at a world voxel with LOD floor `min_lod`, reusing `cache`.
fn sample_scene_cached_lod(
    world: vec3<i32>,
    cache: ptr<function, ChunkCache>,
    min_lod: u32,
) -> SceneSample {
    if (scene_is_empty()) {
        return SceneSample(0u, SCENE_CHUNK_AXIS);
    }
    let offset = cached_payload_offset(world, cache);
    if (offset == SCENE_NO_CHUNK) {
        return SceneSample(0u, SCENE_CHUNK_AXIS);
    }
    let local = world & vec3<i32>(SCENE_CHUNK_AXIS - 1);
    return sample_chunk_lod(offset, local, min_lod);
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
        return SceneSample(0u, SCENE_ROOT_CHILD_AXIS);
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
        return SceneSample(0u, SCENE_LEAF_AXIS);
    }
    let leaf_rank = rank64(branch_mask, leaf_index);
    let leaves_start = offset + 1u + branch_count * 2u;
    let descriptor = dyn_s64_word(leaves_start + leaf_base + leaf_rank);
    if ((descriptor.y & SCENE_UNIFORM_LEAF_FLAG_HI) != 0u) {
        return SceneSample(descriptor.x & 0xFFFFu, 1);
    }

    let payload_start = leaves_start + leaf_count;
    let voxel_index = (local.x % SCENE_LEAF_AXIS)
        + (local.y % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS
        + (local.z % SCENE_LEAF_AXIS) * SCENE_LEAF_AXIS * SCENE_LEAF_AXIS;
    let word = dyn_s64_word(payload_start + descriptor.x + u32(voxel_index / 4));
    let material = extract_u16_lane(word, u32(voxel_index % 4));
    if (material == 0u) {
        return SceneSample(0u, 1);
    }
    return SceneSample(material, 1);
}

/// Sample a voxel inside a dynamic body's local grid (single-chunk fast path or
/// O(1) dense 3D chunk offset table for multi-chunk bodies).
fn sample_dynamic_body_voxel(body: DynamicBodyGpu, local_voxel: vec3<i32>) -> SceneSample {
    let chunk_coord = scene_chunk_of(local_voxel);
    let rel_chunk = chunk_coord - body.chunk_min_id.xyz;
    let dims = vec3<i32>(body.grid_dims_flags.xyz);
    if (any(rel_chunk < vec3<i32>(0, 0, 0)) || any(rel_chunk >= dims)) {
        return SceneSample(0u, SCENE_CHUNK_AXIS);
    }

    var chunk_offset = body.payload_meta.x;
    if ((body.grid_dims_flags.w & DYNAMIC_BODY_FLAG_MULTI_CHUNK) != 0u) {
        let slot = u32(rel_chunk.x + rel_chunk.y * dims.x + rel_chunk.z * dims.x * dims.y);
        let biased = dynamic_s64_words[body.payload_meta.x * 2u + slot];
        if (biased == 0u) {
            return SceneSample(0u, SCENE_CHUNK_AXIS);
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

fn intersect_aabb(
    ro: vec3<f32>,
    rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_max: f32,
) -> AabbHit {
    var t_min = -1e30;
    var t_hi = t_max;
    var normal = vec3<i32>(0, 0, 0);

    if (abs(rd.x) < 1e-8) {
        if (ro.x < bmin.x || ro.x > bmax.x) {
            return AabbHit(false, 0.0, 0.0, vec3<i32>(0, 0, 0));
        }
    } else {
        let inv_x = 1.0 / rd.x;
        let a = (bmin.x - ro.x) * inv_x;
        let b = (bmax.x - ro.x) * inv_x;
        let t0 = min(a, b);
        let t1 = max(a, b);
        if (t0 > t_min) {
            t_min = t0;
            normal = vec3<i32>(select(1, -1, rd.x > 0.0), 0, 0);
        }
        t_hi = min(t_hi, t1);
    }

    if (abs(rd.y) < 1e-8) {
        if (ro.y < bmin.y || ro.y > bmax.y) {
            return AabbHit(false, 0.0, 0.0, vec3<i32>(0, 0, 0));
        }
    } else {
        let inv_y = 1.0 / rd.y;
        let a = (bmin.y - ro.y) * inv_y;
        let b = (bmax.y - ro.y) * inv_y;
        let t0 = min(a, b);
        let t1 = max(a, b);
        if (t0 > t_min) {
            t_min = t0;
            normal = vec3<i32>(0, select(1, -1, rd.y > 0.0), 0);
        }
        t_hi = min(t_hi, t1);
    }

    if (abs(rd.z) < 1e-8) {
        if (ro.z < bmin.z || ro.z > bmax.z) {
            return AabbHit(false, 0.0, 0.0, vec3<i32>(0, 0, 0));
        }
    } else {
        let inv_z = 1.0 / rd.z;
        let a = (bmin.z - ro.z) * inv_z;
        let b = (bmax.z - ro.z) * inv_z;
        let t0 = min(a, b);
        let t1 = max(a, b);
        if (t0 > t_min) {
            t_min = t0;
            normal = vec3<i32>(0, 0, select(1, -1, rd.z > 0.0));
        }
        t_hi = min(t_hi, t1);
    }

    if (t_hi < max(t_min, 0.0)) {
        return AabbHit(false, 0.0, 0.0, vec3<i32>(0, 0, 0));
    }
    return AabbHit(true, max(t_min, 0.0), t_hi, normal);
}

/// Transform a camera-relative ray into `body`'s local S64 space and march its
/// hierarchical voxel tree up to `best_t`.
fn trace_single_dynamic_body(
    body_index: u32,
    body: DynamicBodyGpu,
    ray_origin_rel: vec3<f32>,
    dir: vec3<f32>,
    best_t: f32,
) -> RayHit {
    let scale = select(1.0, body.local_aabb_min.w, body.local_aabb_min.w > 1e-4);
    let inv_scale = 1.0 / scale;
    let rel = ray_origin_rel - body.pos_rel_radius.xyz;
    let local_origin = quat_rotate(body.inv_rotation, rel) * inv_scale;
    let local_dir = quat_rotate(body.inv_rotation, dir);
    let best_t_local = best_t * inv_scale;
    let lmin = body.local_aabb_min.xyz;
    let lmax = body.local_aabb_max.xyz;
    let aabb = intersect_aabb(local_origin, local_dir, lmin, lmax, best_t_local);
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
    let step_sign = vec3<i32>(
        axis_sign(local_dir.x),
        axis_sign(local_dir.y),
        axis_sign(local_dir.z),
    );
    var normal = aabb.entry_normal;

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
        if (sample.material != 0u) {
            var hit_local_normal = normal;
            if (hit_local_normal.x == 0 && hit_local_normal.y == 0 && hit_local_normal.z == 0) {
                let ad = abs(local_dir);
                if (ad.x >= ad.y && ad.x >= ad.z) {
                    hit_local_normal = vec3<i32>(-step_sign.x, 0, 0);
                } else if (ad.y >= ad.z) {
                    hit_local_normal = vec3<i32>(0, -step_sign.y, 0);
                } else {
                    hit_local_normal = vec3<i32>(0, 0, -step_sign.z);
                }
            }
            let world_normal = normalize(quat_rotate(body.rotation, vec3<f32>(hit_local_normal)));
            return RayHit(
                true,
                voxel,
                hit_local_normal,
                world_normal,
                t * scale,
                sample.material,
                body_index,
            );
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(local_dir.x) > 1e-6) {
            let bound = select(f32(cell.x), f32(cell.x + sample.skip), local_dir.x > 0.0);
            t_axis.x = (bound - local_origin.x) / local_dir.x;
        }
        if (abs(local_dir.y) > 1e-6) {
            let bound = select(f32(cell.y), f32(cell.y + sample.skip), local_dir.y > 0.0);
            t_axis.y = (bound - local_origin.y) / local_dir.y;
        }
        if (abs(local_dir.z) > 1e-6) {
            let bound = select(f32(cell.z), f32(cell.z + sample.skip), local_dir.z > 0.0);
            t_axis.z = (bound - local_origin.z) / local_dir.z;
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

        t = max(t_next, t + 1e-4);
        if (t >= t_limit) {
            break;
        }
    }

    return scene_ray_miss();
}

/// Traverse the flat BVH of active dynamic bodies front-to-back, returning the
/// closest hit strictly within `max_distance` (or the first hit if `any_hit`).
fn trace_dynamic_bodies(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
    required_flags: u32,
    any_hit: bool,
) -> RayHit {
    if ((params.target_voxel_active & 2u) == 0u) {
        return scene_ray_miss();
    }
    if (arrayLength(&dynamic_bvh_nodes) == 0u || dynamic_bvh_nodes[0].node_info.z == BVH_NODE_EMPTY) {
        return scene_ray_miss();
    }

    let ray_origin_rel = origin - scene_camera_origin();
    var best = scene_ray_miss();
    var best_t = max_distance;

    var stack: array<u32, 16>;
    stack[0] = 0u;
    var sp = 1u;

    while (sp > 0u) {
        sp -= 1u;
        let node = dynamic_bvh_nodes[stack[sp]];
        let box_hit = intersect_aabb(
            ray_origin_rel,
            dir,
            node.aabb_min.xyz,
            node.aabb_max.xyz,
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
                let hit = trace_single_dynamic_body(body_idx, body, ray_origin_rel, dir, best_t);
                if (hit.hit) {
                    best = hit;
                    best_t = hit.distance;
                    if (any_hit) {
                        return best;
                    }
                }
            }
        } else if (node.node_info.z == BVH_NODE_INTERIOR) {
            let left_idx = node.node_info.x;
            let right_idx = node.node_info.y;
            let left = dynamic_bvh_nodes[left_idx];
            let right = dynamic_bvh_nodes[right_idx];
            let hl = intersect_aabb(
                ray_origin_rel,
                dir,
                left.aabb_min.xyz,
                left.aabb_max.xyz,
                best_t,
            );
            let hr = intersect_aabb(
                ray_origin_rel,
                dir,
                right.aabb_min.xyz,
                right.aabb_max.xyz,
                best_t,
            );
            if (hl.hit && hr.hit) {
                if (hl.t_enter <= hr.t_enter) {
                    if (sp < 16u) { stack[sp] = right_idx; sp += 1u; }
                    if (sp < 16u) { stack[sp] = left_idx; sp += 1u; }
                } else {
                    if (sp < 16u) { stack[sp] = left_idx; sp += 1u; }
                    if (sp < 16u) { stack[sp] = right_idx; sp += 1u; }
                }
            } else if (hl.hit) {
                if (sp < 16u) { stack[sp] = left_idx; sp += 1u; }
            } else if (hr.hit) {
                if (sp < 16u) { stack[sp] = right_idx; sp += 1u; }
            }
        }
    }

    return best;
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

/// Smooth traveling wind displacement (metres) for porous foliage clusters at
/// continuous world position `p` and simulation time `time_s`.
/// Coupled to the active planet's wind vector (`params.wind_x/z/strength`);
/// exact zero in vacuum or at `time_s <= 0.0`.
fn foliage_wind_offset_at(p: vec3<f32>, time_s: f32) -> vec3<f32> {
    let strength = params.wind_strength;
    if (time_s <= 0.0 || strength <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let w_raw = vec2<f32>(params.wind_x, params.wind_z);
    let w_len = length(w_raw);
    let w_dir = select(vec2<f32>(0.90, 0.436), w_raw / max(w_len, 1e-4), w_len > 1e-4);
    let w_perp = vec2<f32>(-w_dir.y, w_dir.x);

    let along = dot(p.xz, w_dir);
    let across = dot(p.xz, w_perp);
    // Traveling low-frequency wind gust envelope across the forest canopy.
    let gust = 0.65 + 0.35 * sin(time_s * 0.55 - along * 0.08 + across * 0.04);
    let amp = strength * gust;

    let phase_sway = time_s * 2.0 - along * 0.42 + p.y * 0.24;
    let phase_flutter = time_s * 3.8 + p.x * 1.15 - p.z * 0.95 + p.y * 0.72;
    let sway_along = (sin(phase_sway) * 0.16 + sin(phase_flutter) * 0.05) * amp;
    let sway_across = (cos(phase_sway * 0.87 + 1.2) * 0.08 + cos(phase_flutter * 1.13) * 0.035) * amp;
    let sway_y = sin(phase_sway * 1.35 + 0.6) * 0.035 * amp;

    let horiz = w_dir * sway_along + w_perp * sway_across;
    return vec3<f32>(horiz.x, sway_y, horiz.y);
}

/// Fast branchless continuous 3D gyroid-like foliage cluster occupancy at wind-advected
/// world-space position `p`. Adjacent leaf voxels share continuous clusters with real
/// air gaps and smooth swaying silhouettes/shadows at ~10x lower ALU cost than 3D value noise.
fn foliage_micro_solid_at(p: vec3<f32>, threshold: f32) -> bool {
    let a1 = p * 0.65;
    let g1 = dot(foliage_tri3(a1), foliage_tri3(a1.yzx + vec3<f32>(0.25, 0.37, 0.19)));
    let a2 = p * 1.40 + vec3<f32>(0.31, 0.67, 0.13);
    let g2 = dot(foliage_tri3(a2), foliage_tri3(a2.zxy + vec3<f32>(0.41, 0.17, 0.59)));
    let density = (g1 * 0.68 + g2 * 0.32) * 0.25 + 0.5;
    return density >= threshold;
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
    let v_wrap = vec3<f32>(voxel & vec3<i32>(511));
    let wind_off = foliage_wind_offset_at(v_wrap + vec3<f32>(0.5), params.time_s);
    var p = v_wrap + (vec3<f32>(sub) + vec3<f32>(0.5)) * inv_sub - wind_off;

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

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t_curr = max(t_axis.x, t_curr);
            if (t_curr > max_distance) {
                break;
            }
            t_axis.x += t_delta.x;
            sub.x += step_sign.x;
            p.x += step_p.x;
            sub_n = vec3<i32>(-step_sign.x, 0, 0);
            if (sub.x < 0 || sub.x >= FOLIAGE_SUB_RES) {
                break;
            }
        } else if (t_axis.y <= t_axis.z) {
            t_curr = max(t_axis.y, t_curr);
            if (t_curr > max_distance) {
                break;
            }
            t_axis.y += t_delta.y;
            sub.y += step_sign.y;
            p.y += step_p.y;
            sub_n = vec3<i32>(0, -step_sign.y, 0);
            if (sub.y < 0 || sub.y >= FOLIAGE_SUB_RES) {
                break;
            }
        } else {
            t_curr = max(t_axis.z, t_curr);
            if (t_curr > max_distance) {
                break;
            }
            t_axis.z += t_delta.z;
            sub.z += step_sign.z;
            p.z += step_p.z;
            sub_n = vec3<i32>(0, 0, -step_sign.z);
            if (sub.z < 0 || sub.z >= FOLIAGE_SUB_RES) {
                break;
            }
        }
    }

    return scene_ray_miss();
}

/// March a shadow ray through a 4x4x4 porous foliage voxel, returning RGB
/// Beer-Lambert transmittance across the solid leaf clusters intersected
/// (`vec3(1.0)` when the ray passes entirely through open air gaps).
fn trace_foliage_voxel_shadow_transmittance(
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

    let v_wrap = vec3<f32>(voxel & vec3<i32>(511));
    let wind_off = foliage_wind_offset_at(v_wrap + vec3<f32>(0.5), params.time_s);
    var p = v_wrap + (vec3<f32>(sub) + vec3<f32>(0.5)) * inv_sub - wind_off;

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
        let t_next = max(min(t_axis.x, min(t_axis.y, t_axis.z)), t_curr);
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

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t_axis.x += t_delta.x;
            sub.x += step_sign.x;
            p.x += step_p.x;
            if (sub.x < 0 || sub.x >= FOLIAGE_SHADOW_SUB_RES) {
                break;
            }
        } else if (t_axis.y <= t_axis.z) {
            t_axis.y += t_delta.y;
            sub.y += step_sign.y;
            p.y += step_p.y;
            if (sub.y < 0 || sub.y >= FOLIAGE_SHADOW_SUB_RES) {
                break;
            }
        } else {
            t_axis.z += t_delta.z;
            sub.z += step_sign.z;
            p.z += step_p.z;
            if (sub.z < 0 || sub.z >= FOLIAGE_SHADOW_SUB_RES) {
                break;
            }
        }
    }

    if (solid_dist <= 1e-5) {
        return vec3<f32>(1.0);
    }
    let sigma = material_absorption_of(material) * 3.0 + vec3<f32>(2.4);
    return exp(-solid_dist * sigma);
}

/// Hierarchical LOD-aware ray march across static L2 (<= 256 m), L1 (<= 1 km),
/// and L0 (<= 4 km) S64 chunks using exact integer-cell plane stepping.
/// When `gi_fast_lod` is true, distances beyond 16 m step in 4 m L1 macro-voxels
/// to slash divergent secondary-bounce ray tails with zero near-field GI loss.
fn trace_static_scene_impl(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
    porous_foliage: bool,
    gi_fast_lod: bool,
) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
    let max_steps = select(SCENE_MAX_STEPS, 32u, gi_fast_lod);

    for (var i = 0u; i < max_steps; i += 1u) {
        let min_lod = select(
            lod_for_distance(t),
            select(SCENE_LOD_L2, SCENE_LOD_L1, t > 8.0),
            gi_fast_lod,
        );
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);
        if (sample.material != 0u) {
            if (
                porous_foliage
                    && t < FOLIAGE_DETAIL_MAX_DIST
                    && min_lod == SCENE_LOD_L2
                    && material_is_porous_foliage(sample.material)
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
            } else if (
                gi_fast_lod
                    && t < FOLIAGE_DETAIL_MAX_DIST
                    && material_is_porous_foliage(sample.material)
            ) {
                // Skip self-intersection when a GI ray launches from a micro-leaf
                // surface inside its own 1 m porous leaf voxel (`i == 0u`); for
                // subsequent leaf voxels, a single-sample porosity test lets ~45%
                // of diffuse hemisphere rays reach the sky with zero micro-DDA cost.
                if (i > 0u) {
                    let v_wrap = vec3<f32>(voxel & vec3<i32>(511));
                    let p_mid = v_wrap + fract(origin_frac + dir * (t + 0.45));
                    let threshold = foliage_threshold_for_opacity(material_opacity_of(sample.material));
                    if (foliage_micro_solid_at(p_mid, threshold)) {
                        var hit_n = normal;
                        if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                            hit_n = default_face_normal(dir, step_sign);
                        }
                        return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
                    }
                }
            } else {
                var hit_n = normal;
                if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                    hit_n = default_face_normal(dir, step_sign);
                }
                return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
            }
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(-step_sign.x, 0, 0);
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, -step_sign.y, 0);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, 0, -step_sign.z);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return scene_ray_miss();
}

/// Visual ray march across static chunks with 3D porous foliage clusters.
fn trace_static_scene(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    return trace_static_scene_impl(origin, dir, max_distance, true, false);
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
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return false;
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
            return true;
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return false;
}

/// Static-only fast GI bounce/visibility ray march (`<= 8 m` L2, `> 8 m` L1,
/// max 32 steps). Dedicated function so `gi.wgsl` never compiles dynamic-body
/// BVH traversal or porous foliage micro-DDA/wind trig into its register file.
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
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
        if (sample.material != 0u) {
            if (t < FOLIAGE_DETAIL_MAX_DIST && material_is_porous_foliage(sample.material)) {
                if (i > 0u) {
                    let v_wrap = vec3<f32>(voxel & vec3<i32>(511));
                    let p_mid = v_wrap + fract(origin_frac + dir * (t + 0.45));
                    let threshold = foliage_threshold_for_opacity(material_opacity_of(sample.material));
                    if (foliage_micro_solid_at(p_mid, threshold)) {
                        var hit_n = normal;
                        if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                            hit_n = default_face_normal(dir, step_sign);
                        }
                        return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
                    }
                }
            } else {
                var hit_n = normal;
                if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                    hit_n = default_face_normal(dir, step_sign);
                }
                return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
            }
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(-step_sign.x, 0, 0);
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, -step_sign.y, 0);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, 0, -step_sign.z);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return scene_ray_miss();
}

/// Exact-L2 static visibility ray march for emissive voxel lights and whole-voxel
/// targeting. Dedicated function without foliage micro-DDA to keep shader register
/// pressure minimal in `restir_di.wgsl` and `gi.wgsl`.
fn trace_static_scene_vis(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    if (scene_is_empty()) {
        return scene_ray_miss();
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return scene_ray_miss();
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let step_sign = vec3<i32>(axis_sign(dir.x), axis_sign(dir.y), axis_sign(dir.z));
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
        if (sample.material != 0u) {
            var hit_n = normal;
            if (hit_n.x == 0 && hit_n.y == 0 && hit_n.z == 0) {
                hit_n = default_face_normal(dir, step_sign);
            }
            return RayHit(true, voxel, hit_n, vec3<f32>(hit_n), t, sample.material, SCENE_NO_BODY);
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(-step_sign.x, 0, 0);
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, -step_sign.y, 0);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            normal = vec3<i32>(0, 0, -step_sign.z);
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return scene_ray_miss();
}

/// Whole-voxel ray march across static chunks (used for player block targeting).
fn trace_static_scene_solid(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    return trace_static_scene_vis(origin, dir, max_distance);
}

/// Fast secondary-GI ray march: full 1 m L2 near-field (<= 8 m), 4 m L1 beyond.
fn trace_scene_gi(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    let static_hit = trace_static_scene_gi(origin, dir, max_distance);
    let dyn_limit = select(max_distance, static_hit.distance, static_hit.hit);
    let dyn_hit = trace_dynamic_bodies(
        origin,
        dir,
        dyn_limit,
        DYNAMIC_BODY_FLAG_ACTIVE,
        false,
    );
    if (dyn_hit.hit) {
        return dyn_hit;
    }
    return static_hit;
}

/// Unified scene ray march intersecting both static world chunks and rotated
/// dynamic VoxelBody instances, returning the closest hit.
fn trace_scene(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    let static_hit = trace_static_scene(origin, dir, max_distance);
    let dyn_limit = select(max_distance, static_hit.distance, static_hit.hit);
    let dyn_hit = trace_dynamic_bodies(
        origin,
        dir,
        dyn_limit,
        DYNAMIC_BODY_FLAG_ACTIVE,
        false,
    );
    if (dyn_hit.hit) {
        return dyn_hit;
    }
    return static_hit;
}

/// Whole-voxel scene ray march for interaction targeting so players target whole
/// leaf blocks reliably without clicking through sub-voxel foliage gaps.
fn trace_scene_solid(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> RayHit {
    let static_hit = trace_static_scene_solid(origin, dir, max_distance);
    let dyn_limit = select(max_distance, static_hit.distance, static_hit.hit);
    let dyn_hit = trace_dynamic_bodies(
        origin,
        dir,
        dyn_limit,
        DYNAMIC_BODY_FLAG_ACTIVE,
        false,
    );
    if (dyn_hit.hit) {
        return dyn_hit;
    }
    return static_hit;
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
    if (!coarse_lod) {
        let flags = DYNAMIC_BODY_FLAG_ACTIVE | DYNAMIC_BODY_FLAG_CAST_SHADOWS;
        if (trace_dynamic_bodies(origin, dir, max_distance, flags, true).hit) {
            return vec3<f32>(0.0);
        }
    }
    if (scene_is_empty()) {
        return vec3<f32>(1.0);
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return vec3<f32>(1.0);
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
    var transmittance = vec3<f32>(1.0);
    var detailed_foliage_voxels = 0u;
    let max_steps = select(96u, 32u, coarse_lod);

    for (var i = 0u; i < max_steps; i += 1u) {
        let min_lod = select(
            select(lod_for_distance(t), SCENE_LOD_L1, t > 24.0),
            select(SCENE_LOD_L2, SCENE_LOD_L1, t > 8.0),
            coarse_lod,
        );
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);

        // Fast-out on opaque occluders before computing exit planes.
        var opacity = 0.0;
        if (sample.material != 0u) {
            opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99) {
                return vec3<f32>(0.0);
            }
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (sample.material != 0u) {
            let is_foliage = material_is_porous_foliage(sample.material);
            if (
                detailed_foliage
                    && is_foliage
                    && detailed_foliage_voxels < 2u
                    && t < FOLIAGE_SHADOW_DETAIL_MAX_DIST
                    && min_lod == SCENE_LOD_L2
            ) {
                detailed_foliage_voxels += 1u;
                transmittance *= trace_foliage_voxel_shadow_transmittance(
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
                let t_exit = min(t_axis.x, min(t_axis.y, t_axis.z));
                let step_m = max(min(t_exit, t_limit) - t, 0.0);
                let abs_coeff = material_absorption_of(sample.material);
                let has_abs = any(abs_coeff > vec3<f32>(1e-5));
                let base_sigma = select(vec3<f32>(opacity * 0.85), abs_coeff, has_abs);
                let sigma = select(base_sigma, abs_coeff * 1.4 + vec3<f32>(0.85), is_foliage);
                transmittance *= exp(-step_m * sigma);
            }
            let trans_cut = select(0.005, 0.02, coarse_lod);
            if (max(max(transmittance.r, transmittance.g), transmittance.b) < trans_cut) {
                return vec3<f32>(0.0);
            }
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return transmittance;
}

/// Physical RGB shadow transmittance with near-field porous 3D foliage dappling.
fn trace_shadow_transmittance(origin: vec3<f32>, dir: vec3<f32>, max_distance: f32) -> vec3<f32> {
    return trace_shadow_transmittance_impl(origin, dir, max_distance, true, false);
}

/// Ultra-fast exact-L2 vertical `+Y` canopy transmittance probe (up to 8 m).
/// Replaces a full 3D DDA ray for `gi.wgsl`'s overhead sky probe on foliage
/// undersides: zero float divisions, zero AABB tests, exact L2 porosity.
fn trace_zenith_transmittance_8m(origin: vec3<f32>) -> vec3<f32> {
    if (scene_is_empty()) {
        return vec3<f32>(1.0);
    }
    let start = vec3<i32>(floor(origin));
    var y = start.y;
    let y_end = start.y + 8;
    var cache = empty_chunk_cache();
    var transmittance = vec3<f32>(1.0);
    for (var i = 0u; i < 8u; i += 1u) {
        if (y >= y_end) {
            break;
        }
        let sample = sample_scene_cached_lod(vec3<i32>(start.x, y, start.z), &cache, SCENE_LOD_L2);
        if (sample.material != 0u) {
            let opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99) {
                return vec3<f32>(0.0);
            }
            let is_foliage = material_is_porous_foliage(sample.material);
            let abs_coeff = material_absorption_of(sample.material);
            let has_abs = any(abs_coeff > vec3<f32>(1e-5));
            let base_sigma = select(vec3<f32>(opacity * 0.85), abs_coeff, has_abs);
            let sigma = select(base_sigma, abs_coeff * 1.4 + vec3<f32>(0.85), is_foliage);
            transmittance *= exp(-sigma);
            if (max(max(transmittance.r, transmittance.g), transmittance.b) < 0.005) {
                return vec3<f32>(0.0);
            }
            y += 1;
        } else {
            let align_mask = ~(sample.skip - 1);
            y = (y & align_mask) + sample.skip;
        }
    }
    return transmittance;
}

/// Fast static-only RGB shadow transmittance using analytic Beer-Lambert canopy
/// extinction and porosity-calibrated L1 stepping beyond 12 m (max 24 steps).
fn trace_shadow_transmittance_coarse(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
) -> vec3<f32> {
    if (scene_is_empty()) {
        return vec3<f32>(1.0);
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return vec3<f32>(1.0);
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
    var transmittance = vec3<f32>(1.0);

    for (var i = 0u; i < 24u; i += 1u) {
        let min_lod = select(SCENE_LOD_L2, SCENE_LOD_L1, t > 12.0);
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);

        var opacity = 0.0;
        if (sample.material != 0u) {
            opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99) {
                return vec3<f32>(0.0);
            }
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (sample.material != 0u) {
            let is_foliage = material_is_porous_foliage(sample.material);
            let t_exit = min(t_axis.x, min(t_axis.y, t_axis.z));
            let step_m = clamp(min(t_exit, t_limit) - t, 0.02, 4.0);
            let abs_coeff = material_absorption_of(sample.material);
            let has_abs = any(abs_coeff > vec3<f32>(1e-5));
            let base_sigma = select(vec3<f32>(opacity * 0.85), abs_coeff, has_abs);
            let foliage_scale = select(1.0, 0.38, min_lod == SCENE_LOD_L1);
            let sigma = select(base_sigma, (abs_coeff * 1.4 + vec3<f32>(0.85)) * foliage_scale, is_foliage);
            transmittance *= exp(-step_m * sigma);
            if (max(max(transmittance.r, transmittance.g), transmittance.b) < 0.005) {
                return vec3<f32>(0.0);
            }
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return transmittance;
}

/// Fast 16-step volumetric light-shaft shadow transmittance (L1 beyond 6 m,
/// porosity-calibrated for quarter-res god-rays).
fn trace_shadow_transmittance_volumetric(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_distance: f32,
) -> vec3<f32> {
    if (scene_is_empty()) {
        return vec3<f32>(1.0);
    }

    let origin_cell = vec3<i32>(floor(origin));
    let origin_frac = origin - vec3<f32>(origin_cell);
    let aabb_min_i = scene_aabb_min_i();
    let aabb_max_i = scene_aabb_max_i();
    let bmin_rel = vec3<f32>(aabb_min_i - origin_cell) - origin_frac;
    let bmax_rel = vec3<f32>(aabb_max_i - origin_cell) - origin_frac;
    let scene_box = intersect_aabb(vec3<f32>(0.0), dir, bmin_rel, bmax_rel, max_distance);
    if (!scene_box.hit) {
        return vec3<f32>(1.0);
    }
    let t_limit = min(max_distance, scene_box.t_exit + 0.05);
    let inv_dir = vec3<f32>(
        select(0.0, 1.0 / dir.x, abs(dir.x) > 1e-6),
        select(0.0, 1.0 / dir.y, abs(dir.y) > 1e-6),
        select(0.0, 1.0 / dir.z, abs(dir.z) > 1e-6),
    );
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
    var transmittance = vec3<f32>(1.0);

    for (var i = 0u; i < 16u; i += 1u) {
        let min_lod = select(SCENE_LOD_L2, SCENE_LOD_L1, t > 6.0);
        let sample = sample_scene_cached_lod(voxel, &cache, min_lod);

        var opacity = 0.0;
        if (sample.material != 0u) {
            opacity = material_opacity_of(sample.material);
            if (opacity >= 0.99) {
                return vec3<f32>(0.0);
            }
        }

        let align_mask = ~(sample.skip - 1);
        let cell = vec3<i32>(voxel.x & align_mask, voxel.y & align_mask, voxel.z & align_mask);
        let cell_max = cell + vec3<i32>(sample.skip - 1);

        var t_axis = vec3<f32>(1e30, 1e30, 1e30);
        if (abs(dir.x) > 1e-6) {
            let bound = select(cell.x, cell.x + sample.skip, dir.x > 0.0);
            t_axis.x = (f32(bound - origin_cell.x) - origin_frac.x) * inv_dir.x;
        }
        if (abs(dir.y) > 1e-6) {
            let bound = select(cell.y, cell.y + sample.skip, dir.y > 0.0);
            t_axis.y = (f32(bound - origin_cell.y) - origin_frac.y) * inv_dir.y;
        }
        if (abs(dir.z) > 1e-6) {
            let bound = select(cell.z, cell.z + sample.skip, dir.z > 0.0);
            t_axis.z = (f32(bound - origin_cell.z) - origin_frac.z) * inv_dir.z;
        }

        if (sample.material != 0u) {
            let is_foliage = material_is_porous_foliage(sample.material);
            let t_exit = min(t_axis.x, min(t_axis.y, t_axis.z));
            let step_m = clamp(min(t_exit, t_limit) - t, 0.02, 4.0);
            let abs_coeff = material_absorption_of(sample.material);
            let has_abs = any(abs_coeff > vec3<f32>(1e-5));
            let base_sigma = select(vec3<f32>(opacity * 0.85), abs_coeff, has_abs);
            let foliage_scale = select(1.0, 0.38, min_lod == SCENE_LOD_L1);
            let sigma = select(base_sigma, (abs_coeff * 1.4 + vec3<f32>(0.85)) * foliage_scale, is_foliage);
            transmittance *= exp(-step_m * sigma);
            if (max(max(transmittance.r, transmittance.g), transmittance.b) < 0.02) {
                return vec3<f32>(0.0);
            }
        }

        if (t_axis.x <= t_axis.y && t_axis.x <= t_axis.z) {
            t = max(t_axis.x, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                select(cell.x - 1, cell.x + sample.skip, dir.x > 0.0),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else if (t_axis.y <= t_axis.z) {
            t = max(t_axis.y, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                select(cell.y - 1, cell.y + sample.skip, dir.y > 0.0),
                clamp(origin_cell.z + i32(floor(origin_frac.z + dir.z * t)), cell.z, cell_max.z),
            );
        } else {
            t = max(t_axis.z, t);
            if (t > t_limit) {
                break;
            }
            voxel = vec3<i32>(
                clamp(origin_cell.x + i32(floor(origin_frac.x + dir.x * t)), cell.x, cell_max.x),
                clamp(origin_cell.y + i32(floor(origin_frac.y + dir.y * t)), cell.y, cell_max.y),
                select(cell.z - 1, cell.z + sample.skip, dir.z > 0.0),
            );
        }
    }

    return transmittance;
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
