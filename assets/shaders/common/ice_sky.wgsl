// The four RGB transmittances are independent of the observer, the
// direction of the sun, and all moving geometry.
struct SkyFace {
    base: vec3<i32>,
    state: atomic<u32>,
    corners: mat3x4<f32>,
}
@group(1) @binding(0) var<storage, read_write> ice_faces: array<SkyFace>;

// The low three bits encode a signed face (1..6). Zero means vacant.
// An entry with only the face set is owned by one writer. No reader
// can inspect its other fields until the following dispatch.
const FACE_MASK = 7u;
const AGE_STEP = 8u;
const SKY_PHASES = 6u;

@compute @workgroup_size(64)
fn publish_ice_sky(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= arrayLength(&ice_faces)) {
        return;
    }
    let state = atomicLoad(&ice_faces[slot].state);
    if (state == 0u) {
        return;
    }
    // Age unused entries out after one turn of the 2x3 path sequence.
    var value = state - AGE_STEP;
    if (state < AGE_STEP) {
        value = state + SKY_PHASES * AGE_STEP;
    } else if (state < 2u * AGE_STEP) {
        value = 0u;
    }
    atomicStore(&ice_faces[slot].state, value);
}

// On a hit, the four-corner lookup is complete. On a miss, one ray
// may fill a slot. Every other ray still evaluates the same integral.
const SKY_READY = 0xffffffffu;
struct SkyQuery {
    slot: u32,
    value: vec3<f32>,
}

fn lookup_sky(material: u32, pos: vec3<f32>, outward: vec3<f32>, up: vec3<f32>) -> SkyQuery {
    if (is_liquid_water(material) || material_subsurface_of(material) == 0.0 ||
        abs(dot(outward, up)) >= HORIZONTAL_COSINE) {
        return SkyQuery(SKY_READY, vec3<f32>(0.0));
    }
    let base = vec3<i32>(ice_face_base(pos, outward));
    let face = face_id(vec3<i32>(outward)) + 1u;
    let f = ice_face_uv(pos, outward);
    let capacity = arrayLength(&ice_faces);
    let h = chunk_hash(base) ^ (face * SCENE_HASH_X);
    let step = (h >> 16u) | 1u;
    var dest = capacity;
    var pending = false;
    for (var i = 0u; i < 4u; i++) {
        let slot = (h + i * step) & (capacity - 1u);
        let state = atomicLoad(&ice_faces[slot].state);
        if (state < AGE_STEP) {
            if (dest == capacity) {
                dest = slot;
                pending = state != 0u;
            }
        } else if ((state & FACE_MASK) == face && all(ice_faces[slot].base == base)) {
            let used = face + (SKY_PHASES + 1u) * AGE_STEP;
            if (state != used) {
                atomicStore(&ice_faces[slot].state, used);
            }
            return SkyQuery(SKY_READY, sample_sky_face(ice_faces[slot].corners, f));
        }
    }
    if (!pending && dest != capacity &&
        atomicCompareExchangeWeak(&ice_faces[dest].state, 0u, face).exchanged) {
        return SkyQuery(dest, vec3<f32>(0.0));
    }
    return SkyQuery(capacity, vec3<f32>(0.0));
}

fn record_sky(slot: u32, base: vec3<f32>, corners: mat3x4<f32>, f: vec2<f32>) -> vec3<f32> {
    if (slot < arrayLength(&ice_faces)) {
        ice_faces[slot].base = vec3<i32>(base);
        ice_faces[slot].corners = corners;
    }
    return sample_sky_face(corners, f);
}

fn direct_sky(material: u32, pos: vec3<f32>, outward: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let query = lookup_sky(material, pos, outward, up);
    if (query.slot == SKY_READY) {
        return query.value;
    }
    let base = ice_face_base(pos, outward);
    let f = ice_face_uv(pos, outward);
    return record_sky(query.slot, base, sky_corners(base, outward), f);
}
