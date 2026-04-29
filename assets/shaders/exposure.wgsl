// Eye adaptation. One workgroup per frame samples hdr_b on a sparse grid,
// computes the geometric-mean luminance, and lerps the persisted exposure
// state toward the matching gray-card exposure. Composite reads the same
// storage buffer to scale HDR before tone-mapping.

struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    overlay_value: u32,
    overlay_max: u32,
    exposure: f32,
    _pad0: f32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    _pad1: u32,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_fov_degrees: f32,
    _pad2: u32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    _pad3: u32,
}

struct ExposureState {
    value: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> state: ExposureState;

const SAMPLES_PER_AXIS: u32 = 8u;
const TARGET_GREY: f32 = 0.18;
const ADAPT_BRIGHTEN_RATE: f32 = 0.40;
const ADAPT_DARKEN_RATE: f32 = 0.06;
const MIN_EXPOSURE: f32 = 0.08;
const MAX_EXPOSURE: f32 = 6.0;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;
    var log_sum = 0.0;
    var count = 0u;
    for (var sy = 0u; sy < SAMPLES_PER_AXIS; sy += 1u) {
        for (var sx = 0u; sx < SAMPLES_PER_AXIS; sx += 1u) {
            let x = i32((sx * params.width) / SAMPLES_PER_AXIS
                + params.width / (SAMPLES_PER_AXIS * 2u));
            let y = i32((sy * params.height) / SAMPLES_PER_AXIS
                + params.height / (SAMPLES_PER_AXIS * 2u));
            let coord = vec2<i32>(min(x, max_x), min(y, max_y));
            let c = textureLoad(hdr_in, coord, 0).rgb;
            log_sum += log(max(luminance(c), 0.0008));
            count += 1u;
        }
    }
    let avg_log = log_sum / f32(max(count, 1u));
    let avg_luminance = max(exp(avg_log), 0.0008);

    let target_exposure = clamp(TARGET_GREY / avg_luminance, MIN_EXPOSURE, MAX_EXPOSURE);
    let prev = state.value;
    let rate = select(ADAPT_BRIGHTEN_RATE, ADAPT_DARKEN_RATE, target_exposure < prev);
    let updated = clamp(prev + (target_exposure - prev) * rate, MIN_EXPOSURE, MAX_EXPOSURE);
    state.value = updated;
}
