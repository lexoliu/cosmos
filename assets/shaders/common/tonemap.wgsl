// AgX tone mapping, shared by both composite variants.
//
// The full implementation used to be copied verbatim into `composite.wgsl` and
// `composite_rgba16f.wgsl` — two matrices, the curve polynomial and the
// transform, duplicated line for line. They differ only in what the surface
// expects at the end, which is now the one thing each caller supplies.
//
// Pipeline order follows the reference implementation: chroma inset, log2
// encode, sigmoid, look, chroma outset. The result is *display-referred* —
// already carrying the transfer function a display expects. Encoding it to
// sRGB again is a double transfer that lifts middle grey from 128 to 182 and
// leaves an image with no shadows in it.

const AGX_INSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
);

const AGX_OUTSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>( 1.19687900512017,   -0.0980208811401368, -0.0990297440797205),
    vec3<f32>(-0.0528968517574562,  1.15190312990417,   -0.0989611768448433),
    vec3<f32>(-0.0529716355144438, -0.0980434501171241,  1.15107367264116),
);

const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 =   4.026069;

/// Grading applied inside the transform, between the sigmoid and the chroma
/// outset.
///
/// AgX's chroma inset deliberately trades saturation for a smooth highlight
/// roll-off, and without a look to put some back the image comes out
/// technically correct and visually grey — a clear blue sky tone-mapped to
/// near-neutral. These are the reference "punchy" values.
const AGX_LOOK_POWER: f32 = 1.15;
const AGX_LOOK_SATURATION: f32 = 1.35;

fn agx_curve(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    return  15.5    * x4 * x2
           - 40.14   * x4 * x
           + 31.96   * x4
           -  6.868  * x2 * x
           +  0.4298 * x2
           +  0.1191 * x
           -  0.00232;
}

fn agx_look(color: vec3<f32>) -> vec3<f32> {
    // Apply power contrast first, then restore saturation around the powered
    // luminance (canonical Troy Sobotka AgX look order) so dark foliage and
    // shadow midtones stay rich and legible instead of crushing toward black.
    let powered = pow(max(color, vec3<f32>(0.0)), vec3<f32>(AGX_LOOK_POWER));
    let luma = dot(powered, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(vec3<f32>(luma) + AGX_LOOK_SATURATION * (powered - vec3<f32>(luma)), vec3<f32>(0.0));
}

/// Scene-referred linear radiance to display-referred output.
fn agx_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    var color = AGX_INSET * color_in;
    color = max(color, vec3<f32>(1e-10));
    color = clamp(log2(color), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    color = (color - vec3<f32>(AGX_MIN_EV)) / (AGX_MAX_EV - AGX_MIN_EV);
    color = vec3<f32>(agx_curve(color.x), agx_curve(color.y), agx_curve(color.z));
    color = agx_look(color);
    color = AGX_OUTSET * color;
    return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Undo the display transfer, for surfaces that expect linear values — a
/// float swap chain composites in linear, so handing it display-referred
/// output would apply the curve twice in the other direction.
fn agx_display_to_linear(display: vec3<f32>) -> vec3<f32> {
    return pow(max(display, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn vignette(uv: vec2<f32>) -> f32 {
    let centred = uv - vec2<f32>(0.5);
    let dist = length(centred);
    return 1.0 - smoothstep(0.58, 1.15, dist) * 0.20;
}
