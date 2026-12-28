// A single viewport pair serves both the reduction and reconstruction.
struct BloomMipParams {
    larger: vec2<u32>,
    smaller: vec2<u32>,
    weight: f32,
    exposure: f32,
}

// A Jimenez tap is a bilinear sample at the centre of a source footprint.
// With integer loads at twice the output index every (even, odd) and
// (odd, even) source texel would vanish from the entire pyramid.
struct BloomFootprint {
    centre: vec2<f32>,
    last: vec2<f32>,
    texel: vec2<f32>,
}

fn bloom_tap(p: BloomFootprint, offset: vec2<f32>) -> vec4<f32> {
    // The allocated texture can extend beyond the active DRS viewport.
    let point = clamp(p.centre + offset, vec2<f32>(0.5), p.last);
    return textureSampleLevel(bloom_in, linear_sampler, point * p.texel, 0.0);
}

fn bloom_filter(index: vec2<u32>) -> vec4<f32> {
    let size = vec2<f32>(mip.larger);
    let p = BloomFootprint(
        (vec2<f32>(index) + 0.5) * (size / vec2<f32>(mip.smaller)),
        size - 0.5,
        1.0 / vec2<f32>(textureDimensions(bloom_in)),
    );
    let a = bloom_tap(p, vec2<f32>(-2, -2));
    let b = bloom_tap(p, vec2<f32>( 0, -2));
    let c = bloom_tap(p, vec2<f32>( 2, -2));
    let d = bloom_tap(p, vec2<f32>(-2,  0));
    let e = bloom_tap(p, vec2<f32>( 0,  0));
    let f = bloom_tap(p, vec2<f32>( 2,  0));
    let g = bloom_tap(p, vec2<f32>(-2,  2));
    let h = bloom_tap(p, vec2<f32>( 0,  2));
    let i = bloom_tap(p, vec2<f32>( 2,  2));
    let j = bloom_tap(p, vec2<f32>(-1, -1));
    let k = bloom_tap(p, vec2<f32>( 1, -1));
    let l = bloom_tap(p, vec2<f32>(-1,  1));
    let m = bloom_tap(p, vec2<f32>( 1,  1));
    // Centre and inner diagonals take 1/8 each, outer axes 1/16,
    // and corners 1/32. The weights sum to one.
    return (e + j + k + l + m) * 0.125
         + (b + d + f + h) * 0.0625
         + (a + c + g + i) * 0.03125;
}
