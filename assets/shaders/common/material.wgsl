// Shared material palette.
//
// `assets/materials.toml` gives every material a full optical description —
// albedo, roughness, metallic, emission, opacity, index of refraction,
// volumetric Beer-Lambert absorption, subsurface scattering factor, and
// subsurface tint — and every shading, reflection, and subsurface pass reads
// the identical palette entry.
//
// Packed as four vec4s (64 bytes, 16-byte aligned) to match `MaterialGpu` in
// `render/src/material_gpu.rs`. Index 0 is the reserved empty material.

struct MaterialGpu {
    // rgb = albedo, w = roughness
    albedo_roughness: vec4<f32>,
    // x = metallic, y = emission, z = opacity, w = index of refraction
    metallic_emission_opacity_ior: vec4<f32>,
    // rgb = volumetric absorption (m^-1), w = subsurface scattering factor [0, 1]
    absorption_subsurface: vec4<f32>,
    // rgb = subsurface scattering color, w = optical flags (1.0 = porous foliage).
    // Negative w denotes a render-only liquid layer (x = optical id, w = -fill).
    subsurface_color_pad: vec4<f32>,
}

@group(0) @binding(15) var<storage, read> material_palette: array<MaterialGpu>;
@group(0) @binding(22) var grass_senescence: texture_cube<f32>;

// The cube covers the whole sphere, including the soil beneath the canopy.
// Read it only for turf and only after this planet's maps have arrived.
fn terrain_albedo(id: u32, radial: vec3<f32>, filtering: sampler) -> vec3<f32> {
    let base = material_albedo_of(id);
    if (material_surface_class(id) == 3u && (params.scene_flags & SCENE_SURFACE_MAP) != 0u) {
        let cured = textureSampleLevel(grass_senescence, filtering, radial, 0.0).r;
        return mix(base, params.turf.rgb, cured);
    }
    return base;
}

/// Palette entry for a material id, clamped to the uploaded range so an id the
/// palette does not cover shades as empty rather than reading out of bounds.
fn material_of(id: u32) -> MaterialGpu {
    let count = arrayLength(&material_palette);
    if (id >= count) {
        return MaterialGpu(
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
        );
    }
    return material_palette[id];
}

fn material_albedo_of(id: u32) -> vec3<f32> {
    return material_of(id).albedo_roughness.rgb;
}

fn material_roughness_of(id: u32) -> f32 {
    return clamp(material_of(id).albedo_roughness.w, 0.03, 1.0);
}

fn material_metallic_of(id: u32) -> f32 {
    return clamp(material_of(id).metallic_emission_opacity_ior.x, 0.0, 1.0);
}

fn material_emission_of(id: u32) -> f32 {
    return max(material_of(id).metallic_emission_opacity_ior.y, 0.0);
}

fn material_opacity_of(id: u32) -> f32 {
    return clamp(material_of(id).metallic_emission_opacity_ior.z, 0.0, 1.0);
}

fn material_ior_of(id: u32) -> f32 {
    return max(material_of(id).metallic_emission_opacity_ior.w, 1.0);
}

fn material_absorption_of(id: u32) -> vec3<f32> {
    return max(material_of(id).absorption_subsurface.rgb, vec3<f32>(0.0));
}

fn material_subsurface_of(id: u32) -> f32 {
    return clamp(material_of(id).absorption_subsurface.w, 0.0, 1.0);
}

fn material_subsurface_color_of(id: u32) -> vec3<f32> {
    return max(material_of(id).subsurface_color_pad.rgb, vec3<f32>(0.0));
}

/// Integer surface-class selector packed into `subsurface_color_pad.w`:
/// 0 = fractured rock/stone/coal, 1 = porous foliage, 2 = wood bark,
/// 3 = grass turf + overhanging topsoil, 4 = wind-sculpted snow,
/// 5 = crumbly soil/dirt/clay/farmland/ash, 6 = molten lava,
/// 7 = wind-rippled silica sand, 8 = packed gravel cobbles,
/// 9 = mineral ore veins in rock, 10 = glacial ice & glass,
/// 11 = brushed/panelled industrial metal, 12 = organic biological tissue,
/// 13 = refractory masonry brick.
fn material_surface_class(id: u32) -> u32 {
    return u32(max(round(material_of(id).subsurface_color_pad.w), 0.0));
}

const CRYSTAL = 10u;

// A solar panel has the same polished finish but an opaque backing.
fn is_crystal(id: u32) -> bool {
    return material_surface_class(id) == CRYSTAL && material_opacity_of(id) < 0.99;
}

// Terrain voxels form connected optical volumes. The body slot denotes
// an independent local grid, outside that volume.
fn crystal_boundary(packed: u32) -> bool {
    return unpack_gbuffer_body_slot(packed) == 0u && is_crystal(unpack_gbuffer_material(packed));
}

// Evaluate the finish seen by the camera, including a film on wet
// sediment. The reflection pass and its full-resolution resolve must agree.
fn traces_reflection(metallic: f32, roughness: f32, crystal: bool) -> bool {
    // Even a frosted patch loses the Fresnel share of its transmission.
    return metallic > 0.0 || roughness < 0.5 || crystal;
}

fn surface_diffuse(packed: u32, albedo: vec3<f32>, metallic: f32) -> vec3<f32> {
    return select(albedo * (1.0 - metallic), vec3<f32>(0.0), crystal_boundary(packed));
}

// Treat opacity as the one-metre loss of unscattered light. The
// subsurface fraction sets how much is redistributed by inclusions.
// Clear glass has no inclusions and retains only its measured absorption.
fn crystal_scattering(id: u32) -> f32 {
    return -log(1.0 - material_opacity_of(id)) * material_subsurface_of(id);
}

fn crystal_extinction(id: u32) -> vec3<f32> {
    return material_absorption_of(id) + crystal_scattering(id);
}

const COAT = 14u;
const BIRCH_BARK = 15u;
const CACTUS_STEM = 16u;
const PINE_NEEDLES = 17u;
const COAL = 18u;
const WET_TISSUE = 19u;
const TILLED_SOIL = 20u;
const CLAY = 21u;
const ASH = 22u;

// Preserve individual colour through animation, BVH reordering and reflections.
fn coat_color(material: u32, color: vec3<f32>, flags: u32) -> vec3<f32> {
    if (material_surface_class(material) != COAT) {
        return color;
    }
    return min(color * (vec3<f32>(1.0) + unpack4x8snorm(flags).yzw), vec3<f32>(1.0));
}

/// True for rough, translucent foliage materials (e.g. leaves) that trace a
/// deterministic 3D porous sub-voxel cluster structure with open air gaps.
fn material_is_porous_foliage(id: u32) -> bool {
    let kind = material_surface_class(id);
    return kind == 1u || kind == PINE_NEEDLES;
}

/// True for woody tree-trunk / timber materials that shade with anisotropic
/// vertical bark ridges on side faces and concentric growth rings on end grain.
fn material_is_wood_bark(id: u32) -> bool {
    let kind = material_surface_class(id);
    return kind == 2u || kind == BIRCH_BARK;
}

/// Normal-incidence reflectance. Dielectrics derive F0 from the index of
/// refraction; metals reflect their albedo instead.
fn interface_f0(id: u32, color: vec3<f32>, incident_ior: f32) -> vec3<f32> {
    let ior = material_ior_of(id);
    let amplitude = (ior - incident_ior) / (ior + incident_ior);
    let dielectric = amplitude * amplitude;
    // Bound conductor tint variation by the available reflectance range.
    // A lossless channel stays lossless under surface detail modulation.
    let base = material_albedo_of(id);
    let tint = base + (color - base) * (1.0 - base);
    return mix(vec3<f32>(dielectric), clamp(tint, vec3<f32>(0.0), vec3<f32>(1.0)), material_metallic_of(id));
}

fn primary_f0(material: u32, albedo: vec3<f32>) -> vec3<f32> {
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    return interface_f0(material, albedo, select(IOR_AIR, IOR_WATER, submerged));
}

fn surface_f0(id: u32, color: vec3<f32>) -> vec3<f32> {
    return interface_f0(id, color, 1.0);
}

fn material_f0(id: u32) -> vec3<f32> {
    return surface_f0(id, material_albedo_of(id));
}

// Store square-root encoded linear colour (including emissive headroom),
// perceptual roughness and a full-sphere octahedral normal in eight bytes.
fn pack_surface(color: vec3<f32>, roughness: f32, n: vec3<f32>) -> vec4<u32> {
    let oct = n.xy / dot(abs(n), vec3<f32>(1.0));
    let folded = (1.0 - abs(oct.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), oct >= vec2<f32>(0.0));
    return vec4<u32>(pack4x8unorm(vec4<f32>(sqrt(max(color, vec3<f32>(0.0))) * 0.5, roughness)),
                     pack2x16snorm(select(oct, folded, n.z < 0.0)), 0u, 0u);
}

struct Surface {
    color: vec3<f32>,
    roughness: f32,
    normal: vec3<f32>,
}

fn unpack_surface(bits: vec2<u32>) -> Surface {
    let ar = unpack4x8unorm(bits.x);
    let xy = unpack2x16snorm(bits.y);
    let z = 1.0 - abs(xy.x) - abs(xy.y);
    let correction = select(vec2<f32>(-1.0), vec2<f32>(1.0), xy >= vec2<f32>(0.0)) * min(z, 0.0);
    return Surface(ar.rgb * ar.rgb * 4.0, ar.a, normalize(vec3<f32>(xy + correction, z)));
}

const IOR_AIR: f32 = 1.0;
const IOR_WATER: f32 = 1.333;
/// Beer-Lambert spectral absorption coefficient (m^-1): red attenuates rapidly
/// while blue-green penetrates metres deeper.
const WATER_ABSORPTION: vec3<f32> = vec3<f32>(0.38, 0.13, 0.055);
// Clear coastal water, 50 m scattering mean free path at 532 nm.
// The particulate power law b(lambda) = b(532) * 532/lambda uses
// the same three wavelengths as dispersion above.
const WATER_SCATTERING = (0.02 * 532.0) / vec3<f32>(656.0, 532.0, 450.0);
fn water_absorption_coeff() -> vec3<f32> {
    let mat_abs = material_absorption_of(params.water_material_id);
    if (dot(mat_abs, mat_abs) > 1e-6) {
        return mat_abs;
    }
    return WATER_ABSORPTION;
}

fn water_extinction() -> vec3<f32> {
    return water_absorption_coeff() + WATER_SCATTERING;
}
// Fresh water at 20 °C, 0.0728 N/m divided by 998.2 kg/m³.
const CAPILLARY_DISPERSION = 0.0728 / 998.2;

fn is_liquid_water(material: u32) -> bool {
    return material != 0u
        && material == params.water_material_id
        && material_opacity_of(material) < 0.95;
}
