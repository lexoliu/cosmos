fn secondary_crystal(hit: RayHit, start: vec3<f32>, view: vec3<f32>, distance: f32) -> ProceduralSurface {
    let geom = hit.normal;
    let id = hit.material;
    let bands = surface_filter(geom, view, distance);
    let rough = material_roughness_of(id);
    let color = material_albedo_of(id);
    if (bands.detail <= 1e-3) {
        return ProceduralSurface(color, rough, geom, 0.5);
    }
    let basis = growth_frame(voxel_radial(hit.voxel));
    let offset = fma(-view, vec3<f32>(hit.distance), start - vec3<f32>(hit.voxel));
    let p = vec3<f32>(surface_voxel(hit.voxel)) + offset;
    var s = evaluate_crystal_ice_surface(color, rough, p * basis, geom * basis,
                                         material_opacity_of(id), bands.micro, bands.fine, bands.detail);
    s.normal = basis * s.normal;
    return s;
}

// A path segment starts just inside its incident medium. The three
// spare scalar lanes of the RGB fields carry solar transmittance on
// the queue. The direct integrator keeps the same values in registers.
struct CrystalRay {
    pos: vec3<f32>, footprint: f32,
    dir: vec3<f32>, medium: u32,
    weight: vec3<f32>, pixel: u32,
    sum: vec3<f32>, slot: u32,
    normal: vec3<f32>, sun_r: f32,
    visibility: vec3<f32>, sun_g: f32,
    sky: vec3<f32>, sun_b: f32,
    // While travelling, the layer is the frost RGBA at the interface.
    // On a solid backing it becomes the voxel and hit distance.
    layer: vec4<u32>,
}

// A tile contains 32 groups of up to six samples. Below water
// each sample has two lobes. A tile belongs to the page where its
// first ray lands, so leave room for one tile crossing the page end.
// See present/crystal.rs for the 24 MiB budget and the layout test.
const TILE_LANES = 32u;
const COHORTS = 6u;
const MAX_TILE_RAYS = TILE_LANES * COHORTS * 2u;
const ICE_JOBS = 448u * MAX_TILE_RAYS;
const PAGE_JOBS = ICE_JOBS - MAX_TILE_RAYS;
const PAGES = 6u;
const MAX_TILES = PAGES * (PAGE_JOBS / (TILE_LANES * 4u));

// When the eye paths finish, reuse their storage for 128-byte rays
// and 32-byte records with the returned light and both transmission
// weights. Each strip can request two live rays per pixel.
struct LobePair {
    finished: vec3<f32>, first_transmission: f32,
    weight: vec3<f32>, second_transmission: f32,
}

const REFLECT_LANES = 64u;
const STRIP_RAYS = 2u * REFLECT_LANES;
const REFLECT_RAYS = (ICE_JOBS * 4u / 5u / STRIP_RAYS) * STRIP_RAYS;
const REFLECTION_PAGE = 0xffffffffu;

const ICE_NEXT_MEDIUM = 0u;
const ICE_NEXT_AIR = 1u;
const ICE_END_COUNT = 2u;
const ICE_MISS_COUNT = 3u;
const ICE_REGION_RAYS = 4u;

struct IceWork {
    counts: array<atomic<u32>, 5>,
    phase: u32,
    ready: u32,
    in_medium: u32,
    page: u32,
    pending: u32,
    reflected_groups: atomic<u32>,
    reserved_rays: atomic<u32>,

    // The directory survives all pages in the region. A lane's ticket
    // packs its ray offset above a bit per independently traced sample.
    base: array<u32, MAX_TILES>,
    tickets: array<u32, MAX_TILES * TILE_LANES>,

    // Reorder indices after each crossing. The path records stay put
    // through resolve, including those that terminated on the first hit.
    even: array<u32, ICE_JOBS>,
    odd: array<u32, ICE_JOBS>,
    backing: array<u32, ICE_JOBS>,
    rays: array<CrystalRay, STORED_RAYS>,
    lobes: array<LobePair>,
}
@group(1) @binding(1) var<storage, read_write> ice_work: IceWork;

fn secondary_page() -> bool {
    return ice_work.page == REFLECTION_PAGE;
}

fn enqueue_ice(id: u32, air: bool) {
    var slot: u32;
    if (air) {
        slot = ICE_JOBS - 1u - reserve_rays(ICE_NEXT_AIR, 1u);
    } else {
        slot = reserve_rays(ICE_NEXT_MEDIUM, 1u);
    }
    if ((ice_work.phase & 1u) == 0u) {
        ice_work.even[slot] = id;
    } else {
        ice_work.odd[slot] = id;
    }
}

fn request_sky(id: u32, ray: ptr<function, CrystalRay>, material: u32, up: vec3<f32>) {
    let query = lookup_sky(material, (*ray).pos, (*ray).normal, up);
    (*ray).slot = query.slot;
    (*ray).sky = query.value;
    if (query.slot != SKY_READY) {
        // Each ray is either finished or active, never both. Their lists
        // share a buffer, growing from opposite ends.
        ice_work.backing[ICE_JOBS - 1u - reserve_rays(ICE_MISS_COUNT, 1u)] = id;
    }
}

// The next specular bounce uses the same material footprint as the
// diffuse return, including the coat on a moving body or a leaf cluster.
struct ReflectedHit {
    radiance: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
}

fn shade_reflection_hit(hit: RayHit, hit_world: vec3<f32>) -> ReflectedHit {
    let hit_n = normalize(vec3<f32>(hit.normal));
    let albedo = bounce_color(hit, hit_world, hit_n, linear_sampler);
    let emission = material_emission_of(hit.material);

    let l = sun_dir();
    let n_dot_l = max(dot(hit_n, l), 0.0);
    var sun_vis = vec3<f32>(0.0);
    if (n_dot_l > 0.0) {
        sun_vis = trace_shadow_transmittance(hit_world + hit_n * 0.005, l, 48.0) * cloud_visibility(hit_world, l);
    }

    let diffuse_albedo = diffuse_reflectance(hit.material, albedo);
    let direct = (diffuse_albedo * BRDF_INV_PI) * params.solar * n_dot_l * sun_vis;

    // Gate ambient sky fill on local outward sky visibility so reflective
    // surfaces inside sealed underground caves never leak outdoor daylight.
    let sky_vis = trace_shadow_transmittance_coarse(hit_world + hit_n * 0.02, hit_n, 16.0);
    let sky_amb = sky_radiance_indirect(hit_n);
    let elevation = dot(hit_n, params.local_up);
    let ground_amb = sky_radiance_indirect(-params.local_up);
    let hemi = mix(ground_amb, sky_amb, 0.5 + 0.5 * elevation);
    let ambient = diffuse_albedo * hemi * sky_vis * 0.35;

    let emissive = albedo * emission;
    return ReflectedHit(direct + ambient + emissive, hit_n, albedo);
}
