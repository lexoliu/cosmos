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

struct CrystalInput {
    pd: vec4<f32>,
    geom: vec3<f32>,
    face: vec3<f32>,
    first: u32,
    kind: u32,
    rim: bool,
    f: f32,
    surface: Surface,
    up: vec3<f32>,
}

fn crystal_input(q: SampleGroup) -> CrystalInput {
    var result: CrystalInput;
    if (q.pixel.x >= params.width || q.pixel.y >= params.height) {
        return result;
    }
    let nm = textureLoad(normal_material_in, q.pixel, 0);
    if (!crystal_boundary(nm.w)) {
        return result;
    }
    let pd = textureLoad(pos_depth_in, q.pixel, 0);
    let first = unpack_gbuffer_material(nm.w);
    let surface = unpack_surface(textureLoad(surface_in, q.pixel, 0).xy);
    let up = radial_up_at(camera_origin() + pd.xyz);
    let view = pd.xyz / pd.w;
    let entry = entry_medium();
    let geom = decode_normal(nm.xyz);
    let face = dielectric_normal(view, geom, surface.normal);
    let n1 = medium_ior(entry);
    let n2 = medium_ior(first);
    let f = fresnel_dielectric_exact(dot(-view, face), n1, n2);
    // Keep the projected exit through a parallel sheet on the same side
    // of the critical angle. Trace the one-pixel rim independently.
    let inside = refract(view, face, n1 / n2);
    let cosine = abs(dot(inside, geom));
    let critical = sqrt(1.0 - (IOR_AIR * IOR_AIR) / (n2 * n2));
    let rim = abs(cosine - critical) < 2.0 * pixel_radius_m(1.0);
    let kind = 4u * first + 2u * u32(f >= 1.0) + u32(cosine < critical);
    return CrystalInput(pd, geom, face, first, kind, rim, f, surface, up);
}

fn write_path(q: SampleGroup, source: CrystalInput, light: WaterLight) {
    let first = source.first;
    let surface = source.surface;
    let up = source.up;
    let pd = source.pd;
    let view = pd.xyz / pd.w;
    let submerged = (params.scene_flags & SCENE_SUBMERGED) != 0u;
    let f = source.f;
    let frost = ice_frost(first, surface.color, surface.roughness);
    let through = light.visibility * frost.rgb + (1.0 - frost.a) * light.refracted;
    var color: vec3<f32>;
    if (submerged) {
        let volume = water_segment(pd.w, view, up, refracted_sun(up, sun_dir()), eye_light);
        color = volume.scatter + volume.transmission * mix(through, light.reflected, f);
    } else {
        // The front reflection is evaluated independently by the GGX pass.
        color = (1.0 - f) * through;
    }
    textureStore(hdr_out, q.pixel, vec4<f32>(half_radiance(color), 1.0));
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

fn crystal_crossings() -> u32 {
    return 2u * (1u + params.reflection_bounces);
}

fn entry_medium() -> u32 {
    return select(0u, params.water_material_id, (params.scene_flags & SCENE_SUBMERGED) != 0u);
}

fn begin_crystal(source: CrystalInput, reflected: bool) -> CrystalRay {
    let view = source.pd.xyz / source.pd.w;
    let point = camera_origin() + source.pd.xyz;
    var ray: CrystalRay;
    ray.weight = vec3<f32>(1.0);
    ray.footprint = source.pd.w;
    ray.normal = source.geom;
    // Both lobes sample the first contact from inside the pane.
    ray.pos = offset_interface(point, -source.geom);
    if (reflected) {
        ray.dir = reflect(view, source.face);
        ray.medium = entry_medium();
    } else {
        let eta = medium_ior(entry_medium()) / medium_ior(source.first);
        ray.dir = normalize(refract(view, source.face, eta));
        ray.medium = source.first;
    }
    return ray;
}

fn is_backing(hit: RayHit) -> bool {
    return hit.material != 0u && !is_liquid_water(hit.material) && !terrain_crystal(hit);
}

// Integrate to the next change of medium. A solid bed receives the
// water segment with its caustic lighting in backing_radiance.
fn travel_crystal(ray: ptr<function, CrystalRay>, up: vec3<f32>, local_up: vec3<f32>,
                  access: WaterLightAccess) -> RayHit {
    let start = (*ray).pos;
    let dir = (*ray).dir;
    let medium = (*ray).medium;
    var hit: RayHit;
    if (medium == 0u) {
        hit = trace_scene(start, dir, 96.0);
        if (!hit.hit) {
            (*ray).sum += (*ray).weight * water_sky_sample(dir, up, true);
        }
    } else {
        hit = trace_medium(start, dir, MAX_WATER_TRACE_DIST, medium);
        let water = is_liquid_water(medium);
        if (!water || !hit.hit || !is_backing(hit)) {
            var volume: MediumSegment;
            if (water) {
                volume = water_segment(hit.distance, dir, up, refracted_sun(up, sun_dir()), access);
            } else {
                let frost = bitcast<vec4<f32>>((*ray).layer);
                volume = crystal_segment(medium, hit.distance, ice_illumination(local_up, access), frost);
            }
            (*ray).sum += (*ray).weight * volume.scatter;
            (*ray).weight *= volume.transmission;
        }
    }
    if (hit.hit) {
        (*ray).footprint += hit.distance * medium_ior(entry_medium()) / medium_ior(medium);
    }
    return hit;
}

// Keep a totally reflected ray in its incident medium. Only crossing a
// frosted pane applies that pane's diffuse surface layer.
fn cross_interface(ray: ptr<function, CrystalRay>, hit: RayHit, up: vec3<f32>) {
    let dir = (*ray).dir;
    let medium = (*ray).medium;
    let water = is_liquid_water(medium);
    let next = hit.material;
    let geom = hit.normal;
    let pos = (*ray).pos + dir * hit.distance;
    var face = geom;
    if (next == 0u || is_liquid_water(next)) {
        if (water || medium == 0u) {
            face = water_interface(pos - camera_origin(), geom, up, dir, water).normal;
        }
    } else {
        let finish = secondary_crystal(hit, (*ray).pos, -dir, (*ray).footprint);
        face = dielectric_normal(dir, geom, finish.normal);
        (*ray).layer = bitcast<vec4<u32>>(ice_frost(next, finish.albedo, finish.roughness));
    }
    let n1 = medium_ior(medium);
    let n2 = medium_ior(next);
    let f = fresnel_dielectric_exact(dot(-dir, face), n1, n2);
    if (f >= 1.0) {
        (*ray).normal = -geom;
        (*ray).layer = vec4<u32>(0u);
        (*ray).dir = reflect(dir, face);
        (*ray).pos = offset_interface(pos, geom);
    } else {
        (*ray).normal = geom;
        (*ray).weight *= 1.0 - f;
        (*ray).dir = normalize(refract(dir, face, n1 / n2));
        (*ray).pos = offset_interface(pos, -geom);
        (*ray).medium = next;
    }
}

fn backing_lit(material: u32, access: WaterLightAccess) -> bool {
    return material_emission_of(material) != 0.0 || any(access.sun + access.sky > vec3<f32>(0.0));
}

fn backing_radiance(ray: CrystalRay, hit: RayHit, up: vec3<f32>, access: WaterLightAccess) -> vec3<f32> {
    let pos = ray.pos + ray.dir * hit.distance;
    let water = is_liquid_water(ray.medium);
    let finish = evaluate_hit(hit.material, pos - camera_origin(), hit.normal, -ray.dir,
                              ray.footprint, hit.body_index, water);
    let background = Surface(finish.albedo, finish.roughness, finish.normal);
    if (water) {
        let beam = refracted_sun(up, sun_dir());
        let vis = bed_visibility(hit, ray.pos, ray.dir, beam);
        return shade_water_bed(hit, ray.pos, ray.dir, up, access, beam, vis, background, false);
    }
    return exterior_radiance(hit, ray.dir, background, medium_ior(ray.medium), access);
}

fn ice_rows() -> u32 {
    return select(2u, 3u, (params.scene_flags & SCENE_WIDE_INTERFACE) != 0u);
}

fn ice_paths() -> u32 {
    return select(1u, 2u, (params.scene_flags & SCENE_SUBMERGED) != 0u);
}

fn path_light(solar: bool, diffuse: bool, medium: u32, pos: vec3<f32>, normal: vec3<f32>, up: vec3<f32>,
              lateral: vec3<f32>, pixel: vec2<u32>, point: vec3<f32>, contact: bool) -> WaterLightAccess {
    let sun = sun_dir();
    let tilt = dot(normal, up);
    var energy: WaterLightAccess;
    var material = medium;
    var reused = false;
    if (contact) {
        let submerged = ice_paths() == 2u;
        if (submerged) {
            let first = leader_offset(params.frame_index % 6u);
            if (ice_rows() == 3u && all(pixel % vec2<u32>(2u, 3u) == first) && abs(tilt) >= HORIZONTAL_COSINE) {
                return WaterLightAccess(textureLoad(shadow_in, pixel, 0).rgb, textureLoad(ice_sky_in, pixel, 0).rgb);
            }
            let id = unpack_gbuffer_material(textureLoad(normal_material_in, pixel, 0).w);
            material = select(id, params.water_material_id, material_subsurface_of(id) == 0.0);
        } else {
            let incidence = dot(normal, sun);
            if (solar && incidence > SUN_DISC_ANGULAR_RADIUS && tilt >= HORIZONTAL_COSINE && dot(up, sun) > 0.0) {
                let skin = dot(point - pos, normal) / incidence;
                energy.sun = textureLoad(shadow_in, pixel, 0).rgb * exp(-crystal_extinction(material) * skin);
                reused = true;
            }
        }
    }
    let water = is_liquid_water(material);
    if (!water && material_subsurface_of(material) == 0.0) {
        return WaterLightAccess();
    }
    if (diffuse) {
        energy.sky = trace_segment_transmittance(pos, up, MAX_WATER_TRACE_DIST);
    }
    if (solar && !reused) {
        energy.sun = water_sun_access(pos, up, sun);
    }
    if (diffuse && !water && abs(tilt) < HORIZONTAL_COSINE) {
        energy.sky = mix(energy.sky, lateral, lateral_fraction(tilt));
    }
    return energy;
}

// Short, coherent paths through thin sheets stay in one workgroup.
// The reflection in air is accounted for separately by the GGX pass.
fn trace_crystal(q: SampleGroup, source: CrystalInput) -> WaterLight {
    var light: WaterLight;
    let up = source.up;
    let point = camera_origin() + source.pd.xyz;
    let contact = offset_interface(point, -source.geom);
    let side = direct_sky(source.first, contact, source.geom, up);
    let first = path_light(true, true, source.first, contact, source.geom, up, side, q.pixel, point, true);
    light.visibility = ice_illumination(up, first);
    let crossings = crystal_crossings();
    for (var lobe = 0u; lobe < ice_paths(); lobe++) {
        if (lobe == 0u && source.f >= 1.0) {
            continue;
        }
        var ray = begin_crystal(source, lobe == 1u);
        if (lobe == 1u) {
            ray.pos = offset_interface(point, source.geom);
        }
        for (var i = 0u; i < crossings; i++) {
            var access = first;
            var local_up = up;
            if (i > 0u && ray.medium != 0u) {
                local_up = radial_up_at(ray.pos);
                let lateral = direct_sky(ray.medium, ray.pos, ray.normal, local_up);
                access = path_light(true, true, ray.medium, ray.pos, ray.normal, local_up,
                                    lateral, q.pixel, point, false);
            }
            let hit = travel_crystal(&ray, up, local_up, access);
            if (!hit.hit) {
                break;
            }
            if (is_backing(hit)) {
                let water = is_liquid_water(ray.medium);
                if (!water) {
                    access = exterior_visibility(hit, ray.pos + ray.dir * hit.distance);
                }
                if (water || backing_lit(hit.material, access)) {
                    ray.sum += ray.weight * backing_radiance(ray, hit, up, access);
                }
                break;
            }
            if (i + 1u < crossings) {
                cross_interface(&ray, hit, up);
            }
        }
        if (lobe == 0u) {
            light.refracted = ray.sum;
        } else {
            light.reflected = ray.sum;
        }
    }
    return light;
}

// At most five followers of each of the 32 leaders can hit a seam.
var<workgroup> boundary_count: atomic<u32>;
var<workgroup> boundary_lanes: array<u32, 160>;

fn resolve_crystal(q: SampleGroup, gather: bool) {
    let c = crystal_input(q);
    if (c.first == 0u) {
        return;
    }
    var light: WaterLight;
    if (gather) {
        if (c.rim || !reuse_path(q, c.pd.xyz, c.geom, c.kind)) {
            let slot = atomicAdd(&boundary_count, 1u);
            boundary_lanes[slot] = q.cohort * 32u + q.thread;
            return;
        }
        light = filtered_light(q, c.pd.xyz, c.geom, c.kind, WaterInterface(c.face, c.surface.roughness));
    } else {
        light = trace_crystal(q, c);
        if (!c.rim) {
            publish_path(q, c.pd.xyz, c.geom, c.kind, c.face, light);
        }
    }
    write_path(q, c, light);
}
