var<workgroup> tile_begin: u32;
var<workgroup> tile_jobs: atomic<u32>;

fn ice_slot(start: u32, cohort: u32, mask: u32) -> u32 {
    let before = mask & ((1u << cohort) - 1u);
    return start + (mask >> COHORTS) + countOneBits(before) * ice_paths();
}

fn page_offset(first: u32) -> u32 {
    return select(ICE_JOBS, first % PAGE_JOBS, first / PAGE_JOBS == (ice_work.page % PAGES));
}

fn region_tiles() -> u32 {
    let tile_rays = TILE_LANES * 2u * ice_rows() * ice_paths();
    return PAGES * (PAGE_JOBS / tile_rays);
}

fn ice_tile(block: u32) -> vec2<u32> {
    let id = (ice_work.page / PAGES) * region_tiles() + block;
    let width = (params.width + 15u) / 16u;
    return vec2<u32>(id % width, id / width);
}

// Each field starts at a 16-byte boundary, matching Dispatches in Rust.
struct IceDispatch {
    seed: vec3<u32>,
    step: vec3<u32>,
    shade: vec3<u32>,
    resolve: vec3<u32>,
    solve: vec3<u32>,
}
@group(0) @binding(19) var<storage, read_write> commands: IceDispatch;

fn active_tiles() -> u32 {
    let width = (params.width + 15u) / 16u;
    let height = 4u * ice_rows();
    let tiles = width * ((params.height + height - 1u) / height);
    let region = region_tiles();
    let n = min(region, tiles - (ice_work.page / PAGES) * region);
    return select(0u, n, atomicLoad(&ice_work.counts[ICE_REGION_RAYS]) > (ice_work.page % PAGES) * PAGE_JOBS);
}

fn reset_page() {
    ice_work.phase = 0u;
    atomicStore(&ice_work.counts[ICE_NEXT_MEDIUM], 0u);
    atomicStore(&ice_work.counts[ICE_END_COUNT], 0u);
    atomicStore(&ice_work.counts[ICE_MISS_COUNT], 0u);
}

@compute @workgroup_size(1)
fn advance_ice() {
    ice_work.page++;
    if (ice_work.page % PAGES == 0u) {
        atomicStore(&ice_work.counts[ICE_REGION_RAYS], 0u);
    }
    commands.seed = vec3<u32>(active_tiles(), 1u, 1u);
    reset_page();
}

// The primary paths have been consumed. Each half-resolution pixel
// can contribute a transmission at either of the two specular hits.
@compute @workgroup_size(1)
fn begin_reflections() {
    ice_work.page = REFLECTION_PAGE;
    let size = half_render_size(params.width, params.height);
    let groups = (size.x * size.y + REFLECT_LANES - 1u) / REFLECT_LANES;
    let left = groups - atomicLoad(&ice_work.reflected_groups);
    // WebGPU guarantees 65535 workgroups per dimension. Another
    // page can pick up the remaining strips even at native 8K.
    commands.seed = vec3<u32>(min(left, 65535u), 1u, 1u);
    atomicStore(&ice_work.reserved_rays, 0u);
    atomicStore(&ice_work.counts[ICE_REGION_RAYS], 0u);
    reset_page();
}

// Four 16-lane corner integrals per group. Zenith and sun rays
// each occupy whole workgroups, one invocation per path.
fn corner_groups() -> u32 {
    return (ice_work.pending + 3u) / 4u;
}

fn medium_groups() -> u32 {
    return (ice_work.in_medium + 63u) / 64u;
}

@compute @workgroup_size(1)
fn swap_ice() {
    ice_work.phase++;
    ice_work.in_medium = atomicExchange(&ice_work.counts[ICE_NEXT_MEDIUM], 0u);
    ice_work.ready = ice_work.in_medium + atomicExchange(&ice_work.counts[ICE_NEXT_AIR], 0u);
    let groups = vec3<u32>((ice_work.ready + 63u) / 64u, 1u, 1u);
    ice_work.pending = atomicExchange(&ice_work.counts[ICE_MISS_COUNT], 0u);
    commands.solve = vec3<u32>(corner_groups() + 2u * medium_groups(), 1u, 1u);
    commands.step = groups;
    if (ice_work.phase == 1u) {
        commands.shade = groups;
        if (secondary_page()) {
            let rays = atomicLoad(&ice_work.counts[ICE_REGION_RAYS]);
            commands.resolve = vec3<u32>((rays + 63u) / 64u, 1u, 1u);
        } else {
            commands.resolve = vec3<u32>(active_tiles(), 1u, 1u);
        }
    }
}

fn store_sun(id: u32, sun: vec3<f32>) {
    ice_work.rays[id].sun_r = sun.x;
    ice_work.rays[id].sun_g = sun.y;
    ice_work.rays[id].sun_b = sun.z;
}

fn queued_id(item: u32) -> u32 {
    if ((ice_work.phase & 1u) == 1u) {
        return ice_work.even[item];
    }
    return ice_work.odd[item];
}

var<workgroup> side_light: array<vec3<f32>, 64>;

@compute @workgroup_size(64)
fn solve_ice(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let zenith = corner_groups() * 64u;
    let sun = zenith + medium_groups() * 64u;
    let index = gid.x / 16u;
    let active_ray = index < ice_work.pending;
    var id: u32;
    var base: vec3<f32>;
    var f: vec2<f32>;
    if (active_ray) {
        id = ice_work.backing[ICE_JOBS - 1u - index];
        let outward = ice_work.rays[id].normal;
        let pos = ice_work.rays[id].pos;
        f = ice_face_uv(pos, outward);
        base = ice_face_base(pos, outward);
        side_light[lane] = sky_quadrature(base, outward, lane % 16u);
    }
    workgroupBarrier();
    var lateral: vec3<f32>;
    var solar = false;
    if (active_ray && (lane % 16u) == 0u) {
        var corners: mat3x4<f32>;
        for (var j = 0u; j < 4u; j++) {
            var sum = vec3<f32>(0.0);
            for (var i = 0u; i < 4u; i++) {
                sum += side_light[lane + j * 4u + i];
            }
            corners[0][j] = sum.r * 0.25;
            corners[1][j] = sum.g * 0.25;
            corners[2][j] = sum.b * 0.25;
        }
        let slot = ice_work.rays[id].slot;
        lateral = record_sky(slot, base, corners, f);
    } else if (gid.x >= zenith && gid.x - zenith < ice_work.in_medium) {
        id = queued_id(gid.x - zenith);
        if (ice_work.rays[id].slot != SKY_READY) {
            return;
        }
        lateral = ice_work.rays[id].sky;
    } else if (gid.x >= sun && gid.x - sun < ice_work.in_medium) {
        id = queued_id(gid.x - sun);
        solar = true;
    } else {
        return;
    }
    let pixel_index = ice_work.rays[id].pixel;
    let pixel = vec2<u32>(pixel_index % params.width, pixel_index / params.width);
    let normal = ice_work.rays[id].normal;
    let pos = ice_work.rays[id].pos;
    let first = !secondary_page() && ice_work.phase == 1u;
    var point = pos;
    if (first) {
        point = camera_origin() + textureLoad(pos_depth_in, pixel, 0).xyz;
    }
    let up = radial_up_at(point);
    let access = path_light(solar, !solar, ice_work.rays[id].medium, pos, normal, up, lateral, pixel, point, first);
    if (solar) {
        store_sun(id, access.sun);
    } else {
        ice_work.rays[id].sky = access.sky;
    }
}

// One invocation per pixel. Only the first row of lanes publishes the
// leaders used for classification. Paired diagonal samples always trace
// their own path, and both leaders publish before the resolve filter.
var<workgroup> ray_masks: array<atomic<u32>, TILE_LANES>;
var<workgroup> ray_tickets: array<u32, TILE_LANES>;

@compute @workgroup_size(TILE_LANES * COHORTS)
fn seed_ice(@builtin(workgroup_id) block: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = ice_tile(block.x);
    let rows = ice_rows();
    let lobes = ice_paths();
    let thread = lane % TILE_LANES;
    let cohort = lane / TILE_LANES;
    let index = block.x * TILE_LANES + thread;
    let classify = (ice_work.page % PAGES) == 0u;
    if (!classify && lane == 0u) {
        tile_begin = page_offset(ice_work.base[block.x]);
    }
    let q = tile_sample(tile, thread, cohort, pair_tile(tile, false), rows);
    var c: CrystalInput;
    if (classify && cohort < 2u * rows) {
        c = crystal_input(q);
        if (c.first != 0u && cohort == 0u && !c.rim) {
            publish_path(q, c.pd.xyz, c.geom, c.kind, c.face, WaterLight());
        }
    }
    workgroupBarrier();
    if (classify && c.first != 0u &&
        (c.rim || cohort == 0u || !reuse_path(q, c.pd.xyz, c.geom, c.kind))) {
        atomicOr(&ray_masks[thread], 1u << cohort);
    }
    workgroupBarrier();
    if (cohort == 0u) {
        if (classify) {
            let mask = atomicLoad(&ray_masks[thread]);
            let ticket = atomicAdd(&tile_jobs, countOneBits(mask) * lobes);
            let value = (ticket << COHORTS) | mask;
            ice_work.tickets[index] = value;
            ray_tickets[thread] = value;
        } else {
            ray_tickets[thread] = ice_work.tickets[index];
        }
    }
    workgroupBarrier();
    if (lane == 0u && classify) {
        let count = atomicLoad(&tile_jobs);
        var base = PAGES * PAGE_JOBS;
        if (count != 0u) {
            base = atomicAdd(&ice_work.counts[ICE_REGION_RAYS], count);
        }
        ice_work.base[block.x] = base;
        tile_begin = page_offset(base);
    }
    let first = workgroupUniformLoad(&tile_begin);
    let mask = ray_tickets[thread];
    if (first == ICE_JOBS || (mask & (1u << cohort)) == 0u) {
        return;
    }
    if (!classify) {
        c = crystal_input(q);
    }
    let first_id = ice_slot(first, cohort, mask);
    for (var lobe = 0u; lobe < lobes; lobe++) {
        let id = first_id + lobe;
        var ray: CrystalRay;
        if (lobe == 1u || c.f < 1.0) {
            ray = begin_crystal(c, lobe == 1u);
            ray.pixel = q.pixel.y * params.width + q.pixel.x;
            request_sky(id, &ray, c.first, c.up);
            enqueue_ice(id, false);
        }
        ice_work.rays[id] = ray;
    }
}

fn ray_access(ray: CrystalRay) -> WaterLightAccess {
    return WaterLightAccess(vec3<f32>(ray.sun_r, ray.sun_g, ray.sun_b), ray.sky);
}

fn ray_origin_point(index: u32) -> vec3<f32> {
    let pixel = vec2<u32>(index % params.width, index / params.width);
    return camera_origin() + textureLoad(pos_depth_in, pixel, 0).xyz;
}

@compute @workgroup_size(64)
fn step_ice(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ice_work.ready) {
        return;
    }
    let phase = ice_work.phase;
    let item = select(gid.x, ICE_JOBS - (ice_work.ready - gid.x), gid.x >= ice_work.in_medium);
    let id = queued_id(item);
    var ray = ice_work.rays[id];
    let secondary = secondary_page();
    var entry = ray.pos;
    if (!secondary) {
        entry = ray_origin_point(ray.pixel);
    }
    let up = radial_up_at(entry);
    var local_up = up;
    if (!secondary && phase > 1u && ray.medium != 0u) {
        local_up = radial_up_at(ray.pos);
    }
    let access = ray_access(ray);
    if (!secondary && phase == 1u) {
        ray.visibility = ice_illumination(up, access);
        if (is_liquid_water(ray.medium)) {
            ray.pos = offset_interface(entry, ray.normal);
        }
    }
    let hit = travel_crystal(&ray, up, local_up, access, secondary);
    if (hit.hit && is_backing(hit)) {
        // Once the path ends, reuse the sky slot and frost layer.
        ray.normal = hit.normal;
        ray.slot = pack_gbuffer_material_body(hit.material, hit.body_index + 1u);
        ray.layer = vec4<u32>(vec3<u32>(hit.voxel), bitcast<u32>(hit.distance));
        ice_work.rays[id] = ray;
        ice_work.backing[reserve_rays(ICE_END_COUNT, 1u)] = id;
    } else if (!hit.hit || phase == crystal_crossings()) {
        ice_work.rays[id].sum = ray.sum;
        if (!secondary && phase == 1u) {
            ice_work.rays[id].visibility = ray.visibility;
        }
    } else {
        cross_interface(&ray, hit, up);
        if (ray.medium != 0u) {
            request_sky(id, &ray, ray.medium, radial_up_at(ray.pos));
        }
        ice_work.rays[id] = ray;
        enqueue_ice(id, ray.medium == 0u);
    }
}

fn backing_hit(ray: CrystalRay) -> RayHit {
    return RayHit(true, vec3<i32>(ray.layer.xyz), vec3<i32>(ray.normal), ray.normal,
                  bitcast<f32>(ray.layer.w), unpack_gbuffer_material(ray.slot),
                  unpack_gbuffer_body_slot(ray.slot) - 1u);
}

@compute @workgroup_size(64)
fn shade_ice(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&ice_work.counts[ICE_END_COUNT])) {
        return;
    }
    let id = ice_work.backing[gid.x];
    let ray = ice_work.rays[id];
    if (secondary_page()) {
        let hit = backing_hit(ray);
        let solid = shade_reflection_hit(hit, ray.pos + ray.dir * hit.distance);
        ice_work.rays[id].sum = ray.sum + ray.weight * solid.radiance;
        return;
    }
    if (!is_liquid_water(ray.medium)) {
        let hit = backing_hit(ray);
        let access = exterior_visibility(hit, ray.pos + ray.dir * hit.distance);
        if (!backing_lit(hit.material, access)) {
            return;
        }
        store_sun(id, access.sun);
        ice_work.rays[id].sky = access.sky;
    }
    // No refracted paths remain. Reuse their index buffer for lit hits.
    ice_work.even[reserve_rays(ICE_MISS_COUNT, 1u)] = id;
}

@compute @workgroup_size(64)
fn lit_ice(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&ice_work.counts[ICE_MISS_COUNT])) {
        return;
    }
    let id = ice_work.even[gid.x];
    let ray = ice_work.rays[id];
    let up = radial_up_at(ray_origin_point(ray.pixel));
    let value = backing_radiance(ray, backing_hit(ray), up, ray_access(ray));
    ice_work.rays[id].sum = ray.sum + ray.weight * value;
}

@compute @workgroup_size(TILE_LANES * COHORTS)
fn resolve_ice(@builtin(workgroup_id) block: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        tile_begin = page_offset(ice_work.base[block.x]);
    }
    let first = workgroupUniformLoad(&tile_begin);
    if (first == ICE_JOBS) {
        return;
    }
    let thread = lane % TILE_LANES;
    let cohort = lane / TILE_LANES;
    let mask = ice_work.tickets[block.x * TILE_LANES + thread];
    let tile = ice_tile(block.x);
    let rows = ice_rows();
    let q = tile_sample(tile, thread, cohort, pair_tile(tile, false), rows);
    var c: CrystalInput;
    if (cohort < 2u * rows) {
        c = crystal_input(q);
    }
    let valid = c.first != 0u;
    let own = (mask & (1u << cohort)) != 0u;
    var light: WaterLight;
    if (valid && own) {
        let slot = ice_slot(first, cohort, mask);
        light.refracted = ice_work.rays[slot].sum;
        light.visibility = ice_work.rays[slot].visibility;
        if (ice_paths() == 2u) {
            light.reflected = ice_work.rays[slot + 1u].sum;
        }
        if (!c.rim) {
            publish_path(q, c.pd.xyz, c.geom, c.kind, c.face, light);
        }
    }
    workgroupBarrier();
    if (!valid) {
        return;
    }
    if (!own) {
        light = filtered_light(q, c.pd.xyz, c.geom, c.kind, WaterInterface(c.face, c.surface.roughness));
    }
    write_path(q, c, light);
}
