//! Crystal paths share the water bindings. A second group owns the
//! view-independent corner samples and a queue shared by eye and reflection paths.

use std::mem::offset_of;

use super::{
    ComputePresenter, GraphPass, INTERFACE_PATH_SLOTS, Params, TERRAIN_VARIANTS, bindings::bind,
    make_pipeline_entry, make_pipeline_with_constants, storage_buffer_entry, uniform_buffer_entry,
};

// A 16-byte key and four RGB values per face. Hashing masks by the
// capacity, which must remain a power of two.
const SKY_FACES: u32 = 1 << 16;
const SKY_BYTES: u64 = SKY_FACES as u64 * size_of::<[[f32; 4]; 4]>() as u64;

// Match IceWork in common/ice_work.wgsl. A tile has 32 groups of
// 2x2 or 2x3 pixels. Submerged pixels can send out two rays each.
const LANES: u32 = 32;
const MAX_TILE_RAYS: u32 = LANES * 6 * 2;
// 448 whole tiles fit the 24 MiB budget including the directory.
// Reserve one for a tile starting just before a page boundary.
const CAPACITY: u32 = 448 * MAX_TILE_RAYS;
// Each reflected path gets a 128-byte ray and a 32-byte lobe record
// in place of primary rays. A strip must fit even with two per pixel.
const STRIP_PIXELS: u32 = 64;
const REFLECT_PIXELS: u32 = (CAPACITY * 4 / 5 / (2 * STRIP_PIXELS)) * STRIP_PIXELS;
const PAGE_RAYS: u32 = CAPACITY - MAX_TILE_RAYS;
const PAGES: u32 = 6;
const DIRECTORY_TILES: u32 = PAGES * (PAGE_RAYS / (LANES * 4));
const HEADER_BYTES: u64 = 12 * 4;
const DIRECTORY_BYTES: u64 = DIRECTORY_TILES as u64 * (1 + LANES as u64) * 4;
// Eight vec4s for the ray and three index streams. Even the primary
// layout must bind one element of the trailing runtime-sized array.
const WORK_BYTES: u64 =
    (HEADER_BYTES + DIRECTORY_BYTES).next_multiple_of(16) + CAPACITY as u64 * (8 * 16 + 3 * 4) + 32;

// Each indirect dispatch uses the first three words of a WGSL vec3
// slot. Keeping the arguments separate lets the GPU write counts in
// one dispatch and use them as indirect arguments in the next.
#[repr(C)]
struct Dispatches {
    seed: [u32; 4],
    step: [u32; 4],
    shade: [u32; 4],
    resolve: [u32; 4],
    solve: [u32; 4],
}

const _: () = {
    assert!(WORK_BYTES + size_of::<Dispatches>() as u64 <= 24 << 20);
    assert!(REFLECT_PIXELS.is_multiple_of(STRIP_PIXELS));
};

#[derive(Debug)]
pub(super) struct CrystalPipelines {
    pub(super) lighting: wgpu::ComputePipeline,
    direct: [[wgpu::ComputePipeline; 2]; 2],
    publish: wgpu::ComputePipeline,
    sky: wgpu::Buffer,
    sky_group: wgpu::BindGroup,
    queue: RayQueue,
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl CrystalPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        graph: &super::GraphPipelines,
    ) -> Self {
        let water = &graph.water_layout;
        let shadow = &graph.shadow_layout;
        let shader = &graph.water_shader;
        let sky = storage(device, "ice skylight", SKY_BYTES);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ice skylight"),
            entries: &[storage_buffer_entry(0, false)],
        });
        let sky_group = bind(
            device,
            "ice skylight",
            &layout,
            [(0, sky.as_entire_binding())],
        );
        let paths = |entry, constants: &[(&str, f64)]| {
            make_pipeline_with_constants(device, entry, &[water, &layout], shader, entry, constants)
        };
        Self {
            lighting: make_pipeline_entry(
                device,
                "graph crystal lighting",
                shadow,
                shader,
                "crystal_lighting",
            ),
            direct: [0.0, 1.0].map(|compact| {
                INTERFACE_PATH_SLOTS.map(|slots| {
                    paths(
                        "crystal",
                        &[("PATH_SLOTS", slots), ("COMPACT_INDEX", compact)],
                    )
                })
            }),
            publish: paths("publish_ice_sky", &[]),
            sky,
            sky_group,
            queue: RayQueue::new(device, params, graph),
        }
    }

    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        invalidate: bool,
        queued: bool,
    ) {
        if invalidate {
            encoder.clear_buffer(&self.sky, 0, None);
        }
        if queued {
            let work = self.queue.work.get_or_insert_with(|| {
                let rays = storage(device, "crystal rays", WORK_BYTES);
                let bindings = bind(
                    device,
                    "ice skylight and rays",
                    &self.queue.layout,
                    [
                        (0, self.sky.as_entire_binding()),
                        (1, rays.as_entire_binding()),
                    ],
                );
                Work { rays, bindings }
            });
            // Every other word is written by a producer before it is read.
            encoder.clear_buffer(&work.rays, 0, Some(HEADER_BYTES));
        }
    }

    fn crossings(scene: &ComputePresenter) -> u32 {
        2 * (1 + scene.quality.reflection_bounces.max(1))
    }

    pub(super) fn reflect(
        &self,
        pass: &mut impl GraphPass,
        scene: &ComputePresenter,
        bindings: &super::bindings::SceneBindings,
        half: (u32, u32),
    ) {
        pass.sequence("reflect", |pass| {
            self.queue.reflect(pass, bindings, half.0 * half.1, scene);
        });
    }

    pub(super) fn trace(
        &self,
        pass: &mut impl GraphPass,
        scene: &ComputePresenter,
        water: &wgpu::BindGroup,
        tiles: (u32, u32),
    ) {
        // One profiler interval covers every page, independent of viewport size.
        pass.sequence("crystal", |pass| {
            // Publish the preceding frame before either eye or reflection
            // paths start. A face touched by both ages just once per frame.
            pass.set_pipeline(&self.publish);
            pass.set_bind_group(0, water, &[]);
            pass.set_bind_group(1, &self.sky_group, &[]);
            pass.dispatch_workgroups(SKY_FACES.div_ceil(64), 1, 1);
            let groups = (tiles.0.div_ceil(8), tiles.1.div_ceil(8));
            if scene.light_table.has_bulk_crystals() {
                let rows = if scene.wide_interface() { 3 } else { 2 };
                let paths = 1 + u32::from(scene.submerged);
                self.queue.trace(
                    pass,
                    water,
                    groups.0 * groups.1,
                    LANES * 2 * rows * paths,
                    scene,
                );
            } else {
                let bank = usize::from(scene.water_pair_fraction() > 0.0);
                let compact = usize::from(scene.terrain_index_flag() == Params::COMPACT);
                pass.set_pipeline(&self.direct[compact][bank]);
                pass.set_bind_group(0, water, &[]);
                pass.set_bind_group(1, &self.sky_group, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
        });
    }
}

#[derive(Debug)]
struct Work {
    rays: wgpu::Buffer,
    bindings: wgpu::BindGroup,
}

#[derive(Debug)]
struct Transport {
    solve: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    shade: wgpu::ComputePipeline,
    lit: wgpu::ComputePipeline,
    seed_reflections: wgpu::ComputePipeline,
}

#[derive(Debug)]
struct RayQueue {
    layout: wgpu::BindGroupLayout,
    work: Option<Work>,
    controller: wgpu::BindGroup,
    commands: wgpu::Buffer,
    seed: wgpu::ComputePipeline,
    swap: wgpu::ComputePipeline,
    transport: [Transport; TERRAIN_VARIANTS.len()],
    resolve: wgpu::ComputePipeline,
    advance: wgpu::ComputePipeline,
    begin_reflections: wgpu::ComputePipeline,
    resolve_reflections: wgpu::ComputePipeline,
}

impl RayQueue {
    fn new(device: &wgpu::Device, params: &wgpu::Buffer, graph: &super::GraphPipelines) -> Self {
        let water = &graph.water_layout;
        let shader = &graph.water_shader;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ice skylight and rays"),
            entries: &[
                storage_buffer_entry(0, false),
                storage_buffer_entry(1, false),
            ],
        });
        // Only the controller writes the indirect arguments. Keeping it
        // separate from the scene also fits the eight storage binding limit.
        let control = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crystal queue control"),
            entries: &[uniform_buffer_entry(0), storage_buffer_entry(19, false)],
        });
        let commands = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crystal dispatch counts"),
            size: size_of::<Dispatches>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let controller = bind(
            device,
            "crystal queue control",
            &control,
            [
                (0, params.as_entire_binding()),
                (19, commands.as_entire_binding()),
            ],
        );
        let stage = |entry, inputs| {
            make_pipeline_with_constants(device, entry, &[inputs, &layout], shader, entry, &[])
        };
        let reflection = |entry, constants: &[(&str, f64)]| {
            make_pipeline_with_constants(
                device,
                entry,
                &[&graph.reflect_layout, &layout],
                &graph.reflect_shader,
                entry,
                constants,
            )
        };
        Self {
            begin_reflections: stage("begin_reflections", &control),
            resolve_reflections: reflection("resolve_reflections", &[]),
            seed: stage("seed_ice", water),
            swap: stage("swap_ice", &control),
            transport: TERRAIN_VARIANTS.map(|constants| {
                let kernel = |entry| {
                    make_pipeline_with_constants(
                        device,
                        entry,
                        &[water, &layout],
                        shader,
                        entry,
                        constants,
                    )
                };
                Transport {
                    solve: kernel("solve_ice"),
                    step: kernel("step_ice"),
                    shade: kernel("shade_ice"),
                    lit: kernel("lit_ice"),
                    seed_reflections: reflection("seed_reflections", constants),
                }
            }),
            resolve: stage("resolve_ice", water),
            advance: stage("advance_ice", &control),
            commands,
            controller,
            layout,
            work: None,
        }
    }

    fn control(&self, pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.controller, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn indirect(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        inputs: &wgpu::BindGroup,
        pipeline: &wgpu::ComputePipeline,
        offset: usize,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, inputs, &[]);
        pass.dispatch_workgroups_indirect(&self.commands, offset as u64);
    }

    fn transport(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        water: &wgpu::BindGroup,
        kernels: &Transport,
        crossings: u32,
    ) {
        for _ in 0..crossings {
            self.control(pass, &self.swap);
            self.indirect(pass, water, &kernels.solve, offset_of!(Dispatches, solve));
            self.indirect(pass, water, &kernels.step, offset_of!(Dispatches, step));
        }
        self.indirect(pass, water, &kernels.shade, offset_of!(Dispatches, shade));
    }

    fn reflect(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bindings: &super::bindings::SceneBindings,
        pixels: u32,
        scene: &ComputePresenter,
    ) {
        let kernels = &self.transport[scene.terrain_variant()];
        let crossings = CrystalPipelines::crossings(scene);
        let work = self.work.as_ref().expect("prepared crystal queue");
        pass.set_bind_group(1, &work.bindings, &[]);
        // Budget for two transmissions per pixel. Each completed lobe
        // releases a slot, so later pages can have zero groups.
        for _ in 0..pixels.div_ceil(REFLECT_PIXELS) {
            self.control(pass, &self.begin_reflections);
            self.indirect(
                pass,
                &bindings.reflect,
                &kernels.seed_reflections,
                offset_of!(Dispatches, seed),
            );
            self.transport(pass, &bindings.water, kernels, crossings);
            self.indirect(
                pass,
                &bindings.reflect,
                &self.resolve_reflections,
                offset_of!(Dispatches, resolve),
            );
        }
    }

    fn trace(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        water: &wgpu::BindGroup,
        mut tiles: u32,
        rays_per_tile: u32,
        scene: &ComputePresenter,
    ) {
        let kernels = &self.transport[scene.terrain_variant()];
        let crossings = CrystalPipelines::crossings(scene);
        let work = self.work.as_ref().expect("prepared crystal queue");
        pass.set_bind_group(1, &work.bindings, &[]);
        // Only the first dispatch of a region needs all tiles. It assigns
        // one contiguous range per active tile. Later pages can be empty
        // even at full resolution, so the GPU supplies their group counts.
        let per_page = PAGE_RAYS / rays_per_tile;
        while tiles > 0 {
            let region = tiles.min(PAGES * per_page);
            tiles -= region;
            let pages = region.div_ceil(per_page);
            for page in 0..pages {
                if page == 0 {
                    pass.set_pipeline(&self.seed);
                    pass.set_bind_group(0, water, &[]);
                    pass.dispatch_workgroups(region, 1, 1);
                } else {
                    self.indirect(pass, water, &self.seed, offset_of!(Dispatches, seed));
                }
                self.transport(pass, water, kernels, crossings);
                self.indirect(pass, water, &kernels.lit, offset_of!(Dispatches, shade));
                self.indirect(pass, water, &self.resolve, offset_of!(Dispatches, resolve));
                if tiles > 0 || page + 1 < pages {
                    self.control(pass, &self.advance);
                }
            }
        }
    }
}

#[test]
fn queue_storage_matches_the_shader_and_fits_the_dispatch_limit() {
    use crate::shader::{resolve_includes, sources};

    fn structure<'a>(module: &'a naga::Module, name: &str) -> (&'a [naga::StructMember], u64) {
        module
            .types
            .iter()
            .find_map(|(_, ty)| {
                if ty.name.as_deref() == Some(name)
                    && let naga::TypeInner::Struct { members, span } = &ty.inner
                {
                    return Some((members.as_slice(), u64::from(*span)));
                }
                None
            })
            .unwrap()
    }
    let parse = |src| naga::front::wgsl::parse_str(&resolve_includes(src)).unwrap();
    let water = parse(sources::WATER_WGSL);
    let reflect = parse(sources::REFLECT_WGSL);
    let (members, work) = structure(&water, "IceWork");
    let (args, commands) = structure(&water, "IceDispatch");
    let (_, face) = structure(&water, "SkyFace");
    let (secondary, _) = structure(&reflect, "IceWork");
    // Transport is shared. Every field up to and including rays must
    // start at the same byte in the eye and reflection shaders.
    for (a, b) in members
        .iter()
        .zip(secondary)
        .take_while(|(a, _)| a.name.as_deref() != Some("lobes"))
    {
        assert_eq!((&a.name, a.offset), (&b.name, b.offset));
    }
    let (_, ray_bytes) = structure(&reflect, "CrystalRay");
    let (_, lobe_bytes) = structure(&reflect, "LobePair");
    let offset = |field| {
        u64::from(
            secondary
                .iter()
                .find(|m| m.name.as_deref() == Some(field))
                .unwrap()
                .offset,
        )
    };
    let rays = u64::from(2 * REFLECT_PIXELS);
    assert_eq!(offset("lobes") - offset("rays"), rays * ray_bytes);
    assert!(offset("lobes") + rays * lobe_bytes <= WORK_BYTES);
    assert_eq!(work, WORK_BYTES);
    assert_eq!(commands, size_of::<Dispatches>() as u64);
    assert_eq!(face * u64::from(SKY_FACES), SKY_BYTES);
    assert_eq!(
        u64::from(
            members
                .iter()
                .find(|m| m.name.as_deref() == Some("base"))
                .unwrap()
                .offset
        ),
        HEADER_BYTES
    );
    assert_eq!(
        args.iter()
            .map(|field| field.offset as usize)
            .collect::<Vec<_>>(),
        [
            offset_of!(Dispatches, seed),
            offset_of!(Dispatches, step),
            offset_of!(Dispatches, shade),
            offset_of!(Dispatches, resolve),
            offset_of!(Dispatches, solve)
        ]
    );
    // A cold page with a miss for every ray runs four integrals per
    // workgroup, plus one solar and one zenith thread per ray.
    let groups = CAPACITY.div_ceil(4) + 2 * CAPACITY.div_ceil(64);
    assert!(groups <= wgpu::Limits::default().max_compute_workgroups_per_dimension);
}

#[test]
fn reflection_pages_cover_partial_strips_at_maximum_transmission() {
    // Two active transmissions per lane leave the fewest strips per
    // page. A shorter path returns capacity without claiming more pixels.
    for (width, height) in [(1, 1), (REFLECT_PIXELS / 4 + 1, 4), (641, 363)] {
        let pixels = width * height;
        let mut visited = vec![false; pixels as usize];
        let mut strips = 0;
        for _ in 0..pixels.div_ceil(REFLECT_PIXELS) {
            let remaining = pixels.div_ceil(STRIP_PIXELS) - strips;
            let accepted = remaining.min(REFLECT_PIXELS / STRIP_PIXELS);
            let start = strips * STRIP_PIXELS;
            strips += accepted;
            for lane in start..(strips * STRIP_PIXELS).min(pixels) {
                let row = 4 * (lane / (4 * width));
                let rows = (height - row).min(4);
                let slot = lane - row * width;
                let index = (row + slot % rows) * width + slot / rows;
                assert!(!std::mem::replace(&mut visited[index as usize], true));
            }
        }
        assert!(visited.into_iter().all(std::convert::identity));
    }
}
