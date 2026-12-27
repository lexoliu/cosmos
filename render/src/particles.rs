//! 100,000-slot GPU free-list compute particle system with S64 collision,
//! radial planetary gravity, weather wind coupling, and 16x16 screen-tile-binned
//! depth-sorted HDR compositing (zero write races).

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::util::DeviceExt as _;

use crate::shader::{resolve_includes, sources};

/// Fixed GPU particle pool capacity from Spec 05.
pub const MAX_PARTICLES: u32 = 100_000;
/// Screen-space tile edge length in pixels.
pub const PARTICLE_TILE_SIZE: u32 = 16;
/// Maximum sorted particles retained per 16x16 tile.
pub const MAX_PARTICLES_PER_TILE: u32 = 64;
/// Maximum batched emitter commands per frame.
pub const MAX_EMITTER_COMMANDS: usize = 256;

/// All 12 gameplay particle emitter categories from Spec 05.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleEmitterType {
    /// Solid rock/material fragments ejected when breaking voxels.
    MiningDebris = 0,
    /// Subtle dust puff emitted on voxel placement.
    BlockPlace = 1,
    /// Buoyant self-luminous fire embers and flames.
    Fire = 2,
    /// Rising alpha-blended smoke plume coupled to wind.
    Smoke = 3,
    /// High-velocity incandescent metallic sparks with bounce restitution.
    Sparks = 4,
    /// Fast wind-driven precipitation streaks.
    Rain = 5,
    /// Gently drifting snow flakes.
    Snow = 6,
    /// High-energy additive thruster exhaust jet.
    ThrusterExhaust = 7,
    /// Omnidirectional blast burst.
    Explosion = 8,
    /// Ballistic water droplets from surface impacts.
    WaterSplash = 9,
    /// Wind-tossed foliage flakes.
    LeafRustle = 10,
    /// Rising incandescent magma bubbles.
    LavaBubble = 11,
}

impl ParticleEmitterType {
    /// True for self-luminous additive radiance emitters (fire, sparks,
    /// thrusters, explosion flash, lava bubbles); false for alpha-blended
    /// volumetric/solid emitters (smoke, debris, rain, snow, splashes).
    #[must_use]
    pub const fn is_additive(self) -> bool {
        matches!(
            self,
            Self::Fire | Self::Sparks | Self::ThrusterExhaust | Self::Explosion | Self::LavaBubble
        )
    }
}

/// CPU-side emitter request queued for the next GPU particle emit dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleEmitterRequest {
    /// Gameplay particle category selecting default physics/blend behavior.
    pub emitter_type: ParticleEmitterType,
    /// Emitter origin in world coordinates (metres).
    pub origin_m: [f32; 3],
    /// Half-extent of random spawn jitter around `origin_m` (metres).
    pub origin_spread_m: f32,
    /// Base initial velocity vector (m/s).
    pub velocity_m_s: [f32; 3],
    /// Random per-particle velocity jitter magnitude (m/s).
    pub velocity_jitter_m_s: f32,
    /// Linear HDR RGBA particle radiance/color and opacity.
    pub color: [f32; 4],
    /// Billboard diameter in metres.
    pub size_m: f32,
    /// Initial particle lifetime in seconds.
    pub life_s: f32,
    /// Aerodynamic drag coefficient (s⁻¹).
    pub drag: f32,
    /// Multiplier applied to planetary radial gravity (negative for buoyancy).
    pub gravity_scale: f32,
    /// Coefficient of restitution `[0, 1]` on S64 voxel collisions.
    pub bounce_restitution: f32,
    /// Number of particles to emit from the GPU free list.
    pub count: u32,
    /// Deterministic per-burst PRNG seed.
    pub seed: u32,
    /// Override blend mode (`None` uses `emitter_type.is_additive()`).
    pub additive_override: Option<bool>,
}

impl ParticleEmitterRequest {
    /// Build a tuned Spec 05 preset emitter request for `emitter_type`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "explicit physical parameter table for all 12 Spec 05 particle categories"
    )]
    pub const fn preset(
        emitter_type: ParticleEmitterType,
        origin_m: [f32; 3],
        count: u32,
        seed: u32,
    ) -> Self {
        match emitter_type {
            ParticleEmitterType::MiningDebris => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.35,
                velocity_m_s: [0.0, 2.5, 0.0],
                velocity_jitter_m_s: 2.0,
                color: [0.45, 0.42, 0.38, 1.0],
                size_m: 0.14,
                life_s: 1.2,
                drag: 0.4,
                gravity_scale: 1.0,
                bounce_restitution: 0.35,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::BlockPlace => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.5,
                velocity_m_s: [0.0, 0.8, 0.0],
                velocity_jitter_m_s: 0.9,
                color: [0.68, 0.65, 0.60, 0.75],
                size_m: 0.28,
                life_s: 0.9,
                drag: 1.8,
                gravity_scale: 0.15,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Fire => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.25,
                velocity_m_s: [0.0, 2.4, 0.0],
                velocity_jitter_m_s: 0.8,
                color: [4.5, 1.8, 0.25, 0.95],
                size_m: 0.32,
                life_s: 0.8,
                drag: 0.6,
                gravity_scale: -0.25,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Smoke => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.3,
                velocity_m_s: [0.0, 1.6, 0.0],
                velocity_jitter_m_s: 0.6,
                color: [0.22, 0.22, 0.24, 0.85],
                size_m: 0.55,
                life_s: 2.5,
                drag: 0.9,
                gravity_scale: -0.08,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Sparks => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.1,
                velocity_m_s: [0.0, 3.5, 0.0],
                velocity_jitter_m_s: 3.5,
                color: [8.0, 4.5, 1.0, 1.0],
                size_m: 0.08,
                life_s: 0.9,
                drag: 0.2,
                gravity_scale: 1.0,
                bounce_restitution: 0.65,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Rain => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 8.0,
                velocity_m_s: [0.0, -14.0, 0.0],
                velocity_jitter_m_s: 0.8,
                color: [0.65, 0.78, 0.92, 0.55],
                size_m: 0.08,
                life_s: 1.8,
                drag: 0.3,
                gravity_scale: 0.4,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Snow => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 10.0,
                velocity_m_s: [0.0, -1.8, 0.0],
                velocity_jitter_m_s: 0.6,
                color: [0.95, 0.97, 1.0, 0.9],
                size_m: 0.12,
                life_s: 4.0,
                drag: 1.6,
                gravity_scale: 0.08,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::ThrusterExhaust => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.15,
                velocity_m_s: [0.0, -12.0, 0.0],
                velocity_jitter_m_s: 1.5,
                color: [3.2, 5.5, 9.5, 0.95],
                size_m: 0.36,
                life_s: 0.45,
                drag: 0.5,
                gravity_scale: 0.0,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::Explosion => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.4,
                velocity_m_s: [0.0, 2.0, 0.0],
                velocity_jitter_m_s: 9.0,
                color: [7.5, 3.2, 0.5, 1.0],
                size_m: 0.65,
                life_s: 1.1,
                drag: 1.4,
                gravity_scale: 0.3,
                bounce_restitution: 0.2,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::WaterSplash => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.3,
                velocity_m_s: [0.0, 4.0, 0.0],
                velocity_jitter_m_s: 2.2,
                color: [0.75, 0.88, 0.98, 0.8],
                size_m: 0.15,
                life_s: 0.85,
                drag: 0.35,
                gravity_scale: 1.0,
                bounce_restitution: 0.2,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::LeafRustle => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 1.2,
                velocity_m_s: [0.5, -0.7, 0.3],
                velocity_jitter_m_s: 0.6,
                color: [0.22, 0.58, 0.18, 0.95],
                size_m: 0.14,
                life_s: 2.8,
                drag: 2.0,
                gravity_scale: 0.12,
                bounce_restitution: 0.0,
                count,
                seed,
                additive_override: None,
            },
            ParticleEmitterType::LavaBubble => Self {
                emitter_type,
                origin_m,
                origin_spread_m: 0.3,
                velocity_m_s: [0.0, 2.6, 0.0],
                velocity_jitter_m_s: 1.2,
                color: [6.0, 1.6, 0.12, 1.0],
                size_m: 0.22,
                life_s: 0.75,
                drag: 0.2,
                gravity_scale: 1.0,
                bounce_restitution: 0.1,
                count,
                seed,
                additive_override: None,
            },
        }
    }
}

/// GPU particle layout (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ParticleGpu {
    /// `xyz` = world position (m), `w` = billboard size (m).
    pub pos_size: [f32; 4],
    /// `xyz` = velocity (m/s), `w` = remaining lifetime (s).
    pub vel_life: [f32; 4],
    /// Linear HDR RGBA radiance/albedo and opacity.
    pub color: [f32; 4],
    /// `[emitter_type, alive_flag, seed, flags] (bit 0 additive, upper bits debris visibility)`.
    pub meta: [u32; 4],
    /// `[max_life_s, drag, gravity_scale, bounce_restitution]`.
    pub phys: [f32; 4],
}

/// GPU emitter command layout (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EmitterCommandGpu {
    origin_spread: [f32; 4],
    vel_jitter: [f32; 4],
    color: [f32; 4],
    size_life_drag_grav: [f32; 4],
    meta: [u32; 4],
    dispatch_bounce: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ParticleCountersGpu {
    free_count: i32,
    alive_count: u32,
    command_count: u32,
    total_to_emit: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TileMetaGpu {
    tiles_x: u32,
    tiles_y: u32,
    max_per_tile: u32,
    _pad: u32,
}

/// Owns the 100k particle pool, free-list stack, tile-binning storage, and all
/// particle compute pipelines.
#[derive(Debug)]
pub struct ParticleSystem {
    particles_buf: wgpu::Buffer,
    free_list_buf: wgpu::Buffer,
    counters_buf: wgpu::Buffer,
    commands_buf: wgpu::Buffer,

    tile_meta_buf: wgpu::Buffer,
    tile_counts_buf: wgpu::Buffer,
    tile_indices_buf: wgpu::Buffer,
    allocated_tiles: u32,
    last_tiles: (u32, u32),

    pending_commands: Vec<EmitterCommandGpu>,
    pending_total_emit: u32,
    /// Conservative upper bound on remaining particle lifetime (seconds) so
    /// frames with zero live particles skip update, tile-binning, and full-res copy.
    remaining_max_life_s: f32,

    emit_pipeline: wgpu::ComputePipeline,
    emit_bgl: wgpu::BindGroupLayout,
    update_pipeline: wgpu::ComputePipeline,
    update_bgl: wgpu::BindGroupLayout,
    bin_pipeline: wgpu::ComputePipeline,
    bin_bgl: wgpu::BindGroupLayout,
    render_pipeline: wgpu::ComputePipeline,
    render_bgl: wgpu::BindGroupLayout,
}

impl ParticleSystem {
    /// Allocate the 100,000-slot particle pool, atomic free-list stack, 16×16
    /// screen tile-binning buffers, and emit/update/bin/render compute pipelines.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        reason = "MAX_PARTICLES (100_000) fits in i32 and explicit bind-group layouts mirror WGSL"
    )]
    pub fn new(device: &wgpu::Device, max_width: u32, max_height: u32) -> Self {
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles pool 100k"),
            size: u64::from(MAX_PARTICLES) * std::mem::size_of::<ParticleGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_free: Vec<u32> = (0..MAX_PARTICLES).collect();
        let free_list_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles free list 100k"),
            contents: cast_slice(&initial_free),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let counters_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles counters"),
            contents: bytemuck::bytes_of(&ParticleCountersGpu {
                free_count: MAX_PARTICLES as i32,
                alive_count: 0,
                command_count: 0,
                total_to_emit: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let commands_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles emitter commands"),
            size: (MAX_EMITTER_COMMANDS * std::mem::size_of::<EmitterCommandGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tile_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles tile meta"),
            contents: bytemuck::bytes_of(&TileMetaGpu {
                tiles_x: max_width.max(1).div_ceil(PARTICLE_TILE_SIZE),
                tiles_y: max_height.max(1).div_ceil(PARTICLE_TILE_SIZE),
                max_per_tile: MAX_PARTICLES_PER_TILE,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (tile_counts_buf, tile_indices_buf, allocated_tiles) =
            create_tile_buffers(device, max_width, max_height);

        let emit_shader = make_shader(device, "particle_emit.wgsl", sources::PARTICLE_EMIT_WGSL);
        let update_shader = make_shader(
            device,
            "particle_update.wgsl",
            sources::PARTICLE_UPDATE_WGSL,
        );
        let render_shader = make_shader(
            device,
            "particle_render.wgsl",
            sources::PARTICLE_RENDER_WGSL,
        );

        let emit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle emit bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
            ],
        });
        let emit_pipeline = make_pipeline(device, "particle emit", &emit_bgl, &emit_shader, "main");

        let update_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle update bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                uniform_entry(5),
                storage_entry(15, true),
                crate::atmosphere::sampler_entry(20),
                crate::atmosphere::tex_2d_filterable_entry(21),
            ],
        });
        let update_pipeline = make_pipeline(
            device,
            "particle update",
            &update_bgl,
            &update_shader,
            "main",
        );

        let bin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle bin bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let bin_pipeline =
            make_pipeline(device, "particle bin", &bin_bgl, &render_shader, "bin_main");

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle render bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                tex_2d_unfilterable_entry(5),
                tex_2d_unfilterable_entry(6),
                storage_2d_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let render_pipeline = make_pipeline(
            device,
            "particle render",
            &render_bgl,
            &render_shader,
            "main",
        );

        Self {
            particles_buf,
            free_list_buf,
            counters_buf,
            commands_buf,
            tile_meta_buf,
            tile_counts_buf,
            tile_indices_buf,
            allocated_tiles,
            last_tiles: (
                max_width.max(1).div_ceil(PARTICLE_TILE_SIZE),
                max_height.max(1).div_ceil(PARTICLE_TILE_SIZE),
            ),
            pending_commands: Vec::new(),
            pending_total_emit: 0,
            remaining_max_life_s: 0.0,
            emit_pipeline,
            emit_bgl,
            update_pipeline,
            update_bgl,
            bin_pipeline,
            bin_bgl,
            render_pipeline,
            render_bgl,
        }
    }

    /// Reallocate tile buffers only when the OS window grows beyond current capacity.
    /// Never called by DRS `RenderScale` changes inside `0.5..=1.0`.
    pub fn resize(&mut self, device: &wgpu::Device, max_width: u32, max_height: u32) {
        let needed = max_width.max(1).div_ceil(PARTICLE_TILE_SIZE)
            * max_height.max(1).div_ceil(PARTICLE_TILE_SIZE);
        if needed > self.allocated_tiles {
            let (counts, indices, cap) = create_tile_buffers(device, max_width, max_height);
            self.tile_counts_buf = counts;
            self.tile_indices_buf = indices;
            self.allocated_tiles = cap;
        }
    }

    /// Queue a batch of particles for emission on the next frame.
    pub fn queue_emitter(&mut self, req: ParticleEmitterRequest) {
        if req.count == 0 || self.pending_commands.len() >= MAX_EMITTER_COMMANDS {
            return;
        }
        let additive = req
            .additive_override
            .unwrap_or_else(|| req.emitter_type.is_additive());
        let start = self.pending_total_emit;
        self.pending_total_emit = self.pending_total_emit.saturating_add(req.count);
        // Particle shader adds up to +40% random lifetime jitter plus settle margin.
        self.remaining_max_life_s = self
            .remaining_max_life_s
            .max(req.life_s.max(0.05).mul_add(1.6, 0.25));
        self.pending_commands.push(EmitterCommandGpu {
            origin_spread: [
                req.origin_m[0],
                req.origin_m[1],
                req.origin_m[2],
                req.origin_spread_m.max(0.0),
            ],
            vel_jitter: [
                req.velocity_m_s[0],
                req.velocity_m_s[1],
                req.velocity_m_s[2],
                req.velocity_jitter_m_s.max(0.0),
            ],
            color: req.color,
            size_life_drag_grav: [
                req.size_m,
                req.life_s.max(0.05),
                req.drag.max(0.0),
                req.gravity_scale,
            ],
            meta: [
                req.emitter_type as u32,
                req.count,
                req.seed,
                u32::from(additive),
            ],
            dispatch_bounce: [
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "pending_total_emit is bounded by MAX_PARTICLES (100_000), exact in f32"
                )]
                {
                    start as f32
                },
                req.bounce_restitution.clamp(0.0, 1.0),
                0.0,
                0.0,
            ],
        });
    }

    /// Reset all particles and restore the 100k free-list stack.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "MAX_PARTICLES (100_000) fits cleanly in i32"
    )]
    pub fn clear_all(&mut self, queue: &wgpu::Queue) {
        self.pending_commands.clear();
        self.pending_total_emit = 0;
        self.remaining_max_life_s = 0.0;
        let zeros = vec![ParticleGpu::zeroed(); MAX_PARTICLES as usize];
        queue.write_buffer(&self.particles_buf, 0, cast_slice(&zeros));
        let free: Vec<u32> = (0..MAX_PARTICLES).collect();
        queue.write_buffer(&self.free_list_buf, 0, cast_slice(&free));
        queue.write_buffer(
            &self.counters_buf,
            0,
            bytemuck::bytes_of(&ParticleCountersGpu {
                free_count: MAX_PARTICLES as i32,
                alive_count: 0,
                command_count: 0,
                total_to_emit: 0,
            }),
        );
    }

    /// Storage buffer containing `[free_count, alive_count, command_count, total_to_emit]`.
    #[must_use]
    pub const fn counters_buffer(&self) -> &wgpu::Buffer {
        &self.counters_buf
    }

    /// Encode `particle_emit`, `particle_update`, `particle_bin`, and tile-sorted
    /// `particle_render` (`hdr_in` -> `hdr_out`).
    ///
    /// Returns `true` when particle passes executed and wrote `hdr_out_view`, or
    /// `false` when no particles can be alive (allowing the caller to feed
    /// `hdr_in_view` directly into post-processing with zero full-res copy).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "explicit bind-group wiring for emit/update/bin/render passes; command count <= MAX_EMITTER_COMMANDS (256)"
    )]
    pub fn encode_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        overlay_params: &wgpu::Buffer,
        scene_buffer: &wgpu::Buffer,
        material_palette: &wgpu::Buffer,
        atmosphere: &crate::AtmosphereSystem,
        pos_depth_view: &wgpu::TextureView,
        hdr_in_view: &wgpu::TextureView,
        hdr_out_view: &wgpu::TextureView,
        render_extent: (u32, u32),
        delta_time_s: f32,
    ) -> bool {
        if self.pending_total_emit == 0 && self.remaining_max_life_s <= 0.0 {
            return false;
        }
        let tiles_x = render_extent.0.max(1).div_ceil(PARTICLE_TILE_SIZE);
        let tiles_y = render_extent.1.max(1).div_ceil(PARTICLE_TILE_SIZE);
        if self.last_tiles != (tiles_x, tiles_y) {
            queue.write_buffer(
                &self.tile_meta_buf,
                0,
                bytemuck::bytes_of(&TileMetaGpu {
                    tiles_x,
                    tiles_y,
                    max_per_tile: MAX_PARTICLES_PER_TILE,
                    _pad: 0,
                }),
            );
            self.last_tiles = (tiles_x, tiles_y);
        }

        // 1. Emit queued emitter commands.
        if self.pending_total_emit > 0 {
            let cmd_count = self.pending_commands.len() as u32;
            let total = self.pending_total_emit;
            queue.write_buffer(&self.commands_buf, 0, cast_slice(&self.pending_commands));
            // Write command_count and total_to_emit at byte offset 8 without touching free_count/alive_count.
            let emit_counts: [u32; 2] = [cmd_count, total];
            queue.write_buffer(&self.counters_buf, 8, cast_slice(&emit_counts));

            let emit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle emit bg"),
                layout: &self.emit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: overlay_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.particles_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.free_list_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.counters_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.commands_buf.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle_emit"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.emit_pipeline);
            cpass.set_bind_group(0, &emit_bg, &[]);
            cpass.dispatch_workgroups(total.div_ceil(64), 1, 1);

            self.pending_commands.clear();
            self.pending_total_emit = 0;
        }

        // 2. Simulate active particles (radial gravity, wind, S64 collision, free-list return).
        let update_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle update bg"),
            layout: &self.update_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.free_list_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.counters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: atmosphere.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: material_palette.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::Sampler(atmosphere.linear_clamp_sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(atmosphere.cloud_light_view()),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle_update"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.update_pipeline);
            cpass.set_bind_group(0, &update_bg, &[]);
            cpass.dispatch_workgroups(MAX_PARTICLES.div_ceil(64), 1, 1);
        }

        // 3. Clear tile counts and bin active particles into overlapping 16x16 tiles.
        let active_tile_bytes = u64::from(tiles_x * tiles_y) * 4;
        encoder.clear_buffer(&self.tile_counts_buf, 0, Some(active_tile_bytes));

        let bin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle bin bg"),
            layout: &self.bin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.tile_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.tile_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.tile_indices_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle_bin"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bin_pipeline);
            cpass.set_bind_group(0, &bin_bg, &[]);
            cpass.dispatch_workgroups(MAX_PARTICLES.div_ceil(64), 1, 1);
        }

        // 4. Sort per-tile particles back-to-front in shared memory and composite into HDR.
        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle render bg"),
            layout: &self.render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: overlay_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.tile_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.tile_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.tile_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(pos_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(hdr_out_view),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle_render"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.render_pipeline);
            cpass.set_bind_group(0, &render_bg, &[]);
            cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }
        self.remaining_max_life_s = (self.remaining_max_life_s - delta_time_s.max(0.0)).max(0.0);
        true
    }
}

fn create_tile_buffers(
    device: &wgpu::Device,
    max_width: u32,
    max_height: u32,
) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let tiles_x = max_width.max(1).div_ceil(PARTICLE_TILE_SIZE);
    let tiles_y = max_height.max(1).div_ceil(PARTICLE_TILE_SIZE);
    let total_tiles = (tiles_x * tiles_y).max(1);
    let tile_counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("particles tile counts"),
        size: u64::from(total_tiles) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let tile_indices = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("particles tile indices"),
        size: u64::from(total_tiles) * u64::from(MAX_PARTICLES_PER_TILE) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (tile_counts, tile_indices, total_tiles)
}

fn make_shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_includes(src))),
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

const fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn tex_2d_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn storage_2d_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EmitterCommandGpu, MAX_PARTICLES, ParticleCountersGpu, ParticleEmitterRequest,
        ParticleEmitterType, ParticleGpu, TileMetaGpu,
    };

    #[test]
    fn gpu_struct_layouts_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<ParticleGpu>(), 80);
        assert_eq!(std::mem::size_of::<EmitterCommandGpu>(), 96);
        assert_eq!(std::mem::size_of::<ParticleCountersGpu>(), 16);
        assert_eq!(std::mem::size_of::<TileMetaGpu>(), 16);
        assert_eq!(MAX_PARTICLES, 100_000);
    }

    #[test]
    fn emitter_presets_cover_all_twelve_spec_types() {
        let types = [
            ParticleEmitterType::MiningDebris,
            ParticleEmitterType::BlockPlace,
            ParticleEmitterType::Fire,
            ParticleEmitterType::Smoke,
            ParticleEmitterType::Sparks,
            ParticleEmitterType::Rain,
            ParticleEmitterType::Snow,
            ParticleEmitterType::ThrusterExhaust,
            ParticleEmitterType::Explosion,
            ParticleEmitterType::WaterSplash,
            ParticleEmitterType::LeafRustle,
            ParticleEmitterType::LavaBubble,
        ];
        for t in types {
            let req = ParticleEmitterRequest::preset(t, [0.0, 2.0, -4.0], 10, 42);
            assert!(req.life_s > 0.0);
            assert!(req.size_m > 0.0);
        }
        assert!(ParticleEmitterType::Fire.is_additive());
        assert!(ParticleEmitterType::Sparks.is_additive());
        assert!(!ParticleEmitterType::Smoke.is_additive());
        assert!(!ParticleEmitterType::Snow.is_additive());
    }
}
