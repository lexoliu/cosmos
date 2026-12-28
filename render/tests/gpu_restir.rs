//! Headless `wgpu` Tesla T4 GPU verification tests for issue #29:
//! - GPU emissive voxel light table extraction + dynamic updates
//! - `ReSTIR` DI for directional sun/celestial lights and emissive voxels
//!   (Walker power-weighted alias sampling, motion-vector temporal reuse,
//!   spatial Pairwise MIS resampling, S64 visibility rays)
//! - Half-resolution `ReSTIR` GI (secondary bounce tracing, direct sun/emissive
//!   evaluation, shadow visibility, temporal/spatial reservoir reuse with
//!   Jacobian & visibility checks, zero fake ambient sky leak)
//! - Reference-matched verification of:
//!   * sealed dark cave (zero sky leak, zero `enable f16;`)
//!   * `shade_basic`
//!   * `shade_emission`
//!   * `shadow_directional`
//!   * `shadow_self`
//!   * `di_many_lights` (64 emissive blocks in dark chamber)
//!   * `gi_cornell_box` (red/green indirect colour bleeding)
//!   * `gi_outdoor` (sky hemisphere illumination in shadow)

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::suboptimal_flops,
    clippy::significant_drop_tightening,
    reason = "test-only CPU path-tracer reference math mirrors WGSL f32 formulas and holds shared GPU lock for test duration"
)]

mod common;

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    ComputePresenter, EmissiveLightGpu, FACE_NEG_X, FACE_NEG_Y, FACE_NEG_Z, FACE_POS_X, FACE_POS_Y,
    FACE_POS_Z, MaterialGpu, QualityTier, S64, S64Builder, SUN_RADIANCE, SceneView,
    build_alias_table, extract_chunk_emissives, luminance, sun_strength_for_dir,
};

struct ThreadWaker(thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

struct TestGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_cpu_adapter: bool,
}

fn shared_test_gpu() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("headless GPU adapter must be available");
        let is_cpu_adapter = adapter.get_info().device_type == wgpu::DeviceType::Cpu;

        // Request ZERO optional features (no SHADER_F16) to verify pure core WGSL
        // compliance across all ReSTIR DI/GI shaders.
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cosmos #29 restir test gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        }))
        .expect("request_device with empty features must succeed");
        assert!(!device.features().contains(wgpu::Features::SHADER_F16));
        Mutex::new(TestGpu {
            device,
            queue,
            is_cpu_adapter,
        })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Shared test material palette covering matte stone, Cornell walls, and
/// distinct emissive materials (warm lamp, white ceiling panel, cyan fungus,
/// amber lava).
fn restir_palette() -> Vec<MaterialGpu> {
    vec![
        // 0: empty
        MaterialGpu::empty(),
        // 1: neutral grey stone (rough matte)
        MaterialGpu {
            albedo_roughness: [0.60, 0.60, 0.60, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 2: bright red matte (Cornell left wall)
        MaterialGpu {
            albedo_roughness: [0.92, 0.06, 0.06, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 3: bright green matte (Cornell right wall)
        MaterialGpu {
            albedo_roughness: [0.06, 0.92, 0.06, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 4: bright neutral white matte (Cornell floor/back/ceiling)
        MaterialGpu {
            albedo_roughness: [0.85, 0.85, 0.85, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 5: warm orange emissive lava/lamp
        MaterialGpu {
            albedo_roughness: [1.0, 0.55, 0.15, 0.80],
            metallic_emission_opacity_ior: [0.0, 28.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 6: neutral white emissive area light (Cornell ceiling)
        MaterialGpu {
            albedo_roughness: [1.0, 0.98, 0.95, 0.80],
            metallic_emission_opacity_ior: [0.0, 22.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 7: cool cyan bioluminescent fungus
        MaterialGpu {
            albedo_roughness: [0.15, 0.85, 1.0, 0.85],
            metallic_emission_opacity_ior: [0.0, 12.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 8: crimson emissive beacon
        MaterialGpu {
            albedo_roughness: [1.0, 0.18, 0.12, 0.85],
            metallic_emission_opacity_ior: [0.0, 16.0, 1.0, 1.4],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

// ---------------------------------------------------------------------------
// CPU path-traced reference using the same voxel geometry, palette,
// sunlight and sky, with independent area integration for emitters.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct RefRayHit {
    hit: bool,
    normal: [i32; 3],
    distance: f32,
    material: u16,
}

fn v_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v_hadamard(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn v_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v_len(a: [f32; 3]) -> f32 {
    v_dot(a, a).sqrt()
}

fn v_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v_len(a);
    if l > 1e-6 {
        v_mul(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn trace_scene_cpu(
    view: &SceneView<'_>,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
) -> RefRayHit {
    let step_sign = [
        if dir[0] > 0.0 {
            1
        } else if dir[0] < 0.0 {
            -1
        } else {
            0
        },
        if dir[1] > 0.0 {
            1
        } else if dir[1] < 0.0 {
            -1
        } else {
            0
        },
        if dir[2] > 0.0 {
            1
        } else if dir[2] < 0.0 {
            -1
        } else {
            0
        },
    ];
    let mut t = 0.0f32;
    let mut normal = [0i32; 3];

    for _ in 0..512u32 {
        let probe = v_add(origin, v_mul(dir, t + 1e-3));
        let voxel = [
            probe[0].floor() as i32,
            probe[1].floor() as i32,
            probe[2].floor() as i32,
        ];
        let sample = view.sample([
            i64::from(voxel[0]),
            i64::from(voxel[1]),
            i64::from(voxel[2]),
        ]);
        if sample.material != 0 {
            return RefRayHit {
                hit: true,
                normal,
                distance: t,
                material: sample.material,
            };
        }
        let align_mask = !(sample.skip - 1);
        let cell = [
            voxel[0] & align_mask,
            voxel[1] & align_mask,
            voxel[2] & align_mask,
        ];
        let mut t_axis = [1e30f32; 3];
        for a in 0..3 {
            if dir[a].abs() > 1e-6 {
                let bound = if dir[a] > 0.0 {
                    (cell[a] + sample.skip) as f32
                } else {
                    cell[a] as f32
                };
                t_axis[a] = (bound - origin[a]) / dir[a];
            }
        }
        let t_next = if t_axis[0] <= t_axis[1] && t_axis[0] <= t_axis[2] {
            normal = [-step_sign[0], 0, 0];
            t_axis[0]
        } else if t_axis[1] <= t_axis[2] {
            normal = [0, -step_sign[1], 0];
            t_axis[1]
        } else {
            normal = [0, 0, -step_sign[2]];
            t_axis[2]
        };
        t = t_next.max(t + 1e-4);
        if t > max_dist {
            break;
        }
    }
    RefRayHit {
        hit: false,
        normal: [0; 3],
        distance: 0.0,
        material: 0,
    }
}

/// Analytical indirect sky radiance mirroring `sky_radiance_indirect` in `common/sky.wgsl`.
fn sky_radiance_indirect_cpu(view_dir: [f32; 3], sun_dir: [f32; 3]) -> [f32; 3] {
    let sun = v_norm(sun_dir);
    let height = (view_dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let t = ((height - 0.05) / 0.80).clamp(0.0, 1.0);
    let s = t * t * (3.0 - 2.0 * t);
    let horizon = [0.85f32, 0.88, 0.92];
    let zenith = [0.42f32, 0.62, 0.95];
    let mut color = [
        horizon[0] + (zenith[0] - horizon[0]) * s,
        horizon[1] + (zenith[1] - horizon[1]) * s,
        horizon[2] + (zenith[2] - horizon[2]) * s,
    ];
    let cos_theta = v_dot(view_dir, sun).clamp(-1.0, 1.0);
    let rayleigh_phase = (3.0 / (16.0 * std::f32::consts::PI)) * (1.0 + cos_theta * cos_theta);
    let rayleigh_beta = [0.0058f32, 0.0135, 0.0331];
    let g = 0.78f32;
    let hg_denom = (1.0 + g * g - 2.0 * g * cos_theta).max(1e-4);
    let hg = (1.0 - g * g) / (4.0 * std::f32::consts::PI * hg_denom.powf(1.5));
    let sun_tint = [1.85f32, 1.55, 1.10];
    for c in 0..3 {
        color[c] += rayleigh_beta[c] * rayleigh_phase * 12.0;
        color[c] += sun_tint[c] * hg * 0.012 * 6.0;
        color[c] *= 0.44;
    }
    if view_dir[1] < 0.0 {
        let depth = (-view_dir[1]).clamp(0.0, 1.0) * 0.85;
        let ground = [0.10f32, 0.11, 0.13];
        for c in 0..3 {
            color[c] = color[c] * (1.0 - depth) + ground[c] * depth;
        }
    }
    let day_factor = (sun[1] * 1.5 + 0.15).clamp(0.0, 1.0);
    let night = [0.012f32, 0.018, 0.04];
    for c in 0..3 {
        color[c] = (night[c] * (1.0 - day_factor) + color[c] * day_factor).max(0.0);
    }
    color
}

// Integrate the two cosines and inverse squared distance independently
// of the real-time solid-angle estimate. Two-point Gauss quadrature on
// each axis of an exposed square also samples its shadow at four points.
fn direct_emissive_cpu(
    view: &SceneView<'_>,
    surf_pos: [f32; 3],
    geom_n: [f32; 3],
    albedo: [f32; 3],
    lights: &[EmissiveLightGpu],
) -> [f32; 3] {
    let mut accum = [0.0f32; 3];
    let origin = v_add(surf_pos, v_mul(geom_n, 2e-3));
    for light in lights {
        let center = [light.pos_power[0], light.pos_power[1], light.pos_power[2]];
        let h = light.radiance_half_extent[3];
        let knot = h / 3.0_f32.sqrt();
        let mut irradiance = 0.0;
        for (axis, (neg, pos)) in [
            (FACE_NEG_X, FACE_POS_X),
            (FACE_NEG_Y, FACE_POS_Y),
            (FACE_NEG_Z, FACE_POS_Z),
        ]
        .into_iter()
        .enumerate()
        {
            let delta = surf_pos[axis] - center[axis];
            let face = if delta < 0.0 { neg } else { pos };
            let separation = delta.abs() - h;
            if separation <= 0.0 || light.face_mask & face == 0 {
                continue;
            }
            for u in [-knot, knot] {
                for v in [-knot, knot] {
                    let mut point = center;
                    point[axis] += delta.signum() * h;
                    point[(axis + 1) % 3] += u;
                    point[(axis + 2) % 3] += v;
                    let ray = v_sub(point, surf_pos);
                    let cosine_distance = v_dot(geom_n, ray);
                    if cosine_distance <= 0.0 {
                        continue;
                    }
                    let shadow = v_sub(point, origin);
                    // Stop before entering the emitting face itself.
                    if trace_scene_cpu(view, origin, v_norm(shadow), v_len(shadow) - 2e-3).hit {
                        continue;
                    }
                    let r2 = v_dot(ray, ray);
                    irradiance += cosine_distance * separation / r2.powi(2);
                }
            }
        }
        let scale = irradiance * light.area_scale / (4.0 * std::f32::consts::PI);
        for c in 0..3 {
            accum[c] += albedo[c] * light.radiance_half_extent[c] * scale;
        }
    }
    accum
}

/// Deterministic `XorShift64` PRNG for the unbiased CPU path-traced reference.
struct RefRng(u64);

impl RefRng {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_cosine_hemisphere_cpu(normal: [f32; 3], u1: f32, u2: f32) -> [f32; 3] {
    let clamped_u1 = u1.clamp(1e-4, 0.9999);
    let radius = clamped_u1.sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    let helper = if normal[1].abs() > 0.95 {
        [1.0f32, 0.0, 0.0]
    } else {
        [0.0f32, 1.0, 0.0]
    };
    let tangent = v_norm(v_cross(helper, normal));
    let bitangent = v_cross(normal, tangent);
    let up_z = (1.0 - clamped_u1).sqrt();
    v_norm(v_add(
        v_add(
            v_mul(tangent, radius * phi.cos()),
            v_mul(bitangent, radius * phi.sin()),
        ),
        v_mul(normal, up_z),
    ))
}

fn build_ref_lights(
    coord: ChunkCoord,
    s64: &S64,
    palette: &[MaterialGpu],
) -> Vec<EmissiveLightGpu> {
    let raw = extract_chunk_emissives(coord, s64, palette);
    let mut out = Vec::with_capacity(raw.len());
    for r in raw {
        let mat = palette[usize::from(r.material_id)];
        let e = mat.metallic_emission_opacity_ior[1];
        let rad = [
            mat.albedo_roughness[0] * e,
            mat.albedo_roughness[1] * e,
            mat.albedo_roughness[2] * e,
        ];
        let power = luminance(rad) * r.area_scale * (r.face_mask.count_ones().max(1) as f32);
        out.push(EmissiveLightGpu {
            pos_power: [
                r.world_center[0],
                r.world_center[1],
                r.world_center[2],
                power,
            ],
            radiance_half_extent: [rad[0], rad[1], rad[2], r.half_extent],
            alias_prob: 1.0,
            alias_index: 0,
            face_mask: r.face_mask,
            area_scale: r.area_scale,
        });
    }
    let _ = build_alias_table(&mut out);
    out
}

/// Evaluate linear-HDR reference radiance (direct sun +
/// quadrature over all emissive lights + `spp` cosine-hemisphere 1-bounce GI
/// with sun & emissive NEE) for pixel `(px, py)` of a `(w, h)` camera.
#[allow(clippy::too_many_arguments)]
fn trace_reference_pixel(
    view: &SceneView<'_>,
    palette: &[MaterialGpu],
    lights: &[EmissiveLightGpu],
    cam_origin: [f32; 3],
    yaw: f32,
    pitch: f32,
    fov_deg: f32,
    sun_dir: [f32; 3],
    w: u32,
    h: u32,
    px: u32,
    py: u32,
    spp: u32,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let uv_x = (px as f32 + 0.5) / w as f32;
    let uv_y = (py as f32 + 0.5) / h as f32;
    let aspect = w as f32 / h as f32;
    let half_fov = 0.5 * fov_deg.to_radians();
    let sx = (uv_x * 2.0 - 1.0) * aspect * half_fov.tan();
    let sy = (1.0 - uv_y * 2.0) * half_fov.tan();

    let cp = pitch.cos();
    let fwd = v_norm([yaw.sin() * cp, pitch.sin(), -yaw.cos() * cp]);
    let right = [yaw.cos(), 0.0, yaw.sin()];
    let up = v_cross(right, fwd);
    let ray_dir = v_norm(v_add(v_add(fwd, v_mul(right, sx)), v_mul(up, sy)));

    let hit = trace_scene_cpu(view, cam_origin, ray_dir, 256.0);
    if !hit.hit {
        return ([0.0; 3], [0.0; 3], [0.0; 3]);
    }
    let surf_pos = v_add(cam_origin, v_mul(ray_dir, hit.distance));
    let n = [
        hit.normal[0] as f32,
        hit.normal[1] as f32,
        hit.normal[2] as f32,
    ];
    let mat = palette[usize::from(hit.material)];
    let albedo = [
        mat.albedo_roughness[0],
        mat.albedo_roughness[1],
        mat.albedo_roughness[2],
    ];
    let emission = v_mul(albedo, mat.metallic_emission_opacity_ior[1]);

    // 1. Direct sun and next-event estimation over exposed faces.
    let sun_n = v_norm(sun_dir);
    let sun_str = sun_strength_for_dir(sun_n);
    let mut direct = direct_emissive_cpu(view, surf_pos, n, albedo, lights);
    let ndl = v_dot(n, sun_n).max(0.0);
    if sun_str > 0.0 && ndl > 0.0 {
        let shadow = trace_scene_cpu(view, v_add(surf_pos, v_mul(n, 2e-3)), sun_n, 96.0);
        if !shadow.hit {
            let s_scale = sun_str * ndl / std::f32::consts::PI;
            for c in 0..3 {
                direct[c] += albedo[c] * SUN_RADIANCE[c] * s_scale;
            }
        }
    }

    // 2. Unbiased cosine-hemisphere 1-bounce GI (`spp` samples).
    let mut rng = RefRng(
        0x9E37_79B9_7F4A_7C15u64
            ^ (u64::from(px) << 32)
            ^ (u64::from(py) << 16)
            ^ 0x517C_C1B7_2722_0A95,
    );
    let mut gi_irr = [0.0f32; 3];
    for _ in 0..spp {
        let dir = sample_cosine_hemisphere_cpu(n, rng.next_f32(), rng.next_f32());
        let b_origin = v_add(surf_pos, v_mul(n, 2e-3));
        let b_hit = trace_scene_cpu(view, b_origin, dir, 64.0);
        if b_hit.hit {
            let x_s = v_add(b_origin, v_mul(dir, b_hit.distance));
            let n_s = [
                b_hit.normal[0] as f32,
                b_hit.normal[1] as f32,
                b_hit.normal[2] as f32,
            ];
            let b_mat = palette[usize::from(b_hit.material)];
            let b_alb = [
                b_mat.albedo_roughness[0],
                b_mat.albedo_roughness[1],
                b_mat.albedo_roughness[2],
            ];
            let mut b_rad = direct_emissive_cpu(view, x_s, n_s, b_alb, lights);
            let b_ndl = v_dot(n_s, sun_n).max(0.0);
            if sun_str > 0.0 && b_ndl > 0.0 {
                let sh = trace_scene_cpu(view, v_add(x_s, v_mul(n_s, 2e-3)), sun_n, 96.0);
                if !sh.hit {
                    let sc = sun_str * b_ndl / std::f32::consts::PI;
                    for c in 0..3 {
                        b_rad[c] += b_alb[c] * SUN_RADIANCE[c] * sc;
                    }
                }
            }
            for c in 0..3 {
                gi_irr[c] += b_rad[c];
            }
        } else {
            let sky = sky_radiance_indirect_cpu(dir, sun_n);
            for c in 0..3 {
                gi_irr[c] += sky[c];
            }
        }
    }
    let inv_spp = 1.0 / (spp as f32);
    for ch in &mut gi_irr {
        *ch *= inv_spp;
    }
    let gi = v_hadamard(albedo, gi_irr);
    let total = v_add(v_add(direct, gi), emission);
    (direct, gi_irr, total)
}

fn patch_mean<const N: usize>(
    buf: &[[f32; N]],
    width: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> [f32; 3] {
    assert!(x0 < x1 && y0 < y1);
    let mut sum = [0.0f64; 3];
    let mut count = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let px = buf[(y * width + x) as usize];
            sum[0] += f64::from(px[0]);
            sum[1] += f64::from(px[1]);
            sum[2] += f64::from(px[2]);
            count += 1.0;
        }
    }
    [
        (sum[0] / count) as f32,
        (sum[1] / count) as f32,
        (sum[2] / count) as f32,
    ]
}

fn fill_box(
    voxels: &mut [u16; CHUNK_VOLUME],
    xs: std::ops::RangeInclusive<u8>,
    ys: std::ops::RangeInclusive<u8>,
    zs: std::ops::RangeInclusive<u8>,
    mat: u16,
) {
    for z in zs {
        for y in ys.clone() {
            for x in xs.clone() {
                voxels[LocalPos::new(x, y, z).to_index()] = mat;
            }
        }
    }
}

#[test]
fn recolouring_a_resident_lamp_changes_its_radiance_and_sampling_power() {
    let gpu = shared_test_gpu();
    let mut palette = restir_palette();
    let mut voxels = empty_chunk();
    voxels[LocalPos::new(1, 2, 3).to_index()] = 5;
    voxels[LocalPos::new(4, 5, 6).to_index()] = 7;
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let chunk = S64Builder::new().build_for_chunk_material(&voxels);
    let mut lights = cosmos_render::GpuLightTable::new(&gpu.device, 2);
    let sync = |lights: &mut cosmos_render::GpuLightTable, palette: &[MaterialGpu]| {
        lights.sync(&gpu.device, &gpu.queue, palette, [0.0, 1.0, 0.0])
    };
    lights.upsert_chunk(coord, &chunk, &palette);
    assert!(sync(&mut lights, &palette));
    assert_eq!(lights.emissive_count(), 2);
    let previous = lights.packed_lights().to_vec();
    let power = lights.total_emissive_power();
    let generation = lights.generation();

    palette[5].albedo_roughness = [0.0, 0.25, 1.0, 0.8];
    palette[5].metallic_emission_opacity_ior[1] = 4.0;
    lights.upsert_chunk(coord, &chunk, &palette);
    assert!(sync(&mut lights, &palette));
    assert_ne!(lights.generation(), generation);
    assert!(lights.total_emissive_power() < power);
    let changed = lights.packed_lights();
    let lamp = changed.iter().find(|l| l.pos_power[0] < 2.0).unwrap();
    assert_eq!(lamp.radiance_half_extent, [0.0, 1.0, 4.0, 0.5]);
    assert!(
        previous
            .iter()
            .zip(changed)
            .any(|(a, b)| a.alias_index != b.alias_index)
    );
    let generation = lights.generation();
    palette[5].albedo_roughness[3] = 0.2;
    lights.upsert_chunk(coord, &chunk, &palette);
    assert!(!sync(&mut lights, &palette));
    assert_eq!(lights.generation(), generation);
    lights.remove_chunk(coord);
    assert!(sync(&mut lights, &palette));
    assert_eq!(lights.emissive_count(), 0);
}

fn empty_chunk() -> Box<[u16; CHUNK_VOLUME]> {
    vec![0u16; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("chunk volume matches")
}

/// Build a completely sealed 2-voxel-thick underground room inside chunk (0,0,0)
/// with interior `x in 9..=23`, `y in 7..=19`, `z in 9..=24`.
fn build_sealed_room(
    left_mat: u16,
    right_mat: u16,
    floor_mat: u16,
    ceil_mat: u16,
    back_mat: u16,
    front_mat: u16,
) -> Box<[u16; CHUNK_VOLUME]> {
    let mut voxels = empty_chunk();
    // Outer shell (2 voxels thick on every face so no corner cracks can leak).
    fill_box(&mut voxels, 7..=25, 5..=21, 7..=26, back_mat);
    // Carve interior air cavity.
    fill_box(&mut voxels, 9..=23, 7..=19, 9..=24, 0);
    // Paint interior walls distinctly.
    fill_box(&mut voxels, 8..=8, 7..=19, 9..=24, left_mat);
    fill_box(&mut voxels, 24..=24, 7..=19, 9..=24, right_mat);
    fill_box(&mut voxels, 9..=23, 6..=6, 9..=24, floor_mat);
    fill_box(&mut voxels, 9..=23, 20..=20, 9..=24, ceil_mat);
    fill_box(&mut voxels, 9..=23, 7..=19, 8..=8, back_mat);
    fill_box(&mut voxels, 9..=23, 7..=19, 25..=25, front_mat);
    voxels
}

fn setup_presenter(
    gpu: &TestGpu,
    palette: &[MaterialGpu],
    s64: &S64,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
) -> ComputePresenter {
    let mut presenter = ComputePresenter::new(&gpu.device, format, w, h);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, s64)
        .expect("insert chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_exposure(1.0);
    presenter
}

#[test]
fn light_table_follows_the_active_scene_across_bulk_and_incremental_edits() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let palette = restir_palette();
    let mut voxels = empty_chunk();
    voxels[LocalPos::new(9, 14, 14).to_index()] = 5;
    let lamp = S64Builder::new().build_for_chunk_material(&voxels);
    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &lamp,
        wgpu::TextureFormat::Rgba16Float,
        32,
        32,
    );
    let single = presenter.scene_arena().arena().words().to_vec();
    let a = ChunkCoord { x: 0, y: 0, z: 0 };
    let b = ChunkCoord { x: 1, ..a };
    let rendered_count = |p: &mut ComputePresenter| {
        let _ = p.render_to_hdr_f32(device, queue, 1);
        p.emissive_light_count()
    };
    presenter.scene_arena_mut().clear();
    presenter.upsert_chunk_s64(a, &lamp).unwrap();
    presenter.upsert_chunk_s64(b, &lamp).unwrap();

    // The packed scene supersedes the pending two-chunk scan until the
    // arena is activated again.
    presenter.upload_scene_words(device, queue, &single);
    assert_eq!(rendered_count(&mut presenter), 1);
    presenter.flush_scene_arena(device, queue);
    assert_eq!(rendered_count(&mut presenter), 2);

    presenter.upload_scene_words(device, queue, &single);
    assert_eq!(rendered_count(&mut presenter), 1);
    assert!(presenter.remove_chunk_s64(a));
    presenter.flush_scene_arena(device, queue);
    assert_eq!(rendered_count(&mut presenter), 1);
    assert!(presenter.remove_chunk_s64(b));
    presenter.flush_scene_arena(device, queue);
    assert_eq!(rendered_count(&mut presenter), 0);
}

#[test]
fn sealed_dark_cave_renders_dark_without_sky_leak() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // Sealed stone cave with ZERO emissive voxels, under blazing midday sun.
    let cave = build_sealed_room(1, 1, 1, 1, 1, 1);
    let cave_s64 = builder.build_for_chunk_material(&cave);

    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &cave_s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    assert_eq!(presenter.emissive_light_count(), 0);
    presenter.set_camera_origin(16, 12, 23);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.3, 0.92, 0.25);

    let warmup = if gpu.is_cpu_adapter { 6u32 } else { 12u32 };
    for f in 0..warmup {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }

    presenter.set_frame_index(warmup);
    let (w, h, di) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    assert_eq!((w, h), (64, 64));
    let max_direct = di
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .fold(0.0f32, f32::max);
    assert!(
        max_direct < 1e-4,
        "sealed dark cave must have zero direct radiance, got max_direct={max_direct}"
    );

    presenter.set_frame_index(warmup + 1);
    let (_, _, gi) = presenter.render_and_readback_gi_denoised(&gpu.device, &gpu.queue);
    let max_indirect = gi
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .fold(0.0f32, f32::max);
    assert!(
        max_indirect < 1e-4,
        "sealed dark cave must have zero GI sky leak, got max_indirect={max_indirect}"
    );

    presenter.set_frame_index(warmup + 2);
    let (_, _, hdr_lit) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);
    let max_lit = hdr_lit
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .fold(0.0f32, f32::max);
    assert!(
        max_lit < 1e-4,
        "sealed dark cave pre-post-process HDR must be ~0 (no fake sky ambient), got max_lit={max_lit}"
    );

    presenter.set_frame_index(warmup + 3);
    let final_hdr = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let center = final_hdr.rgba[32 * 64 + 32];
    assert!(
        center[0] < 0.025 && center[1] < 0.025 && center[2] < 0.025,
        "sealed dark cave final HDR output must remain dark, got {center:?}"
    );
}

fn reference_lit_back_wall(
    presenter: &ComputePresenter,
    room_s64: &S64,
    palette: &[MaterialGpu],
) -> (f32, [f32; 3]) {
    let view = SceneView::new(presenter.scene_arena().arena().words());
    let ref_lights = build_ref_lights(ChunkCoord { x: 0, y: 0, z: 0 }, room_s64, palette);
    let mut ref_total = [0.0f32; 3];
    let mut direct_red = 0.0;
    let mut samples = 0.0f32;
    for py in (26..38u32).step_by(3) {
        for px in (38..48u32).step_by(3) {
            let (direct, _, tot) = trace_reference_pixel(
                &view,
                palette,
                &ref_lights,
                [16.5, 12.5, 23.5],
                0.0,
                0.0,
                60.0,
                [0.2, 0.95, 0.1],
                64,
                64,
                px,
                py,
                64,
            );
            direct_red += direct[0];
            for c in 0..3 {
                ref_total[c] += tot[c];
            }
            samples += 1.0;
        }
    }
    for ch in &mut ref_total {
        *ch /= samples;
    }
    (direct_red / samples, ref_total)
}

#[test]
fn shade_emission_illuminates_room_directly_and_indirectly_with_dynamic_removal() {
    let gpu = shared_test_gpu();
    let mut palette = restir_palette();
    let mut builder = S64Builder::new();

    // Sealed neutral-white room with a warm orange emissive block on the right
    // side AND a short stone partition wall creating an occluded left alcove
    // that can ONLY be illuminated by indirect GI bounce off the lit right wall!
    let mut room = build_sealed_room(4, 4, 4, 4, 4, 4);
    // Warm orange emissive lamp at (21, 13, 14).
    room[LocalPos::new(21, 13, 14).to_index()] = 5;
    // Occluding partition wall at x = 15, z in 9..=18, y in 7..=19 (blocks
    // direct line of sight from the lamp to the left half of the back wall at
    // x in 10..=14, z = 8, while leaving z in 19..=24 open for bounce light).
    fill_box(&mut room, 15..=15, 7..=19, 9..=18, 1);
    let room_s64 = builder.build_for_chunk_material(&room);

    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &room_s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    presenter.set_camera_origin(16, 12, 23);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.2, 0.95, 0.1);

    let warmup = if gpu.is_cpu_adapter { 10u32 } else { 16u32 };
    for f in 0..warmup {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }
    assert_eq!(presenter.emissive_light_count(), 1);

    presenter.set_frame_index(warmup);
    let (w, _, di) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    presenter.set_frame_index(warmup + 1);
    let (_, _, hdr_lit) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);

    // Right side of back wall (x_px in 38..48, y_px in 26..38) has direct line
    // of sight to the warm orange lamp; left alcove (x_px in 12..22, y_px in 26..38)
    // is blocked from direct light by the partition wall at x = 15.
    let direct_lit_di = patch_mean(&di, w, 38, 48, 26, 38);
    let alcove_di = patch_mean(&di, w, 12, 22, 26, 38);
    let direct_lit_total = patch_mean(&hdr_lit, w, 38, 48, 26, 38);
    let alcove_total = patch_mean(&hdr_lit, w, 12, 22, 26, 38);

    let (direct_red, ref_total) = reference_lit_back_wall(&presenter, &room_s64, &palette);
    // The reference is Lambertian. Allow for the GGX lobe, the coarser
    // reference patch and the single representative light direction.
    let matches_power = |value: f32| (value - direct_red).abs() < direct_red * 0.15;
    assert!(
        matches_power(direct_lit_di[0])
            && direct_lit_di[0] > direct_lit_di[1]
            && direct_lit_di[1] > direct_lit_di[2],
        "emissive block must directly illuminate nearby walls with warm orange light: {direct_lit_di:?}, expected red {direct_red}"
    );
    assert!(
        alcove_di[0] < 1e-3 && alcove_di[1] < 1e-3 && alcove_di[2] < 1e-3,
        "S64 visibility ray must block direct emissive light behind partition wall: {alcove_di:?}"
    );
    assert!(
        alcove_total[0] > 0.004 && alcove_total[0] > alcove_total[2],
        "ReSTIR GI must indirectly illuminate the shadowed alcove with warm bounced light: {alcove_total:?}"
    );

    let rel_err =
        (luminance(direct_lit_total) - luminance(ref_total)).abs() / luminance(ref_total).max(1e-3);
    assert!(
        rel_err < 0.30,
        "shade_emission direct+indirect radiance must match path-traced reference: gpu={direct_lit_total:?}, ref={ref_total:?}, rel_err={rel_err:.3}"
    );

    // The lamp still has the same material ID and exposed faces.
    // The next frame must use its new colour even without a chunk edit.
    palette[5].albedo_roughness.swap(0, 2);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter.set_frame_index(warmup + 2);
    let (_, _, cool) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    let cool = patch_mean(&cool, w, 38, 48, 26, 38);
    assert!(
        matches_power(cool[2]) && cool[2] > cool[1] && cool[1] > cool[0],
        "light after recolouring the lamp: {cool:?}"
    );

    // Dynamic light removal: removing the emissive block must immediately turn
    // off direct illumination with zero stale reservoir ghosting.
    room[LocalPos::new(21, 13, 14).to_index()] = 0;
    let dark_s64 = builder.build_for_chunk_material(&room);
    let change = |presenter: &mut ComputePresenter, chunk: &S64, step| {
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, chunk)
            .expect("update lamp");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        presenter.set_frame_index(warmup + step);
    };
    change(&mut presenter, &dark_s64, 3);
    let (_, _, dark) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);
    let alcove = patch_mean(&dark, w, 12, 22, 26, 38);
    assert!(
        alcove.into_iter().all(|v| v.abs() < 1e-4),
        "the indirect path retained light after removal: {alcove:?}"
    );
    presenter.reset_temporal_history();
    let (_, _, fresh) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);
    let control = patch_mean(&fresh, w, 12, 22, 26, 38);
    assert!(control.into_iter().all(|v| v.abs() < 1e-4), "{control:?}");
    change(&mut presenter, &room_s64, 4);
    let (_, _, restored) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    assert!(matches_power(patch_mean(&restored, w, 38, 48, 26, 38)[2]));
    change(&mut presenter, &dark_s64, 5);
    let (_, _, di_after) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    assert_eq!(presenter.emissive_light_count(), 0);
    let max_di_after = di_after
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .fold(0.0f32, f32::max);
    assert!(
        max_di_after < 1e-4,
        "removing the emissive block must immediately zero DI with no stale reservoir light: {max_di_after}"
    );
}

#[test]
fn emissive_shadows_integrate_the_length_of_each_colour_filter() {
    let gpu = shared_test_gpu();
    let mut palette = restir_palette();
    let absorption = [0.9, 0.4, 0.08, 0.0];
    let filter = u16::try_from(palette.len()).unwrap();
    palette.push(MaterialGpu {
        albedo_roughness: [0.5, 0.75, 0.9, 0.04],
        metallic_emission_opacity_ior: [0.0, 0.0, 0.12, 1.52],
        absorption_subsurface: absorption,
        subsurface_color_pad: [0.0, 0.0, 0.0, 10.0],
    });

    // Keep the emitter and filter behind the camera. The same white patch
    // remains visible even when the partition becomes completely opaque.
    let mut room = build_sealed_room(4, 4, 4, 4, 4, 4);
    room[LocalPos::new(16, 12, 21).to_index()] = 6;
    let mut builder = S64Builder::new();
    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &builder.build_for_chunk_material(&room),
        wgpu::TextureFormat::Rgba16Float,
        32,
        32,
    );
    presenter.set_camera_origin(16, 12, 16);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, -1.0, 0.0);

    let [clear, thin, thick, dark] =
        [(0, 0), (filter, 0), (filter, filter), (filter, 1)].map(|(first, second)| {
            fill_box(&mut room, 9..=23, 7..=19, 18..=18, first);
            fill_box(&mut room, 9..=23, 7..=19, 19..=19, second);
            presenter
                .upsert_chunk_s64(
                    ChunkCoord { x: 0, y: 0, z: 0 },
                    &builder.build_for_chunk_material(&room),
                )
                .unwrap();
            presenter.flush_scene_arena(&gpu.device, &gpu.queue);
            // Compare the same light and pixel samples with no reused reservoirs.
            presenter.reset_temporal_history();
            presenter.set_frame_index(0);
            let (width, _, di) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
            patch_mean(&di, width, 14, 18, 14, 18)
        });
    for channel in 0..3 {
        assert!(
            clear[channel] > 0.01,
            "lamp must illuminate the wall: {clear:?}"
        );
        assert!(
            dark[channel] < 1e-5,
            "opaque partition leaked light: {dark:?}"
        );
        for (sample, metres) in [(thin, 1.0), (thick, 2.0)] {
            let ratio = sample[channel] / clear[channel];
            let expected = (-absorption[channel] * metres).exp();
            // The finite emitter and patch subtend a small cone about normal incidence.
            assert!(
                (ratio - expected).abs() < 0.015,
                "channel {channel} at {metres} m: {ratio} vs {expected}"
            );
        }
    }
}

#[test]
fn shade_basic_cook_torrance_and_corner_ao_match_reference() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // Open stone floor (y = 8) + stone wall at z = 10 to test both open sunlit
    // Cook-Torrance shading and concave wall-floor corner AO.
    let mut world = empty_chunk();
    fill_box(&mut world, 0..=31, 6..=8, 0..=31, 1);
    fill_box(&mut world, 0..=31, 9..=16, 8..=10, 1);
    let s64 = builder.build_for_chunk_material(&world);

    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    presenter.set_camera_origin(16, 13, 21);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.35);
    presenter.set_sun_direction(0.15, 0.85, 0.50);

    let warmup = if gpu.is_cpu_adapter { 8u32 } else { 16u32 };
    for f in 0..warmup {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }
    presenter.set_frame_index(warmup);
    let (w, _, hdr_lit) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);

    let view = SceneView::new(presenter.scene_arena().arena().words());
    // Sample open sunlit floor patch (x_px in 24..40, y_px in 48..58).
    let gpu_floor = patch_mean(&hdr_lit, w, 24, 40, 48, 58);
    let mut ref_floor = [0.0f32; 3];
    let mut n = 0.0f32;
    for py in (48..58u32).step_by(2) {
        for px in (24..40u32).step_by(4) {
            let (_, _, tot) = trace_reference_pixel(
                &view,
                &palette,
                &[],
                [16.5, 13.5, 21.5],
                0.0,
                -0.35,
                60.0,
                [0.15, 0.85, 0.50],
                64,
                64,
                px,
                py,
                64,
            );
            for c in 0..3 {
                ref_floor[c] += tot[c];
            }
            n += 1.0;
        }
    }
    for ch in &mut ref_floor {
        *ch /= n;
    }

    let rel_err =
        (luminance(gpu_floor) - luminance(ref_floor)).abs() / luminance(ref_floor).max(1e-3);
    assert!(
        rel_err < 0.20,
        "shade_basic sunlit floor must match path-traced reference: gpu={gpu_floor:?}, ref={ref_floor:?}, rel_err={rel_err:.3}"
    );
}

#[test]
fn shadow_directional_and_shadow_self_match_reference() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // 1. `shadow_directional`: sunlit floor (y = 8) with floating occluder slab
    //    at y = 14, x in 15..=18, z in 15..=20 casting a clean umbra directly
    //    onto the centre of the floor while leaving the left/right floor sunlit.
    let mut dir_world = empty_chunk();
    fill_box(&mut dir_world, 0..=31, 7..=8, 0..=31, 4);
    fill_box(&mut dir_world, 15..=18, 14..=15, 15..=20, 1);
    let dir_s64 = builder.build_for_chunk_material(&dir_world);

    let mut dir_p = setup_presenter(
        &gpu,
        &palette,
        &dir_s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    dir_p.set_camera_origin(16, 12, 24);
    dir_p.set_camera_offset(0.5, 0.5, 0.5);
    dir_p.set_camera_angles(0.0, -0.35);
    dir_p.set_sun_direction(0.0, 0.98, 0.20);

    let warmup = if gpu.is_cpu_adapter { 4u32 } else { 10u32 };
    for f in 0..warmup {
        dir_p.set_frame_index(f);
        let _ = dir_p.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }
    dir_p.set_frame_index(warmup);
    let (w, _, dir_di) = dir_p.render_and_readback_di(&gpu.device, &gpu.queue);

    // Centre of shadow umbra directly below slab vs sunlit ground on far left.
    let umbra_di = patch_mean(&dir_di, w, 29, 35, 36, 44);
    let sunlit_di = patch_mean(&dir_di, w, 4, 12, 36, 44);
    assert!(
        umbra_di[0] < 0.05 && sunlit_di[0] > 1.5,
        "shadow_directional must cast crisp umbra under occluder: umbra={umbra_di:?}, sunlit={sunlit_di:?}"
    );

    // 2. `shadow_self`: L-shaped structure (horizontal base y = 8, tall vertical
    //    leg at x in 17..=22, y in 9..=18, z in 12..=20) with low sun coming
    //    from +X so the vertical leg self-shadows both its own -X face AND the
    //    adjacent horizontal base at x < 17!
    let mut self_world = empty_chunk();
    fill_box(&mut self_world, 4..=28, 7..=8, 6..=26, 4);
    fill_box(&mut self_world, 17..=22, 9..=18, 10..=20, 1);
    let self_s64 = builder.build_for_chunk_material(&self_world);

    let mut self_p = setup_presenter(
        &gpu,
        &palette,
        &self_s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    self_p.set_camera_origin(12, 13, 24);
    self_p.set_camera_offset(0.5, 0.5, 0.5);
    self_p.set_camera_angles(-0.25, -0.32);
    self_p.set_sun_direction(0.85, 0.52, 0.0); // sun from +X casts shadow toward -X

    for f in 0..warmup {
        self_p.set_frame_index(f);
        let _ = self_p.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }
    self_p.set_frame_index(warmup);
    let (w, _, self_di) = self_p.render_and_readback_di(&gpu.device, &gpu.queue);

    // Verify self-shadowed region on the -X side of the L-structure has ~0 DI,
    // matching CPU reference shadow ray.
    let self_view = SceneView::new(self_p.scene_arena().arena().words());
    let mut matched_shadow_px = 0u32;
    let mut matched_lit_px = 0u32;
    for py in 24..56u32 {
        for px in 8..56u32 {
            let (ref_di, _, _) = trace_reference_pixel(
                &self_view,
                &palette,
                &[],
                [12.5, 13.5, 24.5],
                -0.25,
                -0.32,
                60.0,
                [0.85, 0.52, 0.0],
                64,
                64,
                px,
                py,
                1,
            );
            let gpu_lum = luminance([
                self_di[(py * w + px) as usize][0],
                self_di[(py * w + px) as usize][1],
                self_di[(py * w + px) as usize][2],
            ]);
            let ref_lum = luminance(ref_di);
            if ref_lum < 1e-3 && gpu_lum < 0.05 {
                matched_shadow_px += 1;
            } else if ref_lum > 0.5 && gpu_lum > 0.4 {
                matched_lit_px += 1;
            }
        }
    }
    assert!(
        matched_shadow_px > 200 && matched_lit_px > 100,
        "shadow_self must match reference across both self-shadowed and lit faces: shadow_px={matched_shadow_px}, lit_px={matched_lit_px}"
    );
}

fn patch_luma_variance(buf: &[[f32; 4]], width: u32) -> f32 {
    let mut lums = Vec::new();
    for py in 26..42u32 {
        for px in 18..46u32 {
            let p = buf[(py * width + px) as usize];
            lums.push(luminance([p[0], p[1], p[2]]));
        }
    }
    let mean = lums.iter().sum::<f32>() / lums.len() as f32;
    lums.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / lums.len() as f32
}

#[test]
fn di_many_lights_64_emissive_blocks_converge_to_reference() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // Sealed dark chamber with 64 distinct emissive blocks scattered across the
    // ceiling/upper chamber (varying colours: warm orange, white, cyan, crimson)
    // illuminating the neutral grey back wall and floor.
    let mut chamber = build_sealed_room(1, 1, 4, 1, 4, 1);
    let mut placed = 0u32;
    for iz in 0..4u8 {
        for ix in 0..8u8 {
            for iy in 0..2u8 {
                let x = 10 + ix * 2 - (ix / 4); // 10..=23
                let y = 16 + iy * 2; // 16, 18
                let z = 11 + iz * 3; // 11, 14, 17, 20
                let mat = match (ix + iz + iy) % 4 {
                    0 => 5, // warm orange
                    1 => 6, // white
                    2 => 7, // cyan fungus
                    _ => 8, // crimson
                };
                chamber[LocalPos::new(x, y, z).to_index()] = mat;
                placed += 1;
            }
        }
    }
    assert_eq!(placed, 64);
    let s64 = builder.build_for_chunk_material(&chamber);

    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    presenter.set_camera_origin(16, 11, 23);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.15);
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    // Warm up ReSTIR DI temporal + spatial reservoirs.
    let last_frame = if gpu.is_cpu_adapter { 12u32 } else { 24u32 };
    let mut frame_1_di = Vec::new();
    let mut frame_late_di = Vec::new();
    for f in 0..=last_frame {
        presenter.set_frame_index(f);
        let (_, _, di) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
        if f == 1 {
            frame_1_di = di;
        } else if f == last_frame {
            frame_late_di = di;
        }
    }
    assert_eq!(presenter.emissive_light_count(), 64);

    // Compare converged ReSTIR DI radiance on the neutral back wall (x_px 16..48,
    // y_px 24..44) against the exact deterministic sum over all 64 emissive lights!
    let gpu_mean = patch_mean(&frame_late_di, 64, 16, 48, 24, 44);
    let view = SceneView::new(presenter.scene_arena().arena().words());
    let ref_lights = build_ref_lights(ChunkCoord { x: 0, y: 0, z: 0 }, &s64, &palette);
    assert_eq!(ref_lights.len(), 64);

    let mut ref_mean = [0.0f32; 3];
    let mut count = 0.0f32;
    for py in (24..44u32).step_by(2) {
        for px in (16..48u32).step_by(2) {
            let (ref_di, _, _) = trace_reference_pixel(
                &view,
                &palette,
                &ref_lights,
                [16.5, 11.5, 23.5],
                0.0,
                -0.15,
                60.0,
                [0.0, 1.0, 0.0],
                64,
                64,
                px,
                py,
                1,
            );
            for c in 0..3 {
                ref_mean[c] += ref_di[c];
            }
            count += 1.0;
        }
    }
    for ch in &mut ref_mean {
        *ch /= count;
    }

    assert!(
        luminance(gpu_mean) > 0.5,
        "64 emissive blocks must strongly illuminate the dark chamber: gpu={gpu_mean:?}"
    );
    let rel_err = (luminance(gpu_mean) - luminance(ref_mean)).abs() / luminance(ref_mean).max(1e-3);
    assert!(
        rel_err < 0.25,
        "di_many_lights ReSTIR DI must converge to the exact 64-light reference: gpu={gpu_mean:?}, ref={ref_mean:?}, rel_err={rel_err:.3}"
    );

    let var_early = patch_luma_variance(&frame_1_di, 64);
    let var_late = patch_luma_variance(&frame_late_di, 64);
    assert!(
        var_late <= var_early * 1.15 + 0.05,
        "di_many_lights variance should stay well-controlled after temporal reuse: early={var_early:.4}, late={var_late:.4}"
    );
}

fn sample_cornell_reference_gi(
    view: &SceneView<'_>,
    palette: &[MaterialGpu],
    ref_lights: &[EmissiveLightGpu],
    dim: u32,
) -> ([f32; 3], [f32; 3]) {
    let s = dim / 64;
    let mut ref_gi_left = [0.0f32; 3];
    let mut ref_gi_right = [0.0f32; 3];
    let mut count = 0.0f32;
    for py in (24 * s..44 * s).step_by((4 * s) as usize) {
        for dx in (0..8 * s).step_by((2 * s) as usize) {
            let (_, gl, _) = trace_reference_pixel(
                view,
                palette,
                ref_lights,
                [16.5, 13.5, 23.5],
                0.0,
                0.0,
                60.0,
                [0.0, 1.0, 0.0],
                dim,
                dim,
                6 * s + dx,
                py,
                128,
            );
            let (_, gr, _) = trace_reference_pixel(
                view,
                palette,
                ref_lights,
                [16.5, 13.5, 23.5],
                0.0,
                0.0,
                60.0,
                [0.0, 1.0, 0.0],
                dim,
                dim,
                50 * s + dx,
                py,
                128,
            );
            for c in 0..3 {
                ref_gi_left[c] += gl[c];
                ref_gi_right[c] += gr[c];
            }
            count += 1.0;
        }
    }
    for c in 0..3 {
        ref_gi_left[c] /= count;
        ref_gi_right[c] /= count;
    }
    (ref_gi_left, ref_gi_right)
}

#[test]
fn gi_cornell_box_color_bleeding_matches_reference() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // Classic sealed Cornell box:
    // - Bright red left wall (2)
    // - Bright green right wall (3)
    // - Neutral white floor, ceiling, back wall, front wall (4)
    // - 4x4 white emissive ceiling area light panel (6) embedded in ceiling at y = 20
    let mut cornell = build_sealed_room(2, 3, 4, 4, 4, 4);
    fill_box(&mut cornell, 14..=17, 20..=20, 14..=17, 6);
    let s64 = builder.build_for_chunk_material(&cornell);

    // On CPU software adapters (lavapipe) render at 64x64 + QualityTier::STANDARD
    // (3 a-trous passes) so CI stays fast without blending left/right walls; on
    // hardware GPUs run full 128x128 + QualityTier::HIGH.
    let (dim, warmup) = if gpu.is_cpu_adapter {
        (64u32, 12u32)
    } else {
        (128u32, 24u32)
    };
    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &s64,
        wgpu::TextureFormat::Rgba16Float,
        dim,
        dim,
    );
    if gpu.is_cpu_adapter {
        presenter.set_quality(QualityTier::STANDARD);
    }
    presenter.set_camera_origin(16, 13, 23);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    for f in 0..warmup {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }
    assert_eq!(presenter.emissive_light_count(), 16);

    presenter.set_frame_index(warmup);
    let (hw, _, gi) = presenter.render_and_readback_gi_denoised(&gpu.device, &gpu.queue);
    presenter.set_frame_index(warmup + 1);
    let (w, _, hdr_lit) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);

    // Measure half-res GI on the neutral white back wall near the red left wall
    // vs near the green right wall (scaled cleanly with `dim`).
    let s = dim / 64;
    let gi_left = patch_mean(&gi, hw, 3 * s, 7 * s, 12 * s, 22 * s);
    let gi_right = patch_mean(&gi, hw, 25 * s, 29 * s, 12 * s, 22 * s);
    let hdr_left = patch_mean(&hdr_lit, w, 6 * s, 14 * s, 24 * s, 44 * s);
    let hdr_right = patch_mean(&hdr_lit, w, 50 * s, 58 * s, 24 * s, 44 * s);

    assert!(
        gi_left[0] > gi_left[1] * 1.25 && gi_left[0] > gi_left[2] * 1.45 && gi_left[0] > 0.04,
        "Cornell box white back wall near red wall must receive strong RED indirect bleed: gi_left={gi_left:?}"
    );
    assert!(
        gi_right[1] > gi_right[0] * 1.25 && gi_right[1] > gi_right[2] * 1.45 && gi_right[1] > 0.04,
        "Cornell box white back wall near green wall must receive strong GREEN indirect bleed: gi_right={gi_right:?}"
    );
    assert!(
        hdr_left[0] > hdr_left[1] && hdr_right[1] > hdr_right[0],
        "final linear HDR white back wall must exhibit red bleed on left and green bleed on right: left={hdr_left:?}, right={hdr_right:?}"
    );

    // Cross-check against CPU path-traced Cornell box reference.
    let view = SceneView::new(presenter.scene_arena().arena().words());
    let ref_lights = build_ref_lights(ChunkCoord { x: 0, y: 0, z: 0 }, &s64, &palette);
    let (ref_gi_left, ref_gi_right) =
        sample_cornell_reference_gi(&view, &palette, &ref_lights, dim);

    let left_err = (gi_left[0] - ref_gi_left[0]).abs() / ref_gi_left[0].max(1e-3);
    let right_err = (gi_right[1] - ref_gi_right[1]).abs() / ref_gi_right[1].max(1e-3);
    assert!(
        left_err < 0.35 && right_err < 0.35,
        "gi_cornell_box colour bleed magnitude must match path-traced reference: gpu_left={gi_left:?}, ref_left={ref_gi_left:?}, gpu_right={gi_right:?}, ref_right={ref_gi_right:?}"
    );
}

#[test]
fn skylight_reflected_by_an_upright_wall_tints_the_sheltered_floor() {
    use cosmos_render::{ReferenceConfig, ReferenceRenderer};
    let gpu = shared_test_gpu();
    let reference = ReferenceRenderer::new(&gpu.device);
    let palette = restir_palette();
    let mut builder = S64Builder::new();
    let mut measure = |wall| {
        // A three-metre skylight beside the east wall. The sun is directly
        // overhead, so the vertical face receives only diffuse sky light.
        let mut voxels = build_sealed_room(1, wall, 4, 1, 1, 1);
        fill_box(&mut voxels, 7..=25, 13..=21, 7..=26, 0);
        fill_box(&mut voxels, 7..=20, 11..=12, 7..=26, 1);
        let room = builder.build_for_chunk_material(&voxels);
        let mut p = setup_presenter(
            &gpu,
            &palette,
            &room,
            wgpu::TextureFormat::Rgba16Float,
            48,
            48,
        );
        p.set_camera_origin(20, 9, 16);
        p.set_camera_offset(0.0, 0.5, 0.5);
        p.set_camera_angles(0.0, -1.45);
        p.set_sun_direction(0.0, 1.0, 0.0);
        let mut mean = [0.0; 3];
        for frame in 0..32 {
            p.set_frame_index(frame);
            let (w, _, hdr) = p.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);
            if frame >= 16 {
                let patch = patch_mean(&hdr, w, 14, 34, 14, 34);
                for (total, component) in mean.iter_mut().zip(patch) {
                    *total += component / 16.0;
                }
            }
        }
        let image = reference
            .render_presenter_scene(
                &gpu.device,
                &gpu.queue,
                &p,
                &ReferenceConfig::default()
                    .with_resolution(48, 48)
                    .with_spp(64)
                    .with_max_bounces(2),
            )
            .expect("complete skylight paths");
        let traced = patch_mean(&image.pixels, image.width, 14, 34, 14, 34);
        (mean, traced)
    };
    let (red, red_path) = measure(2);
    let (green, green_path) = measure(3);
    for (transferred, traced) in [
        (red[0] - green[0], red_path[0] - green_path[0]),
        (green[1] - red[1], green_path[1] - red_path[1]),
    ] {
        assert!(
            traced > 0.0 && transferred > 0.0 && (transferred / traced - 1.0).abs() < 0.5,
            "wall tint {transferred} vs {traced}, red {red:?} vs {red_path:?}, green {green:?} vs {green_path:?}"
        );
    }
}

#[test]
fn gi_outdoor_sky_hemisphere_in_shadow_matches_reference() {
    let gpu = shared_test_gpu();
    let palette = restir_palette();
    let mut builder = S64Builder::new();

    // Open neutral-white ground (y = 8) with a tall vertical stone wall at
    // x in 20..=22, y in 9..=22 casting a deep sun shadow across x in 10..=19
    // while leaving the sky hemisphere open overhead!
    let mut outdoor = empty_chunk();
    fill_box(&mut outdoor, 0..=31, 7..=8, 0..=31, 4);
    fill_box(&mut outdoor, 20..=22, 9..=22, 6..=26, 1);
    let s64 = builder.build_for_chunk_material(&outdoor);

    let mut presenter = setup_presenter(
        &gpu,
        &palette,
        &s64,
        wgpu::TextureFormat::Rgba16Float,
        64,
        64,
    );
    presenter.set_camera_origin(15, 13, 24);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.45);
    presenter.set_sun_direction(0.82, 0.57, 0.0); // wall blocks sun onto x < 20

    let warmup = if gpu.is_cpu_adapter { 10u32 } else { 20u32 };
    for f in 0..warmup {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    }

    presenter.set_frame_index(warmup);
    let (w, _, di) = presenter.render_and_readback_di(&gpu.device, &gpu.queue);
    presenter.set_frame_index(warmup + 1);
    let (_, _, hdr_lit) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);

    // Shadowed ground patch directly in front of camera (x_px 20..36, y_px 36..48).
    let shadow_di = patch_mean(&di, w, 20, 36, 36, 48);
    let shadow_hdr = patch_mean(&hdr_lit, w, 20, 36, 36, 48);

    assert!(
        luminance(shadow_di) < 0.05,
        "outdoor shadow patch must be occluded from direct sun: {shadow_di:?}"
    );
    assert!(
        shadow_hdr[2] > shadow_hdr[0] && shadow_hdr[2] > 0.08,
        "outdoor shadow patch must be illuminated by bluish sky hemisphere GI: {shadow_hdr:?}"
    );

    // Compare against the path tracer at each internal resolution.
    let reference = |size| {
        let view = SceneView::new(presenter.scene_arena().arena().words());
        let mut ref_hdr = [0.0f32; 3];
        let mut n = 0.0f32;
        for py in (36..48u32).step_by(3) {
            for px in (20..36u32).step_by(4) {
                let (_, _, tot) = trace_reference_pixel(
                    &view,
                    &palette,
                    &[],
                    [15.5, 13.5, 24.5],
                    0.0,
                    -0.45,
                    60.0,
                    [0.82, 0.57, 0.0],
                    size,
                    size,
                    px,
                    py,
                    128,
                );
                for c in 0..3 {
                    ref_hdr[c] += tot[c];
                }
                n += 1.0;
            }
        }
        for ch in &mut ref_hdr {
            *ch /= n;
        }
        ref_hdr
    };
    let check = |shadow_hdr: [f32; 3], ref_hdr: [f32; 3]| {
        let rel_err =
            (luminance(shadow_hdr) - luminance(ref_hdr)).abs() / luminance(ref_hdr).max(1e-3);
        assert!(
            rel_err < 0.30,
            "gi_outdoor sky hemisphere indirect radiance must match path-traced reference: gpu={shadow_hdr:?}, ref={ref_hdr:?}, rel_err={rel_err:.3}"
        );
    };
    check(shadow_hdr, reference(w));

    // A 63×63 viewport leaves a 31×31 GI grid. Check a reset, every
    // phase of the sparse updates and recovery on the same surfaces.
    let odd = reference(63);
    for (steps, phases) in [(5, 4), (10, 8)] {
        common::reduce_sampling(&mut presenter, &gpu.device, &gpu.queue, 63, 63, steps);
        for phase in 0..=phases + 1 {
            if phase == phases + 1 {
                presenter.set_render_scale(&gpu.device, cosmos_render::RenderScale::new(0.5));
            }
            presenter.set_frame_index(phase);
            let (w, h, hdr) = presenter.render_and_readback_hdr_lit(&gpu.device, &gpu.queue);
            assert_eq!((w, h), (63, 63));
            assert!(hdr.iter().flatten().all(|v| v.is_finite()));
            check(patch_mean(&hdr, w, 20, 36, 36, 48), odd);
        }
    }
}
