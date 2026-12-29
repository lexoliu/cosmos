//! Headless `wgpu` GPU verification tests for issue #30 on NVIDIA Tesla T4:
//! - `reflect_metal`: STBN-driven GGX VNDF reflections, roughness/metallic gating
//!   (`metallic > 0.0 || roughness < 0.5`), and 2-bounce specular chain on `QualityTier::HIGH`
//! - `reflect_rough`: white-furnace energy preservation with the startup-computed
//!   32×32 `R16Float` Kulla-Conty LUT vs darkening without energy compensation
//! - `sss_ice_backlit`: inward `-N` S64 thickness traversal, Beer-Lambert
//!   volumetric `absorption`, `subsurface_color`, and backlit transmission
//! - `sss_leaves`: backlit foliage transmission proportional to canopy thickness
//!   and spectral absorption
//! - `procedural_tex_stone`: seamless 3D triplanar procedural textures, isotropic
//!   normal perturbation, and parallax occlusion mapping (POM) with zero seams
//! - Core WGSL portability (zero `enable f16;`) and zero-allocation DRS stability

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::suboptimal_flops,
    clippy::significant_drop_tightening,
    clippy::too_many_lines,
    reason = "test-only GPU verification math mirrors WGSL f32 formulas and holds shared GPU lock for test duration"
)]

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialRegistry, OpticalProps};
use cosmos_render::shader::{resolved_source_for, sources};
use cosmos_render::{
    ComputePresenter, ComputeShaderKind, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform,
    KULLA_CONTY_LUT_SIZE, KullaContyLut, KullaContyLutData, MATERIAL_FLAG_GRANULAR_SOIL,
    MATERIAL_FLAG_GRASS_TURF, MATERIAL_FLAG_POROUS_FOLIAGE, MATERIAL_FLAG_WOOD_BARK, MaterialGpu,
    QualityTier, ReferenceConfig, ReferenceRenderer, RenderScale, S64, S64Builder,
    build_material_palette, encode_rgb8_png, request_device_with_optional_features,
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
        let (device, queue) = block_on(request_device_with_optional_features(
            &adapter,
            "cosmos #30 test gpu",
        ))
        .expect("request_device_with_optional_features must succeed");
        Mutex::new(TestGpu {
            device,
            queue,
            is_cpu_adapter,
        })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn build_chunk_s64(builder: &mut S64Builder, populate: impl FnOnce(&mut [u16])) -> S64 {
    let mut materials = vec![0u16; CHUNK_VOLUME];
    populate(&mut materials);
    let array: Box<[u16; CHUNK_VOLUME]> = materials
        .into_boxed_slice()
        .try_into()
        .expect("chunk material slice matches CHUNK_VOLUME");
    builder.build_for_chunk_material(&array)
}

const fn opaque_material(
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    emission: f32,
    ior: f32,
) -> MaterialGpu {
    MaterialGpu::from_optical(&OpticalProps {
        albedo,
        roughness,
        metallic,
        emission,
        ior,
        opacity: 1.0,
        absorption: [0.0; 3],
        subsurface: 0.0,
        subsurface_color: [0.0; 3],
        _padding: 0.0,
    })
}

const fn translucent_material(
    albedo: [f32; 3],
    roughness: f32,
    ior: f32,
    opacity: f32,
    absorption: [f32; 3],
    subsurface: f32,
    subsurface_color: [f32; 3],
) -> MaterialGpu {
    MaterialGpu::from_optical(&OpticalProps {
        albedo,
        roughness,
        metallic: 0.0,
        emission: 0.0,
        ior,
        opacity,
        absorption,
        subsurface,
        subsurface_color,
        _padding: 0.0,
    })
}

fn mean_rgb_region<const N: usize>(
    pixels: &[[f32; N]],
    width: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let px = pixels[(y * width + x) as usize];
            sum[0] += f64::from(px[0]);
            sum[1] += f64::from(px[1]);
            sum[2] += f64::from(px[2]);
            count += 1;
        }
    }
    let n = count.max(1) as f64;
    [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ]
}

fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn decode_f16(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let norm_exp = 127 - 14 - shift;
            let norm_frac = (frac << shift) & 0x03FF;
            sign | (norm_exp << 23) | (norm_frac << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        let norm_exp = exp + (127 - 15);
        sign | (norm_exp << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn readback_r16f_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<f32> {
    let raw_row = width * 2;
    let bpr =
        raw_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let size = u64::from(bpr) * u64::from(height);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r16f lut readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("r16f lut readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let mapped = Arc::new(Mutex::new(None));
    let mapped_clone = Arc::clone(&mapped);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        *mapped_clone.lock().expect("lock poisoned") = Some(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    mapped
        .lock()
        .expect("lock poisoned")
        .take()
        .expect("callback did not run")
        .expect("map_async failed");

    let bytes = slice.get_mapped_range();
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let start = (y * bpr) as usize;
        let row = &bytes[start..start + (width * 2) as usize];
        for pair in row.as_chunks::<2>().0 {
            out.push(decode_f16(u16::from_le_bytes(*pair)));
        }
    }
    drop(bytes);
    staging.unmap();
    out
}

/// `reflect_metal`: verifies GGX VNDF reflection gating (`metallic > 0 || roughness < 0.5`),
/// crisp metallic mirror reflections, and 2-bounce specular chains on `QualityTier::HIGH`.
#[test]
fn reflect_metal_ggx_gating_and_high_tier_second_bounce() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    // Palette:
    // 1: polished chrome metal (metallic = 1.0, roughness = 0.04)
    // 2: matte stone dielectric (metallic = 0.0, roughness = 0.92 -> MUST skip reflection!)
    // 3: bright cyan-gold emissive beacon (visible only via 2nd bounce off facing mirror)
    // 4: dark matte absorber
    let palette = vec![
        MaterialGpu::empty(),
        opaque_material([0.96, 0.96, 0.96], 0.04, 1.0, 0.0, 2.5),
        opaque_material([0.50, 0.50, 0.50], 0.92, 0.0, 0.0, 1.4),
        opaque_material([0.20, 0.95, 1.00], 0.50, 0.0, 8.0, 1.5),
        opaque_material([0.05, 0.05, 0.05], 0.95, 0.0, 0.0, 1.4),
    ];

    let chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 4..28u8 {
            for x in 2..30u8 {
                let front_mat = if x < 14 {
                    2 // matte stone on left
                } else if x < 21 {
                    1 // polished chrome mirror in centre-right
                } else {
                    3 // bright cyan emissive beacon on far right (seen via 2nd bounce!)
                };
                voxels[LocalPos::new(x, y, 10).to_index()] = front_mat;
                // Back mirror wall behind camera at z = 22
                voxels[LocalPos::new(x, y, 22).to_index()] = 1;
            }
        }
    });

    let (vp_w, vp_h) = if gpu.is_cpu_adapter {
        (64, 36)
    } else {
        (128, 72)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, vp_w, vp_h);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .expect("insert corridor chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(15, 16, 16);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.28, 0.0);
    // Sun below horizon so ambient/direct sun does not mask the 2nd-bounce beacon.
    presenter.set_sun_direction(0.0, -1.0, 0.0);
    presenter.set_exposure(1.0);

    // 1. Standard quality (1 specular bounce):
    presenter.set_quality(QualityTier::STANDARD);
    presenter.reset_temporal_history();
    let (rw, rh, std_raw) = presenter.render_and_readback_reflect_raw(&gpu.device, &gpu.queue);
    assert_eq!((rw, rh), (vp_w / 2, vp_h / 2));

    // Left region hits matte stone (metallic = 0, roughness = 0.92) -> MUST be gated to 0.
    let stone_refl = mean_rgb_region(&std_raw, rw, rw / 32, rw / 6, rh / 3, (rh * 2) / 3);
    assert!(
        luminance(stone_refl) < 1e-4,
        "matte stone (metallic=0, roughness>=0.5) must be gated to zero in reflect.wgsl, got {stone_refl:?}"
    );

    let warmup = if gpu.is_cpu_adapter { 3 } else { 6 };
    let mut std_mirror = [0.0; 3];
    for f in 1..=warmup {
        presenter.set_frame_index(f);
        let (w, h, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        std_mirror = mean_rgb_region(
            &refl,
            w,
            (w * 3) / 8,
            (w * 17) / 32,
            (h * 3) / 8,
            (h * 5) / 8,
        );
    }

    // 2. High quality (2 specular bounces):
    presenter.set_quality(QualityTier::HIGH);
    presenter.reset_temporal_history();
    let mut high_mirror = [0.0; 3];
    for f in 10..=(10 + warmup) {
        presenter.set_frame_index(f);
        let (w, h, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        high_mirror = mean_rgb_region(
            &refl,
            w,
            (w * 3) / 8,
            (w * 17) / 32,
            (h * 3) / 8,
            (h * 5) / 8,
        );
    }

    // High (2 bounces) must see the cyan emissive beacon reflected off the back mirror!
    assert!(
        high_mirror[2] > 2.0 && high_mirror[1] > 1.5,
        "QualityTier::HIGH 2-bounce reflection must capture the cyan emissive beacon, got {high_mirror:?}"
    );
    assert!(
        luminance(high_mirror) > luminance(std_mirror) * 5.0 + 1.0,
        "QualityTier::HIGH (2 bounces, {high_mirror:?}) must far exceed STANDARD (1 bounce, {std_mirror:?}) in a mirror-to-mirror-to-beacon corridor"
    );
}

/// `reflect_rough`: verifies Kulla-Conty 32×32 `R16Float` LUT upload on GPU
/// and white-furnace energy preservation on rough conductors (roughness = 0.85)
/// compared to single-scattering darkening without Kulla-Conty compensation.
#[test]
fn reflect_rough_furnace_energy_preservation_with_kulla_conty_lut() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    // Palette:
    // 1: pure white emissive furnace enclosure (`metallic = 1.0, emission = 1.0` ->
    //    zero diffuse, exact outgoing radiance = (1.0, 1.0, 1.0) in every direction!)
    // 2: rough ideal white conductor (`albedo = [1, 1, 1], metallic = 1.0, roughness = 0.85`)
    let palette = vec![
        MaterialGpu::empty(),
        opaque_material([1.0, 1.0, 1.0], 0.95, 1.0, 1.0, 2.5),
        opaque_material([1.0, 1.0, 1.0], 0.85, 1.0, 0.0, 2.5),
    ];

    let furnace_chunk = build_chunk_s64(&mut builder, |voxels| {
        for z in 1..=30u8 {
            for y in 1..=30u8 {
                for x in 1..=30u8 {
                    let on_shell = x == 1 || x == 30 || y == 1 || y == 30 || z == 1 || z == 30;
                    if on_shell {
                        voxels[LocalPos::new(x, y, z).to_index()] = 1;
                    }
                }
            }
        }
        for y in 2..30u8 {
            for x in 2..30u8 {
                voxels[LocalPos::new(x, y, 6).to_index()] = 2;
            }
        }
    });

    let (vp_w, vp_h, frames) = if gpu.is_cpu_adapter {
        (64, 36, 12u32)
    } else {
        (128, 72, 24u32)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, vp_w, vp_h);
    presenter.set_temporal_upscaling_enabled(false);
    // Use 1 bounce so furnace walls emit exact Li = 1.0 without re-bouncing off themselves.
    presenter.set_quality(QualityTier::STANDARD);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &furnace_chunk)
        .expect("insert furnace chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 16);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    // Sun below horizon: zero direct sun, pure furnace reflections.
    presenter.set_sun_direction(0.0, -1.0, 0.0);

    // 1. Run with the genuine 32x32 R16Float Kulla-Conty LUT active and converge STBN.
    let mut with_kc = [0.0f32; 3];
    for f in 0..frames {
        presenter.set_frame_index(f);
        let (w, h, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        with_kc = mean_rgb_region(&refl, w, w / 3, (w * 2) / 3, h / 3, (h * 2) / 3);
    }

    // Verify the uploaded GPU LUT textures have exact format `R16Float`, size `32x32` / `32x1`,
    // and their VRAM contents match `KullaContyLutData::shared()`.
    let lut_ref = presenter.kulla_conty_lut();
    assert_eq!(lut_ref.e_texture().format(), wgpu::TextureFormat::R16Float);
    assert_eq!(
        lut_ref.e_avg_texture().format(),
        wgpu::TextureFormat::R16Float
    );
    assert_eq!(
        (lut_ref.e_texture().width(), lut_ref.e_texture().height()),
        (KULLA_CONTY_LUT_SIZE, KULLA_CONTY_LUT_SIZE)
    );
    let gpu_e = readback_r16f_texture(
        &gpu.device,
        &gpu.queue,
        lut_ref.e_texture(),
        KULLA_CONTY_LUT_SIZE,
        KULLA_CONTY_LUT_SIZE,
    );
    let cpu_lut = KullaContyLutData::shared();
    for (idx, (&gpu_val, &cpu_val)) in gpu_e.iter().zip(&cpu_lut.e_mu).enumerate() {
        assert!(
            (gpu_val - cpu_val).abs() < 2e-3,
            "Kulla-Conty E LUT mismatch at texel {idx}: gpu={gpu_val}, cpu={cpu_val}"
        );
    }

    // 2. Swap in the all-ones identity LUT (single-scattering GGX without Kulla-Conty)
    //    and measure the exact same rough conductor wall under the same white furnace.
    presenter.set_kulla_conty_lut(KullaContyLut::identity(&gpu.device));
    let mut without_kc = [0.0f32; 3];
    for f in 0..frames {
        presenter.set_frame_index(f);
        let (w, h, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        without_kc = mean_rgb_region(&refl, w, w / 3, (w * 2) / 3, h / 3, (h * 2) / 3);
    }

    let lum_with = luminance(with_kc);
    let lum_without = luminance(without_kc);

    // Without Kulla-Conty, single-scattering GGX at roughness=0.85 darkens substantially (< 0.87).
    assert!(
        lum_without < 0.87,
        "without Kulla-Conty compensation, rough conductor should exhibit furnace darkening (< 0.87), got {without_kc:?} (lum={lum_without})"
    );
    // With Kulla-Conty LUT, rough white conductor preserves furnace energy near 1.0!
    assert!(
        (0.92..=1.07).contains(&lum_with),
        "with 32x32 R16Float Kulla-Conty LUT, rough white conductor must preserve furnace energy (~1.0), got {with_kc:?} (lum={lum_with})"
    );
    assert!(
        lum_with > lum_without + 0.12,
        "Kulla-Conty LUT ({lum_with}) must recover >12% lost rough-conductor energy over uncompensated GGX ({lum_without})"
    );
}

/// `sss_ice_backlit`: verifies inward `-N` S64 thickness traversal, Beer-Lambert
/// volumetric `absorption`, `subsurface_color`, and backlit transmission on thin vs
/// thick ice slabs compared against opaque stone.
#[test]
fn sss_ice_backlit_transmission_proportional_to_thickness_and_absorption() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let ice_absorption = [0.60, 0.16, 0.04];
    let palette = vec![
        MaterialGpu::empty(),
        translucent_material(
            [0.65, 0.85, 0.96],
            0.15,
            1.31,
            0.60,
            ice_absorption,
            0.85,
            [0.55, 0.86, 1.00],
        ),
        opaque_material([0.50, 0.50, 0.50], 0.90, 0.0, 0.0, 1.45),
    ];

    // Three vertical panels facing +Z (front face at z = 14) with sun behind them (-Z):
    // Thin and thick slabs are placed symmetrically about the camera axis (x = 16.5)
    // so both see identical view-to-sun forward-scattering angles.
    let chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 6..26u8 {
            for x in 9..16u8 {
                voxels[LocalPos::new(x, y, 14).to_index()] = 1;
            }
            for x in 17..24u8 {
                for z in 11..=14u8 {
                    voxels[LocalPos::new(x, y, z).to_index()] = 1;
                }
            }
            for x in 25..31u8 {
                voxels[LocalPos::new(x, y, 14).to_index()] = 2;
            }
        }
    });

    let (vp_w, vp_h) = if gpu.is_cpu_adapter {
        (64, 36)
    } else {
        (128, 72)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, vp_w, vp_h);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .expect("insert ice slab chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 24);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(70.0);
    // Sun behind the slabs (-Z, slightly elevated so sun_strength > 0).
    presenter.set_sun_direction(0.0, 0.35, -0.94);

    let (w, h, sss) = presenter.render_and_readback_sss(&gpu.device, &gpu.queue);
    assert_eq!((w, h), (vp_w.div_ceil(2), vp_h.div_ceil(2)));

    let thin_ice = mean_rgb_region(&sss, w, (w * 17) / 64, (w * 27) / 64, h / 3, (h * 2) / 3);
    let thick_ice = mean_rgb_region(&sss, w, (w * 37) / 64, (w * 47) / 64, h / 3, (h * 2) / 3);
    let stone = mean_rgb_region(&sss, w, (w * 7) / 8, (w * 31) / 32, h / 3, (h * 2) / 3);

    // Opaque stone must skip SSS completely.
    assert!(
        luminance(stone) < 1e-5,
        "opaque stone (subsurface=0) must emit zero SSS, got {stone:?}"
    );
    // A low sun loses blue light on its way through the atmosphere.
    // Retain the atmospheric measurement for the thickness checks below.
    assert!(
        thin_ice[2] > 0.5 && thin_ice[1] > thin_ice[0] && thin_ice[2] > thin_ice[0],
        "red must be absorbed most strongly at low sun: {thin_ice:?}"
    );
    // Thick 4 m ice must be strictly dimmer than 1 m thin ice.
    assert!(
        luminance(thick_ice) < luminance(thin_ice) * 0.85,
        "4 m thick ice ({thick_ice:?}) must attenuate strictly below 1 m thin ice ({thin_ice:?})"
    );
    // Beer-Lambert spectral check: red (absorption 0.60) attenuates far faster than
    // blue (absorption 0.04) across the extra 3 m thickness!
    let ratio_r = thick_ice[0] / thin_ice[0].max(1e-5);
    let ratio_b = thick_ice[2] / thin_ice[2].max(1e-5);
    let expected_r = (-3.0 * ice_absorption[0]).exp(); // ~0.165
    let expected_b = (-3.0 * ice_absorption[2]).exp(); // ~0.887
    assert!(
        (ratio_r - expected_r).abs() < 0.05,
        "red Beer-Lambert attenuation mismatch: ratio_r={ratio_r}, expected={expected_r} (thin={thin_ice:?}, thick={thick_ice:?})"
    );
    assert!(
        (ratio_b - expected_b).abs() < 0.05,
        "blue Beer-Lambert attenuation mismatch: ratio_b={ratio_b}, expected={expected_b} (thin={thin_ice:?}, thick={thick_ice:?})"
    );
    assert!(
        thick_ice[2] / thick_ice[0].max(1e-5) > thin_ice[2] / thin_ice[0].max(1e-5) * 3.0,
        "thick ice must shift strongly bluer than thin ice due to Beer-Lambert red absorption"
    );

    // Also confirm `shade.wgsl` composites SSS additively into linear HDR output.
    let (hw, hh, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let thin_hdr = mean_rgb_region(
        &hdr,
        hw,
        (hw * 17) / 64,
        (hw * 27) / 64,
        hh / 3,
        (hh * 2) / 3,
    );
    let stone_hdr = mean_rgb_region(&hdr, hw, (hw * 7) / 8, (hw * 31) / 32, hh / 3, (hh * 2) / 3);
    assert!(
        thin_hdr[2] > stone_hdr[2] + 0.5,
        "backlit thin ice HDR ({thin_hdr:?}) must shine brightly over backlit stone ({stone_hdr:?})"
    );

    // Isolate the material transfer under equal-energy incident light.
    presenter.set_atmosphere(cosmos_render::PlanetAtmosphereConfig {
        solar_irradiance: [10.0; 3],
        ..cosmos_render::PlanetAtmosphereConfig::airless()
    });
    let (_, _, neutral) = presenter.render_and_readback_sss(&gpu.device, &gpu.queue);
    let [red, green, blue] = mean_rgb_region(
        &neutral,
        w,
        (w * 17) / 64,
        (w * 27) / 64,
        h / 3,
        (h * 2) / 3,
    );
    assert!(
        blue > 0.5 && blue > green && green > red,
        "ice transmitted {red} {green} {blue}"
    );
    assert!(
        blue / red > thin_ice[2] / thin_ice[0],
        "atmospheric reddening missing"
    );
    for (channel, absorption, tint) in [
        (red, ice_absorption[0], 0.55),
        (green, ice_absorption[1], 0.86),
    ] {
        let expected = tint * (ice_absorption[2] - absorption).exp();
        assert!(
            (channel / blue - expected).abs() < 0.01,
            "spectral transfer {channel} / {blue}, expected {expected}"
        );
    }
}

/// `sss_leaves`: verifies backlit foliage transmission through thin vs thick leaf
/// canopies and occlusion by an opaque backing trunk.
#[test]
fn sss_leaves_backlit_canopy_transmission() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let leaf_absorption = [0.45, 0.14, 0.90];
    let palette = vec![
        MaterialGpu::empty(),
        translucent_material(
            [0.18, 0.42, 0.10],
            0.70,
            1.42,
            0.75,
            leaf_absorption,
            0.75,
            [0.46, 0.88, 0.16],
        ),
        opaque_material([0.32, 0.20, 0.10], 0.90, 0.0, 0.0, 1.45),
    ];

    let chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 6..26u8 {
            for x in 9..16u8 {
                voxels[LocalPos::new(x, y, 14).to_index()] = 1;
            }
            for x in 17..24u8 {
                for z in 12..=14u8 {
                    voxels[LocalPos::new(x, y, z).to_index()] = 1;
                }
            }
            for x in 25..31u8 {
                voxels[LocalPos::new(x, y, 14).to_index()] = 1;
                voxels[LocalPos::new(x, y, 13).to_index()] = 2;
            }
        }
    });

    let (vp_w, vp_h) = if gpu.is_cpu_adapter {
        (64, 36)
    } else {
        (128, 72)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, vp_w, vp_h);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .expect("insert leaf chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 24);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(70.0);
    presenter.set_sun_direction(0.0, 0.40, -0.92);

    let (w, h, sss) = presenter.render_and_readback_sss(&gpu.device, &gpu.queue);
    let thin_leaf = mean_rgb_region(&sss, w, (w * 17) / 64, (w * 27) / 64, h / 3, (h * 2) / 3);
    let thick_leaf = mean_rgb_region(&sss, w, (w * 37) / 64, (w * 47) / 64, h / 3, (h * 2) / 3);
    let trunk_backed = mean_rgb_region(&sss, w, (w * 7) / 8, (w * 31) / 32, h / 3, (h * 2) / 3);

    // Thin backlit leaves transmit vivid green-dominant sunlight (G > R > B).
    assert!(
        thin_leaf[1] > 0.5 && thin_leaf[1] > thin_leaf[0] && thin_leaf[1] > thin_leaf[2] * 4.0,
        "thin backlit leaves must transmit green-dominant SSS radiance, got {thin_leaf:?}"
    );
    // Thick 3 m leaf canopy attenuates below 1 m thin leaves according to Beer-Lambert.
    let expected_g = (-2.0 * leaf_absorption[1]).exp(); // ~0.756
    let ratio_g = thick_leaf[1] / thin_leaf[1].max(1e-5);
    assert!(
        (ratio_g - expected_g).abs() < 0.06,
        "leaf green Beer-Lambert ratio mismatch: got {ratio_g}, expected {expected_g} (thin={thin_leaf:?}, thick={thick_leaf:?})"
    );
    // Leaves backed by an opaque trunk cannot receive direct backlit sunlight.
    assert!(
        trunk_backed[1] < thin_leaf[1] * 0.25,
        "trunk-backed leaves ({trunk_backed:?}) must not leak backlit sun transmission ({thin_leaf:?})"
    );
}

/// `procedural_tex_stone`: verifies seamless 3D triplanar procedural textures,
/// finite-difference normal perturbation, and parallax occlusion mapping (POM)
/// on a stone wall and 90° corner without per-voxel or triplanar seam artifacts.
#[test]
fn procedural_tex_stone_3d_triplanar_pom_and_seamless_edges() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let palette = vec![
        MaterialGpu::empty(),
        // Stone: high roughness matte dielectric (full 3D triplanar + POM relief)
        opaque_material([0.52, 0.52, 0.52], 0.92, 0.0, 0.0, 1.45),
    ];

    let chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 8..24u8 {
            for x in 8..24u8 {
                voxels[LocalPos::new(x, y, 12).to_index()] = 1;
            }
        }
    });

    let dim = if gpu.is_cpu_adapter { 64 } else { 128 };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, dim, dim);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .expect("insert stone chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 15);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    // Raking sunlight so 3D normal perturbation & POM grooves modulate shading strongly.
    presenter.set_sun_direction(0.65, 0.45, 0.61);

    let (w, h, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    assert_eq!((w, h), (dim, dim));

    // Sample interior of a single central voxel face: must exhibit rich sub-voxel
    // micro-detail variance (not flat constant shading!).
    let lo = (w * 27) / 64;
    let hi = (w * 37) / 64;
    let mut values = Vec::new();
    for y in lo..hi {
        for x in lo..hi {
            let px = hdr[(y * w + x) as usize];
            assert!(
                px[0].is_finite() && px[1].is_finite() && px[2].is_finite(),
                "non-finite HDR value at ({x}, {y}): {px:?}"
            );
            values.push(luminance([px[0], px[1], px[2]]));
        }
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32;
    let stddev = var.sqrt();
    let rel_contrast = stddev / mean.max(1e-4);
    assert!(
        rel_contrast > 0.04,
        "3D procedural texture + normal perturbation + POM must produce clear sub-voxel surface detail (mean={mean}, stddev={stddev}, rel={rel_contrast})"
    );

    // Check continuity across the integer voxel boundary (screen centre `w / 2`):
    // average horizontal pixel-to-pixel jump across the boundary column must be comparable
    // to interior adjacent-pixel variation (no harsh per-voxel step seam!).
    let mid = w / 2;
    let interior_x = (w * 7) / 16;
    let mut boundary_diffs = Vec::new();
    let mut interior_diffs = Vec::new();
    for y in (h * 5 / 16)..(h * 11 / 16) {
        let left = luminance([
            hdr[(y * w + (mid - 1)) as usize][0],
            hdr[(y * w + (mid - 1)) as usize][1],
            hdr[(y * w + (mid - 1)) as usize][2],
        ]);
        let right = luminance([
            hdr[(y * w + mid) as usize][0],
            hdr[(y * w + mid) as usize][1],
            hdr[(y * w + mid) as usize][2],
        ]);
        boundary_diffs.push((right - left).abs());

        let i_left = luminance([
            hdr[(y * w + interior_x) as usize][0],
            hdr[(y * w + interior_x) as usize][1],
            hdr[(y * w + interior_x) as usize][2],
        ]);
        let i_right = luminance([
            hdr[(y * w + interior_x + 1) as usize][0],
            hdr[(y * w + interior_x + 1) as usize][1],
            hdr[(y * w + interior_x + 1) as usize][2],
        ]);
        interior_diffs.push((i_right - i_left).abs());
    }
    let mean_boundary = boundary_diffs.iter().sum::<f32>() / boundary_diffs.len() as f32;
    let mean_interior = interior_diffs.iter().sum::<f32>() / interior_diffs.len() as f32;
    assert!(
        mean_boundary < mean_interior * 2.5 + 0.03,
        "3D procedural texture must remain seamless across voxel edges (boundary_diff={mean_boundary}, interior_diff={mean_interior})"
    );

    // Oblique 45-degree view over a 3D stone step corner (+Y top face meeting +Z front face):
    // exercises parallax occlusion mapping at shallow grazing angle and triplanar continuity.
    let step_chunk = build_chunk_s64(&mut builder, |step_voxels| {
        for z in 8..16u8 {
            for y in 8..16u8 {
                for x in 8..24u8 {
                    step_voxels[LocalPos::new(x, y, z).to_index()] = 1;
                }
            }
        }
    });
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &step_chunk)
        .expect("insert stone step chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 18, 19);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.55);
    let (cw, ch, corner_hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    assert_eq!((cw, ch), (dim, dim));
    let mut corner_vals = Vec::new();
    for y in (ch * 11 / 32)..(ch * 21 / 32) {
        for x in (cw * 11 / 32)..(cw * 21 / 32) {
            let px = corner_hdr[(y * cw + x) as usize];
            assert!(
                px[0].is_finite() && px[1].is_finite() && px[2].is_finite(),
                "non-finite oblique POM HDR value at ({x}, {y}): {px:?}"
            );
            corner_vals.push(luminance([px[0], px[1], px[2]]));
        }
    }
    let c_mean = corner_vals.iter().sum::<f32>() / corner_vals.len() as f32;
    let c_var = corner_vals
        .iter()
        .map(|v| (v - c_mean) * (v - c_mean))
        .sum::<f32>()
        / corner_vals.len() as f32;
    assert!(
        c_mean > 0.2 && c_var.sqrt() > 0.05,
        "oblique 3D stone corner must preserve finite lit POM detail across top and front faces (mean={c_mean}, std={})",
        c_var.sqrt()
    );
}

fn has_enable_f16_directive(source: &str) -> bool {
    source.lines().any(|line| {
        let code = line.split("//").next().unwrap_or("");
        code.contains("enable f16")
    })
}

/// Verifies zero `enable f16;` directives across all resolved shaders and
/// zero-allocation DRS transitions with SSS + Kulla-Conty active.
#[test]
fn zero_enable_f16_and_zero_allocation_drs_with_pbr_sss() {
    for kind in ComputeShaderKind::ALL {
        let resolved = resolved_source_for(*kind);
        assert!(
            !has_enable_f16_directive(&resolved),
            "{kind:?} must not emit `enable f16;` in core WGSL"
        );
    }
    assert!(!has_enable_f16_directive(sources::PROCEDURAL_TEX_WGSL));
    assert!(!has_enable_f16_directive(sources::common::BRDF_WGSL));
    assert!(!has_enable_f16_directive(sources::common::KULLA_CONTY_WGSL));
    assert!(!has_enable_f16_directive(
        sources::common::IMPORTANCE_SAMPLE_WGSL
    ));

    let gpu = shared_test_gpu();
    let (vp_w, vp_h) = if gpu.is_cpu_adapter {
        (64, 36)
    } else {
        (128, 72)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, vp_w, vp_h);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &[MaterialGpu::empty()]);
    let initial_allocs = presenter.total_texture_allocations();

    for (idx, scale) in [0.5f32, 1.0, 0.7, 0.5, 1.0].into_iter().enumerate() {
        presenter.set_frame_index(idx as u32);
        presenter.set_render_scale(&gpu.device, RenderScale::new(scale));
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    }

    assert_eq!(
        presenter.total_texture_allocations(),
        initial_allocs,
        "SSS + Kulla-Conty render graph must keep zero GPU texture reallocations across DRS transitions"
    );
}

fn leaf_layer(builder: &mut S64Builder, x0: u8, y0: u8, z: u8) -> S64 {
    build_chunk_s64(builder, |grid| {
        for y in y0..y0 + 20 {
            for x in x0..x0 + 20 {
                grid[LocalPos::new(x, y, z).to_index()] = 1;
            }
        }
    })
}

fn bundled_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(include_str!("../../assets/materials.toml"))
        .expect("parse bundled materials")
}

#[test]
fn matching_leaf_pigments_resolve_different_shapes_only_up_close() {
    fn relative_error<const N: usize>(before: &[[f32; N]], after: &[[f32; N]]) -> f32 {
        let mut delta = 0.0;
        let mut energy = 0.0;
        for (left, right) in before.iter().zip(after) {
            let l = luminance([left[0], left[1], left[2]]);
            let r = luminance([right[0], right[1], right[2]]);
            delta += (l - r).abs();
            energy += l;
        }
        delta / energy
    }
    let registry = bundled_materials();
    let palette = build_material_palette(&registry);
    let lookup = |name| palette[usize::from(registry.id_of(name).unwrap())];
    let broad = lookup("leaves");
    // Isolate the surface pattern. Real needles also have different
    // pigments, transmission and opacity, even at a distance.
    let mut needles = broad;
    needles.subsurface_color_pad[3] = lookup("frost_needles").subsurface_color_pad[3];
    let wall = leaf_layer(&mut S64Builder::new(), 6, 6, 14);
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut p = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &wall)
        .unwrap();
    p.flush_scene_arena(device, queue);
    p.set_temporal_upscaling_enabled(false);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.5, 0.5, std::f32::consts::FRAC_1_SQRT_2);
    let reference = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(1)
        .with_max_bounces(0);
    // Look at the same leaf cluster. A pixel spans 4.5 mm on its
    // front face at 25 cm, and more than a whole cluster at 7.25 m.
    for z in [15, 22] {
        p.set_camera_origin(17, 15, z);
        p.set_camera_offset(0.5, 0.5, 0.25);
        // Move the centre by ten full canopy periods to change the
        // dominant gravity axis without changing the leaf coordinates.
        // Keep the stellar flux fixed and isolate direct light from GI.
        let mut capture = |leaves, centre| {
            let mut atmosphere = cosmos_render::PlanetAtmosphereConfig::airless();
            atmosphere.planet_center_m = centre;
            p.set_atmosphere(atmosphere);
            p.upload_material_palette(device, queue, &[MaterialGpu::empty(), leaves]);
            p.reset_temporal_history();
            p.set_frame_index(1);
            let live = p.render_and_readback_di(device, queue).2;
            let traced = reference
                .render_presenter_scene(device, queue, &p, &config)
                .unwrap();
            (live, traced.pixels)
        };
        let a = capture(broad, [0, -5120, 0]);
        let b = capture(needles, [0, -5120, 0]);
        if z == 15 {
            let moved = capture(broad, [-5120, 0, 0]);
            for error in [
                relative_error(&a.0, &moved.0),
                relative_error(&a.1, &moved.1),
            ] {
                assert!(
                    error < 0.001,
                    "leaf pattern rotated across the tile: {error}"
                );
            }
        }
        for (path, error) in [
            ("live", relative_error(&a.0, &b.0)),
            ("reference", relative_error(&a.1, &b.1)),
        ] {
            if z == 15 {
                assert!(error > 0.01, "{path} lost the needle pattern: {error}");
            } else {
                assert!(error < 0.001, "{path} aliased unresolved needles: {error}");
            }
        }
    }
}

const fn porous_leaves() -> MaterialGpu {
    let mut leaves = translucent_material(
        [0.16, 0.42, 0.12],
        0.78,
        1.42,
        0.72,
        [0.42, 0.14, 0.55],
        0.65,
        [0.34, 0.74, 0.16],
    );
    leaves.subsurface_color_pad[3] = MATERIAL_FLAG_POROUS_FOLIAGE;
    leaves
}

fn assert_leaf_coverage(ww: u32, wh: u32, wall_hdr: &[[f32; 4]]) {
    let mut sky_pixels = 0u32;
    let mut leaf_pixels = 0u32;
    for y in (wh / 4)..((wh * 3) / 4) {
        for x in (ww / 4)..((ww * 3) / 4) {
            let px = wall_hdr[(y * ww + x) as usize];
            if px[3] < 0.5 {
                sky_pixels += 1;
            } else {
                leaf_pixels += 1;
            }
        }
    }
    let total = (sky_pixels + leaf_pixels).max(1) as f32;
    let sky_frac = (sky_pixels as f32) / total;
    assert!(
        sky_frac > 0.05 && sky_frac < 0.70,
        "1-voxel porous leaf wall must reveal open sky gaps while keeping lush leaf coverage (sky_frac={sky_frac:.3}, sky={sky_pixels}, leaf={leaf_pixels})"
    );
}

#[test]
fn detached_leaves_keep_their_gaps_and_lighting_in_motion() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut p = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    p.set_temporal_upscaling_enabled(false);
    p.upload_material_palette(device, queue, &[MaterialGpu::empty(), porous_leaves()]);
    p.set_camera_origin(16, 16, 22);
    p.set_camera_offset(0.5, 0.5, 0.5);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.0, 0.98, 0.2);
    p.set_wind_velocity([6.0, 0.0, 3.0]);
    p.set_time_s(1.35);
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let mut builder = S64Builder::new();
    p.upsert_chunk_s64(coord, &leaf_layer(&mut builder, 6, 6, 14))
        .unwrap();
    p.flush_scene_arena(device, queue);
    let reference = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(96, 64)
        .with_spp(2)
        .with_max_bounces(0);
    let capture = |p: &mut ComputePresenter| {
        p.reset_temporal_history();
        p.set_frame_index(1);
        let hdr = p.render_and_readback_hdr_shaded(device, queue).2;
        let ray = reference
            .render_presenter_scene(device, queue, p, &config)
            .unwrap();
        assert!(ray.all_finite());
        (hdr, ray.pixels)
    };
    let (fixed, fixed_ref) = capture(&mut p);
    assert_leaf_coverage(96, 64, &fixed);
    p.scene_arena_mut().clear();
    p.flush_scene_arena(device, queue);
    let pose = |dy| DynamicBodyTransform {
        terrain_origin: Some(WorldPos { x: 6, y: 6, z: 14 }),
        ..DynamicBodyTransform::from_translation([6.0, 6.0 + dy, 14.0])
    };
    p.upsert_dynamic_body_s64(
        1,
        pose(0.0),
        DYNAMIC_BODY_DEFAULT_FLAGS,
        [(coord, leaf_layer(&mut builder, 0, 0, 0))],
    )
    .unwrap();
    for (y, offset, dy) in [(16, 0.5, 0.0), (15, 0.125, -1.375)] {
        // Track the rigid motion with the eye. Wind phase, gaps and texture
        // must stay attached even across an integer camera origin change.
        p.set_camera_origin(16, y, 22);
        p.set_camera_offset(0.5, offset, 0.5);
        p.set_dynamic_body_transform(1, pose(dy)).unwrap();
        p.flush_dynamic_bodies(device, queue);
        let (hdr, ray) = capture(&mut p);
        let mismatch = fixed
            .iter()
            .zip(&hdr)
            .filter(|(a, b)| (a[3] < 0.5) != (b[3] < 0.5))
            .count();
        let mut error = 0.0;
        let mut energy = 0.0;
        for (a, b) in fixed.iter().zip(&hdr) {
            for c in 0..3 {
                error += (a[c] - b[c]).abs();
                energy += a[c];
            }
        }
        let different = fixed_ref
            .iter()
            .zip(&ray)
            .filter(|(a, b)| (luminance(**a) - luminance(**b)).abs() > 0.01)
            .count();
        assert!(
            mismatch < fixed.len() / 100,
            "leaf gaps changed in {mismatch} pixels at {dy} m"
        );
        assert!(
            error < energy * 0.05,
            "linear RGB error at {dy} m = {}",
            error / energy
        );
        assert!(
            different < fixed_ref.len() / 50,
            "reference changed in {different} pixels at {dy} m"
        );
    }
}

/// Verifies that porous foliage materials (`MATERIAL_FLAG_POROUS_FOLIAGE`):
/// 1. Reveal open sky/background through 3D sub-voxel gaps (not solid opaque bricks),
/// 2. Cast genuine dappled/attenuated shadows on the ground (darker than open sun,
///    lighter than a solid opaque stone roof), and
/// 3. Sway organically in atmospheric wind as `time_s` advances (moving both
///    foliage silhouettes and cast shadows) while staying still at zero wind.
#[test]
fn porous_foliage_transparency_dappled_shadows_and_wind_sway() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let leaves = porous_leaves();
    let stone = opaque_material([0.52, 0.52, 0.54], 0.92, 0.0, 0.0, 1.54);
    let palette = vec![MaterialGpu::empty(), leaves, stone];

    // 1. Overhead canopy shadow test: stone floor at y = 4, overhead roofs at y = 11:
    //    - x in 0..14: solid opaque stone roof (left ROI projects to x in [8.85, 12.50])
    //    - x in 14..18: porous foliage canopy (center ROI projects to x in [14.98, 17.02])
    //    - x in 18..32: open sunlit sky (right ROI projects to x in [19.50, 23.15])
    let floor_with_roof = |builder: &mut S64Builder, leaf| {
        build_chunk_s64(builder, |voxels| {
            for z in 0..32u8 {
                for x in 0..32u8 {
                    voxels[LocalPos::new(x, 4, z).to_index()] = 2;
                }
                for x in 0..14u8 {
                    voxels[LocalPos::new(x, 11, z).to_index()] = 2;
                }
                for x in 14..18u8 {
                    voxels[LocalPos::new(x, 11, z).to_index()] = leaf;
                }
            }
        })
    };

    let (vp_w, vp_h) = if gpu.is_cpu_adapter {
        (64, 36)
    } else {
        (128, 72)
    };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, vp_w, vp_h);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(
            ChunkCoord { x: 0, y: 0, z: 0 },
            &floor_with_roof(&mut builder, 1),
        )
        .expect("insert canopy shadow chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 9, 25);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.45);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.0, 0.98, 0.20);
    presenter.set_time_s(0.0);

    let (w, h, hdr_t0) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let stone_roof_shade =
        mean_rgb_region(&hdr_t0, w, w / 16, (w * 3) / 16, (h * 5) / 8, (h * 7) / 8);
    let canopy_shade = mean_rgb_region(
        &hdr_t0,
        w,
        (w * 7) / 16,
        (w * 9) / 16,
        (h * 5) / 8,
        (h * 7) / 8,
    );
    let open_sun = mean_rgb_region(
        &hdr_t0,
        w,
        (w * 13) / 16,
        (w * 15) / 16,
        (h * 5) / 8,
        (h * 7) / 8,
    );

    let stone_lum = luminance(stone_roof_shade);
    let canopy_lum = luminance(canopy_shade);
    let open_lum = luminance(open_sun);
    assert!(
        canopy_lum < open_lum * 0.85,
        "porous foliage canopy must cast a real shadow below open sunlight: canopy={canopy_lum}, open={open_lum}"
    );
    assert!(
        canopy_lum > stone_lum * 1.15,
        "porous foliage canopy must transmit dappled/filtered light brighter than a solid stone roof: canopy={canopy_lum}, stone_roof={stone_lum}"
    );

    // 2. Wind sway animation on both canopy silhouettes and ground shadows.
    presenter.set_wind_velocity([6.0, 0.0, 3.0]);
    presenter.set_time_s(1.35);
    let (_, _, hdr_wind) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let mut wind_diff = 0.0f32;
    for i in 0..hdr_t0.len() {
        wind_diff += (hdr_t0[i][0] - hdr_wind[i][0]).abs()
            + (hdr_t0[i][1] - hdr_wind[i][1]).abs()
            + (hdr_t0[i][2] - hdr_wind[i][2]).abs();
    }
    let avg_wind_diff = wind_diff / (hdr_t0.len() as f32);
    assert!(
        avg_wind_diff > 0.005,
        "advancing time with atmospheric wind must sway porous foliage and dappled shadows (avg_diff={avg_wind_diff})"
    );

    // Zero wind keeps foliage completely stationary.
    presenter.set_wind_velocity([0.0, 0.0, 0.0]);
    presenter.set_time_s(0.0);
    let (_, _, hdr_still_a) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    presenter.set_time_s(1.35);
    let (_, _, hdr_still_b) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let mut still_diff = 0.0f32;
    for i in 0..hdr_still_a.len() {
        still_diff += (hdr_still_a[i][0] - hdr_still_b[i][0]).abs()
            + (hdr_still_a[i][1] - hdr_still_b[i][1]).abs()
            + (hdr_still_a[i][2] - hdr_still_b[i][2]).abs();
    }
    assert!(
        still_diff / (hdr_still_a.len() as f32) < 0.02,
        "zero-wind foliage must remain steady across time (avg_diff={})",
        still_diff / (hdr_still_a.len() as f32)
    );

    // Release the same canopy. Its shadow must still be porous, even
    // though the rays now walk the body's S64 rather than the floor's.
    let floor = floor_with_roof(&mut builder, 0);
    let canopy = build_chunk_s64(&mut builder, |grid| {
        for z in 0..32 {
            for x in 0..4 {
                grid[LocalPos::new(x, 0, z).to_index()] = 1;
            }
        }
    });
    let source = WorldPos { x: 14, y: 11, z: 0 };
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    presenter.upsert_chunk_s64(coord, &floor).unwrap();
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter
        .upsert_dynamic_body_s64(
            1,
            DynamicBodyTransform {
                terrain_origin: Some(source),
                ..DynamicBodyTransform::from_translation([14.0, 11.0, 0.0])
            },
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(coord, canopy)],
        )
        .unwrap();
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    presenter.set_time_s(0.0);
    presenter.reset_temporal_history();
    let (_, _, moving) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let detached = mean_rgb_region(
        &moving,
        w,
        (w * 7) / 16,
        (w * 9) / 16,
        (h * 5) / 8,
        (h * 7) / 8,
    );
    for (value, fixed) in detached.into_iter().zip(canopy_shade) {
        assert!(
            (value - fixed).abs() < 0.1 * fixed,
            "shadow changed on detachment, {detached:?} vs {canopy_shade:?}"
        );
    }
    assert!(presenter.remove_dynamic_body(1));
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    // 3. Direct see-through porosity test: a 1-voxel-thick leaf wall reveals both
    //    green leaf clusters and open sky pixels (zero alpha in shaded HDR buffer).
    let wall_chunk = leaf_layer(&mut builder, 6, 6, 14);
    presenter.scene_arena_mut().clear();
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &wall_chunk)
        .expect("insert leaf wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 22);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_time_s(0.0);

    let (ww, wh, wall_hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    assert_leaf_coverage(ww, wh, &wall_hdr);

    // Compare identical ray seeds with and without motion. Both renders must
    // sample the presenter's wind field, including its simulation time.
    let reference = ReferenceRenderer::new(&gpu.device);
    let config = ReferenceConfig::default()
        .with_resolution(ww, wh)
        .with_spp(2)
        .with_max_bounces(0);
    let snapshot = |p: &ComputePresenter| {
        reference
            .render_presenter_scene(&gpu.device, &gpu.queue, p, &config)
            .expect("complete reference frame")
    };
    let still = snapshot(&presenter);
    presenter.set_time_s(1.35);
    let calm = snapshot(&presenter);
    presenter.set_wind_velocity([6.0, 0.0, 3.0]);
    let wind = snapshot(&presenter);
    let changed = |b: &cosmos_render::LinearHdrImage| {
        still
            .pixels
            .iter()
            .zip(&b.pixels)
            .filter(|(a, b)| (luminance(**a) - luminance(**b)).abs() > 0.01)
            .count()
    };
    assert_eq!(
        changed(&calm),
        0,
        "calm leaf wall moved in the reference image"
    );
    assert!(
        changed(&wind) > still.pixels.len() / 50,
        "reference did not track leaf motion"
    );
}

#[test]
fn wind_moves_blades_above_turf_but_never_above_bare_ground() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut grass = opaque_material([0.135, 0.215, 0.071], 0.92, 0.0, 0.0, 1.45);
    grass.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
    let dirt = opaque_material([0.34, 0.23, 0.14], 0.98, 0.0, 0.0, 1.48);
    let mut presenter = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 192, 128);
    presenter.upload_material_palette(device, queue, &[MaterialGpu::empty(), grass, dirt]);
    let floor = build_chunk_s64(&mut S64Builder::new(), |voxels| {
        for x in 8..24 {
            for z in 9..14 {
                voxels[LocalPos::new(x, 7, z).to_index()] = if x < 16 { 1 } else { 2 };
            }
        }
    });
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &floor)
        .unwrap();
    presenter.flush_scene_arena(device, queue);
    // Look horizontally across the top of a 4 m S64 node. Every ray in
    // the upper half passes strictly above the solid terrain.
    presenter.set_camera_origin(16, 8, 15);
    presenter.set_camera_offset(0.0, 0.04, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.2, 0.85, 0.48);
    presenter.set_wind_velocity([0.0; 3]);
    presenter.set_time_s(1.0);
    presenter.set_delta_time_s(0.05);
    let (w, h, image) = presenter.render_and_readback_hdr_shaded(device, queue);
    let mut covered = 0;
    for y in 0..h / 2 {
        for x in 0..w {
            if image[(y * w + x) as usize][3] > 0.5 {
                assert!(x < w / 2, "blade rooted over bare ground at {x}, {y}");
                covered += 1;
            }
        }
    }
    assert!(
        covered > w / 2,
        "missing above-ground blade silhouettes: {covered}"
    );
    presenter.set_frame_index(1);
    let (_, _, still) = presenter.render_and_readback_motion(device, queue);
    presenter.set_wind_velocity([6.0, 0.0, 3.0]);
    presenter.set_frame_index(2);
    presenter.set_time_s(1.05);
    let (_, _, windy) = presenter.render_and_readback_motion(device, queue);
    let motion_count = |frame: &[[f32; 2]]| {
        frame[..(w * h / 2) as usize]
            .iter()
            .filter(|v| v[0].abs() > 1e-5)
            .count()
    };
    assert_eq!(motion_count(&still), 0);
    assert!(motion_count(&windy) > 10, "no motion at grass tips");
}

#[test]
fn turf_and_reference_follow_the_climate_cube_without_tinting_soil() {
    use cosmos_render::{PlanetSurfaceMap, PlanetSurfaceSample};
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut grass = opaque_material([0.135, 0.215, 0.071], 0.92, 0.0, 0.0, 1.45);
    grass.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
    let mut earth = opaque_material([0.34, 0.23, 0.14], 0.97, 0.0, 0.0, 1.48);
    earth.subsurface_color_pad[3] = MATERIAL_FLAG_GRANULAR_SOIL;
    let mut p = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    p.set_temporal_upscaling_enabled(false);
    p.upload_material_palette(device, queue, &[MaterialGpu::empty(), grass, earth]);
    let patch = build_chunk_s64(&mut S64Builder::new(), |cells| {
        for y in 8..24 {
            for x in 8..24 {
                cells[LocalPos::new(x, y, 14).to_index()] = if x < 16 { 1 } else { 2 };
            }
        }
    });
    p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &patch)
        .unwrap();
    p.flush_scene_arena(device, queue);
    p.set_camera_origin(16, 16, 18);
    p.set_camera_offset(0.0, 0.0, 0.5);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.0, 0.0, 1.0);
    let mut world = p.atmosphere_config();
    world.planet_radius_m = 5000.0;
    world.planet_center_m = [16, 16, -4985];
    p.set_atmosphere(world);
    let reference = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(4)
        .with_max_bounces(2);
    let sample = |p: &mut ComputePresenter| {
        p.reset_temporal_history();
        let (w, _, live) = p.render_and_readback_hdr_shaded(device, queue);
        let traced = reference
            .render_presenter_scene(device, queue, p, &config)
            .unwrap();
        assert!(traced.all_finite());
        [(6, 26), (38, 58)].map(|(x0, x1)| {
            [
                mean_rgb_region(&live, w, x0, x1, 12, 52),
                mean_rgb_region(&traced.pixels, w, x0, x1, 12, 52),
            ]
        })
    };
    let [wet, dry] = [0.0, 1.0].map(|cured| {
        let globe = PlanetSurfaceMap::from_sampler(|[_, _, z]| PlanetSurfaceSample {
            albedo: [0.34, 0.23, 0.14],
            elevation_m: 0.0,
            // The visible patch is near +Z. Give the opposite pole the
            // opposite climate so a world-Y lookup cannot pass.
            senescence: if z > 0.5 { cured } else { 1.0 - cured },
        });
        p.upload_planet_surface(queue, &globe);
        sample(&mut p)
    });
    // The replacement planet has no surface map yet.
    world.planet_center_m[2] -= 1;
    p.set_atmosphere(world);
    let fresh = sample(&mut p);
    let ratio = |c: [f32; 3]| c[0] / c[1];
    for i in 0..2 {
        let green = ratio(wet[0][i]);
        let straw = ratio(dry[0][i]);
        assert!(green < 0.9 && straw > 1.1, "green {green} straw {straw}");
        let soil_shift = ratio(wet[1][i]) - ratio(dry[1][i]);
        assert!(soil_shift.abs() < 0.05, "soil shift {soil_shift}");
        assert!((ratio(fresh[0][i]) - green).abs() < 0.05);
    }
}

#[test]
fn blades_above_the_ground_sample_the_climate_of_their_roots() {
    use cosmos_render::{PlanetAtmosphereConfig, PlanetSurfaceMap, PlanetSurfaceSample};

    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut grass = opaque_material([0.12, 0.24, 0.06], 0.92, 0.0, 1.0, 1.45);
    grass.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
    let mut p = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    p.set_temporal_upscaling_enabled(false);
    p.upload_material_palette(device, queue, &[MaterialGpu::empty(), grass]);
    let row = build_chunk_s64(&mut S64Builder::new(), |cells| {
        for x in 13..19 {
            cells[LocalPos::new(x, 7, 13).to_index()] = 1;
        }
    });
    p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &row)
        .unwrap();
    p.flush_scene_arena(device, queue);
    // The horizontal view is four centimetres above the turf. Only
    // protruding blades can contribute above the centre line.
    p.set_camera_origin(16, 8, 15);
    p.set_camera_offset(0.0, 0.04, 0.0);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.0, 1.0, 0.0);
    p.set_atmosphere(PlanetAtmosphereConfig {
        planet_center_m: [16, -1, 8],
        planet_radius_m: 8.0,
        ..PlanetAtmosphereConfig::airless()
    });
    let reference = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(96, 64)
        .with_spp(4)
        .with_max_bounces(1);
    // The roots have z/y = 5/8, while the cell above has z/y = 5/9.
    let boundary = f64::midpoint(5.0 / 8.0, 5.0 / 9.0);
    let [wet, split, dry] = [0.0, boundary, 1.0].map(|cut| {
        let map = PlanetSurfaceMap::from_sampler(|[_, y, z]| PlanetSurfaceSample {
            albedo: [0.14; 3],
            elevation_m: 0.0,
            senescence: f32::from(z < y * cut),
        });
        p.upload_planet_surface(queue, &map);
        p.reset_temporal_history();
        let (w, _, live) = p.render_and_readback_hdr_shaded(device, queue);
        let traced = reference
            .render_presenter_scene(device, queue, &p, &config)
            .unwrap();
        [
            mean_rgb_region(&live, w, 16, 80, 28, 32),
            mean_rgb_region(&traced.pixels, w, 16, 80, 28, 32),
        ]
    });
    for i in 0..2 {
        let contrast = dry[i][0] - wet[i][0];
        assert!(contrast > 0.01, "wet {wet:?}, dry {dry:?}");
        assert!(
            (split[i][0] - wet[i][0]).abs() < 0.05 * contrast,
            "wet {wet:?}, boundary {split:?}, dry {dry:?}"
        );
    }
}

#[test]
fn grass_grows_only_on_the_outward_face_across_both_z_poles() {
    let gpu = shared_test_gpu();
    // Unit emission isolates albedo even on the unlit underside.
    let mut grass = opaque_material([0.18, 0.42, 0.14], 0.92, 0.0, 1.0, 1.45);
    grass.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
    let chunk = build_chunk_s64(&mut S64Builder::new(), |voxels| {
        for y in 8..24 {
            for x in 8..24 {
                voxels[LocalPos::new(x, y, 14).to_index()] = 1;
            }
        }
    });
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &[MaterialGpu::empty(), grass]);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .unwrap();
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 17);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.0, 1.0);

    for outward in [true, false] {
        let mut atmosphere = presenter.atmosphere_config();
        atmosphere.planet_center_m = [16, 16, if outward { -5000 } else { 5000 }];
        presenter.set_atmosphere(atmosphere);
        let (w, h, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
        let [r, g, _] = mean_rgb_region(&hdr, w, w / 4, 3 * w / 4, h / 4, 3 * h / 4);
        if outward {
            assert!(g > r * 1.2, "outer turf missing: {r}, {g}");
        } else {
            assert!(
                r > g * 1.15,
                "underside must expose roots and loam: {r}, {g}"
            );
        }
    }
}

#[test]
fn bark_wraps_around_a_bend_until_the_branch_is_cut() {
    let gpu = shared_test_gpu();
    let mut wood = opaque_material([0.42, 0.27, 0.14], 0.92, 0.0, 0.0, 1.45);
    wood.subsurface_color_pad[3] = MATERIAL_FLAG_WOOD_BARK;
    let mut builder = S64Builder::new();
    let mut p = ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    p.upload_material_palette(&gpu.device, &gpu.queue, &[MaterialGpu::empty(), wood]);
    p.set_temporal_upscaling_enabled(false);
    p.set_camera_origin(16, 16, 14);
    p.set_camera_offset(0.5, 0.5, 0.0);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    // Looking into the end of an upright trunk at the positive Z pole.
    let mut atmo = p.atmosphere_config();
    atmo.planet_center_m = [16, 16, -5000];
    p.set_atmosphere(atmo);
    p.set_sun_direction(0.0, 0.24, 1.0);

    let [straight, bent, cut] = [(false, true), (true, true), (true, false)].map(|(root, limb)| {
        let tree = build_chunk_s64(&mut builder, |cells| {
            cells[LocalPos::new(16, 16, 12).to_index()] = 1;
            if root {
                cells[LocalPos::new(16, 16, 11).to_index()] = 1;
            }
            if limb {
                cells[LocalPos::new(17, 16, 12).to_index()] = 1;
            }
        });
        p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &tree)
            .expect("branch");
        p.flush_scene_arena(&gpu.device, &gpu.queue);
        p.reset_temporal_history();
        let (_, _, image) = p.render_and_readback_di(&gpu.device, &gpu.queue);
        image
    });
    drop(gpu);
    let difference = |other: &[[f32; 4]]| {
        let mut sum = 0.0;
        for y in 12..52 {
            for x in 12..52 {
                let i = y * 64 + x;
                sum += (bent[i][0] - other[i][0]).abs();
            }
        }
        sum / (40.0 * 40.0)
    };
    let bark = difference(&straight);
    let rings = difference(&cut);
    assert!(
        rings > 0.01 && bark < rings * 0.25,
        "bark {bark}, cut {rings}"
    );
}

/// Verifies that woody trunk materials (`MATERIAL_FLAG_WOOD_BARK`) render
/// anisotropic vertically furrowed bark texture (stronger horizontal luminance
/// variation across bark fissures than vertical variation along the trunk).
#[test]
fn wood_bark_renders_anisotropic_vertical_furrows() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let mut wood = opaque_material([0.42, 0.27, 0.14], 0.92, 0.0, 0.0, 1.45);
    wood.subsurface_color_pad[3] = MATERIAL_FLAG_WOOD_BARK;
    let palette = vec![MaterialGpu::empty(), wood];

    let trunk_chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 6..26u8 {
            for x in 12..20u8 {
                voxels[LocalPos::new(x, y, 12).to_index()] = 1;
            }
        }
    });

    let dim = if gpu.is_cpu_adapter { 64 } else { 128 };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, dim, dim);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    let branch = build_chunk_s64(&mut builder, |voxels| {
        for x in 12..20u8 {
            voxels[LocalPos::new(x, 16, 12).to_index()] = 1;
        }
    });
    presenter.set_camera_origin(16, 16, 15);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    // A branch runs horizontally even when the planet's vertical does not.
    for (chunk, sideways, horizontal) in [
        (&trunk_chunk, false, false),
        (&branch, false, true),
        (&trunk_chunk, true, true),
    ] {
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, chunk)
            .expect("insert wood");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        if sideways {
            let mut atmosphere = presenter.atmosphere_config();
            atmosphere.planet_center_m = [-5000, 16, 12];
            presenter.set_atmosphere(atmosphere);
        }
        if horizontal {
            presenter.set_sun_direction(0.35, 0.75, 0.56);
        } else {
            presenter.set_sun_direction(0.75, 0.35, 0.56);
        }

        let (w, h, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
        let x0 = (w * 3) / 8;
        let x1 = (w * 5) / 8;
        let y0 = (h * 3) / 8;
        let y1 = (h * 5) / 8;

        let mut horiz_grad_sum = 0.0f32;
        let mut vert_grad_sum = 0.0f32;
        let mut count = 0u32;
        for y in y0..(y1 - 1) {
            for x in x0..(x1 - 1) {
                let c = hdr[(y * w + x) as usize];
                let right = hdr[(y * w + x + 1) as usize];
                let down = hdr[((y + 1) * w + x) as usize];
                let l_center = luminance([c[0], c[1], c[2]]);
                let l_right = luminance([right[0], right[1], right[2]]);
                let l_down = luminance([down[0], down[1], down[2]]);
                horiz_grad_sum += (l_right - l_center).abs();
                vert_grad_sum += (l_down - l_center).abs();
                count += 1;
            }
        }
        let mean_horiz = horiz_grad_sum / (count.max(1) as f32);
        let mean_vert = vert_grad_sum / (count.max(1) as f32);
        let (across, along) = if horizontal {
            (mean_vert, mean_horiz)
        } else {
            (mean_horiz, mean_vert)
        };
        assert!(
            across > 0.008 && across > along * 1.35,
            "furrows should follow the growth axis: sideways={sideways}, horizontal={horizontal}, across={across}, along={along}"
        );
    }
}

/// Depth-occluded 3D voxel selection outline in `composite.wgsl` must draw only
/// a thin perimeter hairline on visible outer faces of the targeted block:
/// - the interior of the targeted face stays pixel-identical (never obscuring
///   surface textures like wood growth rings),
/// - buried/back edges never bleed onto neighbouring blocks or across the face,
/// - visible perimeter edges of the targeted block show a clean subtle outline.
#[test]
fn selection_outline_is_depth_occluded_and_preserves_face_interior() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();
    let mut wood = opaque_material([0.42, 0.28, 0.16], 0.84, 0.0, 0.0, 1.50);
    wood.subsurface_color_pad[3] = MATERIAL_FLAG_WOOD_BARK;
    let grass = opaque_material([0.24, 0.44, 0.18], 0.88, 0.0, 0.0, 1.50);
    let palette = vec![MaterialGpu::empty(), wood, grass];

    // Flush ground floor at y = 4 with a wood block embedded at (16, 4, 16).
    let floor_chunk = build_chunk_s64(&mut builder, |voxels| {
        for z in 10..23u8 {
            for x in 10..23u8 {
                let mat = if x == 16 && z == 16 { 1 } else { 2 };
                voxels[LocalPos::new(x, 4, z).to_index()] = mat;
            }
        }
    });

    let dim = if gpu.is_cpu_adapter { 96 } else { 192 };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, dim, dim);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &floor_chunk)
        .expect("insert selection test floor");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    // Look nearly straight down onto the embedded wood block top face (y = 5.0).
    presenter.set_camera_origin(16, 7, 16);
    presenter.set_camera_offset(0.5, 0.2, 0.5);
    presenter.set_camera_angles(0.0, -1.52);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.35, 0.88, 0.32);

    presenter.set_target_voxel(None);
    presenter.reset_temporal_history();
    presenter.set_frame_index(0);
    presenter.reset_exposure_state(&gpu.queue, 1.0);
    let base = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);

    presenter.set_target_voxel(Some([16, 4, 16]));
    presenter.reset_temporal_history();
    presenter.set_frame_index(0);
    presenter.reset_exposure_state(&gpu.queue, 1.0);
    let selected = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);

    let w = base.width as usize;
    let h = base.height as usize;
    let pixel_diff = |x: usize, y: usize| -> u8 {
        let i = (y * w + x) * 3;
        base.rgb[i]
            .abs_diff(selected.rgb[i])
            .max(base.rgb[i + 1].abs_diff(selected.rgb[i + 1]))
            .max(base.rgb[i + 2].abs_diff(selected.rgb[i + 2]))
    };

    // 1. Center interior of the wood block top face (growth rings) must be 100% untouched.
    let mut center_max_diff = 0u8;
    for y in (h * 7 / 16)..(h * 9 / 16) {
        for x in (w * 7 / 16)..(w * 9 / 16) {
            center_max_diff = center_max_diff.max(pixel_diff(x, y));
        }
    }
    assert_eq!(
        center_max_diff, 0,
        "selection outline must not obscure or draw across the targeted face interior"
    );

    // 2. Outer neighbouring grass blocks (frame corners) must be 100% untouched.
    let mut outer_max_diff = 0u8;
    for y in 0..(h / 8) {
        for x in 0..(w / 8) {
            outer_max_diff = outer_max_diff.max(pixel_diff(x, y));
        }
    }
    assert_eq!(
        outer_max_diff, 0,
        "selection outline must not bleed onto adjacent blocks"
    );

    // 3. The visible perimeter edges of the targeted block must be highlighted cleanly,
    //    affecting only a thin ring (between 0.5% and 8% of total pixels).
    let mut changed_pixels = 0usize;
    for y in 0..h {
        for x in 0..w {
            if pixel_diff(x, y) >= 8 {
                changed_pixels += 1;
            }
        }
    }
    let changed_frac = (changed_pixels as f32) / ((w * h) as f32);
    assert!(
        changed_frac > 0.005 && changed_frac < 0.08,
        "selection outline must form a thin visible perimeter hairline (changed_frac={changed_frac:.4}, changed={changed_pixels})"
    );
}

/// Verifies that upgraded granular soil (`MATERIAL_FLAG_GRANULAR_SOIL`) and
/// grass turf (`MATERIAL_FLAG_GRASS_TURF`) render crisp high-frequency clod and
/// pebble micro-detail as well as a sharp overhanging green-to-loam side skirt
/// instead of a smooth low-resolution gradient.
#[test]
fn photoreal_dirt_and_grass_exhibit_crisp_micro_detail_and_sharp_turf_skirt() {
    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    let mut dirt = opaque_material([0.34, 0.23, 0.14], 0.98, 0.0, 0.0, 1.48);
    dirt.subsurface_color_pad[3] = MATERIAL_FLAG_GRANULAR_SOIL;
    let mut grass = opaque_material([0.18, 0.42, 0.14], 0.92, 0.0, 0.0, 1.45);
    grass.subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
    let palette = vec![MaterialGpu::empty(), dirt, grass];

    // Left half of wall: dirt (1); right half: grass (2) at y=16 (showing side skirt).
    let chunk = build_chunk_s64(&mut builder, |voxels| {
        for y in 12..17u8 {
            for x in 10..22u8 {
                let mat = if x < 16 {
                    1
                } else if y == 16 {
                    2
                } else {
                    1
                };
                voxels[LocalPos::new(x, y, 12).to_index()] = mat;
            }
        }
    });

    let dim = if gpu.is_cpu_adapter { 96 } else { 192 };
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, dim, dim);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .expect("insert dirt/grass chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(15, 16, 14);
    presenter.set_camera_offset(0.95, 0.5, 0.35);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.65, 0.52, 0.55);

    let (w, h, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    // 1. Sample dirt face interior (left-of-centre voxel at x=15, y=16):
    //    must show crisp sub-voxel clod/grit contrast (not a flat smooth gradient).
    let mut dirt_lum = Vec::new();
    for y in (h * 6 / 16)..(h * 11 / 16) {
        for x in (w * 3 / 16)..(w * 7 / 16) {
            let px = hdr[(y * w + x) as usize];
            dirt_lum.push(luminance([px[0], px[1], px[2]]));
        }
    }
    let dirt_mean = dirt_lum.iter().sum::<f32>() / dirt_lum.len() as f32;
    let dirt_var = dirt_lum
        .iter()
        .map(|v| (v - dirt_mean) * (v - dirt_mean))
        .sum::<f32>()
        / dirt_lum.len() as f32;
    let dirt_rel = dirt_var.sqrt() / dirt_mean.max(1e-4);
    assert!(
        dirt_rel > 0.08,
        "dirt procedural texture must exhibit crisp sub-voxel clod and grit contrast (mean={dirt_mean:.4}, rel={dirt_rel:.4})"
    );

    // 2. Sample grass side face (right-of-centre voxel at x=16, y=16):
    //    upper overhang band must be green-dominant (g > r), lower soil band brown-dominant (r > g).
    let gx0 = w * 9 / 16;
    let gx1 = w * 13 / 16;
    let mut top_r = 0.0f32;
    let mut top_g = 0.0f32;
    let mut bot_r = 0.0f32;
    let mut bot_g = 0.0f32;
    let mut top_n = 0u32;
    let mut bot_n = 0u32;
    // Scan the top non-sky pixels of the grass column for the overhanging turf skirt.
    for x in gx0..gx1 {
        if let Some(top_y) = (0..h).find(|&y| {
            let px = hdr[(y * w + x) as usize];
            px[0] + px[1] + px[2] > 1e-3
        }) {
            for dy in 1..6u32 {
                let y = (top_y + dy).min(h - 1);
                let px = hdr[(y * w + x) as usize];
                top_r += px[0];
                top_g += px[1];
                top_n += 1;
            }
            for dy in 24..44u32 {
                let y = (top_y + dy).min(h - 1);
                let px = hdr[(y * w + x) as usize];
                bot_r += px[0];
                bot_g += px[1];
                bot_n += 1;
            }
        }
    }
    assert!(
        top_g / (top_n.max(1) as f32) > top_r / (top_n.max(1) as f32) * 1.15,
        "grass side face top overhang must be distinctly green (r={}, g={})",
        top_r / (top_n.max(1) as f32),
        top_g / (top_n.max(1) as f32)
    );
    assert!(
        bot_r / (bot_n.max(1) as f32) > bot_g / (bot_n.max(1) as f32) * 1.15,
        "grass side face lower soil must be warm earthy brown (r={}, g={})",
        bot_r / (bot_n.max(1) as f32),
        bot_g / (bot_n.max(1) as f32)
    );
}

#[test]
fn panel_bevels_face_the_recess_in_direct_light_and_the_reference() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut plate = opaque_material([0.56, 0.57, 0.58], 0.35, 1.0, 0.0, 2.5);
    plate.subsurface_color_pad[3] = cosmos_render::MATERIAL_FLAG_ENGINEERED_METAL;
    let chunk = build_chunk_s64(&mut S64Builder::new(), |voxels| {
        for x in [15, 16] {
            voxels[LocalPos::new(x, 16, 12).to_index()] = 1;
        }
    });
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 96, 96);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(d, q, &[MaterialGpu::empty(), plate]);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .unwrap();
    presenter.flush_scene_arena(d, q);
    presenter.set_camera_origin(16, 16, 13);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(60.0);
    let tracer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(96, 96)
        .with_spp(8)
        .with_max_bounces(1);
    for side in [-1.0_f32, 1.0] {
        // At half a metre, one pixel spans 6 mm. Sample the middle
        // of the two 20 mm bevels under light at twice the slope angle.
        presenter.set_sun_direction(side * 0.54, 0.1, 0.84);
        presenter.reset_temporal_history();
        let (w, _, live) = presenter.render_and_readback_di(d, q);
        let reference = tracer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        for (name, l, r) in [
            (
                "direct",
                mean_rgb_region(&live, w, 44, 47, 40, 56),
                mean_rgb_region(&live, w, 49, 52, 40, 56),
            ),
            (
                "reference",
                mean_rgb_region(&reference.pixels, w, 44, 47, 40, 56),
                mean_rgb_region(&reference.pixels, w, 49, 52, 40, 56),
            ),
        ] {
            let (lit, back) = if side > 0.0 { (l, r) } else { (r, l) };
            assert!(
                luminance(lit) > 2.0 * luminance(back),
                "{name} light from {side}: left {l:?}, right {r:?}"
            );
        }
    }
}

/// Renders a high-resolution visual showcase of every major solid material in
/// `assets/materials.toml` when `COSMOS_TEXTURE_GALLERY_DIR` is set.
#[test]
#[ignore = "manual visual gallery render"]
fn dump_all_block_textures_gallery() {
    let out_dir =
        std::env::var("COSMOS_TEXTURE_GALLERY_DIR").expect("set COSMOS_TEXTURE_GALLERY_DIR");
    std::fs::create_dir_all(&out_dir).expect("create gallery output dir");

    let registry = bundled_materials();
    let palette = build_material_palette(&registry);
    let mat = |name: &str| registry.id_of(name).expect("material exists");

    let gpu = shared_test_gpu();
    let mut builder = S64Builder::new();

    // 1. Natural terrain terrace close-up (grass + dirt + stone + gravel + sand + wood + leaves).
    let terrain_chunk = build_chunk_s64(&mut builder, |voxels| {
        for z in 4..26u8 {
            for x in 4..26u8 {
                for y in 4..8u8 {
                    let m = if y == 7 {
                        if x < 12 {
                            mat("grass")
                        } else if x < 16 {
                            mat("dirt")
                        } else if x < 20 {
                            mat("gravel")
                        } else {
                            mat("sand")
                        }
                    } else if y == 6 {
                        mat("dirt")
                    } else {
                        mat("stone")
                    };
                    voxels[LocalPos::new(x, y, z).to_index()] = m;
                }
            }
        }
        // Raised grass-on-dirt terrace ledge to inspect side overhang up close.
        for z in 11..17u8 {
            for x in 10..16u8 {
                voxels[LocalPos::new(x, 8, z).to_index()] = mat("dirt");
                voxels[LocalPos::new(x, 9, z).to_index()] = mat("grass");
            }
        }
        // Tree trunk + leaves canopy on the terrace.
        for y in 10..15u8 {
            voxels[LocalPos::new(14, y, 13).to_index()] = mat("wood");
        }
        for dy in 13..16u8 {
            for dz in 12..15u8 {
                for dx in 13..16u8 {
                    if !(dx == 14 && dz == 13 && dy < 15) {
                        voxels[LocalPos::new(dx, dy, dz).to_index()] = mat("leaves");
                    }
                }
            }
        }
        // Outcrop of all showcase materials on an unobstructed front row at z=4.
        let showcase = [
            "grass",
            "dirt",
            "gravel",
            "sand",
            "stone",
            "iron_ore",
            "copper_ore",
            "coal",
            "furnace",
            "iron",
            "copper",
            "ice",
            "snow",
            "lava",
        ];
        for (i, name) in showcase.iter().enumerate() {
            let x = 6 + (i as u8);
            voxels[LocalPos::new(x, 8, 4).to_index()] = mat(name);
            voxels[LocalPos::new(x, 9, 4).to_index()] = mat(name);
        }
    });

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, 1280, 720);
    presenter.set_quality(QualityTier::HIGH);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &terrain_chunk)
        .expect("insert gallery chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_sun_direction(0.58, 0.62, 0.52);

    // Shot 1: Close-up grass overhang, dirt clods, grass top blades, wood trunk, leaves.
    presenter.set_camera_origin(13, 10, 19);
    presenter.set_camera_offset(0.4, 0.55, 0.6);
    presenter.set_camera_angles(-0.18, -0.32);
    presenter.set_camera_fov_degrees(62.0);
    presenter.reset_temporal_history();
    presenter.reset_exposure_state(&gpu.queue, 1.0);
    let shot1 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let png1 = encode_rgb8_png(shot1.width, shot1.height, &shot1.rgb);
    std::fs::write(format!("{out_dir}/gallery_terrain_closeup.png"), png1).expect("write shot 1");

    // The entire fourteen-metre row fits between the terrace and the frustum edges.
    presenter.set_camera_origin(13, 9, 10);
    presenter.set_camera_offset(0.0, 0.8, 0.8);
    presenter.set_camera_angles(0.0, -0.14);
    presenter.set_camera_fov_degrees(78.0);
    presenter.reset_temporal_history();
    presenter.reset_exposure_state(&gpu.queue, 1.0);
    let shot2 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let png2 = encode_rgb8_png(shot2.width, shot2.height, &shot2.rgb);
    std::fs::write(format!("{out_dir}/gallery_all_materials.png"), png2).expect("write shot 2");
}
