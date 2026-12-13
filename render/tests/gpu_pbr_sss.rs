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

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::material::OpticalProps;
use cosmos_render::shader::{resolved_source_for, sources};
use cosmos_render::{
    ComputePresenter, ComputeShaderKind, KULLA_CONTY_LUT_SIZE, KullaContyLut, KullaContyLutData,
    MaterialGpu, QualityTier, RenderScale, S64Builder, request_device_with_optional_features,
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
}

fn create_test_gpu() -> TestGpu {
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
    let (device, queue) = block_on(request_device_with_optional_features(
        &adapter,
        "cosmos #30 test gpu",
    ))
    .expect("request_device_with_optional_features must succeed");
    TestGpu { device, queue }
}

fn opaque_material(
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

fn translucent_material(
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

fn mean_rgb_region(
    pixels: &[[f32; 4]],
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
        sign | (norm_exp << 23) | (norm_frac_shift(frac))
    };
    f32::from_bits(f32_bits)
}

const fn norm_frac_shift(frac: u32) -> u32 {
    frac << 13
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
    let mapped = Arc::new(std::sync::Mutex::new(None));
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
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();

    // Palette:
    // 1: polished chrome metal (metallic = 1.0, roughness = 0.04)
    // 2: matte stone dielectric (metallic = 0.0, roughness = 0.92 -> MUST skip reflection!)
    // 3: bright cyan-gold emissive beacon (visible only via 2nd bounce off facing mirror)
    // 4: dark matte absorber (wall behind camera where bounce 1 lands on Standard if not mirror)
    let palette = vec![
        MaterialGpu::empty(),
        opaque_material([0.96, 0.96, 0.96], 0.04, 1.0, 0.0, 2.5),
        opaque_material([0.50, 0.50, 0.50], 0.92, 0.0, 0.0, 1.4),
        opaque_material([0.20, 0.95, 1.00], 0.50, 0.0, 8.0, 1.5),
        opaque_material([0.05, 0.05, 0.05], 0.95, 0.0, 0.0, 1.4),
    ];

    // Build chunk (0, 0, 0) as a double-mirror corridor:
    // - Camera at (16.5, 16.5, 16.5) looking straight along -Z (yaw = 0, pitch = 0).
    // - Front wall at z = 10: left half (x < 16) is matte stone (id 2), right half (x >= 16)
    //   is polished chrome mirror (id 1).
    // - Back mirror wall behind camera at z = 22: polished chrome mirror (id 1) spanning
    //   all x, y so bounce-1 rays from the front mirror reflect straight back to z = 22!
    // - Emissive cyan beacon at z = 10 above/around the front wall? Wait: bounce 2 from
    //   the back mirror at z = 22 reflects forward back toward -Z! Put the emissive beacon
    //   at z = 11 for x in 10..15 or place a mirror-to-mirror-to-beacon geometry:
    //   Angle camera slightly (yaw = 0.25 rad) looking at the front mirror (z = 10):
    //   - Primary ray goes along (+sin(0.25), 0, -cos(0.25)) -> hits front mirror z = 10 at x ≈ 18.
    //   - Bounce 1 reflects along (+sin(0.25), 0, +cos(0.25)) -> hits back mirror z = 22 at x ≈ 21!
    //   - Bounce 2 reflects along (+sin(0.25), 0, -cos(0.25)) -> hits front-right emissive beacon
    //     at z = 10, x >= 22!
    //   That way:
    //   - On Standard (1 bounce): front mirror sees back mirror (metallic=1 -> zero diffuse -> dark!).
    //   - On High (2 bounces): front mirror -> back mirror -> glowing cyan beacon (bright!).
    let mut voxels = [0u16; CHUNK_VOLUME];
    for y in 4..28u8 {
        for x in 2..30u8 {
            // Front wall at z = 10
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
    let chunk = builder.build_for_chunk_material(&voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 72);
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
    presenter.set_quality(QualityTier::STANDARD, &gpu.queue);
    presenter.reset_temporal_history();
    let (rw, rh, std_raw) = presenter.render_and_readback_reflect_raw(&gpu.device, &gpu.queue);
    assert_eq!((rw, rh), (64, 36));

    // Left region hits matte stone (metallic = 0, roughness = 0.92) -> MUST be gated to 0.
    let stone_refl = mean_rgb_region(&std_raw, rw, 2, 10, 12, 24);
    assert!(
        luminance(stone_refl) < 1e-4,
        "matte stone (metallic=0, roughness>=0.5) must be gated to zero in reflect.wgsl, got {stone_refl:?}"
    );

    // Warm up Standard for 4 frames and measure the centre-right mirror patch.
    let mut std_mirror = [0.0; 3];
    for f in 1..=6u32 {
        presenter.set_frame_index(f);
        let (w, _, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        std_mirror = mean_rgb_region(&refl, w, 24, 34, 14, 22);
    }

    // 2. High quality (2 specular bounces):
    presenter.set_quality(QualityTier::HIGH, &gpu.queue);
    presenter.reset_temporal_history();
    let mut high_mirror = [0.0; 3];
    for f in 10..=16u32 {
        presenter.set_frame_index(f);
        let (w, _, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        high_mirror = mean_rgb_region(&refl, w, 24, 34, 14, 22);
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

/// `reflect_rough`: verifies Kulla-Conty 32×32 `R16Float` LUT upload on Tesla T4
/// and white-furnace energy preservation on rough conductors (roughness = 0.85)
/// compared to single-scattering darkening without Kulla-Conty compensation.
#[test]
fn reflect_rough_furnace_energy_preservation_with_kulla_conty_lut() {
    let gpu = create_test_gpu();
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

    // Closed white-furnace box inside chunk (0, 0, 0):
    // - Outer shell (x in {1, 30} or y in {1, 30} or z in {1, 30}) = white furnace (id 1).
    // - Test rough conductor wall at z = 6 spanning x in 2..30, y in 2..30 (id 2).
    // - Camera at (16.5, 16.5, 16.5) looking straight at the rough conductor wall (-Z).
    // - Every reflection ray cast from the rough conductor wall hits the enclosing
    //   white furnace shell (`Li == 1.0` over the entire upper hemisphere!).
    let mut voxels = [0u16; CHUNK_VOLUME];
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
    let furnace_chunk = builder.build_for_chunk_material(&voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 72);
    presenter.set_temporal_upscaling_enabled(false);
    // Use 1 bounce so furnace walls emit exact Li = 1.0 without re-bouncing off themselves.
    presenter.set_quality(QualityTier::STANDARD, &gpu.queue);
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
    for f in 0..24u32 {
        presenter.set_frame_index(f);
        let (w, _, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        with_kc = mean_rgb_region(&refl, w, 20, 44, 12, 24);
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
    for f in 0..24u32 {
        presenter.set_frame_index(f);
        let (w, _, refl) = presenter.render_and_readback_reflect_denoised(&gpu.device, &gpu.queue);
        without_kc = mean_rgb_region(&refl, w, 20, 44, 12, 24);
    }

    let lum_with = luminance(with_kc);
    let lum_without = luminance(without_kc);

    // Without Kulla-Conty, single-scattering GGX at roughness=0.85 darkens substantially (< 0.86).
    assert!(
        lum_without < 0.87,
        "without Kulla-Conty compensation, rough conductor should exhibit furnace darkening (< 0.87), got {without_kc:?} (lum={lum_without})"
    );
    // With Kulla-Conty LUT, rough white conductor preserves furnace energy near 1.0!
    assert!(
        (0.93..=1.06).contains(&lum_with),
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
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();

    // Palette:
    // 1: translucent glacial ice (subsurface=0.85, strong red absorption, low blue absorption)
    // 2: opaque stone (subsurface=0.0)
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
    // - Left-center  (x in 9..16):  1 m thin ice slab (z = 14 only)
    // - Right-center (x in 17..24): 4 m thick ice slab (z in 11..=14)
    // - Far-right    (x in 25..31): 1 m opaque stone slab (z = 14 only)
    let mut voxels = [0u16; CHUNK_VOLUME];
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
    let chunk = builder.build_for_chunk_material(&voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 72);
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
    assert_eq!((w, h), (128, 72));

    let thin_ice = mean_rgb_region(&sss, w, 34, 54, 24, 48);
    let thick_ice = mean_rgb_region(&sss, w, 74, 94, 24, 48);
    let stone = mean_rgb_region(&sss, w, 112, 124, 24, 48);

    // Opaque stone must skip SSS completely.
    assert!(
        luminance(stone) < 1e-5,
        "opaque stone (subsurface=0) must emit zero SSS, got {stone:?}"
    );
    // Thin backlit ice glows bright blue-white (B > G > R).
    assert!(
        thin_ice[2] > 0.5 && thin_ice[2] > thin_ice[1] && thin_ice[1] > thin_ice[0],
        "thin backlit ice must glow blue-white (B > G > R), got {thin_ice:?}"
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
    let (hw, _, hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    let thin_hdr = mean_rgb_region(&hdr, hw, 34, 54, 24, 48);
    let stone_hdr = mean_rgb_region(&hdr, hw, 112, 124, 24, 48);
    assert!(
        thin_hdr[2] > stone_hdr[2] + 0.5,
        "backlit thin ice HDR ({thin_hdr:?}) must shine brightly over backlit stone ({stone_hdr:?})"
    );
}

/// `sss_leaves`: verifies backlit foliage transmission through thin vs thick leaf
/// canopies and occlusion by an opaque backing trunk.
#[test]
fn sss_leaves_backlit_canopy_transmission() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();

    // Palette:
    // 1: foliage leaves (subsurface=0.75, warm yellow-green tint, low green absorption, high blue absorption)
    // 2: opaque tree bark/wood backing (subsurface=0.0)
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

    // Three backlit leaf zones facing +Z (front at z = 14), sun behind (-Z),
    // with thin & thick canopies symmetric around camera centre x = 16.5:
    // - Left-center  (x in 9..16):  1 m thin leaf layer (z = 14)
    // - Right-center (x in 17..24): 3 m thick leaf canopy (z in 12..=14)
    // - Far-right    (x in 25..31): 1 m leaf layer backed immediately by opaque trunk (z = 13)
    let mut voxels = [0u16; CHUNK_VOLUME];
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
    let chunk = builder.build_for_chunk_material(&voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 72);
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

    let (w, _, sss) = presenter.render_and_readback_sss(&gpu.device, &gpu.queue);
    let thin_leaf = mean_rgb_region(&sss, w, 34, 54, 24, 48);
    let thick_leaf = mean_rgb_region(&sss, w, 74, 94, 24, 48);
    let trunk_backed = mean_rgb_region(&sss, w, 112, 124, 24, 48);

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
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();

    let palette = vec![
        MaterialGpu::empty(),
        // Stone: high roughness matte dielectric (full 3D triplanar + POM relief)
        opaque_material([0.52, 0.52, 0.52], 0.92, 0.0, 0.0, 1.45),
    ];

    // Large sunlit stone wall facing +Z (z = 12) viewed close-up so a single
    // 1 m x 1 m voxel spans ~30x30 pixels (proving sub-voxel 3D procedural
    // variation + normal perturbation + POM rather than flat per-voxel shading).
    let mut voxels = [0u16; CHUNK_VOLUME];
    for y in 8..24u8 {
        for x in 8..24u8 {
            voxels[LocalPos::new(x, y, 12).to_index()] = 1;
        }
    }
    let chunk = builder.build_for_chunk_material(&voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 128);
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
    assert_eq!((w, h), (128, 128));

    // Sample interior of a single central voxel face (pixels 54..74 x 54..74):
    // must exhibit rich sub-voxel micro-detail variance (not flat constant shading!).
    let mut values = Vec::new();
    for y in 54..74u32 {
        for x in 54..74u32 {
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

    // Check continuity across the integer voxel boundary (x = 16.0 -> screen centre x = 64):
    // average horizontal pixel-to-pixel jump across the boundary column must be comparable
    // to interior adjacent-pixel variation (no harsh per-voxel step seam!).
    let mut boundary_diffs = Vec::new();
    let mut interior_diffs = Vec::new();
    for y in 40..88u32 {
        let left = luminance([
            hdr[(y * w + 63) as usize][0],
            hdr[(y * w + 63) as usize][1],
            hdr[(y * w + 63) as usize][2],
        ]);
        let right = luminance([
            hdr[(y * w + 64) as usize][0],
            hdr[(y * w + 64) as usize][1],
            hdr[(y * w + 64) as usize][2],
        ]);
        boundary_diffs.push((right - left).abs());

        let i_left = luminance([
            hdr[(y * w + 55) as usize][0],
            hdr[(y * w + 55) as usize][1],
            hdr[(y * w + 55) as usize][2],
        ]);
        let i_right = luminance([
            hdr[(y * w + 56) as usize][0],
            hdr[(y * w + 56) as usize][1],
            hdr[(y * w + 56) as usize][2],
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
    let mut step_voxels = [0u16; CHUNK_VOLUME];
    for z in 8..16u8 {
        for y in 8..16u8 {
            for x in 8..24u8 {
                step_voxels[LocalPos::new(x, y, z).to_index()] = 1;
            }
        }
    }
    let step_chunk = builder.build_for_chunk_material(&step_voxels);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &step_chunk)
        .expect("insert stone step chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 18, 19);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.55);
    let (cw, ch, corner_hdr) = presenter.render_and_readback_hdr_shaded(&gpu.device, &gpu.queue);
    assert_eq!((cw, ch), (128, 128));
    let mut corner_vals = Vec::new();
    for y in 44..84u32 {
        for x in 44..84u32 {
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

/// Verifies zero `enable f16;` directives across all resolved shaders and
/// zero-allocation DRS transitions with SSS + Kulla-Conty active.
#[test]
fn zero_enable_f16_and_zero_allocation_drs_with_pbr_sss() {
    for kind in ComputeShaderKind::ALL {
        let resolved = resolved_source_for(*kind);
        assert!(
            !resolved.contains("enable f16"),
            "{kind:?} must not emit `enable f16;` in core WGSL"
        );
    }
    assert!(!sources::PROCEDURAL_TEX_WGSL.contains("enable f16"));
    assert!(!sources::common::BRDF_WGSL.contains("enable f16"));
    assert!(!sources::common::IMPORTANCE_SAMPLE_WGSL.contains("enable f16"));

    let gpu = create_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 72);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &[MaterialGpu::empty()]);
    let initial_allocs = presenter.total_texture_allocations();

    for (idx, scale) in [0.5f32, 1.0, 0.7, 0.5, 1.0].into_iter().enumerate() {
        presenter.set_frame_index(idx as u32);
        presenter.set_render_scale(&gpu.device, &gpu.queue, RenderScale::new(scale));
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    }

    assert_eq!(
        presenter.total_texture_allocations(),
        initial_allocs,
        "SSS + Kulla-Conty render graph must keep zero GPU texture reallocations across DRS transitions"
    );
}
