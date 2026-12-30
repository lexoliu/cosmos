//! Headless `wgpu` Tesla T4 Vulkan verification tests for issue #31:
//! - `atmosphere_noon`, `atmosphere_sunset`, and distinct per-planet Bruneton/Hillaire LUTs
//!   (Earth-like, Desert, Frozen, Volcanic) + 160x90x64 temporal froxel aerial perspective
//! - `atmosphere_space`: airless world + seeded 1024^2 starfield cubemap + distant planet phases
//! - `clouds_cumulus`: spherical-shell multi-scattered volumetric clouds driven by CPU weather map
//! - `water_flat` & `water_depth`: wind-modulated radial Gerstner waves, Fresnel reflection,
//!   secondary Snell refraction to submerged S64 seabed, Beer-Lambert spectral depth attenuation,
//!   and underwater Snell's window vs Total Internal Reflection (TIR) from below
//! - `volumetric_shaft`: S64 occluded volumetric god rays tinted by transmittance LUT
//! - `particle_tile_binned`: 100k free-list emit/update/reclaim + race-free tile-binned
//!   back-to-front depth sorting + G-buffer occlusion + additive HDR radiance
//! - `bloom_emission` & `composite_hdr`: tier-scaled 4/6-mip 13-tap bloom halo + `Rgba16Float`
//!   linear scRGB HDR output without `SHADER_F16`
//! - `eye_adapt_cave`: 64-bin parallel histogram reduction + frame-rate-independent asymmetric
//!   `dt`-scaled pupil adaptation (1 s dark->bright, 5 s bright->dark)

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::suboptimal_flops,
    clippy::significant_drop_tightening,
    clippy::large_stack_arrays,
    reason = "test-only GPU verification math mirrors WGSL f32 formulas and holds shared GPU lock for test duration"
)]

mod common;

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    ComputePresenter, MAX_PARTICLES, MaterialGpu, ParticleEmitterRequest, ParticleEmitterType,
    PlanetAtmosphereConfig, PlanetImpostorDesc, PlanetImpostorGpu, QualityTier, ReferenceConfig,
    ReferenceRenderer, S64Builder, WeatherTexel, encode_rgb8_png,
    request_device_with_optional_features,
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

fn request_adapter() -> wgpu::Adapter {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    });
    block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("headless GPU adapter must be available")
}

fn shared_test_gpu() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let adapter = request_adapter();
        let (device, queue) = block_on(request_device_with_optional_features(
            &adapter,
            "cosmos #31 gpu",
        ))
        .expect("request_device_with_optional_features must succeed");
        Mutex::new(TestGpu { device, queue })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn shared_baseline_gpu_no_f16() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let adapter = request_adapter();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cosmos #31 baseline gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        }))
        .expect("request_device with empty features must succeed");
        Mutex::new(TestGpu { device, queue })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn water_and_scene_palette() -> Vec<MaterialGpu> {
    vec![
        MaterialGpu::empty(),
        // 1: bright stone/sand seabed (warm white so Beer-Lambert R/G/B attenuation is unambiguous)
        MaterialGpu {
            albedo_roughness: [0.92, 0.88, 0.84, 0.85],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0, 0.0, 0.0, 0.0],
            subsurface_color_pad: [0.0; 4],
        },
        // 2: dark matte basalt (for cave / occluder / bloom surround)
        MaterialGpu {
            albedo_roughness: [0.02, 0.02, 0.02, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0, 0.0, 0.0, 0.0],
            subsurface_color_pad: [0.0; 4],
        },
        // 3: bright emissive beacon (for bloom & HDR headroom)
        MaterialGpu {
            albedo_roughness: [1.0, 0.55, 0.15, 0.3],
            metallic_emission_opacity_ior: [0.0, 18.0, 1.0, 1.5],
            absorption_subsurface: [0.0, 0.0, 0.0, 0.0],
            subsurface_color_pad: [0.0; 4],
        },
        // 4: opaque metal placeholder (matches assets/materials.toml id = 4 iron)
        MaterialGpu {
            albedo_roughness: [0.56, 0.57, 0.58, 0.35],
            metallic_emission_opacity_ior: [1.0, 0.0, 1.0, 2.5],
            absorption_subsurface: [0.0, 0.0, 0.0, 0.0],
            subsurface_color_pad: [0.0; 4],
        },
        // 5: physical liquid water matching assets/materials.toml (id = 5, opacity 0.4, IOR 1.333)
        MaterialGpu {
            albedo_roughness: [0.08, 0.18, 0.28, 0.02],
            metallic_emission_opacity_ior: [0.0, 0.0, 0.4, 1.333],
            absorption_subsurface: [0.38, 0.13, 0.055, 0.0],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

fn mean_rgb<const CHANNELS: usize>(
    pixels: &[[f32; CHANNELS]],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixels[(y * width + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
            n += 1;
        }
    }
    let inv = 1.0 / (n.max(1) as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

#[test]
fn atmosphere_noon_sunset_and_distinct_planet_luts() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.22); // Looking slightly above horizon along -Z

    // 1. atmosphere_noon on Earth-like planet: blue dominates over red (Rayleigh lambda^-4).
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_sun_direction(0.0, 0.92, -0.39);
    let (w, _h, noon_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let noon_sky = mean_rgb(&noon_hdr, w, 24, 10, 72, 34);
    assert!(
        noon_sky[2] > noon_sky[0] * 1.6 && noon_sky[2] > 0.05,
        "Earth noon sky must be strongly blue-dominated, got {noon_sky:?}"
    );

    // Transmittance LUT sanity: zenith transmits more blue than near-horizon,
    // and red transmits more than blue near the horizon.
    let earth_lut = presenter.readback_transmittance_lut(&gpu.device, &gpu.queue);
    assert_eq!(earth_lut.len(), 256 * 64);
    let horizon_texel = earth_lut[250]; // altitude ~0, grazing horizon optical path
    let zenith_texel = earth_lut[4]; // altitude ~0, shortest vertical path
    assert!(
        zenith_texel[2] > horizon_texel[2] + 0.2,
        "transmittance must drop sharply toward horizon: zenith={zenith_texel:?} horizon={horizon_texel:?}"
    );
    assert!(
        horizon_texel[0] > horizon_texel[2] * 2.0,
        "red must transmit much farther than blue along the horizon: {horizon_texel:?}"
    );

    // 2. atmosphere_sunset: sun low on the -Z horizon -> warm orange-red sunset glow (R > B).
    presenter.set_sun_direction(0.0, 0.035, -0.9994);
    presenter.set_camera_angles(0.0, 0.08);
    let (_, _, sunset_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let sunset_sky = mean_rgb(&sunset_hdr, w, 36, 20, 60, 44);
    assert!(
        sunset_sky[0] > sunset_sky[2] * 1.4 && sunset_sky[0] > 0.04,
        "Earth sunset toward horizon must be red-orange dominated (R > B), got {sunset_sky:?}"
    );

    // 3. Per-planet physically distinct skies from PlanetDef LUTs:
    //    Desert (ochre/reddish), Frozen (cyan-blue), Volcanic (deep amber-red).
    //    Place sun behind-above (+Z) to measure pure Rayleigh/absorption sky color
    //    without direct white forward Mie sun-halo bias.
    presenter.set_sun_direction(0.0, 0.80, 0.60);
    presenter.set_camera_angles(0.0, 0.25);

    presenter.set_atmosphere(PlanetAtmosphereConfig::desert());
    let (_, _, desert_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let desert_sky = mean_rgb(&desert_hdr, w, 24, 10, 72, 34);

    presenter.set_atmosphere(PlanetAtmosphereConfig::frozen());
    let (_, _, frozen_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let frozen_sky = mean_rgb(&frozen_hdr, w, 24, 10, 72, 34);

    presenter.set_atmosphere(PlanetAtmosphereConfig::volcanic());
    let (_, _, volcanic_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let volcanic_sky = mean_rgb(&volcanic_hdr, w, 24, 10, 72, 34);

    assert!(
        desert_sky[0] > desert_sky[2],
        "Desert dust-rich atmosphere should be warm red/ochre, got {desert_sky:?}"
    );
    assert!(
        frozen_sky[2] > frozen_sky[0] * 1.6 && frozen_sky[1] > frozen_sky[0] * 1.2,
        "Frozen N2/CH4 atmosphere should be crisp cyan-blue, got {frozen_sky:?}"
    );
    assert!(
        volcanic_sky[0] > volcanic_sky[2] * 2.0,
        "Volcanic SO2/ash atmosphere should be strongly amber-red, got {volcanic_sky:?}"
    );
    assert!(
        (volcanic_sky[0] / volcanic_sky[2].max(1e-4))
            > (frozen_sky[0] / frozen_sky[2].max(1e-4)) * 3.0,
        "Volcanic and Frozen skies must be dramatically distinct: volcanic={volcanic_sky:?}, frozen={frozen_sky:?}"
    );

    // 4. Froxel aerial perspective: distant surface (2000 m) gathers noticeably more
    //    aerial inscatter haze than a near surface (10 m) of the same dark material.
    let mut builder = S64Builder::new();
    let dark_chunk = builder.build_for_chunk_material(&[2u16; CHUNK_VOLUME]);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_sun_direction(0.2, 0.85, 0.45);
    presenter.set_camera_origin(16, 16, 4);
    presenter.set_camera_angles(0.0, 0.0);

    // Near wall at z = -1 chunk (depth ~4 m)
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &dark_chunk)
        .expect("insert near wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_temporal_history();
    let (_, _, near_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let near_col = mean_rgb(&near_hdr, w, 40, 24, 56, 40);

    // Replace with far wall at z = -60 chunks (~1920 m away, inside 4 km froxel volume)
    presenter.remove_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 });
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -60 }, &dark_chunk)
        .expect("insert far wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_temporal_history();
    let (_, _, far_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let far_col = mean_rgb(&far_hdr, w, 40, 24, 56, 40);

    assert!(
        far_col[2] > near_col[2] + 0.015,
        "160x90x64 froxel aerial perspective must add blue distance haze to far geometry: near={near_col:?}, far={far_col:?}"
    );
}

// The six compare_ tests warm the shared Vulkan pipelines one per
// partition. Keep palettes that also compile the crystal queue in the
// parallel part of the run.
#[test]
fn compare_transmission_from_a_distant_emitter_in_each_band() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut scene = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 64);
    scene.set_temporal_upscaling_enabled(false);
    scene.set_camera_fov_degrees(60.0);
    scene.set_camera_origin(16, 16, 0);
    scene.set_camera_offset(0.0, 0.0, 0.0);
    scene.set_camera_angles(0.0, 0.0);
    scene.set_sun_direction(0.0, 1.0, 0.0);
    let mut materials = water_and_scene_palette();
    materials[3].albedo_roughness = [0.9, 0.9, 0.9, 1.0];
    scene.upload_material_palette(d, q, &materials);
    // Face at 256 m. Its middle four pixels are wholly covered at this FOV.
    let wall = S64Builder::new().build_for_chunk_material(&[3; CHUNK_VOLUME]);
    scene
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -9 }, &wall)
        .unwrap();
    scene.flush_scene_arena(d, q);
    let renderer = ReferenceRenderer::new(d);
    let mut signal = |atmosphere| {
        scene.set_atmosphere(atmosphere);
        // Subtract the same unlit wall to remove all additive haze and
        // surface lighting. The remaining signal is the transmitted emission.
        let mut sample = |power| {
            materials[3].metallic_emission_opacity_ior[1] = power;
            scene.upload_material_palette(d, q, &materials);
            scene.reset_temporal_history();
            let (w, h, live) = scene.render_and_readback_hdr_buffer(d, q);
            let config = ReferenceConfig::default()
                .with_resolution(w, h)
                .with_spp(1)
                .with_max_bounces(1);
            let reference = renderer
                .render_presenter_scene(d, q, &scene, &config)
                .expect("complete emitter");
            [
                mean_rgb(&live, w, 31, 31, 33, 33),
                mean_rgb(&reference.pixels, w, 31, 31, 33, 33),
            ]
        };
        let bright = sample(18.0);
        let dark = sample(0.0);
        [0, 1].map(|i| [0, 1, 2].map(|c| bright[i][c] - dark[i][c]))
    };
    let mut atmosphere = PlanetAtmosphereConfig::earth_like();
    atmosphere.cloud_density_scale = 0.0;
    let vacuum = signal(PlanetAtmosphereConfig {
        has_atmosphere: false,
        ..atmosphere
    });
    let air = signal(atmosphere);
    let [live, reference] = [0, 1].map(|i| {
        [0, 1, 2].map(|c| {
            assert!(vacuum[i][c] > 1.0, "missing emissive wall {vacuum:?}");
            air[i][c] / vacuum[i][c]
        })
    });
    assert!(
        live[0] > live[1] && live[1] > live[2] && live[0] - live[2] > 0.06,
        "transmission lost its spectrum {live:?}"
    );
    for c in 0..3 {
        assert!(
            (live[c] - reference[c]).abs() < 0.005,
            "live={live:?} reference={reference:?}"
        );
    }
}

#[test]
fn compare_solar_disc_spectra_through_air_and_hdr_storage() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    // At 60 degrees vertically, the four central pixels together resolve
    // the disc. Its radiance exceeds binary16 in a clear sky.
    let mut scene = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 256);
    scene.upload_material_palette(d, q, &water_and_scene_palette());
    scene.set_temporal_upscaling_enabled(false);
    scene.set_camera_origin(0, 20, 0);
    scene.set_camera_offset(0.0, 0.0, 0.0);
    scene.set_camera_angles(0.0, 0.0);
    scene.set_camera_fov_degrees(60.0);
    scene.set_sun_direction(0.0, 0.0, -1.0);
    let renderer = ReferenceRenderer::new(d);
    let mut measure = |mut atmosphere: PlanetAtmosphereConfig| {
        atmosphere.cloud_density_scale = 0.0;
        scene.set_atmosphere(atmosphere);
        scene.reset_temporal_history();
        let (w, h, hdr) = scene.render_and_readback_hdr_buffer(d, q);
        let config = ReferenceConfig::default()
            .with_resolution(w, h)
            .with_spp(1)
            .with_max_bounces(1);
        let reference = renderer
            .render_presenter_scene(d, q, &scene, &config)
            .expect("complete solar disc");
        let live = mean_rgb(&hdr, w, w / 2 - 1, h / 2 - 1, w / 2 + 1, h / 2 + 1);
        let expected = mean_rgb(
            &reference.pixels,
            w,
            w / 2 - 1,
            h / 2 - 1,
            w / 2 + 1,
            h / 2 + 1,
        );
        assert!(
            expected[0] > 65504.0 && (live[0] / expected[0] - 1.0).abs() < 0.01,
            "live={live:?} reference={expected:?}"
        );
        for channel in 1..3 {
            assert!(
                (live[channel] / live[0] - expected[channel] / expected[0]).abs() < 0.01,
                "solar spectrum live={live:?} reference={expected:?}"
            );
        }
        let (_, _, bloom) = scene.render_and_readback_bloom(d, q);
        assert!(bloom.iter().flatten().all(|v| v.is_finite()));
        live[2] / live[0]
    };
    let vacuum = PlanetAtmosphereConfig::airless();
    let clear = measure(vacuum);
    assert!((clear - vacuum.solar_irradiance[2] / vacuum.solar_irradiance[0]).abs() < 0.01);
    let grazing = measure(PlanetAtmosphereConfig::earth_like());
    assert!(
        grazing < clear * 0.65,
        "blue fraction in space={clear} vs horizon={grazing}"
    );
    check_solar_sampling(&gpu, &mut scene);
}

/// A disc one render pixel wide must feed the whole filter regardless
/// of which of the four source texels contains its centre.
fn check_solar_sampling(gpu: &TestGpu, scene: &mut ComputePresenter) {
    let (device, queue) = (&gpu.device, &gpu.queue);
    scene.set_atmosphere(PlanetAtmosphereConfig::airless());
    scene.set_render_scale(device, cosmos_render::RenderScale::new(0.5));
    scene.reset_exposure(queue, 0.25);
    scene.set_delta_time_s(0.0);
    let (_, height) = scene.render_dimensions();
    let half_pixel = 30_f32.to_radians().tan() / height as f32;
    let mut least = f32::INFINITY;
    let mut most = 0.0_f32;
    for sx in [-half_pixel, half_pixel] {
        for sy in [-half_pixel, half_pixel] {
            scene.set_sun_direction(sx, sy, -1.0);
            let (width, height, halo) = scene.render_and_readback_bloom(device, queue);
            let mut flux = 0.0;
            let mut moment = [0.0_f32; 2];
            for (index, &[red, green, blue, _]) in halo.iter().enumerate() {
                let luminance = cosmos_render::reference::luminance([red, green, blue]);
                let x = (index as u32 % width) as f32 + 0.5 - width as f32 * 0.5;
                let y = (index as u32 / width) as f32 + 0.5 - height as f32 * 0.5;
                flux += luminance;
                moment[0] += luminance * x;
                moment[1] += luminance * y;
            }
            assert!(
                flux.is_finite() && flux > 1.0,
                "sun went dark at {sx}, {sy}"
            );
            let [x, y] = moment.map(|v| v / flux);
            // A half-pixel displacement in the scene is a quarter pixel
            // in the halo. The viewport can crop the tails at its edges.
            let dx = x - 0.25 * sx.signum();
            let dy = y + 0.25 * sy.signum();
            assert!(dx.hypot(dy) < 0.5, "halo offset {dx}, {dy}");
            least = least.min(flux);
            most = most.max(flux);
        }
    }
    assert!(least > 0.95 * most, "solar bloom flux {least}..{most}");

    // At wide FOV a pixel high in the lens subtends less solid angle
    // than one at the centre. Both views must recover the same irradiance.
    let fov = cosmos_render::DEFAULT_CAMERA_FOV_DEGREES;
    scene.set_camera_fov_degrees(fov);
    let expected = PlanetAtmosphereConfig::airless().solar_irradiance[0];
    for elevation in [0.0_f32, 0.7] {
        scene.set_sun_direction(0.0, elevation.sin(), -elevation.cos());
        let (width, height, pixels) = scene.render_and_readback_hdr_buffer(device, queue);
        let pitch = 2.0 * (0.5 * fov.to_radians()).tan() / height as f32;
        let mut energy = 0.0;
        for (index, pixel) in pixels.iter().enumerate() {
            let x = (index as u32 % width) as f32 + 0.5 - width as f32 * 0.5;
            let y = (index as u32 / width) as f32 + 0.5 - height as f32 * 0.5;
            let cosine = (1.0 + pitch * pitch * (x * x + y * y)).sqrt().recip();
            energy += pixel[0] * pitch * pitch * cosine.powi(3);
        }
        assert!(
            (energy / expected - 1.0).abs() < 0.02,
            "elevation={elevation} energy={energy}, expected {expected}"
        );
    }
    scene.set_camera_fov_degrees(60.0);

    // A dark body subtending two degrees fully occults the half-degree sun.
    let moon = PlanetImpostorDesc {
        center_m: [0, 20, -10_000],
        radius_m: 175.0,
        albedo: [0.12; 3],
        atmosphere_height_m: 0.0,
        atmosphere_tint: [0.0; 3],
        atmosphere_intensity: 0.0,
    };
    let disc = PlanetImpostorGpu::from_desc(&moon, [0, 20, 0], [0.0; 3]);
    scene.upload_planet_impostors(device, queue, &[disc]);
    scene.set_sun_direction(0.0, 0.0, -1.0);
    let (_, _, dark) = scene.render_and_readback_bloom(device, queue);
    assert!(
        dark.iter().all(|px| px[0] < 0.001),
        "eclipsed sun still blooms"
    );
}

#[test]
fn daylight_masks_the_star_catalogue_but_night_keeps_it_visible() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_angles(0.0, 0.8);
    let mut contrast = |sun_height| {
        presenter.set_sun_direction(0.0, sun_height, 0.0);
        presenter.set_starfield_seed(&gpu.queue, 7);
        let (_, _, a) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        presenter.set_starfield_seed(&gpu.queue, 23);
        let (_, _, b) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        a.iter()
            .zip(b)
            .map(|(a, b)| (a[2] - b[2]).abs())
            .fold(0.0, f32::max)
    };
    assert!(
        contrast(1.0) < 1e-4,
        "stellar peaks leaked into the daytime sky"
    );
    assert!(
        contrast(-1.0) > 0.05,
        "the night sky lost its visible stars"
    );
}

#[test]
fn atmosphere_space_starfield_and_distant_planets() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter.set_camera_origin(0, 100, 0);
    presenter.set_camera_angles(0.0, 0.0);
    // Sun behind camera so field of view is pure deep space + starfield.
    presenter.set_sun_direction(0.0, 0.2, 0.98);

    let (w, h, space_a) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let (_, _, space_a_repeat) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);

    // Deterministic seeded cubemap: identical seed & view -> identical starfield.
    assert_eq!(
        space_a, space_a_repeat,
        "seeded starfield must be deterministic"
    );

    // Deep space background should be predominantly black with distinct bright star peaks.
    let mut dark_pixels = 0usize;
    let mut star_pixels = 0usize;
    let mut max_star_lum = 0.0f32;
    for px in &space_a {
        let lum = px[0] * 0.2126 + px[1] * 0.7152 + px[2] * 0.0722;
        if lum < 0.03 {
            dark_pixels += 1;
        }
        if lum > 0.15 {
            star_pixels += 1;
        }
        max_star_lum = max_star_lum.max(lum);
    }
    let total = (w * h) as usize;
    assert!(
        dark_pixels > total * 7 / 10,
        "airless space sky must be predominantly black (dark={dark_pixels}/{total})"
    );
    assert!(
        star_pixels >= 10 && max_star_lum > 0.4,
        "1024^2 starfield cubemap must produce visible HDR stars (count={star_pixels}, max_lum={max_star_lum})"
    );

    // Different starfield seed produces a distinct star catalogue.
    presenter.set_starfield_seed(&gpu.queue, 0xDEAD_BEEF);
    let (_, _, space_b) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    assert_ne!(
        space_a, space_b,
        "changing starfield seed must regenerate cubemap"
    );

    // Distant planet sphere with half-phase illumination (sun from +X, planet straight ahead -Z).
    presenter.set_sun_direction(1.0, 0.0, 0.0);
    let planet_desc = PlanetImpostorDesc {
        center_m: [0, 100, -18_000],
        radius_m: 3_500.0,
        albedo: [0.35, 0.60, 0.85],
        atmosphere_height_m: 350.0,
        atmosphere_tint: [0.35, 0.65, 1.0],
        atmosphere_intensity: 0.9,
    };
    let impostor = PlanetImpostorGpu::from_desc(&planet_desc, [0, 100, 0], [0.5, 1.62, 0.5]);
    presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &[impostor]);
    let (_, _, planet_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);

    // Right side of the planet (+X, facing sun) must be dramatically brighter than
    // the shadowed left side (-X, night hemisphere).
    let sunlit_limb = mean_rgb(&planet_hdr, w, w / 2 + 4, h / 2 - 4, w / 2 + 12, h / 2 + 4);
    let dark_limb = mean_rgb(&planet_hdr, w, w / 2 - 12, h / 2 - 4, w / 2 - 4, h / 2 + 4);
    assert!(
        sunlit_limb[2] > dark_limb[2] * 5.0 && sunlit_limb[2] > 0.3,
        "distant planet must exhibit clear phase illumination: sunlit={sunlit_limb:?}, dark={dark_limb:?}"
    );
}

#[test]
fn compare_relief_at_the_horizon_and_check_planet_changes() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(d, q, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter.set_camera_origin(0, 100, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.25);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.0, 1.0, 0.0);
    // At 100 m above a 2 km sphere the horizon dips 0.31 radians. Raise
    // the eastern plateau by 75 m so its horizon dips just 0.15 radians.
    let map = cosmos_render::PlanetSurfaceMap::from_sampler(|[x, _, _]| {
        cosmos_render::PlanetSurfaceSample {
            albedo: if x > 0.0 {
                [0.06, 0.35, 0.06]
            } else {
                [0.40, 0.06, 0.06]
            },
            elevation_m: if x > 0.0 { 75.0 } else { 0.0 },
            senescence: 0.0,
        }
    });
    presenter.upload_planet_surface(q, &map);
    let (w, h, frame) = presenter.render_and_readback_hdr_buffer(d, q);
    let config = cosmos_render::ReferenceConfig::default()
        .with_resolution(w, h)
        .with_spp(1)
        .with_max_bounces(1);
    let traced = cosmos_render::ReferenceRenderer::new(d)
        .render_presenter_scene(d, q, &presenter, &config)
        .expect("complete reference frame");
    let low = mean_rgb(&frame, w, 20, 42, 34, 50);
    let east = mean_rgb(&frame, w, 64, 30, 76, 34);
    let west = mean_rgb(&frame, w, 20, 30, 32, 34);
    assert!(
        low[0] > low[1] * 4.0 && low[0] > 0.2,
        "lower ground {low:?}"
    );
    assert!(
        east[1] > east[0] * 4.0 && east[1] > 0.2,
        "raised plateau {east:?}"
    );
    assert!(west[0] < low[0] * 0.1, "sky above lowland {west:?}");
    let reference = mean_rgb(&traced.pixels, w, 64, 30, 76, 34);
    assert!(
        (east[1] / reference[1] - 1.0).abs() < 0.05,
        "{east:?} vs {reference:?}"
    );
    assert!(mean_rgb(&traced.pixels, w, 20, 30, 32, 34)[0] < low[0] * 0.1);
    presenter.set_atmosphere(PlanetAtmosphereConfig {
        planet_center_m: [0, -3000, 0],
        ..PlanetAtmosphereConfig::airless()
    });
    let (_, _, space) = presenter.render_and_readback_hdr_buffer(d, q);
    let switched = mean_rgb(&space, w, 64, 30, 76, 34);
    assert!(
        switched[1] < east[1] * 0.1,
        "previous plateau still visible {switched:?}"
    );
}

#[test]
fn compare_regional_canopy_on_a_ridge_and_check_planet_changes() {
    use cosmos_core::biome::{PlantLayer, SurfaceColumn};
    use cosmos_render::PlanetSurfaceRegion;

    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 96, 64);
    let mut palette = water_and_scene_palette();
    palette[1].albedo_roughness = [0.35, 0.05, 0.05, 0.9];
    palette[2].albedo_roughness = [0.04, 0.42, 0.08, 0.8];
    presenter.upload_material_palette(d, q, &palette);
    presenter.set_temporal_upscaling_enabled(false);
    let world = PlanetAtmosphereConfig::airless();
    presenter.set_atmosphere(world);
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.08);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.0, 0.8, 0.6);
    let globe =
        cosmos_render::PlanetSurfaceMap::from_sampler(|_| cosmos_render::PlanetSurfaceSample {
            albedo: [0.35, 0.05, 0.05],
            elevation_m: 0.0,
            senescence: 0.0,
        });
    presenter.upload_planet_surface(q, &globe);
    // On this sphere the level horizon dips 0.14 radians. A six-metre
    // band of 19 m crowns 100 m ahead should break the eastern skyline.
    let edge = PlanetSurfaceRegion::EDGE as usize;
    let mut samples = vec![
        SurfaceColumn {
            material: 1,
            elevation_m: 0.0,
            wood: PlantLayer::default(),
            leaves: PlantLayer::default(),
        };
        edge * edge
    ];
    for row in edge / 2 + 98..edge / 2 + 104 {
        for x in edge / 2..edge {
            samples[row * edge + x].leaves = PlantLayer {
                material: 2,
                top_m: 19,
                mask: 0xff,
            };
        }
    }
    let region = PlanetSurfaceRegion::new([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], &samples);
    presenter.upload_surface_region(q, &region);
    let (w, h, frame) = presenter.render_and_readback_hdr_buffer(d, q);
    let config = ReferenceConfig::default()
        .with_resolution(w, h)
        .with_spp(4)
        .with_max_bounces(1);
    let reference = ReferenceRenderer::new(d)
        .render_presenter_scene(d, q, &presenter, &config)
        .expect("complete reference frame");
    let crown = mean_rgb(&frame, w, 54, 31, 67, 33);
    let traced = mean_rgb(&reference.pixels, w, 54, 31, 67, 33);
    let sky = mean_rgb(&frame, w, 29, 31, 42, 33);
    assert!(
        crown[1] > 0.15 && crown[1] > 3.0 * crown[0],
        "crown {crown:?}"
    );
    assert!(sky[1] < 0.1 * crown[1], "sky {sky:?}");
    let gap = mean_rgb(&frame, w, 54, 39, 67, 41);
    assert!(
        gap[0] > 3.0 * gap[1] && gap[0] > 0.1,
        "ground under crown {gap:?}"
    );
    assert!(
        (crown[1] / traced[1] - 1.0).abs() < 0.1,
        "{crown:?} vs {traced:?}"
    );

    presenter.set_atmosphere(PlanetAtmosphereConfig {
        planet_center_m: [0, -3000, 0],
        ..world
    });
    presenter.set_atmosphere(world);
    presenter.upload_planet_surface(q, &globe);
    let (_, _, bare) = presenter.render_and_readback_hdr_buffer(d, q);
    let switched = mean_rgb(&bare, w, 54, 31, 67, 33);
    assert!(switched[1] < 0.1 * crown[1], "stale region {switched:?}");
}

#[test]
fn compare_regional_grass_with_the_globe_in_wet_and_dry_climates() {
    use cosmos_core::biome::{PlantLayer, SurfaceColumn};
    use cosmos_render::{PlanetSurfaceMap, PlanetSurfaceRegion, PlanetSurfaceSample};

    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut p = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 48);
    let mut palette = water_and_scene_palette();
    let green = [0.135, 0.215, 0.071];
    palette[1].albedo_roughness[..3].copy_from_slice(&green);
    palette[1].subsurface_color_pad[3] = cosmos_render::MATERIAL_FLAG_GRASS_TURF;
    p.upload_material_palette(d, q, &palette);
    p.set_temporal_upscaling_enabled(false);
    let world = PlanetAtmosphereConfig::airless();
    p.set_camera_origin(0, 20, 0);
    p.set_camera_offset(0.0, 0.0, 0.0);
    p.set_camera_angles(0.0, -0.4);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.0, 1.0, 0.0);
    let flat = SurfaceColumn {
        material: 1,
        elevation_m: 0.0,
        wood: PlantLayer::default(),
        leaves: PlantLayer::default(),
    };
    let terrain = PlanetSurfaceRegion::new(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        &vec![flat; (PlanetSurfaceRegion::EDGE as usize).pow(2)],
    );
    let reference = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(64, 48)
        .with_spp(1)
        .with_max_bounces(1);
    let [wet, dry] = [0.0, 1.0].map(|senescence| {
        // Replace the global map while the one-metre region is in flight.
        p.set_atmosphere(PlanetAtmosphereConfig {
            planet_center_m: [0, -3000, 0],
            ..world
        });
        p.set_atmosphere(world);
        let map = PlanetSurfaceMap::from_sampler(|_| PlanetSurfaceSample {
            albedo: PlanetSurfaceSample::turf_albedo(green, senescence),
            elevation_m: 0.0,
            senescence,
        });
        p.upload_planet_surface(q, &map);
        let (w, _, global) = p.render_and_readback_hdr_buffer(d, q);
        p.upload_surface_region(q, &terrain);
        let (_, _, regional) = p.render_and_readback_hdr_buffer(d, q);
        let traced = reference.render_presenter_scene(d, q, &p, &config).unwrap();
        let globe = mean_rgb(&global, w, 16, 20, 48, 32);
        for sample in [
            mean_rgb(&regional, w, 16, 20, 48, 32),
            mean_rgb(&traced.pixels, w, 16, 20, 48, 32),
        ] {
            for (a, b) in sample.into_iter().zip(globe) {
                // Allow one 8-bit step on the dimmest blue channel.
                assert!(
                    (a - b).abs() < 0.08 * b,
                    "regional {sample:?} vs globe {globe:?}"
                );
            }
        }
        globe
    });
    assert!(
        wet[1] > wet[0] && dry[0] > dry[1],
        "wet {wet:?} dry {dry:?}"
    );
}

#[test]
fn clouds_cumulus_weather_map_and_multi_scattering() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_angles(0.0, 0.65); // Looking upward through spherical cloud shell
    presenter.set_sun_direction(0.0, 0.78, -0.62);

    // 1. Clear weather map -> clean blue sky.
    let clear_weather = vec![WeatherTexel::clear(); 32 * 32];
    presenter.upload_weather_map(&gpu.device, &gpu.queue, 32, 32, &clear_weather);
    let (w, _h, clear_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    // The unresolved solar disc can be thousands of times brighter than
    // the surrounding sky. Test scattering beside it and occultation on it.
    let beside_disc = |image: &[[f32; 4]]| {
        let left = mean_rgb(image, w, 16, 12, w / 2 - 2, 52);
        let right = mean_rgb(image, w, w / 2 + 2, 12, 80, 52);
        std::array::from_fn::<_, 3, _>(|c| f32::midpoint(left[c], right[c]))
    };
    let clear_mean = beside_disc(&clear_hdr);
    let renderer = ReferenceRenderer::new(&gpu.device);
    let reference = |scene: &ComputePresenter| {
        let sky = renderer
            .render_presenter_scene(
                &gpu.device,
                &gpu.queue,
                scene,
                &ReferenceConfig {
                    width: w,
                    height: 64,
                    spp: 1,
                    max_bounces: 0,
                    ..ReferenceConfig::default()
                },
            )
            .expect("complete reference frame");
        sky.pixels
            .iter()
            .map(|&[r, g, b]| [r, g, b, 1.0])
            .collect::<Vec<_>>()
    };
    let reference_clear = reference(&presenter);

    // 2. Dense cumulus weather map -> bright multi-scattered cloud radiance over sky.
    let cumulus_weather = vec![WeatherTexel::cumulus(0.92, 0.90); 32 * 32];
    presenter.upload_weather_map(&gpu.device, &gpu.queue, 32, 32, &cumulus_weather);
    let (_, _, cumulus_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let cumulus_mean = beside_disc(&cumulus_hdr);
    let peak = |image: &[[f32; 4]]| image.iter().map(|p| p[0]).fold(0.0, f32::max);
    let clear_sun = peak(&clear_hdr);
    let covered_sun = peak(&cumulus_hdr);
    let reference_clouds = reference(&presenter);
    let reference_clear_mean = beside_disc(&reference_clear);
    let reference_cloud_mean = beside_disc(&reference_clouds);
    assert!(
        peak(&reference_clouds) < peak(&reference_clear),
        "reference solar disc must be attenuated"
    );
    for channel in 0..3 {
        let expected = reference_cloud_mean[channel] - reference_clear_mean[channel];
        let actual = cumulus_mean[channel] - clear_mean[channel];
        // Compare the integrated scattered light, allowing for jittered live
        // integration and the separate near-field shafts in the final composite.
        assert!(
            expected > 0.0 && (actual - expected).abs() < expected * 0.25,
            "cloud scatter channel {channel}: live={actual}, reference={expected}"
        );
    }
    assert!(
        covered_sun < clear_sun,
        "clouds must attenuate the solar disc: {covered_sun} vs {clear_sun}"
    );

    // Multi-scattered cumulus clouds add bright white/warm radiance (higher R & G than blue sky).
    assert!(
        cumulus_mean[0] > clear_mean[0] * 1.5 && cumulus_mean[1] > clear_mean[1] * 1.3,
        "cumulus weather map must produce bright volumetric clouds: clear={clear_mean:?}, cumulus={cumulus_mean:?}"
    );

    // 3. Silver-lining dual-lobe Henyey-Greenstein check: looking closer to the sun
    //    through cumulus clouds scatters more brightly than looking away from the sun.
    presenter.set_camera_angles(std::f32::consts::PI, 0.65); // Looking away from sun (+Z)
    let (_, _, away_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let away_mean = beside_disc(&away_hdr);
    let fwd_lum = cumulus_mean[0] + cumulus_mean[1] + cumulus_mean[2];
    let back_lum = away_mean[0] + away_mean[1] + away_mean[2];
    assert!(
        fwd_lum > back_lum * 1.2,
        "dual-lobe HG phase must scatter brighter toward the sun (silver lining): fwd={cumulus_mean:?}, away={away_mean:?}"
    );
}

#[test]
fn passing_cloud_shades_the_ground_and_clears_without_stale_light() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut scene = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 48);
    scene.upload_material_palette(d, q, &water_and_scene_palette());
    scene.set_temporal_upscaling_enabled(false);
    scene.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    scene.set_camera_origin(16, 4, 16);
    scene.set_camera_offset(0.5, 0.5, 0.5);
    scene.set_camera_angles(0.0, -1.2);
    scene.set_sun_direction(0.0, 0.78, -0.62);
    let floor = vec![1u16; CHUNK_VOLUME];
    let ground = S64Builder::new().build_for_chunk_material(floor.as_slice().try_into().unwrap());
    scene
        .upsert_chunk_s64(ChunkCoord { x: 0, y: -1, z: 0 }, &ground)
        .unwrap();
    scene.flush_scene_arena(d, q);
    let renderer = ReferenceRenderer::new(d);
    let sky = |scene: &mut ComputePresenter, weather| {
        scene.upload_weather_map(d, q, 8, 8, &[weather; 64]);
        scene.reset_temporal_history();
        let (w, h, pixels) = scene.render_and_readback_hdr_buffer(d, q);
        let reference = renderer
            .render_presenter_scene(
                d,
                q,
                scene,
                &ReferenceConfig {
                    width: w,
                    height: h,
                    spp: 1,
                    max_bounces: 1,
                    ..ReferenceConfig::default()
                },
            )
            .expect("complete reference frame");
        [
            mean_rgb(&pixels, w, 24, 16, 40, 32)[1],
            mean_rgb(&reference.pixels, w, 24, 16, 40, 32)[1],
        ]
    };
    let clear = sky(&mut scene, WeatherTexel::clear());
    let overcast = sky(&mut scene, WeatherTexel::cumulus(1.0, 1.0));
    let recovered = sky(&mut scene, WeatherTexel::clear());
    for index in 0..2 {
        assert!(
            overcast[index] > 0.0 && overcast[index] < clear[index] * 0.75,
            "sun must be attenuated without losing ambient light: clear={clear:?}, overcast={overcast:?}"
        );
        assert!(
            (recovered[index] - clear[index]).abs() < 0.02 * clear[index],
            "cloud shadow persisted: clear={clear:?}, recovered={recovered:?}"
        );
    }
}

fn read_probe(presenter: &mut ComputePresenter, gpu: &TestGpu) -> cosmos_render::InteractionProbe {
    let submission = presenter.submit_interaction_probe(&gpu.device, &gpu.queue);
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            // The Vulkan runner measured 32.2 s on a cold scene.
            timeout: Some(std::time::Duration::from_secs(33)),
        })
        .unwrap();
    presenter.collect_interaction_probe(&gpu.device)
}

#[test]
fn compare_rotated_camera_rays_with_the_pick_history_and_reference() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut p = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 64);
    p.upload_material_palette(d, q, &water_and_scene_palette());
    p.set_temporal_upscaling_enabled(false);
    p.set_camera_origin(16, 15, 16);
    p.set_camera_offset(0.5, 0.5, 0.5);
    p.set_camera_fov_degrees(90.0);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    // Rotate local forward (-Z) to +Y and local up to +Z.
    p.set_camera_frame([half, 0.0, 0.0, half]);
    let mut cells = [0; CHUNK_VOLUME];
    cells[LocalPos::new(16, 20, 16).to_index()] = 3;
    let cube = S64Builder::new().build_for_chunk_material(&cells);
    p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &cube)
        .unwrap();
    p.flush_scene_arena(d, q);
    let hit = read_probe(&mut p, &gpu);
    assert_eq!(
        (hit.hit_x, hit.hit_y, hit.hit_z, hit.place_y),
        (16, 20, 16, 19)
    );
    let (_, _, primary) = p.render_and_readback_hdr_shaded(d, q);
    let reference = ReferenceRenderer::new(d)
        .render_presenter_scene(
            d,
            q,
            &p,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(2)
                .with_max_bounces(1),
        )
        .expect("complete reference frame");
    for rgb in [
        mean_rgb(&primary, 64, 31, 31, 33, 33),
        mean_rgb(&reference.pixels, 64, 31, 31, 33, 33),
    ] {
        assert!(
            rgb[0] > 12.0 && rgb[0] > 3.0 * rgb[2],
            "expected orange emitter, got {rgb:?}"
        );
    }
    p.set_frame_index(1);
    p.set_camera_offset(0.5, 0.5, 0.59);
    let (_, _, motion) = p.render_and_readback_motion(d, q);
    let centre = motion[32 * 64 + 32];
    // Up by 9 cm over a 9 m visible span, so the previous UV is 0.01 higher.
    assert!(
        centre[0].abs() < 1e-4 && (centre[1] + 0.01).abs() < 1e-4,
        "{centre:?}"
    );
}

#[test]
fn interaction_probe_picks_solid_through_water_and_stops_at_a_wall() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let format = wgpu::TextureFormat::Rgba16Float;
    let mut presenter = ComputePresenter::new(device, format, 64, 64);
    presenter.upload_material_palette(device, queue, &water_and_scene_palette());
    presenter.set_water_material_id(5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    let mut cells = [0; CHUNK_VOLUME];
    let at = |z| LocalPos::new(16, 16, z).to_index();
    cells[at(8)] = 1;
    cells[at(9)] = 5;
    for (origin, obstacle, expected_z, material) in [(12, 5, 8, 1), (10, 5, 8, 1), (12, 2, 10, 2)] {
        cells[at(10)] = obstacle;
        let chunk = S64Builder::new().build_for_chunk_material(&cells);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &chunk)
            .unwrap();
        presenter.flush_scene_arena(device, queue);
        presenter.set_camera_origin(16, 16, origin - 32);
        let hit = read_probe(&mut presenter, &gpu);
        assert_ne!(hit.has_hit, 0);
        assert_eq!((hit.hit_x, hit.hit_y, hit.hit_z), (16, 16, expected_z - 32));
        assert_eq!(hit.place_z, hit.hit_z + 1);
        for (actual, expected) in hit.hit_offset.into_iter().zip([0.5, 0.5, 1.0]) {
            assert!((actual - expected).abs() < 0.001, "{hit:?}");
        }
        assert_eq!(hit.material, material);
        assert_eq!(hit.dynamic_body_id(), None);
    }

    // A half-metre rotated block over the wall has local voxel (0,0,0).
    // Its world-space face is at z = -20.25 and its stable ID needs both words.
    let id = 0x1234_5678_9abc_def0;
    let mut cube = [0; CHUNK_VOLUME];
    cube[0] = 1;
    let rot = std::f32::consts::FRAC_1_SQRT_2;
    let transform =
        cosmos_render::DynamicBodyTransform::new([16.25, 16.25, -20.25], [0.0, rot, 0.0, rot])
            .with_scale(0.5);
    presenter
        .upsert_dynamic_body_chunks(
            id,
            transform,
            cosmos_render::DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &cube)],
        )
        .unwrap();
    presenter.flush_dynamic_bodies(device, queue);
    let hit = read_probe(&mut presenter, &gpu);
    assert_eq!(hit.dynamic_body_id(), Some(id));
    assert_eq!((hit.hit_x, hit.hit_y, hit.hit_z), (16, 16, -21));
    assert_eq!(hit.place_z, -20);
    for (actual, expected) in hit.hit_offset.into_iter().zip([0.5, 0.5, 0.75]) {
        assert!((actual - expected).abs() < 0.001, "{hit:?}");
    }
}

#[test]
fn water_probe_crosses_an_absent_chunk_to_reach_each_resident_lod() {
    use cosmos_render::S64Lod;

    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(d, q, &water_and_scene_palette());
    presenter.set_water_material_id(5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_offset(0.5, 0.5, 0.5);

    // Both coordinates hash to slot 189 in the initial 256-slot arena.
    // The intervening chunk is absent, so the ray must also cache a miss.
    let near = ChunkCoord { x: 0, y: 0, z: -15 };
    let far = ChunkCoord { z: -17, ..near };
    let mut builder = S64Builder::new();
    let water = builder.build_for_chunk_material(&[5; CHUNK_VOLUME]);
    presenter.upsert_chunk_s64(near, &water).unwrap();
    let mut bank = [0; CHUNK_VOLUME];
    for (i, material) in bank.iter_mut().enumerate() {
        let p = LocalPos::from_index(i);
        // A mixed leaf at the front, with different materials across
        // the two high octants and both halves of each packed word.
        if p.z < 30 {
            *material = if p.x < 16 { 1 } else { 2 };
        }
    }
    for lod in [S64Lod::L2, S64Lod::L1, S64Lod::L0] {
        let terrain = builder.build_for_chunk_lod(&bank, lod);
        presenter.upsert_chunk_s64(far, &terrain).unwrap();
        presenter.flush_scene_arena(d, q);
        for x in [0, 1, 6, 7, 16, 17, 30, 31] {
            let eye = near.to_world_pos(LocalPos::new(x, 19, 2));
            let base = far.to_world_pos(LocalPos::new(x, 19, 0));
            let scene = presenter.scene_arena_mut().arena().view();
            let (z, mat) = (base.z..eye.z)
                .rev()
                .find_map(|z| {
                    let mat = scene.sample([eye.x, eye.y, z]).material;
                    (mat != 0 && mat != 5).then_some((z, mat))
                })
                .expect("the CPU ray reaches the far bank");
            presenter.set_camera_origin(eye.x as i32, eye.y as i32, eye.z as i32);
            let hit = read_probe(&mut presenter, &gpu);
            assert_ne!(hit.has_hit, 0, "{lod:?} x={x}");
            assert_eq!(
                (hit.hit_x, hit.hit_y, hit.hit_z, hit.material),
                (i32::from(x), 19, z as i32, u32::from(mat)),
                "{lod:?} x={x}"
            );
            assert_eq!(hit.place_z, hit.hit_z + 1);
        }
        assert!(presenter.remove_chunk_s64(far));
        presenter.flush_scene_arena(d, q);
        assert_eq!(read_probe(&mut presenter, &gpu).has_hit, 0);
    }
}

#[test]
fn windy_water_keeps_its_phase_when_the_planet_moves_to_the_origin() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(d, q, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_sun_direction(0.0, 0.8, 0.6);
    presenter.set_camera_angles(0.0, -0.85);
    presenter.set_time_s(1.25);
    let mut tank = [0u16; CHUNK_VOLUME];
    for (index, material) in tank.iter_mut().enumerate() {
        *material = match LocalPos::from_index(index).y {
            0..=5 => 1,
            6..=8 => 5,
            _ => 0,
        };
    }
    let chunk = S64Builder::new().build_for_chunk_material(&tank);
    let mut surface = |y: i32, crosswind: f32, gravity: f32| {
        let altitude = y * 32;
        presenter.set_atmosphere(PlanetAtmosphereConfig {
            // 156 chunks put sea level eight metres above the chunk base.
            planet_center_m: [0, i64::from(altitude) - 4992, 0],
            wind_velocity_m_s: [14.0, 0.0, crosswind],
            surface_gravity_m_s2: gravity,
            ..PlanetAtmosphereConfig::earth_like()
        });
        presenter.set_camera_origin(16, altitude + 14, -10);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y, z: -1 }, &chunk)
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.reset_temporal_history();
        presenter.render_and_readback_hdr_buffer(d, q).2
    };
    let gravity = PlanetAtmosphereConfig::earth_like().surface_gravity_m_s2;
    let displaced = surface(0, 6.0, gravity);
    let centred = surface(156, 6.0, gravity);
    let mean_change = |pixels: &[[f32; 4]], other: &[[f32; 4]]| {
        let error: f32 = pixels
            .iter()
            .zip(other)
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .sum();
        error / (3 * pixels.len()) as f32
    };
    // Allow half-float quantisation and sub-millimetre differences in ray hits.
    let mean = mean_change(&displaced, &centred);
    assert!(mean < 0.002, "translated water RGB error {mean}");
    // A one-centimetre-per-second breeze change must not move crests
    // kilometres around the planet. Gravity changes their speed at fixed time.
    let breeze = mean_change(&surface(156, 6.01, gravity), &centred);
    let slower = mean_change(&surface(156, 6.0, gravity * 0.5), &centred);
    assert!(
        breeze < 0.002 && slower > breeze * 5.0,
        "wind error {breeze}, gravity response {slower}"
    );

    // At x = 16 the eye is 64 m from the centre in X, where rounding
    // rebases the 128 m ripple tile. Get close enough to resolve ripples.
    presenter.set_atmosphere(PlanetAtmosphereConfig {
        planet_center_m: [-48, 0, 0],
        wind_velocity_m_s: [4.0, 0.0, 3.0],
        ..PlanetAtmosphereConfig::earth_like()
    });
    presenter.set_camera_origin(16, 156 * 32 + 9, -10);
    let [left, right, moved] = [-0.00001, 0.00001, 0.05].map(|x| {
        presenter.set_camera_offset(x, 0.25, 0.5);
        presenter.reset_temporal_history();
        presenter.render_and_readback_hdr_buffer(d, q).2
    });
    let seam = mean_change(&left, &right);
    let ripple = mean_change(&right, &moved);
    // The 20 micrometre crossing must produce a fraction of the change
    // from advancing 5 cm, about one full wavelength of the third band.
    assert!(seam < 0.1 * ripple, "tile seam {seam}, ripple {ripple}");

    // At the same point and time, turn the 5 m/s wind through a right
    // angle. Both headings must drive waves and change the reflection.
    let [across, calm] = [[-3.0, 0.0, 4.0], [0.0; 3]].map(|wind| {
        presenter.set_wind_velocity(wind);
        presenter.reset_temporal_history();
        presenter.render_and_readback_hdr_buffer(d, q).2
    });
    let along = mean_change(&moved, &calm);
    let turned = mean_change(&across, &calm);
    let rotation = mean_change(&moved, &across);
    // Compare with the change over one ripple, ignoring seam noise.
    assert!(
        along.min(turned).min(rotation) > seam.max(0.1 * ripple),
        "wind response {along}, {turned}, rotation {rotation}, seam {seam}, ripple {ripple}"
    );
}

fn layered_water(gpu: &TestGpu) -> (ComputePresenter, cosmos_render::material_gpu::LiquidLayers) {
    let mut palette = water_and_scene_palette();
    let layers = cosmos_render::material_gpu::LiquidLayers::append(&mut palette, 5);
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter.set_temporal_upscaling_enabled(false);
    (presenter, layers)
}

#[test]
fn partial_liquids_preserve_radial_surfaces_and_only_water_allows_mining_through_them() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (mut presenter, layers) = layered_water(&gpu);
    let mut tank = [0u16; CHUNK_VOLUME];
    tank[LocalPos::new(16, 16, 14).to_index()] = 3;
    tank[LocalPos::new(14, 16, 16).to_index()] = 3;
    for level in [1, 128, 254] {
        tank[LocalPos::new(16, 16, 16).to_index()] = layers.material(level);
        let chunk = S64Builder::new().build_for_chunk_material(&tank);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
            .unwrap();
        presenter.flush_scene_arena(d, q);
        let height = cosmos_core::voxel::decode_liquid_fraction(level) as f32;
        for axis in 0..3 {
            let mut origin = [16; 3];
            origin[if axis == 2 { 0 } else { 2 }] = 18;
            presenter.set_camera_origin(origin[0], origin[1], origin[2]);
            presenter.set_camera_angles(
                if axis == 2 {
                    -std::f32::consts::FRAC_PI_2
                } else {
                    0.0
                },
                0.0,
            );
            for direction in [-1_i64, 1] {
                let mut centre = [16; 3];
                centre[axis] -= direction * 5000;
                presenter.set_atmosphere(PlanetAtmosphereConfig {
                    planet_center_m: centre,
                    ..PlanetAtmosphereConfig::earth_like()
                });
                // The same layer is targetable as a non-water liquid, and
                // transparent to the mining probe when registered as water.
                for (water, h, expected) in [
                    (0, height - 0.001, 5),
                    (0, height + 0.001, 3),
                    (5, height - 0.001, 3),
                ] {
                    presenter.set_water_material_id(water);
                    let mut offset = [0.5; 3];
                    offset[axis] = if direction > 0 { h } else { 1.0 - h };
                    presenter.set_camera_offset(offset[0], offset[1], offset[2]);
                    let probe = read_probe(&mut presenter, &gpu);
                    assert_eq!(
                        probe.material, expected,
                        "axis={axis}, direction={direction}, fill={level}, h={h}"
                    );
                }
            }
        }
    }
}

fn crystal_palette() -> (
    cosmos_core::material::MaterialRegistry,
    Vec<MaterialGpu>,
    u16,
) {
    let registry = cosmos_core::material::MaterialRegistry::from_toml_str(include_str!(
        "../../assets/materials.toml"
    ))
    .unwrap();
    let mut palette = cosmos_render::material_gpu::build_material_palette(&registry);
    let emitter = u16::try_from(palette.len()).unwrap();
    palette.push(MaterialGpu {
        albedo_roughness: [1.0, 1.0, 1.0, 0.95],
        metallic_emission_opacity_ior: [0.0, 8.0, 1.0, 1.5],
        absorption_subsurface: [0.0; 4],
        subsurface_color_pad: [0.0; 4],
    });
    (registry, palette, emitter)
}

fn crystal_presenter(
    gpu: &TestGpu,
    palette: &[MaterialGpu],
    width: u32,
    height: u32,
) -> ComputePresenter {
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, width, height);
    presenter.upload_material_palette(d, q, palette);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_camera_origin(16, 16, 17);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(60.0);
    presenter.set_sun_direction(0.0, -1.0, 0.0);
    presenter
}

fn assert_glass_attenuation(
    light: [f32; 3],
    thin: [f32; 3],
    thick: [f32; 3],
    opaque: [f32; 3],
    glass: MaterialGpu,
) {
    for c in 0..3 {
        let attenuation = (-2.0 * glass.absorption_subsurface[c]).exp();
        assert!(
            light[c] > 1.0 && thin[c] / light[c] > 0.75 && thin[c] / light[c] < 0.99,
            "glass entry and exit: {thin:?} vs {light:?}"
        );
        assert!(
            (thick[c] / thin[c] - attenuation).abs() < 0.05,
            "two extra metres: {thick:?} vs {thin:?}"
        );
        assert!(opaque[c] < 0.1 * light[c], "opaque panel: {opaque:?}");
    }
}

#[test]
fn glass_and_ice_transmit_a_displaced_image_but_remain_solid_to_the_probe() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, palette, emitter) = crystal_palette();
    let glass = registry.id_of("glass").unwrap();
    let ice = registry.id_of("ice").unwrap();
    let panel = registry.id_of("solar_panel").unwrap();
    let backing = registry.id_of("coal").unwrap();
    let liquid = registry.id_of("water").unwrap();
    let mut presenter = crystal_presenter(&gpu, &palette, 48, 24);
    let renderer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(48, 24)
        .with_spp(8)
        .with_max_bounces(5);
    let mut builder = S64Builder::new();
    let mut cells = [0; CHUNK_VOLUME];
    let mut sample = |material, start: u8, end_x: u8, water: std::ops::Range<u8>| {
        for (i, cell) in cells.iter_mut().enumerate() {
            let p = LocalPos::from_index(i);
            *cell = if p.z == 8 {
                if p.x < 21 { emitter } else { backing }
            } else if water.contains(&p.z) {
                liquid
            } else if (start..=14).contains(&p.z) && p.x < end_x {
                material
            } else {
                0
            };
        }
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.reset_temporal_history();
        let (w, _, live) = presenter.render_and_readback_hdr_buffer(d, q);
        if material != 0 {
            let probe = read_probe(&mut presenter, &gpu);
            assert_eq!(
                (probe.hit_z, probe.place_z, probe.material),
                (14, 15, u32::from(material))
            );
        }
        let traced = renderer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        assert!(traced.all_finite());
        [20..28, 35..36, 38..39].map(|x| {
            [
                mean_rgb(&live, w, x.start, 9, x.end, 15),
                mean_rgb(&traced.pixels, w, x.start, 9, x.end, 15),
            ]
        })
    };
    let [clear, edge, _] = sample(0, 14, 32, 0..0);
    let [pane, _, _] = sample(glass, 14, 32, 0..0);
    let [slab, shifted, beyond] = sample(glass, 12, 32, 0..0);
    let [_, _, internal] = sample(glass, 12, 19, 0..0);
    let [frozen, _, _] = sample(ice, 14, 32, 0..0);
    let [opaque, _, _] = sample(panel, 14, 32, 0..0);
    let [below, _, _] = sample(ice, 14, 32, 12..14);
    let [above, _, _] = sample(ice, 14, 32, 15..20);
    for i in 0..2 {
        let light = clear[i];
        let thin = pane[i];
        let thick = slab[i];
        let blue_ice = frozen[i];
        assert_glass_attenuation(light, thin, thick, opaque[i], palette[usize::from(glass)]);
        assert!(
            blue_ice[0] > 0.1 * light[0]
                && blue_ice[2] > blue_ice[0] * 1.1
                && blue_ice[2] < thin[2],
            "ice, renderer {i}: {blue_ice:?}"
        );
        for mixed in [below[i], above[i]] {
            assert!(
                mixed[2] > 0.1 * light[2]
                    && mixed[0] < blue_ice[0] * 0.65
                    && mixed[2] > 2.0 * mixed[0],
                "water/ice, renderer {i}: {mixed:?} vs {blue_ice:?}"
            );
        }
        // Terminating the slab at x=19 sends the x=38 ray into its side
        // above the critical angle. It must turn back to the bright half.
        assert!(
            internal[i][0] > 0.5 * light[0],
            "internal reflection: {internal:?}"
        );
        // At x=35 the unbent ray lands at x=21.2. Refraction through
        // three metres of glass shifts it to x=20.6 on the bright side.
        assert!(
            edge[i][0] < 0.2 * light[0]
                && shifted[i][0] > 0.5 * light[0]
                && beyond[i][0] < 0.2 * light[0],
            "edge: {:?} -> {:?} -> {:?}",
            edge[i],
            shifted[i],
            beyond[i]
        );
    }
}

#[test]
fn transparent_terrain_tracks_streamed_chunks_and_palette_changes() {
    use cosmos_render::S64Lod;

    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, palette, _) = crystal_palette();
    let glass = registry.id_of("glass").unwrap();
    let panel = registry.id_of("solar_panel").unwrap();
    let mut p = crystal_presenter(&gpu, &palette, 16, 16);
    let mut cells = [0; CHUNK_VOLUME];
    let pane = LocalPos::new(16, 16, 14).to_index();
    cells[pane] = glass;
    let mut builder = S64Builder::new();
    let clear = builder.build_for_chunk_material(&cells);
    cells[pane] = panel;
    let opaque = builder.build_for_chunk_material(&cells);
    let near = ChunkCoord { x: 0, y: 0, z: 0 };
    let far = ChunkCoord { x: 1, ..near };
    let check = |presenter: &mut ComputePresenter, hit, crystals| {
        presenter.flush_scene_arena(d, q);
        let probe = read_probe(presenter, &gpu);
        assert_eq!(probe.material, u32::from(hit));
        if d.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            let passes = presenter.profile_pass_timings(d, q, 1);
            assert!(passes.iter().any(|(name, _)| name == "raymarch"));
            assert_eq!(passes.iter().any(|(name, _)| name == "crystal"), crystals);
        }
    };

    p.upsert_chunk_s64(near, &opaque).unwrap();
    check(&mut p, panel, false);
    for lod in [S64Lod::L2, S64Lod::L1, S64Lod::L0] {
        p.upsert_chunk_s64(near, &clear.to_lod(lod)).unwrap();
        check(&mut p, glass, true);
        p.upsert_chunk_s64(near, &opaque).unwrap();
        check(&mut p, panel, false);
    }
    // Reclassify an off-axis pane without changing its voxel id.
    p.upsert_chunk_s64(far, &clear).unwrap();
    check(&mut p, panel, true);
    let mut changed = palette.clone();
    changed[usize::from(glass)] = palette[usize::from(panel)];
    p.upload_material_palette(d, q, &changed);
    check(&mut p, panel, false);
    p.upload_material_palette(d, q, &palette);
    check(&mut p, panel, true);
    assert!(p.remove_chunk_s64(far));
    check(&mut p, panel, false);
}

#[test]
fn covered_glacier_receives_side_light_only_through_an_opening() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, mut palette, _) = crystal_palette();
    let ice = registry.id_of("ice").unwrap();
    let baffle = registry.id_of("coal").unwrap();
    palette[usize::from(baffle)].albedo_roughness = [0.0, 0.0, 0.0, 1.0];
    let mut presenter = crystal_presenter(&gpu, &palette, 32, 32);
    // The sunlight and zenith rays run into the cap in each scene.
    // A black screen behind the eye excludes a reflected sky image.
    presenter.set_sun_direction(0.0, 0.8, -0.6);
    let renderer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(32, 32)
        .with_spp(8)
        .with_max_bounces(4);
    let mut builder = S64Builder::new();
    let mut sample = |aperture: std::ops::Range<u8>| {
        let cells = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
            let p = LocalPos::from_index(i);
            if p.y <= 18
                && (p.z == 22
                    || p.z == 8
                    || p.y == 12
                    || p.x == 8
                    || p.x == 24
                    || (p.y == 18 && (p.z < 15 || !aperture.contains(&p.x))))
            {
                baffle
            } else if (9..15).contains(&p.z) {
                ice
            } else {
                0
            }
        });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.reset_temporal_history();
        let (w, _, live) = presenter.render_and_readback_hdr_buffer(d, q);
        let reference = renderer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        assert!(reference.all_finite());
        [
            mean_rgb(&live, w, 10, 10, 22, 22),
            mean_rgb(&reference.pixels, w, 10, 10, 22, 22),
        ]
    };
    let sealed = sample(0..0);
    // The central strip at x = 16 covers the bisector above the eye.
    // Mirrored openings admit the same solid angle of lateral skylight.
    let left = sample(8..16);
    let right = sample(17..25);
    let open = sample(8..25);
    for ((dark, lit), (l, r)) in sealed
        .into_iter()
        .zip(open)
        .zip(left.into_iter().zip(right))
    {
        for slit in [l, r] {
            assert!(
                slit[2] > dark[2] + 0.01 && slit[2] < lit[2],
                "sealed {dark:?}, side {slit:?}, open {lit:?}"
            );
        }
        assert!(
            (l[2] - r[2]).abs() < 0.1 * lit[2],
            "left {l:?}, right {r:?}, open {lit:?}"
        );
        assert!(lit[2] > 0.02 && lit[2] > lit[0], "glacier tint {lit:?}");
        assert!(dark[2] < 0.1 * lit[2], "sealed {dark:?}, exposed {lit:?}");
    }
}

#[test]
fn glacier_skylight_tracks_neighbouring_terrain_and_its_optics() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, mut palette, _) = crystal_palette();
    let ice = registry.id_of("ice").unwrap();
    let glass = registry.id_of("glass").unwrap();
    let baffle = registry.id_of("coal").unwrap();
    palette[usize::from(baffle)].albedo_roughness = [0.0, 0.0, 0.0, 1.0];
    let mut p = crystal_presenter(&gpu, &palette, 37, 35);
    p.set_camera_origin(16, 30, 17);
    p.set_sun_direction(0.0, 0.8, -0.6);
    // The overhang blocks the zenith probe above the vertical ice.
    // Only the opening in the neighbouring chunk admits skylight.
    let mut builder = S64Builder::new();
    let chamber = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
        let cell = LocalPos::from_index(i);
        if matches!(cell.z, 7 | 22)
            || matches!(cell.x, 8 | 24)
            || cell.y == 25
            || (cell.y == 31 && cell.z < 15)
        {
            baffle
        } else if (8..15).contains(&cell.z) {
            ice
        } else {
            0
        }
    });
    let here = ChunkCoord { x: 0, y: 0, z: 0 };
    let roof = ChunkCoord { y: 1, ..here };
    p.upsert_chunk_s64(here, &builder.build_for_chunk_material(&chamber))
        .unwrap();
    let roof_cells = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
        if LocalPos::from_index(i).y == 0 {
            glass
        } else {
            0
        }
    });
    let pane = builder.build_for_chunk_material(&roof_cells);
    let radiance = |presenter: &mut ComputePresenter| {
        presenter.flush_scene_arena(d, q);
        // Hold the view and the reflection sample fixed, even after an edit.
        presenter.reset_temporal_history();
        presenter.set_frame_index(1);
        let (w, _, pixels) = presenter.render_and_readback_hdr_lit(d, q);
        mean_rgb(&pixels, w, 13, 14, 24, 21)[2]
    };
    let open = radiance(&mut p);
    assert!(open > 0.02, "open skylight {open}");
    let check = |presenter: &mut ComputePresenter, target: f32| {
        for _ in 0..2 {
            let value = radiance(presenter);
            assert!((value - target).abs() < open * 0.01, "{value} vs {target}");
        }
    };
    check(&mut p, open);
    let mut opaque = palette.clone();
    opaque[usize::from(glass)] = palette[usize::from(baffle)];
    p.upload_material_palette(d, q, &opaque);
    check(&mut p, open);
    p.upsert_chunk_s64(roof, &pane).unwrap();
    check(&mut p, 0.0);
    p.upload_material_palette(d, q, &palette);
    let filtered = radiance(&mut p);
    assert!(
        filtered > 0.5 * open && filtered < open,
        "{filtered} vs {open}"
    );
    check(&mut p, filtered);
    p.upload_material_palette(d, q, &opaque);
    check(&mut p, 0.0);
    assert!(p.remove_chunk_s64(roof));
    check(&mut p, open);
    p.set_sun_direction(0.0, -1.0, 0.0);
    let night = radiance(&mut p);
    assert!(night < 0.25 * open, "night {night}, daylight {open}");
    p.set_sun_direction(0.0, 0.8, -0.6);
    check(&mut p, open);
}

#[test]
fn queued_crystal_paths_match_direct_rays_across_pages_in_air_and_water() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, palette, emitter) = crystal_palette();
    let ice = registry.id_of("ice").unwrap();
    let glass = registry.id_of("glass").unwrap();
    let water = registry.id_of("water").unwrap();
    let rock = registry.id_of("coal").unwrap();
    // 177,097 unjittered pixels cross a page boundary in air and two
    // underwater. Both dimensions leave a partial tile.
    let (width, height) = (433, 409);
    let mut presenter = crystal_presenter(&gpu, &palette, width, height);
    presenter.set_quality(QualityTier::HIGH);
    presenter.set_water_material_id(u32::from(water));
    presenter.set_sun_direction(0.0, 0.8, 0.6);
    let mut builder = S64Builder::new();
    let mut render = |medium, hidden| {
        let cells = std::array::from_fn(|i| {
            let p = LocalPos::from_index(i);
            match p.z {
                // A single full crystal leaf selects the queue. The opaque
                // wall hides it from both the camera and the light paths.
                0..=3 if p.x < 4 && p.y < 4 => hidden,
                8 if p.x < 20 => emitter,
                8 => rock,
                14 if p.x < 16 => ice,
                11 | 14 => glass,
                15..=20 => medium,
                _ => 0,
            }
        });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(device, queue);
        presenter.reset_temporal_history();
        presenter.set_frame_index(1);
        let (w, h, pixels) = presenter.render_and_readback_hdr_lit(device, queue);
        assert_eq!((w, h), (width, height));
        pixels
    };
    for medium in [0, water] {
        let direct = render(medium, rock);
        let queued = render(medium, ice);
        assert!(
            direct.iter().any(|p| p[2] > 1.0),
            "missing light through the panes"
        );
        for (i, (a, b)) in direct.iter().zip(queued).enumerate() {
            // Allow two binary16 rounding steps when kernels contract
            // floating-point expressions differently.
            for c in 0..3 {
                assert!(
                    (a[c] - b[c]).abs() <= a[c].max(0.01) / 512.0,
                    "medium {medium}, pixel {i}, direct {a:?}, queued {b:?}"
                );
            }
        }
    }
}

#[test]
fn disc_refraction_through_clear_glass_matches_the_reference() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, palette, _) = crystal_palette();
    let mut presenter = crystal_presenter(&gpu, &palette, 49, 49);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter.set_sun_direction(0.0, 0.0, -1.0);
    let tracer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(49, 49)
        .with_spp(32)
        .with_max_bounces(3);
    let mut builder = S64Builder::new();
    let mut sample = |material| {
        let cells = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
            if LocalPos::from_index(i).z == 14 {
                material
            } else {
                0
            }
        });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.reset_temporal_history();
        let (w, h, live) = presenter.render_and_readback_hdr_buffer(d, q);
        let reference = tracer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        // Integrate over the footprint of the unresolved disc and its displaced image.
        [
            central_luminance(&live, w, h),
            central_luminance(&reference.pixels, w, h),
        ]
    };
    let clear = sample(0);
    let through = sample(registry.id_of("glass").unwrap());
    let opaque = sample(registry.id_of("solar_panel").unwrap());
    for i in 0..2 {
        // Two near-normal Fresnel losses of ~4% and 1 m of absorption.
        // Allow for the finite number of sampled reflection events.
        assert!(
            clear[i] > 10.0 && (0.65..1.1).contains(&(through[i] / clear[i])),
            "solar transmission {through:?} vs {clear:?}"
        );
        assert!(
            opaque[i] < clear[i] * 0.05,
            "opaque backing {opaque:?} vs {clear:?}"
        );
    }
}

#[test]
fn temporal_crystal_paths_keep_the_ice_glass_seam_in_air_and_water() {
    use cosmos_render::{QualityTier, RenderScale};

    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, palette, _) = crystal_palette();
    let liquid = registry.id_of("water").unwrap();
    let glass = registry.id_of("glass").unwrap();
    let ice = registry.id_of("ice").unwrap();
    let mut presenter = crystal_presenter(&gpu, &palette, 48, 48);
    // The seam intersects the centre pixel of an odd-sized image. Keep
    // the whole image inside Snell's window even from the submerged eye.
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    // The sun at the nadir leaves a constant night sky behind the panes.
    let mut builder = S64Builder::new();
    // At 37 pixels and 60 degrees the centres of adjacent pixels are
    // 8 cm apart on the near sheet and 30 cm apart on the distant one.
    // The latter exercises the projected footprint beyond the 25 cm limit.
    // Start underwater with a thin sheet. The first frame initializes
    // reflection history before any above-water frame could supply a queue.
    for (medium, pane) in [(liquid, 14), (0, 14), (0, 7), (liquid, 7)] {
        // The nearby sheet stays in the workgroup. The distant slab
        // fills a four-metre leaf and sends the same phases to the queue.
        let start = if pane == 7 { 4 } else { pane };
        let cells = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
            let p = LocalPos::from_index(i);
            match p.z {
                z if (start..=pane).contains(&z) && p.x < 16 => ice,
                z if (start..=pane).contains(&z) => glass,
                z if z > pane && z <= 20 => medium,
                _ => 0,
            }
        });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(device, queue);
        let sample = |p: &mut ComputePresenter| {
            let (w, h, pixels) = p.render_and_readback_hdr_buffer(device, queue);
            assert_eq!((w, h), (37, 37));
            assert!(
                pixels
                    .iter()
                    .all(|p| p[..3].iter().all(|v| v.is_finite() && *v > 0.0))
            );
            // Track colour at the exact columns on either side of the seam
            // and in the partial tiles. Integrate brightness over two quads:
            // the subpixel shift changes the path length near the edge.
            let tint = [0, w / 2 - 1, w / 2 + 1, w - 1].map(|x| {
                let [r, _, b] = mean_rgb(&pixels, w, x, 0, x + 1, h);
                r / b
            });
            let bands =
                [0, w / 2 - 4, w / 2 + 1, w - 4].map(|x| mean_rgb(&pixels, w, x, 0, x + 4, h));
            (tint, bands)
        };
        if presenter.output_dimensions() != (48, 48) {
            presenter.resize(device, 48, 48);
        }
        presenter.set_render_scale(device, RenderScale::new(37.0 / 48.0));
        presenter.set_temporal_upscaling_enabled(false);
        let (tint, full) = sample(&mut presenter);
        assert!(tint[1] < tint[2] * 0.85, "lost ice tint {tint:?}");
        presenter.set_temporal_upscaling_enabled(true);
        // Exercise mixed single/paired tiles, the six positions of a
        // wide group, and the first paired frame after each reduction.
        for (tier, steps, phases) in [
            (QualityTier::STANDARD, 0, 4),
            (QualityTier::HIGH, 0, 4),
            (QualityTier::HIGH, 5, 4),
            (QualityTier::HIGH, 10, 6),
        ] {
            presenter.set_quality(tier);
            if steps == 0 {
                presenter.reset_temporal_history();
            } else {
                common::reduce_sampling(&mut presenter, device, queue, 37, 37, steps);
            }
            for phase in 1..=phases + u32::from(steps != 0) {
                if phase > phases {
                    presenter.set_render_scale(device, RenderScale::new(0.5));
                }
                presenter.set_frame_index(phase);
                let (colour, sampled) = sample(&mut presenter);
                for (a, b) in colour
                    .iter()
                    .zip(&tint)
                    .chain(sampled.iter().flatten().zip(full.iter().flatten()))
                {
                    // Match the temporal water test's tenth-of-a-stop tolerance.
                    assert!(
                        (a / b).log2().abs() < 0.1,
                        "pane {pane} medium {medium} {tier:?} steps {steps} phase {phase}: {colour:?} vs {tint:?}, {sampled:?} vs {full:?}"
                    );
                }
            }
        }
    }
}

// Half a metre above a black-backed sheet. The central rays have an
// incidence cosine near 1/8, where Schlick overestimates the ice return.
fn grazing_sheet(
    gpu: &TestGpu,
    palette: &mut [MaterialGpu],
    emitter: u16,
    backing: u16,
) -> ComputePresenter {
    // A smooth source keeps the incident light independent of its footprint.
    palette[usize::from(emitter)].albedo_roughness[3] = 0.15;
    palette[usize::from(backing)].albedo_roughness = [0.0, 0.0, 0.0, 1.0];
    let mut presenter = crystal_presenter(gpu, palette, 48, 64);
    presenter.set_camera_origin(16, 16, 29);
    presenter.set_camera_angles(0.0, -0.125_f32.asin());
    presenter
}

#[test]
fn reflected_panes_keep_both_bounces_across_queue_pages() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, mut palette, red) = crystal_palette();
    let glass = registry.id_of("glass").unwrap();
    palette[usize::from(red)].albedo_roughness = [1.0, 0.0, 0.0, 0.15];
    let blue = u16::try_from(palette.len()).unwrap();
    palette.push(MaterialGpu {
        albedo_roughness: [0.0, 0.0, 1.0, 0.15],
        ..palette[usize::from(red)]
    });

    // The eye faces the blue lamp through glass. Its reflection reaches
    // the red lamp through the opposite pane. Only a second reflection
    // can carry blue light into the raw specular buffer.
    let cells = std::array::from_fn(|i| match LocalPos::from_index(i).z {
        13 => blue,
        14 | 20 => glass,
        21 => red,
        _ => 0,
    });
    // 401 × 391 samples span pages even with only one continuing
    // lobe per pixel. The last strip and workgroup are both partial.
    let mut p = crystal_presenter(&gpu, &palette, 803, 783);
    p.upsert_chunk_s64(
        ChunkCoord { x: 0, y: 0, z: 0 },
        &S64Builder::new().build_for_chunk_material(&cells),
    )
    .unwrap();
    p.flush_scene_arena(device, queue);
    let mut sample = |tier| {
        p.set_quality(tier);
        p.reset_temporal_history();
        let (w, h, raw) = p.render_and_readback_reflect_raw(device, queue);
        assert_eq!((w, h), (401, 391));
        assert!(
            raw.iter()
                .all(|px| px[3] > 0.0 && px.iter().all(|v| v.is_finite()))
        );
        // Over 90% of the pixels must see red through the pane. This
        // alone requires more than the 137,600 slots in one page.
        assert!(raw.iter().filter(|px| px[0] > 0.1).count() * 10 > raw.len() * 9);
        mean_rgb(&raw, w, w / 2 - 8, h / 2 - 8, w / 2 + 8, h / 2 + 8)
    };
    let one = sample(QualityTier::STANDARD);
    let two = sample(QualityTier::HIGH);
    let pane = palette[usize::from(glass)];
    let n = pane.metallic_emission_opacity_ior[3];
    let sigma = pane.absorption_subsurface;
    // Near normal incidence the extra reflection contributes F0. Both
    // lamps traverse one metre of glass, at different wavelengths.
    let ratio = ((n - 1.0) / (n + 1.0)).powi(2) * (sigma[0] - sigma[2]).exp();
    assert!(one[0] > 0.1 && one[2] < 1e-4, "{one:?}");
    assert!((one[0] - two[0]).abs() < 1e-3, "{one:?} vs {two:?}");
    assert!(
        (two[2] / two[0] - ratio).abs() < 0.005,
        "{two:?} vs {ratio}"
    );
}

#[test]
fn reflected_light_crosses_a_second_pane_before_reaching_the_emitter() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, mut palette, source) = crystal_palette();
    let black = registry.id_of("coal").unwrap();
    let glass = registry.id_of("glass").unwrap();
    let ice = registry.id_of("ice").unwrap();
    // The direct eye ray cannot see the emitter. A vertical pane
    // separates it from the horizontal sheet in the reflection.
    let mut p = grazing_sheet(&gpu, &mut palette, source, black);
    p.set_quality(QualityTier::HIGH);
    let tracer = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(48, 64)
        .with_spp(32)
        .with_max_bounces(3);
    let mut builder = S64Builder::new();
    let mut sample = |pane, depth: u8| {
        let cells = std::array::from_fn(|i| {
            let cell = LocalPos::from_index(i);
            match cell.y {
                14 | 30 => black,
                15 => glass,
                _ if cell.z == 6 => source,
                _ if (17 - depth..17).contains(&cell.z) => pane,
                _ => 0,
            }
        });
        p.upsert_chunk_s64(
            ChunkCoord { x: 0, y: 0, z: 0 },
            &builder.build_for_chunk_material(&cells),
        )
        .unwrap();
        p.flush_scene_arena(device, queue);
        p.reset_temporal_history();
        let (w, _, raw) = p.render_and_readback_reflect_raw(device, queue);
        let reference = tracer
            .render_presenter_scene(device, queue, &p, &config)
            .unwrap();
        assert!(reference.all_finite());
        let measured = mean_rgb(&raw, w, 4, 14, 20, 18);
        let expected = mean_rgb(&reference.pixels, 48, 9, 29, 40, 36);
        for c in 0..3 {
            // The half-resolution band has 64 GGX samples and the
            // corresponding reference band has 6944 Fresnel draws.
            assert!(
                (expected[c] - measured[c]).abs() < 0.25,
                "pane {pane}, depth {depth}: {measured:?} vs {expected:?}"
            );
        }
        measured
    };
    let open = sample(0, 0);
    let thin = sample(glass, 1);
    let thick = sample(glass, 3);
    let blocked = sample(black, 1);
    assert_glass_attenuation(open, thin, thick, blocked, palette[usize::from(glass)]);
    let frozen = sample(ice, 1);
    assert!(frozen[0] < frozen[2] && frozen[2] < thin[2], "{frozen:?}");
}

#[test]
fn ice_and_glass_reflect_near_and_distant_light_once_at_grazing_incidence() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, mut palette, emitter) = crystal_palette();
    let backing = registry.id_of("coal").unwrap();
    let mut presenter = grazing_sheet(&gpu, &mut palette, emitter, backing);
    let radiance = palette[usize::from(emitter)].metallic_emission_opacity_ior[1];
    let tracer = ReferenceRenderer::new(device);
    // One interface event followed by either the emitter or black backing.
    let config = ReferenceConfig::default()
        .with_resolution(48, 64)
        .with_spp(64)
        .with_max_bounces(1);
    for pane in ["ice", "glass"] {
        let id = registry.id_of(pane).unwrap();
        let nearby = pane == "ice";
        if !nearby {
            // At z = -80 the wall is over 100 m from the specular
            // points. Cover the whole reflected band across chunk seams.
            let wall = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
                if LocalPos::from_index(i).z == 16 {
                    emitter
                } else {
                    0
                }
            });
            let s64 = S64Builder::new().build_for_chunk_material(&wall);
            for x in -1..=1 {
                for y in 0..=1 {
                    presenter
                        .upsert_chunk_s64(ChunkCoord { x, y, z: -3 }, &s64)
                        .unwrap();
                }
            }
        }
        let cells =
            std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| match LocalPos::from_index(i).y {
                14 => backing,
                15 => id,
                17 if nearby => emitter,
                _ => 0,
            });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &S64Builder::new().build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(device, queue);
        presenter.reset_temporal_history();
        let (w, _, reflected) = presenter.render_and_readback_reflect_raw(device, queue);
        assert!(presenter.emissive_light_count() > 0);
        let reference = tracer
            .render_presenter_scene(device, queue, &presenter, &config)
            .unwrap();
        assert!(reference.all_finite());
        let (_, _, direct) = presenter.render_and_readback_di(device, queue);
        let (_, _, combined) = presenter.render_and_readback_hdr_buffer(device, queue);
        // Each half-resolution sample represents the odd full-resolution
        // pixel. Match the centres of the two bands in both dimensions.
        let raw = mean_rgb(&reflected, w, 4, 14, 20, 18);
        let reference_band = mean_rgb(&reference.pixels, 48, 9, 29, 40, 36);
        let final_lit = mean_rgb(&combined, 48, 9, 29, 40, 36);
        let di = mean_rgb(&direct, 48, 9, 29, 40, 36);
        assert!(
            di.iter().all(|v| v.abs() < 1e-5),
            "{pane} repeated emission {di:?}"
        );
        for c in 0..3 {
            // Both dielectrics reflect close to half the incident light.
            // With 31 × 7 × 64 samples, the binomial standard error is
            // below 0.005. Allow for GGX width and the procedural finish.
            let fraction = reference_band[c] / radiance;
            assert!(
                (0.4..0.6).contains(&fraction),
                "{pane} reference {reference_band:?}"
            );
            for measured in [raw, final_lit] {
                assert!(
                    (fraction - measured[c] / radiance).abs() < 0.03,
                    "{pane} lit {measured:?}, reference {reference_band:?}"
                );
            }
        }
    }
}

#[test]
fn ice_sheet_shadows_match_the_reference_from_air_and_water() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (registry, palette, _) = crystal_palette();
    let water = registry.id_of("water").unwrap();
    let ice = registry.id_of("ice").unwrap();
    let roof = registry.id_of("coal").unwrap();
    let sand = registry.id_of("sand").unwrap();
    let mut presenter = crystal_presenter(&gpu, &palette, 37, 35);
    presenter.set_quality(QualityTier::HIGH);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_sun_direction(0.0, 1.0, 0.0);
    let cells = std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| {
        let p = LocalPos::from_index(i);
        match p.y {
            0..=10 => sand,
            11..=15 => water,
            16 => ice,
            24 if p.x < 16 => roof,
            _ => 0,
        }
    });
    presenter
        .upsert_chunk_s64(
            ChunkCoord { x: 0, y: 0, z: 0 },
            &S64Builder::new().build_for_chunk_material(&cells),
        )
        .unwrap();
    presenter.flush_scene_arena(device, queue);
    let tracer = ReferenceRenderer::new(device);
    let config = ReferenceConfig::default()
        .with_resolution(37, 35)
        .with_spp(16)
        .with_max_bounces(5);
    // Integrate off-axis to exclude the solar disc, leaving a band
    // around the penumbra and including the last partial tile.
    let bands = |frame: &cosmos_render::LinearHdrImage| {
        assert_eq!((frame.width, frame.height), (37, 35));
        assert!(frame.all_finite());
        [
            mean_rgb(&frame.pixels, 37, 0, 0, 12, 35)[1],
            mean_rgb(&frame.pixels, 37, 25, 0, 37, 35)[1],
        ]
    };
    common::reduce_sampling(&mut presenter, device, queue, 37, 35, 10);
    for (y, sign) in [(20, -1.0), (12, 1.0)] {
        presenter.set_camera_origin(16, y, 16);
        presenter.set_camera_angles(0.0, sign * std::f32::consts::FRAC_PI_2);
        presenter.reset_temporal_history();
        let reference = tracer
            .render_presenter_scene(device, queue, &presenter, &config)
            .unwrap();
        let [shaded, open] = bands(&reference);
        assert!(shaded < open, "eye {y}: reference {shaded} vs {open}");
        let mut total = [0.0; 2];
        for phase in 1..=6 {
            presenter.set_frame_index(phase);
            let [dark, bright] = bands(&presenter.render_to_linear_hdr(device, queue, 1));
            assert!(
                dark > 0.0 && dark < bright,
                "eye {y} phase {phase}: {dark} vs {bright}"
            );
            total[0] += dark;
            total[1] += bright;
        }
        let contrast = total[0] / total[1];
        assert!(
            (contrast - shaded / open).abs() < 0.1,
            "eye {y}: {contrast} vs {} ({total:?}, {shaded}, {open})",
            shaded / open
        );
        let probe = read_probe(&mut presenter, &gpu);
        assert_eq!((probe.hit_y, probe.material), (16, u32::from(ice)));
    }
}

#[test]
fn wind_focuses_sunlight_on_an_open_bed_but_not_under_an_ice_lid() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (registry, palette, _) = crystal_palette();
    let sand = registry.id_of("sand").unwrap();
    let water = registry.id_of("water").unwrap();
    let ice = registry.id_of("ice").unwrap();
    let mut presenter = crystal_presenter(&gpu, &palette, 48, 24);
    presenter.set_camera_origin(16, 14, 16);
    presenter.set_camera_angles(0.0, -std::f32::consts::FRAC_PI_2);
    presenter.set_sun_direction(0.0, 1.0, 0.0);
    presenter.set_wind_velocity([7.0, 0.0, 3.0]);
    let tracer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(48, 24)
        .with_spp(8)
        .with_max_bounces(0);
    let mut builder = S64Builder::new();
    let mut measure = |cover| {
        let cells =
            std::array::from_fn::<_, CHUNK_VOLUME, _>(|i| match LocalPos::from_index(i).y {
                0..=11 => sand,
                12..=15 => water,
                16 => cover,
                _ => 0,
            });
        presenter
            .upsert_chunk_s64(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &builder.build_for_chunk_material(&cells),
            )
            .unwrap();
        presenter.flush_scene_arena(d, q);
        let frames = [0.0, 1.5].map(|time| {
            presenter.reset_temporal_history();
            presenter.set_time_s(time);
            let (_, _, live) = presenter.render_and_readback_hdr_buffer(d, q);
            let reference = tracer
                .render_presenter_scene(d, q, &presenter, &config)
                .unwrap();
            [
                live.iter().map(|p| p[1]).collect::<Vec<_>>(),
                reference.pixels.iter().map(|p| p[1]).collect(),
            ]
        });
        [0, 1].map(|i| {
            let a = &frames[0][i];
            let b = &frames[1][i];
            let energy = a.iter().sum::<f32>();
            assert!(energy.is_finite() && energy > 0.0);
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / energy
        })
    };
    let open = measure(0);
    let covered = measure(ice);
    for i in 0..2 {
        // Resolve at least 1% modulation in open water. The stationary lid
        // should be stable within the relative precision of binary16.
        assert!(
            open[i] > 0.01 && covered[i] < 0.001,
            "open {open:?}, ice {covered:?}"
        );
    }
}

#[test]
fn water_steps_transmit_through_an_air_gap_in_both_renderers() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (mut presenter, layers) = layered_water(&gpu);
    presenter.set_water_material_id(5);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(60.0);
    // The site's vertical has a 3/5 projection onto the side of the
    // step. The top of the partial layer still follows the Y face.
    presenter.set_atmosphere(PlanetAtmosphereConfig {
        planet_center_m: [0, -4_000, -3_000],
        ..PlanetAtmosphereConfig::earth_like()
    });
    let reference = ReferenceRenderer::new(d);
    let config = cosmos_render::ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(8)
        .with_max_bounces(5);

    // Look along -Z, through a full column, across a lower step, then
    // through a second column to a lamp. Both banks mask the sky.
    let mut sample = |eye, second, lamp| {
        let mut cells = [0; CHUNK_VOLUME];
        for (index, id) in cells.iter_mut().enumerate() {
            let pos = LocalPos::from_index(index);
            *id = if pos.y != 16 || pos.z > 15 {
                2
            } else if pos.z == lamp {
                3
            } else if pos.z == 14 || (lamp..=second).contains(&pos.z) {
                5
            } else if pos.z < 14 {
                layers.material(64)
            } else {
                0
            };
        }
        let chunk = S64Builder::new().build_for_chunk_material(&cells);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.set_camera_origin(16, 16, eye);
        presenter.reset_temporal_history();
        let (width, height, live) = presenter.render_and_readback_hdr_buffer(d, q);
        let traced = reference
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        assert!(traced.all_finite());
        let pick = read_probe(&mut presenter, &gpu);
        assert_eq!((pick.material, pick.hit_z), (3, i32::from(lamp)));
        // At 60 degrees the central four rows clear the low step.
        let centre = (width / 2 - 2, height / 2 - 2, width / 2 + 2, height / 2 + 2);
        [
            mean_rgb(&live, width, centre.0, centre.1, centre.2, centre.3),
            mean_rgb(
                &traced.pixels,
                width,
                centre.0,
                centre.1,
                centre.2,
                centre.3,
            ),
        ]
    };
    for eye in [14, 15] {
        let near = sample(eye, 12, 11);
        let gap = sample(eye, 11, 10);
        let deep = sample(eye, 12, 10);
        for pair in [near, gap, deep] {
            for (live, traced) in pair[0].into_iter().zip(pair[1]) {
                assert!(
                    live > 0.5 && (live - traced).abs() < 0.1 * traced,
                    "eye {eye}: {pair:?}"
                );
            }
        }
        for ((base, air), extra) in near.into_iter().zip(gap).zip(deep) {
            // One extra metre of air leaves the spectrum intact. One
            // metre of water attenuates red much more strongly than blue.
            for (a, b) in base.into_iter().zip(air) {
                assert!((a - b).abs() < 0.05 * a, "eye {eye}: {base:?} vs {air:?}");
            }
            assert!(
                extra[0] < base[0] * 0.8 && extra[2] > base[2] * 0.8,
                "eye {eye}: {base:?} vs {extra:?}"
            );
        }
    }
}

#[test]
fn partial_water_refracts_only_below_the_free_surface() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let (mut presenter, layers) = layered_water(&gpu);
    let mut tank = [0u16; CHUNK_VOLUME];
    for (index, material) in tank.iter_mut().enumerate() {
        let pos = LocalPos::from_index(index);
        *material = match (pos.y, pos.z) {
            (0..=15, _) => 2,
            (_, 11) => 3,
            (16, _) => layers.material(128),
            _ => 0,
        };
    }
    let chunk = S64Builder::new().build_for_chunk_material(&tank);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .unwrap();
    presenter.flush_scene_arena(d, q);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    // The camera voxel denotes the feet. Move the actual eye across the
    // partial surface without crossing a voxel boundary. At this grazing
    // angle the submerged eye sees a dark reflected bed instead of the lamp.
    presenter.set_camera_origin(16, 15, 16);
    presenter.set_camera_angles(0.0, 0.25);
    let reference_renderer = ReferenceRenderer::new(d);
    let config = cosmos_render::ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(8)
        .with_max_bounces(4);
    let heights = [1.75, 1.15];
    let views = heights.map(|height| {
        presenter.set_camera_offset(0.5, height, 0.5);
        presenter.reset_temporal_history();
        let (w, h, live) = presenter.render_and_readback_hdr_buffer(d, q);
        let traced = reference_renderer
            .render_presenter_scene(d, q, &presenter, &config)
            .expect("complete reference frame");
        assert!(traced.all_finite());
        [
            central_luminance(&live, w, h),
            central_luminance(&traced.pixels, w, h),
        ]
    });
    for (air, water) in views[0].into_iter().zip(views[1]) {
        assert!(air > 1.0 && air > water * 2.0, "air and water: {views:?}");
    }

    // Let the renderer detect each crossing. Stay underwater for an extra
    // frame so the first air and water views exercise both history slots.
    for medium in [0, 1, 1, 0, 1] {
        presenter.set_camera_offset(0.5, heights[medium], 0.5);
        let (w, h, pixels) = presenter.render_and_readback_hdr_buffer(d, q);
        let actual = central_luminance(&pixels, w, h);
        let expected = views[medium][0];
        // With jitter off, allow a binary16 rounding step in the HDR signal.
        assert!(
            (actual - expected).abs() <= expected * 0.001,
            "eye at {} m, expected {expected}, got {actual}",
            heights[medium]
        );
    }
}

#[test]
fn water_wets_a_sand_bank_higher_than_gravel_and_rises_further_in_low_gravity() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut palette = water_and_scene_palette();
    let layers = cosmos_render::material_gpu::LiquidLayers::append(&mut palette, 5);
    let mut tank = [0u16; CHUNK_VOLUME];
    for x in 0..32 {
        for y in 0..32 {
            tank[LocalPos::new(x, y, 12).to_index()] = 1;
        }
        tank[LocalPos::new(x, 16, 13).to_index()] = layers.material(128);
    }
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_camera_origin(16, 16, 14);
    presenter.set_camera_offset(0.5, 0.62, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(cosmos_render::MIN_CAMERA_FOV_DEGREES);
    presenter.set_sun_direction(0.7, 0.55, 0.45);
    let chunk = S64Builder::new().build_for_chunk_material(&tank);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .unwrap();
    presenter.flush_scene_arena(d, q);
    let reference = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(8)
        .with_max_bounces(2);
    let mut bank = |kind, gravity| {
        palette[1].albedo_roughness = [0.60, 0.47, 0.31, 0.93];
        palette[1].subsurface_color_pad[3] = kind;
        presenter.upload_material_palette(d, q, &palette);
        presenter.set_atmosphere(PlanetAtmosphereConfig {
            surface_gravity_m_s2: gravity,
            ..PlanetAtmosphereConfig::earth_like()
        });
        presenter.reset_temporal_history();
        let (w, h, live) = presenter.render_and_readback_hdr_shaded(d, q);
        let traced = reference
            .render_presenter_scene(d, q, &presenter, &config)
            .expect("complete reference frame");
        let (rw, rh, reflected) = presenter.render_and_readback_reflect_raw(d, q);
        // The first row below centre sees the bank eight centimetres
        // above the water. Only the damp film should reflect the sky.
        let glint = mean_rgb(&reflected, rw, rw / 2 - 4, rh / 2, rw / 2 + 4, rh / 2 + 1);
        (
            [
                central_luminance(&live, w, h),
                central_luminance(&traced.pixels, w, h),
            ],
            cosmos_render::reference::luminance(glint),
        )
    };
    // The centre is 12 cm above the water. At Earth gravity the fringe
    // reaches roughly 30 cm in sand but only 5 cm in coarse gravel.
    let sand = cosmos_render::MATERIAL_FLAG_SAND_RIPPLE;
    let gravel = cosmos_render::MATERIAL_FLAG_GRAVEL_COBBLE;
    let (wet, wet_glint) = bank(sand, 9.81);
    let (dry, dry_glint) = bank(sand, 50.0);
    let (stones, gravel_glint) = bank(gravel, 9.81);
    let (lunar, lunar_glint) = bank(gravel, 1.62);
    assert!(
        wet_glint > 0.0 && lunar_glint > 0.0,
        "wet sand {wet_glint}, gravel {lunar_glint}"
    );
    assert!(
        dry_glint < f32::EPSILON && gravel_glint < f32::EPSILON,
        "dry sand {dry_glint}, gravel {gravel_glint}"
    );
    for path in 0..2 {
        assert!(
            wet[path] < dry[path] * 0.93,
            "wet sand {wet:?}, dry sand {dry:?}"
        );
        assert!(
            lunar[path] < stones[path] * 0.93,
            "gravel at low {lunar:?} and normal gravity {stones:?}"
        );
    }
}

fn stepped_water_tank(gpu: &TestGpu) -> ComputePresenter {
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_sun_direction(0.0, 0.90, -0.44);

    // Build a stepped water tank in chunk (0, 0, -1):
    //   - Left half (x in 0..16): shallow water (y = 14..=15 -> 2 m water over stone seabed y = 13)
    //   - Right half (x in 16..32): deep water (y = 3..=15 -> 13 m water over stone seabed y = 2)
    let mut tank = [0u16; CHUNK_VOLUME];
    for z in 0..32usize {
        for x in 0..32usize {
            let bed_y = if x < 16 { 13usize } else { 2usize };
            for y in 0..=bed_y {
                tank[LocalPos::new(x as u8, y as u8, z as u8).to_index()] = 1; // stone seabed
            }
            for y in (bed_y + 1)..=15 {
                tank[LocalPos::new(x as u8, y as u8, z as u8).to_index()] = 5; // liquid water
            }
        }
    }
    let mut builder = S64Builder::new();
    let tank_s64 = builder.build_for_chunk_material(&tank);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &tank_s64)
        .expect("insert water tank");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // 1. water_depth: look downward from above the centre divider (x=16, y=22, z=-16).
    //    Left pixels see shallow 2 m water; right pixels see deep 13 m water.
    presenter.set_camera_origin(16, 22, -10);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.75); // Looking down at water surface
    presenter.set_wind_velocity([0.0, 0.0, 0.0]);
    presenter.set_time_s(0.0);

    presenter
}

fn central_luminance<const N: usize>(hdr: &[[f32; N]], w: u32, h: u32) -> f32 {
    cosmos_render::reference::luminance(mean_rgb(
        hdr,
        w,
        w / 2 - 4,
        h / 2 - 4,
        w / 2 + 4,
        h / 2 + 4,
    ))
}

fn lamp_tank(gpu: &TestGpu, mut palette: Vec<MaterialGpu>) -> ComputePresenter {
    let _ = cosmos_render::material_gpu::LiquidLayers::append(&mut palette, 5);
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_camera_origin(16, 10, 16);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -std::f32::consts::FRAC_PI_2);
    presenter.set_sun_direction(0.0, -1.0, 0.0);
    presenter
}

// The bed spans y=8, the ceiling y=13. Seal the sides too, otherwise
// shallow bounce rays can reach the night sky when the lamp is off.
fn fill_lamp_tank(
    gpu: &TestGpu,
    presenter: &mut ComputePresenter,
    ceiling: u16,
    lamp_y: Option<u8>,
    divider_top: u8,
) {
    let mut tank = [0u16; CHUNK_VOLUME];
    for (index, material) in tank.iter_mut().enumerate() {
        let pos = LocalPos::from_index(index);
        *material = match (pos.x, pos.y, pos.z) {
            (_, 8, _) => 1,
            (_, 13, _) => ceiling,
            (0 | 31, 9..=12, _) | (_, 9..=12, 0 | 31) => 2,
            (19, y, 16) if lamp_y == Some(y) => 3,
            (18, y @ 9..=12, _) if y <= divider_top => 2,
            (_, 9..=12, _) => 5,
            _ => 0,
        };
    }
    let chunk = S64Builder::new().build_for_chunk_material(&tank);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chunk)
        .unwrap();
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
}

#[test]
fn submerged_lamp_lights_the_bed_until_blocked_or_removed() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = lamp_tank(&gpu, water_and_scene_palette());
    let tracer = ReferenceRenderer::new(d);
    // The path tracer must bounce off the bed to see the off-axis lamp.
    let config = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(128)
        .with_max_bounces(1);
    let mut sample = |frame, lamp, divider| {
        fill_lamp_tank(&gpu, &mut presenter, 2, lamp, divider);
        presenter.set_frame_index(frame);
        let (w, h, pixels) = presenter.render_and_readback_hdr_buffer(d, q);
        assert_eq!(
            presenter.emissive_light_count(),
            usize::from(lamp.is_some())
        );
        let reference = tracer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        assert!(reference.all_finite());
        let live = mean_rgb(&pixels, w, w / 2 - 8, h / 2 - 8, w / 2 + 8, h / 2 + 8);
        let expected = mean_rgb(
            &reference.pixels,
            w,
            w / 2 - 8,
            h / 2 - 8,
            w / 2 + 8,
            h / 2 + 8,
        );
        [live, expected]
    };

    let bright = sample(0, Some(11), 8);
    let shadow = sample(1, Some(11), 12);
    let removed = sample(2, None, 8);
    let [live, target] = bright;
    for (value, reference) in live.into_iter().zip(target) {
        // The tracer samples the finite square. Allow the direct pass
        // the same angular approximation error as the dry room.
        assert!(
            (value - reference).abs() < reference * 0.15,
            "lamp on a submerged bed: live={live:?}, reference={target:?}"
        );
    }
    assert!(
        shadow
            .into_iter()
            .chain(removed)
            .flatten()
            .all(|v| v.abs() < 1e-4),
        "light in a sealed tank: wall={shadow:?}, off={removed:?}"
    );
}

#[test]
fn submerged_bed_receives_the_colour_of_a_lit_ceiling() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut palette = water_and_scene_palette();
    palette[3].albedo_roughness = [1.0, 1.0, 1.0, 0.8];
    for tint in [[0.90, 0.32, 0.04, 0.95], [0.04, 0.32, 0.90, 0.95]] {
        palette.push(MaterialGpu {
            albedo_roughness: tint,
            ..palette[1]
        });
    }
    let mut presenter = lamp_tank(&gpu, palette);
    let tracer = ReferenceRenderer::new(d);
    let config = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(256)
        .with_max_bounces(2);
    // The divider hides the lamp from the whole visible bed. A two-bounce
    // ray can reach the white source by reflecting off the coloured ceiling.
    let mut frame = 0;
    let mut sample = |ceiling, lamp, divider| {
        fill_lamp_tank(&gpu, &mut presenter, ceiling, lamp, divider);
        let dark = divider == 12 || lamp.is_none();
        let mut live = [0.0; 3];
        // Allow one reservoir lifetime for convergence and measure half
        // a blue-noise cycle. Dark controls must pass on the very first frame.
        let count = if dark { 1 } else { 48 };
        for step in 0..count {
            presenter.set_frame_index(frame);
            frame += 1;
            if !dark && step < 16 {
                let mut encoder =
                    d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                presenter.encode_compute_only(d, q, &mut encoder, 1);
                q.submit([encoder.finish()]);
                continue;
            }
            let (w, _, hdr) = presenter.render_and_readback_hdr_buffer(d, q);
            let color = mean_rgb(&hdr, w, 16, 16, 48, 48);
            for (sum, v) in live.iter_mut().zip(color) {
                *sum += if dark { v } else { v / 32.0 };
            }
        }
        presenter.set_frame_index(frame);
        frame += 1;
        let (w, _, direct) = presenter.render_and_readback_di(d, q);
        let straight = mean_rgb(&direct, w, 16, 16, 48, 48);
        assert!(
            straight.into_iter().all(|v| v.abs() < 1e-5),
            "direct {straight:?}"
        );
        let reference = tracer
            .render_presenter_scene(d, q, &presenter, &config)
            .unwrap();
        assert!(reference.all_finite());
        let expected = mean_rgb(&reference.pixels, w, 16, 16, 48, 48);
        [live, expected]
    };
    let warm = sample(6, Some(10), 10);
    let cool = sample(7, Some(10), 10);
    let closed = sample(7, Some(10), 12);
    let removed = sample(7, None, 10);
    for [live, reference] in [warm, cool] {
        let peak = reference.iter().copied().fold(0.0, f32::max);
        assert!(peak > 1e-3);
        for (v, expected) in live.into_iter().zip(reference) {
            assert!(
                (v - expected).abs() < peak * 0.20,
                "ceiling bounce: live={live:?}, reference={reference:?}"
            );
        }
    }
    for (a, b) in warm.into_iter().zip(cool) {
        assert!(a[0] > b[0] * 4.0 && b[2] > a[2] * 4.0);
    }
    assert!(
        closed
            .into_iter()
            .chain(removed)
            .flatten()
            .all(|v| v.abs() < 1e-4),
        "indirect light in a sealed tank: wall={closed:?}, off={removed:?}"
    );
}

#[test]
fn submerged_bed_detail_follows_the_reference_when_sand_changes_to_gravel() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = stepped_water_tank(&gpu);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -std::f32::consts::FRAC_PI_2);
    presenter.set_sun_direction(0.7, 0.55, 0.45);
    let tracer = ReferenceRenderer::new(d);
    // Compare local green-channel contrast in a band where both the
    // incident and returning rays still carry substantial energy.
    let contrast = |width: u32, green: Vec<f32>| -> Vec<f32> {
        green
            .chunks_exact(width as usize)
            .flat_map(|row| row.windows(3).map(|p| (p[2] - p[0]) / (p[2] + p[0])))
            .collect()
    };
    // Match the on-axis footprint, 1.5 tan(37.5°) underwater and
    // (0.5 + 2 / 1.333) tan(30°) above the pool, both about 1.15 m.
    for (y, fov, bounces, spp) in [(15, 75.0, 0, 8), (16, 60.0, 1, 64)] {
        presenter.set_camera_origin(8, y, -16);
        presenter.set_camera_fov_degrees(fov);
        let config = ReferenceConfig::default()
            .with_resolution(96, 64)
            .with_spp(spp)
            .with_max_bounces(bounces);
        let mut bed = |kind| {
            let mut palette = water_and_scene_palette();
            palette[1].albedo_roughness = [0.60, 0.47, 0.31, 0.93];
            palette[1].subsurface_color_pad[3] = kind;
            presenter.upload_material_palette(d, q, &palette);
            // Check the steady path after initial reservoir allocation.
            let _ = presenter.render_and_readback_hdr_buffer(d, q);
            let (w, _, live) = presenter.render_and_readback_hdr_buffer(d, q);
            let reference = tracer
                .render_presenter_scene(d, q, &presenter, &config)
                .unwrap();
            [
                contrast(w, live.iter().map(|p| p[1]).collect()),
                contrast(w, reference.pixels.iter().map(|p| p[1]).collect()),
            ]
        };
        let sand = bed(cosmos_render::MATERIAL_FLAG_SAND_RIPPLE);
        let gravel = bed(cosmos_render::MATERIAL_FLAG_GRAVEL_COBBLE);
        // Differencing the two materials removes the shared light field.
        // The change must have structure and agree in position with the tracer.
        let [actual, expected] = [0, 1].map(|i| {
            gravel[i]
                .iter()
                .zip(&sand[i])
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>()
        });
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let energy = dot(&actual, &actual);
        let reference_energy = dot(&expected, &expected);
        let similarity = dot(&actual, &expected) / (energy * reference_energy).sqrt();
        assert!(
            energy > reference_energy * 0.25 && energy < reference_energy * 4.0,
            "y={y} material contrast energy {energy} vs {reference_energy}"
        );
        assert!(
            similarity > 0.7,
            "y={y} material contrast similarity {similarity}"
        );
    }
}

#[test]
fn submerged_motion_tracks_both_beds_and_the_exit_interface() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut presenter = stepped_water_tank(&gpu);
    presenter.set_camera_fov_degrees(90.0);
    // Horizontal translation projects to dx / (2 * aspect * z) at 90°.
    // The offset spans a voxel from the feet to the eye at y = 14.5.
    for (x, direction, depth) in [(8, -1.0, 0.5), (24, -1.0, 11.5), (24, 1.0, 1.5)] {
        presenter.set_camera_origin(x, 13, -16);
        presenter.set_camera_offset(0.0, 1.5, 0.5);
        presenter.set_camera_angles(0.0, direction * std::f32::consts::FRAC_PI_2);
        presenter.reset_temporal_history();
        let _ = presenter.render_and_readback_motion(device, queue);
        presenter.set_camera_offset(0.25, 1.5, 0.5);
        let (w, h, motion) = presenter.render_and_readback_motion(device, queue);
        let [u, v] = motion[(h / 2 * w + w / 2) as usize];
        let expected = 0.25 * h as f32 / (2.0 * w as f32 * depth);
        assert!(
            (u - expected).abs() < 0.0005 && v.abs() < 0.0005,
            "depth {depth} m, expected {expected}, got {u} {v}"
        );
    }
}

#[test]
fn submerged_motion_follows_a_swimmer_and_resets_on_surface_crossing() {
    let gpu = shared_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut presenter = stepped_water_tank(&gpu);
    presenter.set_camera_origin(24, 10, -10);
    presenter.set_camera_offset(0.0, 1.5, 0.0);
    presenter.set_camera_fov_degrees(90.0);
    presenter.set_camera_angles(0.0, 0.0);
    // A 1 m body spanning z = -13..-12, moving 25 cm to the right.
    let pose = |x| {
        cosmos_render::DynamicBodyTransform::new([x, 11.0, -13.0], [0.0, 0.0, 0.0, 1.0])
            .with_scale(1.0 / 32.0)
    };
    presenter
        .upsert_dynamic_body_chunks(
            1,
            pose(23.5),
            cosmos_render::DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &[3; CHUNK_VOLUME])],
        )
        .unwrap();
    let _ = presenter.render_and_readback_motion(device, queue);
    presenter
        .set_dynamic_body_transform(1, pose(23.75))
        .unwrap();
    let (w, h, motion) = presenter.render_and_readback_motion(device, queue);
    let centre = (h / 2 * w + w / 2) as usize;
    let shift = -0.25 * h as f32 / (2.0 * w as f32 * 2.0);
    assert!(
        (motion[centre][0] - shift).abs() < 0.0005,
        "body {:?}",
        motion[centre]
    );
    assert!(motion[centre + 16][0].abs() < 0.0005);

    // A newly exposed camera cannot reproject the previous water volume.
    for y in [15, 10] {
        presenter.set_camera_origin(24, y, -10);
        let (_, _, crossing) = presenter.render_and_readback_motion(device, queue);
        assert!(
            crossing
                .iter()
                .all(|m| m.iter().all(|v| v.abs() < f32::EPSILON))
        );
    }
}

#[test]
fn temporal_water_resolves_partial_tiles_without_crossing_the_bed_step() {
    use cosmos_render::{QualityTier, RenderScale};

    let gpu = shared_test_gpu();
    let mut presenter = stepped_water_tank(&gpu);
    // Both dimensions odd, leaving partial tiles along both edges.
    let read = |p: &mut ComputePresenter| {
        let (w, h, pixels) = p.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        assert_eq!((w, h), (73, 49));
        assert!(
            pixels
                .iter()
                .all(|p| p[..3].iter().all(|v| v.is_finite() && *v > 0.0))
        );
        let patch = |left, right| {
            cosmos_render::reference::luminance(mean_rgb(&pixels, w, left, 8, right, h))
        };
        [patch(0, 32), patch(41, w)]
    };
    // Above the step, submerged looking at both beds, and across the
    // critical angle of Snell's window. Keep the solar disk out of frame.
    presenter.set_sun_direction(-0.54, 0.72, 0.44);
    for (height, offset, pitch) in [
        (22, 0.5, -1.35),
        (16, 0.02, -1.35), // Just surfaced, well inside one ripple per quad.
        (14, 0.5, -1.35),
        (14, 0.5, 0.82),
    ] {
        presenter.resize(&gpu.device, 96, 64);
        presenter.set_render_scale(&gpu.device, RenderScale::new(0.76));
        presenter.set_camera_origin(16, height, -10);
        presenter.set_camera_offset(0.0, offset, 0.5);
        presenter.set_camera_angles(0.0, pitch);
        presenter.set_temporal_upscaling_enabled(false);
        let fully_traced = read(&mut presenter);
        presenter.set_temporal_upscaling_enabled(true);
        for (quality, stressed) in [
            (QualityTier::STANDARD, false),
            (QualityTier::HIGH, false),
            (QualityTier::HIGH, true),
        ] {
            presenter.set_quality(quality);
            if stressed {
                common::reduce_sampling(&mut presenter, &gpu.device, &gpu.queue, 73, 49, 10);
            }
            presenter.reset_temporal_history();
            // Cover every leader, starting with no temporal data on a surface crossing.
            for frame in 1..=if stressed { 6 } else { 4 } {
                presenter.set_frame_index(frame);
                let sampled = read(&mut presenter);
                for (actual, full) in sampled.into_iter().zip(fully_traced) {
                    // Average integration error away from the step stays below a tenth of a stop.
                    assert!(
                        (actual / full).log2().abs() < 0.1,
                        "height={height} pitch={pitch} {quality:?} phase {frame}: {actual} vs {full}"
                    );
                }
            }
        }
    }
}

#[test]
fn water_flat_waves_fresnel_depth_refraction_and_tir() {
    let gpu = shared_test_gpu();
    let mut presenter = stepped_water_tank(&gpu);
    let (w, h, flat_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let shallow_col = mean_rgb(&flat_hdr, w, 14, 24, 38, 48);
    let deep_col = mean_rgb(&flat_hdr, w, 58, 24, 82, 48);

    // Beer-Lambert spectral absorption attenuates red far more strongly with depth than blue:
    // shallow seabed stays brighter/warmer while deep water turns blue-green.
    let shallow_rb = shallow_col[0] / shallow_col[2].max(1e-4);
    let deep_rb = deep_col[0] / deep_col[2].max(1e-4);
    assert!(
        shallow_col[0] > deep_col[0] * 1.8 && shallow_rb > deep_rb * 1.6,
        "Beer-Lambert depth absorption must attenuate red faster than blue in deeper water: shallow={shallow_col:?}, deep={deep_col:?}"
    );
    assert!(
        deep_col[2] > deep_col[0] * 1.5,
        "deep water must exhibit characteristic blue-green tint, got {deep_col:?}"
    );

    // Independently sample both dielectric lobes and multiple bed bounces.
    // Compare mean radiance over a patch wider than the caustic pattern.
    let path_tracer = cosmos_render::ReferenceRenderer::new(&gpu.device);
    let config = cosmos_render::ReferenceConfig::default()
        .with_resolution(w, h)
        .with_spp(32)
        .with_max_bounces(5);
    let reference = path_tracer
        .render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &config)
        .expect("complete reference frame");
    assert!(reference.all_finite());
    let near = mean_rgb(&reference.pixels, w, 14, 24, 38, 48);
    let far = mean_rgb(&reference.pixels, w, 58, 24, 82, 48);
    assert!(
        near[0] > 1.8 * far[0] && far[2] > 1.5 * far[0],
        "reference water must expose the bed under shallow water and absorb red at depth: {near:?} {far:?}"
    );
    for (lit, traced) in [(shallow_col, near), (deep_col, far)] {
        let ratio =
            cosmos_render::reference::luminance(lit) / cosmos_render::reference::luminance(traced);
        // A half stop allows for path noise and unresolved small-scale waves.
        assert!(
            ratio.log2().abs() < 0.5,
            "tank radiance diverged: real-time={lit:?}, traced={traced:?}"
        );
    }

    // Align the solar reflection with the camera axis, then rotate the sun
    // around local vertical without changing incident flux. Bed illumination
    // stays comparable while the surface highlight leaves the centre.
    let (elevation, horizontal) = 0.75_f32.sin_cos();
    let glints = [(0.0, -horizontal), (horizontal, 0.0)].map(|(x, z)| {
        presenter.set_sun_direction(x, elevation, z);
        let (_, _, hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        let traced = path_tracer
            .render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &config)
            .expect("complete reference frame");
        [
            central_luminance(&hdr, w, h),
            central_luminance(&traced.pixels, w, h),
        ]
    });
    for (aligned, off_axis) in glints[0].into_iter().zip(glints[1]) {
        assert!(
            aligned > 2.0 * off_axis,
            "solar glint must follow the specular direction in both paths: {glints:?}"
        );
    }
    presenter.set_sun_direction(0.0, 0.90, -0.44);

    // 2. Both wind-driven slopes and time evolution at constant wind should
    // perturb reflection and refraction.
    presenter.set_wind_velocity([14.0, 0.0, 6.0]);
    presenter.set_time_s(1.35);
    let (_, _, windy_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    presenter.set_time_s(1.5);
    let (_, _, later_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    for (condition, image) in [("wind", flat_hdr), ("time", later_hdr)] {
        let difference = image
            .iter()
            .zip(&windy_hdr)
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .sum::<f32>()
            / windy_hdr.len() as f32;
        assert!(
            difference > 0.005,
            "wave response to {condition} is too weak: {difference}"
        );
    }

    // 3. Underwater camera mode: Snell's window (looking steep upward) vs
    //    Total Internal Reflection (TIR, looking upward at a shallow/grazing angle
    //    outside the 48.6-degree critical cone from water n=1.333 to air n=1.0).
    presenter.set_wind_velocity([0.0, 0.0, 0.0]);
    presenter.set_camera_origin(24, 13, -16); // Inside deep water, 2.5 m below surface y=16
    presenter.set_camera_offset(0.5, 0.5, 0.5);

    // Looking nearly straight UP (pitch = +1.35 rad => ~12.6 deg from zenith, well inside Snell's window).
    presenter.set_camera_angles(0.0, 1.35);
    let (_, _, snell_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let snell_center = mean_rgb(&snell_hdr, w, w / 2 - 8, h / 2 - 8, w / 2 + 8, h / 2 + 8);

    // Looking UP at a grazing angle (pitch = +0.35 rad => ~70 deg from zenith, beyond 48.6 deg critical angle -> TIR!).
    presenter.set_camera_angles(0.0, 0.35);
    let (_, _, tir_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let tir_center = mean_rgb(&tir_hdr, w, w / 2 - 8, h / 2 - 8, w / 2 + 8, h / 2 + 8);

    let snell_lum = snell_center[0] + snell_center[1] + snell_center[2];
    let tir_lum = tir_center[0] + tir_center[1] + tir_center[2];
    assert!(
        snell_lum > tir_lum * 1.4 && snell_lum > 0.2,
        "Snell's window looking up from underwater must transmit bright sky whereas steep angles undergo TIR: snell={snell_center:?}, tir={tir_center:?}"
    );
}

#[test]
fn water_receives_shadows_and_underwater_snell_respects_overhead_geometry() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_sun_direction(0.0, 0.96, 0.28);
    presenter.set_wind_velocity([0.0, 0.0, 0.0]);
    presenter.set_time_s(0.0);

    // Uniform 3 m water pool (y = 10..=12 over stone bed y = 9) with an opaque
    // stone overhang at y = 20 covering only the left half (x in 0..16).
    let mut pool = [0u16; CHUNK_VOLUME];
    for z in 0..32usize {
        for x in 0..32usize {
            for y in 0..=9usize {
                pool[LocalPos::new(x as u8, y as u8, z as u8).to_index()] = 1;
            }
            for y in 10..=12usize {
                pool[LocalPos::new(x as u8, y as u8, z as u8).to_index()] = 5;
            }
            if x < 16 {
                pool[LocalPos::new(x as u8, 20, z as u8).to_index()] = 1;
            }
        }
    }
    let mut builder = S64Builder::new();
    let pool_s64 = builder.build_for_chunk_material(&pool);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &pool_s64)
        .expect("insert shadowed water pool");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // 1. Above-water view: shadowed left water must be significantly darker than sunlit right water.
    presenter.set_camera_origin(16, 17, -6);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, -0.55);
    let (w, h, above_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let shaded_water = mean_rgb(&above_hdr, w, 12, 24, 38, 48);
    let sunlit_water = mean_rgb(&above_hdr, w, 58, 24, 84, 48);
    let shaded_lum = shaded_water[0] + shaded_water[1] + shaded_water[2];
    let sunlit_lum = sunlit_water[0] + sunlit_water[1] + sunlit_water[2];
    assert!(
        sunlit_lum > shaded_lum * 1.8,
        "water under an opaque roof must be shadowed rather than glowing at full sun: shaded={shaded_water:?}, sunlit={sunlit_water:?}"
    );

    // 2. Underwater view looking straight up inside Snell's window:
    //    under the opaque roof (x = 8) must be occluded, while open water (x = 24) transmits bright sky.
    presenter.set_camera_origin(8, 11, -16);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 1.45);
    let (_, _, under_roof_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let under_roof = mean_rgb(
        &under_roof_hdr,
        w,
        w / 2 - 8,
        h / 2 - 8,
        w / 2 + 8,
        h / 2 + 8,
    );

    presenter.set_camera_origin(24, 11, -16);
    let (_, _, under_sky_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let under_sky = mean_rgb(
        &under_sky_hdr,
        w,
        w / 2 - 8,
        h / 2 - 8,
        w / 2 + 8,
        h / 2 + 8,
    );

    let roof_lum = under_roof[0] + under_roof[1] + under_roof[2];
    let sky_lum = under_sky[0] + under_sky[1] + under_sky[2];
    assert!(
        sky_lum > roof_lum * 2.0 && sky_lum > 0.25,
        "underwater Snell's window must refract overhead geometry occlusion instead of leaking open sky through roofs: roof={under_roof:?}, open_sky={under_sky:?}"
    );
}

#[test]
fn open_sky_extinction_is_independent_of_the_occlusion_jitter() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, 128, 96);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_camera_angles(0.0, 0.2);
    presenter.set_sun_direction(0.0, 0.2, -0.98);
    let (_, _, before) = presenter.render_and_readback_volumetric(&gpu.device, &gpu.queue);
    presenter.set_frame_index(7);
    let (_, _, after) = presenter.render_and_readback_volumetric(&gpu.device, &gpu.queue);
    assert!(before.iter().any(|p| p[0] > 0.01));
    for (a, b) in before.iter().zip(after) {
        for channel in 0..3 {
            assert!((a[channel] - b[channel]).abs() < 1e-4, "{a:?} -> {b:?}");
        }
    }
}

#[test]
fn volumetric_shaft_occluded_and_tinted_by_transmittance() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 72);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());

    // Overhead roof occluder covering only the left half (x in 0..16, y = 16..24),
    // plus a low backdrop wall (y = 0..16 at z = 0) so both halves march the exact
    // same 30 m corridor while left air is shadowed by the roof and right air is sunlit.
    let mut roof = [0u16; CHUNK_VOLUME];
    for z in 0..32usize {
        for y in 16..24usize {
            for x in 0..16usize {
                roof[LocalPos::new(x as u8, y as u8, z as u8).to_index()] = 2;
            }
        }
    }
    for y in 0..16usize {
        for x in 0..32usize {
            roof[LocalPos::new(x as u8, y as u8, 0).to_index()] = 2;
        }
    }
    let mut builder = S64Builder::new();
    let roof_s64 = builder.build_for_chunk_material(&roof);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &roof_s64)
        .expect("insert roof occluder");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    presenter.set_camera_origin(16, 10, 2);
    presenter.set_camera_offset(0.0, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    // Sun high and slightly ahead so left-side air is blocked by the overhead roof
    // while right-side open air catches sunlit volumetric god rays.
    presenter.set_sun_direction(0.0, 0.90, -0.44);

    let (vw, vh, vol) = presenter.render_and_readback_volumetric(&gpu.device, &gpu.queue);
    // Sample left-of-centre (under the x in 0..16 roof) vs right-of-centre (open x in 16..32 corridor)
    // so both regions strike the z = -32 backdrop inside chunk (0, 0, -1).
    let shadowed_left = mean_rgb(&vol, vw, vw * 3 / 8, vh / 2 - 4, vw / 2 - 2, vh / 2 + 4);
    let sunlit_right = mean_rgb(&vol, vw, vw / 2 + 2, vh / 2 - 4, vw * 5 / 8, vh / 2 + 4);

    let left_lum = shadowed_left[0] + shadowed_left[1] + shadowed_left[2];
    let right_lum = sunlit_right[0] + sunlit_right[1] + sunlit_right[2];
    assert!(
        right_lum > left_lum * 2.5 && right_lum > 0.01,
        "volumetric god rays must shine brightly in open air vs behind occluder: left={shadowed_left:?}, right={sunlit_right:?}"
    );

    // Transmittance LUT sunset tint check: lowering the sun near the horizon shifts
    // the volumetric shaft spectrum warmer (higher R/B ratio than high sun).
    presenter.set_sun_direction(0.0, 0.14, -0.99);
    let (_, _, vol_low) = presenter.render_and_readback_volumetric(&gpu.device, &gpu.queue);
    let sunset_right = mean_rgb(&vol_low, vw, vw / 2 + 2, vh / 2 - 4, vw * 5 / 8, vh / 2 + 4);
    let high_rb = sunlit_right[0] / sunlit_right[2].max(1e-5);
    let low_rb = sunset_right[0] / sunset_right[2].max(1e-5);
    assert!(
        low_rb > high_rb * 1.15,
        "volumetric shafts must redden at low sun via transmittance LUT: high={sunlit_right:?}, low={sunset_right:?}"
    );
}

#[test]
fn mining_debris_receives_daylight_and_goes_dark_at_night() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_camera_origin(0, 0, 10);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_delta_time_s(1.0 / 60.0);
    let mut sample = |sign: f32| {
        presenter.set_sun_direction(0.0, sign * 0.6, sign * 0.8);
        presenter.clear_particles(&gpu.queue);
        let mut chip = ParticleEmitterRequest::preset(
            ParticleEmitterType::MiningDebris,
            [0.0, 0.0, 6.0],
            1,
            7,
        );
        chip.size_m = 1.2;
        chip.origin_spread_m = 0.0;
        chip.velocity_m_s = [0.0; 3];
        chip.velocity_jitter_m_s = 0.0;
        chip.gravity_scale = 0.0;
        chip.color = [0.8, 0.2, 0.1, 1.0];
        presenter.queue_particle_emitter(chip);
        let (w, h, hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        hdr[((h / 2) * w + w / 2) as usize]
    };
    let day = sample(1.0);
    let night = sample(-1.0);
    assert!(
        day[0] > day[1] && day[0] > night[0] + 0.01,
        "day {day:?} night {night:?}"
    );
}

#[test]
fn particle_tile_binned_depth_sort_occlusion_and_free_list_reclaim() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter.set_camera_origin(16, 16, 10);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0); // Looking along -Z
    presenter.set_sun_direction(0.0, 0.2, 0.98);
    presenter.set_delta_time_s(1.0 / 60.0);

    let make_billboard = |z_world: f32, color: [f32; 4], seed: u32| ParticleEmitterRequest {
        emitter_type: ParticleEmitterType::Smoke,
        origin_m: [16.5, 16.5, z_world],
        origin_spread_m: 0.0,
        velocity_m_s: [0.0, 0.0, 0.0],
        velocity_jitter_m_s: 0.0,
        color,
        size_m: 1.6,
        life_s: 0.5,
        drag: 0.0,
        gravity_scale: 0.0,
        bounce_restitution: 0.0,
        count: 1,
        seed,
        additive_override: Some(false),
    };

    // Order A: emit FAR red particle (z = -2, depth 12.5 m) BEFORE NEAR blue particle (z = 4, depth 6.5 m).
    presenter.clear_particles(&gpu.queue);
    presenter.queue_particle_emitter(make_billboard(-2.0, [4.0, 0.05, 0.05, 1.0], 1));
    presenter.queue_particle_emitter(make_billboard(4.0, [0.05, 0.15, 4.0, 1.0], 2));
    let (w, h, hdr_order_a) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let center_a = hdr_order_a[((h / 2) * w + (w / 2)) as usize];
    assert!(
        center_a[2] > center_a[0] * 4.0 && center_a[2] > 1.5,
        "closer blue particle must composite over farther red particle (order A): {center_a:?}"
    );
    let (free_after_emit, alive_after_emit) =
        presenter.readback_particle_counters(&gpu.device, &gpu.queue);
    assert_eq!(alive_after_emit, 2);
    assert_eq!(free_after_emit, (MAX_PARTICLES as i32) - 2);

    // Order B: emit NEAR blue particle BEFORE FAR red particle -> tile back-to-front sort must
    // produce the EXACT same depth-ordered result with zero write races!
    presenter.clear_particles(&gpu.queue);
    presenter.queue_particle_emitter(make_billboard(4.0, [0.05, 0.15, 4.0, 1.0], 2));
    presenter.queue_particle_emitter(make_billboard(-2.0, [4.0, 0.05, 0.05, 1.0], 1));
    let (_, _, hdr_order_b) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let center_b = hdr_order_b[((h / 2) * w + (w / 2)) as usize];
    assert!(
        center_b[2] > center_b[0] * 4.0 && center_b[2] > 1.5,
        "closer blue particle must composite over farther red particle regardless of emit order (order B): {center_b:?}"
    );
    assert!(
        (center_a[0] - center_b[0]).abs() < 1e-2 && (center_a[2] - center_b[2]).abs() < 1e-2,
        "tile-binned depth sort must be emit-order invariant: A={center_a:?}, B={center_b:?}"
    );

    // Advance simulation past lifetime (life_s = 0.5 s) -> dead particles return to free-list.
    presenter.set_delta_time_s(0.25);
    for f in 1..=4u32 {
        presenter.set_frame_index(f);
        let _ = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    }
    let (free_reclaimed, alive_reclaimed) =
        presenter.readback_particle_counters(&gpu.device, &gpu.queue);
    assert_eq!(alive_reclaimed, 0, "expired particles must die");
    assert_eq!(
        free_reclaimed, MAX_PARTICLES as i32,
        "dead particle slots must return to the 100k GPU free-list"
    );

    // G-buffer occlusion check: place solid dark wall at chunk z = -1 (depth 10.5 m)
    // and emit a bright additive fire particle BEHIND it at z = -6 (depth 16.5 m).
    let mut builder = S64Builder::new();
    let dark_wall = builder.build_for_chunk_material(&[2u16; CHUNK_VOLUME]);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &dark_wall)
        .expect("insert occluding wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_delta_time_s(1.0 / 60.0);
    presenter.queue_particle_emitter(ParticleEmitterRequest::preset(
        ParticleEmitterType::Fire,
        [16.5, 16.5, -6.0],
        8,
        99,
    ));
    let (_, _, occluded_hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    let occ_center = occluded_hdr[((h / 2) * w + (w / 2)) as usize];
    assert!(
        occ_center[0] < 0.25,
        "particle behind solid S64 wall must be depth-rejected against G-buffer: {occ_center:?}"
    );
}

#[test]
fn bloom_emission_tier_scaled_and_composite_hdr_without_shader_f16() {
    // Use baseline empty-features device (zero SHADER_F16) to verify zero `enable f16;`.
    let gpu = shared_baseline_gpu_no_f16();
    assert!(!gpu.device.features().contains(wgpu::Features::SHADER_F16));

    // Dark matte wall with a small 2x2 emissive beacon in the exact centre.
    let mut wall = [2u16; CHUNK_VOLUME];
    for y in 15..=16usize {
        for x in 15..=16usize {
            wall[LocalPos::new(x as u8, y as u8, 31).to_index()] = 3; // high emission (18.0)
        }
    }
    let mut builder = S64Builder::new();
    let wall_s64 = builder.build_for_chunk_material(&wall);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 128);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall_s64)
        .expect("insert beacon wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 8);
    presenter.set_camera_offset(0.0, 0.0, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.1, 0.99);
    presenter.reset_exposure(&gpu.queue, 1.0);

    // High tier (6-mip 13-tap pyramid) vs Standard tier (4-mip 13-tap pyramid).
    presenter.set_quality(QualityTier::STANDARD);
    let (bw, bh, bloom_std) = presenter.render_and_readback_bloom(&gpu.device, &gpu.queue);

    presenter.set_quality(QualityTier::HIGH);
    let (_, _, bloom_high) = presenter.render_and_readback_bloom(&gpu.device, &gpu.queue);

    // Core bloom is bright above threshold; halo ring outside the 2x2 beacon has non-zero glow.
    let core_high = bloom_high[((bh / 2) * bw + (bw / 2)) as usize];
    let far_halo_std = mean_rgb(
        &bloom_std,
        bw,
        bw / 2 + 12,
        bh / 2 - 2,
        bw / 2 + 18,
        bh / 2 + 2,
    );
    let far_halo_high = mean_rgb(
        &bloom_high,
        bw,
        bw / 2 + 12,
        bh / 2 - 2,
        bw / 2 + 18,
        bh / 2 + 2,
    );

    assert!(
        core_high[0] > 0.8,
        "13-tap bloom extract must capture bright emissive beacon: {core_high:?}"
    );
    assert!(
        far_halo_high[0] > 0.01 && far_halo_high[0] > far_halo_std[0] * 1.15,
        "6-mip High bloom pyramid must spread wider glow halo than 4-mip Standard: std={far_halo_std:?}, high={far_halo_high:?}"
    );

    // composite_hdr: linear scRGB Rgba16Float output retains uncapped HDR radiance > 1.0.
    let hdr_out = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let center_hdr =
        hdr_out.rgba[((hdr_out.height / 2) * hdr_out.width + (hdr_out.width / 2)) as usize];
    assert!(
        center_hdr[0] > 2.5 && center_hdr.iter().all(|c| c.is_finite()),
        "composite_hdr must emit uncapped linear scRGB HDR > 1.0 on Rgba16Float: {center_hdr:?}"
    );
}

#[test]
fn reference_screenshot_carries_the_display_exposure_without_scaling_radiance() {
    let gpu = shared_test_gpu();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 64);
    presenter.upload_material_palette(d, q, &water_and_scene_palette());
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());
    presenter.set_temporal_upscaling_enabled(false);
    let beacon = S64Builder::new().build_for_chunk_material(&[3; CHUNK_VOLUME]);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &beacon)
        .unwrap();
    presenter.flush_scene_arena(d, q);
    presenter.set_camera_origin(16, 16, 4);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_delta_time_s(0.0);
    presenter.set_exposure(0.75);
    presenter.reset_exposure(q, 0.5);
    let _ = presenter.render_to_rgb(d, q, 1);
    // Odd image dimensions exercise the trailer after a partial path tile.
    let config = ReferenceConfig {
        exposure: 0.25,
        ..ReferenceConfig::default()
            .with_resolution(35, 23)
            .with_spp(2)
    };
    let raw = ReferenceRenderer::new(d)
        .render_presenter_scene(d, q, &presenter, &config)
        .unwrap();
    let shot = presenter
        .capture_reference_screenshot(d, q, &config)
        .unwrap();
    assert_eq!(shot.exposure, 0.25 * 0.75 * 0.5);
    assert_eq!(presenter.read_exposure_state(d, q), 0.5);
    assert!(raw.pixels.iter().any(|p| p[0] > 1.0));
    assert_eq!(raw.pixels.len(), shot.image.pixels.len());
    for (a, b) in raw
        .pixels
        .iter()
        .flatten()
        .zip(shot.image.pixels.iter().flatten())
    {
        assert!((a - b).abs() < 1e-5);
    }
    assert_ne!(
        raw.encode_agx_png(config.exposure),
        shot.image.encode_agx_png(shot.exposure)
    );
}

#[test]
fn eye_adapt_cave_64bin_histogram_and_asymmetric_dt_pupil() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::airless());

    let mut builder = S64Builder::new();
    let bright_wall = builder.build_for_chunk_material(&[3u16; CHUNK_VOLUME]); // emission 18.0
    let cave_wall = builder.build_for_chunk_material(&[2u16; CHUNK_VOLUME]); // dark matte 0.02

    presenter.set_camera_origin(16, 16, 4);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.0, -1.0); // Sun behind wall so cave wall is unlit dark

    // A 67×45 viewport leaves a partial footprint on each axis.
    presenter.set_render_scale(&gpu.device, cosmos_render::RenderScale::new(0.7));
    // 1. Dark -> Bright pupil contraction (TAU_BRIGHT = 1.0 s):
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &bright_wall)
        .expect("insert bright wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_exposure(&gpu.queue, 1.0); // initial adapted_log_lum = log2(0.18) ~ -2.474
    let initial = presenter.readback_exposure_state(&gpu.device, &gpu.queue);
    let init_log = initial[1];
    // A paused frame should not change the pupil, even in front of a beacon.
    presenter.set_delta_time_s(0.0);
    let (w, h, hdr) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
    assert_eq!(
        presenter.readback_exposure_state(&gpu.device, &gpu.queue),
        initial
    );
    assert_eq!((w, h), (67, 45));
    let mut luminance = hdr
        .iter()
        .map(|[r, g, b, _]| r.mul_add(0.2126, g.mul_add(0.7152, b * 0.0722)))
        .collect::<Vec<_>>();
    luminance.sort_unstable_by(f32::total_cmp);
    let measured = luminance[luminance.len() / 2].log2();

    presenter.set_delta_time_s(0.5);
    let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let after_bright_single = presenter.readback_exposure_state(&gpu.device, &gpu.queue);
    let bright_delta_single = after_bright_single[1] - init_log;
    assert!(
        after_bright_single[0] < 0.7 && bright_delta_single > 1.0,
        "64-bin histogram must contract exposure rapidly on bright scene: {after_bright_single:?}"
    );

    // The uniform emissive wall fills the field of view. Undo the one-second
    // pupil response. Its target must lie within half a histogram bin of the
    // HDR luminance, with one of the 64 slots reserved for black.
    let target = init_log + bright_delta_single / -(-0.5_f32).exp_m1();
    let half_bin = (6.0 + 8.0) / 63.0 / 2.0;
    assert!(
        (target - measured).abs() <= half_bin,
        "meter {target}, HDR {measured}"
    );

    // Frame-rate independence check: 10 steps of dt = 0.05 s must match 1 step of dt = 0.5 s!
    presenter.reset_exposure(&gpu.queue, 1.0);
    presenter.set_delta_time_s(0.05);
    for f in 1..=10u32 {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    }
    let after_bright_ten = presenter.readback_exposure_state(&gpu.device, &gpu.queue);
    assert!(
        (after_bright_ten[1] - after_bright_single[1]).abs() < 0.08,
        "pupil adaptation must be frame-rate independent: 1x0.5s={after_bright_single:?}, 10x0.05s={after_bright_ten:?}"
    );

    // 2. Bright -> Dark cave dilation (TAU_DARK = 5.0 s, 5x slower than contraction!):
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &cave_wall)
        .expect("insert dark cave wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_exposure(&gpu.queue, 1.0); // same starting log_lum = -2.474

    presenter.set_delta_time_s(0.5);
    let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let after_cave_half_s = presenter.readback_exposure_state(&gpu.device, &gpu.queue);
    let cave_delta = (after_cave_half_s[1] - init_log).abs();

    // After 0.5 s: contraction fraction is 1 - exp(-0.5/1.0) = 39.3%,
    // whereas dark dilation fraction is 1 - exp(-0.5/5.0) = 9.5% (~4.1x slower!).
    assert!(
        after_cave_half_s[0] > 1.15 && bright_delta_single > cave_delta * 2.5,
        "dark cave dilation (5s tau) must be markedly slower than bright contraction (1s tau): bright_delta={bright_delta_single}, cave_delta={cave_delta}, cave_state={after_cave_half_s:?}"
    );

    // After sustained dark cave adaptation (~10 s), exposure rises cleanly toward MAX_EXPOSURE.
    presenter.set_delta_time_s(1.0);
    for f in 1..=12u32 {
        presenter.set_frame_index(f);
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    }
    let after_cave_adapted = presenter.readback_exposure_state(&gpu.device, &gpu.queue);
    assert!(
        after_cave_adapted[0] > 4.0,
        "sustained dark cave adaptation must raise exposure significantly: {after_cave_adapted:?}"
    );
}

#[test]
fn night_sky_renders_lunar_phases_star_occultation_and_milky_way() {
    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 128, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_offset(0.5, 1.62, 0.5);
    // Look up into the clear midnight sky along -Z / +Y.
    presenter.set_camera_angles(0.0, 0.50);

    // Place an airless natural moon directly along the camera view ray (~3.0 deg angular radius).
    let pitch = 0.50_f32;
    let moon_dir = [0.0_f32, pitch.sin(), -pitch.cos()];
    let dist = 240_000.0_f64;
    let moon_desc = PlanetImpostorDesc {
        center_m: [
            (f64::from(moon_dir[0]) * dist).round() as i64,
            20 + (f64::from(moon_dir[1]) * dist).round() as i64,
            (f64::from(moon_dir[2]) * dist).round() as i64,
        ],
        radius_m: 12_500.0,
        albedo: [0.80, 0.80, 0.77],
        atmosphere_height_m: 0.0,
        atmosphere_tint: [0.0, 0.0, 0.0],
        atmosphere_intensity: 0.0,
    };
    let moon = PlanetImpostorGpu::from_desc(&moon_desc, [0, 20, 0], [0.5, 1.62, 0.5]);
    // Subtract the same sky pixel for pixel. An off-axis sky ring can
    // include a directional twilight gradient or a bright star.
    let mut phase = |[x, y, z]: [f32; 3]| {
        presenter.set_sun_direction(x, y, z);
        presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &[]);
        let (_, _, sky) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &[moon]);
        let (w, h, image) = presenter.render_and_readback_hdr_buffer(&gpu.device, &gpu.queue);
        let mut energy = 0.0;
        for y in (h / 2 - 12)..(h / 2 + 12) {
            for x in (w / 2 - 12)..(w / 2 + 12) {
                let i = (y * w + x) as usize;
                let excess = |c: usize| image[i][c] - sky[i][c];
                energy += (0.2126 * excess(0) + 0.7152 * excess(1) + 0.0722 * excess(2)).max(0.0);
            }
        }
        (energy, w, h, image)
    };
    let (full_e, w, h, full_hdr) = phase([0.0, -pitch.sin(), pitch.cos()]);
    let half_e = phase([0.86, -0.51, 0.0]).0;
    let crescent_e = phase([0.45, -0.45, -0.77]).0;

    assert!(
        full_e > half_e * 1.35 && half_e > crescent_e * 1.35 && crescent_e > 0.4,
        "lunar phases must decrease monotonically from full -> quarter -> crescent: full={full_e:.2}, half={half_e:.2}, crescent={crescent_e:.2}"
    );

    // 4. Night sky away from the moon must show visible stars through Earth's night atmosphere.
    let mut night_star_pixels = 0usize;
    for y in 0..h {
        for x in 0..w {
            if x.abs_diff(w / 2) < 18 && y.abs_diff(h / 2) < 18 {
                continue;
            }
            let p = full_hdr[(y * w + x) as usize];
            let lum = p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722;
            if lum > 0.12 {
                night_star_pixels += 1;
            }
        }
    }
    assert!(
        night_star_pixels >= 12,
        "midnight sky must reveal visible twinkling stars (found {night_star_pixels})"
    );
}

#[test]
#[ignore = "manual night sky & moon phase visual render"]
fn dump_night_sky_moon_phases() {
    let out_dir = std::env::var("COSMOS_NIGHT_GALLERY_DIR").expect("set COSMOS_NIGHT_GALLERY_DIR");
    std::fs::create_dir_all(&out_dir).expect("create night gallery dir");

    let gpu = shared_test_gpu();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, 1280, 720);
    presenter.set_quality(QualityTier::HIGH);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &water_and_scene_palette());
    presenter.set_atmosphere(PlanetAtmosphereConfig::earth_like());
    presenter.set_camera_origin(0, 20, 0);
    presenter.set_camera_offset(0.5, 1.62, 0.5);
    let pitch = 0.44_f32;
    presenter.set_camera_angles(0.0, pitch);
    presenter.set_camera_fov_degrees(62.0);

    // Place the moon slightly right of centre so the Milky Way & stars frame it cleanly.
    let moon_dir = [0.16_f32, pitch.sin() + 0.06, -pitch.cos()];
    let len =
        (moon_dir[0] * moon_dir[0] + moon_dir[1] * moon_dir[1] + moon_dir[2] * moon_dir[2]).sqrt();
    let moon_dir = [moon_dir[0] / len, moon_dir[1] / len, moon_dir[2] / len];
    let dist = 240_000.0_f64;
    let moon_desc = PlanetImpostorDesc {
        center_m: [
            (f64::from(moon_dir[0]) * dist).round() as i64,
            20 + (f64::from(moon_dir[1]) * dist).round() as i64,
            (f64::from(moon_dir[2]) * dist).round() as i64,
        ],
        radius_m: 12_500.0,
        albedo: [0.80, 0.80, 0.77],
        atmosphere_height_m: 0.0,
        atmosphere_tint: [0.0, 0.0, 0.0],
        atmosphere_intensity: 0.0,
    };
    let moon = PlanetImpostorGpu::from_desc(&moon_desc, [0, 20, 0], [0.5, 1.62, 0.5]);
    presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &[moon]);

    let phases = [
        ("night_crescent_moon.png", [0.42_f32, -0.45, -0.78]),
        ("night_quarter_moon.png", [0.88_f32, -0.46, 0.10]),
        ("night_full_moon.png", [-0.14_f32, -0.48, 0.86]),
    ];
    for (name, sun) in phases {
        presenter.set_sun_direction(sun[0], sun[1], sun[2]);
        presenter.reset_temporal_history();
        presenter.reset_exposure_state(&gpu.queue, 5.5);
        let frame = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let png = encode_rgb8_png(frame.width, frame.height, &frame.rgb);
        std::fs::write(format!("{out_dir}/{name}"), png).expect("write night phase png");
    }
}
