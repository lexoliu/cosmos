//! Physical acoustic models: flood-fill Sabine RT60 reverb, medium classification,
//! ISO 9613-1 atmospheric absorption lookup table, and medium-aware Doppler shift.

use std::collections::VecDeque;

use cosmos_core::coord::WorldPos;
use cosmos_core::material::{MaterialRegistry, Phase};
use glam::{DVec3, Vec3};
use rustc_hash::FxHashSet;

use crate::system::{AcousticMedium, ReverbModelConfig, STANDARD_AIR_SOUND_SPEED_MPS};
use crate::voxel_props::{
    AcousticVoxelSample, AcousticWorldView, STANDARD_ATMOSPHERE_PA, THIN_ATMOSPHERE_MAX_PA,
};

/// Canonical 3 acoustic frequency bands in Hz (`[low, mid, high]`).
pub const ACOUSTIC_BAND_FREQUENCIES_HZ: [f32; 3] = [250.0, 1000.0, 4000.0];

const TEMP_BANDS_K: [f32; 6] = [220.0, 260.0, 285.0, 300.0, 325.0, 360.0];
const PRESSURE_BANDS_PA: [f32; 6] = [
    10_000.0, 35_000.0, 70_000.0, 101_325.0, 150_000.0, 250_000.0,
];
const HUMIDITY_BANDS_01: [f32; 6] = [0.05, 0.20, 0.40, 0.60, 0.80, 0.98];

/// Classifies the listener or source `AcousticMedium` from a voxel sample and material registry.
#[must_use]
pub fn classify_voxel_medium(
    sample: AcousticVoxelSample,
    materials: &MaterialRegistry,
) -> AcousticMedium {
    if sample.is_vacuum {
        return AcousticMedium::Vacuum;
    }
    if sample.is_underwater(materials) {
        return AcousticMedium::Underwater;
    }
    let gas_sound_speed = |mat_id| {
        materials
            .get(mat_id)
            .filter(|def| def.phase_at_293k == Phase::Gas && def.sound_speed > 0.0)
            .map(|def| def.sound_speed)
    };
    let sound_speed = if sample.fluid_type != 0 && sample.fluid_level > 0 {
        gas_sound_speed(sample.fluid_type)
    } else {
        None
    }
    .or_else(|| gas_sound_speed(sample.material))
    .unwrap_or(STANDARD_AIR_SOUND_SPEED_MPS);

    if sample.pressure_pa < THIN_ATMOSPHERE_MAX_PA {
        let density = (sample.pressure_pa / THIN_ATMOSPHERE_MAX_PA).clamp(0.0, 1.0);
        AcousticMedium::ThinAtmosphere {
            density,
            sound_speed,
        }
    } else {
        AcousticMedium::Atmosphere { sound_speed }
    }
}

/// Computes medium-aware Doppler pitch ratio (`f_obs / f_src`).
///
/// Uses the local medium `sound_speed_mps` rather than a hardcoded 343 m/s.
/// Returns `0.0` in vacuum (`sound_speed_mps <= 0.0`).
#[must_use]
pub fn compute_doppler_pitch_ratio(
    source_pos_m: DVec3,
    source_vel_mps: Vec3,
    listener_pos_m: DVec3,
    listener_vel_mps: Vec3,
    sound_speed_mps: f32,
) -> f32 {
    if sound_speed_mps <= 0.0 || !sound_speed_mps.is_finite() {
        return 0.0;
    }
    let delta = listener_pos_m - source_pos_m;
    let dist_sq = delta.length_squared();
    if dist_sq <= 1e-8 {
        return 1.0;
    }
    let u = (delta / dist_sq.sqrt()).as_vec3();

    // Positive v_l: listener moving toward source; positive v_s: source moving toward listener.
    let v_l = listener_vel_mps.dot(-u);
    let v_s = source_vel_mps.dot(u);

    let c = sound_speed_mps;
    let denom = (c - v_s.clamp(-2.0 * c, 0.95 * c)).max(0.05 * c);
    let numer = (c + v_l.clamp(-0.95 * c, 2.0 * c)).max(0.05 * c);
    (numer / denom).clamp(0.25, 4.0)
}

/// Output of air-voxel flood-fill Sabine reverb estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SabineReverbEstimate {
    /// True if the flood fill was bounded by solid geometry before hitting the voxel cap.
    pub enclosed: bool,
    /// Estimated air volume in cubic metres (`1 voxel = 1 m^3`).
    pub volume_m3: f32,
    /// Total effective absorption area `A = sum(S_i * alpha_i)` in square metres.
    pub absorption_area_m2: f32,
    /// Sabine reverberation time `RT60 = 0.161 * V / A` in seconds.
    pub rt60_seconds: f32,
    /// Mapped Kira reverb feedback (`0.0..=1.0`).
    pub feedback: f64,
    /// Mapped Kira high-frequency damping (`0.0..=1.0`).
    pub damping: f64,
    /// Mapped Kira stereo width (`0.0..=1.0`).
    pub stereo_width: f64,
    /// Mapped Kira wet mix (`0.0..=1.0`).
    pub wet_mix: f32,
}

impl Default for SabineReverbEstimate {
    fn default() -> Self {
        Self {
            enclosed: false,
            volume_m3: 0.0,
            absorption_area_m2: 0.0,
            rt60_seconds: 0.0,
            feedback: 0.1,
            damping: 0.5,
            stereo_width: 0.5,
            wet_mix: 0.0,
        }
    }
}

/// Estimates room acoustics via bounded 6-connected air-voxel flood fill from the listener.
#[derive(Debug, Default)]
pub struct SabineReverbEstimator;

const CARDINAL_NEIGHBORS: [(i64, i64, i64); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

struct FloodFillTotals {
    air_voxels: usize,
    absorption_area_m2: f64,
    solid_face_count: u64,
    high_band_absorption_sum: f64,
    low_band_absorption_sum: f64,
    hit_cap: bool,
}

impl SabineReverbEstimator {
    /// Flood-fills air voxels around `listener_pos` up to `config.max_flood_fill_voxels`,
    /// computes `RT60_seconds = 0.161 * V_m^3 / A_m^2`, and maps it to Kira reverb controls.
    #[must_use]
    pub fn estimate(
        world: &impl AcousticWorldView,
        materials: &MaterialRegistry,
        listener_pos: WorldPos,
        config: ReverbModelConfig,
    ) -> SabineReverbEstimate {
        let start_sample = world.sample_voxel(listener_pos, materials);
        if start_sample.is_vacuum {
            return SabineReverbEstimate::default();
        }
        if start_sample.is_underwater(materials) {
            return SabineReverbEstimate {
                enclosed: true,
                volume_m3: 1.0,
                absorption_area_m2: 1.0,
                rt60_seconds: 0.15,
                feedback: 0.35,
                damping: 0.9,
                stereo_width: 0.4,
                wet_mix: 0.2,
            };
        }
        if start_sample.acoustic_material(materials).is_some() {
            return SabineReverbEstimate::default();
        }

        let max_voxels = usize::try_from(config.max_flood_fill_voxels.max(1)).unwrap_or(16_384);
        let totals = flood_fill_room(world, materials, listener_pos, max_voxels);
        build_reverb_estimate(&totals, config.sabine_constant)
    }
}

fn flood_fill_room(
    world: &impl AcousticWorldView,
    materials: &MaterialRegistry,
    listener_pos: WorldPos,
    max_voxels: usize,
) -> FloodFillTotals {
    let mut visited: FxHashSet<WorldPos> = FxHashSet::default();
    let mut queue: VecDeque<WorldPos> = VecDeque::new();
    visited.reserve(max_voxels.min(1024));
    visited.insert(listener_pos);
    queue.push_back(listener_pos);

    let mut absorption_area_m2 = 0.0_f64;
    let mut solid_face_count = 0_u64;
    let mut high_band_absorption_sum = 0.0_f64;
    let mut low_band_absorption_sum = 0.0_f64;
    let mut hit_cap = false;

    while let Some(pos) = queue.pop_front() {
        for (dx, dy, dz) in CARDINAL_NEIGHBORS {
            let nb = WorldPos {
                x: pos.x + dx,
                y: pos.y + dy,
                z: pos.z + dz,
            };
            if visited.contains(&nb) {
                continue;
            }
            let nb_sample = world.sample_voxel(nb, materials);
            if let Some(mat_id) = nb_sample.acoustic_material(materials) {
                let alpha_bands = materials
                    .get(mat_id)
                    .map_or([0.2, 0.2, 0.2], |def| def.sound_absorption);
                let mean_alpha =
                    f64::from((alpha_bands[0] + alpha_bands[1] + alpha_bands[2]) / 3.0)
                        .clamp(0.01, 0.99);
                absorption_area_m2 += mean_alpha;
                low_band_absorption_sum += f64::from(alpha_bands[0].clamp(0.01, 0.99));
                high_band_absorption_sum += f64::from(alpha_bands[2].clamp(0.01, 0.99));
                solid_face_count += 1;
            } else if nb_sample.is_vacuum {
                absorption_area_m2 += 1.0;
                solid_face_count += 1;
            } else if visited.len() < max_voxels {
                visited.insert(nb);
                queue.push_back(nb);
            } else {
                hit_cap = true;
                absorption_area_m2 += 1.0;
            }
        }
    }

    if !queue.is_empty() {
        hit_cap = true;
        absorption_area_m2 += f64::from(u32::try_from(queue.len()).unwrap_or(u32::MAX));
    }

    FloodFillTotals {
        air_voxels: visited.len(),
        absorption_area_m2,
        solid_face_count,
        high_band_absorption_sum,
        low_band_absorption_sum,
        hit_cap,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn build_reverb_estimate(totals: &FloodFillTotals, sabine_constant: f32) -> SabineReverbEstimate {
    let volume_m3 = totals.air_voxels as f32;
    let absorption_area = totals.absorption_area_m2.max(0.01) as f32;
    let raw_rt60 = sabine_constant * volume_m3 / absorption_area;
    let rt60_seconds = if totals.hit_cap {
        raw_rt60.min(0.18)
    } else {
        raw_rt60.clamp(0.0, 12.0)
    };

    let feedback = if rt60_seconds <= 0.02 {
        0.05
    } else {
        (-0.25_f64 / f64::from(rt60_seconds)).exp().clamp(0.1, 0.96)
    };

    let damping = if totals.solid_face_count > 0 {
        let count = totals.solid_face_count as f64;
        let avg_high = totals.high_band_absorption_sum / count;
        let avg_low = totals.low_band_absorption_sum / count;
        0.6_f64
            .mul_add(avg_high / (avg_low + avg_high + 1e-4), 0.2)
            .clamp(0.1, 0.95)
    } else {
        0.5
    };

    let wet_mix = if totals.hit_cap {
        0.04
    } else {
        (rt60_seconds / 4.0).clamp(0.08, 0.55)
    };

    SabineReverbEstimate {
        enclosed: !totals.hit_cap,
        volume_m3,
        absorption_area_m2: absorption_area,
        rt60_seconds,
        feedback,
        damping,
        stereo_width: if totals.hit_cap { 0.3 } else { 0.85 },
        wet_mix,
    }
}

/// Computes ISO 9613-1 atmospheric sound absorption coefficient in `dB / m`
/// (`alpha_classical(T, P) + alpha_O2(T, P, humidity) + alpha_N2(T, P, humidity)`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn iso9613_alpha_db_per_m(
    temperature_k: f32,
    pressure_pa: f32,
    relative_humidity_01: f32,
    frequency_hz: f32,
) -> f32 {
    if pressure_pa <= 0.0 || temperature_k <= 50.0 || frequency_hz <= 0.0 {
        return 0.0;
    }

    let t = f64::from(temperature_k.clamp(120.0, 1200.0));
    let p_rel = f64::from(pressure_pa) / f64::from(STANDARD_ATMOSPHERE_PA);
    let rh_percent = f64::from(relative_humidity_01.clamp(0.0, 1.0)) * 100.0;
    let f = f64::from(frequency_hz);

    let t0 = 293.15_f64;
    let t01 = 273.16_f64;
    let t_rel = t / t0;

    // Saturation vapour pressure ratio (ISO 9613-1 Annex B).
    let c_sat = (-6.8346_f64).mul_add((t01 / t).powf(1.261), 4.6151);
    let psat_over_pr = 10.0_f64.powf(c_sat);
    let h = rh_percent * (psat_over_pr / p_rel.max(1e-4));

    let oxygen_freq = p_rel * (4.04e4 * h).mul_add((0.02 + h) / (0.391 + h), 24.0);
    let nitrogen_freq = p_rel
        * t_rel.powf(-0.5)
        * (280.0 * h).mul_add((-4.170 * (t_rel.powf(-1.0 / 3.0) - 1.0)).exp(), 9.0);

    let f2 = f * f;
    let alpha_classical = 1.84e-11 * (1.0 / p_rel.max(1e-4)) * t_rel.sqrt();
    let o2_term = 0.01275 * (-2239.1 / t).exp() / (oxygen_freq + f2 / oxygen_freq.max(1e-6));
    let n2_term = 0.1068 * (-3352.0 / t).exp() / (nitrogen_freq + f2 / nitrogen_freq.max(1e-6));

    let alpha_db_m = 8.686 * f2 * t_rel.powf(-2.5).mul_add(o2_term + n2_term, alpha_classical);
    alpha_db_m.max(0.0) as f32
}

/// Quantized ISO 9613-1 lookup table indexed by
/// `(temperature_band, pressure_band, humidity_band, frequency_band)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Iso9613LookupTable {
    table: [[[[f32; 3]; 6]; 6]; 6],
}

impl Default for Iso9613LookupTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Iso9613LookupTable {
    /// Precomputes the `(6 x 6 x 6 x 3)` ISO 9613-1 absorption table (`dB / m`).
    #[must_use]
    pub fn new() -> Self {
        let mut table = [[[[0.0_f32; 3]; 6]; 6]; 6];
        for (ti, &temp) in TEMP_BANDS_K.iter().enumerate() {
            for (pi, &pres) in PRESSURE_BANDS_PA.iter().enumerate() {
                for (hi, &hum) in HUMIDITY_BANDS_01.iter().enumerate() {
                    for (fi, &freq) in ACOUSTIC_BAND_FREQUENCIES_HZ.iter().enumerate() {
                        table[ti][pi][hi][fi] = iso9613_alpha_db_per_m(temp, pres, hum, freq);
                    }
                }
            }
        }
        Self { table }
    }

    /// Looks up `(low, mid, high)` absorption in `dB / m` for atmospheric conditions.
    #[must_use]
    pub fn lookup_bands_db_per_m(
        &self,
        temperature_k: f32,
        pressure_pa: f32,
        relative_humidity_01: f32,
    ) -> [f32; 3] {
        if pressure_pa <= 0.0 {
            return [0.0; 3];
        }
        let ti = nearest_band_index(&TEMP_BANDS_K, temperature_k);
        let pi = nearest_band_index(&PRESSURE_BANDS_PA, pressure_pa);
        let hi = nearest_band_index(&HUMIDITY_BANDS_01, relative_humidity_01.clamp(0.0, 1.0));
        self.table[ti][pi][hi]
    }

    /// Computes linear amplitude attenuation `[low, mid, high]` over `distance_m`.
    #[must_use]
    pub fn band_transmission(
        &self,
        temperature_k: f32,
        pressure_pa: f32,
        relative_humidity_01: f32,
        distance_m: f32,
    ) -> [f32; 3] {
        if pressure_pa <= 0.0 {
            return [0.0; 3];
        }
        let d = distance_m.max(0.0);
        let alphas = self.lookup_bands_db_per_m(temperature_k, pressure_pa, relative_humidity_01);
        [
            10.0_f32.powf(-alphas[0] * d / 20.0).clamp(0.0, 1.0),
            10.0_f32.powf(-alphas[1] * d / 20.0).clamp(0.0, 1.0),
            10.0_f32.powf(-alphas[2] * d / 20.0).clamp(0.0, 1.0),
        ]
    }
}

fn nearest_band_index<const N: usize>(bands: &[f32; N], value: f32) -> usize {
    let mut best_idx = 0;
    let mut best_dist = f32::INFINITY;
    for (idx, &band) in bands.iter().enumerate() {
        let dist = (band - value).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::world::VoxelWorld;
    use glam::{DVec3, Vec3};

    use crate::system::{AcousticMedium, ReverbModelConfig, UNDERWATER_LOW_PASS_HZ};
    use crate::voxel_props::{AcousticVoxelSample, VoxelWorldAcousticView};

    use super::{
        Iso9613LookupTable, SabineReverbEstimator, classify_voxel_medium,
        compute_doppler_pitch_ratio, iso9613_alpha_db_per_m,
    };

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    fn air_voxel() -> Voxel {
        Voxel {
            material: 0,
            fluid_type: 0,
            fluid_level: 0,
            temperature: 293,
            pressure: 101,
        }
    }

    fn build_closed_room(
        materials: &MaterialRegistry,
        inner_size: i64,
        wall_material: &str,
    ) -> VoxelWorld {
        let mat_id = materials.id_of(wall_material).expect("wall material");
        let mut world = VoxelWorld::new();
        for x in 0..=(inner_size + 1) {
            for y in 0..=(inner_size + 1) {
                for z in 0..=(inner_size + 1) {
                    let on_wall = x == 0
                        || y == 0
                        || z == 0
                        || x == inner_size + 1
                        || y == inner_size + 1
                        || z == inner_size + 1;
                    let voxel = if on_wall {
                        Voxel {
                            material: mat_id,
                            ..air_voxel()
                        }
                    } else {
                        air_voxel()
                    };
                    world.set_voxel(WorldPos { x, y, z }, voxel);
                }
            }
        }
        world
    }

    #[test]
    fn sabine_rt60_scales_proportionally_with_room_volume() {
        let materials = test_materials();
        let small_world = build_closed_room(&materials, 3, "stone");
        let large_world = build_closed_room(&materials, 9, "stone");

        let small_view = VoxelWorldAcousticView::new(&small_world, &materials);
        let large_view = VoxelWorldAcousticView::new(&large_world, &materials);

        let small = SabineReverbEstimator::estimate(
            &small_view,
            &materials,
            WorldPos { x: 2, y: 2, z: 2 },
            ReverbModelConfig::default(),
        );
        let large = SabineReverbEstimator::estimate(
            &large_view,
            &materials,
            WorldPos { x: 5, y: 5, z: 5 },
            ReverbModelConfig::default(),
        );

        assert!(small.enclosed);
        assert!(large.enclosed);
        assert!(large.volume_m3 > small.volume_m3 * 20.0);
        assert!(
            large.rt60_seconds > small.rt60_seconds * 2.5,
            "expected large hall RT60 ({}) >> small room RT60 ({})",
            large.rt60_seconds,
            small.rt60_seconds
        );
        assert!(large.feedback > small.feedback);
    }

    #[test]
    fn open_air_has_minimal_reverb_and_vacuum_is_silent() {
        let materials = test_materials();
        let mut world = VoxelWorld::new();
        for x in -4..=4 {
            for y in -4..=4 {
                for z in -4..=4 {
                    world.set_voxel(WorldPos { x, y, z }, air_voxel());
                }
            }
        }
        let view = VoxelWorldAcousticView::new(&world, &materials);
        let open = SabineReverbEstimator::estimate(
            &view,
            &materials,
            WorldPos { x: 0, y: 0, z: 0 },
            ReverbModelConfig {
                max_flood_fill_voxels: 64,
                sabine_constant: 0.161,
            },
        );
        assert!(!open.enclosed);
        assert!(open.wet_mix < 0.1);

        let vacuum_medium = classify_voxel_medium(AcousticVoxelSample::default(), &materials);
        assert_eq!(vacuum_medium, AcousticMedium::Vacuum);
        assert_eq!(vacuum_medium.effect().gain, 0.0);
        assert_eq!(vacuum_medium.sound_speed(), 0.0);
    }

    #[test]
    fn dense_gas_with_high_fluid_level_is_not_underwater_or_solid() {
        use cosmos_core::material::{MaterialDef, Phase, StaticMaterialEntry};

        let mut helium_def = MaterialDef::vacuum();
        helium_def.density = 0.166;
        helium_def.phase_at_293k = Phase::Gas;
        helium_def.sound_speed = 1007.0;
        helium_def.sound_absorption = [0.0, 0.0, 0.0];

        let mut water_def = MaterialDef::vacuum();
        water_def.density = 1000.0;
        water_def.phase_at_293k = Phase::Liquid;
        water_def.sound_speed = 1480.0;

        let entries: &'static [StaticMaterialEntry] = Box::leak(Box::new([
            StaticMaterialEntry {
                name: "helium",
                id: 1,
                def: helium_def,
            },
            StaticMaterialEntry {
                name: "water",
                id: 2,
                def: water_def,
            },
        ]));
        let materials = MaterialRegistry::from_static_entries(entries);

        let dense_helium = AcousticVoxelSample {
            material: 0,
            fluid_type: 1,
            fluid_level: 220,
            temperature_k: 293.0,
            pressure_pa: 185_000.0,
            is_vacuum: false,
        };
        assert!(!dense_helium.is_underwater(&materials));
        assert_eq!(dense_helium.acoustic_material(&materials), None);
        assert_eq!(
            classify_voxel_medium(dense_helium, &materials),
            AcousticMedium::Atmosphere {
                sound_speed: 1007.0,
            }
        );

        let submerged_water = AcousticVoxelSample {
            material: 0,
            fluid_type: 2,
            fluid_level: 200,
            temperature_k: 293.0,
            pressure_pa: 101_325.0,
            is_vacuum: false,
        };
        assert!(submerged_water.is_underwater(&materials));
        assert_eq!(submerged_water.acoustic_material(&materials), Some(2));
        assert_eq!(
            classify_voxel_medium(submerged_water, &materials),
            AcousticMedium::Underwater
        );
    }

    #[test]
    fn underwater_voxel_triggers_800hz_lpf_and_water_sound_speed() {
        let materials = test_materials();
        let water_id = materials.id_of("water").expect("water");
        let voxel = Voxel {
            material: 0,
            fluid_type: u8::try_from(water_id).expect("water id fits u8"),
            fluid_level: 200,
            temperature: 290,
            pressure: 101,
        };
        let medium = classify_voxel_medium(
            AcousticVoxelSample::from_voxel(voxel, materials.id_of("air")),
            &materials,
        );
        assert_eq!(medium, AcousticMedium::Underwater);
        assert_eq!(medium.sound_speed(), 1480.0);
        assert_eq!(medium.effect().low_pass_hz, Some(UNDERWATER_LOW_PASS_HZ));
    }

    #[test]
    fn iso9613_increases_with_frequency_and_varies_with_environment() {
        let low = iso9613_alpha_db_per_m(293.15, 101_325.0, 0.5, 250.0);
        let mid = iso9613_alpha_db_per_m(293.15, 101_325.0, 0.5, 1000.0);
        let high = iso9613_alpha_db_per_m(293.15, 101_325.0, 0.5, 4000.0);
        assert!(low > 0.0);
        assert!(mid > low);
        assert!(high > mid);

        let table = Iso9613LookupTable::new();
        let dry_tx = table.band_transmission(325.0, 101_325.0, 0.05, 100.0);
        let humid_tx = table.band_transmission(285.0, 150_000.0, 0.85, 100.0);
        assert_ne!(dry_tx, humid_tx);
        assert!(dry_tx[2] < dry_tx[0]);
    }

    #[test]
    fn doppler_shifts_up_when_approaching_down_when_receding_and_uses_medium_speed() {
        let approaching = compute_doppler_pitch_ratio(
            DVec3::new(0.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
            DVec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            343.0,
        );
        let receding = compute_doppler_pitch_ratio(
            DVec3::new(0.0, 0.0, 0.0),
            Vec3::new(-50.0, 0.0, 0.0),
            DVec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            343.0,
        );
        let helium_approaching = compute_doppler_pitch_ratio(
            DVec3::new(0.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
            DVec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            1007.0,
        );

        assert!(approaching > 1.1);
        assert!(receding < 0.9);
        assert!(approaching > helium_approaching && helium_approaching > 1.0);
        assert_eq!(
            compute_doppler_pitch_ratio(
                DVec3::ZERO,
                Vec3::new(10.0, 0.0, 0.0),
                DVec3::new(10.0, 0.0, 0.0),
                Vec3::ZERO,
                0.0,
            ),
            0.0
        );
    }
}
