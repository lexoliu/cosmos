//! Sparse farmland/crop overlays, optical-opacity and emissive greenhouse lighting,
//! irrigation coupling, and analytical offline chunk-reload catch-up.

use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::hash::BuildHasher;

use glam::DVec3;
use rustc_hash::FxHashMap;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::crop::{CropId, CropRegistry};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::VoxelWorld;

/// Per-voxel sparse crop growth overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct CropState {
    /// Index into `CropRegistry`.
    pub crop_id: CropId,
    /// Original ground voxel material restored on non-ratoon harvest.
    pub resting_material: MaterialId,
    /// Current growth stage index.
    pub stage: u8,
    /// Accumulated ticks within the current stage.
    pub progress: u32,
    /// Accumulated water stress deficit.
    pub water_deficit: f32,
    /// Accumulated nutrient stress deficit.
    pub nutrient_deficit: f32,
    /// Whether the final stage has completed and the crop can be harvested.
    pub harvestable: bool,
}

/// Per-voxel sparse soil moisture and nutrient overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct SoilState {
    /// Moisture fraction (`0.0..=1.0`).
    pub moisture: f32,
    /// Nutrient fraction (`0.0..=1.0`).
    pub nutrient: f32,
}

/// Sparse agriculture overlay storage for one `32^3` chunk.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ChunkAgriData {
    /// Active crops keyed by chunk-local position.
    pub crops: FxHashMap<LocalPos, CropState>,
    /// Farmland/soil state keyed by chunk-local position.
    pub soils: FxHashMap<LocalPos, SoilState>,
}

/// Cached environmental conditions used for analytical offline crop catch-up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgriEnvSummary {
    /// Effective optical light (`0.0..=1.0`) combining sky transmittance and lamps.
    pub light: f32,
    /// Ambient temperature in Kelvin (`K`).
    pub temperature_k: f32,
    /// Whether adjacent water or irrigation is present.
    pub irrigated: bool,
}

impl AgriEnvSummary {
    /// Samples the current world environment around `world_pos`.
    #[must_use]
    pub fn sample_from_world(
        world: &VoxelWorld,
        world_pos: WorldPos,
        materials: &MaterialRegistry,
        planet_center: Option<WorldPos>,
        sky_light: f32,
        config: AgricultureConfig,
    ) -> Self {
        let voxel = world.get_voxel(world_pos);
        let water_material = materials.id_of("water").unwrap_or(0);
        let (coord, local_pos) = world_pos.to_chunk_and_local();
        let light = compute_light_at(
            world,
            world_pos,
            materials,
            planet_center,
            sky_light,
            config.max_light_checks,
            config.emissive_radius,
            config.emissive_threshold,
        );
        Self {
            light,
            temperature_k: voxel.temperature_kelvin(),
            irrigated: water_material != 0
                && has_adjacent_water(world, coord, local_pos, water_material),
        }
    }
}

/// Global tuning constants for soil evaporation, irrigation, and optical light checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgricultureConfig {
    /// Baseline soil moisture loss per tick at 293 K.
    pub evaporation_per_tick: f32,
    /// Moisture added per tick by adjacent water.
    pub irrigation_gain: f32,
    /// Moisture threshold above which root oxygen deprivation slows growth.
    pub overwatered_threshold: f32,
    /// Water stress penalty added per tick while overwatered.
    pub overwatered_penalty: f32,
    /// Number of ray steps along `+r_hat` for sky transmittance.
    pub max_light_checks: u8,
    /// Search radius in voxels for nearby emissive blocks/lamps.
    pub emissive_radius: u8,
    /// Minimum material/lamp emission required to illuminate crops.
    pub emissive_threshold: f32,
    /// Ambient sky illumination (`0.0..=1.0`).
    pub sky_light: f32,
}

impl Default for AgricultureConfig {
    fn default() -> Self {
        Self {
            evaporation_per_tick: 0.01,
            irrigation_gain: 0.25,
            overwatered_threshold: 0.9,
            overwatered_penalty: 0.25,
            max_light_checks: 8,
            emissive_radius: 4,
            emissive_threshold: 0.1,
            sky_light: 1.0,
        }
    }
}

/// Summary counters emitted by [`step_agriculture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgricultureStepStats {
    /// Number of crops whose growth progress incremented.
    pub progressed_crops: usize,
    /// Number of crops that advanced to a new growth stage.
    pub stage_advances: usize,
    /// Number of crops that became harvestable this tick.
    pub harvestable_crops: usize,
    /// Number of soil cells whose moisture increased from adjacent water.
    pub irrigated_soils: usize,
    /// Number of crops experiencing water, nutrient, light, or temperature stress.
    pub stressed_crops: usize,
}

/// Summary counters emitted by [`catch_up_chunk_agriculture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgriCatchUpStats {
    /// Number of crops evaluated during catch-up.
    pub crops_evaluated: usize,
    /// Number of crops that advanced to their next stage.
    pub stage_advances: usize,
    /// Number of crops that reached harvestable maturity.
    pub harvestable_crops: usize,
    /// Offline duration supplied in ticks.
    pub ticks_applied: u64,
}

/// Error returned by player/script planting, fertilizing, and harvesting operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgricultureActionError {
    /// Target coordinate has no soil overlay.
    MissingSoil,
    /// Target coordinate already contains a crop.
    CropAlreadyPresent,
    /// Target coordinate has no crop overlay.
    MissingCrop,
    /// Target crop has not yet reached maturity.
    CropNotHarvestable,
    /// Seed material ID does not correspond to any entry in `CropRegistry`.
    UnknownSeedMaterial(MaterialId),
}

impl Display for AgricultureActionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingSoil => f.write_str("target is missing soil overlay"),
            Self::CropAlreadyPresent => f.write_str("target already contains a crop"),
            Self::MissingCrop => f.write_str("target is missing crop overlay"),
            Self::CropNotHarvestable => f.write_str("target crop is not harvestable"),
            Self::UnknownSeedMaterial(material) => {
                write!(f, "seed material {material} does not map to any crop")
            }
        }
    }
}

/// Additional planetary and dynamic lamp lighting context for agriculture updates.
#[derive(Debug, Default, Clone, Copy)]
pub struct AgricultureContext<'a> {
    /// Optional planet center used to orient sky light rays along local `+r_hat`.
    pub planet_center: Option<WorldPos>,
    /// Optional dynamic signal-lamp emissions keyed by world position.
    pub lamp_emissions: Option<&'a FxHashMap<WorldPos, f32>>,
}

/// Resolves the `CropId` whose `seed_material` equals `seed_material`.
#[must_use]
pub fn crop_for_seed_material(crops: &CropRegistry, seed_material: MaterialId) -> Option<CropId> {
    crops
        .iter()
        .find_map(|(crop_id, crop)| (crop.seed_material == seed_material).then_some(crop_id))
}

/// Plants a seed matching `seed_material` onto existing soil at `pos`.
///
/// # Errors
///
/// Returns [`AgricultureActionError`] if `pos` lacks soil, already holds a crop, or has an
/// unknown seed material.
///
/// # Panics
///
/// Panics if the resolved `CropId` is absent from `crops`.
pub fn plant_crop<S: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    crops: &CropRegistry,
    pos: WorldPos,
    seed_material: MaterialId,
) -> Result<(), AgricultureActionError> {
    let (coord, local) = pos.to_chunk_and_local();
    let chunk_agri = agriculture
        .get_mut(&coord)
        .ok_or(AgricultureActionError::MissingSoil)?;
    if !chunk_agri.soils.contains_key(&local) {
        return Err(AgricultureActionError::MissingSoil);
    }
    if chunk_agri.crops.contains_key(&local) {
        return Err(AgricultureActionError::CropAlreadyPresent);
    }
    let crop_id = crop_for_seed_material(crops, seed_material)
        .ok_or(AgricultureActionError::UnknownSeedMaterial(seed_material))?;
    let crop_def = crops
        .get(crop_id)
        .unwrap_or_else(|| panic!("missing crop definition {crop_id}"));
    let stage = crop_def.stage(0);
    let resting_material = world.get_voxel(pos).material;
    let mut voxel = world.get_voxel(pos);
    voxel.material = stage.model_material;
    let _ = world.set_voxel(pos, voxel);
    chunk_agri.crops.insert(
        local,
        CropState {
            crop_id,
            resting_material,
            stage: 0,
            progress: 0,
            water_deficit: 0.0,
            nutrient_deficit: 0.0,
            harvestable: false,
        },
    );
    Ok(())
}

/// Restores soil nutrient level at `pos` to `1.0`.
///
/// # Errors
///
/// Returns [`AgricultureActionError::MissingSoil`] if `pos` has no soil overlay.
pub fn fertilize_crop<S: BuildHasher>(
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    pos: WorldPos,
) -> Result<(), AgricultureActionError> {
    let (coord, local) = pos.to_chunk_and_local();
    let chunk_agri = agriculture
        .get_mut(&coord)
        .ok_or(AgricultureActionError::MissingSoil)?;
    let soil = chunk_agri
        .soils
        .get_mut(&local)
        .ok_or(AgricultureActionError::MissingSoil)?;
    soil.nutrient = 1.0;
    Ok(())
}

/// Harvests a mature crop at `pos`, either resetting to stage 0 (`can_ratoon`) or restoring
/// `resting_material`.
///
/// # Errors
///
/// Returns [`AgricultureActionError`] if `pos` lacks a crop or the crop is not yet harvestable.
///
/// # Panics
///
/// Panics if the crop's `crop_id` is absent from `crops`.
pub fn harvest_crop<S: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    crops: &CropRegistry,
    pos: WorldPos,
) -> Result<(), AgricultureActionError> {
    let (coord, local) = pos.to_chunk_and_local();
    let chunk_agri = agriculture
        .get_mut(&coord)
        .ok_or(AgricultureActionError::MissingCrop)?;
    let crop = chunk_agri
        .crops
        .get_mut(&local)
        .ok_or(AgricultureActionError::MissingCrop)?;
    if !crop.harvestable {
        return Err(AgricultureActionError::CropNotHarvestable);
    }
    let crop_def = crops
        .get(crop.crop_id)
        .unwrap_or_else(|| panic!("missing crop definition {}", crop.crop_id));
    let next_material;
    if crop_def.can_ratoon {
        crop.stage = 0;
        crop.progress = 0;
        crop.water_deficit = 0.0;
        crop.nutrient_deficit = 0.0;
        crop.harvestable = false;
        next_material = crop_def.stage(0).model_material;
    } else {
        next_material = crop.resting_material;
        chunk_agri
            .crops
            .remove(&local)
            .expect("harvested crop must still exist");
    }
    let mut voxel = world.get_voxel(pos);
    voxel.material = next_material;
    let _ = world.set_voxel(pos, voxel);
    Ok(())
}

/// Steps soil evaporation, irrigation, and crop growth across `active` chunks.
///
/// # Panics
///
/// Panics if `materials` lacks `"water"`, a crop references an unknown `CropId`, or a crop
/// position lacks a soil overlay.
pub fn step_agriculture<S: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    active: &[ChunkCoord],
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    config: AgricultureConfig,
) -> AgricultureStepStats {
    step_agriculture_with_context(
        world,
        agriculture,
        active,
        crops,
        materials,
        AgricultureContext::default(),
        config,
    )
}

/// Steps agriculture across all `SimKind::Agriculture` chunks in `active_chunks`.
///
/// # Panics
///
/// Panics under the same registry/overlay preconditions as [`step_agriculture`].
pub fn step_agriculture_active<S: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    active_chunks: &ActiveChunks,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    context: AgricultureContext<'_>,
    config: AgricultureConfig,
) -> AgricultureStepStats {
    let mut active = active_chunks.iter(SimKind::Agriculture).collect::<Vec<_>>();
    active.sort_by_key(|c| (c.x, c.y, c.z));
    step_agriculture_with_context(
        world,
        agriculture,
        &active,
        crops,
        materials,
        context,
        config,
    )
}

/// Steps soil moisture, irrigation, and crop growth with explicit planetary and lamp context.
///
/// # Panics
///
/// Panics if `"water"` is missing from `materials`, a `CropId` is missing from `crops`, or a crop
/// has no matching `SoilState`.
pub fn step_agriculture_with_context<S: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S>,
    active: &[ChunkCoord],
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    context: AgricultureContext<'_>,
    config: AgricultureConfig,
) -> AgricultureStepStats {
    let water_material = materials.id_of("water").expect("water material missing");
    let mut stats = AgricultureStepStats::default();
    for &coord in active {
        let Some(chunk_agri) = agriculture.get_mut(&coord) else {
            continue;
        };
        step_chunk_soils(world, chunk_agri, coord, water_material, config, &mut stats);
        let stage_advances = step_chunk_crops(
            world, chunk_agri, coord, crops, materials, context, config, &mut stats,
        );
        apply_stage_advances(world, chunk_agri, coord, stage_advances);
    }
    stats
}

fn step_chunk_soils(
    world: &VoxelWorld,
    chunk_agri: &mut ChunkAgriData,
    coord: ChunkCoord,
    water_material: MaterialId,
    config: AgricultureConfig,
    stats: &mut AgricultureStepStats,
) {
    let mut soil_keys = chunk_agri.soils.keys().copied().collect::<Vec<_>>();
    soil_keys.sort_by_key(|local| local.to_index());

    for local_pos in soil_keys {
        let soil = chunk_agri.soils.get_mut(&local_pos).expect("soil exists");
        let soil_temp = world
            .get_voxel(coord.to_world_pos(local_pos))
            .temperature_kelvin();
        let evaporation = config.evaporation_per_tick * (soil_temp / 293.0).max(0.25);
        soil.moisture = (soil.moisture - evaporation).clamp(0.0, 1.0);
        if has_adjacent_water(world, coord, local_pos, water_material) {
            let prev = soil.moisture;
            soil.moisture = (soil.moisture + config.irrigation_gain).clamp(0.0, 1.0);
            if soil.moisture > prev {
                stats.irrigated_soils += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_chunk_crops(
    world: &VoxelWorld,
    chunk_agri: &mut ChunkAgriData,
    coord: ChunkCoord,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    context: AgricultureContext<'_>,
    config: AgricultureConfig,
    stats: &mut AgricultureStepStats,
) -> Vec<(LocalPos, MaterialId, bool)> {
    let mut crop_keys = chunk_agri.crops.keys().copied().collect::<Vec<_>>();
    crop_keys.sort_by_key(|local| local.to_index());
    let mut stage_advances = Vec::new();

    for local_pos in crop_keys {
        let crop = chunk_agri.crops.get_mut(&local_pos).expect("crop exists");
        let crop_def = crops
            .get(crop.crop_id)
            .unwrap_or_else(|| panic!("missing crop definition {}", crop.crop_id));
        let stage = crop_def.stage(crop.stage);
        let soil = chunk_agri
            .soils
            .get_mut(&local_pos)
            .unwrap_or_else(|| panic!("crop at {local_pos:?} missing soil overlay"));
        let world_pos = coord.to_world_pos(local_pos);
        let temp_k = world.get_voxel(world_pos).temperature_kelvin();
        let light = compute_light_with_lamps(
            world,
            world_pos,
            materials,
            context.planet_center,
            context.lamp_emissions,
            config.sky_light,
            config.max_light_checks,
            config.emissive_radius,
            config.emissive_threshold,
        );
        let water_available = soil.moisture >= stage.water_per_tick;
        let overwatered = soil.moisture > config.overwatered_threshold;
        let nutrient_available = soil.nutrient >= stage.nutrient_per_tick;
        let temp_in_range = temp_k >= f32::from(stage.min_temperature)
            && temp_k <= f32::from(stage.max_temperature);
        let light_ok = light >= stage.min_light;

        if water_available && nutrient_available && temp_in_range && light_ok {
            soil.moisture = (soil.moisture - stage.water_per_tick).clamp(0.0, 1.0);
            soil.nutrient = (soil.nutrient - stage.nutrient_per_tick).clamp(0.0, 1.0);
            crop.progress += 1;
            stats.progressed_crops += 1;
            let required_ticks = if overwatered {
                crop.water_deficit += config.overwatered_penalty;
                stats.stressed_crops += 1;
                stage.duration_ticks.saturating_mul(2)
            } else {
                stage.duration_ticks
            };
            if crop.progress >= required_ticks {
                crop.progress = 0;
                if usize::from(crop.stage) + 1 < crop_def.stages.len() {
                    crop.stage += 1;
                    let next_stage = crop_def.stage(crop.stage);
                    stage_advances.push((local_pos, next_stage.model_material, false));
                    stats.stage_advances += 1;
                } else {
                    crop.harvestable = true;
                    stage_advances.push((local_pos, stage.model_material, true));
                    stats.harvestable_crops += 1;
                }
            }
        } else {
            if !water_available {
                crop.water_deficit += stage.water_per_tick.max(0.01);
            }
            if !nutrient_available {
                crop.nutrient_deficit += stage.nutrient_per_tick.max(0.01);
            }
            stats.stressed_crops += 1;
        }
    }

    stage_advances
}

fn apply_stage_advances(
    world: &mut VoxelWorld,
    chunk_agri: &mut ChunkAgriData,
    coord: ChunkCoord,
    stage_advances: Vec<(LocalPos, MaterialId, bool)>,
) {
    for (local_pos, material, harvestable) in stage_advances {
        let world_pos = coord.to_world_pos(local_pos);
        let mut voxel = world.get_voxel(world_pos);
        voxel.material = material;
        let _ = world.set_voxel(world_pos, voxel);
        chunk_agri
            .crops
            .get_mut(&local_pos)
            .expect("advanced crop must still exist")
            .harvestable = harvestable;
    }
}

/// Analytically catches up a reloaded chunk's soil moisture and crop growth over `elapsed_ticks`
/// by advancing each crop by `min(N, time_to_next_stage)` in O(1) per crop without iterating
/// tick-by-tick.
///
/// # Panics
///
/// Panics if a crop references a missing `CropId` or lacks a matching soil overlay.
#[allow(clippy::too_many_arguments)]
pub fn catch_up_chunk_agriculture<S1: BuildHasher, S2: BuildHasher>(
    world: &mut VoxelWorld,
    agriculture: &mut HashMap<ChunkCoord, ChunkAgriData, S1>,
    coord: ChunkCoord,
    elapsed_ticks: u64,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    cached_env: Option<&HashMap<LocalPos, AgriEnvSummary, S2>>,
    planet_center: Option<WorldPos>,
    config: AgricultureConfig,
) -> AgriCatchUpStats {
    if elapsed_ticks == 0 {
        return AgriCatchUpStats::default();
    }
    let Some(chunk_agri) = agriculture.get_mut(&coord) else {
        return AgriCatchUpStats::default();
    };
    let water_material = materials.id_of("water").unwrap_or(0);
    let mut stats = AgriCatchUpStats {
        ticks_applied: elapsed_ticks,
        ..AgriCatchUpStats::default()
    };

    let env_by_local = catch_up_chunk_soils(
        world,
        chunk_agri,
        coord,
        elapsed_ticks,
        water_material,
        materials,
        cached_env,
        planet_center,
        config,
    );

    let stage_advances = catch_up_chunk_crops(
        world,
        chunk_agri,
        coord,
        elapsed_ticks,
        crops,
        materials,
        &env_by_local,
        planet_center,
        config,
        &mut stats,
    );

    apply_stage_advances(world, chunk_agri, coord, stage_advances);
    stats
}

#[allow(clippy::too_many_arguments)]
fn catch_up_chunk_soils<S: BuildHasher>(
    world: &VoxelWorld,
    chunk_agri: &mut ChunkAgriData,
    coord: ChunkCoord,
    elapsed_ticks: u64,
    water_material: MaterialId,
    materials: &MaterialRegistry,
    cached_env: Option<&HashMap<LocalPos, AgriEnvSummary, S>>,
    planet_center: Option<WorldPos>,
    config: AgricultureConfig,
) -> FxHashMap<LocalPos, AgriEnvSummary> {
    let mut soil_keys = chunk_agri.soils.keys().copied().collect::<Vec<_>>();
    soil_keys.sort_by_key(|local| local.to_index());

    let mut env_by_local = FxHashMap::default();
    for local_pos in soil_keys {
        let world_pos = coord.to_world_pos(local_pos);
        let env = cached_env
            .and_then(|map| map.get(&local_pos).copied())
            .unwrap_or_else(|| {
                AgriEnvSummary::sample_from_world(
                    world,
                    world_pos,
                    materials,
                    planet_center,
                    config.sky_light,
                    config,
                )
            });
        env_by_local.insert(local_pos, env);

        let soil = chunk_agri.soils.get_mut(&local_pos).expect("soil exists");
        let irrigated = env.irrigated
            || (water_material != 0 && has_adjacent_water(world, coord, local_pos, water_material));
        let evaporation = config.evaporation_per_tick * (env.temperature_k / 293.0).max(0.25);
        if irrigated {
            let net_gain = (config.irrigation_gain - evaporation).max(0.0);
            let ticks_f = u16::try_from(elapsed_ticks.min(1000)).unwrap_or(1000);
            soil.moisture = net_gain
                .mul_add(f32::from(ticks_f), soil.moisture)
                .clamp(0.0, 1.0);
        } else {
            let ticks_f = u32::try_from(elapsed_ticks.min(100_000)).unwrap_or(100_000);
            soil.moisture = evap_soil_moisture(soil.moisture, evaporation, ticks_f);
        }
    }
    env_by_local
}

#[allow(clippy::cast_possible_truncation)]
fn evap_soil_moisture(moisture: f32, evaporation: f32, ticks: u32) -> f32 {
    f64::from(evaporation)
        .mul_add(-f64::from(ticks), f64::from(moisture))
        .clamp(0.0, 1.0) as f32
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn catch_up_chunk_crops(
    world: &VoxelWorld,
    chunk_agri: &mut ChunkAgriData,
    coord: ChunkCoord,
    elapsed_ticks: u64,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    env_by_local: &FxHashMap<LocalPos, AgriEnvSummary>,
    planet_center: Option<WorldPos>,
    config: AgricultureConfig,
    stats: &mut AgriCatchUpStats,
) -> Vec<(LocalPos, MaterialId, bool)> {
    let mut crop_keys = chunk_agri.crops.keys().copied().collect::<Vec<_>>();
    crop_keys.sort_by_key(|local| local.to_index());
    let mut stage_advances = Vec::new();

    for local_pos in crop_keys {
        stats.crops_evaluated += 1;
        let crop = chunk_agri.crops.get_mut(&local_pos).expect("crop exists");
        if crop.harvestable {
            continue;
        }
        let crop_def = crops
            .get(crop.crop_id)
            .unwrap_or_else(|| panic!("missing crop definition {}", crop.crop_id));
        let soil = chunk_agri
            .soils
            .get_mut(&local_pos)
            .unwrap_or_else(|| panic!("crop at {local_pos:?} missing soil overlay"));
        let env = env_by_local.get(&local_pos).copied().unwrap_or_else(|| {
            AgriEnvSummary::sample_from_world(
                world,
                coord.to_world_pos(local_pos),
                materials,
                planet_center,
                config.sky_light,
                config,
            )
        });
        if let Some((mat, harvestable)) =
            catch_up_single_crop(crop, crop_def, soil, env, elapsed_ticks, config, stats)
        {
            stage_advances.push((local_pos, mat, harvestable));
        }
    }

    stage_advances
}

#[allow(clippy::cast_precision_loss)]
fn catch_up_single_crop(
    crop: &mut CropState,
    crop_def: &cosmos_core::crop::CropDef,
    soil: &mut SoilState,
    env: AgriEnvSummary,
    elapsed_ticks: u64,
    config: AgricultureConfig,
    stats: &mut AgriCatchUpStats,
) -> Option<(MaterialId, bool)> {
    let stage = crop_def.stage(crop.stage);
    let overwatered = soil.moisture > config.overwatered_threshold;
    let required_ticks = if overwatered {
        stage.duration_ticks.saturating_mul(2)
    } else {
        stage.duration_ticks
    };
    let time_to_next_stage = required_ticks.saturating_sub(crop.progress);
    let applied_u32 = u32::try_from(elapsed_ticks.min(u64::from(time_to_next_stage)))
        .unwrap_or(time_to_next_stage);

    let temp_in_range = env.temperature_k >= f32::from(stage.min_temperature)
        && env.temperature_k <= f32::from(stage.max_temperature);
    let light_ok = env.light >= stage.min_light;

    if !temp_in_range || !light_ok {
        let offline_window = u32::try_from(elapsed_ticks.min(u64::from(required_ticks)))
            .unwrap_or(required_ticks) as f32;
        if soil.moisture < stage.water_per_tick {
            crop.water_deficit = stage
                .water_per_tick
                .max(0.01)
                .mul_add(offline_window, crop.water_deficit);
        }
        if soil.nutrient < stage.nutrient_per_tick {
            crop.nutrient_deficit = stage
                .nutrient_per_tick
                .max(0.01)
                .mul_add(offline_window, crop.nutrient_deficit);
        }
        return None;
    }

    let water_ticks = sustainable_ticks(
        soil.moisture,
        stage.water_per_tick,
        applied_u32,
        env.irrigated,
    );
    let nutrient_ticks =
        sustainable_ticks(soil.nutrient, stage.nutrient_per_tick, applied_u32, false);
    let grown_ticks = applied_u32.min(water_ticks).min(nutrient_ticks);

    if !env.irrigated {
        soil.moisture = (-stage.water_per_tick)
            .mul_add(grown_ticks as f32, soil.moisture)
            .clamp(0.0, 1.0);
    }
    soil.nutrient = (-stage.nutrient_per_tick)
        .mul_add(grown_ticks as f32, soil.nutrient)
        .clamp(0.0, 1.0);
    if overwatered {
        crop.water_deficit = config
            .overwatered_penalty
            .mul_add(grown_ticks as f32, crop.water_deficit);
    }

    let water_shortfall = applied_u32.saturating_sub(water_ticks);
    if water_shortfall > 0 {
        crop.water_deficit = stage
            .water_per_tick
            .max(0.01)
            .mul_add(water_shortfall as f32, crop.water_deficit);
    }
    let nutrient_shortfall = applied_u32.saturating_sub(nutrient_ticks);
    if nutrient_shortfall > 0 {
        crop.nutrient_deficit = stage
            .nutrient_per_tick
            .max(0.01)
            .mul_add(nutrient_shortfall as f32, crop.nutrient_deficit);
    }

    crop.progress += grown_ticks;
    if crop.progress < required_ticks {
        return None;
    }
    crop.progress = 0;
    if usize::from(crop.stage) + 1 < crop_def.stages.len() {
        crop.stage += 1;
        stats.stage_advances += 1;
        Some((crop_def.stage(crop.stage).model_material, false))
    } else {
        crop.harvestable = true;
        stats.harvestable_crops += 1;
        Some((stage.model_material, true))
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn sustainable_ticks(available: f32, per_tick: f32, max_ticks: u32, infinite: bool) -> u32 {
    if infinite || per_tick <= 0.0 {
        return max_ticks;
    }
    (available.max(0.0) / per_tick)
        .floor()
        .clamp(0.0, max_ticks as f32) as u32
}

/// Computes optical crop illumination (`0.0..=1.0`) along radial `+r_hat` plus nearby emissive blocks.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_light_at(
    world: &VoxelWorld,
    world_pos: WorldPos,
    materials: &MaterialRegistry,
    planet_center: Option<WorldPos>,
    sky_light: f32,
    max_light_checks: u8,
    emissive_radius: u8,
    emissive_threshold: f32,
) -> f32 {
    compute_light_with_lamps::<rustc_hash::FxBuildHasher>(
        world,
        world_pos,
        materials,
        planet_center,
        None,
        sky_light,
        max_light_checks,
        emissive_radius,
        emissive_threshold,
    )
}

/// Computes sapling illumination (`0.0..=1.0`) using default optical opacity + emissive parameters.
#[must_use]
pub fn sapling_light(
    world: &VoxelWorld,
    world_pos: WorldPos,
    materials: &MaterialRegistry,
    planet_center: Option<WorldPos>,
    sky_light: f32,
) -> f32 {
    let defaults = AgricultureConfig::default();
    compute_light_at(
        world,
        world_pos,
        materials,
        planet_center,
        sky_light,
        defaults.max_light_checks,
        defaults.emissive_radius,
        defaults.emissive_threshold,
    )
}

/// Computes optical illumination combining radial `+r_hat` sky transmittance and dynamic lamp
/// irradiance within `emissive_radius`.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
pub fn compute_light_with_lamps<S: BuildHasher>(
    world: &VoxelWorld,
    world_pos: WorldPos,
    materials: &MaterialRegistry,
    planet_center: Option<WorldPos>,
    lamp_emissions: Option<&HashMap<WorldPos, f32, S>>,
    sky_light: f32,
    max_light_checks: u8,
    emissive_radius: u8,
    emissive_threshold: f32,
) -> f32 {
    let radial_up = planet_center.map_or(DVec3::Y, |center| {
        let delta = DVec3::new(
            (world_pos.x - center.x) as f64,
            (world_pos.y - center.y) as f64,
            (world_pos.z - center.z) as f64,
        );
        if delta.length_squared() > 0.0 {
            delta.normalize()
        } else {
            DVec3::Y
        }
    });

    let mut transmittance = 1.0f32;
    let mut last_sampled = world_pos;
    for step in 1..=max_light_checks {
        let sample = WorldPos {
            x: world_pos.x + (radial_up.x * f64::from(step)).round() as i64,
            y: world_pos.y + (radial_up.y * f64::from(step)).round() as i64,
            z: world_pos.z + (radial_up.z * f64::from(step)).round() as i64,
        };
        if sample == last_sampled {
            continue;
        }
        last_sampled = sample;
        let mat = world.get_voxel(sample).material;
        let opacity = materials
            .get(mat)
            .map_or(1.0, |def| def.optical.opacity)
            .clamp(0.0, 1.0);
        transmittance *= 1.0 - opacity;
        if transmittance <= 1e-4 {
            transmittance = 0.0;
            break;
        }
    }

    let artificial_light = accumulate_emissive_irradiance(
        world,
        world_pos,
        materials,
        lamp_emissions,
        emissive_radius,
        emissive_threshold,
    );

    sky_light
        .clamp(0.0, 1.0)
        .mul_add(transmittance, artificial_light)
        .clamp(0.0, 1.0)
}

#[allow(clippy::cast_precision_loss)]
fn accumulate_emissive_irradiance<S: BuildHasher>(
    world: &VoxelWorld,
    world_pos: WorldPos,
    materials: &MaterialRegistry,
    lamp_emissions: Option<&HashMap<WorldPos, f32, S>>,
    emissive_radius: u8,
    emissive_threshold: f32,
) -> f32 {
    let mut artificial_light = 0.0f32;
    let r = i64::from(emissive_radius);
    for dz in -r..=r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let src_pos = WorldPos {
                    x: world_pos.x + dx,
                    y: world_pos.y + dy,
                    z: world_pos.z + dz,
                };
                let mat = world.get_voxel(src_pos).material;
                let mat_emission = materials.get(mat).map_or(0.0, |def| def.optical.emission);
                let lamp_emission = lamp_emissions
                    .and_then(|map| map.get(&src_pos).copied())
                    .unwrap_or(0.0);
                let emission = mat_emission.max(lamp_emission);
                if emission <= emissive_threshold {
                    continue;
                }
                let los = line_of_sight_transmittance(world, world_pos, src_pos, materials);
                if los <= 1e-4 {
                    continue;
                }
                let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                artificial_light += (emission * los) / d2;
            }
        }
    }
    artificial_light
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn line_of_sight_transmittance(
    world: &VoxelWorld,
    from: WorldPos,
    to: WorldPos,
    materials: &MaterialRegistry,
) -> f32 {
    let dx = to.x - from.x;
    let dy = to.y - from.y;
    let dz = to.z - from.z;
    let steps = dx.abs().max(dy.abs()).max(dz.abs());
    if steps <= 1 {
        return 1.0;
    }
    let mut transmittance = 1.0f32;
    let mut last = from;
    for s in 1..steps {
        let t = (s as f64) / (steps as f64);
        let sample = WorldPos {
            x: from.x + ((dx as f64) * t).round() as i64,
            y: from.y + ((dy as f64) * t).round() as i64,
            z: from.z + ((dz as f64) * t).round() as i64,
        };
        if sample == last || sample == to {
            continue;
        }
        last = sample;
        let mat = world.get_voxel(sample).material;
        let opacity = materials
            .get(mat)
            .map_or(1.0, |def| def.optical.opacity)
            .clamp(0.0, 1.0);
        transmittance *= 1.0 - opacity;
        if transmittance <= 1e-4 {
            return 0.0;
        }
    }
    transmittance
}

fn has_adjacent_water(
    world: &VoxelWorld,
    coord: ChunkCoord,
    local_pos: LocalPos,
    water_material: MaterialId,
) -> bool {
    let origin = coord.to_world_pos(local_pos);
    [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
        .into_iter()
        .map(|(dx, dy, dz)| WorldPos {
            x: origin.x + dx,
            y: origin.y + dy,
            z: origin.z + dz,
        })
        .any(|pos| {
            let voxel = world.get_voxel(pos);
            voxel.material == water_material
                || (voxel.fluid_type == water_material && voxel.fluid_level > 0)
        })
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::crop::CropRegistry;
    use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase, StaticMaterialEntry};
    use cosmos_core::text::GameStr;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{
        AgriEnvSummary, AgricultureConfig, ChunkAgriData, CropState, SoilState,
        catch_up_chunk_agriculture, compute_light_at, fertilize_crop, harvest_crop, plant_crop,
        sapling_light, step_agriculture,
    };

    fn wheat_registry() -> CropRegistry {
        CropRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/crops.toml"
        )))
        .expect("parse crops.toml")
    }

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    fn greenhouse_materials() -> MaterialRegistry {
        let mut air = MaterialDef::vacuum();
        air.display_name_key = GameStr::Borrowed("material.air");
        air.phase_at_293k = Phase::Gas;
        air.density = 1.225;
        air.molar_mass = 0.029;
        air.melting_point = 55.0;
        air.boiling_point = 79.0;
        air.specific_heat = 1005.0;
        air.viscosity = 1.8e-5;
        air.sound_speed = 343.0;

        let mut stone = MaterialDef::vacuum();
        stone.display_name_key = GameStr::Borrowed("material.stone");
        stone.phase_at_293k = Phase::Solid;
        stone.density = 2500.0;
        stone.molar_mass = 0.06;
        stone.melting_point = 1500.0;
        stone.boiling_point = 3000.0;
        stone.specific_heat = 800.0;
        stone.sound_speed = 4000.0;
        stone.optical.opacity = 1.0;

        let mut dirt = stone.clone();
        dirt.display_name_key = GameStr::Borrowed("material.dirt");
        dirt.density = 1600.0;
        dirt.is_soil = true;

        let mut glass = stone.clone();
        glass.display_name_key = GameStr::Borrowed("material.glass");
        glass.optical.opacity = 0.1;

        let mut water = MaterialDef::vacuum();
        water.display_name_key = GameStr::Borrowed("material.water");
        water.phase_at_293k = Phase::Liquid;
        water.density = 1000.0;
        water.molar_mass = 0.018;
        water.melting_point = 273.15;
        water.boiling_point = 373.15;
        water.specific_heat = 4184.0;
        water.viscosity = 0.001;
        water.sound_speed = 1480.0;
        water.optical.opacity = 0.4;

        let mut lamp = stone.clone();
        lamp.display_name_key = GameStr::Borrowed("material.lamp");
        lamp.density = 2000.0;
        lamp.optical.emission = 4.0;

        MaterialRegistry::from_static_entries(Box::leak(Box::new([
            StaticMaterialEntry {
                name: "air",
                id: 1,
                def: air,
            },
            StaticMaterialEntry {
                name: "stone",
                id: 2,
                def: stone,
            },
            StaticMaterialEntry {
                name: "dirt",
                id: 3,
                def: dirt,
            },
            StaticMaterialEntry {
                name: "glass",
                id: 4,
                def: glass,
            },
            StaticMaterialEntry {
                name: "water",
                id: 5,
                def: water,
            },
            StaticMaterialEntry {
                name: "lamp",
                id: 6,
                def: lamp,
            },
        ])))
    }

    #[test]
    fn crops_progress_and_advance_stage_when_conditions_hold() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let crops = wheat_registry();
        let mats = materials();
        let dirt = mats.id_of("dirt").expect("dirt");
        let iron = mats.id_of("iron").expect("iron");
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(dirt).with_temperature_kelvin(293.0));
        let mut agriculture = FxHashMap::default();
        agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: dirt,
                        stage: 0,
                        progress: 1,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: false,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.8,
                        nutrient: 1.0,
                    },
                )]),
            },
        );

        let stats = step_agriculture(
            &mut world,
            &mut agriculture,
            &[coord],
            &crops,
            &mats,
            AgricultureConfig::default(),
        );
        assert_eq!(stats.progressed_crops, 1);
        assert_eq!(stats.stage_advances, 1);
        let crop = &agriculture[&coord].crops[&local];
        assert_eq!(crop.stage, 1);
        assert_eq!(world.get_voxel(pos).material, iron);
    }

    fn setup_greenhouse_world(coord: ChunkCoord) -> (VoxelWorld, [LocalPos; 3]) {
        let mut world = VoxelWorld::new();
        let glass_crop_local = LocalPos::new(2, 1, 2);
        let lamp_crop_local = LocalPos::new(10, 1, 10);
        let dark_local = LocalPos::new(20, 1, 20);

        for local in [glass_crop_local, lamp_crop_local, dark_local] {
            let _ = world.set_voxel(
                coord.to_world_pos(local),
                Voxel::solid(3).with_temperature_kelvin(293.0),
            );
        }
        let _ = world.set_voxel(WorldPos { x: 2, y: 3, z: 2 }, Voxel::solid(4));
        let _ = world.set_voxel(WorldPos { x: 10, y: 4, z: 10 }, Voxel::solid(2));
        let _ = world.set_voxel(WorldPos { x: 12, y: 2, z: 10 }, Voxel::solid(6));
        let _ = world.set_voxel(WorldPos { x: 20, y: 3, z: 20 }, Voxel::solid(2));
        (world, [glass_crop_local, lamp_crop_local, dark_local])
    }

    #[test]
    fn glass_greenhouse_transmits_sunlight_and_lamps_light_underground_crops() {
        let mats = greenhouse_materials();
        let crops = wheat_registry();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let (mut world, [glass_local, lamp_local, dark_local]) = setup_greenhouse_world(coord);

        let glass_light = compute_light_at(
            &world,
            coord.to_world_pos(glass_local),
            &mats,
            None,
            1.0,
            8,
            4,
            0.1,
        );
        let lamp_light = sapling_light(&world, coord.to_world_pos(lamp_local), &mats, None, 1.0);
        let dark_light = compute_light_at(
            &world,
            coord.to_world_pos(dark_local),
            &mats,
            None,
            1.0,
            8,
            4,
            0.1,
        );

        assert!((glass_light - 0.9).abs() < 1e-4);
        assert!(lamp_light >= 0.7);
        assert!(dark_light.abs() < 1e-6);

        let center = WorldPos { x: 0, y: 0, z: 0 };
        let radial_crop = WorldPos { x: 20, y: 0, z: 0 };
        let _ = world.set_voxel(WorldPos { x: 22, y: 0, z: 0 }, Voxel::solid(4));
        let radial_light =
            compute_light_at(&world, radial_crop, &mats, Some(center), 1.0, 8, 4, 0.1);
        assert!((radial_light - 0.9).abs() < 1e-4);

        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: [glass_local, lamp_local, dark_local]
                    .into_iter()
                    .map(|local| {
                        (
                            local,
                            CropState {
                                crop_id: 0,
                                resting_material: 2,
                                stage: 0,
                                progress: 0,
                                water_deficit: 0.0,
                                nutrient_deficit: 0.0,
                                harvestable: false,
                            },
                        )
                    })
                    .collect(),
                soils: [glass_local, lamp_local, dark_local]
                    .into_iter()
                    .map(|local| {
                        (
                            local,
                            SoilState {
                                moisture: 0.8,
                                nutrient: 0.8,
                            },
                        )
                    })
                    .collect(),
            },
        )]);

        let stats = step_agriculture(
            &mut world,
            &mut agriculture,
            &[coord],
            &crops,
            &mats,
            AgricultureConfig::default(),
        );
        assert_eq!(stats.progressed_crops, 2);
        assert_eq!(stats.stressed_crops, 1);
    }

    #[test]
    fn analytical_offline_catch_up_advances_capped_to_next_stage() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(2, 1, 2);
        let pos = coord.to_world_pos(local);
        let mats = materials();
        let crops = wheat_registry();
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(3).with_temperature_kelvin(293.0));
        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
                        stage: 0,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: false,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.9,
                        nutrient: 0.9,
                    },
                )]),
            },
        )]);

        let cached_env = FxHashMap::from_iter([(
            local,
            AgriEnvSummary {
                light: 1.0,
                temperature_k: 293.0,
                irrigated: true,
            },
        )]);

        let stats = catch_up_chunk_agriculture(
            &mut world,
            &mut agriculture,
            coord,
            50_000,
            &crops,
            &mats,
            Some(&cached_env),
            None,
            AgricultureConfig::default(),
        );
        assert_eq!(stats.crops_evaluated, 1);
        assert_eq!(stats.stage_advances, 1);
        assert_eq!(agriculture[&coord].crops[&local].stage, 1);
        assert_eq!(agriculture[&coord].crops[&local].progress, 0);
        assert_eq!(
            world.get_voxel(pos).material,
            crops.get(0).expect("wheat").stage(1).model_material
        );
    }

    #[test]
    fn adjacent_water_irrigates_soil() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(2, 1, 2);
        let pos = coord.to_world_pos(local);
        let mats = materials();
        let dirt = mats.id_of("dirt").expect("dirt");
        let water = mats.id_of("water").expect("water");
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(dirt).with_temperature_kelvin(293.0));
        let _ = world.set_voxel(
            WorldPos {
                x: pos.x + 1,
                y: pos.y,
                z: pos.z,
            },
            Voxel::solid(water).with_fluid(water, u8::MAX),
        );
        let mut agriculture = FxHashMap::default();
        agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::default(),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.1,
                        nutrient: 0.5,
                    },
                )]),
            },
        );

        let stats = step_agriculture(
            &mut world,
            &mut agriculture,
            &[coord],
            &wheat_registry(),
            &mats,
            AgricultureConfig::default(),
        );
        assert_eq!(stats.irrigated_soils, 1);
        assert!(agriculture[&coord].soils[&local].moisture > 0.1);
    }

    #[test]
    fn stressed_crops_accumulate_deficits_and_do_not_progress() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(3, 1, 3);
        let pos = coord.to_world_pos(local);
        let mats = materials();
        let dirt = mats.id_of("dirt").expect("dirt");
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(dirt).with_temperature_kelvin(260.0));
        let mut agriculture = FxHashMap::default();
        agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: dirt,
                        stage: 0,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: false,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.0,
                        nutrient: 0.0,
                    },
                )]),
            },
        );

        let stats = step_agriculture(
            &mut world,
            &mut agriculture,
            &[coord],
            &wheat_registry(),
            &mats,
            AgricultureConfig::default(),
        );
        assert_eq!(stats.progressed_crops, 0);
        assert_eq!(stats.stressed_crops, 1);
        let crop = &agriculture[&coord].crops[&local];
        assert!(crop.water_deficit > 0.0);
        assert!(crop.nutrient_deficit > 0.0);
    }

    #[test]
    fn planting_crop_consumes_seed_mapping_and_updates_voxel() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let mats = materials();
        let dirt = mats.id_of("dirt").expect("dirt");
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(dirt).with_temperature_kelvin(293.0));
        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::default(),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.8,
                        nutrient: 0.8,
                    },
                )]),
            },
        )]);

        plant_crop(&mut world, &mut agriculture, &wheat_registry(), pos, dirt).expect("plant crop");

        let crop = agriculture
            .get(&coord)
            .and_then(|chunk| chunk.crops.get(&local))
            .expect("crop should exist after planting");
        assert_eq!(crop.crop_id, 0);
        assert_eq!(crop.resting_material, dirt);
        assert_eq!(world.get_voxel(pos).material, dirt);
    }

    #[test]
    fn fertilizing_crop_restores_full_soil_nutrient() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::default(),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.4,
                        nutrient: 0.1,
                    },
                )]),
            },
        )]);

        fertilize_crop(&mut agriculture, pos).expect("fertilize crop");

        assert!(
            (agriculture
                .get(&coord)
                .and_then(|chunk| chunk.soils.get(&local))
                .expect("soil should exist after fertilize")
                .nutrient
                - 1.0)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn harvesting_crop_restores_resting_material() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let mats = materials();
        let dirt = mats.id_of("dirt").expect("dirt");
        let iron = mats.id_of("iron").expect("iron");
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(pos, Voxel::solid(iron).with_temperature_kelvin(293.0));
        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: dirt,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.8,
                        nutrient: 0.8,
                    },
                )]),
            },
        )]);

        harvest_crop(&mut world, &mut agriculture, &wheat_registry(), pos).expect("harvest crop");

        assert_eq!(world.get_voxel(pos).material, dirt);
        assert!(
            agriculture
                .get(&coord)
                .and_then(|chunk| chunk.crops.get(&local))
                .is_none()
        );
    }
}
