use std::fmt::{Display, Formatter};

use glam::DVec3;
use rustc_hash::FxHashMap;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::crop::{CropId, CropRegistry};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_simulate::{ActiveChunks, SimKind};
use cosmos_voxel::VoxelWorld;

#[derive(Debug, Clone, PartialEq)]
pub struct CropState {
    pub crop_id: CropId,
    pub resting_material: MaterialId,
    pub stage: u8,
    pub progress: u32,
    pub water_deficit: f32,
    pub nutrient_deficit: f32,
    pub harvestable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoilState {
    pub moisture: f32,
    pub nutrient: f32,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ChunkAgriData {
    pub crops: FxHashMap<LocalPos, CropState>,
    pub soils: FxHashMap<LocalPos, SoilState>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgriEnvSummary {
    pub light: f32,
    pub temperature_k: f32,
    pub irrigated: bool,
}

impl AgriEnvSummary {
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
            temperature_k: voxel_temperature_k(voxel),
            irrigated: water_material != 0
                && has_adjacent_water(world, coord, local_pos, water_material),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgricultureConfig {
    pub evaporation_per_tick: f32,
    pub irrigation_gain: f32,
    pub overwatered_threshold: f32,
    pub overwatered_penalty: f32,
    pub max_light_checks: u8,
    pub emissive_radius: u8,
    pub emissive_threshold: f32,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgricultureStepStats {
    pub progressed_crops: usize,
    pub stage_advances: usize,
    pub harvestable_crops: usize,
    pub irrigated_soils: usize,
    pub stressed_crops: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgriCatchUpStats {
    pub crops_evaluated: usize,
    pub stage_advances: usize,
    pub harvestable_crops: usize,
    pub ticks_applied: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgricultureActionError {
    MissingSoil,
    CropAlreadyPresent,
    MissingCrop,
    CropNotHarvestable,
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

#[must_use]
pub fn crop_for_seed_material(crops: &CropRegistry, seed_material: MaterialId) -> Option<CropId> {
    crops
        .iter()
        .find_map(|(crop_id, crop)| (crop.seed_material == seed_material).then_some(crop_id))
}

pub fn plant_crop(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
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

pub fn fertilize_crop(
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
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

pub fn harvest_crop(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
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

#[derive(Debug, Default, Clone, Copy)]
pub struct AgricultureContext<'a> {
    pub planet_center: Option<WorldPos>,
    pub lamp_emissions: Option<&'a FxHashMap<WorldPos, f32>>,
}

pub fn step_agriculture(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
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

pub fn step_agriculture_active(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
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

pub fn step_agriculture_with_context(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
    active: &[ChunkCoord],
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    context: AgricultureContext<'_>,
    config: AgricultureConfig,
) -> AgricultureStepStats {
    let planet_center = context.planet_center;
    let lamp_emissions = context.lamp_emissions;
    let water_material = materials.id_of("water").expect("water material missing");
    let mut stats = AgricultureStepStats::default();
    for &coord in active {
        let Some(chunk_agri) = agriculture.get_mut(&coord) else {
            continue;
        };
        let mut stage_advances = Vec::new();

        let mut soil_keys = chunk_agri.soils.keys().copied().collect::<Vec<_>>();
        soil_keys.sort_by_key(|local| local.to_index());

        for local_pos in soil_keys {
            let soil = chunk_agri.soils.get_mut(&local_pos).expect("soil exists");
            let soil_temp = voxel_temperature_k(world.get_voxel(coord.to_world_pos(local_pos)));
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

        let mut crop_keys = chunk_agri.crops.keys().copied().collect::<Vec<_>>();
        crop_keys.sort_by_key(|local| local.to_index());

        for local_pos in crop_keys {
            let crop = chunk_agri.crops.get_mut(&local_pos).expect("crop exists");
            let crop_def = crops
                .get(crop.crop_id)
                .unwrap_or_else(|| panic!("missing crop definition {}", crop.crop_id));
            let stage = crop_def.stage(crop.stage);
            let soil = chunk_agri
                .soils
                .get_mut(&local_pos)
                .unwrap_or_else(|| panic!("crop at {:?} missing soil overlay", local_pos));
            let world_pos = coord.to_world_pos(local_pos);
            let voxel = world.get_voxel(world_pos);
            let temp_k = voxel_temperature_k(voxel);
            let light = compute_light_with_lamps(
                world,
                world_pos,
                materials,
                planet_center,
                lamp_emissions,
                config.sky_light,
                config.max_light_checks,
                config.emissive_radius,
                config.emissive_threshold,
            );
            let water_available = soil.moisture >= stage.water_per_tick;
            let overwatered = soil.moisture > config.overwatered_threshold;
            let nutrient_available = soil.nutrient >= stage.nutrient_per_tick;
            let temp_ok = temp_k >= f32::from(stage.min_temperature)
                && temp_k <= f32::from(stage.max_temperature);
            let light_ok = light >= stage.min_light;

            if water_available && nutrient_available && temp_ok && light_ok {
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
    stats
}

/// Analytically catches up a reloaded chunk's soil moisture and crop growth over `elapsed_ticks`
/// by advancing each crop by `min(N, time_to_next_stage)` in O(1) per crop without iterating
/// tick-by-tick.
#[allow(clippy::too_many_arguments)]
pub fn catch_up_chunk_agriculture(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
    coord: ChunkCoord,
    elapsed_ticks: u64,
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    cached_env: Option<&FxHashMap<LocalPos, AgriEnvSummary>>,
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
            soil.moisture =
                (soil.moisture + net_gain * (elapsed_ticks.min(1000) as f32)).clamp(0.0, 1.0);
        } else {
            soil.moisture =
                (soil.moisture - evaporation * (elapsed_ticks.min(100_000) as f32)).clamp(0.0, 1.0);
        }
    }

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
        let stage = crop_def.stage(crop.stage);
        let soil = chunk_agri
            .soils
            .get_mut(&local_pos)
            .unwrap_or_else(|| panic!("crop at {:?} missing soil overlay", local_pos));
        let world_pos = coord.to_world_pos(local_pos);
        let env = env_by_local.get(&local_pos).copied().unwrap_or_else(|| {
            AgriEnvSummary::sample_from_world(
                world,
                world_pos,
                materials,
                planet_center,
                config.sky_light,
                config,
            )
        });

        let overwatered = soil.moisture > config.overwatered_threshold;
        let required_ticks = if overwatered {
            stage.duration_ticks.saturating_mul(2)
        } else {
            stage.duration_ticks
        };
        let time_to_next_stage = required_ticks.saturating_sub(crop.progress);
        let applied_u32 = u32::try_from(elapsed_ticks.min(u64::from(time_to_next_stage)))
            .unwrap_or(time_to_next_stage);

        let temp_ok = env.temperature_k >= f32::from(stage.min_temperature)
            && env.temperature_k <= f32::from(stage.max_temperature);
        let light_ok = env.light >= stage.min_light;

        if temp_ok && light_ok {
            let water_ticks = if env.irrigated || stage.water_per_tick <= 0.0 {
                applied_u32
            } else {
                (soil.moisture / stage.water_per_tick)
                    .floor()
                    .clamp(0.0, applied_u32 as f32) as u32
            };
            let nutrient_ticks = if stage.nutrient_per_tick <= 0.0 {
                applied_u32
            } else {
                (soil.nutrient / stage.nutrient_per_tick)
                    .floor()
                    .clamp(0.0, applied_u32 as f32) as u32
            };
            let grown_ticks = applied_u32.min(water_ticks).min(nutrient_ticks);
            if !env.irrigated {
                soil.moisture =
                    (soil.moisture - stage.water_per_tick * (grown_ticks as f32)).clamp(0.0, 1.0);
            }
            soil.nutrient =
                (soil.nutrient - stage.nutrient_per_tick * (grown_ticks as f32)).clamp(0.0, 1.0);
            if overwatered {
                crop.water_deficit += config.overwatered_penalty * (grown_ticks as f32);
            }

            let water_shortfall = applied_u32.saturating_sub(water_ticks);
            if water_shortfall > 0 {
                crop.water_deficit += stage.water_per_tick.max(0.01) * (water_shortfall as f32);
            }
            let nutrient_shortfall = applied_u32.saturating_sub(nutrient_ticks);
            if nutrient_shortfall > 0 {
                crop.nutrient_deficit +=
                    stage.nutrient_per_tick.max(0.01) * (nutrient_shortfall as f32);
            }

            crop.progress += grown_ticks;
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
            let offline_window = u32::try_from(elapsed_ticks.min(u64::from(required_ticks)))
                .unwrap_or(required_ticks) as f32;
            if soil.moisture < stage.water_per_tick {
                crop.water_deficit += stage.water_per_tick.max(0.01) * offline_window;
            }
            if soil.nutrient < stage.nutrient_per_tick {
                crop.nutrient_deficit += stage.nutrient_per_tick.max(0.01) * offline_window;
            }
        }
    }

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

    stats
}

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
    compute_light_with_lamps(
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

#[must_use]
#[allow(clippy::too_many_arguments)]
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

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_light_with_lamps(
    world: &VoxelWorld,
    world_pos: WorldPos,
    materials: &MaterialRegistry,
    planet_center: Option<WorldPos>,
    lamp_emissions: Option<&FxHashMap<WorldPos, f32>>,
    sky_light: f32,
    max_light_checks: u8,
    emissive_radius: u8,
    emissive_threshold: f32,
) -> f32 {
    let radial_up = match planet_center {
        Some(center) => {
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
        }
        None => DVec3::Y,
    };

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

    (sky_light.clamp(0.0, 1.0) * transmittance + artificial_light).clamp(0.0, 1.0)
}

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
                || (voxel_fluid_type(voxel) == water_material && voxel.fluid_level > 0)
        })
}

#[inline]
fn voxel_temperature_k(voxel: Voxel) -> f32 {
    f32::from(voxel.temperature)
}

#[inline]
const fn voxel_fluid_type(voxel: Voxel) -> MaterialId {
    voxel.fluid_type as MaterialId
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::crop::CropRegistry;
    use cosmos_core::material::{MaterialDef, MaterialRegistry, StaticMaterialEntry};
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
        let mut stone = MaterialDef::vacuum();
        stone.density = 2.5;
        stone.optical.opacity = 1.0;

        let mut dirt = MaterialDef::vacuum();
        dirt.density = 1.6;
        dirt.optical.opacity = 1.0;
        dirt.is_soil = true;

        let mut water = MaterialDef::vacuum();
        water.density = 1.0;
        water.optical.opacity = 0.4;

        let mut glass = MaterialDef::vacuum();
        glass.density = 2.5;
        glass.optical.opacity = 0.1;

        let mut lamp = MaterialDef::vacuum();
        lamp.density = 2.0;
        lamp.optical.opacity = 1.0;
        lamp.optical.emission = 4.0;

        MaterialRegistry::from_static_entries(Box::leak(Box::new([
            StaticMaterialEntry {
                name: "stone",
                id: 1,
                def: stone,
            },
            StaticMaterialEntry {
                name: "dirt",
                id: 2,
                def: dirt,
            },
            StaticMaterialEntry {
                name: "glass",
                id: 3,
                def: glass,
            },
            StaticMaterialEntry {
                name: "water",
                id: 4,
                def: water,
            },
            StaticMaterialEntry {
                name: "lamp",
                id: 5,
                def: lamp,
            },
        ])))
    }

    #[test]
    fn crops_progress_and_advance_stage_when_conditions_hold() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let mut agriculture = FxHashMap::default();
        agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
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
            &wheat_registry(),
            &materials(),
            AgricultureConfig::default(),
        );
        assert_eq!(stats.progressed_crops, 1);
        assert_eq!(stats.stage_advances, 1);
        let crop = &agriculture[&coord].crops[&local];
        assert_eq!(crop.stage, 1);
        assert_eq!(world.get_voxel(pos).material, 3);
    }

    #[test]
    fn glass_greenhouse_transmits_sunlight_and_lamps_light_underground_crops() {
        let mats = greenhouse_materials();
        let crops = wheat_registry();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };

        let mut world = VoxelWorld::new();
        // Crop under glass roof at (2, 1, 2) with glass at (2, 3, 2)
        let glass_crop_local = LocalPos::new(2, 1, 2);
        let glass_crop_pos = coord.to_world_pos(glass_crop_local);
        let _ = world.set_voxel(
            glass_crop_pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 2, y: 3, z: 2 },
            Voxel {
                material: 3,
                ..Voxel::VACUUM
            },
        );

        // Crop under opaque stone roof at (10, 1, 10) with an emissive lamp nearby at (12, 2, 10)
        let lamp_crop_local = LocalPos::new(10, 1, 10);
        let lamp_crop_pos = coord.to_world_pos(lamp_crop_local);
        let _ = world.set_voxel(
            lamp_crop_pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 10, y: 4, z: 10 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 12, y: 2, z: 10 },
            Voxel {
                material: 5,
                ..Voxel::VACUUM
            },
        );

        // Crop in dark stone cave at (20, 1, 20)
        let dark_local = LocalPos::new(20, 1, 20);
        let dark_pos = coord.to_world_pos(dark_local);
        let _ = world.set_voxel(
            dark_pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos { x: 20, y: 3, z: 20 },
            Voxel {
                material: 1,
                ..Voxel::VACUUM
            },
        );

        let glass_light = compute_light_at(&world, glass_crop_pos, &mats, None, 1.0, 8, 4, 0.1);
        let lamp_light = sapling_light(&world, lamp_crop_pos, &mats, None, 1.0);
        let dark_light = compute_light_at(&world, dark_pos, &mats, None, 1.0, 8, 4, 0.1);

        assert!((glass_light - 0.9).abs() < 1e-4);
        assert!(lamp_light >= 0.7);
        assert_eq!(dark_light, 0.0);

        // Also verify radial planet hemisphere (+X pole) sky ray checks along +r_hat!
        let center = WorldPos { x: 0, y: 0, z: 0 };
        let radial_crop = WorldPos { x: 20, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 22, y: 0, z: 0 },
            Voxel {
                material: 3,
                ..Voxel::VACUUM
            },
        );
        let radial_light =
            compute_light_at(&world, radial_crop, &mats, Some(center), 1.0, 8, 4, 0.1);
        assert!((radial_light - 0.9).abs() < 1e-4);

        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([
                    (
                        glass_crop_local,
                        CropState {
                            crop_id: 0,
                            resting_material: 2,
                            stage: 0,
                            progress: 0,
                            water_deficit: 0.0,
                            nutrient_deficit: 0.0,
                            harvestable: false,
                        },
                    ),
                    (
                        lamp_crop_local,
                        CropState {
                            crop_id: 0,
                            resting_material: 2,
                            stage: 0,
                            progress: 0,
                            water_deficit: 0.0,
                            nutrient_deficit: 0.0,
                            harvestable: false,
                        },
                    ),
                    (
                        dark_local,
                        CropState {
                            crop_id: 0,
                            resting_material: 2,
                            stage: 0,
                            progress: 0,
                            water_deficit: 0.0,
                            nutrient_deficit: 0.0,
                            harvestable: false,
                        },
                    ),
                ]),
                soils: FxHashMap::from_iter([
                    (
                        glass_crop_local,
                        SoilState {
                            moisture: 0.8,
                            nutrient: 0.8,
                        },
                    ),
                    (
                        lamp_crop_local,
                        SoilState {
                            moisture: 0.8,
                            nutrient: 0.8,
                        },
                    ),
                    (
                        dark_local,
                        SoilState {
                            moisture: 0.8,
                            nutrient: 0.8,
                        },
                    ),
                ]),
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
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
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

        // Offline for 50_000 ticks -> advances analytically by min(N, time_to_next_stage) = 2 ticks,
        // moving stage 0 -> stage 1 without skipping stages or looping 50_000 times.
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
        assert_eq!(world.get_voxel(pos).material, 3);
    }

    #[test]
    fn adjacent_water_irrigates_soil() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(2, 1, 2);
        let pos = coord.to_world_pos(local);
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            WorldPos {
                x: pos.x + 1,
                y: pos.y,
                z: pos.z,
            },
            Voxel {
                material: 4,
                fluid_type: 4,
                fluid_level: u8::MAX,
                ..Voxel::VACUUM
            },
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
            &materials(),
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
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 2,
                temperature: 260,
                ..Voxel::VACUUM
            },
        );
        let mut agriculture = FxHashMap::default();
        agriculture.insert(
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
            &materials(),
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
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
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

        plant_crop(&mut world, &mut agriculture, &wheat_registry(), pos, 2).expect("plant crop");

        let crop = agriculture
            .get(&coord)
            .and_then(|chunk| chunk.crops.get(&local))
            .expect("crop should exist after planting");
        assert_eq!(crop.crop_id, 0);
        assert_eq!(crop.resting_material, 2);
        assert_eq!(world.get_voxel(pos).material, 2);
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

        assert_eq!(
            agriculture
                .get(&coord)
                .and_then(|chunk| chunk.soils.get(&local))
                .expect("soil should exist after fertilize")
                .nutrient,
            1.0
        );
    }

    #[test]
    fn harvesting_crop_restores_resting_material() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let local = LocalPos::new(1, 1, 1);
        let pos = coord.to_world_pos(local);
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 3,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let mut agriculture = FxHashMap::from_iter([(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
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

        assert_eq!(world.get_voxel(pos).material, 2);
        assert!(
            agriculture
                .get(&coord)
                .and_then(|chunk| chunk.crops.get(&local))
                .is_none()
        );
    }
}
