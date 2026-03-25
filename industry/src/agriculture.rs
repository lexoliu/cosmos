use std::fmt::{Display, Formatter};

use rustc_hash::FxHashMap;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::crop::{CropId, CropRegistry};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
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
pub struct AgricultureConfig {
    pub evaporation_per_tick: f32,
    pub irrigation_gain: f32,
    pub overwatered_threshold: f32,
    pub overwatered_penalty: f32,
    pub max_light_checks: u8,
}

impl Default for AgricultureConfig {
    fn default() -> Self {
        Self {
            evaporation_per_tick: 0.01,
            irrigation_gain: 0.25,
            overwatered_threshold: 0.9,
            overwatered_penalty: 0.25,
            max_light_checks: 8,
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

pub fn step_agriculture(
    world: &mut VoxelWorld,
    agriculture: &mut FxHashMap<ChunkCoord, ChunkAgriData>,
    active: &[ChunkCoord],
    crops: &CropRegistry,
    materials: &MaterialRegistry,
    config: AgricultureConfig,
) -> AgricultureStepStats {
    let water_material = materials.id_of("water").expect("water material missing");
    let water_fluid_type =
        u8::try_from(water_material).expect("water material id overflowed fluid type");
    let mut stats = AgricultureStepStats::default();
    for &coord in active {
        let Some(chunk_agri) = agriculture.get_mut(&coord) else {
            continue;
        };
        let mut stage_advances = Vec::new();

        for (local_pos, soil) in &mut chunk_agri.soils {
            let soil_temp = world.get_voxel(coord.to_world_pos(*local_pos)).temperature;
            let evaporation =
                config.evaporation_per_tick * (f32::from(soil_temp) / 293.0).max(0.25);
            soil.moisture = (soil.moisture - evaporation).clamp(0.0, 1.0);
            if has_adjacent_water(world, coord, *local_pos, water_material, water_fluid_type) {
                let prev = soil.moisture;
                soil.moisture = (soil.moisture + config.irrigation_gain).clamp(0.0, 1.0);
                if soil.moisture > prev {
                    stats.irrigated_soils += 1;
                }
            }
        }

        for (local_pos, crop) in &mut chunk_agri.crops {
            let crop_def = crops
                .get(crop.crop_id)
                .unwrap_or_else(|| panic!("missing crop definition {}", crop.crop_id));
            let stage = crop_def.stage(crop.stage);
            let soil = chunk_agri
                .soils
                .get_mut(local_pos)
                .unwrap_or_else(|| panic!("crop at {:?} missing soil overlay", local_pos));
            let world_pos = coord.to_world_pos(*local_pos);
            let voxel = world.get_voxel(world_pos);
            let light = vertical_light(world, world_pos, config.max_light_checks);
            let water_available = soil.moisture >= stage.water_per_tick;
            let overwatered = soil.moisture > config.overwatered_threshold;
            let nutrient_available = soil.nutrient >= stage.nutrient_per_tick;
            let temp_ok = voxel.temperature >= stage.min_temperature
                && voxel.temperature <= stage.max_temperature;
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
                        stage_advances.push((*local_pos, next_stage.model_material, false));
                        stats.stage_advances += 1;
                    } else {
                        crop.harvestable = true;
                        stage_advances.push((*local_pos, stage.model_material, true));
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

fn has_adjacent_water(
    world: &VoxelWorld,
    coord: ChunkCoord,
    local_pos: LocalPos,
    water_material: u16,
    water_fluid_type: u8,
) -> bool {
    let origin = coord.to_world_pos(local_pos);
    [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
        .into_iter()
        .map(|(dx, dy, dz)| cosmos_core::coord::WorldPos {
            x: origin.x + dx,
            y: origin.y + dy,
            z: origin.z + dz,
        })
        .any(|pos| {
            let voxel = world.get_voxel(pos);
            voxel.material == water_material
                || (voxel.fluid_type == water_fluid_type && voxel.fluid_level > 0)
        })
}

fn vertical_light(
    world: &VoxelWorld,
    world_pos: cosmos_core::coord::WorldPos,
    max_checks: u8,
) -> f32 {
    let mut clear = 0u8;
    for offset in 1..=max_checks {
        let sample = cosmos_core::coord::WorldPos {
            x: world_pos.x,
            y: world_pos.y + i64::from(offset),
            z: world_pos.z,
        };
        if world.get_voxel(sample).material != 0 {
            break;
        }
        clear += 1;
    }
    f32::from(clear) / f32::from(max_checks.max(1))
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::crop::CropRegistry;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{
        AgricultureConfig, ChunkAgriData, CropState, SoilState, fertilize_crop, harvest_crop,
        plant_crop, step_agriculture,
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
