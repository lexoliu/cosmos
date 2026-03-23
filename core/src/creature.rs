use serde::{Deserialize, Serialize};

use crate::material::OpticalProps;
use crate::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureDef {
    pub name: String,
    pub body_plan: BodyPlan,
    pub locomotion: LocomotionType,
    pub senses: CreatureSenses,
    pub behavior: String,
    pub stats: CreatureStats,
    pub spawn_conditions: SpawnConditions,
    pub drops: Vec<DropEntry>,
    pub sounds: CreatureSoundSet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureStats {
    pub max_health: f32,
    pub damage: f32,
    pub speed: f32,
    pub armor: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DropEntry {
    pub material: MaterialId,
    pub count: u8,
    #[serde(default = "default_drop_chance")]
    pub chance: f32,
}

const fn default_drop_chance() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPlan {
    pub size: [u8; 3],
    pub template: String,
    pub parts: Vec<BodyPartDef>,
    pub variation: BodyVariation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPartDef {
    pub name: String,
    pub region: AabbRegion,
    pub function: PartFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AabbRegion {
    pub min: [u8; 3],
    pub max: [u8; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PartFunction {
    Perception { range_factor: f32 },
    Core,
    Locomotion { speed_factor: f32 },
    Attack { damage_factor: f32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyVariation {
    pub color_jitter: f32,
    pub size_scale: [f32; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LocomotionType {
    Walking { jump_height: u8, can_swim: bool },
    Flying { max_altitude: f32 },
    Burrowing { max_hardness: f32 },
    Climbing { max_angle: f32 },
    Aquatic { surface_ok: bool },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureSenses {
    pub sight_range: f32,
    pub sight_fov: f32,
    pub hearing_range: f32,
    pub smell_range: f32,
    pub light_sensitivity: f32,
    pub temperature_preference: [f32; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpawnConditions {
    pub planet_types: Vec<String>,
    pub light_range: [f32; 2],
    pub altitude_range: [i64; 2],
    pub temperature_range: [f32; 2],
    pub max_per_chunk: u8,
    pub group_size: [u8; 2],
    pub spawn_interval_ticks: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureSoundSet {
    pub sound_idle: String,
    pub sound_alert: String,
    pub sound_attack: String,
    pub sound_hurt: String,
    pub sound_death: String,
    pub sound_footstep: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureMaterialDef {
    pub name: String,
    pub optical: OpticalProps,
}

#[derive(Debug, Default, Clone)]
pub struct CreatureRegistry {
    creatures: Vec<CreatureDef>,
}

impl CreatureRegistry {
    #[must_use]
    pub fn new(creatures: Vec<CreatureDef>) -> Self {
        for creature in &creatures {
            assert!(!creature.name.is_empty(), "creature name must not be empty");
            assert!(
                !creature.body_plan.template.is_empty(),
                "creature {} template must not be empty",
                creature.name
            );
            assert!(
                !creature.body_plan.parts.is_empty(),
                "creature {} must define body parts",
                creature.name
            );
            assert!(
                creature.spawn_conditions.group_size[0] > 0,
                "creature {} min group size must be positive",
                creature.name
            );
            assert!(
                creature.spawn_conditions.group_size[0]
                    <= creature.spawn_conditions.group_size[1],
                "creature {} group size range must be ordered",
                creature.name
            );
        }
        Self { creatures }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct CreatureTable {
            creature: Vec<CreatureDef>,
        }

        let parsed: CreatureTable = toml::from_str(input)?;
        Ok(Self::new(parsed.creature))
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<&CreatureDef> {
        self.creatures.get(index)
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&CreatureDef> {
        self.creatures.iter().find(|creature| creature.name == name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.creatures.len()
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &CreatureDef> {
        self.creatures.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::CreatureRegistry;

    #[test]
    fn creatures_asset_loads() {
        let registry = CreatureRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/creatures.toml"
        )))
        .expect("parse creatures.toml");
        assert!(registry.len() >= 4);
        let wolf = registry.get_by_name("wolf").expect("wolf creature");
        assert_eq!(wolf.behavior, "pack_hunter");
        assert!(!wolf.drops.is_empty());
    }
}
