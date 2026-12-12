use bitcode::{Decode, Encode};
use rustc_hash::FxHashSet;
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureStats {
    pub max_health: f32,
    pub damage: f32,
    pub speed: f32,
    pub armor: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AabbRegion {
    pub min: [u8; 3],
    pub max: [u8; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PartFunction {
    Perception { range_factor: f32 },
    Core,
    Locomotion { speed_factor: f32 },
    Attack { damage_factor: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct BodyVariation {
    pub color_jitter: f32,
    pub size_scale: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LocomotionType {
    Walking { jump_height: u8, can_swim: bool },
    Flying { max_altitude: f32 },
    Burrowing { max_hardness: f32 },
    Climbing { max_angle: f32 },
    Aquatic { surface_ok: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBodyPartDef {
    pub name: &'static str,
    pub region: AabbRegion,
    pub function: PartFunction,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBodyPlan {
    pub size: [u8; 3],
    pub template: &'static str,
    pub parts: &'static [StaticBodyPartDef],
    pub variation: BodyVariation,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSpawnConditions {
    pub planet_types: &'static [&'static str],
    pub light_range: [f32; 2],
    pub altitude_range: [i64; 2],
    pub temperature_range: [f32; 2],
    pub max_per_chunk: u8,
    pub group_size: [u8; 2],
    pub spawn_interval_ticks: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticCreatureSoundSet {
    pub sound_idle: &'static str,
    pub sound_alert: &'static str,
    pub sound_attack: &'static str,
    pub sound_hurt: &'static str,
    pub sound_death: &'static str,
    pub sound_footstep: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticCreatureDef {
    pub name: &'static str,
    pub body_plan: StaticBodyPlan,
    pub locomotion: LocomotionType,
    pub senses: CreatureSenses,
    pub behavior: &'static str,
    pub stats: CreatureStats,
    pub spawn_conditions: StaticSpawnConditions,
    pub drops: &'static [DropEntry],
    pub sounds: StaticCreatureSoundSet,
}

#[must_use]
pub const fn spawn_allows_planet_type(
    spawn: &StaticSpawnConditions,
    planet_kind_tag: &'static str,
) -> bool {
    let mut index = 0;
    while index < spawn.planet_types.len() {
        if str_eq(spawn.planet_types[index], planet_kind_tag) {
            return true;
        }
        index += 1;
    }
    false
}

#[must_use]
pub fn spawn_allows_planet_type_runtime(spawn: &SpawnConditions, planet_kind_tag: &str) -> bool {
    spawn
        .planet_types
        .iter()
        .any(|planet| planet == planet_kind_tag)
}

#[must_use]
pub const fn creature_display_material(
    def: &StaticCreatureDef,
    fallback: MaterialId,
) -> MaterialId {
    if def.drops.is_empty() {
        fallback
    } else {
        def.drops[0].material
    }
}

#[must_use]
pub fn creature_display_material_runtime(def: &CreatureDef, fallback: MaterialId) -> MaterialId {
    def.drops
        .first()
        .map(|drop| drop.material)
        .unwrap_or(fallback)
}

const fn str_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut index = 0;
    while index < left.len() {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

#[derive(Debug, Default, Clone)]
pub struct CreatureRegistry {
    creatures: Vec<CreatureDef>,
}

impl CreatureRegistry {
    #[must_use]
    pub fn from_static_creatures(creatures: &'static [StaticCreatureDef]) -> Self {
        Self::new(
            creatures
                .iter()
                .map(|creature| CreatureDef {
                    name: creature.name.to_owned(),
                    body_plan: BodyPlan {
                        size: creature.body_plan.size,
                        template: creature.body_plan.template.to_owned(),
                        parts: creature
                            .body_plan
                            .parts
                            .iter()
                            .map(|part| BodyPartDef {
                                name: part.name.to_owned(),
                                region: part.region,
                                function: part.function,
                            })
                            .collect(),
                        variation: creature.body_plan.variation,
                    },
                    locomotion: creature.locomotion,
                    senses: creature.senses,
                    behavior: creature.behavior.to_owned(),
                    stats: creature.stats,
                    spawn_conditions: SpawnConditions {
                        planet_types: creature
                            .spawn_conditions
                            .planet_types
                            .iter()
                            .map(|planet| (*planet).to_owned())
                            .collect(),
                        light_range: creature.spawn_conditions.light_range,
                        altitude_range: creature.spawn_conditions.altitude_range,
                        temperature_range: creature.spawn_conditions.temperature_range,
                        max_per_chunk: creature.spawn_conditions.max_per_chunk,
                        group_size: creature.spawn_conditions.group_size,
                        spawn_interval_ticks: creature.spawn_conditions.spawn_interval_ticks,
                    },
                    drops: creature.drops.to_vec(),
                    sounds: CreatureSoundSet {
                        sound_idle: creature.sounds.sound_idle.to_owned(),
                        sound_alert: creature.sounds.sound_alert.to_owned(),
                        sound_attack: creature.sounds.sound_attack.to_owned(),
                        sound_hurt: creature.sounds.sound_hurt.to_owned(),
                        sound_death: creature.sounds.sound_death.to_owned(),
                        sound_footstep: creature.sounds.sound_footstep.to_owned(),
                    },
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(creatures: Vec<CreatureDef>) -> Self {
        let mut names = FxHashSet::default();
        for creature in &creatures {
            assert!(!creature.name.is_empty(), "creature name must not be empty");
            assert!(
                names.insert(creature.name.clone()),
                "duplicate creature name {}",
                creature.name
            );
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
                !creature.behavior.is_empty(),
                "creature {} behavior must not be empty",
                creature.name
            );
            assert!(
                !creature.spawn_conditions.planet_types.is_empty(),
                "creature {} must define spawn planet types",
                creature.name
            );
            assert!(
                creature.spawn_conditions.max_per_chunk > 0,
                "creature {} max_per_chunk must be positive",
                creature.name
            );
            assert!(
                creature.spawn_conditions.group_size[0] > 0,
                "creature {} min group size must be positive",
                creature.name
            );
            assert!(
                creature.spawn_conditions.group_size[0] <= creature.spawn_conditions.group_size[1],
                "creature {} group size range must be ordered",
                creature.name
            );
            assert!(
                creature.spawn_conditions.spawn_interval_ticks > 0,
                "creature {} spawn interval must be positive",
                creature.name
            );
            for drop in &creature.drops {
                assert!(
                    drop.count > 0,
                    "creature {} drop count must be positive",
                    creature.name
                );
                assert!(
                    (0.0..=1.0).contains(&drop.chance),
                    "creature {} drop chance must be within 0..=1",
                    creature.name
                );
            }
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

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.creatures.is_empty()
    }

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
