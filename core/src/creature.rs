use bitcode::{Decode, Encode};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};

use crate::material::OpticalProps;
use crate::voxel::MaterialId;

/// Complete definition of a procedural voxel creature species.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureDef {
    /// Unique creature species identifier.
    pub name: String,
    /// Voxel body plan and articulated parts.
    pub body_plan: BodyPlan,
    /// Primary locomotion capability.
    pub locomotion: LocomotionType,
    /// Sensory ranges and environmental tolerances.
    pub senses: CreatureSenses,
    /// Behavior tree identifier governing AI decisions.
    pub behavior: String,
    /// Base combat and movement statistics.
    pub stats: CreatureStats,
    /// Natural spawning rules and limits.
    pub spawn_conditions: SpawnConditions,
    /// Loot entries dropped upon death.
    pub drops: Vec<DropEntry>,
    /// Sound asset keys for vocalizations and footsteps.
    pub sounds: CreatureSoundSet,
}

/// Base numerical combat and locomotion attributes for a creature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureStats {
    /// Maximum health points.
    pub max_health: f32,
    /// Base attack damage.
    pub damage: f32,
    /// Movement speed multiplier or base speed in `m/s`.
    pub speed: f32,
    /// Flat damage mitigation factor.
    pub armor: f32,
}

/// Loot entry dropped when a creature dies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct DropEntry {
    /// Dropped material identifier.
    pub material: MaterialId,
    /// Number of units dropped when triggered.
    pub count: u8,
    /// Drop probability in `0..=1`.
    #[serde(default = "default_drop_chance")]
    pub chance: f32,
}

const fn default_drop_chance() -> f32 {
    1.0
}

/// Procedural voxel anatomy template and part layout for a creature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPlan {
    /// Overall bounding dimensions `[x, y, z]` in sub-voxel or voxel units.
    pub size: [u8; 3],
    /// Skeletal/silhouette template name.
    pub template: String,
    /// Individual functional body regions.
    pub parts: Vec<BodyPartDef>,
    /// Per-instance deterministic variation bounds.
    pub variation: BodyVariation,
}

/// Functional body region within a [`BodyPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPartDef {
    /// Part identifier (e.g. `head`, `torso`).
    pub name: String,
    /// Axis-aligned bounding box of this part within the body plan.
    pub region: AabbRegion,
    /// Functional role of this body part.
    pub function: PartFunction,
}

/// Integer axis-aligned bounding box in body-plan grid coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AabbRegion {
    /// Inclusive minimum corner `[x, y, z]`.
    pub min: [u8; 3],
    /// Exclusive or inclusive maximum corner `[x, y, z]`.
    pub max: [u8; 3],
}

/// Gameplay role served by a creature body part.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PartFunction {
    /// Sensory organ scaling detection range.
    Perception {
        /// Multiplicative sensory range factor.
        range_factor: f32,
    },
    /// Vital torso/core segment.
    Core,
    /// Limb or thruster scaling movement speed.
    Locomotion {
        /// Multiplicative speed factor.
        speed_factor: f32,
    },
    /// Weaponized appendage scaling attack damage.
    Attack {
        /// Multiplicative damage factor.
        damage_factor: f32,
    },
}

/// Deterministic morphological and color variation parameters for spawned individuals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct BodyVariation {
    /// Maximum albedo color jitter in `0..=1`.
    pub color_jitter: f32,
    /// Inclusive `[min, max]` uniform scale range.
    pub size_scale: [f32; 2],
}

/// Locomotion mode and terrain traversal limits for a creature species.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LocomotionType {
    /// Ground-walking creature with optional swimming ability.
    Walking {
        /// Maximum vertical step/jump height in metres.
        jump_height: u8,
        /// Whether the creature can swim in liquids.
        can_swim: bool,
    },
    /// Airborne flying creature.
    Flying {
        /// Maximum cruising altitude in metres above terrain.
        max_altitude: f32,
    },
    /// Subterranean burrowing creature.
    Burrowing {
        /// Maximum Mohs hardness of material the creature can tunnel through.
        max_hardness: f32,
    },
    /// Surface-clinging climber.
    Climbing {
        /// Maximum climbable slope angle in degrees or radians per solver config.
        max_angle: f32,
    },
    /// Swimming aquatic creature.
    Aquatic {
        /// Whether the creature can surface or beach temporarily.
        surface_ok: bool,
    },
}

/// Sensory detection ranges and environmental comfort bounds for a creature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CreatureSenses {
    /// Height of the eyes above the ground in metres at unit body scale.
    pub eye_height_m: f32,
    /// Visual detection range in metres.
    pub sight_range: f32,
    /// Visual field-of-view angle in degrees or radians per perception config.
    pub sight_fov: f32,
    /// Auditory detection range in metres.
    pub hearing_range: f32,
    /// Olfactory trail detection range in metres.
    pub smell_range: f32,
    /// Normalized sensitivity to light (`0..=1`).
    pub light_sensitivity: f32,
    /// Preferred ambient `[min, max]` temperature in kelvin (`K`).
    pub temperature_preference: [f32; 2],
}

/// Environmental constraints and density limits governing natural creature spawning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpawnConditions {
    /// Allowed planet archetype tags.
    pub planet_types: Vec<String>,
    /// Allowed normalized ambient light `[min, max]`.
    pub light_range: [f32; 2],
    /// Allowed planetary altitude `[min, max]` in metres.
    pub altitude_range: [i64; 2],
    /// Allowed ambient temperature `[min, max]` in kelvin (`K`).
    pub temperature_range: [f32; 2],
    /// Maximum simultaneous individuals of this species per chunk.
    pub max_per_chunk: u8,
    /// Inclusive `[min, max]` pack size per spawn roll.
    pub group_size: [u8; 2],
    /// Minimum ticks between spawn attempts.
    pub spawn_interval_ticks: u32,
}

/// Sound asset identifiers for creature audio cues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatureSoundSet {
    /// Ambient idle vocalization key.
    pub sound_idle: String,
    /// Alert/aggro vocalization key.
    pub sound_alert: String,
    /// Attack vocalization or strike key.
    pub sound_attack: String,
    /// Hurt vocalization key.
    pub sound_hurt: String,
    /// Death vocalization key.
    pub sound_death: String,
    /// Footstep audio cue key.
    pub sound_footstep: String,
}

/// Voxel material optical definition used for creature body rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureMaterialDef {
    /// Unique creature material identifier.
    pub name: String,
    /// Optical shading properties.
    pub optical: OpticalProps,
}

/// Compile-time static representation of a [`BodyPartDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBodyPartDef {
    /// Static part identifier.
    pub name: &'static str,
    /// Bounding box within the body plan.
    pub region: AabbRegion,
    /// Functional role of the part.
    pub function: PartFunction,
}

/// Compile-time static representation of a [`BodyPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBodyPlan {
    /// Overall body dimensions.
    pub size: [u8; 3],
    /// Static silhouette template name.
    pub template: &'static str,
    /// Static slice of body part definitions.
    pub parts: &'static [StaticBodyPartDef],
    /// Variation bounds.
    pub variation: BodyVariation,
}

/// Compile-time static representation of [`SpawnConditions`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSpawnConditions {
    /// Static slice of allowed planet archetype tags.
    pub planet_types: &'static [&'static str],
    /// Allowed normalized ambient light `[min, max]`.
    pub light_range: [f32; 2],
    /// Allowed altitude `[min, max]` in metres.
    pub altitude_range: [i64; 2],
    /// Allowed temperature `[min, max]` in kelvin (`K`).
    pub temperature_range: [f32; 2],
    /// Maximum simultaneous individuals per chunk.
    pub max_per_chunk: u8,
    /// Inclusive `[min, max]` pack size.
    pub group_size: [u8; 2],
    /// Minimum ticks between spawn attempts.
    pub spawn_interval_ticks: u32,
}

/// Compile-time static representation of a [`CreatureSoundSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticCreatureSoundSet {
    /// Ambient idle vocalization key.
    pub sound_idle: &'static str,
    /// Alert/aggro vocalization key.
    pub sound_alert: &'static str,
    /// Attack cue key.
    pub sound_attack: &'static str,
    /// Hurt vocalization key.
    pub sound_hurt: &'static str,
    /// Death vocalization key.
    pub sound_death: &'static str,
    /// Footstep cue key.
    pub sound_footstep: &'static str,
}

/// Compile-time static representation of a [`CreatureDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticCreatureDef {
    /// Unique static creature species identifier.
    pub name: &'static str,
    /// Static body plan.
    pub body_plan: StaticBodyPlan,
    /// Primary locomotion capability.
    pub locomotion: LocomotionType,
    /// Sensory ranges and tolerances.
    pub senses: CreatureSenses,
    /// Behavior tree identifier.
    pub behavior: &'static str,
    /// Base stats.
    pub stats: CreatureStats,
    /// Static spawning rules.
    pub spawn_conditions: StaticSpawnConditions,
    /// Static slice of loot drops.
    pub drops: &'static [DropEntry],
    /// Static sound asset keys.
    pub sounds: StaticCreatureSoundSet,
}

/// Returns `true` if `spawn` permits spawning on `planet_kind_tag` (const-evaluable).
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

/// Returns `true` if `spawn` permits spawning on `planet_kind_tag`.
#[must_use]
pub fn spawn_allows_planet_type_runtime(spawn: &SpawnConditions, planet_kind_tag: &str) -> bool {
    spawn
        .planet_types
        .iter()
        .any(|planet| planet == planet_kind_tag)
}

/// Selects a representative voxel material for rendering a static creature definition.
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

/// Selects a representative voxel material for rendering a runtime creature definition.
#[must_use]
pub fn creature_display_material_runtime(def: &CreatureDef, fallback: MaterialId) -> MaterialId {
    def.drops.first().map_or(fallback, |drop| drop.material)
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

/// Loaded registry of creature species definitions.
#[derive(Debug, Default, Clone)]
pub struct CreatureRegistry {
    creatures: Vec<CreatureDef>,
}

impl CreatureRegistry {
    /// Builds a [`CreatureRegistry`] from compile-time static creature definitions.
    ///
    /// # Panics
    ///
    /// Panics if any creature fails [`Self::new`] validation.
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

    /// Validates and wraps a list of [`CreatureDef`] entries into a [`CreatureRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any creature has an empty or duplicate name, empty template/parts/behavior/
    /// planet types, invalid group size or spawn counts, or out-of-range drop parameters.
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
                creature.senses.eye_height_m.is_finite() && creature.senses.eye_height_m > 0.0,
                "creature {} eye height must be positive and finite",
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

    /// Parses a creature registry from TOML text containing `[[creature]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid creature registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed creature fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct CreatureTable {
            creature: Vec<CreatureDef>,
        }

        let parsed: CreatureTable = toml::from_str(input)?;
        Ok(Self::new(parsed.creature))
    }

    /// Returns the creature definition at `index`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&CreatureDef> {
        self.creatures.get(index)
    }

    /// Looks up a creature definition by its unique `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&CreatureDef> {
        self.creatures.iter().find(|creature| creature.name == name)
    }

    /// Returns the number of registered creature species.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.creatures.len()
    }

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.creatures.is_empty()
    }

    /// Iterates all registered [`CreatureDef`] entries in definition order.
    pub fn iter(&self) -> impl Iterator<Item = &CreatureDef> {
        self.creatures.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::{CreatureRegistry, DropEntry};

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
        assert_ne!(wolf.drops, Vec::<DropEntry>::new());
    }
}
