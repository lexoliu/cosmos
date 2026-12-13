use serde::{Deserialize, Serialize};

use crate::item::ItemId;
use crate::voxel::MaterialId;

/// Single item entry in a point-of-interest loot table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoiLootEntry {
    /// Item identifier to roll.
    pub item: ItemId,
    /// Maximum stack count awarded when rolled.
    pub max_count: u8,
    /// Drop probability in `0..=1`.
    pub probability: f32,
}

/// Creature spawn specification attached to a point of interest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoiCreatureSpawn {
    /// Creature species identifier.
    pub species: String,
    /// Number of creatures spawned around the POI.
    pub count: u8,
}

/// Compile-time static representation of a [`PoiCreatureSpawn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticPoiCreatureSpawn {
    /// Static creature species identifier.
    pub species: &'static str,
    /// Number of creatures spawned around the POI.
    pub count: u8,
}

/// Environmental field hazard emitted by an anomaly point of interest.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnomalyEffect {
    /// Reduced-gravity field within `radius` metres.
    AntiGravity {
        /// Effect radius in metres.
        radius: u8,
    },
    /// Ionizing radiation field.
    Radiation {
        /// Normalized radiation intensity.
        intensity: f32,
    },
    /// Localized thermal anomaly.
    TemperatureExtreme {
        /// Target anomaly temperature in kelvin (`K`).
        temperature: f32,
    },
}

/// Structural layout archetype for a point of interest.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PoiStructure {
    /// Decayed architectural ruin.
    Ruin {
        /// Horizontal footprint `[width, depth]` in metres.
        footprint: [u8; 2],
        /// Structure height in metres.
        height: u8,
        /// Primary structural material.
        material: MaterialId,
        /// Fractional structural decay in `0..=1`.
        decay: f32,
    },
    /// Underground cavern network.
    Cave {
        /// Number of connected chambers.
        room_count: u8,
        /// Tunnel width in metres.
        corridor_width: u8,
    },
    /// Crashed vessel or machinery wreck.
    Wreck {
        /// Horizontal footprint `[width, depth]` in metres.
        footprint: [u8; 2],
        /// Wreck height in metres.
        height: u8,
        /// Primary hull material.
        material: MaterialId,
    },
    /// Physical anomaly core with surrounding field effect.
    Anomaly {
        /// Field effect emitted by the anomaly.
        effect: AnomalyEffect,
        /// Core block material.
        material: MaterialId,
    },
}

/// Complete point-of-interest placement and encounter definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoiDef {
    /// Unique POI identifier.
    pub name: String,
    /// Structural layout archetype.
    pub structure: PoiStructure,
    /// Loot entries rolled for containers in the POI.
    pub loot_table: Vec<PoiLootEntry>,
    /// Creatures spawned at the POI.
    pub creature_spawns: Vec<PoiCreatureSpawn>,
    /// Minimum horizontal spacing between POIs in metres.
    pub min_spacing: u32,
}

/// Compile-time static representation of a [`PoiDef`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPoiDef {
    /// Unique static POI identifier.
    pub name: &'static str,
    /// Structural layout archetype.
    pub structure: PoiStructure,
    /// Static slice of loot entries.
    pub loot_table: &'static [PoiLootEntry],
    /// Static slice of creature spawn specifications.
    pub creature_spawns: &'static [StaticPoiCreatureSpawn],
    /// Minimum horizontal spacing between POIs in metres.
    pub min_spacing: u32,
}

/// Loaded registry of point-of-interest definitions.
#[derive(Debug, Default, Clone)]
pub struct PoiRegistry {
    pois: Vec<PoiDef>,
}

impl PoiRegistry {
    /// Builds a [`PoiRegistry`] from compile-time static POI definitions.
    ///
    /// # Panics
    ///
    /// Panics if any POI fails [`Self::new`] validation.
    #[must_use]
    pub fn from_static_pois(pois: &'static [StaticPoiDef]) -> Self {
        Self::new(
            pois.iter()
                .map(|poi| PoiDef {
                    name: poi.name.to_owned(),
                    structure: poi.structure,
                    loot_table: poi.loot_table.to_vec(),
                    creature_spawns: poi
                        .creature_spawns
                        .iter()
                        .map(|spawn| PoiCreatureSpawn {
                            species: spawn.species.to_owned(),
                            count: spawn.count,
                        })
                        .collect(),
                    min_spacing: poi.min_spacing,
                })
                .collect(),
        )
    }

    /// Validates and wraps a list of [`PoiDef`] entries into a [`PoiRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any POI has an empty name, zero `min_spacing`, invalid structural
    /// dimensions, out-of-range ruin `decay` (`0..=1`), or out-of-range loot
    /// `probability` (`0..=1`).
    #[must_use]
    pub fn new(pois: Vec<PoiDef>) -> Self {
        for poi in &pois {
            assert!(!poi.name.is_empty(), "poi name must not be empty");
            assert!(
                poi.min_spacing > 0,
                "poi {} must define min spacing",
                poi.name
            );
            match &poi.structure {
                PoiStructure::Ruin {
                    footprint,
                    height,
                    decay,
                    ..
                } => {
                    assert!(
                        footprint[0] > 0 && footprint[1] > 0,
                        "ruin {} footprint must be positive",
                        poi.name
                    );
                    assert!(*height > 0, "ruin {} height must be positive", poi.name);
                    assert!(
                        (0.0..=1.0).contains(decay),
                        "ruin {} decay must be within 0..=1",
                        poi.name
                    );
                }
                PoiStructure::Cave {
                    room_count,
                    corridor_width,
                } => {
                    assert!(*room_count > 0, "cave {} must define room count", poi.name);
                    assert!(
                        *corridor_width > 0,
                        "cave {} must define corridor width",
                        poi.name
                    );
                }
                PoiStructure::Wreck {
                    footprint, height, ..
                } => {
                    assert!(
                        footprint[0] > 0 && footprint[1] > 0,
                        "wreck {} footprint must be positive",
                        poi.name
                    );
                    assert!(*height > 0, "wreck {} height must be positive", poi.name);
                }
                PoiStructure::Anomaly { .. } => {}
            }
            for loot in &poi.loot_table {
                assert!(
                    (0.0..=1.0).contains(&loot.probability),
                    "poi {} loot probability must be within 0..=1",
                    poi.name
                );
            }
        }
        Self { pois }
    }

    /// Parses a POI registry from TOML text containing `[[poi]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid POI registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed POI fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct PoiTable {
            poi: Vec<PoiDef>,
        }

        let parsed: PoiTable = toml::from_str(input)?;
        Ok(Self::new(parsed.poi))
    }

    /// Looks up a POI definition by its unique `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&PoiDef> {
        self.pois.iter().find(|poi| poi.name == name)
    }

    /// Iterates all registered [`PoiDef`] entries in definition order.
    pub fn iter(&self) -> impl Iterator<Item = &PoiDef> {
        self.pois.iter()
    }

    /// Returns the number of registered POIs.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.pois.len()
    }

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pois.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::PoiRegistry;

    #[test]
    fn loads_poi_registry_from_assets() {
        let registry = PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("parse pois.toml");
        assert!(registry.len() >= 4);
        assert!(registry.get_by_name("surface_ruin").is_some());
    }
}
