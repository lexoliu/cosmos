use serde::{Deserialize, Serialize};

use crate::item::ItemId;
use crate::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoiLootEntry {
    pub item: ItemId,
    pub max_count: u8,
    pub probability: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoiCreatureSpawn {
    pub species: String,
    pub count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticPoiCreatureSpawn {
    pub species: &'static str,
    pub count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnomalyEffect {
    AntiGravity { radius: u8 },
    Radiation { intensity: f32 },
    TemperatureExtreme { temperature: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PoiStructure {
    Ruin {
        footprint: [u8; 2],
        height: u8,
        material: MaterialId,
        decay: f32,
    },
    Cave {
        room_count: u8,
        corridor_width: u8,
    },
    Wreck {
        footprint: [u8; 2],
        height: u8,
        material: MaterialId,
    },
    Anomaly {
        effect: AnomalyEffect,
        material: MaterialId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoiDef {
    pub name: String,
    pub structure: PoiStructure,
    pub loot_table: Vec<PoiLootEntry>,
    pub creature_spawns: Vec<PoiCreatureSpawn>,
    pub min_spacing: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPoiDef {
    pub name: &'static str,
    pub structure: PoiStructure,
    pub loot_table: &'static [PoiLootEntry],
    pub creature_spawns: &'static [StaticPoiCreatureSpawn],
    pub min_spacing: u32,
}

#[derive(Debug, Default, Clone)]
pub struct PoiRegistry {
    pois: Vec<PoiDef>,
}

impl PoiRegistry {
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

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct PoiTable {
            poi: Vec<PoiDef>,
        }

        let parsed: PoiTable = toml::from_str(input)?;
        Ok(Self::new(parsed.poi))
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&PoiDef> {
        self.pois.iter().find(|poi| poi.name == name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PoiDef> {
        self.pois.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pois.len()
    }

    /// Whether the registry loaded no entries. A registry that parsed but came
    /// back empty means a truncated or misnamed asset, which callers check for
    /// rather than discovering later as a lookup failure.
    #[must_use]
    pub fn is_empty(&self) -> bool {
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
