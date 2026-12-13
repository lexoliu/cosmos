use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::material::MaterialRegistry;
use crate::voxel::{MaterialId, VACUUM_MATERIAL_ID};

/// Adjacent-voxel chemical reaction specification in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reaction {
    /// First reactant material id.
    pub reactant_a: MaterialId,
    /// Second reactant material id.
    pub reactant_b: MaterialId,
    /// Minimum local temperature required to trigger the reaction, in kelvin (`K`).
    pub min_temp_k: f32,
    /// Resulting material replacing `reactant_a`.
    pub product_a: MaterialId,
    /// Resulting material replacing `reactant_b`.
    pub product_b: MaterialId,
    /// Signed reaction enthalpy per voxel pair in joules (`J`):
    /// positive = exothermic (releases heat), negative = endothermic (absorbs heat).
    pub enthalpy_per_voxel_j: f32,
}

/// Typed fail-fast error returned when loading or validating a `ReactionRegistry`.
#[derive(Debug, Error)]
pub enum ReactionLoadError {
    /// TOML deserialization error.
    #[error("failed to parse reactions TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// Non-finite floating-point field.
    #[error("reaction #{index} field `{field}` must be finite, got {value}")]
    NonFiniteField {
        /// Zero-based reaction index.
        index: usize,
        /// Offending field name.
        field: &'static str,
        /// Non-finite value.
        value: f32,
    },
    /// Negative activation temperature.
    #[error("reaction #{index} min_temp_k must be >= 0 K, got {value}")]
    NegativeMinTemp {
        /// Zero-based reaction index.
        index: usize,
        /// Invalid temperature.
        value: f32,
    },
    /// Reactant cannot be vacuum (`0`).
    #[error("reaction #{index} `{field}` cannot be vacuum id 0")]
    ZeroReactant {
        /// Zero-based reaction index.
        index: usize,
        /// Offending reactant field name.
        field: &'static str,
    },
    /// Reaction products are identical to reactants (perpetual heating/cooling loop).
    #[error(
        "reaction #{index} ({reactant_a}, {reactant_b}) produces identical reactants, creating a perpetual loop"
    )]
    NoOpReaction {
        /// Zero-based reaction index.
        index: usize,
        /// First reactant id.
        reactant_a: MaterialId,
        /// Second reactant id.
        reactant_b: MaterialId,
    },
    /// Referenced material id does not exist in `MaterialRegistry`.
    #[error("reaction #{index} `{field}` references unknown material id {id}")]
    UnknownMaterial {
        /// Zero-based reaction index.
        index: usize,
        /// Offending field name.
        field: &'static str,
        /// Unknown material id.
        id: MaterialId,
    },
}

/// Compile-time reaction descriptor embedded into binaries by `cosmos-asset-macros`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticReactionDef {
    /// First reactant material id.
    pub reactant_a: MaterialId,
    /// Second reactant material id.
    pub reactant_b: MaterialId,
    /// Minimum local temperature required to trigger the reaction, in kelvin (`K`).
    pub min_temp_k: f32,
    /// Resulting material replacing `reactant_a`.
    pub product_a: MaterialId,
    /// Resulting material replacing `reactant_b`.
    pub product_b: MaterialId,
    /// Signed reaction enthalpy per voxel pair in joules (`J`).
    pub enthalpy_per_voxel_j: f32,
}

/// Registry of symmetric adjacent-voxel chemical reactions.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionRegistry {
    reactions: Vec<Reaction>,
}

impl ReactionRegistry {
    /// Constructs a validated `ReactionRegistry`, failing fast on invalid SI bounds
    /// or perpetual no-op reactions.
    ///
    /// # Errors
    ///
    /// Returns [`ReactionLoadError`] if any reaction has a vacuum reactant,
    /// non-finite or negative `min_temp_k`, non-finite enthalpy, or identical
    /// reactants and products.
    pub fn try_new(reactions: Vec<Reaction>) -> Result<Self, ReactionLoadError> {
        for (index, reaction) in reactions.iter().enumerate() {
            validate_reaction(index, reaction)?;
        }
        Ok(Self { reactions })
    }

    /// Constructs a validated `ReactionRegistry`.
    ///
    /// # Panics
    ///
    /// Panics if any reaction violates `ReactionLoadError`.
    #[must_use]
    pub fn new(reactions: Vec<Reaction>) -> Self {
        Self::try_new(reactions)
            .unwrap_or_else(|error| panic!("invalid reaction registry: {error}"))
    }

    /// Constructs a validated `ReactionRegistry` from compile-time static descriptors.
    ///
    /// # Panics
    ///
    /// Panics if any reaction violates `ReactionLoadError`.
    #[must_use]
    pub fn from_static_reactions(entries: &[StaticReactionDef]) -> Self {
        let reactions = entries
            .iter()
            .map(|entry| Reaction {
                reactant_a: entry.reactant_a,
                reactant_b: entry.reactant_b,
                min_temp_k: entry.min_temp_k,
                product_a: entry.product_a,
                product_b: entry.product_b,
                enthalpy_per_voxel_j: entry.enthalpy_per_voxel_j,
            })
            .collect();
        Self::new(reactions)
    }

    /// Parses and validates a `ReactionRegistry` from TOML text.
    ///
    /// # Errors
    ///
    /// Returns [`ReactionLoadError`] if TOML parsing fails or any reaction is invalid.
    pub fn from_toml_str(input: &str) -> Result<Self, ReactionLoadError> {
        #[derive(Deserialize)]
        struct ReactionTable {
            reactions: Vec<Reaction>,
        }

        let parsed: ReactionTable = toml::from_str(input)?;
        Self::try_new(parsed.reactions)
    }

    /// Parses and validates a `ReactionRegistry` against a loaded `MaterialRegistry`,
    /// rejecting any undefined material cross-references.
    ///
    /// # Errors
    ///
    /// Returns [`ReactionLoadError`] if TOML parsing fails, any reaction is invalid,
    /// or any reactant/product ID is missing from `materials`.
    pub fn from_toml_str_with_materials(
        input: &str,
        materials: &MaterialRegistry,
    ) -> Result<Self, ReactionLoadError> {
        let registry = Self::from_toml_str(input)?;
        registry.validate_against_materials(materials)?;
        Ok(registry)
    }

    /// Validates that every reactant and product id exists in `materials`.
    ///
    /// # Errors
    ///
    /// Returns [`ReactionLoadError::UnknownMaterial`] if any referenced material ID
    /// does not exist in `materials`.
    pub fn validate_against_materials(
        &self,
        materials: &MaterialRegistry,
    ) -> Result<(), ReactionLoadError> {
        for (index, reaction) in self.reactions.iter().enumerate() {
            for (field, id) in [
                ("reactant_a", reaction.reactant_a),
                ("reactant_b", reaction.reactant_b),
                ("product_a", reaction.product_a),
                ("product_b", reaction.product_b),
            ] {
                if materials.get(id).is_none() {
                    return Err(ReactionLoadError::UnknownMaterial { index, field, id });
                }
            }
        }
        Ok(())
    }

    /// Number of registered reactions.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.reactions.len()
    }

    /// Returns `true` if no reactions are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.reactions.is_empty()
    }

    /// Iterates over all registered reactions.
    pub fn iter(&self) -> impl Iterator<Item = &Reaction> {
        self.reactions.iter()
    }

    /// Symmetrically finds a matching reaction for adjacent materials `(a, b)` at `temp_k` kelvin.
    #[must_use]
    pub fn find(&self, a: MaterialId, b: MaterialId, temp_k: f32) -> Option<&Reaction> {
        if !temp_k.is_finite() {
            return None;
        }
        self.reactions.iter().find(|reaction| {
            reaction.min_temp_k <= temp_k
                && ((reaction.reactant_a == a && reaction.reactant_b == b)
                    || (reaction.reactant_a == b && reaction.reactant_b == a))
        })
    }
}

impl Reaction {
    /// Maps `(a, b)` reactant order to `(product_for_a, product_for_b)`.
    #[must_use]
    pub const fn products_for_pair(
        &self,
        a: MaterialId,
        b: MaterialId,
    ) -> Option<(MaterialId, MaterialId)> {
        if self.reactant_a == a && self.reactant_b == b {
            Some((self.product_a, self.product_b))
        } else if self.reactant_a == b && self.reactant_b == a {
            Some((self.product_b, self.product_a))
        } else {
            None
        }
    }
}

fn validate_reaction(index: usize, reaction: &Reaction) -> Result<(), ReactionLoadError> {
    if reaction.reactant_a == VACUUM_MATERIAL_ID {
        return Err(ReactionLoadError::ZeroReactant {
            index,
            field: "reactant_a",
        });
    }
    if reaction.reactant_b == VACUUM_MATERIAL_ID {
        return Err(ReactionLoadError::ZeroReactant {
            index,
            field: "reactant_b",
        });
    }
    if !reaction.min_temp_k.is_finite() {
        return Err(ReactionLoadError::NonFiniteField {
            index,
            field: "min_temp_k",
            value: reaction.min_temp_k,
        });
    }
    if reaction.min_temp_k < 0.0 {
        return Err(ReactionLoadError::NegativeMinTemp {
            index,
            value: reaction.min_temp_k,
        });
    }
    if !reaction.enthalpy_per_voxel_j.is_finite() {
        return Err(ReactionLoadError::NonFiniteField {
            index,
            field: "enthalpy_per_voxel_j",
            value: reaction.enthalpy_per_voxel_j,
        });
    }
    let unchanged = (reaction.product_a == reaction.reactant_a
        && reaction.product_b == reaction.reactant_b)
        || (reaction.product_a == reaction.reactant_b && reaction.product_b == reaction.reactant_a);
    if unchanged {
        return Err(ReactionLoadError::NoOpReaction {
            index,
            reactant_a: reaction.reactant_a,
            reactant_b: reaction.reactant_b,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::material::MaterialRegistry;

    use super::{ReactionLoadError, ReactionRegistry};

    #[test]
    fn reactions_asset_validates_against_materials_and_matches_symmetrically() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let reactions = ReactionRegistry::from_toml_str_with_materials(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/reactions.toml"
            )),
            &materials,
        )
        .expect("parse and validate reactions");

        assert!(!reactions.is_empty());
        let lava = materials.id_of("lava").expect("lava");
        let water = materials.id_of("water").expect("water");
        let stone = materials.id_of("stone").expect("stone");
        let air = materials.id_of("air").expect("air");

        assert!(reactions.find(lava, water, 300.0).is_none());
        let forward = reactions
            .find(lava, water, 1200.0)
            .expect("lava-water quenching reaction");
        let reverse = reactions
            .find(water, lava, 1200.0)
            .expect("reversed lava-water quenching reaction");
        assert_eq!(forward, reverse);
        assert_eq!(forward.products_for_pair(lava, water), Some((stone, air)));
        assert_eq!(forward.products_for_pair(water, lava), Some((air, stone)));
    }

    #[test]
    fn rejects_perpetual_cooling_loop_and_unknown_materials() {
        let loop_toml = r"
[[reactions]]
reactant_a = 3
reactant_b = 5
min_temp_k = 350.0
product_a = 3
product_b = 5
enthalpy_per_voxel_j = -500000.0
";
        assert!(matches!(
            ReactionRegistry::from_toml_str(loop_toml),
            Err(ReactionLoadError::NoOpReaction { .. })
        ));

        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let unknown_toml = r"
[[reactions]]
reactant_a = 9999
reactant_b = 2
min_temp_k = 300.0
product_a = 2
product_b = 3
enthalpy_per_voxel_j = 1000.0
";
        assert!(matches!(
            ReactionRegistry::from_toml_str_with_materials(unknown_toml, &materials),
            Err(ReactionLoadError::UnknownMaterial { id: 9999, .. })
        ));
    }
}
