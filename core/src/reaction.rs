use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reaction {
    pub reactant_a: MaterialId,
    pub reactant_b: MaterialId,
    pub min_temp: u16,
    pub product_a: MaterialId,
    pub product_b: MaterialId,
    pub heat_delta: i32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactionRegistry {
    reactions: Vec<Reaction>,
}

impl ReactionRegistry {
    #[must_use]
    pub fn new(reactions: Vec<Reaction>) -> Self {
        Self { reactions }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct ReactionTable {
            reactions: Vec<Reaction>,
        }

        let parsed: ReactionTable = toml::from_str(input)?;
        Ok(Self::new(parsed.reactions))
    }

    #[must_use]
    pub fn find(&self, a: MaterialId, b: MaterialId, temp: u16) -> Option<&Reaction> {
        self.reactions.iter().find(|reaction| {
            reaction.min_temp <= temp
                && ((reaction.reactant_a == a && reaction.reactant_b == b)
                    || (reaction.reactant_a == b && reaction.reactant_b == a))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ReactionRegistry;

    #[test]
    fn reactions_asset_loads_and_matches_temperature_threshold() {
        let reactions = ReactionRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/reactions.toml"
        )))
        .expect("parse reactions");

        assert!(reactions.find(2, 4, 300).is_none());
        let reaction = reactions.find(2, 4, 350).expect("dirt-water reaction");
        assert_eq!(reaction.product_a, 2);
        assert_eq!(reaction.product_b, 4);
        assert_eq!(reaction.heat_delta, -25);
    }

    #[test]
    fn reaction_lookup_is_symmetric() {
        let reactions = ReactionRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/reactions.toml"
        )))
        .expect("parse reactions");

        let a = reactions.find(1, 4, 1200).expect("stone-water reaction");
        let b = reactions
            .find(4, 1, 1200)
            .expect("stone-water reaction reversed");
        assert_eq!(a, b);
    }
}
