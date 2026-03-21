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
