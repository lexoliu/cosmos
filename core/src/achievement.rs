use bitcode::{Decode, Encode};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct AchievementId(String);

impl AchievementId {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        assert!(!id.is_empty(), "achievement id must not be empty");
        Self(id)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for AchievementId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AchievementCriteria {
    pub event: String,
    pub target: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AchievementDef {
    pub id: AchievementId,
    pub name: String,
    pub description: String,
    pub parent: Option<AchievementId>,
    pub hidden: bool,
    pub criteria: AchievementCriteria,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticAchievementCriteria {
    pub event: &'static str,
    pub target: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticAchievementDef {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub parent: Option<&'static str>,
    pub hidden: bool,
    pub criteria: StaticAchievementCriteria,
}

#[derive(Debug, Default, Clone)]
pub struct AchievementRegistry {
    achievements: Vec<AchievementDef>,
    by_id: FxHashMap<AchievementId, usize>,
}

impl AchievementRegistry {
    #[must_use]
    pub fn from_static_achievements(achievements: &'static [StaticAchievementDef]) -> Self {
        Self::new(
            achievements
                .iter()
                .map(|achievement| AchievementDef {
                    id: AchievementId::new(achievement.id),
                    name: achievement.name.to_owned(),
                    description: achievement.description.to_owned(),
                    parent: achievement.parent.map(AchievementId::new),
                    hidden: achievement.hidden,
                    criteria: AchievementCriteria {
                        event: achievement.criteria.event.to_owned(),
                        target: achievement.criteria.target,
                    },
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(achievements: Vec<AchievementDef>) -> Self {
        let mut by_id = FxHashMap::default();
        for (index, achievement) in achievements.iter().enumerate() {
            assert!(
                !achievement.name.is_empty(),
                "achievement {} must not have an empty name",
                achievement.id
            );
            assert!(
                !achievement.description.is_empty(),
                "achievement {} must not have an empty description",
                achievement.id
            );
            assert!(
                !achievement.criteria.event.is_empty(),
                "achievement {} must define an event key",
                achievement.id
            );
            assert!(
                achievement.criteria.target > 0,
                "achievement {} must have a positive target",
                achievement.id
            );
            let previous = by_id.insert(achievement.id.clone(), index);
            assert!(
                previous.is_none(),
                "duplicate achievement id: {}",
                achievement.id
            );
        }
        for achievement in &achievements {
            if let Some(parent) = &achievement.parent {
                assert!(
                    by_id.contains_key(parent),
                    "achievement {} references missing parent {}",
                    achievement.id,
                    parent
                );
            }
        }
        Self {
            achievements,
            by_id,
        }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct AchievementTable {
            achievement: Vec<AchievementDef>,
        }

        let parsed: AchievementTable = toml::from_str(input)?;
        Ok(Self::new(parsed.achievement))
    }

    #[must_use]
    pub fn get(&self, id: &AchievementId) -> Option<&AchievementDef> {
        self.by_id
            .get(id)
            .and_then(|&index| self.achievements.get(index))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.achievements.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.achievements.is_empty()
    }

    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = &AchievementDef> {
        self.achievements.iter()
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PlayerAchievements {
    unlocked: FxHashSet<AchievementId>,
    progress: FxHashMap<AchievementId, u64>,
}

impl PlayerAchievements {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn unlock(&mut self, id: AchievementId) {
        self.unlocked.insert(id.clone());
        self.progress.insert(id, u64::MAX);
    }

    #[must_use]
    pub fn is_unlocked(&self, id: &AchievementId) -> bool {
        self.unlocked.contains(id)
    }

    #[must_use]
    pub fn progress_of(&self, id: &AchievementId, registry: &AchievementRegistry) -> u64 {
        let current = self.progress.get(id).copied().unwrap_or(0);
        let Some(def) = registry.get(id) else {
            return current;
        };
        current.min(def.criteria.target)
    }

    #[must_use]
    pub fn unlocked_ids(&self) -> impl Iterator<Item = &AchievementId> {
        self.unlocked.iter()
    }

    #[must_use]
    pub fn progress_entries(&self) -> impl Iterator<Item = (&AchievementId, &u64)> {
        self.progress.iter()
    }

    #[must_use]
    pub fn snapshot(&self) -> (Vec<AchievementId>, Vec<(AchievementId, u64)>) {
        (
            self.unlocked.iter().cloned().collect(),
            self.progress
                .iter()
                .map(|(id, progress)| (id.clone(), *progress))
                .collect(),
        )
    }

    #[must_use]
    pub fn from_snapshot(
        unlocked: Vec<AchievementId>,
        progress: Vec<(AchievementId, u64)>,
    ) -> Self {
        Self {
            unlocked: unlocked.into_iter().collect(),
            progress: progress.into_iter().collect(),
        }
    }

    pub fn apply_event(
        &mut self,
        event: &str,
        amount: u64,
        registry: &AchievementRegistry,
    ) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        for achievement in registry
            .iter()
            .filter(|achievement| achievement.criteria.event == event)
        {
            if self.is_unlocked(&achievement.id) {
                continue;
            }
            let next = self
                .progress_of(&achievement.id, registry)
                .saturating_add(amount);
            let clamped = next.min(achievement.criteria.target);
            self.progress.insert(achievement.id.clone(), clamped);
            if clamped >= achievement.criteria.target {
                self.unlocked.insert(achievement.id.clone());
                unlocked.push(achievement.id.clone());
            }
        }
        unlocked
    }
}

#[cfg(test)]
mod tests {
    use super::{AchievementId, AchievementRegistry, PlayerAchievements};

    #[test]
    fn achievements_asset_loads() {
        let registry = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/achievements.toml"
        )))
        .expect("parse achievements.toml");
        assert_eq!(registry.len(), 30);
        assert_eq!(
            registry
                .get(&AchievementId::new("lumberjack"))
                .expect("lumberjack achievement")
                .criteria
                .event,
            "gather_wood"
        );
    }

    #[test]
    fn player_progress_unlocks_matching_event_targets() {
        let registry = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/achievements.toml"
        )))
        .expect("parse achievements.toml");
        let mut progress = PlayerAchievements::new();
        let unlocked = progress.apply_event("gather_wood", 1, &registry);
        assert_eq!(unlocked, vec![AchievementId::new("lumberjack")]);
        assert!(progress.is_unlocked(&AchievementId::new("lumberjack")));
        assert_eq!(
            progress.progress_of(&AchievementId::new("build_shelter"), &registry),
            0
        );
        assert_eq!(
            progress.progress_of(&AchievementId::new("interstellar_traveler"), &registry),
            0
        );
    }

    #[test]
    fn cumulative_progress_clamps_to_target() {
        let registry = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/achievements.toml"
        )))
        .expect("parse achievements.toml");
        let mut progress = PlayerAchievements::new();
        assert!(
            progress
                .apply_event("visit_planet", 3, &registry)
                .is_empty()
        );
        let unlocked = progress.apply_event("visit_planet", 2, &registry);
        assert_eq!(unlocked, vec![AchievementId::new("interstellar_traveler")]);
        assert_eq!(
            progress.progress_of(&AchievementId::new("interstellar_traveler"), &registry),
            5
        );
    }
}
