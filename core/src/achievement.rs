use bitcode::{Decode, Encode};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

/// Unique non-empty identifier for an achievement entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct AchievementId(String);

impl AchievementId {
    /// Creates a new [`AchievementId`] from a non-empty string.
    ///
    /// # Panics
    ///
    /// Panics if `id` is empty.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        assert!(!id.is_empty(), "achievement id must not be empty");
        Self(id)
    }

    /// Returns the identifier string slice.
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

/// Progress event and target count required to unlock an achievement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AchievementCriteria {
    /// Gameplay event key that increments progress.
    pub event: String,
    /// Cumulative target count needed to unlock.
    pub target: u64,
}

/// Achievement metadata, prerequisite link, and unlock criteria.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AchievementDef {
    /// Unique achievement identifier.
    pub id: AchievementId,
    /// Localization key or title for the achievement.
    pub name: String,
    /// Localization key or description text.
    pub description: String,
    /// Optional parent achievement prerequisite.
    pub parent: Option<AchievementId>,
    /// Whether the achievement remains hidden until unlocked.
    pub hidden: bool,
    /// Event and target threshold needed for unlock.
    pub criteria: AchievementCriteria,
}

/// Compile-time static representation of [`AchievementCriteria`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticAchievementCriteria {
    /// Gameplay event key that increments progress.
    pub event: &'static str,
    /// Cumulative target count needed to unlock.
    pub target: u64,
}

/// Compile-time static representation of [`AchievementDef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticAchievementDef {
    /// Unique static achievement identifier.
    pub id: &'static str,
    /// Localization key or title.
    pub name: &'static str,
    /// Localization key or description.
    pub description: &'static str,
    /// Optional parent achievement identifier.
    pub parent: Option<&'static str>,
    /// Whether the achievement remains hidden until unlocked.
    pub hidden: bool,
    /// Event and target threshold needed for unlock.
    pub criteria: StaticAchievementCriteria,
}

/// Loaded registry of achievements indexed by [`AchievementId`].
#[derive(Debug, Default, Clone)]
pub struct AchievementRegistry {
    achievements: Vec<AchievementDef>,
    by_id: FxHashMap<AchievementId, usize>,
}

impl AchievementRegistry {
    /// Builds an [`AchievementRegistry`] from compile-time static definitions.
    ///
    /// # Panics
    ///
    /// Panics if any achievement fails [`Self::new`] validation.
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

    /// Validates and indexes a list of [`AchievementDef`] entries into an [`AchievementRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if any entry has an empty name, description, or event key, zero target,
    /// duplicate ID, or references a missing parent ID.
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

    /// Parses an achievement registry from TOML text containing `[[achievement]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid achievement TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed entry fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct AchievementTable {
            achievement: Vec<AchievementDef>,
        }

        let parsed: AchievementTable = toml::from_str(input)?;
        Ok(Self::new(parsed.achievement))
    }

    /// Looks up an achievement definition by [`AchievementId`].
    #[must_use]
    pub fn get(&self, id: &AchievementId) -> Option<&AchievementDef> {
        self.by_id
            .get(id)
            .and_then(|&index| self.achievements.get(index))
    }

    /// Returns the number of registered achievements.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.achievements.len()
    }

    /// Returns `true` if no achievements are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.achievements.is_empty()
    }

    /// Iterates all registered [`AchievementDef`] entries in definition order.
    pub fn iter(&self) -> impl Iterator<Item = &AchievementDef> {
        self.achievements.iter()
    }
}

/// Per-player achievement unlock state and cumulative event counters.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PlayerAchievements {
    unlocked: FxHashSet<AchievementId>,
    progress: FxHashMap<AchievementId, u64>,
}

impl PlayerAchievements {
    /// Creates an empty [`PlayerAchievements`] tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks `id` as unlocked and saturates its stored progress.
    pub fn unlock(&mut self, id: AchievementId) {
        self.unlocked.insert(id.clone());
        self.progress.insert(id, u64::MAX);
    }

    /// Returns `true` if `id` has been unlocked.
    #[must_use]
    pub fn is_unlocked(&self, id: &AchievementId) -> bool {
        self.unlocked.contains(id)
    }

    /// Returns current progress toward `id`, clamped to the definition's target if known.
    #[must_use]
    pub fn progress_of(&self, id: &AchievementId, registry: &AchievementRegistry) -> u64 {
        let current = self.progress.get(id).copied().unwrap_or(0);
        let Some(def) = registry.get(id) else {
            return current;
        };
        current.min(def.criteria.target)
    }

    /// Iterates unlocked [`AchievementId`] entries.
    pub fn unlocked_ids(&self) -> impl Iterator<Item = &AchievementId> {
        self.unlocked.iter()
    }

    /// Iterates recorded `(AchievementId, progress)` pairs.
    pub fn progress_entries(&self) -> impl Iterator<Item = (&AchievementId, &u64)> {
        self.progress.iter()
    }

    /// Exports unlocked IDs and progress entries for persistence or networking.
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

    /// Restores [`PlayerAchievements`] from a snapshot produced by [`Self::snapshot`].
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

    /// Advances all achievements matching `event` by `amount` and returns newly unlocked IDs.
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
        assert_eq!(
            progress.apply_event("visit_planet", 3, &registry),
            Vec::new()
        );
        let unlocked = progress.apply_event("visit_planet", 2, &registry);
        assert_eq!(unlocked, vec![AchievementId::new("interstellar_traveler")]);
        assert_eq!(
            progress.progress_of(&AchievementId::new("interstellar_traveler"), &registry),
            5
        );
    }
}
