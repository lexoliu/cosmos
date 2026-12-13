//! Compile-time asset registries used by the default client, server, and tests.

use cosmos_asset_macros::cosmos_asset;
use cosmos_core::achievement::AchievementRegistry;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::crop::CropRegistry;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::reaction::ReactionRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_industry::MachineRegistry;
use cosmos_planet::{PlanetRegistry, VegetationRegistry};

#[must_use]
/// Returns the default material registry expanded from `assets/materials.toml` at compile time.
pub fn materials() -> MaterialRegistry {
    MaterialRegistry::from_static_entries(cosmos_asset!("materials", "../assets/materials.toml"))
}

#[must_use]
/// Returns the default item registry expanded from `assets/items.toml` at compile time.
pub fn items() -> ItemRegistry {
    ItemRegistry::from_static_items(cosmos_asset!("items", "../assets/items.toml"))
}

#[must_use]
/// Returns the default machine registry expanded from `assets/machines.toml` at compile time.
pub fn machines() -> MachineRegistry {
    MachineRegistry::from_static_machines(cosmos_asset!("machines", "../assets/machines.toml"))
}

#[must_use]
/// Returns the default recipe registry expanded from `assets/recipes.toml` at compile time.
pub fn recipes() -> RecipeRegistry {
    RecipeRegistry::from_static_recipes(cosmos_asset!("recipes", "../assets/recipes.toml"))
}

#[must_use]
/// Returns the default crop registry expanded from `assets/crops.toml` at compile time.
pub fn crops() -> CropRegistry {
    CropRegistry::from_static_crops(cosmos_asset!("crops", "../assets/crops.toml"))
}

#[must_use]
/// Returns the default achievement registry expanded from `assets/achievements.toml` at compile time.
pub fn achievements() -> AchievementRegistry {
    AchievementRegistry::from_static_achievements(cosmos_asset!(
        "achievements",
        "../assets/achievements.toml"
    ))
}

#[must_use]
/// Returns the default biome registry expanded from `assets/biomes.toml` at compile time.
pub fn biomes() -> BiomeRegistry {
    BiomeRegistry::from_static_biomes(cosmos_asset!("biomes", "../assets/biomes.toml"))
}

#[must_use]
/// Returns the default planet registry expanded from `assets/planets.toml` at compile time.
pub fn planets() -> PlanetRegistry {
    PlanetRegistry::from_static_planets(cosmos_asset!("planets", "../assets/planets.toml"))
}

#[must_use]
/// Returns the default vegetation registry expanded from `assets/vegetation.toml` at compile time.
pub fn vegetation() -> VegetationRegistry {
    VegetationRegistry::from_static_species(cosmos_asset!(
        "vegetation",
        "../assets/vegetation.toml"
    ))
}

#[must_use]
/// Returns the default point-of-interest registry expanded from `assets/pois.toml` at compile time.
pub fn pois() -> PoiRegistry {
    PoiRegistry::from_static_pois(cosmos_asset!("pois", "../assets/pois.toml"))
}

#[must_use]
/// Returns the default creature registry expanded from `assets/creatures.toml` at compile time.
pub fn creatures() -> CreatureRegistry {
    CreatureRegistry::from_static_creatures(cosmos_asset!("creatures", "../assets/creatures.toml"))
}

#[inline]
#[must_use]
/// Returns the default behavior tree registry expanded from `assets/behavior_trees.toml` at compile time.
pub fn behaviors() -> BehaviorTreeRegistry {
    BehaviorTreeRegistry::from_static_trees(cosmos_asset!(
        "behavior_trees",
        "../assets/behavior_trees.toml"
    ))
}

#[inline]
#[must_use]
/// Returns the default pairwise chemical reaction registry expanded from `assets/reactions.toml` at compile time.
pub fn reactions() -> ReactionRegistry {
    ReactionRegistry::from_static_reactions(cosmos_asset!("reactions", "../assets/reactions.toml"))
}

/// Compile-time flattened and sorted English localization entries (`assets/i18n/en.toml`).
pub const LOCALE_EN: &[(&str, &str)] = cosmos_asset!("locale", "../assets/i18n/en.toml");

/// Compile-time flattened and sorted Japanese localization entries (`assets/i18n/ja.toml`).
pub const LOCALE_JA: &[(&str, &str)] = cosmos_asset!("locale", "../assets/i18n/ja.toml");

/// Compile-time flattened and sorted Simplified Chinese localization entries (`assets/i18n/zh-CN.toml`).
pub const LOCALE_ZH_CN: &[(&str, &str)] = cosmos_asset!("locale", "../assets/i18n/zh-CN.toml");

/// Compile-time flattened and sorted Korean localization entries (`assets/i18n/ko.toml`).
pub const LOCALE_KO: &[(&str, &str)] = cosmos_asset!("locale", "../assets/i18n/ko.toml");
