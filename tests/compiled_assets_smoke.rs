//! Smoke tests validating compile-time expanded TOML asset registries.

use cosmos_asset_macros::cosmos_asset;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;

#[test]
fn proc_macro_expands_material_entries() {
    let registry =
        MaterialRegistry::from_static_entries(cosmos_asset!("materials", "assets/materials.toml"));
    assert_eq!(registry.id_of("air"), Some(1));
    assert_eq!(registry.id_of("stone"), Some(2));
    assert_eq!(registry.id_of("service_robot"), Some(10));
}

#[test]
fn proc_macro_expands_item_entries() {
    let registry = ItemRegistry::from_static_items(cosmos_asset!("items", "assets/items.toml"));
    assert!(registry.get_by_name("furnace_block").is_some());
    assert!(registry.get_by_name("service_robot_unit").is_some());
    let materials = compiled_assets::materials();
    let parsed = ItemRegistry::from_toml_str(include_str!("../assets/items.toml")).unwrap();
    for (id, item) in registry.iter() {
        assert_eq!(Some(item), parsed.get(id));
        for &source in item.harvest_from.iter() {
            assert!(materials.get(source).is_some());
            assert_eq!(registry.item_for_material(source), Some(id));
        }
    }
    for (variant, original) in [
        ("birch_wood", "wood"),
        ("frost_needles", "leaves"),
        ("mangrove_leaves", "leaves"),
        ("cactus", "cactus"),
    ] {
        let source = materials.id_of(variant).unwrap();
        let item = registry.item_for_material(source).unwrap();
        assert_eq!(registry.material_of(item), materials.id_of(original));
    }
}

#[test]
fn proc_macro_expands_creature_and_behavior_entries() {
    let creatures = CreatureRegistry::from_static_creatures(cosmos_asset!(
        "creatures",
        "assets/creatures.toml"
    ));
    let behaviors = BehaviorTreeRegistry::from_static_trees(cosmos_asset!(
        "behavior_trees",
        "assets/behavior_trees.toml"
    ));
    let ice_bear = creatures
        .get_by_name("ice_bear")
        .expect("compiled creatures missing ice_bear");
    assert_eq!(ice_bear.behavior, "territorial_guardian");
    assert!(behaviors.get("territorial_guardian").is_some());
}

#[test]
fn compiled_asset_bundle_covers_default_runtime_registries() {
    let materials = compiled_assets::materials();
    let items = compiled_assets::items();
    let machines = compiled_assets::machines();
    let recipes = compiled_assets::recipes();
    let achievements = compiled_assets::achievements();
    let biomes = compiled_assets::biomes();
    let planets = compiled_assets::planets();
    let authored = cosmos_planet::PlanetRegistry::from_toml_str(
        include_str!("../assets/planets.toml"),
        &materials,
    )
    .expect("load planetary cold seasons");
    for planet in planets.iter() {
        assert_eq!(
            planet.sea_ice,
            authored.get_by_name(&planet.name).unwrap().sea_ice
        );
    }
    let vegetation = compiled_assets::vegetation();
    let pois = compiled_assets::pois();
    let creatures = compiled_assets::creatures();
    let behaviors = compiled_assets::behaviors();

    let furnace_material = materials
        .id_of("furnace")
        .expect("compiled materials missing furnace");
    assert_eq!(materials.id_of("service_robot"), Some(10));

    assert!(items.get_by_name("service_robot_unit").is_some());

    let furnace = machines
        .get_by_material(furnace_material)
        .expect("compiled machines missing furnace");
    assert_eq!(furnace.name.as_ref(), "furnace");

    let recipe_id = recipes
        .first_for_machine_material(furnace_material)
        .expect("compiled recipes missing furnace recipe");
    let recipe = recipes
        .get(recipe_id)
        .expect("compiled furnace recipe id must resolve");
    assert_eq!(recipe.name.as_ref(), "iron_ingot");

    assert!(
        achievements
            .iter()
            .any(|achievement| achievement.id.as_str() == "robot_engineer"),
        "compiled achievements missing robot_engineer"
    );

    let biome = biomes
        .get_by_name("temperate_forest")
        .expect("compiled biomes missing temperate_forest");
    assert!(biome.tree_species.iter().any(|species| species == "oak"));

    for (_id, biome) in biomes.iter() {
        for id in [
            biome.surface_material,
            biome.subsurface_material,
            biome.shore_material,
            biome.seabed_material,
        ] {
            let material = materials.get(id).expect("registered terrain material");
            assert_eq!(
                material.phase_at_293k,
                cosmos_core::material::Phase::Solid,
                "biome {} has non-solid terrain material {id}",
                biome.name
            );
        }
    }

    let start = planets
        .get_by_name("start")
        .expect("compiled planets missing start");
    assert!(start.spawn_point.is_some());

    let oak = vegetation
        .get_by_name("oak")
        .expect("compiled vegetation missing oak");
    assert!(oak.biomes.iter().any(|biome| biome == "temperate_forest"));

    let ruin = pois
        .get_by_name("surface_ruin")
        .expect("compiled pois missing surface_ruin");
    assert_eq!(ruin.min_spacing, 256);

    let wolf = creatures
        .get_by_name("wolf")
        .expect("compiled creatures missing wolf");
    assert_eq!(wolf.behavior, "pack_hunter");

    assert!(
        behaviors.get("territorial_guardian").is_some(),
        "compiled behaviors missing territorial_guardian"
    );
}
