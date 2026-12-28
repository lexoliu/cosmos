use std::collections::VecDeque;

use rustc_hash::FxHashSet;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::{HOTBAR_SIZE, Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{DEFAULT_TEMPERATURE_KELVIN, MaterialId, VACUUM_MATERIAL_ID, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::{GameWorld, PlanetDef, PlanetRegistry};

/// Minimum interior air voxel count required to recognize an enclosed shelter.
pub const MIN_SHELTER_VOLUME: usize = 27;
/// Default flood-fill search radius in metres for shelter enclosure checks.
pub const DEFAULT_SHELTER_RADIUS: i64 = 4;
/// Default stack count granted for starter terrain materials.
pub const DEFAULT_STARTER_STACK: u16 = 16;
/// Starter stack count granted for wood to build an initial shelter.
pub const SHELTER_STARTER_STACK: u16 = 64;

/// Return whether `seed` lies inside an enclosed air cavity of at least
/// `min_volume` voxels bounded within `max_radius` metres along every axis.
///
/// # Panics
///
/// Panics if `max_radius <= 0` or `min_volume == 0`.
#[must_use]
pub fn is_enclosed_air_volume(
    world: &VoxelWorld,
    seed: WorldPos,
    min_volume: usize,
    max_radius: i64,
) -> bool {
    assert!(max_radius > 0, "max_radius must be positive");
    assert!(min_volume > 0, "min_volume must be positive");
    if world.get_voxel(seed).material != 0 {
        return false;
    }

    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::from([seed]);
    visited.insert(seed);

    while let Some(pos) = queue.pop_front() {
        for direction in Direction::all() {
            let (dx, dy, dz) = direction.offset();
            let next = WorldPos {
                x: pos.x + i64::from(dx),
                y: pos.y + i64::from(dy),
                z: pos.z + i64::from(dz),
            };
            if (next.x - seed.x).abs() > max_radius
                || (next.y - seed.y).abs() > max_radius
                || (next.z - seed.z).abs() > max_radius
            {
                return false;
            }
            if world.get_voxel(next).material != 0 || !visited.insert(next) {
                continue;
            }
            queue.push_back(next);
        }
    }

    visited.len() >= min_volume
}

/// Return whether placing a solid voxel at `placed_pos` encloses an adjacent
/// shelter cavity satisfying `min_volume` and `max_radius`.
#[must_use]
pub fn placement_creates_shelter(
    world: &VoxelWorld,
    placed_pos: WorldPos,
    min_volume: usize,
    max_radius: i64,
) -> bool {
    Direction::all().into_iter().any(|direction| {
        let (dx, dy, dz) = direction.offset();
        let seed = WorldPos {
            x: placed_pos.x + i64::from(dx),
            y: placed_pos.y + i64::from(dy),
            z: placed_pos.z + i64::from(dz),
        };
        world.get_voxel(seed).material == 0
            && is_enclosed_air_volume(world, seed, min_volume, max_radius)
    })
}

/// Return the default starter quickbar slot index mapping (`0..HOTBAR_SIZE`).
#[must_use]
pub fn starter_quickbar() -> [usize; HOTBAR_SIZE] {
    std::array::from_fn(|index| index)
}

/// Build the starter player inventory populated with materials from `active_planet`
/// and baseline survival/processor tools.
///
/// # Panics
///
/// Panics if a required starter item is missing from `items` or if the starter
/// inventory overflows.
#[must_use]
pub fn starter_inventory(
    items: &ItemRegistry,
    materials: &MaterialRegistry,
    active_planet: &PlanetDef,
) -> Inventory {
    let mut inventory = Inventory::default_player();
    let wood_material = materials.id_of("wood");
    for material in [
        active_planet.surface_material,
        active_planet.subsurface_material,
        active_planet.core_material,
        materials.id_of("water").unwrap_or(0),
        active_planet.sea_material,
    ] {
        if material == 0 {
            continue;
        }
        let Some(item) = items.item_for_material(material) else {
            continue;
        };
        let leftover = inventory.insert_stack(
            items,
            ItemStack {
                item,
                count: if Some(material) == wood_material {
                    SHELTER_STARTER_STACK
                } else {
                    DEFAULT_STARTER_STACK
                },
                durability: items[item].default_durability(),
            },
        );
        assert!(leftover.is_none(), "starter inventory overflowed");
    }
    for item_name in [
        "stone_pickaxe",
        "processor_block",
        "silicon_control_chip",
        "signal_probe",
    ] {
        let (item, def) = items
            .get_by_name(item_name)
            .unwrap_or_else(|| panic!("missing starter item {item_name}"));
        let leftover = inventory.insert_stack(
            items,
            ItemStack {
                item,
                count: 1,
                durability: def.default_durability(),
            },
        );
        assert!(leftover.is_none(), "starter inventory overflowed");
    }
    inventory
}

/// Insert `stack` into `inventory`, panicking if the inventory overflows.
///
/// # Panics
///
/// Panics if `inventory` cannot absorb the entire `stack`.
pub fn insert_stack(inventory: &mut Inventory, items: &ItemRegistry, stack: ItemStack) {
    let leftover = inventory.insert_stack(items, stack);
    assert!(
        leftover.is_none(),
        "inventory overflowed while inserting stack"
    );
}

/// Extract up to `count` units of `material` from `inventory`, returning the
/// extracted count.
pub fn extract_stack(
    inventory: &mut Inventory,
    items: &ItemRegistry,
    material: MaterialId,
    count: u16,
) -> u16 {
    inventory.extract_material(items, material, count)
}

/// Map harvesting `material` to its progression event identifier, if any.
#[must_use]
pub fn gather_event_for_material(
    materials: &MaterialRegistry,
    material: MaterialId,
) -> Option<&'static str> {
    if Some(material) == materials.id_of("wood") {
        Some("gather_wood")
    } else {
        None
    }
}

/// Remove the solid voxel at `pos` via lazy generation and return its previous
/// material ID, or `None` if the voxel is already empty.
pub fn remove_voxel_for_player(world: &mut GameWorld, pos: WorldPos) -> Option<MaterialId> {
    let voxel = world.get_voxel_lazy(pos);
    if voxel.material == 0 {
        return None;
    }
    let _ = world.set_voxel_lazy(pos, Voxel::VACUUM);
    Some(voxel.material)
}

/// Remove a solid voxel or canonical liquid cell at `pos`, returning its material ID.
pub fn remove_voxel_or_liquid_for_player(
    world: &mut GameWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
) -> Option<MaterialId> {
    let voxel = world.get_voxel_lazy(pos);
    if voxel.material != 0 {
        let _ = world.set_voxel_lazy(pos, Voxel::VACUUM);
        return Some(materials.solid_form(voxel.material));
    }
    if voxel.fluid_level > 0
        && materials
            .get(voxel.fluid_type)
            .is_some_and(|def| matches!(def.phase_at_293k, Phase::Liquid))
    {
        let _ = world.set_voxel_lazy(pos, Voxel::VACUUM);
        return Some(voxel.fluid_type);
    }
    None
}

impl PlanetRegistry {
    /// Construct the same physical cell for player and processor placements.
    /// An empty cell inherits the planet's local conditions. A fluid is
    /// initially a full cubic metre, with no structural material.
    #[must_use]
    pub fn placement_voxel(
        &self,
        biomes: &cosmos_core::biome::BiomeRegistry,
        materials: &MaterialRegistry,
        pos: WorldPos,
        material: MaterialId,
        previous: Voxel,
    ) -> Option<Voxel> {
        let phase = materials.get(material)?.phase_at_293k;
        let (temperature, pressure) = if previous.is_vacuum() {
            self.local_ambient_at(biomes, pos)
                .unwrap_or((DEFAULT_TEMPERATURE_KELVIN, 0.0))
        } else {
            (previous.temperature_kelvin(), previous.pressure_pascal())
        };
        Some(match phase {
            Phase::Solid => Voxel::new(material, VACUUM_MATERIAL_ID, 0, temperature, pressure),
            Phase::Liquid | Phase::Gas | Phase::Plasma => {
                Voxel::new(VACUUM_MATERIAL_ID, material, u8::MAX, temperature, pressure)
            }
        })
    }
}

/// Place a voxel of `material` at `pos` inheriting local ambient temperature
/// and pressure, returning `true` if placement encloses a shelter.
///
/// Liquid, gas, and plasma materials are written in canonical spec 03 fluid
/// encoding (`material = 0`, `fluid_type = material`, `fluid_level = 255`) so
/// the radial fluid solver simulates them immediately.
pub fn place_voxel_for_player(
    world: &mut GameWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
    material: MaterialId,
) -> bool {
    let previous = world.get_voxel_lazy(pos);
    let Some(placed) =
        world
            .planets()
            .placement_voxel(world.biomes(), materials, pos, material, previous)
    else {
        return false;
    };
    let _ = world.set_voxel_lazy(pos, placed);
    if placed.material == VACUUM_MATERIAL_ID {
        return false;
    }
    placement_creates_shelter(
        world.voxels(),
        pos,
        MIN_SHELTER_VOLUME,
        DEFAULT_SHELTER_RADIUS,
    )
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{
        DEFAULT_SHELTER_RADIUS, MIN_SHELTER_VOLUME, is_enclosed_air_volume,
        placement_creates_shelter,
    };

    fn solid_voxel(material: u16) -> Voxel {
        Voxel::solid(material)
    }

    #[test]
    fn enclosed_air_volume_detects_small_shelter() {
        let mut world = VoxelWorld::new();
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    if x == 0 || x == 4 || y == 0 || y == 4 || z == 0 || z == 4 {
                        let _ = world.set_voxel(WorldPos { x, y, z }, solid_voxel(1));
                    }
                }
            }
        }
        assert!(is_enclosed_air_volume(
            &world,
            WorldPos { x: 2, y: 2, z: 2 },
            MIN_SHELTER_VOLUME,
            DEFAULT_SHELTER_RADIUS,
        ));
    }

    #[test]
    fn open_air_volume_is_not_shelter() {
        let mut world = VoxelWorld::new();
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    if x == 0 || x == 4 || y == 0 || z == 0 || z == 4 {
                        let _ = world.set_voxel(WorldPos { x, y, z }, solid_voxel(1));
                    }
                }
            }
        }
        assert!(!is_enclosed_air_volume(
            &world,
            WorldPos { x: 2, y: 2, z: 2 },
            MIN_SHELTER_VOLUME,
            DEFAULT_SHELTER_RADIUS,
        ));
    }

    #[test]
    fn placement_detects_newly_closed_room() {
        let mut world = VoxelWorld::new();
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    if x == 0
                        || x == 4
                        || y == 0
                        || (y == 4 && !(x == 2 && z == 2))
                        || z == 0
                        || z == 4
                    {
                        let _ = world.set_voxel(WorldPos { x, y, z }, solid_voxel(1));
                    }
                }
            }
        }
        let placed = WorldPos { x: 2, y: 4, z: 2 };
        let _ = world.set_voxel(placed, solid_voxel(1));
        assert!(placement_creates_shelter(
            &world,
            placed,
            MIN_SHELTER_VOLUME,
            DEFAULT_SHELTER_RADIUS,
        ));
    }

    #[test]
    fn place_voxel_for_player_uses_local_ambient_temperature_not_melting_point() {
        use cosmos_core::behavior::BehaviorTreeRegistry;
        use cosmos_core::biome::BiomeRegistry;
        use cosmos_core::creature::CreatureRegistry;
        use cosmos_core::material::MaterialRegistry;
        use cosmos_core::poi::PoiRegistry;

        use crate::{GameWorld, PlanetRegistry, VegetationRegistry};

        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let planets = PlanetRegistry::from_toml_str(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/planets.toml"
            )),
            &materials,
        )
        .expect("parse planets");
        let start = planets.get_by_name("start").expect("start planet").clone();
        let biomes = BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes");
        let vegetation = VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("parse vegetation");
        let pois = PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("parse pois");
        let creatures = CreatureRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/creatures.toml"
        )))
        .expect("parse creatures");
        let behaviors = BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/behavior_trees.toml"
        )))
        .expect("parse behaviors");

        let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        let spawn = start.spawn_point.expect("start spawn point");
        let target = WorldPos {
            x: spawn.x,
            y: spawn.y + 4,
            z: spawn.z,
        };
        let before = world.get_voxel_lazy(target);
        let ambient_temp_k = before.temperature_kelvin();
        let iron_id = materials.id_of("iron").expect("iron material");
        let iron_melting_k = materials[iron_id].melting_point;

        let _ = super::place_voxel_for_player(&mut world, &materials, target, iron_id);
        let after = world.get_voxel_lazy(target);
        let placed_temp_k = after.temperature_kelvin();

        assert_eq!(after.material, iron_id);
        assert!(
            (placed_temp_k - ambient_temp_k).abs() < 0.1,
            "placed voxel temp ({placed_temp_k} K) must match local ambient ({ambient_temp_k} K)"
        );
        assert!(
            placed_temp_k < iron_melting_k - 500.0,
            "placed voxel must not initialize near melting point ({iron_melting_k} K)"
        );
    }
}
