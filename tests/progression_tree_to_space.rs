//! Full-chain deterministic progression integration test:
//! Tree -> Mining & Falling Sand -> Hand-Crafting -> Workbench -> Smelting ->
//! Power Grid & Powered Stations -> Voxel Rocket Assembly & 6-DoF Piloting ->
//! Atmospheric Escape (`liftoff`) -> Interplanetary Transit -> Second Planet (`one_small_step`).

use cosmos::game_mode::GameMode;
use cosmos::ingame::{InGameSession, InteractionProbeResult, InteractionTarget};
use cosmos::player::{GravityContext, MoveIntent, PlayerBody};
use cosmos::ship_render::ShipRenderBridge;
use cosmos::streaming::ChunkStreamer;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::AchievementId;
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::{HOTBAR_SIZE, ItemId};
use cosmos_core::recipe::{HAND_CRAFT_MACHINE_MATERIAL, RecipeId};
use cosmos_core::voxel::Voxel;
use cosmos_engine::player_sim::MineOutcome;
use cosmos_physics::{FlightControlInput, InputFocus};
use cosmos_planet::{GameWorld, SpawnArea};
use cosmos_render::DynamicBodyScene;
use glam::DVec3;

fn new_survival_session() -> InGameSession {
    let planets = compiled_assets::planets();
    let active_planet = planets.get_by_name("start").expect("start planet").clone();
    let mut world = GameWorld::new(
        planets,
        compiled_assets::biomes(),
        compiled_assets::vegetation(),
        compiled_assets::pois(),
        compiled_assets::creatures(),
        compiled_assets::behaviors(),
    );
    world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
    InGameSession::new(
        world,
        active_planet,
        GameMode::Survival,
        compiled_assets::items(),
        compiled_assets::materials(),
        compiled_assets::machines(),
        compiled_assets::recipes(),
        compiled_assets::achievements(),
    )
}

fn offset(pos: WorldPos, dx: i64, dy: i64, dz: i64) -> WorldPos {
    WorldPos {
        x: pos.x + dx,
        y: pos.y + dy,
        z: pos.z + dz,
    }
}

fn probe_at(session: &mut InGameSession, hit: WorldPos) {
    let mat = session.world_mut().get_voxel_lazy(hit).material;
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit,
            place: offset(hit, 0, 1, 0),
            face: Direction::PosY,
            material: mat,
        }),
    });
}

fn recipe_id(session: &InGameSession, name: &str) -> RecipeId {
    session
        .recipes()
        .get_by_name(name)
        .unwrap_or_else(|| panic!("missing recipe {name}"))
        .0
}

fn item_id(session: &InGameSession, name: &str) -> ItemId {
    session
        .items()
        .get_by_name(name)
        .unwrap_or_else(|| panic!("missing item {name}"))
        .0
}

fn select_item_on_hotbar(session: &mut InGameSession, name: &str) {
    let target_item = item_id(session, name);
    let slot_idx = session
        .inventory()
        .slots()
        .iter()
        .position(|slot| slot.stack.is_some_and(|st| st.item == target_item))
        .unwrap_or_else(|| panic!("item {name} not present in inventory"));
    if slot_idx < HOTBAR_SIZE {
        session.select_slot(slot_idx);
        return;
    }
    // Swap item into hotbar slot 0 using standard inventory click flow.
    session.inventory_click_slot(slot_idx);
    session.inventory_click_slot(0);
    session.inventory_click_slot(slot_idx);
    session.inventory_close_cleanup();
    session.select_slot(0);
    assert_eq!(session.selected_item_name(), name);
}

fn select_empty_or_hand(session: &mut InGameSession) {
    // Ensure slot 0 is a non-tool item (bare hand mining tier = 0).
    if let Some(idx) = (0..HOTBAR_SIZE).find(|&i| {
        session
            .inventory()
            .slots()
            .get(i)
            .and_then(|s| s.stack)
            .is_none_or(|st| {
                !matches!(
                    session.items()[st.item].kind,
                    cosmos_core::item::ItemKind::Tool { .. }
                )
            })
    }) {
        session.select_slot(idx);
    }
}

fn achievement_unlocked(session: &InGameSession, id: &str) -> bool {
    session
        .progress()
        .is_unlocked(&AchievementId::new(id.to_owned()))
}

fn place_solid_voxel(session: &mut InGameSession, pos: WorldPos, material_name: &str) {
    let mat = session
        .materials()
        .id_of(material_name)
        .unwrap_or_else(|| panic!("missing material {material_name}"));
    let item_name = session
        .items()
        .item_for_material(mat)
        .and_then(|id| session.items().name_of(id))
        .unwrap_or_else(|| panic!("missing block item for material {material_name}"))
        .to_owned();
    let _ = session.world_mut().set_voxel_lazy(pos, Voxel::VACUUM);
    let support = offset(pos, 0, -1, 0);
    if session.world_mut().get_voxel_lazy(support).material == 0 {
        let stone = session.materials().id_of("stone").expect("stone");
        let _ = session
            .world_mut()
            .set_voxel_lazy(support, Voxel::solid(stone));
    }
    if session.inventory().count_material(session.items(), mat) == 0 {
        session
            .give_item_by_name(&item_name, 1)
            .expect("give block item");
    }
    select_item_on_hotbar(session, &item_name);
    let support_mat = session.world_mut().get_voxel_lazy(support).material;
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: support,
            place: pos,
            face: Direction::PosY,
            material: support_mat,
        }),
    });
    assert!(
        session.place_selected(),
        "failed to place {material_name} at {pos:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn full_progression_tree_to_space_and_second_planet() {
    let mut session = new_survival_session();
    let origin = session.player_position();

    // -------------------------------------------------------------------------
    // Stage 1: Starter hotbar deduplication, consumable eating, MiningSession,
    //          tool-tier gating, and smooth continuous falling sand.
    // -------------------------------------------------------------------------
    let water_item = item_id(&session, "water_block");
    let hotbar_water_slots = (0..HOTBAR_SIZE)
        .filter(|&i| {
            session
                .inventory()
                .slots()
                .get(i)
                .and_then(|s| s.stack)
                .is_some_and(|st| st.item == water_item)
        })
        .count();
    assert_eq!(
        hotbar_water_slots, 1,
        "starter hotbar must not contain duplicate water stacks"
    );

    // Eat starter `berry_ration` via right-click (`interact_target` into air).
    let berry_id = item_id(&session, "berry_ration");
    let berries_before = session.inventory().count_item(berry_id);
    assert!(
        berries_before > 0,
        "starter hotbar should carry berry_ration"
    );
    select_item_on_hotbar(&mut session, "berry_ration");
    session.apply_probe(InteractionProbeResult { hit: None });
    assert!(
        session.interact_target(),
        "right-clicking berry_ration must consume it"
    );
    assert_eq!(session.inventory().count_item(berry_id), berries_before - 1);

    // Chop wood via `MiningSession` (bare hand) -> unlocks `lumberjack`.
    let wood_mat = session.materials().id_of("wood").expect("wood");
    let wood_pos = offset(origin, 1, 1, 0);
    let _ = session
        .world_mut()
        .set_voxel_lazy(wood_pos, Voxel::solid(wood_mat));
    select_empty_or_hand(&mut session);
    probe_at(&mut session, wood_pos);
    let first_step = session.step_mining_target(0.25);
    assert!(
        matches!(first_step, MineOutcome::InProgress { .. }),
        "bare-hand wood mining should progress over time, got {first_step:?}"
    );
    let mut harvested_wood = false;
    for _ in 0..40 {
        if matches!(
            session.step_mining_target(0.25),
            MineOutcome::Harvested { material, .. } if material == wood_mat
        ) {
            harvested_wood = true;
            break;
        }
    }
    assert!(
        harvested_wood,
        "wood block must finish harvesting via MiningSession"
    );
    assert!(
        achievement_unlocked(&session, "lumberjack"),
        "chopping wood must unlock lumberjack"
    );

    // Tool-tier gating: bare hands cannot harvest steel (hardness 6.5), stone pickaxe can.
    let steel_mat = session.materials().id_of("steel").expect("steel");
    let steel_pos = offset(origin, 1, 1, 1);
    let _ = session
        .world_mut()
        .set_voxel_lazy(steel_pos, Voxel::solid(steel_mat));
    select_empty_or_hand(&mut session);
    probe_at(&mut session, steel_pos);
    assert!(
        matches!(
            session.step_mining_target(0.5),
            MineOutcome::InsufficientTier { .. }
        ),
        "bare hands must be rejected on steel (hardness 6.5)"
    );
    select_item_on_hotbar(&mut session, "stone_pickaxe");
    let mut harvested_steel = false;
    for _ in 0..40 {
        if matches!(
            session.step_mining_target(0.25),
            MineOutcome::Harvested { material, .. } if material == steel_mat
        ) {
            harvested_steel = true;
            break;
        }
    }
    assert!(
        harvested_steel,
        "stone pickaxe (tier 1) must harvest steel via MiningSession"
    );

    // Smooth falling sand: undermine a 3-block sand column and step at 60 FPS.
    let stone_mat = session.materials().id_of("stone").expect("stone");
    let sand_mat = session.materials().id_of("sand").expect("sand");
    let col_x = origin.x - 1;
    let col_z = origin.z;
    let floor_y = origin.y - 1;
    let _ = session.world_mut().set_voxel_lazy(
        WorldPos {
            x: col_x,
            y: floor_y,
            z: col_z,
        },
        Voxel::solid(stone_mat),
    );
    let support_pos = WorldPos {
        x: col_x,
        y: floor_y + 1,
        z: col_z,
    };
    let _ = session
        .world_mut()
        .set_voxel_lazy(support_pos, Voxel::solid(stone_mat));
    for dy in 2..=4 {
        let _ = session.world_mut().set_voxel_lazy(
            WorldPos {
                x: col_x,
                y: floor_y + dy,
                z: col_z,
            },
            Voxel::solid(sand_mat),
        );
    }
    // The sand covers the top of the support. Aim at the exposed side.
    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: support_pos,
            place: origin,
            face: Direction::PosX,
            material: stone_mat,
        }),
    });
    assert!(session.break_target(), "break supporting stone under sand");
    assert_eq!(
        session.falling_blocks().len(),
        3,
        "all 3 sand blocks above removed support must detach into smooth falling bodies"
    );
    session.tick_world();
    assert_eq!(session.falling_blocks().len(), 3);
    for body in session.falling_blocks() {
        assert!(body.pose.position_m[1] < body.pose.previous_position_m[1]);
    }
    for _ in 0..40 {
        session.tick_world();
        if session.falling_blocks().is_empty() {
            break;
        }
    }
    assert!(
        session.falling_blocks().is_empty(),
        "all 3 sand blocks must settle"
    );
    for dy in 1..=3 {
        assert_eq!(
            session
                .world()
                .voxels()
                .get_voxel(WorldPos {
                    x: col_x,
                    y: floor_y + dy,
                    z: col_z,
                })
                .material,
            sand_mat
        );
    }

    // -------------------------------------------------------------------------
    // Stage 2: Hand-crafting, Workbench, Campfire, Bed & Furnace Smelting.
    // -------------------------------------------------------------------------
    let hand_entries = session.crafting_recipe_snapshots(HAND_CRAFT_MACHINE_MATERIAL);
    assert!(
        hand_entries.iter().any(|e| e.name == "craft_workbench"),
        "hand-crafting must expose craft_workbench"
    );
    assert!(
        hand_entries.iter().any(|e| e.name == "craft_stone_pickaxe"),
        "hand-crafting must expose craft_stone_pickaxe"
    );

    let r_workbench = recipe_id(&session, "craft_workbench");
    let r_stone_pick = recipe_id(&session, "craft_stone_pickaxe");
    let r_campfire = recipe_id(&session, "craft_campfire");
    let r_furnace = recipe_id(&session, "craft_furnace");
    assert!(session.craft_recipe(r_workbench));
    assert!(session.craft_recipe(r_stone_pick));
    assert!(
        achievement_unlocked(&session, "stonemason"),
        "crafting stone_pickaxe must unlock stonemason"
    );
    assert!(session.craft_recipe(r_campfire));
    assert!(session.craft_recipe(r_furnace));

    // Place campfire -> lights up (900 K) and unlocks `fire_starter`.
    let campfire_pos = offset(origin, 2, 0, 0);
    place_solid_voxel(&mut session, campfire_pos, "campfire");
    assert!(
        achievement_unlocked(&session, "fire_starter"),
        "lighting campfire must unlock fire_starter"
    );
    assert!(
        session
            .world()
            .voxels()
            .get_voxel(campfire_pos)
            .temperature_kelvin()
            >= 850.0
    );

    // Place and use bed -> sets respawn point.
    let bed_pos = offset(origin, 2, 0, 1);
    place_solid_voxel(&mut session, bed_pos, "bed_block");
    probe_at(&mut session, bed_pos);
    assert!(session.interact_target());
    assert_eq!(session.bed_respawn_point(), Some(offset(bed_pos, 0, 1, 0)));

    // Place furnace -> right-click opens machine panel (NOT script editor), smelt iron, copper, glass, steel.
    let furnace_pos = offset(origin, 1, 0, 2);
    place_solid_voxel(&mut session, furnace_pos, "furnace");
    probe_at(&mut session, furnace_pos);
    assert!(session.interact_target());
    assert!(session.machine_panel().is_some());
    assert!(session.script_editor().is_none());

    // Give raw ores, sand, and coal fuel for smelting verification.
    session.give_item_by_name("iron_ore_block", 4).unwrap();
    session.give_item_by_name("copper_ore_block", 4).unwrap();
    session.give_item_by_name("sand_block", 4).unwrap();
    session.give_item_by_name("coal_chunk", 8).unwrap();

    // Heat furnace to > 1200 K using coal_chunk fuel.
    select_item_on_hotbar(&mut session, "coal_chunk");
    assert!(session.insert_selected_into_machine_panel());
    assert!(session.insert_selected_into_machine_panel());

    // Smelt iron ingot -> unlocks `alchemist`.
    let r_iron_ingot = recipe_id(&session, "iron_ingot");
    assert!(session.set_machine_panel_recipe(Some(r_iron_ingot)));
    select_item_on_hotbar(&mut session, "iron_ore_block");
    assert!(session.insert_selected_into_machine_panel());
    for _ in 0..220 {
        let _ = session.tick_world();
    }
    assert!(session.extract_from_machine_panel());
    assert!(
        achievement_unlocked(&session, "alchemist"),
        "smelting iron ingot in furnace must unlock alchemist"
    );

    // Smelt copper, glass, and steel in the same furnace.
    let r_copper = recipe_id(&session, "copper_smelt");
    assert!(session.set_machine_panel_recipe(Some(r_copper)));
    select_item_on_hotbar(&mut session, "copper_ore_block");
    assert!(session.insert_selected_into_machine_panel());
    for _ in 0..170 {
        let _ = session.tick_world();
    }
    assert!(session.extract_from_machine_panel());

    let r_glass = recipe_id(&session, "glass_smelt");
    assert!(session.set_machine_panel_recipe(Some(r_glass)));
    select_item_on_hotbar(&mut session, "sand_block");
    assert!(session.insert_selected_into_machine_panel());
    for _ in 0..150 {
        let _ = session.tick_world();
    }
    assert!(session.extract_from_machine_panel());

    let r_steel = recipe_id(&session, "steel_smelt");
    assert!(session.set_machine_panel_recipe(Some(r_steel)));
    select_item_on_hotbar(&mut session, "iron_block");
    assert!(session.insert_selected_into_machine_panel());
    // Furnace is already >= 1200 K, so inserting coal_chunk routes it into the steel_smelt input buffer!
    select_item_on_hotbar(&mut session, "coal_chunk");
    assert!(session.insert_selected_into_machine_panel());
    for _ in 0..260 {
        let _ = session.tick_world();
    }
    assert!(session.extract_from_machine_panel());
    let copper_item = item_id(&session, "copper_block");
    let glass_item = item_id(&session, "glass_block");
    let steel_item = item_id(&session, "steel_block");
    assert!(session.inventory().count_item(copper_item) >= 1);
    assert!(session.inventory().count_item(glass_item) >= 1);
    assert!(
        session.inventory().count_item(steel_item) >= 1,
        "furnace must smelt steel_block from iron + coal_chunk once >= 1200 K"
    );
    session.close_machine_panel();

    // Place workbench -> right-click opens crafting modal -> craft iron_pickaxe (`iron_age`),
    // steam_engine (`industrial_revolution`), generator, wire, solar_panel, assembler, space_suit.
    // Leave nearby animals and their inventory drops out of the crafting fixture.
    let animals = session.creature_render_snapshots();
    let wb_pos = [(0, 2), (0, 1), (1, -1), (-1, -1)]
        .into_iter()
        .map(|(x, z)| offset(origin, x, 0, z))
        .find(|pos| animals.iter().all(|animal| animal.position != *pos))
        .expect("unoccupied workbench site");
    place_solid_voxel(&mut session, wb_pos, "workbench");
    probe_at(&mut session, wb_pos);
    assert!(session.interact_target());
    assert!(session.crafting_station().is_some());
    assert!(session.script_editor().is_none());

    session.give_item_by_name("iron_block", 32).unwrap();
    session.give_item_by_name("copper_block", 48).unwrap();
    session.give_item_by_name("glass_block", 24).unwrap();
    session.give_item_by_name("steel_block", 48).unwrap();
    session.give_item_by_name("furnace_block", 1).unwrap();

    let r_iron_pick = recipe_id(&session, "craft_iron_pickaxe");
    assert!(session.craft_recipe(r_iron_pick));
    assert!(
        achievement_unlocked(&session, "iron_age"),
        "crafting iron_pickaxe must unlock iron_age"
    );
    let r_steam = recipe_id(&session, "craft_steam_engine");
    assert!(session.craft_recipe(r_steam));
    assert!(
        achievement_unlocked(&session, "industrial_revolution"),
        "crafting steam_engine must unlock industrial_revolution"
    );
    let r_gen = recipe_id(&session, "craft_generator");
    let r_wire = recipe_id(&session, "craft_wire_block");
    let r_solar = recipe_id(&session, "craft_solar_panel");
    let r_chip = recipe_id(&session, "craft_stone_logic_chip");
    let r_assembler = recipe_id(&session, "craft_assembler");
    let r_space_suit = recipe_id(&session, "craft_space_suit");
    assert!(session.craft_recipe(r_gen));
    assert!(session.craft_recipe(r_wire));
    assert!(session.craft_recipe(r_solar));
    assert!(session.craft_recipe(r_chip));
    assert!(session.craft_recipe(r_assembler));
    assert!(session.craft_recipe(r_space_suit));
    session.close_crafting_station();

    // -------------------------------------------------------------------------
    // Stage 3: Power Grid Wiring & Powered Stations (`assembler`, `printer_3d`).
    // -------------------------------------------------------------------------
    // Move to a clear strip for the electrical power grid.
    let grid_origin = offset(origin, -2, 0, 2);
    session.teleport_player_to(offset(grid_origin, 0, 0, -2));
    let assembler_pos = offset(grid_origin, 1, 0, 0);
    place_solid_voxel(&mut session, assembler_pos, "assembler");
    let _ = session.tick_world();

    // Unpowered assembler cannot craft yet!
    probe_at(&mut session, assembler_pos);
    assert!(session.interact_target());
    assert!(session.crafting_station().is_some());
    let r_hull = recipe_id(&session, "assemble_hull_block");
    assert!(
        !session.craft_recipe(r_hull),
        "unpowered assembler must refuse crafting until grid satisfaction > 0"
    );
    session.close_crafting_station();

    // Wire generator -> wire_block -> assembler (and solar_panel mounted atop wire with open sky).
    let wire_pos = offset(grid_origin, 0, 0, 0);
    let gen_pos = offset(grid_origin, -1, 0, 0);
    let solar_pos = offset(grid_origin, 0, 1, 0);
    place_solid_voxel(&mut session, wire_pos, "wire_block");
    place_solid_voxel(&mut session, gen_pos, "generator");
    place_solid_voxel(&mut session, solar_pos, "solar_panel");

    // Open generator panel via right-click and fuel it with coal_chunk.
    probe_at(&mut session, gen_pos);
    assert!(session.interact_target());
    assert!(session.machine_panel().is_some());
    assert!(session.script_editor().is_none());
    let coal_id = item_id(&session, "coal_chunk");
    assert!(session.fuel_generator_at(gen_pos, coal_id, 2));
    session.close_machine_panel();

    let _ = session.tick_world();
    let grid_snap = session.power_grid_snapshot();
    assert!(
        grid_snap.summary.total_supply_watts >= 400.0,
        "fueled generator + daylight solar panel must supply >= 400 W, got {}",
        grid_snap.summary.total_supply_watts
    );
    assert!(
        session.power_satisfaction_at(assembler_pos) >= 0.99,
        "wired assembler must have full power satisfaction, got {}",
        session.power_satisfaction_at(assembler_pos)
    );

    // Powered assembler now crafts ship components and unlocks `automation_pioneer`!
    probe_at(&mut session, assembler_pos);
    assert!(session.interact_target());
    let r_si_chip = recipe_id(&session, "assemble_silicon_control_chip");
    let r_wing = recipe_id(&session, "assemble_wing_block");
    let r_tank = recipe_id(&session, "assemble_fuel_tank");
    assert!(session.craft_recipe(r_si_chip));
    assert!(session.craft_recipe(r_si_chip));
    assert!(session.craft_recipe(r_si_chip));
    assert!(session.craft_recipe(r_hull));
    assert!(session.craft_recipe(r_wing));
    assert!(session.craft_recipe(r_tank));
    assert!(
        achievement_unlocked(&session, "automation_pioneer"),
        "crafting on powered assembler must unlock automation_pioneer"
    );
    session.close_crafting_station();

    // Craft 3D printer at workbench, place adjacent to wire, print thruster & control seat.
    session.teleport_player_to(origin);
    assert_eq!(
        session.world_mut().get_voxel_lazy(wb_pos).material,
        session.materials().id_of("workbench").unwrap(),
        "workbench must survive machinery ticks at {wb_pos:?}"
    );
    probe_at(&mut session, wb_pos);
    assert!(session.interact_target());
    let r_printer = recipe_id(&session, "craft_printer_3d");
    assert!(session.craft_recipe(r_printer));
    session.close_crafting_station();

    session.teleport_player_to(offset(grid_origin, 0, 0, -2));
    let printer_pos = offset(grid_origin, 0, 0, -1);
    place_solid_voxel(&mut session, printer_pos, "printer_3d");
    let _ = session.tick_world();
    assert!(session.power_satisfaction_at(printer_pos) > 0.0);

    probe_at(&mut session, printer_pos);
    assert!(session.interact_target());
    let r_thruster = recipe_id(&session, "print_thruster_block");
    let r_seat = recipe_id(&session, "print_control_seat");
    assert!(session.craft_recipe(r_thruster));
    assert!(session.craft_recipe(r_seat));
    session.close_crafting_station();

    // -------------------------------------------------------------------------
    // Stage 4: Build Voxel Rocket, Assemble & Board, Render via ShipRenderBridge.
    // -------------------------------------------------------------------------
    let pad = offset(origin, 0, 1, -2);
    // Clear a small launch volume above pad.
    for dy in 0..=6 {
        for dx in -2..=2 {
            for dz in -2..=2 {
                let _ = session
                    .world_mut()
                    .set_voxel_lazy(offset(pad, dx, dy, dz), Voxel::VACUUM);
            }
        }
    }
    let thruster_mat = session
        .materials()
        .id_of("thruster_block")
        .expect("thruster");
    let tank_mat = session.materials().id_of("fuel_tank").expect("fuel_tank");
    let hull_mat = session.materials().id_of("hull_block").expect("hull_block");
    let wing_mat = session.materials().id_of("wing_block").expect("wing_block");
    let seat_mat = session
        .materials()
        .id_of("control_seat")
        .expect("control_seat");

    let thruster_pos = offset(pad, 0, 1, 0);
    let tank_pos = offset(pad, 0, 2, 0);
    let hull_pos = offset(pad, 0, 3, 0);
    let port_wing_pos = offset(pad, -1, 2, 0);
    let starboard_wing_pos = offset(pad, 1, 2, 0);
    let seat_pos = offset(pad, 0, 4, 0);

    for (pos, mat) in [
        (thruster_pos, thruster_mat),
        (tank_pos, tank_mat),
        (hull_pos, hull_mat),
        (port_wing_pos, wing_mat),
        (starboard_wing_pos, wing_mat),
        (seat_pos, seat_mat),
    ] {
        let _ = session.world_mut().set_voxel_lazy(pos, Voxel::solid(mat));
    }

    // Move within reach of seat and right-click it to assemble & board!
    session.teleport_player_to(offset(pad, 1, 3, 0));
    probe_at(&mut session, seat_pos);
    assert!(
        session.interact_target(),
        "right-clicking control_seat must assemble rocket and board pilot"
    );
    assert_eq!(session.input_focus(), InputFocus::FlightControl);
    assert_eq!(session.ships().len(), 1);
    assert_eq!(
        session.world().voxels().get_voxel(seat_pos).material,
        0,
        "assembled rocket voxels must detach from static VoxelWorld"
    );

    // Sync ship into ShipRenderBridge (first pass rebuilds S64, flight pass is transform-only).
    let mut ship_bridge = ShipRenderBridge::new();
    let mut dyn_scene = DynamicBodyScene::default();
    let stats1 = ship_bridge.sync_ships_to_sink(&mut dyn_scene, &session.live_ship_bodies());
    assert_eq!(stats1.active_ships, 1);
    assert_eq!(stats1.s64_rebuilds, 1);

    let pilot_hud = session
        .pilot_hud_bundle()
        .expect("pilot HUD bundle must be available while seated");
    assert!(pilot_hud.view_model.visible);
    assert_eq!(pilot_hud.planet_name, "start");
    assert!(pilot_hud.view_model.telemetry.fuel_percent > 90.0);

    // -------------------------------------------------------------------------
    // Stage 5: Liftoff past Terra atmosphere, High-Altitude Planet Impostors,
    //          Space EVA check, Transit & Landing on Second Planet (`desert`).
    // -------------------------------------------------------------------------
    let full_burn = FlightControlInput {
        throttle_override: Some(1.0),
        boost: true,
        ..FlightControlInput::default()
    };
    let mut left_atmo = false;
    for step in 0..1600 {
        let _attachment = session
            .step_active_ships(&full_burn, 0.05)
            .expect("seated pilot attachment");
        if step == 1 {
            let stats2 =
                ship_bridge.sync_ships_to_sink(&mut dyn_scene, &session.live_ship_bodies());
            assert_eq!(
                stats2.s64_rebuilds, 0,
                "flight frames must update transforms with zero S64 rebuilds"
            );
            assert_eq!(stats2.transform_only_updates, 1);
        }
        if achievement_unlocked(&session, "liftoff") {
            left_atmo = true;
            break;
        }
    }
    assert!(
        left_atmo,
        "rocket under full thrust must escape Terra's 8000 m atmosphere and unlock liftoff"
    );

    // Verify high-altitude solar-system impostors include Terra below + distant planets.
    let streamer = ChunkStreamer::new_solar_system(
        session.all_planets(),
        session.world().biomes().clone(),
        session.world().vegetation().clone(),
        session.world().pois().clone(),
        SpawnArea::new(1, 1),
    );
    let ship_world_pos = session.ships()[0].body.world_center_of_mass();
    let impostors = streamer.distant_planet_impostors(ship_world_pos);
    assert!(
        impostors.iter().any(|p| p.name == "start"),
        "at space altitude, Terra below must emit a planet impostor"
    );
    assert!(
        impostors.iter().any(|p| p.name == "desert"),
        "distant planet desert must be visible as an impostor"
    );

    // Verify PlayerBody radial gravity & automatic 6-DoF space EVA above atmosphere.
    let planets = session.all_planets();
    let eva_gravity = GravityContext::from_planets(&planets, ship_world_pos);
    assert!(eva_gravity.is_microgravity(ship_world_pos));
    #[allow(clippy::cast_possible_truncation)]
    let mut eva_body = PlayerBody::spawn_at(WorldPos {
        x: ship_world_pos.x as i64,
        y: ship_world_pos.y as i64,
        z: ship_world_pos.z as i64,
    });
    eva_body.step_with_gravity_and_pitch(
        session.world().voxels(),
        session.materials(),
        MoveIntent {
            forward: 1.0,
            ..MoveIntent::default()
        },
        0.5,
        &eva_gravity,
        0.05,
    );
    assert!(
        eva_body.is_eva_mode(),
        "player body above atmosphere must engage 6-DoF EVA"
    );

    // Transit through deep space toward `desert` (center = (60_000, 0, 0), radius = 4300)
    // and touch down on its surface -> unlocks `one_small_step`.
    let desert = session
        .planets()
        .get_by_name("desert")
        .expect("desert planet")
        .clone();
    #[allow(clippy::cast_precision_loss)]
    let desert_surface_pos = DVec3::new(
        desert.center.x as f64,
        desert.center.y as f64 + desert.radius as f64 + 35.0,
        desert.center.z as f64,
    );
    {
        let ship = &mut session.ships_mut()[0];
        ship.body.set_world_center_of_mass(desert_surface_pos);
        ship.body.velocity = DVec3::ZERO;
        ship.body.angular_velocity = DVec3::ZERO;
    }
    let coast = FlightControlInput {
        throttle_override: Some(0.0),
        ..FlightControlInput::default()
    };
    let _ = session.step_active_ships(&coast, 0.05);
    assert_eq!(session.active_planet().name, "desert");
    assert!(
        achievement_unlocked(&session, "one_small_step"),
        "landing on desert planet must unlock one_small_step"
    );

    // Unboard ship and verify re-boarding works cleanly.
    let exited = session.unboard_ship(false);
    assert!(exited.is_some());
    assert_eq!(session.input_focus(), InputFocus::PlayerMovement);
    assert!(
        session.board_nearest_ship(6.0),
        "player standing beside unboarded ship must be able to re-board"
    );
    assert_eq!(session.input_focus(), InputFocus::FlightControl);
}

#[test]
fn machine_routing_strictly_isolates_processor_from_all_other_machines() {
    let mut session = new_survival_session();
    let origin = session.player_position();
    let test_pos = offset(origin, 1, 1, 0);

    // ONLY `processor_block` (11) opens the script editor.
    let proc_mat = session
        .materials()
        .id_of("processor_block")
        .expect("processor_block");
    let _ = session
        .world_mut()
        .set_voxel_lazy(test_pos, Voxel::solid(proc_mat));
    select_empty_or_hand(&mut session);
    probe_at(&mut session, test_pos);
    assert!(session.interact_target());
    assert!(session.script_editor().is_some());
    assert!(session.machine_panel().is_none());
    assert!(session.crafting_station().is_none());
    session.close_script_editor();

    // Crafting stations open `crafting_station` ONLY.
    for station_name in ["workbench", "assembler", "printer_3d"] {
        let mat = session
            .materials()
            .id_of(station_name)
            .unwrap_or_else(|| panic!("missing {station_name}"));
        let _ = session
            .world_mut()
            .set_voxel_lazy(test_pos, Voxel::solid(mat));
        probe_at(&mut session, test_pos);
        assert!(
            session.interact_target(),
            "right-clicking {station_name} must succeed"
        );
        assert!(
            session.crafting_station().is_some(),
            "{station_name} must open crafting modal"
        );
        assert!(
            session.script_editor().is_none(),
            "{station_name} must never open script editor"
        );
        session.close_crafting_station();
    }

    // All processing machines + power generators open `machine_panel` ONLY.
    for machine_name in [
        "furnace",
        "pump",
        "stone_mill",
        "casting_table",
        "steam_engine",
        "crusher",
        "press",
        "generator",
        "solar_panel",
        "chemical_reactor",
    ] {
        let mat = session
            .materials()
            .id_of(machine_name)
            .unwrap_or_else(|| panic!("missing {machine_name}"));
        let _ = session
            .world_mut()
            .set_voxel_lazy(test_pos, Voxel::solid(mat));
        probe_at(&mut session, test_pos);
        assert!(
            session.interact_target(),
            "right-clicking {machine_name} must succeed"
        );
        assert!(
            session.machine_panel().is_some(),
            "{machine_name} must open machine/generator panel"
        );
        assert!(
            session.script_editor().is_none(),
            "{machine_name} must never open script editor"
        );
        let snap = session
            .machine_panel_snapshot()
            .unwrap_or_else(|| panic!("{machine_name} panel snapshot must exist"));
        assert_eq!(snap.machine_name, machine_name);
        session.close_machine_panel();
    }
}
