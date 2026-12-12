use cosmos::game_mode::GameMode;
use cosmos::ingame::{InGameSession, InteractionProbeResult, InteractionTarget};
use cosmos::scripting::ScriptMessageKind;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::voxel::Voxel;
use cosmos_net::ServerPacket;
use cosmos_planet::{GameWorld, SpawnArea};

fn session() -> InGameSession {
    let planets = compiled_assets::planets();
    let biomes = compiled_assets::biomes();
    let vegetation = compiled_assets::vegetation();
    let pois = compiled_assets::pois();
    let creatures = compiled_assets::creatures();
    let behaviors = compiled_assets::behaviors();
    let active_planet = planets.get_by_name("start").expect("start planet").clone();
    let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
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

#[test]
fn python_script_runs_end_to_end_through_public_session_api() {
    let mut session = session();
    let processor_material = session
        .materials()
        .id_of("processor_block")
        .expect("processor_block material");
    let processor_pos = WorldPos {
        x: session.player_position().x,
        y: session.player_position().y + 2,
        z: session.player_position().z,
    };
    let target_pos = WorldPos {
        x: processor_pos.x + 1,
        y: processor_pos.y,
        z: processor_pos.z,
    };
    let _ = session.world_mut().set_voxel_lazy(
        processor_pos,
        Voxel {
            material: processor_material,
            temperature: 293,
            ..Voxel::VACUUM
        },
    );

    session.apply_probe(InteractionProbeResult {
        hit: Some(InteractionTarget {
            hit: processor_pos,
            place: target_pos,
            face: Direction::PosX,
            material: 0,
        }),
    });
    assert!(session.interact_target());

    let editor = session
        .script_editor_mut()
        .expect("processor editor should open");
    editor.editor_buffer =
        "def tick():\n    builder.place(1, 0, 0, 4)\n    display.print('python-e2e-ok')\n"
            .to_owned();

    assert!(session.save_script_editor());
    assert!(session.start_script_editor());
    assert!(session.tick_world());

    let editor = session
        .script_editor()
        .expect("processor editor should remain open");
    assert!(
        editor.terminal.iter().any(|entry| {
            entry.kind == ScriptMessageKind::Info && entry.text == "python-e2e-ok"
        })
    );

    let packets = session.drain_packets();
    assert!(packets.iter().any(|packet| {
        matches!(
            packet,
            ServerPacket::ScriptOutput { pos, text }
                if *pos == processor_pos && text == "python-e2e-ok"
        )
    }));
    assert!(packets.iter().any(|packet| {
        matches!(
            packet,
            ServerPacket::VoxelChange(change)
                if change.pos == target_pos && change.material == 4
        )
    }));
    assert_eq!(session.world().voxels().get_voxel(target_pos).material, 4);
}
