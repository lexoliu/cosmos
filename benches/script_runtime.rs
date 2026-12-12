use cosmos::game_mode::GameMode;
use cosmos::ingame::{InGameSession, InteractionProbeResult, InteractionTarget};
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::script::ScriptLanguage;
use cosmos_core::voxel::Voxel;
use cosmos_planet::{GameWorld, SpawnArea};
use criterion::{Criterion, criterion_group, criterion_main};

const PYTHON_BENCH_SCRIPT: &str = include_str!("../assets/scripts/benchmark_processor.py");
const WASM_BENCH_SCRIPT: &str = include_str!("../assets/scripts/benchmark_processor.wat");

fn benchmark_session() -> InGameSession {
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

fn open_processor_editor(session: &mut InGameSession) {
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
    assert!(session.interact_target(), "processor editor should open");
}

fn running_python_session() -> InGameSession {
    let mut session = benchmark_session();
    open_processor_editor(&mut session);
    session
        .script_editor_mut()
        .expect("processor editor")
        .editor_buffer = PYTHON_BENCH_SCRIPT.to_owned();
    assert!(session.save_script_editor(), "save python script");
    assert!(session.start_script_editor(), "start python script");
    let _ = session.drain_packets();
    session
}

fn running_wasm_session() -> InGameSession {
    let mut session = benchmark_session();
    open_processor_editor(&mut session);
    session.set_script_editor_language(ScriptLanguage::Wasm);
    session
        .script_editor_mut()
        .expect("processor editor")
        .editor_buffer = WASM_BENCH_SCRIPT.to_owned();
    assert!(session.save_script_editor(), "save wasm script");
    assert!(session.start_script_editor(), "start wasm script");
    let _ = session.drain_packets();
    session
}

fn bench_script_runtime(c: &mut Criterion) {
    let mut group = c.benchmark_group("script_runtime");

    let mut python = running_python_session();
    group.bench_function("python_tick", |b| {
        b.iter(|| {
            let _ = python.tick_world();
            let _ = python.drain_packets();
        });
    });

    let mut wasm = running_wasm_session();
    group.bench_function("wasm_tick", |b| {
        b.iter(|| {
            let _ = wasm.tick_world();
            let _ = wasm.drain_packets();
        });
    });

    group.finish();
}

criterion_group!(benches, bench_script_runtime);
criterion_main!(benches);
