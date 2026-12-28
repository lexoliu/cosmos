//! End-to-end tests for `cosmos-engine` covering headless dependency isolation,
//! deterministic `blake3` world checksums, radial spherical gravity, Copy-on-Write
//! bounded snapshot channels, live `Singleplayer -> Host -> Singleplayer` transitions,
//! reach validation, and off-thread RLE+`zstd` `redb` persistence.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::voxel::{AIR_MATERIAL_ID, STANDARD_ATMOSPHERE_PASCAL, Voxel};
use cosmos_engine::{
    AcousticMediumKind, AudioCue, ChannelCapacities, EngineCommand, EngineConfig, EngineError,
    EngineEvent, EngineRuntime, ServerMode, ServerModeKind, SimulationStages, TickPacing,
    decode_chunk_rle_lz4, decode_chunk_rle_zstd, encode_chunk_rle_lz4, encode_chunk_rle_zstd,
    run_persistence_worker,
};
use cosmos_net::{ClientEndpoint, PlayerId, SubscribeRegion};
use cosmos_physics::VoxelBody;
use cosmos_script::{ComputeChip, ProcessorId, ScriptLanguage, ScriptModule, ScriptSource};
use cosmos_simulate::SimKind;
use cosmos_storage::{StorageDatabase, chunk_coord_key};
use cosmos_voxel::{BlockEntity, ChunkData, l1_leaf_index, l1_root_index};
use glam::{DVec3, Vec3};
use tempfile::tempdir;

const STONE_ID: u16 = 2;
const DIRT_ID: u16 = 3;
const WATER_ID: u16 = 5;
const WOOD_ID: u16 = 6;

fn make_test_body(id: u64, position: DVec3) -> VoxelBody {
    let mut body = VoxelBody::new(id);
    body.position = position;
    let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
    chunk.set(LocalPos::new(0, 0, 0), Voxel::solid(STONE_ID));
    body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, chunk);
    body
}

#[test]
fn manifest_has_zero_render_audio_or_ui_dependencies() {
    let manifest = include_str!("../Cargo.toml");
    for forbidden in [
        "cosmos-render",
        "cosmos-audio",
        "wgpu",
        "winit",
        "egui",
        "kira",
        "cpal",
        "opus",
    ] {
        assert!(
            !manifest.contains(forbidden),
            "cosmos-engine must stay strictly headless, found forbidden dependency `{forbidden}`"
        );
    }
}

fn run_deterministic_replay(seed: u64, extra_mutation: bool) -> (cosmos_engine::WorldDigest, u64) {
    let config = EngineConfig::headless_manual(seed);
    let (handle, _consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let player = PlayerId(1);
    handle
        .send(EngineCommand::RegisterPlayer {
            player_id: player,
            name: "pilot".to_owned(),
            position: WorldPos { x: 0, y: 100, z: 0 },
        })
        .expect("register player");

    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: WorldPos { x: 2, y: 100, z: 3 },
            voxel: Voxel::solid(STONE_ID).with_temperature_kelvin(950.0),
        })
        .expect("set hot stone");
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: WorldPos {
                x: -1,
                y: 100,
                z: 3,
            },
            voxel: Voxel::solid(DIRT_ID),
        })
        .expect("set negative coord voxel");
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: WorldPos { x: 2, y: 101, z: 3 },
            voxel: Voxel::new(0, WATER_ID, 180, 300.0, 0.0),
        })
        .expect("set fluid voxel");

    let body = make_test_body(42, DVec3::new(0.0, 2_000.0, 0.0));
    handle
        .send(EngineCommand::SpawnBody {
            body: Box::new(body),
        })
        .expect("spawn body");
    handle
        .send(EngineCommand::ApplyBodyImpulse {
            body_id: 42,
            impulse: DVec3::new(150.0, 0.0, -75.0),
        })
        .expect("apply impulse");

    if extra_mutation {
        handle
            .send(EngineCommand::SetVoxel {
                actor: None,
                pos: WorldPos { x: 5, y: 100, z: 5 },
                voxel: Voxel::solid(STONE_ID),
            })
            .expect("extra voxel");
    }

    for _ in 0..25 {
        let _ = handle.step_once().expect("step tick");
    }

    let digest = handle.query_checksum().expect("query checksum");
    let tick = handle.current_tick();
    handle.shutdown().expect("shutdown engine");
    (digest, tick)
}

#[test]
fn deterministic_blake3_world_checksum_across_identical_replays() {
    let (digest_a, tick_a) = run_deterministic_replay(0x5EED_1234, false);
    let (digest_b, tick_b) = run_deterministic_replay(0x5EED_1234, false);
    let (digest_diverged, _) = run_deterministic_replay(0x5EED_1234, true);
    let (digest_other_seed, _) = run_deterministic_replay(0x5EED_9999, false);

    assert_eq!(tick_a, 25);
    assert_eq!(tick_b, 25);
    assert_eq!(
        digest_a, digest_b,
        "identical command replays must produce bitwise-identical blake3 world digests"
    );
    assert_ne!(
        digest_a.hash, digest_diverged.hash,
        "single voxel divergence must change blake3 world digest"
    );
    assert_ne!(
        digest_a.hash, digest_other_seed.hash,
        "different world seeds must produce distinct blake3 world digests"
    );
}

#[test]
fn physics_applies_radial_spherical_gravity_not_hardcoded_minus_y() {
    let config = EngineConfig::headless_manual(77);
    let (handle, _consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    // Place two bodies whose centers of mass (local COM = (+0.5, +0.5, +0.5)) sit symmetrically
    // on the +X and -X equator relative to planet center (0,0,0).
    let east_body = make_test_body(1, DVec3::new(10_000.0 - 0.5, -0.5, -0.5));
    let west_body = make_test_body(2, DVec3::new(-10_000.0 - 0.5, -0.5, -0.5));
    handle
        .send(EngineCommand::SpawnBody {
            body: Box::new(east_body),
        })
        .expect("spawn east body");
    handle
        .send(EngineCommand::SpawnBody {
            body: Box::new(west_body),
        })
        .expect("spawn west body");

    for _ in 0..10 {
        let _ = handle.step_once().expect("step tick");
    }

    let east = handle
        .query_body(1)
        .expect("query east")
        .expect("east body present");
    let west = handle
        .query_body(2)
        .expect("query west")
        .expect("west body present");

    assert!(
        east.velocity.x < -0.1,
        "east hemisphere body must accelerate radially inward (-X), got {:?}",
        east.velocity
    );
    assert!(
        west.velocity.x > 0.1,
        "west hemisphere body must accelerate radially inward (+X), got {:?}",
        west.velocity
    );
    assert!(
        (east.velocity.x + west.velocity.x).abs() < 1e-9,
        "antipodal bodies must experience symmetric radial gravity"
    );
    assert!(
        east.velocity.y.abs() < 1e-9 && west.velocity.y.abs() < 1e-9,
        "equatorial radial gravity must have zero hardcoded -Y drift"
    );

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn cow_render_snapshot_reuses_unchanged_chunks_and_sets_l1_dirty_mask() {
    let mut config = EngineConfig::headless_manual(99);
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    // Mutate chunk (0,0,0) and chunk (2,0,0) on tick 1.
    let pos_a = WorldPos { x: 5, y: 6, z: 7 };
    let pos_b = WorldPos { x: 64, y: 0, z: 0 };
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: pos_a,
            voxel: Voxel::solid(STONE_ID),
        })
        .expect("set pos_a");
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: pos_b,
            voxel: Voxel::solid(DIRT_ID),
        })
        .expect("set pos_b");

    let _ = handle.step_once().expect("step tick 1");
    let snap1 = consumers.render_rx.recv().expect("render snap 1");
    assert_eq!(snap1.tick, 1);
    assert_eq!(snap1.dirty_chunks.len(), 2);

    let (coord_a, local_a) = pos_a.to_chunk_and_local();
    let dirty_a = snap1
        .dirty_chunks
        .iter()
        .find(|entry| entry.coord == coord_a)
        .expect("chunk A dirty on tick 1");
    let expected_bit = 1_u64 << l1_leaf_index(local_a);
    assert_ne!(
        dirty_a.l1_dirty_mask[l1_root_index(local_a)] & expected_bit,
        0,
        "512-bit L1 dirty mask must mark mutated 4x4x4 leaf"
    );

    let chunk_b_arc_t1 = snap1
        .resident_chunks
        .iter()
        .find(|(c, _)| *c == ChunkCoord { x: 2, y: 0, z: 0 })
        .map(|(_, arc)| Arc::clone(arc))
        .expect("chunk B resident on tick 1");

    // Tick 2 mutates ONLY chunk A; chunk B must reuse the exact same Arc<ChunkData> pointer!
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: WorldPos { x: 8, y: 8, z: 8 },
            voxel: Voxel::solid(WOOD_ID),
        })
        .expect("set chunk A again");
    let _ = handle.step_once().expect("step tick 2");
    let snap2 = consumers.render_rx.recv().expect("render snap 2");
    assert_eq!(snap2.tick, 2);
    assert_eq!(snap2.dirty_chunks.len(), 1);
    assert_eq!(snap2.dirty_chunks[0].coord, coord_a);

    let chunk_b_arc_t2 = snap2
        .resident_chunks
        .iter()
        .find(|(c, _)| *c == ChunkCoord { x: 2, y: 0, z: 0 })
        .map(|(_, arc)| Arc::clone(arc))
        .expect("chunk B resident on tick 2");
    assert!(
        Arc::ptr_eq(&chunk_b_arc_t1, &chunk_b_arc_t2),
        "unchanged chunks must reuse CoW Arc<ChunkData> with zero cloning"
    );

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn bounded_snapshot_channels_never_block_on_slow_consumers() {
    let mut config = EngineConfig::headless_manual(123);
    config.channels = ChannelCapacities {
        commands: 32,
        render_snapshots: 2,
        audio_snapshots: 2,
        net_broadcasts: 4,
        events: 8,
        persistence_batches: 4,
    };
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    // Step 12 ticks without reading render_rx or audio_rx; game thread must never stall.
    for expected_tick in 1..=12 {
        let summary = handle.step_once().expect("step without draining consumers");
        assert_eq!(summary.tick, expected_tick);
    }

    let mut seen_ticks = Vec::new();
    while let Ok(snap) = consumers.render_rx.try_recv() {
        seen_ticks.push(snap.tick);
    }
    assert_eq!(
        seen_ticks.len(),
        2,
        "bounded channel retains at most capacity snapshots"
    );
    assert_eq!(
        *seen_ticks.last().expect("latest snapshot"),
        12,
        "latest-wins channel policy preserves freshest tick"
    );

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn audio_snapshot_classifies_vacuum_gas_and_liquid_and_forwards_cues() {
    let mut config = EngineConfig::headless_manual(555);
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let listener_pos = WorldPos { x: 4, y: 4, z: 4 };
    handle
        .send(EngineCommand::RegisterPlayer {
            player_id: PlayerId(1),
            name: "listener".to_owned(),
            position: listener_pos,
        })
        .expect("register listener");
    handle
        .send(EngineCommand::SetCameraPose {
            player_id: PlayerId(1),
            position: DVec3::new(4.5, 4.5, 4.5),
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        })
        .expect("set camera");

    // Tick 1: Vacuum at listener + emit spatial cue.
    handle
        .send(EngineCommand::EmitAudioCue {
            cue: AudioCue {
                cue_id: 7,
                sound_key: "sfx.voxel.place".to_owned(),
                position: DVec3::new(6.0, 4.5, 4.5),
                velocity: Vec3::new(1.5, 0.0, 0.0),
                gain: 0.8,
                pitch: 1.0,
            },
        })
        .expect("emit audio cue");
    let _ = handle.step_once().expect("step vacuum tick");
    let audio_vac = consumers.audio_rx.recv().expect("audio vac");
    assert_eq!(audio_vac.listener.medium, AcousticMediumKind::Vacuum);
    assert_eq!(audio_vac.listener.local_pressure_pa, 0.0);
    assert_eq!(audio_vac.sources.len(), 1);
    assert_eq!(audio_vac.sources[0].sound_key, "sfx.voxel.place");

    // Tick 2: Pressurized gas at listener.
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: listener_pos,
            voxel: Voxel::new(AIR_MATERIAL_ID, 0, 0, 293.0, STANDARD_ATMOSPHERE_PASCAL),
        })
        .expect("set pressurized air");
    let _ = handle.step_once().expect("step gas tick");
    let audio_gas = consumers.audio_rx.recv().expect("audio gas");
    assert_eq!(audio_gas.listener.medium, AcousticMediumKind::Gas);
    assert!(audio_gas.listener.local_pressure_pa > 100_000.0);

    // Tick 3: Underwater immersion at listener.
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: listener_pos,
            voxel: Voxel::new(0, WATER_ID, 255, 290.0, STANDARD_ATMOSPHERE_PASCAL),
        })
        .expect("set water");
    let _ = handle.step_once().expect("step liquid tick");
    let audio_liquid = consumers.audio_rx.recv().expect("audio liquid");
    assert_eq!(audio_liquid.listener.medium, AcousticMediumKind::Liquid);

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn client_broadcast_spatially_filters_and_emits_1hz_time_sync() {
    let mut config = EngineConfig::headless_manual(888);
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    handle
        .send(EngineCommand::SubscribeClient {
            client_id: 1,
            player_id: PlayerId(10),
            region: SubscribeRegion {
                center: ChunkCoord { x: 0, y: 0, z: 0 },
                radius: 1,
            },
        })
        .expect("subscribe client");

    // Near voxel (chunk 0,0,0) and far voxel (chunk 10,0,0).
    let near_pos = WorldPos { x: 3, y: 4, z: 5 };
    let far_pos = WorldPos { x: 320, y: 4, z: 5 };
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: near_pos,
            voxel: Voxel::solid(STONE_ID),
        })
        .expect("set near");
    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: far_pos,
            voxel: Voxel::solid(DIRT_ID),
        })
        .expect("set far");

    let _ = handle.step_once().expect("step tick 1");
    let b1 = consumers.net_rx.recv().expect("broadcast tick 1");
    assert_eq!(b1.client_id, 1);
    assert_eq!(b1.voxel_changes.len(), 1);
    assert_eq!(b1.voxel_changes[0].pos, near_pos);
    assert!(b1.time_sync.is_none());

    // Advance to tick 20 to verify 1 Hz TimeSync emission.
    let mut b20 = None;
    for _ in 2..=20 {
        let _ = handle.step_once().expect("step");
        b20 = Some(consumers.net_rx.recv().expect("broadcast"));
    }
    let b20 = b20.expect("tick 20 broadcast");
    let sync = b20.time_sync.expect("1 Hz TimeSync at tick 20");
    assert_eq!(sync.server_tick, 20);

    handle.shutdown().expect("shutdown engine");
}

fn connect_remote_quic_peer(
    rt: &tokio::runtime::Runtime,
    port: u16,
    listener: &cosmos_engine::HostListener,
) -> (ClientEndpoint, quinn::Connection) {
    let connect_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let pair = rt.block_on(async {
        let client =
            ClientEndpoint::bind_insecure(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
                .expect("bind remote QUIC client");
        let conn = client
            .endpoint
            .connect(connect_addr, "localhost")
            .expect("start QUIC connect")
            .await
            .expect("complete QUIC handshake with live Host");
        (client, conn)
    });

    let mut peer_seen = false;
    for _ in 0..40 {
        if listener.connected_peers() >= 1 {
            peer_seen = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        peer_seen,
        "live Host listener must accept incoming QUIC peers"
    );
    pair
}

fn place_host_terrain(engine: &cosmos_engine::EngineHandle) -> (PlayerId, WorldPos, WorldPos) {
    let local_player = PlayerId(1);
    engine
        .send(EngineCommand::RegisterPlayer {
            player_id: local_player,
            name: "host-local".to_owned(),
            position: WorldPos {
                x: 0,
                y: 5000,
                z: 0,
            },
        })
        .expect("register local player");
    let pre_host_pos = WorldPos {
        x: 2,
        y: 5000,
        z: 1,
    };
    let unsupported = WorldPos {
        x: 1,
        ..pre_host_pos
    };
    for (pos, material) in [
        (
            WorldPos {
                y: pre_host_pos.y - 1,
                ..pre_host_pos
            },
            STONE_ID,
        ),
        (unsupported, DIRT_ID),
        (pre_host_pos, DIRT_ID),
    ] {
        engine
            .send(EngineCommand::PlaceVoxel {
                player_id: local_player,
                pos,
                material,
            })
            .expect("place terrain in singleplayer");
    }
    let body = make_test_body(9, DVec3::new(0.0, 500.0, 0.0));
    engine
        .send(EngineCommand::SpawnBody {
            body: Box::new(body),
        })
        .expect("spawn body");

    (local_player, pre_host_pos, unsupported)
}

#[test]
fn live_singleplayer_host_singleplayer_transition_preserves_world_and_accepts_remote_quic() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("build tokio runtime");

    let mut config = EngineConfig::headless_manual(0xABCD_EF01);
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let mode = ServerMode::singleplayer(handle);
    assert_eq!(mode.kind(), ServerModeKind::Singleplayer);
    assert!(mode.is_authoritative());
    assert!(mode.host_bind_addr().is_none());

    let engine = mode.engine().expect("authoritative engine");
    let (local_player, pre_host_pos, unsupported) = place_host_terrain(engine);
    let mut airborne = None;
    for _ in 0..5 {
        let _ = engine.step_once().expect("step singleplayer");
        let snap = consumers.render_rx.recv().expect("drain render snap");
        assert_eq!(snap.falling.len(), 1);
        assert_eq!(snap.falling[0].origin, unsupported);
        airborne = Some(snap.falling[0].pose);
    }
    let airborne = airborne.unwrap();
    let pre_host_digest = engine.query_checksum().expect("pre-host digest");
    assert_eq!(pre_host_digest.tick, 5);
    assert_eq!(engine.query_voxel(pre_host_pos).expect("voxel").material, 3);

    // Invalid downgrade while already Singleplayer must preserve live mode & handle.
    let (mode, err) = mode
        .close_network()
        .expect_err("cannot close network while in Singleplayer")
        .into_parts();
    assert!(matches!(err, EngineError::InvalidModeTransition { .. }));
    assert_eq!(mode.kind(), ServerModeKind::Singleplayer);

    // Upgrade IN PLACE: Singleplayer -> Host bound to 0.0.0.0:0 (zero loopback restriction!).
    let bind_all = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0);
    let mode = mode
        .open_to_network(bind_all, rt.handle())
        .expect("upgrade Singleplayer -> Host in place");
    assert_eq!(mode.kind(), ServerModeKind::Host);

    let bound_addr = mode.host_bind_addr().expect("host bind addr");
    assert_eq!(bound_addr.ip(), IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    assert_ne!(bound_addr.port(), 0);

    let engine = mode.engine().expect("host engine");
    assert_eq!(
        pre_host_digest,
        engine.query_checksum().expect("post-upgrade digest")
    );

    let (_remote_client, remote_conn) =
        connect_remote_quic_peer(&rt, bound_addr.port(), mode.host_listener().expect("host"));

    let during_host_pos = WorldPos {
        x: 3,
        y: 5000,
        z: 1,
    };
    engine
        .send(EngineCommand::PlaceVoxel {
            player_id: local_player,
            pos: during_host_pos,
            material: WATER_ID,
        })
        .expect("place voxel while hosting");
    assert_eq!(engine.step_once().expect("step tick 6").tick, 6);
    let snap = consumers.render_rx.recv().expect("render snap");
    assert_eq!(snap.tick, 6);
    assert_eq!(snap.falling.len(), 1);
    assert_eq!(snap.falling[0].pose.id, airborne.id);
    assert_eq!(
        snap.falling[0].pose.previous_position_m,
        airborne.position_m
    );
    assert!(snap.falling[0].pose.position_m[1] < airborne.position_m[1]);

    remote_conn.close(0_u32.into(), b"done");
    let mode = mode
        .close_network()
        .expect("downgrade Host -> Singleplayer in place");
    assert_eq!(mode.kind(), ServerModeKind::Singleplayer);
    assert!(mode.host_bind_addr().is_none());

    let engine = mode.engine().expect("singleplayer engine after downgrade");
    assert_eq!(engine.current_tick(), 6);
    assert_eq!(
        engine.query_voxel(pre_host_pos).expect("pre-host").material,
        3
    );
    let water = engine.query_voxel(during_host_pos).expect("during-host");
    assert_eq!(
        (water.material, water.fluid_type, water.fluid_level),
        (0, WATER_ID, u8::MAX)
    );
    assert_eq!(engine.step_once().expect("step tick 7").tick, 7);
    let after = consumers.render_rx.recv().expect("resumed singleplayer");
    assert_eq!(
        after.falling[0].pose.previous_position_m,
        snap.falling[0].pose.position_m
    );

    mode.shutdown().expect("clean engine shutdown");
}

#[test]
fn a_full_writer_queue_still_checkpoints_the_last_terrain_and_motion_together() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("terrain.redb");
    let mut config = EngineConfig::headless_manual(27);
    config.simulation.stages = SimulationStages::PHYSICS;
    config.channels.persistence_batches = 1;
    config.persistence.database_path = Some(path.clone());
    let (handle, consumers) = EngineRuntime::spawn(config.clone()).unwrap();
    let player_id = PlayerId(1);
    let at = |y: i64| WorldPos {
        x: 1,
        y: 5000 + y,
        z: 0,
    };
    handle
        .send(EngineCommand::RegisterPlayer {
            player_id,
            name: "builder".to_owned(),
            position: at(1),
        })
        .unwrap();
    for (pos, material) in [(at(0), STONE_ID), (at(2), STONE_ID), (at(3), DIRT_ID)] {
        handle
            .send(EngineCommand::PlaceVoxel {
                player_id,
                pos,
                material,
            })
            .unwrap();
    }
    handle.send(EngineCommand::FlushPersistence).unwrap();
    assert!(handle.step_once().unwrap().persistence_flushed);
    assert!(consumers.render_rx.recv().unwrap().falling.is_empty());
    handle
        .send(EngineCommand::RemoveVoxel {
            player_id,
            pos: at(2),
        })
        .unwrap();
    handle.send(EngineCommand::FlushPersistence).unwrap();
    assert!(!handle.step_once().unwrap().persistence_flushed);
    assert_eq!(consumers.render_rx.recv().unwrap().falling.len(), 1);
    handle.shutdown().unwrap();
    let final_frame = consumers.render_rx.recv().unwrap();
    let airborne = &final_frame.falling[0];
    assert_eq!(airborne.cells[0].voxel.material, DIRT_ID);
    assert!(airborne.cells[0].placed);
    let db = StorageDatabase::open(&path).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let stats = rt
        .block_on(run_persistence_worker(consumers.persistence_rx, db))
        .unwrap();
    assert_eq!(stats.batches_committed, 2);

    let (restored, rx) = EngineRuntime::spawn(config).unwrap();
    assert_eq!(restored.current_tick(), final_frame.tick);
    assert_eq!(restored.query_voxel(at(0)).unwrap().material, STONE_ID);
    for pos in [at(2), at(3)] {
        assert!(restored.query_voxel(pos).unwrap().is_vacuum());
    }
    restored.step_once().unwrap();
    let next = rx.render_rx.recv().unwrap();
    assert_eq!(
        next.falling[0].pose.previous_position_m,
        airborne.pose.position_m
    );
    assert_eq!(next.falling[0].cells, airborne.cells);
    for _ in 0..20 {
        restored.step_once().unwrap();
        if rx.render_rx.recv().unwrap().falling.is_empty() {
            break;
        }
    }
    assert_eq!(restored.query_voxel(at(1)).unwrap().material, DIRT_ID);
    assert_eq!(restored.dropped_persistence_batches(), 0);
    restored.shutdown().unwrap();
}

#[test]
fn reach_validation_rejects_out_of_range_mutations_and_persistence_round_trips() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("engine-test.redb");
    let db = StorageDatabase::open(&db_path).expect("open redb");

    let mut config = EngineConfig::headless_manual(2026);
    config.player_reach_metres = 5.0;
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let player = PlayerId(2);
    handle
        .send(EngineCommand::RegisterPlayer {
            player_id: player,
            name: "builder".to_owned(),
            position: WorldPos { x: 0, y: 0, z: 0 },
        })
        .expect("register builder");

    // Out of reach (> 5 m) must be rejected.
    let far = WorldPos { x: 20, y: 0, z: 0 };
    handle
        .send(EngineCommand::PlaceVoxel {
            player_id: player,
            pos: far,
            material: 1,
        })
        .expect("send far place");
    // In reach (<= 5 m) must succeed.
    let near = WorldPos { x: 2, y: 1, z: 0 };
    handle
        .send(EngineCommand::PlaceVoxel {
            player_id: player,
            pos: near,
            material: 6,
        })
        .expect("send near place");
    handle
        .send(EngineCommand::FlushPersistence)
        .expect("flush persistence");

    let summary = handle.step_once().expect("step tick");
    assert!(summary.persistence_flushed);
    assert_eq!(handle.query_voxel(far).expect("query far").material, 0);
    assert_eq!(handle.query_voxel(near).expect("query near").material, 6);

    let mut saw_rejected = false;
    while let Ok(ev) = consumers.event_rx.try_recv() {
        if matches!(ev, EngineEvent::CommandRejected { .. }) {
            saw_rejected = true;
        }
    }
    assert!(
        saw_rejected,
        "out-of-reach voxel mutation must emit CommandRejected"
    );

    handle.shutdown().expect("shutdown engine");

    // Run async persistence worker over the dispatched batches and verify redb content.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio current_thread");
    let stats = rt
        .block_on(run_persistence_worker(consumers.persistence_rx, db))
        .expect("run persistence worker");
    assert!(stats.chunks_persisted >= 1);
    assert!(stats.wal_events_checkpointed >= 2);

    let reopened = StorageDatabase::open(&db_path).expect("reopen redb");
    let (chunk_coord, local_pos) = near.to_chunk_and_local();
    let stored = reopened
        .load_chunk(chunk_coord_key(chunk_coord))
        .expect("load chunk")
        .expect("chunk record exists");
    let decoded = decode_chunk_rle_zstd(&stored).expect("decode RLE+zstd chunk");
    assert_eq!(decoded.get(local_pos).material, 6);
}

#[test]
fn rle_chunk_codecs_round_trip_uniform_and_extended_chunks() {
    let coord = ChunkCoord { x: -3, y: 2, z: 7 };
    let mut chunk = ChunkData::new(coord);
    let pos = LocalPos::new(1, 2, 3);
    chunk.set(
        pos,
        Voxel::new(STONE_ID, WATER_ID, 210, 512.5, STANDARD_ATMOSPHERE_PASCAL),
    );
    chunk.set_latent_heat_j(pos, 12_345.5);
    chunk.insert_block_entity(pos, BlockEntity::Sign("sector-7".to_owned()));
    chunk.clear_l1_dirty_mask();

    let zstd_rec = encode_chunk_rle_zstd(&chunk).expect("encode zstd");
    let decoded_zstd = decode_chunk_rle_zstd(&zstd_rec).expect("decode zstd");
    assert_eq!(decoded_zstd, chunk);

    let lz4_bytes = encode_chunk_rle_lz4(&chunk);
    let decoded_lz4 = decode_chunk_rle_lz4(coord, &lz4_bytes).expect("decode lz4");
    assert_eq!(decoded_lz4, chunk);
}

#[test]
fn fixed_rate_game_thread_ticks_autonomously_and_shuts_down_cleanly() {
    let mut config = EngineConfig {
        pacing: TickPacing::FixedRate {
            interval: Duration::from_millis(10),
        },
        ..EngineConfig::default()
    };
    config.simulation.stages = SimulationStages::ALL.without(SimulationStages::VOXEL_SIM);
    let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn fixed-rate engine");
    assert!(handle.is_running());

    handle
        .send(EngineCommand::ActivateSim {
            kind: SimKind::Thermal,
            coord: ChunkCoord { x: 0, y: 0, z: 0 },
        })
        .expect("activate sim");

    // Wait for at least 3 autonomous ticks.
    let mut last_tick = 0;
    for _ in 0..3 {
        let snap = consumers
            .render_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("receive fixed-rate render snapshot");
        assert!(snap.tick > last_tick);
        last_tick = snap.tick;
    }

    handle.shutdown().expect("shutdown fixed-rate engine");
    assert!(!handle.is_running());
}

#[test]
fn airborne_grain_pauses_on_eviction_and_resumes_without_regenerating_terrain() {
    use cosmos_engine::EngineWorld;
    for checkpoint in [false, true] {
        let mut config = EngineConfig::headless_manual(27);
        config.simulation.stages = SimulationStages::PHYSICS;
        let mut engine = EngineWorld::new(config).unwrap();
        let at = |y: i64| WorldPos {
            x: 1,
            y: 5000 + y,
            z: 1,
        };
        let coord = at(0).to_chunk_and_local().0;
        let set = |h, material| EngineCommand::SetVoxel {
            actor: None,
            pos: at(h),
            voxel: Voxel::solid(material),
        };
        let start = engine.step_tick(vec![set(0, STONE_ID), set(5, DIRT_ID)]);
        let first = &start.render_snapshot.falling[0];
        assert!(first.pose.velocity_m_s[1] < 0.0);
        let mut commands = vec![EngineCommand::EvictChunk { coord }];
        if checkpoint {
            commands.push(EngineCommand::FlushPersistence);
        }
        let evicted = engine.step_tick(commands);
        assert_eq!(evicted.summary.chunks_evicted, 1);
        assert_eq!(evicted.summary.persistence_flushed, checkpoint);
        assert!(engine.voxels().get_chunk(coord).is_none());
        let frozen = &evicted.render_snapshot.falling[0].pose;
        assert_eq!(frozen.id, first.pose.id);
        assert_eq!(frozen.position_m, first.pose.position_m);
        assert_eq!(frozen.velocity_m_s, first.pose.velocity_m_s);
        assert_eq!(
            engine.step_tick(vec![]).render_snapshot.falling[0].pose,
            *frozen
        );

        let loaded = engine.step_tick(vec![EngineCommand::LoadChunk { coord }]);
        let resumed = &loaded.render_snapshot.falling[0];
        assert_eq!(resumed.pose.id, first.pose.id);
        assert_eq!(resumed.pose.previous_position_m, frozen.position_m);
        assert!(resumed.pose.velocity_m_s[1] < frozen.velocity_m_s[1]);
        assert_eq!(engine.voxels().get_voxel(at(0)), Voxel::solid(STONE_ID));
        for _ in 0..30 {
            if engine.step_tick(vec![]).render_snapshot.falling.is_empty() {
                break;
            }
        }
        let settled = engine.step_tick(vec![EngineCommand::FlushPersistence]);
        assert!(settled.render_snapshot.falling.is_empty());
        let batch = settled.persistence_batch.unwrap();
        assert_eq!(batch.dirty_chunks.len(), 1);
        let chunk = &batch.dirty_chunks[0].1;
        for h in 0..=5 {
            let cell = match h {
                0 => Voxel::solid(STONE_ID),
                1 => Voxel::solid(DIRT_ID),
                _ => Voxel::VACUUM,
            };
            assert_eq!(engine.voxels().get_voxel(at(h)), cell);
            assert_eq!(chunk.get(at(h).to_chunk_and_local().1), cell);
        }
    }
}

#[test]
fn evicted_terrain_is_hashed_and_restored_before_the_next_edit() {
    use cosmos_engine::EngineWorld;

    let base = WorldPos {
        x: 3,
        y: 5000,
        z: 3,
    };
    let above = WorldPos {
        y: base.y + 1,
        ..base
    };
    let coord = base.to_chunk_and_local().0;
    let set = |pos, voxel| EngineCommand::SetVoxel {
        actor: None,
        pos,
        voxel,
    };
    let run = |temperature, evict| {
        let mut config = EngineConfig::headless_manual(22);
        config.simulation.stages = SimulationStages::NONE;
        let mut world = EngineWorld::new(config).unwrap();
        world.step_tick(vec![set(
            base,
            Voxel::solid(STONE_ID).with_temperature_kelvin(temperature),
        )]);
        let mut commands = vec![EngineCommand::FlushPersistence];
        if evict {
            commands.push(EngineCommand::EvictChunk { coord });
        }
        let outputs = world.step_tick(commands);
        let batch = outputs.persistence_batch.unwrap();
        assert_eq!(batch.unloaded.len(), usize::from(evict));
        let digest = world.compute_digest();
        world.step_tick(vec![set(above, Voxel::solid(WOOD_ID))]);
        assert_eq!(world.voxels().get_voxel(above), Voxel::solid(WOOD_ID));
        assert_eq!(
            world.voxels().get_voxel(base),
            Voxel::solid(STONE_ID).with_temperature_kelvin(temperature)
        );
        digest
    };
    let cold = run(272., true);
    assert_ne!(cold, run(320., true));
    assert_eq!(cold, run(272., false));
}

#[test]
fn streaming_and_safe_eviction_flushes_edited_chunks_before_dropping() {
    let mut config = EngineConfig::headless_manual(404);
    config.simulation.stages = SimulationStages::NONE;
    let (handle, mut consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let coord = ChunkCoord { x: 1, y: 0, z: 0 };
    let edited_pos = WorldPos { x: 35, y: 2, z: 4 };
    handle
        .send(EngineCommand::LoadChunk { coord })
        .expect("load chunk");
    let s1 = handle.step_once().expect("step load");
    assert_eq!(s1.chunks_loaded, 1);

    handle
        .send(EngineCommand::SetVoxel {
            actor: None,
            pos: edited_pos,
            voxel: Voxel::solid(WATER_ID),
        })
        .expect("mutate loaded chunk");
    let _ = handle.step_once().expect("step mutate");

    // Evict edited chunk and flush persistence: chunk data must be preserved in PersistenceBatch!
    handle
        .send(EngineCommand::EvictChunk { coord })
        .expect("evict chunk");
    handle
        .send(EngineCommand::FlushPersistence)
        .expect("flush persistence");
    let s3 = handle.step_once().expect("step evict");
    assert_eq!(s3.chunks_evicted, 1);
    assert!(s3.persistence_flushed);

    let render_snap = {
        let mut latest = None;
        while let Ok(s) = consumers.render_rx.try_recv() {
            latest = Some(s);
        }
        latest.expect("latest render snap")
    };
    assert!(render_snap.unloaded_chunks.contains(&coord));

    let batch = consumers
        .persistence_rx
        .try_recv()
        .expect("persistence batch contains evicted dirty chunk");
    let (_, saved) = batch
        .unloaded
        .iter()
        .find(|(c, _)| *c == coord)
        .expect("edited chunk saved before eviction");
    let (_, local) = edited_pos.to_chunk_and_local();
    let saved_chunk = saved
        .unpack(coord, &mut cosmos_voxel::ChunkPool::default())
        .unwrap();
    assert_eq!(saved_chunk.get(local).material, WATER_ID);
    for _ in 0..2 {
        handle.send(EngineCommand::LoadChunk { coord }).unwrap();
        assert_eq!(handle.step_once().unwrap().chunks_loaded, 1);
        assert_eq!(handle.query_voxel(edited_pos).unwrap().material, WATER_ID);
        handle.send(EngineCommand::EvictChunk { coord }).unwrap();
        assert_eq!(handle.step_once().unwrap().chunks_evicted, 1);
    }

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn script_execution_applies_deterministic_effects_without_native_cache_persistence() {
    let mut config = EngineConfig::headless_manual(707);
    config.simulation.stages = SimulationStages::SCRIPTS;
    let (handle, mut consumers) = EngineRuntime::spawn(config).expect("spawn engine");

    let proc_pos = WorldPos { x: 0, y: 0, z: 0 };
    let python_code = "def tick():\n    display.print('engine-ok')\n";
    let source = ScriptSource {
        processor_pos: proc_pos,
        language: ScriptLanguage::Python,
        source_code: python_code.as_bytes().to_vec(),
    };
    let module = ScriptModule {
        processor_pos: proc_pos,
        language: ScriptLanguage::Python,
        wasm_bytes: None,
    };

    handle
        .send(EngineCommand::InstallScript {
            pos: proc_pos,
            id: ProcessorId(1),
            chip: ComputeChip::SiliconControl,
            source,
            module,
            running: true,
        })
        .expect("install script");
    handle
        .send(EngineCommand::FlushPersistence)
        .expect("flush script record");

    let summary = handle.step_once().expect("step script tick");
    assert_eq!(summary.scripts_stepped, 1);

    let batch = consumers
        .persistence_rx
        .try_recv()
        .expect("script persistence batch");
    assert_eq!(batch.scripts.len(), 1);
    assert_eq!(batch.scripts[0].pos, proc_pos);
    assert!(batch.scripts[0].running);

    handle.shutdown().expect("shutdown engine");
}

#[test]
fn headless_voice_routing_respects_distance_and_vacuum_without_audio_deps() {
    use cosmos_engine::{
        VoiceAcousticMedium, VoiceListenerState, VoiceListenerTarget, VoiceRouting,
        VoiceSenderState, classify_voice_medium,
    };

    let routing = VoiceRouting {
        max_distance_voxels: 20,
        server_gain_limit: 1.0,
    };
    let air = VoiceAcousticMedium::default();
    let sender = VoiceSenderState {
        sender_id: 1,
        position: WorldPos { x: 0, y: 0, z: 0 },
        medium: air,
        emission_gain: 1.0,
    };

    let near = VoiceListenerTarget::new(
        2,
        VoiceListenerState {
            position: WorldPos { x: 5, y: 0, z: 0 },
            medium: air,
        },
    );
    assert!(routing.delivery(sender, near).is_some());

    let far = VoiceListenerTarget::new(
        3,
        VoiceListenerState {
            position: WorldPos { x: 25, y: 0, z: 0 },
            medium: air,
        },
    );
    assert!(routing.delivery(sender, far).is_none());

    let vacuum_medium = classify_voice_medium(Voxel::VACUUM, WATER_ID);
    assert_eq!(vacuum_medium, VoiceAcousticMedium::Vacuum);
    let in_vacuum = VoiceListenerTarget::new(
        4,
        VoiceListenerState {
            position: WorldPos { x: 2, y: 0, z: 0 },
            medium: vacuum_medium,
        },
    );
    assert!(routing.delivery(sender, in_vacuum).is_none());
}
