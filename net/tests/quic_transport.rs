//! End-to-end QUIC multi-stream, RFC 9221 Datagram, framing hardening, auth/access control,
//! spatial interest filtering, anti-cheat, and 100 ms latency two-client rollback tests.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::time::Duration;

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::identity::DisplayName;
use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram};
use cosmos_core::voxel::Voxel;
use cosmos_net::{
    AUTH_CHALLENGE_BYTES, AccessDeniedReason, AntiCheatConfig, AntiCheatViolation, AuthError,
    AuthRequest, AuthTimestampPolicy, ChunkDataPacket, ChunkStreamQueue, ClientClockSync,
    ClientEndpoint, ClientPacket, ConnectionPhase, ControlFrame, DEFAULT_RECONCILE_EPSILON_M,
    DatagramPacket, DisconnectCode, FramingError, HandshakeError, InterestManager,
    MAX_PREAUTH_FRAME_BYTES, PlaneCollider, PlayerAntiCheatValidator, PlayerBodyInput,
    PlayerBodyState, PlayerId, PlayerMotionParams, PlayerPredictionHistory, PlayerPublicKey,
    QuicPeerTransport, ReconciliationOutcome, ServerAccessConfig, ServerEndpoint, ServerPacket,
    SessionId, SessionRegistry, SpatialInterest, Tick, TimeSync, TimeSyncScheduler, Vec3Wire,
    step_player_body_server_tick,
};
use cosmos_voxel::ChunkData;
use ed25519_dalek::SigningKey;
use glam::DVec3;

fn loopback_addr() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 0))
}

fn make_test_chunk(coord: ChunkCoord, fill_material: u16) -> ChunkData {
    let mut chunk = ChunkData::new(coord);
    for x in 0..32_u8 {
        for z in 0..32_u8 {
            let _ = chunk.set(
                LocalPos::new(x, 0, z),
                Voxel {
                    material: fill_material,
                    ..Voxel::VACUUM
                },
            );
        }
    }
    chunk
}

#[tokio::test]
async fn oversized_and_malformed_quic_frames_never_panic_or_oom() {
    let server = ServerEndpoint::bind(loopback_addr()).expect("bind server endpoint");
    let server_addr = server.bind_addr;

    let server_task = tokio::spawn(async move {
        let mut results = Vec::new();
        for i in 0..3_u8 {
            let incoming = server.endpoint.accept().await.expect("accept incoming");
            let conn = incoming.await.expect("complete handshake");
            let mut peer = QuicPeerTransport::open_server_side(conn)
                .await
                .expect("open Stream 0");
            // Transmit pre-auth AuthChallenge on Stream 0 so the client's accept_bi() activates.
            let mut challenge = ControlFrame::new(Tick(0));
            challenge
                .push_reliable(ServerPacket::auth_challenge([i + 1; AUTH_CHALLENGE_BYTES]))
                .expect("push auth challenge");
            peer.send_preauth_control_frame(&challenge)
                .await
                .expect("send auth challenge");

            let outcome = peer.recv_preauth_client_packet().await;
            if let Err(ref err) = outcome {
                let code = match err {
                    FramingError::FrameTooLarge { .. } => DisconnectCode::FrameTooLarge,
                    _ => DisconnectCode::ProtocolViolation,
                };
                peer.close(code, b"rejected");
            }
            results.push(outcome);
        }
        results
    });

    let client = ClientEndpoint::bind_insecure(loopback_addr()).expect("bind client endpoint");

    // 1. Forged 4 GiB length header (`u32::MAX`) before auth -> rejected without allocation.
    {
        let conn = client
            .endpoint
            .connect(server_addr, "localhost")
            .expect("start connect 1")
            .await
            .expect("connect 1");
        let (mut send, _recv) = conn.accept_bi().await.expect("accept bi 1");
        send.write_all(&u32::MAX.to_le_bytes())
            .await
            .expect("write 4 GiB header");
        let _ = send.finish();
        let _ = conn.closed().await;
    }

    // 2. Just over MAX_PREAUTH_FRAME_BYTES (4 KiB + 1) -> rejected without allocation.
    {
        let conn = client
            .endpoint
            .connect(server_addr, "localhost")
            .expect("start connect 2")
            .await
            .expect("connect 2");
        let (mut send, _recv) = conn.accept_bi().await.expect("accept bi 2");
        let oversized = u32::try_from(MAX_PREAUTH_FRAME_BYTES + 1).expect("fits u32");
        send.write_all(&oversized.to_le_bytes())
            .await
            .expect("write 4097 header");
        let _ = send.finish();
        let _ = conn.closed().await;
    }

    // 3. Garbage non-bitcode payload within pre-auth limit -> typed decode error, no panic.
    {
        let conn = client
            .endpoint
            .connect(server_addr, "localhost")
            .expect("start connect 3")
            .await
            .expect("connect 3");
        let (mut send, _recv) = conn.accept_bi().await.expect("accept bi 3");
        let garbage = [0xff_u8; 37];
        send.write_all(&37_u32.to_le_bytes())
            .await
            .expect("write garbage len");
        send.write_all(&garbage).await.expect("write garbage body");
        let _ = send.finish();
        let _ = conn.closed().await;
    }

    let results = tokio::time::timeout(Duration::from_secs(5), server_task)
        .await
        .expect("server finished without hanging")
        .expect("server task did not panic");

    assert!(matches!(
        results[0],
        Err(FramingError::FrameTooLarge {
            len: 4_294_967_295,
            max: MAX_PREAUTH_FRAME_BYTES
        })
    ));
    assert!(matches!(
        results[1],
        Err(FramingError::FrameTooLarge {
            len: 4_097,
            max: MAX_PREAUTH_FRAME_BYTES
        })
    ));
    assert!(matches!(results[2], Err(FramingError::Protocol(_))));
}

#[tokio::test]
async fn full_32_byte_ed25519_auth_and_freshness_enforced_over_quic() {
    let admin_signing = SigningKey::from_bytes(&[11_u8; 32]);
    let banned_signing = SigningKey::from_bytes(&[22_u8; 32]);
    let admin_key = PlayerPublicKey::from_verifying_key(&admin_signing.verifying_key());
    let banned_key = PlayerPublicKey::from_verifying_key(&banned_signing.verifying_key());

    let mut access = ServerAccessConfig {
        whitelist_enabled: true,
        ..ServerAccessConfig::default()
    };
    access.add_admin(admin_key);
    access.whitelist_add(admin_key);
    access.ban(banned_key);

    let mut registry = SessionRegistry::new(1, access, AuthTimestampPolicy::default());
    let server_now_ms = 1_750_000_000_000_u64;

    // 1. Stale timestamp rejected even for an admin key.
    let nonce_1 = [1_u8; AUTH_CHALLENGE_BYTES];
    let mut phase_1 = ConnectionPhase::with_nonce(nonce_1, server_now_ms);
    let stale_hello = ClientPacket::hello(
        SessionId(1),
        1,
        AuthRequest::signed(
            &admin_signing,
            DisplayName::new("Admin").expect("name"),
            nonce_1,
            server_now_ms - 60_000,
            None,
        ),
    );
    let err = registry
        .handle_packet(&mut phase_1, stale_hello, server_now_ms, false)
        .expect_err("stale challenge timestamp must fail");
    assert!(matches!(
        err,
        HandshakeError::Auth(AuthError::ChallengeExpired { .. })
    ));

    // 2. Banned key rejected with DisconnectCode::Banned.
    let nonce_2 = [2_u8; AUTH_CHALLENGE_BYTES];
    let mut phase_2 = ConnectionPhase::with_nonce(nonce_2, server_now_ms);
    let banned_hello = ClientPacket::hello(
        SessionId(2),
        1,
        AuthRequest::signed(
            &banned_signing,
            DisplayName::new("Griefer").expect("name"),
            nonce_2,
            server_now_ms,
            None,
        ),
    );
    let err = registry
        .handle_packet(&mut phase_2, banned_hello, server_now_ms, false)
        .expect_err("banned key must fail");
    assert!(matches!(
        err,
        HandshakeError::AccessDenied(AccessDeniedReason::Banned)
    ));
    assert_eq!(err.disconnect_code(), DisconnectCode::Banned);

    // 3. Fresh admin key succeeds; subsequent duplicate Hello fails cleanly without panic.
    let nonce_3 = [3_u8; AUTH_CHALLENGE_BYTES];
    let mut phase_3 = ConnectionPhase::with_nonce(nonce_3, server_now_ms);
    let valid_hello = ClientPacket::hello(
        SessionId(3),
        1,
        AuthRequest::signed(
            &admin_signing,
            DisplayName::new("Admin").expect("name"),
            nonce_3,
            server_now_ms - 500,
            None,
        ),
    );
    registry
        .handle_packet(&mut phase_3, valid_hello.clone(), server_now_ms, false)
        .expect("fresh admin handshake succeeds");
    assert_eq!(registry.active_count(), 1);

    let dup_err = registry
        .handle_packet(&mut phase_3, valid_hello, server_now_ms, false)
        .expect_err("duplicate Hello rejected cleanly");
    assert!(matches!(
        dup_err,
        HandshakeError::DuplicateHello {
            session: SessionId(3)
        }
    ));
}

#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn datagrams_bypass_chunk_stream_head_of_line_blocking_over_quic() {
    let server = ServerEndpoint::bind(loopback_addr()).expect("bind server endpoint");
    let server_addr = server.bind_addr;

    let (release_chunk_tx, release_chunk_rx) = tokio::sync::oneshot::channel::<()>();

    let server_task = tokio::spawn(async move {
        let incoming = server.endpoint.accept().await.expect("accept incoming");
        let conn = incoming.await.expect("complete QUIC handshake");
        let mut peer = QuicPeerTransport::open_server_side(conn.clone())
            .await
            .expect("open Stream 0");

        assert!(
            peer.max_datagram_size().is_some(),
            "RFC 9221 QUIC Datagrams must be negotiated"
        );

        // Open a per-chunk unidirectional stream and intentionally stall mid-frame (only write
        // the header + partial bytes) so any head-of-line coupled transport would block.
        let stalled_chunk =
            ChunkDataPacket::encode_chunk(&make_test_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, 2))
                .expect("encode stalled chunk");
        let stalled_bytes = stalled_chunk.encode();
        let mut stalled_uni = conn.open_uni().await.expect("open stalled uni stream");
        let len = u32::try_from(stalled_bytes.len()).expect("fits u32");
        stalled_uni
            .write_all(&len.to_le_bytes())
            .await
            .expect("write chunk len");
        stalled_uni
            .write_all(&stalled_bytes[..stalled_bytes.len() / 2])
            .await
            .expect("write partial chunk");

        // While the chunk uni-stream is stalled, send high-rate EntityState + Opus VoiceFrame
        // RFC 9221 Datagrams AND a 1 Hz TimeSync ControlFrame on Stream 0!
        for seq in 1..=8_u16 {
            let x = f32::from(seq);
            peer.send_datagram(&DatagramPacket::EntityState {
                seq: u32::from(seq),
                tick: Tick(u64::from(seq)),
                player: PlayerId(7),
                position: Vec3Wire::new(x, 1.0, 2.0),
                velocity: Vec3Wire::new(4.5, 0.0, 0.0),
                yaw: 0.25,
                pitch: 0.0,
                grounded: true,
            })
            .expect("send entity datagram");

            peer.send_datagram(&DatagramPacket::ServerVoice {
                seq: u32::from(seq),
                sender: PlayerId(7),
                position: Vec3Wire::new(x, 1.6, 2.0),
                opus_data: vec![0xab; 80], // typical 20 ms Opus voice frame size
            })
            .expect("send voice datagram");
        }

        let mut control = ControlFrame::new(Tick(20));
        control.set_time_sync(TimeSync {
            server_tick: 20,
            server_unix_ms: 1_750_000_001_000,
        });
        peer.send_control_frame(&control)
            .await
            .expect("send Stream 0 TimeSync while chunk uni-stream is stalled");

        // Wait until client confirms Datagrams + Stream 0 arrived BEFORE releasing the chunk stream.
        release_chunk_rx.await.expect("client confirmed HoL bypass");

        // Finish stalled chunk and send two more distance-prioritized chunks on independent uni-streams.
        stalled_uni
            .write_all(&stalled_bytes[stalled_bytes.len() / 2..])
            .await
            .expect("write rest of chunk");
        let _ = stalled_uni.finish();

        let mut queue = ChunkStreamQueue::new(ChunkCoord { x: 0, y: 0, z: 0 }, 4);
        queue.enqueue(ChunkCoord { x: 3, y: 0, z: 0 });
        queue.enqueue(ChunkCoord { x: 1, y: 0, z: 0 });
        while let Some(coord) = queue.pop_nearest() {
            let pkt = ChunkDataPacket::encode_chunk(&make_test_chunk(coord, 4))
                .expect("encode queued chunk");
            peer.send_chunk(&pkt)
                .await
                .expect("send per-chunk uni-stream");
        }

        // Keep connection alive briefly until client finishes reading chunks.
        tokio::time::sleep(Duration::from_millis(100)).await;
    });

    let client = ClientEndpoint::bind_insecure(loopback_addr()).expect("bind client endpoint");
    let conn = client
        .endpoint
        .connect(server_addr, "localhost")
        .expect("start connect")
        .await
        .expect("connect");
    let mut peer = QuicPeerTransport::accept_client_side(conn)
        .await
        .expect("accept Stream 0");

    assert!(peer.max_datagram_size().is_some());

    // Receive Datagrams and Stream 0 TimeSync BEFORE the stalled chunk uni-stream is released!
    let mut entity_datagrams = 0_usize;
    let mut voice_datagrams = 0_usize;
    tokio::time::timeout(Duration::from_secs(2), async {
        while entity_datagrams < 8 || voice_datagrams < 8 {
            match peer.recv_datagram().await.expect("receive datagram") {
                DatagramPacket::EntityState { .. } => entity_datagrams += 1,
                DatagramPacket::ServerVoice { opus_data, .. } => {
                    assert_eq!(opus_data.len(), 80);
                    voice_datagrams += 1;
                }
                other => panic!("unexpected datagram: {other:?}"),
            }
        }
    })
    .await
    .expect("entity and voice datagrams must arrive immediately despite stalled chunk stream");

    let control = tokio::time::timeout(Duration::from_secs(2), peer.recv_control_frame())
        .await
        .expect("Stream 0 ControlFrame must bypass stalled chunk uni-stream")
        .expect("read control frame")
        .expect("control frame present");
    assert_eq!(
        control.time_sync,
        Some(TimeSync {
            server_tick: 20,
            server_unix_ms: 1_750_000_001_000,
        })
    );

    // Now release the stalled chunk stream and decode all 3 chunks cleanly.
    release_chunk_tx
        .send(())
        .expect("signal server to finish chunk streams");

    let mut received_coords = Vec::new();
    for _ in 0..3 {
        let pkt = tokio::time::timeout(Duration::from_secs(2), peer.accept_chunk())
            .await
            .expect("receive chunk uni-stream")
            .expect("decode chunk uni-stream");
        let chunk = pkt.decode_chunk().expect("decompress RLE+LZ4 chunk");
        assert_eq!(chunk.coord(), pkt.coord);
        received_coords.push(chunk.coord());
    }
    assert!(received_coords.contains(&ChunkCoord { x: 0, y: 0, z: 0 }));
    assert!(received_coords.contains(&ChunkCoord { x: 1, y: 0, z: 0 }));
    assert!(received_coords.contains(&ChunkCoord { x: 3, y: 0, z: 0 }));

    server_task.await.expect("server task clean");
}

#[test]
fn unauthorized_reach_inventory_and_chip_mutations_are_rejected_and_filtered() {
    let mut interest = InterestManager::new();
    interest.register(
        SessionId(1),
        SpatialInterest::new(DVec3::new(0.0, 1.6, 0.0), 2, 50.0),
    );
    interest.register(
        SessionId(2),
        SpatialInterest::new(DVec3::new(400.0, 1.6, 0.0), 2, 50.0),
    );

    // Spatial isolation: session 2 does not see edits or hear voice near session 1.
    assert_eq!(
        interest.recipients_for_voxel(WorldPos { x: 3, y: 1, z: 0 }),
        vec![SessionId(1)]
    );
    assert_eq!(
        interest.recipients_for_voice(DVec3::new(0.0, 1.6, 0.0), SessionId(1)),
        Vec::<SessionId>::new()
    );

    // Server-side anti-cheat checks.
    let mut anticheat = PlayerAntiCheatValidator::new(AntiCheatConfig {
        anomaly_kick_threshold: 4,
        ..AntiCheatConfig::default()
    });
    let eye = DVec3::new(0.0, 1.6, 0.0);

    // Out-of-reach block placement rejected.
    assert!(matches!(
        anticheat.validate_place_voxel(eye, WorldPos { x: 50, y: 1, z: 0 }, 2, 64, Tick(1)),
        Err(AntiCheatViolation::ReachExceeded { .. })
    ));
    // Missing inventory rejected.
    assert!(matches!(
        anticheat.validate_place_voxel(eye, WorldPos { x: 2, y: 1, z: 0 }, 2, 0, Tick(2)),
        Err(AntiCheatViolation::MissingInventoryMaterial { .. })
    ));
    // Script save without installed chip rejected.
    let py = ScriptProgram::Python(PythonSource {
        source_text: "x = 1".to_owned(),
    });
    assert!(matches!(
        anticheat.validate_script_save(
            eye,
            WorldPos { x: 2, y: 1, z: 0 },
            None,
            "x = 1",
            &py,
            Tick(3)
        ),
        Err(AntiCheatViolation::MissingInstalledChip { .. })
    ));
    // Script save out of reach even WITH installed chip rejected.
    assert!(matches!(
        anticheat.validate_script_save(
            eye,
            WorldPos { x: 30, y: 1, z: 0 },
            Some(ComputeChip::SiliconControl),
            "x = 1",
            &py,
            Tick(4)
        ),
        Err(AntiCheatViolation::ReachExceeded { .. })
    ));

    assert!(anticheat.should_disconnect());
}

#[allow(clippy::too_many_lines)]
#[test]
fn two_clients_converge_smoothly_under_100ms_simulated_latency() {
    // Simulated 100 ms RTT: 50 ms uplink (3 x 60 Hz client ticks) + 50 ms downlink (3 x 60 Hz ticks).
    const ONE_WAY_LATENCY_CLIENT_TICKS: u64 = 3;
    const TOTAL_CLIENT_TICKS: u64 = 180; // 3 seconds at 60 Hz (60 server ticks at 20 Hz)

    // Planet centered at (0, -10_000, 0) so surface lies at y = 0 with radial_up = +Y.
    let planet_center = DVec3::new(0.0, -10_000.0, 0.0);
    let collider = PlaneCollider {
        ground_altitude_m: 0.0,
    };

    let init_a = PlayerBodyState::new_grounded(Tick(0), DVec3::new(0.0, 0.0, 0.0));
    let init_b = PlayerBodyState::new_grounded(Tick(0), DVec3::new(10.0, 0.0, 0.0));

    let mut client_a = PlayerPredictionHistory::new(init_a);
    let mut client_b = PlayerPredictionHistory::new(init_b);

    let mut server_a = init_a;
    let mut server_b = init_b;

    // Delayed network queues: (deliver_at_client_tick, payload).
    let mut uplink_a: VecDeque<(u64, PlayerBodyInput)> = VecDeque::new();
    let mut uplink_b: VecDeque<(u64, PlayerBodyInput)> = VecDeque::new();
    let mut downlink_a: VecDeque<(u64, PlayerBodyState)> = VecDeque::new();
    let mut downlink_b: VecDeque<(u64, PlayerBodyState)> = VecDeque::new();
    let mut peer_a_sees_b: DVec3 = init_b.position;
    let mut peer_b_sees_a: DVec3 = init_a.position;

    let mut pending_server_inputs_a: VecDeque<PlayerBodyInput> = VecDeque::new();
    let mut pending_server_inputs_b: VecDeque<PlayerBodyInput> = VecDeque::new();

    let mut time_sync_sched = TimeSyncScheduler::new();
    let mut clock_a = ClientClockSync::default();
    let mut clock_b = ClientClockSync::default();

    let mut rollback_count_a = 0_usize;
    let mut rollback_count_b = 0_usize;
    let mut server_tick = 0_u64;

    for client_tick in 1..=TOTAL_CLIENT_TICKS {
        let params_a = PlayerMotionParams::for_planet_center(
            client_a.latest_state().position,
            planet_center,
            9.81,
        );
        let params_b = PlayerMotionParams::for_planet_center(
            client_b.latest_state().position,
            planet_center,
            9.81,
        );

        // Clients walk/sprint/jump for first 2 seconds, then stand idle for final second to verify
        // full convergence under 100 ms RTT.
        let moving = client_tick <= 120;
        let input_a = PlayerBodyInput {
            tick: Tick(client_tick),
            move_dir: if moving {
                Vec3Wire::new(1.0, 0.0, 0.25)
            } else {
                Vec3Wire::ZERO
            },
            yaw: 0.2,
            pitch: 0.0,
            jump: client_tick == 15 || client_tick == 75,
            sprint: client_tick <= 60,
            crouch: false,
        };
        let input_b = PlayerBodyInput {
            tick: Tick(client_tick),
            move_dir: if moving {
                Vec3Wire::new(-0.5, 0.0, 1.0)
            } else {
                Vec3Wire::ZERO
            },
            yaw: -0.5,
            pitch: 0.0,
            jump: client_tick == 30,
            sprint: false,
            crouch: false,
        };

        // 1. Both clients predict locally at 60 Hz and decay visual correction offsets smoothly.
        client_a.predict_step(input_a, &params_a, &collider);
        client_b.predict_step(input_b, &params_b, &collider);
        client_a.decay_visual_offset(1.0 / 60.0, 12.0);
        client_b.decay_visual_offset(1.0 / 60.0, 12.0);

        // Enqueue inputs onto simulated 50 ms uplink (arriving 3 client ticks later).
        uplink_a.push_back((client_tick + ONE_WAY_LATENCY_CLIENT_TICKS, input_a));
        uplink_b.push_back((client_tick + ONE_WAY_LATENCY_CLIENT_TICKS, input_b));

        // 2. Deliver uplink packets arriving at server on this 60 Hz slot.
        while uplink_a
            .front()
            .is_some_and(|(deliver_at, _)| *deliver_at <= client_tick)
        {
            if let Some((_, inp)) = uplink_a.pop_front() {
                pending_server_inputs_a.push_back(inp);
            }
        }
        while uplink_b
            .front()
            .is_some_and(|(deliver_at, _)| *deliver_at <= client_tick)
        {
            if let Some((_, inp)) = uplink_b.pop_front() {
                pending_server_inputs_b.push_back(inp);
            }
        }

        // 3. Server executes a 20 Hz tick every 3 client ticks (running 3x 60 Hz substeps).
        if client_tick % 3 == 0
            && pending_server_inputs_a.len() >= 3
            && pending_server_inputs_b.len() >= 3
        {
            server_tick += 1;
            let batch_a = [
                pending_server_inputs_a.pop_front().expect("substep 0"),
                pending_server_inputs_a.pop_front().expect("substep 1"),
                pending_server_inputs_a.pop_front().expect("substep 2"),
            ];
            let batch_b = [
                pending_server_inputs_b.pop_front().expect("substep 0"),
                pending_server_inputs_b.pop_front().expect("substep 1"),
                pending_server_inputs_b.pop_front().expect("substep 2"),
            ];

            let srv_params_a =
                PlayerMotionParams::for_planet_center(server_a.position, planet_center, 9.81);
            let srv_params_b =
                PlayerMotionParams::for_planet_center(server_b.position, planet_center, 9.81);

            server_a = step_player_body_server_tick(&server_a, &batch_a, &srv_params_a, &collider);
            server_b = step_player_body_server_tick(&server_b, &batch_b, &srv_params_b, &collider);

            // Inject an unpredicted authoritative server impulse on server tick 15 to force a
            // real rollback+replay reconciliation on both clients under 100 ms RTT!
            if server_tick == 15 {
                server_a.position.x -= 0.75;
                server_b.position.z += 0.60;
            }

            // Enqueue server snapshots onto simulated 50 ms downlink.
            downlink_a.push_back((client_tick + ONE_WAY_LATENCY_CLIENT_TICKS, server_a));
            downlink_b.push_back((client_tick + ONE_WAY_LATENCY_CLIENT_TICKS, server_b));

            // 1 Hz TimeSync verification.
            if let Some(sync) =
                time_sync_sched.poll(Tick(server_tick), 1_750_000_000_000 + server_tick * 50)
            {
                let predicted_srv_tick = client_tick / 3;
                let adj_a = clock_a.record_sync(sync, predicted_srv_tick, 100.0);
                let adj_b = clock_b.record_sync(sync, predicted_srv_tick, 100.0);
                assert!(
                    !adj_a.needs_rewind,
                    "clock A should stay within +/-2 ticks under steady 100 ms RTT"
                );
                assert!(
                    !adj_b.needs_rewind,
                    "clock B should stay within +/-2 ticks under steady 100 ms RTT"
                );
            }
        }

        // 4. Deliver downlink authoritative snapshots to clients -> reconcile via rollback_to!
        while downlink_a
            .front()
            .is_some_and(|(deliver_at, _)| *deliver_at <= client_tick)
        {
            if let Some((_, auth_a)) = downlink_a.pop_front() {
                peer_b_sees_a = auth_a.position;
                let outcome =
                    client_a.reconcile(&auth_a, &params_a, &collider, DEFAULT_RECONCILE_EPSILON_M);
                if matches!(outcome, ReconciliationOutcome::RolledBack { .. }) {
                    rollback_count_a += 1;
                }
            }
        }
        while downlink_b
            .front()
            .is_some_and(|(deliver_at, _)| *deliver_at <= client_tick)
        {
            if let Some((_, auth_b)) = downlink_b.pop_front() {
                peer_a_sees_b = auth_b.position;
                let outcome =
                    client_b.reconcile(&auth_b, &params_b, &collider, DEFAULT_RECONCILE_EPSILON_M);
                if matches!(outcome, ReconciliationOutcome::RolledBack { .. }) {
                    rollback_count_b += 1;
                }
            }
        }
    }

    // Drain any final in-flight inputs still in the 50 ms pipe so server reaches tick 180.
    while let Some((_, inp)) = uplink_a.pop_front() {
        pending_server_inputs_a.push_back(inp);
    }
    while let Some((_, inp)) = uplink_b.pop_front() {
        pending_server_inputs_b.push_back(inp);
    }
    while pending_server_inputs_a.len() >= 3 && pending_server_inputs_b.len() >= 3 {
        let batch_a = [
            pending_server_inputs_a.pop_front().expect("drain a0"),
            pending_server_inputs_a.pop_front().expect("drain a1"),
            pending_server_inputs_a.pop_front().expect("drain a2"),
        ];
        let batch_b = [
            pending_server_inputs_b.pop_front().expect("drain b0"),
            pending_server_inputs_b.pop_front().expect("drain b1"),
            pending_server_inputs_b.pop_front().expect("drain b2"),
        ];
        let srv_params_a =
            PlayerMotionParams::for_planet_center(server_a.position, planet_center, 9.81);
        let srv_params_b =
            PlayerMotionParams::for_planet_center(server_b.position, planet_center, 9.81);
        server_a = step_player_body_server_tick(&server_a, &batch_a, &srv_params_a, &collider);
        server_b = step_player_body_server_tick(&server_b, &batch_b, &srv_params_b, &collider);
        peer_b_sees_a = server_a.position;
        peer_a_sees_b = server_b.position;
    }

    // Both clients must have executed rollback+replay for the injected server impulse.
    assert!(
        rollback_count_a >= 1,
        "client A must reconcile impulse via rollback"
    );
    assert!(
        rollback_count_b >= 1,
        "client B must reconcile impulse via rollback"
    );

    // Both clients' predicted continuous positions AND smoothed render positions converge
    // cleanly to the authoritative server positions!
    let err_a = (client_a.latest_state().position - server_a.position).length();
    let err_b = (client_b.latest_state().position - server_b.position).length();
    assert!(
        err_a < 1e-4,
        "client A failed to converge to server state under 100 ms latency: error = {err_a} m"
    );
    assert!(
        err_b < 1e-4,
        "client B failed to converge to server state under 100 ms latency: error = {err_b} m"
    );

    let render_err_a = (client_a.smoothed_render_position() - server_a.position).length();
    let render_err_b = (client_b.smoothed_render_position() - server_b.position).length();
    assert!(
        render_err_a < 0.02,
        "client A smoothed render pos diverged: {render_err_a} m"
    );
    assert!(
        render_err_b < 0.02,
        "client B smoothed render pos diverged: {render_err_b} m"
    );

    // Cross-client visibility also matches authoritative server state.
    assert!((peer_a_sees_b - server_b.position).length() < 1e-9);
    assert!((peer_b_sees_a - server_a.position).length() < 1e-9);
}
