//! Integration tests for `cosmos-storage`.

use cosmos_core::achievement::AchievementId;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::{Inventory, ItemStack};
use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram};
use cosmos_core::voxel::Voxel;
use cosmos_voxel::ChunkData;
use redb::{Database, TableDefinition};
use tempfile::tempdir;

use cosmos_storage::migrations::{
    CURRENT_SCHEMA_VERSION, LegacyRawChunkRecord, LegacyV1BodyPart, LegacyV1BodyRecord,
    LegacyV1ChatRecord, LegacyV1PlayerRecord, LegacyV1PlayerStats, META_SCHEMA_VERSION, META_TABLE,
    legacy_player_pubkey, legacy_world_pos_key_v1,
};
use cosmos_storage::{
    BlockEntity, BlockEntityMachineState, BlockEntityMechanicalKind, BlockEntityMechanicalState,
    ChatRecord, ChunkAgriRecord, ChunkRecord, CodecError, CompositeBlockEntity, CropStateRecord,
    DirtyChunk, MarketTerminalState, PLAYER_PUBKEY_LEN, PlayerAchievementRecord,
    PlayerBodyPartRecord, PlayerBodyRecord, PlayerEquipmentRecord, PlayerPubkey, PlayerRecord,
    PlayerStatsRecord, RecoveredWorld, SchemaError, ScriptRecord, ScriptState, SoilStateRecord,
    StorageBatchPolicy, StorageDatabase, StorageError, StorageWorker, WorldEvent, WorldEventKind,
    decode_chunk_bundle, encode_chunk_bundle, rle_decode_u8, rle_decode_u16, rle_encode_u8,
    rle_encode_u16, world_pos_key,
};

fn sample_player(x: i64, health: f32) -> PlayerRecord {
    PlayerRecord {
        position: WorldPos { x, y: 64, z: -12 },
        rotation: [0.0, 0.0, 0.0, 1.0],
        inventory: Inventory::new(27),
        selected_slot: 1,
        equipment: PlayerEquipmentRecord {
            helmet: Some(ItemStack {
                item: 10,
                count: 1,
                durability: Some(95),
            }),
            ..PlayerEquipmentRecord::default()
        },
        stats: PlayerStatsRecord {
            health,
            hunger: 88.5,
            oxygen: 99.0,
            body_temperature_k: 310.15,
            radiation_sv: 0.002,
        },
        body: PlayerBodyRecord::uniform(PlayerBodyPartRecord::new(100.0, 1)),
        blueprints: vec!["outpost_v1".to_owned()],
        tech_unlocked: vec!["metallurgy".to_owned()],
        achievements: PlayerAchievementRecord {
            unlocked: vec![AchievementId::new("first_melt")],
            progress: vec![(AchievementId::new("first_melt"), 1)],
        },
    }
}

#[test]
fn schema_too_new_and_missing_fail_fast() {
    let dir = tempdir().expect("tempdir");

    let too_new_path = dir.path().join("too_new.redb");
    {
        let db = Database::create(&too_new_path).expect("create raw redb");
        let write = db.begin_write().expect("begin write");
        {
            let mut meta = write.open_table(META_TABLE).expect("open meta");
            meta.insert(
                META_SCHEMA_VERSION,
                u64::from(CURRENT_SCHEMA_VERSION + 1)
                    .to_le_bytes()
                    .as_slice(),
            )
            .expect("insert version");
        }
        write.commit().expect("commit");
    }

    let err = StorageDatabase::open(&too_new_path).expect_err("must reject newer schema");
    assert!(matches!(
        err,
        StorageError::Schema(SchemaError::SchemaTooNew {
            found,
            supported,
        }) if found == CURRENT_SCHEMA_VERSION + 1 && supported == CURRENT_SCHEMA_VERSION
    ));

    let missing_path = dir.path().join("missing_meta.redb");
    {
        let db = Database::create(&missing_path).expect("create raw redb");
        let write = db.begin_write().expect("begin write");
        {
            let _ = write.open_table(META_TABLE).expect("open empty meta");
        }
        write.commit().expect("commit");
    }

    let err = StorageDatabase::open(&missing_path).expect_err("must reject missing schema_version");
    assert!(matches!(
        err,
        StorageError::Schema(SchemaError::SchemaMissing)
    ));

    let zero_path = dir.path().join("zero_version.redb");
    {
        let db = Database::create(&zero_path).expect("create raw redb");
        let write = db.begin_write().expect("begin write");
        {
            let mut meta = write.open_table(META_TABLE).expect("open meta");
            meta.insert(META_SCHEMA_VERSION, 0u64.to_le_bytes().as_slice())
                .expect("insert version 0");
        }
        write.commit().expect("commit");
    }

    let err = StorageDatabase::open(&zero_path).expect_err("must reject version 0");
    assert!(matches!(
        err,
        StorageError::Schema(SchemaError::UnsupportedVersion { found: 0, .. })
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn sequential_migrations_upgrade_v1_database_cleanly() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("v1.redb");
    let canary_coord = ChunkCoord { x: 1, y: -2, z: 3 };
    let placed_pos = WorldPos {
        x: -35,
        y: 12,
        z: 64,
    };

    {
        let db = Database::create(&path).expect("create v1 redb");
        let write = db.begin_write().expect("begin write");

        {
            let mut meta = write.open_table(META_TABLE).expect("open meta");
            meta.insert(META_SCHEMA_VERSION, 1u64.to_le_bytes().as_slice())
                .expect("write v1 version");
        }

        let v1_player_table: TableDefinition<u64, &[u8]> = TableDefinition::new("player");
        {
            let mut players = write.open_table(v1_player_table).expect("open v1 player");
            let legacy = LegacyV1PlayerRecord {
                position: WorldPos { x: 5, y: 10, z: 15 },
                inventory: Inventory::new(27),
                selected_slot: 2,
                stats: LegacyV1PlayerStats {
                    health: 95,
                    hunger: 80,
                    oxygen: 100,
                    body_temperature: 310,
                    radiation: 1,
                },
                body: LegacyV1BodyRecord {
                    head: LegacyV1BodyPart {
                        health: 100,
                        material: 1,
                    },
                    torso: LegacyV1BodyPart {
                        health: 100,
                        material: 1,
                    },
                    left_arm: LegacyV1BodyPart {
                        health: 90,
                        material: 1,
                    },
                    right_arm: LegacyV1BodyPart {
                        health: 90,
                        material: 1,
                    },
                    left_leg: LegacyV1BodyPart {
                        health: 85,
                        material: 1,
                    },
                    right_leg: LegacyV1BodyPart {
                        health: 85,
                        material: 1,
                    },
                },
                achievements: PlayerAchievementRecord {
                    unlocked: vec![AchievementId::new("pioneer")],
                    progress: vec![(AchievementId::new("pioneer"), 1)],
                },
            };
            players
                .insert(77u64, bitcode::encode(&legacy).as_slice())
                .expect("insert v1 player");
        }

        let v1_chat_table: TableDefinition<u64, &[u8]> = TableDefinition::new("chat");
        {
            let mut chat = write.open_table(v1_chat_table).expect("open v1 chat");
            chat.insert(
                1000u64,
                bitcode::encode(&LegacyV1ChatRecord {
                    timestamp_millis: 1000,
                    sender: "alice".to_owned(),
                    content: "first".to_owned(),
                })
                .as_slice(),
            )
            .expect("insert chat 1");
            chat.insert(
                2000u64,
                bitcode::encode(&LegacyV1ChatRecord {
                    timestamp_millis: 2000,
                    sender: "bob".to_owned(),
                    content: "second".to_owned(),
                })
                .as_slice(),
            )
            .expect("insert chat 2");
        }

        let v1_placed_table: TableDefinition<[u8; 15], &[u8]> =
            TableDefinition::new("placed_voxel");
        {
            let mut placed = write.open_table(v1_placed_table).expect("open v1 placed");
            placed
                .insert(legacy_world_pos_key_v1(placed_pos), [1u8].as_slice())
                .expect("insert v1 placed");
        }

        let v1_chunk_table: TableDefinition<[u8; 12], &[u8]> = TableDefinition::new("chunk");
        {
            let mut chunk_table = write.open_table(v1_chunk_table).expect("open v1 chunk");
            let mut be_key = [0u8; 12];
            be_key[0..4].copy_from_slice(&canary_coord.x.to_be_bytes());
            be_key[4..8].copy_from_slice(&canary_coord.y.to_be_bytes());
            be_key[8..12].copy_from_slice(&canary_coord.z.to_be_bytes());

            let mut materials = vec![1u16; CHUNK_VOLUME];
            materials[0] = 42;
            let raw_chunk = LegacyRawChunkRecord {
                coord: canary_coord,
                materials,
            };
            chunk_table
                .insert(be_key, bitcode::encode(&raw_chunk).as_slice())
                .expect("insert v1 canary chunk");
        }

        write.commit().expect("commit v1 db");
    }

    let db = StorageDatabase::open(&path).expect("open & migrate v1 -> current");
    assert_eq!(
        db.schema_version().expect("schema version"),
        CURRENT_SCHEMA_VERSION
    );

    let canary = db
        .load_chunk_bundle(canary_coord)
        .expect("load canary")
        .expect("canary exists");
    assert_eq!(canary.chunk.get(LocalPos::new(0, 0, 0)).material, 42);
    assert_eq!(canary.chunk.get(LocalPos::new(1, 0, 0)).material, 1);

    let migrated_player = db
        .load_player(legacy_player_pubkey(77))
        .expect("load migrated player")
        .expect("player exists");
    assert_eq!(migrated_player.position, WorldPos { x: 5, y: 10, z: 15 });
    assert!((migrated_player.stats.health - 95.0).abs() < f32::EPSILON);

    let placed = db.load_placed_voxels().expect("load placed voxels");
    assert_eq!(placed, vec![placed_pos]);

    let chat_entries = db.load_chat_entries(10).expect("load migrated chat");
    assert_eq!(chat_entries.len(), 2);
    assert_eq!(chat_entries[0].0, 0);
    assert_eq!(chat_entries[0].1.content, "first");
    assert_eq!(chat_entries[1].0, 1);
    assert_eq!(chat_entries[1].1.content, "second");
    assert_eq!(db.next_chat_seq().expect("next_chat_seq"), 2);
}

#[test]
fn player_table_distinguishes_full_32_byte_pubkeys_and_world_pos_keys_support_full_i64() {
    let dir = tempdir().expect("tempdir");
    let db = StorageDatabase::open(dir.path().join("keys.redb")).expect("open db");

    // Identical first 16 bytes (prefix collision!), differing only in final byte.
    let mut pubkey_a: PlayerPubkey = [0xAA; PLAYER_PUBKEY_LEN];
    let mut pubkey_b: PlayerPubkey = [0xAA; PLAYER_PUBKEY_LEN];
    pubkey_a[31] = 0x01;
    pubkey_b[31] = 0x02;

    let player_a = sample_player(100, 90.0);
    let player_b = sample_player(-500, 42.5);
    db.write_player(pubkey_a, &player_a).expect("write a");
    db.write_player(pubkey_b, &player_b).expect("write b");

    assert_eq!(db.load_player(pubkey_a).expect("load a"), Some(player_a));
    assert_eq!(db.load_player(pubkey_b).expect("load b"), Some(player_b));

    let extreme_pos = WorldPos {
        x: i64::MAX - 17,
        y: i64::MIN + 23,
        z: 9_000_000_000_000,
    };
    let script = ScriptRecord {
        id: 1,
        pos: extreme_pos,
        chip: ComputeChip::RadiationHardenedAi,
        editor_buffer: b"def tick(): pass".to_vec(),
        program: ScriptProgram::Python(PythonSource {
            source_text: "def tick(): pass".to_owned(),
        }),
        disk_pages: Vec::new(),
        running: true,
    };
    db.write_script(world_pos_key(extreme_pos), &script)
        .expect("write extreme script");
    let scripts = db.load_scripts().expect("load scripts");
    assert_eq!(scripts.len(), 1);
    assert_eq!(scripts[0].1.pos, extreme_pos);
}

#[test]
fn chat_ring_pruning_preserves_monotonic_order_across_same_ms_and_restarts() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("chat.redb");
    let policy = StorageBatchPolicy {
        max_dirty_chunks: 100,
        flush_interval_seconds: 5,
        max_chat_history: 5,
    };

    let sender_a = [1u8; PLAYER_PUBKEY_LEN];
    let sender_b = [2u8; PLAYER_PUBKEY_LEN];

    {
        let db = StorageDatabase::open_with_policy(&path, policy).expect("open db");
        // Five concurrent messages in the exact same millisecond must not collide.
        for idx in 0..4_u64 {
            let seq = db
                .append_chat(&ChatRecord {
                    unix_ms: 1_700_000_000_000,
                    sender_pubkey: if idx % 2 == 0 { sender_a } else { sender_b },
                    sender_name: format!("user-{}", idx % 2),
                    content: format!("msg-{idx}"),
                })
                .expect("append chat");
            assert_eq!(seq, idx);
        }
    }

    // Reopen after restart and append 5 more messages -> ring prunes oldest 4, keeps seq 4..=8.
    let db = StorageDatabase::open_with_policy(&path, policy).expect("reopen db");
    for idx in 4..9_u64 {
        let seq = db
            .append_chat(&ChatRecord {
                unix_ms: 1_700_000_000_000,
                sender_pubkey: sender_a,
                sender_name: "user-0".to_owned(),
                content: format!("msg-{idx}"),
            })
            .expect("append post-restart chat");
        assert_eq!(seq, idx);
    }

    assert_eq!(db.next_chat_seq().expect("next_chat_seq"), 9);
    let entries = db.load_chat_entries(100).expect("load chat entries");
    let seqs: Vec<u64> = entries.iter().map(|(seq, _)| *seq).collect();
    let contents: Vec<&str> = entries.iter().map(|(_, c)| c.content.as_str()).collect();
    assert_eq!(seqs, vec![4, 5, 6, 7, 8]);
    assert_eq!(contents, vec!["msg-4", "msg-5", "msg-6", "msg-7", "msg-8"]);
}

#[test]
fn schema_three_chunk_bytes_decode_without_rewriting_the_record() {
    // The schema 3 bundle encodes these eight fields in order, with the
    // four optional physical slabs represented by independent RLE streams.
    let coord = ChunkCoord { x: -2, y: 17, z: 9 };
    let local = LocalPos::new(3, 4, 5);
    let water = Voxel::new(0, 5, 127, 281.5, 98_240.);
    let mut chunk = ChunkData::new(coord);
    chunk.set(local, water);
    let ext = chunk.ext.as_ref().unwrap();
    let wire = bitcode::encode(&(
        1_u8,
        coord,
        rle_encode_u16(chunk.material.as_slice()),
        Some((
            rle_encode_u16(&ext.fluid_type),
            rle_encode_u8(&ext.fluid_level),
            rle_encode_u16(&ext.temperature),
            rle_encode_u16(&ext.pressure),
        )),
        vec![(local, 123.5_f32)],
        vec![(local, BlockEntity::Sign("north gate".into()))],
        Vec::<(LocalPos, CropStateRecord)>::new(),
        Vec::<(LocalPos, SoilStateRecord)>::new(),
    ));
    let saved = ChunkRecord {
        coord,
        compressed_chunk: zstd::bulk::compress(&wire, 3).unwrap(),
    };
    let chunk = decode_chunk_bundle(&saved).unwrap().chunk;
    assert_eq!(chunk.get(local), water);
    assert!((chunk.latent_heat_j(local) - 123.5).abs() < f32::EPSILON);
    assert_eq!(
        chunk.get_block_entity(local),
        Some(&BlockEntity::Sign("north gate".into()))
    );
    let packed = cosmos_voxel::packed::PackedChunk::from(&chunk);
    let fresh =
        cosmos_storage::encode_packed_chunk(coord, std::sync::Arc::new(packed), None).unwrap();
    assert_eq!(decode_chunk_bundle(&fresh).unwrap().chunk, chunk);
}

#[test]
#[allow(clippy::too_many_lines)]
fn rle_and_zstd_round_trip_full_chunk_bundle_and_compress_uniform_chunks() {
    // 1. Uniform chunk compresses to a handful of bytes.
    let mut uniform = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
    uniform.fill_material(7);
    let encoded_uniform = encode_chunk_bundle(&uniform, None).expect("encode uniform");
    assert!(
        encoded_uniform.compressed_chunk.len() < 128,
        "expected uniform RLE+zstd chunk < 128 bytes, got {}",
        encoded_uniform.compressed_chunk.len()
    );
    let decoded_uniform = decode_chunk_bundle(&encoded_uniform).expect("decode uniform");
    assert_eq!(decoded_uniform.chunk, uniform);

    // 2. Complex chunk with ext, latent_heat_j, ChunkBlockEntities, and ChunkAgriData round-trips.
    let coord = ChunkCoord { x: -3, y: 4, z: 9 };
    let mut chunk = ChunkData::new(coord);
    for z in 0..32u8 {
        for y in 0..8u8 {
            for x in 0..32u8 {
                let material = if (x + y + z) % 5 == 0 { 3 } else { 1 };
                let fluid_type = if y < 3 { 5 } else { 0 };
                let fluid_level = if y < 3 { 200 } else { 0 };
                let v = Voxel::new(
                    material,
                    fluid_type,
                    fluid_level,
                    290.0 + f32::from(x),
                    f32::mul_add(f32::from(z), 16.0, 1000.0),
                );
                chunk.set(LocalPos::new(x, y, z), v);
            }
        }
    }

    chunk.set_latent_heat_j(LocalPos::new(2, 3, 4), 14_250.5);
    chunk.set_latent_heat_j(LocalPos::new(30, 1, 29), -8_120.25);

    chunk.insert_block_entity(
        LocalPos::new(4, 5, 6),
        BlockEntity::Sign("Airlock B".to_owned()),
    );
    chunk.insert_block_entity(
        LocalPos::new(8, 9, 10),
        BlockEntity::Machine(BlockEntityMachineState {
            material: 12,
            recipe: Some(4),
            progress: 17,
            input_buffer: vec![ItemStack {
                item: 2,
                count: 5,
                durability: None,
            }],
            output_buffer: vec![],
            powered: true,
            temperature_k: 850.5,
        }),
    );
    chunk.insert_block_entity(
        LocalPos::new(11, 12, 13),
        BlockEntity::Composite(Box::new(CompositeBlockEntity {
            processor: Some(ScriptState {
                id: 99,
                chip: ComputeChip::CryoCompute,
                editor_buffer: b"def tick():\n    pass\n".to_vec(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: "def tick():\n    pass\n".to_owned(),
                }),
                disk_pages: vec![],
                running: true,
            }),
            mechanical: Some(BlockEntityMechanicalState {
                kind: BlockEntityMechanicalKind::Piston { max_extension_m: 4 },
                signal_input: 15,
                current_value: 2.5,
                target_value: 4.0,
            }),
            market_terminal: Some(MarketTerminalState {
                owner_pubkey: Some([9u8; PLAYER_PUBKEY_LEN]),
                orders: vec![],
                escrow_currency: 250,
            }),
            ..CompositeBlockEntity::default()
        })),
    );

    let mut agri = ChunkAgriRecord::default();
    agri.crops.insert(
        LocalPos::new(15, 8, 16),
        CropStateRecord {
            crop_id: 0,
            resting_material: 4,
            stage: 2,
            progress: 45,
            water_deficit: 0.1,
            nutrient_deficit: 0.05,
            harvestable: false,
        },
    );
    agri.soils.insert(
        LocalPos::new(15, 7, 16),
        SoilStateRecord {
            moisture: 0.75,
            nutrient: 0.82,
        },
    );

    let encoded = encode_chunk_bundle(&chunk, Some(&agri)).expect("encode complex chunk");
    let decoded = decode_chunk_bundle(&encoded).expect("decode complex chunk");

    assert_eq!(decoded.chunk, chunk);
    assert_eq!(decoded.agri, agri);

    // 3. Direct RLE edge cases (checkerboard literals + extended runs + invalid input rejection).
    let alternating: Vec<u16> = (0..CHUNK_VOLUME)
        .map(|i| u16::try_from(i % 2).expect("mod 2 fits u16"))
        .collect();
    assert_eq!(
        rle_decode_u16(&rle_encode_u16(&alternating), CHUNK_VOLUME).expect("rle u16 roundtrip"),
        alternating
    );
    let alternating_u8: Vec<u8> = (0..CHUNK_VOLUME)
        .map(|i| u8::try_from(i % 251).expect("mod 251 fits u8"))
        .collect();
    assert_eq!(
        rle_decode_u8(&rle_encode_u8(&alternating_u8), CHUNK_VOLUME).expect("rle u8 roundtrip"),
        alternating_u8
    );
    assert!(matches!(
        rle_decode_u16(&[0x00], 1),
        Err(CodecError::InvalidRle(_))
    ));
    assert!(matches!(
        decode_chunk_bundle(&ChunkRecord {
            coord,
            compressed_chunk: vec![0xDE, 0xAD, 0xBE, 0xEF],
        }),
        Err(CodecError::Zstd(_))
    ));

    // Reject non-finite f32 in latent_heat_j fail-fast.
    let mut bad_chunk = uniform;
    bad_chunk.latent_heat_j = Some(std::iter::once((LocalPos::new(0, 0, 0), f32::NAN)).collect());
    let bad_bundle = encode_chunk_bundle(&bad_chunk, None).expect("encode nan");
    assert!(matches!(
        decode_chunk_bundle(&bad_bundle),
        Err(CodecError::BitcodeDecode(_))
    ));
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn simulated_crash_drop_recovers_exact_blake3_world_hash_from_checkpoint_and_wal() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("crash_recovery.redb");

    let expected_hash;
    let expected_event_count;

    {
        let db = StorageDatabase::open(&db_path).expect("open db");
        let policy = StorageBatchPolicy {
            max_dirty_chunks: 100,
            flush_interval_seconds: 60,
            max_chat_history: 100_000,
        };
        let (facade, worker_handle) = StorageWorker::spawn(db.clone(), policy, 32);

        // Build checkpoint state at world_tick = 10.
        let mut live = RecoveredWorld {
            world_tick: 10,
            ..RecoveredWorld::default()
        };
        let c0 = ChunkCoord { x: 0, y: 0, z: 0 };
        let c1 = ChunkCoord { x: -1, y: 1, z: -2 };
        let mut chunk0 = ChunkData::new(c0);
        chunk0.fill_material(2);
        let mut chunk1 = ChunkData::new(c1);
        chunk1.set(
            LocalPos::new(3, 4, 5),
            Voxel::new(5, 0, 0, 310.0, 101_325.0),
        );
        let _ = live.world.insert_chunk(chunk0.clone());
        let _ = live.world.insert_chunk(chunk1.clone());

        let dirty0 = DirtyChunk {
            record: encode_chunk_bundle(&chunk0, None).expect("encode c0"),
        };
        let dirty1 = DirtyChunk {
            record: encode_chunk_bundle(&chunk1, None).expect("encode c1"),
        };
        facade
            .commit_checkpoint(10, vec![dirty0, dirty1])
            .await
            .expect("commit checkpoint");
        facade.flush().await.expect("flush checkpoint");

        // Now advance ticks 11..=15 in memory AND append WAL events without flushing chunks!
        let events = vec![
            WorldEvent {
                tick: 11,
                kind: WorldEventKind::SetVoxel {
                    pos: WorldPos { x: 4, y: 8, z: 12 },
                    material: 9,
                    fluid_type: 0,
                    fluid_level: 0,
                    temperature_k: 450.0,
                    pressure_pa: 1200.0,
                },
            },
            WorldEvent {
                tick: 12,
                kind: WorldEventKind::SetLatentHeat {
                    pos: WorldPos { x: 4, y: 8, z: 12 },
                    joules: 3_500.0,
                },
            },
            WorldEvent {
                tick: 13,
                kind: WorldEventKind::SetBlockEntity {
                    pos: WorldPos { x: 5, y: 8, z: 12 },
                    entity: BlockEntity::Container(Inventory::new(27)),
                },
            },
            WorldEvent {
                tick: 14,
                kind: WorldEventKind::SetAgriState {
                    pos: WorldPos {
                        x: -20,
                        y: 35,
                        z: -40,
                    },
                    crop: Some(CropStateRecord {
                        crop_id: 1,
                        resting_material: 3,
                        stage: 1,
                        progress: 12,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: false,
                    }),
                    soil: Some(SoilStateRecord {
                        moisture: 0.9,
                        nutrient: 0.85,
                    }),
                },
            },
            WorldEvent {
                tick: 15,
                kind: WorldEventKind::ClearVoxel {
                    pos: WorldPos { x: 1, y: 1, z: 1 },
                },
            },
            WorldEvent {
                tick: 15,
                kind: WorldEventKind::TickAdvance { world_tick: 15 },
            },
        ];
        expected_event_count = events.len();
        for ev in &events {
            live.apply_event(ev);
        }
        expected_hash = live.world_hash();

        // Enqueue dirty chunks that remain buffered (below max_dirty_chunks & flush_interval)
        // while WAL events are persisted durably to EVENT_TABLE.
        let modified_chunk = live.world.get_chunk(c0).expect("modified c0");
        facade
            .enqueue_dirty_chunk(encode_chunk_bundle(modified_chunk, None).expect("encode dirty"))
            .await
            .expect("enqueue dirty chunk");
        facade.enqueue_events(events).await.expect("enqueue events");
        facade.flush_wal().await.expect("flush wal");

        // Confirm CHUNK_TABLE still holds checkpoint tick 10 (dirty chunk was NOT flushed).
        assert_eq!(db.world_tick().expect("world tick"), 10);
        let ckpt_c0 = db
            .load_chunk_bundle(c0)
            .expect("load ckpt c0")
            .expect("ckpt c0 exists");
        assert_eq!(ckpt_c0.chunk.get(LocalPos::new(4, 8, 12)).material, 2);

        // Simulate abrupt crash: abort worker without graceful chunk flush!
        worker_handle.abort();
        let _ = worker_handle.await;
        drop(facade);
        drop(db);
    }

    // Startup after crash: reopen DB and replay EVENT_TABLE on top of checkpoint.
    let reopened = StorageDatabase::open(&db_path).expect("reopen after crash");
    let recovered = reopened
        .recover_world_async()
        .await
        .expect("recover world via spawn_blocking");

    assert_eq!(recovered.world_tick, 15);
    assert_eq!(recovered.replayed_events, expected_event_count);
    assert_eq!(recovered.world_hash(), expected_hash);
}

#[tokio::test]
async fn storage_worker_executes_and_flushes_cleanly_on_shutdown() {
    let dir = tempdir().expect("tempdir");
    let db = StorageDatabase::open(dir.path().join("worker.redb")).expect("open db");
    let (facade, handle) = StorageWorker::spawn(db.clone(), StorageBatchPolicy::default(), 16);

    let mut chunk = ChunkData::new(ChunkCoord { x: 2, y: 0, z: -1 });
    chunk.fill_material(11);
    let record = encode_chunk_bundle(&chunk, None).expect("encode chunk");
    let pubkey = [0x42u8; PLAYER_PUBKEY_LEN];
    let player = sample_player(77, 100.0);

    facade
        .enqueue_dirty_chunk(record)
        .await
        .expect("enqueue chunk");
    facade
        .enqueue_player(pubkey, player.clone())
        .await
        .expect("enqueue player");
    facade
        .append_chat(ChatRecord {
            unix_ms: 999,
            sender_pubkey: pubkey,
            sender_name: "pilot".to_owned(),
            content: "launch".to_owned(),
        })
        .await
        .expect("append chat");

    // Drop sender -> worker must flush buffered chunks before exiting.
    drop(facade);
    handle
        .await
        .expect("worker join")
        .expect("worker exits cleanly");

    let loaded_chunk = db
        .load_chunk_bundle_async(ChunkCoord { x: 2, y: 0, z: -1 })
        .await
        .expect("load chunk async")
        .expect("chunk stored");
    assert_eq!(loaded_chunk.chunk, chunk);
    assert_eq!(db.load_player(pubkey).expect("load player"), Some(player));
    let chat = db.load_chat_history(10).expect("load chat");
    assert_eq!(chat.len(), 1);
    assert_eq!(chat[0].content, "launch");
}

#[test]
fn database_round_trips_creatures_machines_and_placed_voxels() {
    use cosmos_core::actor::{ActorPose, ActorProfile, MovementProfile, SensorProfile};
    use cosmos_core::creature::BodyVariation;
    use cosmos_core::direction::Direction;
    use cosmos_storage::{CreatureNeedsRecord, CreatureRecord, MachineRecord};

    let dir = tempdir().expect("tempdir");
    let db = StorageDatabase::open(dir.path().join("entities.redb")).expect("open db");

    let creatures = vec![CreatureRecord {
        id: 5,
        species_name: "wolf".into(),
        pose: ActorPose {
            position: WorldPos { x: 1, y: 2, z: 3 },
            facing: Direction::PosX,
            eye_height: 1.0,
        },
        profile: ActorProfile {
            movement: MovementProfile {
                speed: 4.0,
                can_translate: true,
                can_step_over_solids: true,
            },
            sensors: SensorProfile {
                sight_range: 16.0,
                interaction_range: 2.0,
            },
        },
        material: 7,
        home: WorldPos { x: 1, y: 2, z: 3 },
        health: 18.0,
        needs: CreatureNeedsRecord {
            hunger_milli: 250,
            thirst_milli: 125,
            fear_milli: 50,
            fatigue_milli: 375,
        },
        patrol_index: 4,
        variation: BodyVariation {
            color_jitter: 0.2,
            size_scale: [0.9, 1.1],
        },
    }];
    db.replace_creatures(&creatures).expect("write creatures");
    assert_eq!(db.load_creatures().expect("load creatures"), creatures);

    let machines = vec![MachineRecord {
        pos: WorldPos { x: 3, y: -2, z: 9 },
        material: 6,
        recipe: Some(1),
        progress: 99,
        input_buffer: vec![ItemStack {
            item: 8,
            count: 1,
            durability: None,
        }],
        output_buffer: vec![ItemStack {
            item: 3,
            count: 2,
            durability: None,
        }],
        powered: true,
        temperature: 901,
    }];
    db.replace_machines(&machines).expect("write machines");
    assert_eq!(db.load_machines().expect("load machines"), machines);

    let positions = vec![
        WorldPos { x: 4, y: 5, z: 6 },
        WorldPos {
            x: -3_000_000_000_000,
            y: 9,
            z: 1,
        },
    ];
    db.replace_placed_voxels(&positions)
        .expect("write placed voxels");
    let mut loaded = db.load_placed_voxels().expect("load placed voxels");
    loaded.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
    let mut expected = positions;
    expected.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
    assert_eq!(loaded, expected);
}

#[test]
fn terrain_checkpoint_preserves_motion_and_ownership_with_the_grid() {
    use cosmos_core::terrain::{FallingBody, FallingPose, FallingTerrain, TerrainCell};
    let temp = tempdir().unwrap();
    let path = temp.path().join("world.redb");
    let origin = WorldPos { x: 0, y: 0, z: 0 };
    let cell = TerrainCell {
        pos: origin,
        voxel: Voxel::solid(6)
            .with_fluid(1, 2)
            .with_temperature_kelvin(317.5)
            .with_pressure_pascal(102_000.0),
        latent_heat_j: 12.5,
        placed: true,
    };
    let mut falling = FallingTerrain {
        last_id: 7,
        bodies: vec![FallingBody {
            origin,
            pose: FallingPose {
                id: 7,
                previous_position_m: [1.5, 3., -1.],
                position_m: [1.4, 3., -1.],
                velocity_m_s: [-2.0, 0., 0.],
            },
            center_of_mass_m: [0.5; 3],
            cells: [cell].into(),
        }],
    };
    let mut chunk = ChunkData::new(origin.to_chunk_and_local().0);
    let encode = |c: &ChunkData| DirtyChunk {
        record: encode_chunk_bundle(c, None).unwrap(),
    };
    let db = StorageDatabase::open(&path).unwrap();
    assert_eq!(
        db.load_falling_terrain().unwrap(),
        FallingTerrain::default()
    );
    db.replace_placed_voxels(&[origin]).unwrap();
    db.write_terrain(4, &[encode(&chunk)], &[], &falling, 0)
        .unwrap();
    let checkpoint = db.recover_world().unwrap();
    assert_eq!(checkpoint.falling, falling);
    assert_eq!(checkpoint.world.get_voxel(origin), Voxel::VACUUM);
    assert_eq!(
        db.load_placed_voxels().unwrap(),
        [] as [cosmos_core::coord::WorldPos; 0]
    );
    let mut invalid = falling.clone();
    for cells in [
        vec![cell, cell],
        vec![TerrainCell {
            pos: WorldPos { x: 1, ..origin },
            ..cell
        }],
        vec![TerrainCell {
            pos: WorldPos { x: -1, ..origin },
            ..cell
        }],
    ] {
        invalid.bodies[0].cells = cells.into();
        db.write_terrain(4, &[], &[], &invalid, 0).unwrap();
        assert!(matches!(
            db.load_falling_terrain(),
            Err(StorageError::Serialization(_))
        ));
    }
    falling.bodies[0].pose.position_m[0] = 1.25;
    db.write_terrain(5, &[], &[], &falling, 0).unwrap();
    drop(db);
    let db = StorageDatabase::open(&path).unwrap();
    let later = db.recover_world().unwrap();
    assert_eq!(later.falling, falling);
    assert_ne!(later.world_hash(), checkpoint.world_hash());
    falling.bodies.clear();
    let local = origin.to_chunk_and_local().1;
    chunk.set(local, cell.voxel);
    chunk.set_latent_heat_j(local, cell.latent_heat_j);
    db.append_event(&WorldEvent {
        tick: 5,
        kind: WorldEventKind::ClearVoxel { pos: origin },
    })
    .unwrap();
    let prior = db.next_event_seq().unwrap();
    db.write_terrain(6, &[encode(&chunk)], &[origin], &falling, 2)
        .unwrap();
    assert_eq!(db.next_event_seq().unwrap(), prior + 2);
    assert_eq!(db.checkpoint_event_seq().unwrap(), prior + 2);
    drop(db);
    let db = StorageDatabase::open(&path).unwrap();
    let landed = db.recover_world().unwrap();
    assert_eq!(landed.falling, falling);
    assert_eq!(landed.world_tick, 6);
    assert_eq!(landed.replayed_events, 0);
    assert_eq!(landed.world.get_voxel(origin), cell.voxel);
    assert_eq!(
        landed.world.latent_heat_j(origin).to_bits(),
        cell.latent_heat_j.to_bits()
    );
    assert_eq!(db.load_placed_voxels().unwrap(), [origin]);
}

#[test]
fn damaged_motion_is_not_a_legacy_save() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("world.redb");
    drop(StorageDatabase::open(&path).unwrap());
    {
        let raw = Database::create(&path).unwrap();
        let write = raw.begin_write().unwrap();
        write
            .open_table(cosmos_storage::migrations::FALLING_TABLE)
            .unwrap()
            .insert(1u64, &[255u8][..])
            .unwrap();
        write.commit().unwrap();
    }
    let db = StorageDatabase::open(&path).unwrap();
    assert!(matches!(
        db.load_falling_terrain(),
        Err(StorageError::Serialization(_))
    ));
}

#[test]
fn v3_world_without_motion_retains_its_cells_and_ownership() {
    use cosmos_storage::migrations::{CHUNK_TABLE, META_WORLD_TICK, PLACED_VOXEL_TABLE};
    let temp = tempdir().unwrap();
    let path = temp.path().join("old.redb");
    let pos = WorldPos {
        x: -38,
        y: 23,
        z: 128,
    };
    let (coord, local) = pos.to_chunk_and_local();
    let mut chunk = ChunkData::new(coord);
    let block = Voxel::solid(6).with_temperature_kelvin(287.5);
    chunk.set(local, block);
    chunk.set_latent_heat_j(local, 0.125);
    let record = encode_chunk_bundle(&chunk, None).unwrap();
    {
        let db = Database::create(&path).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut meta = txn.open_table(META_TABLE).unwrap();
            meta.insert(META_SCHEMA_VERSION, 3u64.to_le_bytes().as_slice())
                .unwrap();
            meta.insert(META_WORLD_TICK, 91u64.to_le_bytes().as_slice())
                .unwrap();
        }
        txn.open_table(CHUNK_TABLE)
            .unwrap()
            .insert(
                cosmos_storage::chunk_coord_key(coord),
                record.compressed_chunk.as_slice(),
            )
            .unwrap();
        txn.open_table(PLACED_VOXEL_TABLE)
            .unwrap()
            .insert(world_pos_key(pos), &[1u8][..])
            .unwrap();
        txn.commit().unwrap();
    }
    let db = StorageDatabase::open(&path).unwrap();
    let old = db.recover_world().unwrap();
    assert_eq!(db.schema_version().unwrap(), CURRENT_SCHEMA_VERSION);
    assert_eq!(old.world_tick, 91);
    assert_eq!(old.world.get_voxel(pos), block);
    assert_eq!(old.world.latent_heat_j(pos).to_bits(), 0.125_f32.to_bits());
    assert_eq!(db.load_placed_voxels().unwrap(), [pos]);
    assert_eq!(
        old.falling.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(old.falling.last_id, 0);
}
