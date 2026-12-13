//! Comprehensive tests for `ChunkExtData`, sparse `ChunkBlockEntities`,
//! `ChunkPool` buffer recycling, 512-bit L1 dirty masks, and persistence-backed
//! chunk eviction without unbounded RAM growth.

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::{Inventory, ItemStack};
use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};
use cosmos_core::voxel::{
    DEFAULT_TEMPERATURE_KELVIN, MaterialId, Voxel, encode_pressure_pascal,
    encode_temperature_kelvin,
};
use cosmos_voxel::{
    BlockEntity, BlockEntityCodecError, ChunkBlockEntities, ChunkBlockEntitiesRecord, ChunkData,
    ChunkExtData, ChunkPersistenceSink, ChunkPool, CompositeBlockEntity,
    DEFAULT_CHUNK_POOL_CAPACITY, DEFAULT_PRESSURE_PASCAL, DEFAULT_VIEW_RADIUS_CHUNKS, EvictOutcome,
    L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1_TOTAL_SUBBLOCKS, MachineState, MarketOrder, MarketOrderKind,
    MarketTerminalState, MechanicalKind, MechanicalState, ScriptDiskPage, ScriptState, VoxelWorld,
    decode_block_entities, encode_block_entities, l1_clear_dirty, l1_count_dirty, l1_is_dirty,
    l1_is_empty, l1_iter_dirty_indices, l1_leaf_index, l1_merge, l1_root_index, l1_set_dirty,
    sphere_chunk_capacity,
};
use rustc_hash::FxHashMap;

const fn make_test_voxel(material: MaterialId) -> Voxel {
    Voxel::solid(material)
}

fn sample_block_entities() -> Vec<(LocalPos, BlockEntity)> {
    let container = BlockEntity::Container(Inventory::default_player());
    let processor = BlockEntity::Processor(ScriptState {
        id: 42,
        chip: ComputeChip::CryoCompute,
        editor_buffer: b"def tick():\n    pass\n".to_vec(),
        program: ScriptProgram::Python(PythonSource {
            source_text: "def tick():\n    pass\n".to_owned(),
        }),
        disk_pages: vec![ScriptDiskPage {
            addr: 0,
            data: vec![1, 2, 3, 4],
        }],
        running: true,
    });
    let machine = BlockEntity::Machine(MachineState {
        material: 14,
        recipe: Some(3),
        progress: 17,
        input_buffer: vec![ItemStack {
            item: 2,
            count: 8,
            durability: None,
        }],
        output_buffer: vec![ItemStack {
            item: 9,
            count: 1,
            durability: Some(64),
        }],
        powered: true,
        temperature_k: 1_273.15,
    });
    let mechanical = BlockEntity::Mechanical(MechanicalState {
        kind: MechanicalKind::Motor {
            max_angular_velocity_rad_per_s: 12.5,
        },
        signal_input: 15,
        current_value: 6.25,
        target_value: 12.5,
    });
    let market = BlockEntity::MarketTerminal(MarketTerminalState {
        owner_pubkey: Some([0xAB; 32]),
        orders: vec![MarketOrder {
            order_id: 99,
            owner_pubkey: [0xCD; 32],
            kind: MarketOrderKind::Sell,
            item: ItemStack {
                item: 7,
                count: 32,
                durability: None,
            },
            unit_price: 25,
        }],
        escrow_currency: 1_000,
    });
    let sign = BlockEntity::Sign("sector-7 airlock".to_owned());
    let composite = BlockEntity::Composite(Box::new(CompositeBlockEntity {
        processor: Some(ScriptState {
            id: 77,
            chip: ComputeChip::SiliconControl,
            editor_buffer: Vec::new(),
            program: ScriptProgram::Wasm(WasmComponent {
                component_bytes: vec![0x00, 0x61, 0x73, 0x6D],
            }),
            disk_pages: Vec::new(),
            running: false,
        }),
        machine: Some(MachineState {
            material: 18,
            recipe: None,
            progress: 0,
            input_buffer: Vec::new(),
            output_buffer: Vec::new(),
            powered: false,
            temperature_k: 293.15,
        }),
        sign: Some("smart smelter".to_owned()),
        ..CompositeBlockEntity::default()
    }));

    vec![
        (LocalPos::new(1, 2, 3), container),
        (LocalPos::new(4, 5, 6), processor),
        (LocalPos::new(7, 8, 9), machine),
        (LocalPos::new(10, 11, 12), mechanical),
        (LocalPos::new(13, 14, 15), market),
        (LocalPos::new(16, 17, 18), sign),
        (LocalPos::new(30, 31, 30), composite),
    ]
}

#[test]
fn chunk_ext_data_supports_u16_fluid_ids_and_si_fixed_point_defaults() {
    let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
    let pos = LocalPos::new(3, 7, 11);

    assert!(chunk.ext.is_none());
    assert!((chunk.temperature_kelvin(pos) - DEFAULT_TEMPERATURE_KELVIN).abs() < 0.0625);
    assert!((chunk.pressure_pascal(pos) - 0.0).abs() < f32::EPSILON);

    let ext_default = ChunkExtData::new_default_boxed();
    assert!(ext_default.is_all_default());
    assert_eq!(
        ext_default.temperature[0],
        encode_temperature_kelvin(DEFAULT_TEMPERATURE_KELVIN)
    );
    assert_eq!(
        ext_default.pressure[0],
        encode_pressure_pascal(DEFAULT_PRESSURE_PASCAL)
    );

    // Fluid MaterialId > u8::MAX works cleanly.
    let exotic_fluid: MaterialId = 512;
    chunk.set_fluid(pos, exotic_fluid, 200);
    assert!(chunk.ext.is_some());
    assert_eq!(chunk.fluid_type(pos), exotic_fluid);
    assert_eq!(chunk.fluid_level(pos), 200);

    // SI temperature & pressure quantization accuracy (0.0625 K, 16 Pa).
    chunk.set_temperature_kelvin(pos, 1_523.75);
    chunk.set_pressure_pascal(pos, 101_325.0);
    assert!((chunk.temperature_kelvin(pos) - 1_523.75).abs() <= 0.0625);
    assert!((chunk.pressure_pascal(pos) - 101_325.0).abs() <= 16.0);

    // High-pressure ceiling saturates cleanly without overflow.
    chunk.set_pressure_pascal(pos, 5_000_000.0);
    assert_eq!(
        chunk.ext.as_deref().expect("ext allocated").pressure[pos.to_index()],
        u16::MAX
    );

    // Resetting back to defaults reclaims the extension slab.
    chunk.set_fluid(pos, 0, 0);
    chunk.set_temperature_kelvin(pos, DEFAULT_TEMPERATURE_KELVIN);
    chunk.set_pressure_pascal(pos, 0.0);
    assert!(chunk.ext.is_none());
}

#[test]
fn sparse_latent_heat_accumulates_and_reclaims_map_when_zeroed() {
    let mut chunk = ChunkData::new(ChunkCoord { x: 1, y: -2, z: 3 });
    let p_a = LocalPos::new(10, 4, 2);
    let p_b = LocalPos::new(0, 0, 0);

    assert!(!chunk.has_latent_heat());
    assert_eq!(chunk.latent_heat_j(p_a), 0.0);

    // Melting accumulation (+) and freezing accumulation (-).
    let rem = chunk.add_latent_heat_j(p_a, 12_500.5);
    assert!((rem - 12_500.5).abs() < 1e-4);
    let rem2 = chunk.add_latent_heat_j(p_b, -3_200.25);
    assert!((rem2 + 3_200.25).abs() < 1e-4);
    assert!(chunk.has_latent_heat());

    // Entries are deterministically sorted by LocalPos::to_index().
    let entries = chunk.latent_heat_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, p_b);
    assert_eq!(entries[1].0, p_a);

    // Zeroing both entries reclaims the sparse map.
    chunk.set_latent_heat_j(p_a, 0.0);
    assert!(chunk.has_latent_heat());
    chunk.add_latent_heat_j(p_b, 3_200.25);
    assert!(!chunk.has_latent_heat());
    assert!(chunk.latent_heat_j.is_none());
}

#[test]
fn l1_dirty_mask_matches_s64_indexing_for_all_32768_voxels() {
    // Exact formulas from render/src/s64/mod.rs:265-277.
    let ref_root = |local: LocalPos| {
        (usize::from(local.x) / 16)
            + (usize::from(local.y) / 16) * 2
            + (usize::from(local.z) / 16) * 4
    };
    let ref_leaf = |local: LocalPos| {
        ((usize::from(local.x) % 16) / 4)
            + (((usize::from(local.y) % 16) / 4) * 4)
            + (((usize::from(local.z) % 16) / 4) * 16)
    };

    let chunk_size_u8 = u8::try_from(CHUNK_SIZE).expect("CHUNK_SIZE fits in u8");
    let mut mask = L1_DIRTY_EMPTY;
    for z in 0..chunk_size_u8 {
        for y in 0..chunk_size_u8 {
            for x in 0..chunk_size_u8 {
                let local = LocalPos::new(x, y, z);
                assert_eq!(l1_root_index(local), ref_root(local));
                assert_eq!(l1_leaf_index(local), ref_leaf(local));
                l1_set_dirty(&mut mask, local);
            }
        }
    }

    assert_eq!(mask, L1_DIRTY_ALL);
    assert_eq!(l1_count_dirty(&mask) as usize, L1_TOTAL_SUBBLOCKS);
    assert_eq!(l1_iter_dirty_indices(&mask).count(), L1_TOTAL_SUBBLOCKS);
}

#[test]
fn l1_dirty_mask_set_clear_merge_and_chunk_tracking() {
    let mut mask_a = L1_DIRTY_EMPTY;
    let mut mask_b = L1_DIRTY_EMPTY;
    let p1 = LocalPos::new(1, 2, 3);
    let p1_same_block = LocalPos::new(3, 0, 1);
    let p2 = LocalPos::new(31, 31, 31);

    assert!(l1_is_empty(&mask_a));
    l1_set_dirty(&mut mask_a, p1);
    assert!(l1_is_dirty(&mask_a, p1));
    assert!(l1_is_dirty(&mask_a, p1_same_block));
    assert!(!l1_is_dirty(&mask_a, p2));
    assert_eq!(l1_count_dirty(&mask_a), 1);

    l1_set_dirty(&mut mask_b, p2);
    l1_merge(&mut mask_a, &mask_b);
    assert_eq!(l1_count_dirty(&mask_a), 2);
    assert!(l1_is_dirty(&mask_a, p2));

    l1_clear_dirty(&mut mask_a, p1);
    assert!(!l1_is_dirty(&mask_a, p1));
    assert_eq!(l1_count_dirty(&mask_a), 1);

    // ChunkData tracks its own L1 dirty mask on voxel edits.
    let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
    assert!(l1_is_empty(chunk.l1_dirty_mask()));
    chunk.set(p2, make_test_voxel(5));
    assert_eq!(l1_count_dirty(chunk.l1_dirty_mask()), 1);
    assert!(l1_is_dirty(chunk.l1_dirty_mask(), p2));
    let taken = chunk.take_l1_dirty_mask();
    assert!(l1_is_dirty(&taken, p2));
    assert!(l1_is_empty(chunk.l1_dirty_mask()));
}

#[test]
fn block_entities_overlay_and_deterministic_bitcode_round_trip() {
    let mut chunk = ChunkData::new(ChunkCoord { x: 2, y: 0, z: -1 });
    assert!(!chunk.has_block_entities());
    assert!(chunk.block_entities().is_none());

    let samples = sample_block_entities();
    for (pos, entity) in samples.iter().rev() {
        chunk.insert_block_entity(*pos, entity.clone());
    }

    let map = chunk.block_entities().expect("overlay allocated");
    assert_eq!(map.len(), samples.len());

    // Deterministic encoding regardless of insertion order.
    let mut forward_map = ChunkBlockEntities::default();
    for (pos, entity) in &samples {
        forward_map.insert(*pos, entity.clone());
    }

    let bytes_a = encode_block_entities(map);
    let bytes_b = encode_block_entities(&forward_map);
    assert_eq!(bytes_a, bytes_b, "bitcode encoding must be order-invariant");

    let decoded = decode_block_entities(&bytes_a).expect("decode block entities");
    assert_eq!(&decoded, map);

    // Removing all entries frees the sparse map.
    for (pos, _) in &samples {
        assert!(chunk.remove_block_entity(*pos).is_some());
    }
    assert!(!chunk.has_block_entities());
    assert!(chunk.block_entities().is_none());
}

#[test]
fn block_entities_codec_rejects_out_of_bounds_and_duplicate_positions() {
    let invalid_pos = LocalPos { x: 32, y: 0, z: 0 };
    let bad_record = ChunkBlockEntitiesRecord {
        entries: vec![(invalid_pos, BlockEntity::Sign("bad".to_owned()))],
    };
    let err = decode_block_entities(&bitcode::encode(&bad_record)).unwrap_err();
    assert!(matches!(
        err,
        BlockEntityCodecError::LocalPosOutOfBounds { x: 32, y: 0, z: 0 }
    ));

    let dup_pos = LocalPos::new(1, 2, 3);
    let dup_record = ChunkBlockEntitiesRecord {
        entries: vec![
            (dup_pos, BlockEntity::Sign("first".to_owned())),
            (dup_pos, BlockEntity::Sign("second".to_owned())),
        ],
    };
    let err = decode_block_entities(&bitcode::encode(&dup_record)).unwrap_err();
    assert!(matches!(
        err,
        BlockEntityCodecError::DuplicateLocalPos { x: 1, y: 2, z: 3 }
    ));

    // Reject non-finite floating-point state in Machine, Mechanical, and Composite entries.
    let nan_machine = ChunkBlockEntitiesRecord {
        entries: vec![(
            dup_pos,
            BlockEntity::Machine(MachineState {
                material: 1,
                recipe: None,
                progress: 0,
                input_buffer: Vec::new(),
                output_buffer: Vec::new(),
                powered: false,
                temperature_k: f32::NAN,
            }),
        )],
    };
    let err = decode_block_entities(&bitcode::encode(&nan_machine)).unwrap_err();
    assert!(matches!(
        err,
        BlockEntityCodecError::NonFiniteFloat {
            field: "machine.temperature_k",
            x: 1,
            y: 2,
            z: 3,
        }
    ));

    let inf_mech = ChunkBlockEntitiesRecord {
        entries: vec![(
            dup_pos,
            BlockEntity::Composite(Box::new(CompositeBlockEntity {
                mechanical: Some(MechanicalState {
                    kind: MechanicalKind::Rotator,
                    signal_input: 0,
                    current_value: 0.0,
                    target_value: f32::INFINITY,
                }),
                ..CompositeBlockEntity::default()
            })),
        )],
    };
    let err = decode_block_entities(&bitcode::encode(&inf_mech)).unwrap_err();
    assert!(matches!(
        err,
        BlockEntityCodecError::NonFiniteFloat {
            field: "mechanical.target_value",
            x: 1,
            y: 2,
            z: 3,
        }
    ));
}

#[test]
fn chunk_pool_recycles_64kb_buffers_zeroes_on_return_and_shrinks_when_idle() {
    assert_eq!(
        sphere_chunk_capacity(DEFAULT_VIEW_RADIUS_CHUNKS),
        DEFAULT_CHUNK_POOL_CAPACITY
    );
    assert_eq!(sphere_chunk_capacity(0), 0);

    let mut pool = ChunkPool::with_preallocated(4, 8);
    assert_eq!(pool.available(), 4);
    assert_eq!(pool.stats().heap_allocations, 4);

    // Acquire a pre-allocated buffer, mutate it, record its heap address, release it.
    let mut chunk = pool.acquire_chunk(ChunkCoord { x: 1, y: 2, z: 3 });
    let ptr_first = chunk.material.as_ptr() as usize;
    chunk.fill_material(99);
    chunk.set_temperature_kelvin(LocalPos::new(1, 1, 1), 900.0);
    assert!(chunk.ext.is_some());
    pool.release_chunk(chunk);

    // Next acquire pops the exact same 64 KB buffer (zeroed) without a heap allocation.
    let recycled = pool.acquire_chunk(ChunkCoord { x: 4, y: 5, z: 6 });
    let ptr_second = recycled.material.as_ptr() as usize;
    assert_eq!(ptr_first, ptr_second, "expected exact 64 KB buffer reuse");
    assert!(
        recycled.material.iter().all(|&m| m == 0),
        "recycled buffer must be zeroed on return"
    );
    assert_eq!(pool.stats().heap_allocations, 4);
    assert_eq!(pool.stats().recycled_allocations, 2);

    // Recycled ext slab is also reset to SI defaults.
    let recycled_ext = pool.acquire_ext();
    assert!(recycled_ext.is_all_default());
    assert_eq!(pool.stats().ext_recycled_allocations, 1);
    pool.release_ext(recycled_ext);
    pool.release_chunk(recycled);

    // Grow on demand beyond pre-allocated capacity, then verify shrink on sustained low usage.
    pool.set_shrink_delay_samples(3);
    let mut active = Vec::new();
    for i in 0..8 {
        active.push(pool.acquire_chunk(ChunkCoord { x: i, y: 0, z: 0 }));
    }
    assert_eq!(pool.in_use(), 8);
    for c in active {
        pool.release_chunk(c);
    }
    assert_eq!(pool.available(), 8);
    assert_eq!(pool.in_use(), 0);

    for _ in 0..3 {
        pool.record_usage_sample();
    }
    assert!(
        pool.available() < 8,
        "pool should shrink idle buffers after sustained low usage"
    );
}

#[test]
fn world_splits_512_bit_render_dirty_from_storage_dirty() {
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // Generated/loaded chunk marks all 512 L1 render bits, NOT storage_dirty.
    let generated = world.allocate_chunk(coord);
    world.insert_chunk(generated);
    assert_eq!(world.render_dirty_mask(coord), Some(&L1_DIRTY_ALL));
    assert!(!world.is_storage_dirty(coord));

    let render_dirty = world.take_render_dirty();
    assert_eq!(render_dirty.get(&coord), Some(&L1_DIRTY_ALL));
    assert!(world.render_dirty().is_empty());

    // Single voxel edit sets ONLY 1 of 512 L1 bits AND sets storage_dirty.
    let pos = WorldPos { x: 5, y: 9, z: 13 };
    world.set_voxel(pos, make_test_voxel(3));
    let mask = *world.render_dirty_mask(coord).expect("chunk render dirty");
    assert_eq!(l1_count_dirty(&mask), 1);
    assert!(l1_is_dirty(&mask, LocalPos::new(5, 9, 13)));
    assert!(!l1_is_dirty(&mask, LocalPos::new(20, 20, 20)));
    assert!(world.is_storage_dirty(coord));

    // Taking render dirty does not clear storage dirty.
    let _ = world.take_render_dirty();
    assert!(world.is_storage_dirty(coord));

    // Taking storage dirty does not affect subsequent render dirty.
    let storage_dirty = world.take_storage_dirty();
    assert!(storage_dirty.contains(&coord));
    assert!(!world.is_storage_dirty(coord));

    // Block entity & latent heat mutations mark storage_dirty without dirtying render geometry.
    world.insert_block_entity(pos, BlockEntity::Sign("storage only".to_owned()));
    world.set_latent_heat_j(pos, 500.0);
    assert!(world.is_storage_dirty(coord));
    assert!(world.render_dirty().is_empty());
}

#[derive(Default)]
struct InMemoryChunkStore {
    persisted: FxHashMap<ChunkCoord, PersistedChunk>,
    flush_count: usize,
    fail_on_coord: Option<ChunkCoord>,
}

struct PersistedChunk {
    material: Box<[MaterialId; CHUNK_VOLUME]>,
    ext: Option<Box<ChunkExtData>>,
    latent_heat_j: Vec<(LocalPos, f32)>,
    block_entities_bytes: Vec<u8>,
}

impl ChunkPersistenceSink for InMemoryChunkStore {
    type Error = &'static str;

    fn flush_chunk(&mut self, chunk: &ChunkData) -> Result<(), Self::Error> {
        if self.fail_on_coord == Some(chunk.coord()) {
            return Err("simulated disk full");
        }
        let block_entities_bytes = chunk.block_entities().map_or_default(encode_block_entities);
        self.persisted.insert(
            chunk.coord(),
            PersistedChunk {
                material: chunk.material.clone(),
                ext: chunk.ext.as_deref().map(ChunkExtData::clone_boxed),
                latent_heat_j: chunk.latent_heat_entries(),
                block_entities_bytes,
            },
        );
        self.flush_count += 1;
        Ok(())
    }
}

impl InMemoryChunkStore {
    fn load_chunk(&self, coord: ChunkCoord, pool: &mut ChunkPool) -> Option<ChunkData> {
        let saved = self.persisted.get(&coord)?;
        let mut material = pool.acquire_material();
        material.copy_from_slice(saved.material.as_slice());
        let latent_heat_j = (!saved.latent_heat_j.is_empty())
            .then(|| saved.latent_heat_j.iter().copied().collect());
        let block_entities = (!saved.block_entities_bytes.is_empty()).then(|| {
            Box::new(
                decode_block_entities(&saved.block_entities_bytes)
                    .expect("decode persisted block entities"),
            )
        });
        Some(ChunkData::from_parts_full(
            coord,
            material,
            saved.ext.as_deref().map(ChunkExtData::clone_boxed),
            latent_heat_j,
            block_entities,
        ))
    }
}

#[test]
fn streaming_eviction_flushes_dirty_chunks_recycles_pool_and_bounds_ram() {
    let window_radius: i32 = 3;
    let max_window_chunks = usize::try_from(window_radius * 2 + 1).expect("positive window");
    let mut world = VoxelWorld::with_pool(ChunkPool::with_preallocated(max_window_chunks + 2, 16));
    let mut store = InMemoryChunkStore::default();

    let total_steps = 80;
    for step in 0..total_steps {
        let centre = ChunkCoord {
            x: step,
            y: 0,
            z: 0,
        };

        // Load chunks inside the active window (reusing persisted state if present).
        for dx in -window_radius..=window_radius {
            let coord = ChunkCoord {
                x: centre.x + dx,
                y: 0,
                z: 0,
            };
            if world.get_chunk(coord).is_none() {
                let chunk = store
                    .load_chunk(coord, world.pool_mut())
                    .unwrap_or_else(|| world.allocate_chunk(coord));
                world.insert_chunk(chunk);
            }
        }

        // Edit voxels, latent heat, and a block entity at the centre chunk every step.
        let edit_pos = centre.to_world_pos(LocalPos::new(4, 8, 12));
        let marker_material = u16::try_from(step + 10).expect("fits u16");
        let latent = f32::from(u16::try_from(step + 1).expect("fits u16")) * 100.0;
        world.set_voxel(edit_pos, make_test_voxel(marker_material));
        world.set_latent_heat_j(edit_pos, latent);
        world.insert_block_entity(edit_pos, BlockEntity::Sign(format!("milestone-{step}")));

        // Evict every chunk outside the active window — modified chunks MUST flush and evict!
        let report = world
            .evict_chunks_where(|c| (c.x - centre.x).abs() > window_radius, &mut store)
            .expect("eviction flush succeeds");

        assert!(
            world.len() <= max_window_chunks,
            "resident chunk count {} exceeded bounded window {}",
            world.len(),
            max_window_chunks
        );
        if step > window_radius {
            assert!(report.evicted_chunks >= 1);
            assert!(report.flushed_chunks >= 1);
        }
    }

    // Resident RAM remained strictly bounded, and pool recycled buffers heavily.
    assert_eq!(world.len(), max_window_chunks);
    let stats = world.pool().stats();
    assert!(
        stats.recycled_allocations >= 60,
        "expected heavy buffer recycling across 80 streaming steps, got {stats:?}"
    );
    assert!(
        stats.heap_allocations <= (max_window_chunks as u64) + 2,
        "pool should not grow unboundedly on linear streaming: {stats:?}"
    );

    // Re-entering chunk 0 restores persisted voxel, latent heat, and BlockEntity intact.
    let origin = ChunkCoord { x: 0, y: 0, z: 0 };
    assert!(world.get_chunk(origin).is_none());
    let reloaded = store
        .load_chunk(origin, world.pool_mut())
        .expect("origin chunk flushed before eviction");
    world.insert_chunk(reloaded);

    let origin_pos = origin.to_world_pos(LocalPos::new(4, 8, 12));
    assert_eq!(world.get_voxel(origin_pos).material, 10);
    assert!((world.latent_heat_j(origin_pos) - 100.0).abs() < 1e-4);
    assert_eq!(
        world.get_block_entity(origin_pos),
        Some(&BlockEntity::Sign("milestone-0".to_owned()))
    );
}

#[test]
fn failed_persistence_flush_preserves_dirty_chunk_in_memory() {
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 5, y: 0, z: 0 };
    let pos = coord.to_world_pos(LocalPos::new(1, 1, 1));
    world.set_voxel(pos, make_test_voxel(7));

    let mut store = InMemoryChunkStore {
        fail_on_coord: Some(coord),
        ..InMemoryChunkStore::default()
    };

    let err = world.evict_chunk(coord, &mut store).unwrap_err();
    assert_eq!(err, "simulated disk full");
    assert!(
        world.get_chunk(coord).is_some(),
        "dirty chunk must stay resident when persistence fails"
    );
    assert!(world.is_storage_dirty(coord));
    assert_eq!(world.get_voxel(pos).material, 7);

    // Clearing the fault allows clean flush and eviction.
    store.fail_on_coord = None;
    let outcome = world.evict_chunk(coord, &mut store).expect("retry flush");
    assert_eq!(outcome, EvictOutcome::Evicted { flushed: true });
    assert_eq!(world.get_chunk(coord), None);
    assert!(!world.is_storage_dirty(coord));
    assert_eq!(store.flush_count, 1);
}

#[test]
fn with_chunk_mut_propagates_fine_grained_l1_dirty_and_flush_clears_storage_dirty() {
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: -3, y: 2, z: 1 };
    let chunk = world.allocate_chunk(coord);
    world.insert_chunk(chunk);
    let _ = world.take_render_dirty();

    let p_a = LocalPos::new(0, 0, 0);
    let p_b = LocalPos::new(28, 28, 28);
    world
        .with_chunk_mut(coord, |c| {
            c.set_material(p_a, 11);
            c.set_material(p_b, 12);
        })
        .expect("chunk exists");

    let mask = *world.render_dirty_mask(coord).expect("chunk render dirty");
    assert_eq!(l1_count_dirty(&mask), 2);
    assert!(l1_is_dirty(&mask, p_a));
    assert!(l1_is_dirty(&mask, p_b));
    assert!(world.is_storage_dirty(coord));

    let mut store = InMemoryChunkStore::default();
    let flushed = world.flush_storage_dirty(&mut store).expect("flush dirty");
    assert_eq!(flushed, 1);
    assert!(!world.is_storage_dirty(coord));
    assert!(world.get_chunk(coord).is_some());
    assert_eq!(
        world.render_dirty_mask(coord),
        Some(&mask),
        "flushing storage must not clear pending render dirty masks"
    );
}
