use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::Voxel;
use cosmos_test_harness::deterministic::{DeterministicReplay, WorldSnapshot};
use cosmos_test_harness::world_builder::TestWorldBuilder;

#[test]
fn sealed_box_builder_produces_expected_material_layout() {
    let world = TestWorldBuilder::sealed_box(5, [11, 22]).build();

    assert_eq!(world.get_voxel(WorldPos { x: 0, y: 0, z: 0 }).material, 11);
    assert_eq!(world.get_voxel(WorldPos { x: 2, y: 2, z: 2 }).material, 22);
    assert_eq!(world.get_voxel(WorldPos { x: 4, y: 4, z: 4 }).material, 11);
}

#[test]
fn deterministic_replay_tracks_stable_world_checksums() {
    let world = TestWorldBuilder::new().build();
    let mut replay = DeterministicReplay::new(99, &world);
    replay.record_input(1, (WorldPos { x: 0, y: 0, z: 0 }, 3u16));
    replay.record_input(2, (WorldPos { x: 0, y: 1, z: 0 }, 6u16));

    let mut expected = replay.initial_world.to_world();
    let _ = expected.set_voxel(
        WorldPos { x: 0, y: 0, z: 0 },
        Voxel {
            material: 3,
            ..Voxel::VACUUM
        },
    );
    replay.record_checkpoint(1, &expected);
    let _ = expected.set_voxel(
        WorldPos { x: 0, y: 1, z: 0 },
        Voxel {
            material: 6,
            ..Voxel::VACUUM
        },
    );
    replay.record_checkpoint(2, &expected);

    replay.assert_replay(|world, _tick, (pos, material)| {
        let _ = world.set_voxel(
            *pos,
            Voxel {
                material: *material,
                ..Voxel::VACUUM
            },
        );
    });

    let checksum = WorldSnapshot::from_world(&expected).stable_hash();
    assert_eq!(checksum, replay.expected_checksums[1].hash);
}
