//! The world has to follow the player.
//!
//! Before streaming existed the world was whatever the loading screen produced
//! and never changed, so walking far enough in any direction ran out of terrain
//! — and once the player had a body that falls, off the edge meant falling
//! forever. These drive the streamer directly rather than through the client,
//! so they check the behaviour rather than the plumbing.

use cosmos::streaming::ChunkStreamer;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_planet::{GameWorld, PlanetRegistry, SpawnArea, VegetationRegistry};
use std::time::{Duration, Instant};

fn registries() -> (
    PlanetRegistry,
    BiomeRegistry,
    VegetationRegistry,
    PoiRegistry,
    CreatureRegistry,
    BehaviorTreeRegistry,
) {
    (
        cosmos_compiled_assets::planets(),
        BiomeRegistry::from_toml_str(include_str!("../assets/biomes.toml")).expect("biomes"),
        VegetationRegistry::from_toml_str(include_str!("../assets/vegetation.toml"))
            .expect("vegetation"),
        PoiRegistry::from_toml_str(include_str!("../assets/pois.toml")).expect("pois"),
        CreatureRegistry::from_toml_str(include_str!("../assets/creatures.toml"))
            .expect("creatures"),
        BehaviorTreeRegistry::from_toml_str(include_str!("../assets/behavior_trees.toml"))
            .expect("behaviors"),
    )
}

/// A small area: these tests are about the streamer's behaviour, not about how
/// fast a few hundred chunks generate.
const AREA: SpawnArea = SpawnArea::new(2, 1);

struct Harness {
    world: GameWorld,
    streamer: ChunkStreamer,
}

fn harness() -> Harness {
    let (planets, biomes, vegetation, pois, creatures, behaviors) = registries();
    let planet = planets.get_by_name("start").expect("start planet").clone();
    let world = GameWorld::new(
        planets,
        biomes.clone(),
        vegetation.clone(),
        pois.clone(),
        creatures,
        behaviors,
    );
    let streamer = ChunkStreamer::new(planet, biomes, vegetation, pois, AREA);
    Harness { world, streamer }
}

/// Pump the streamer until `settled` holds, or give up. Generation runs on the
/// rayon pool, so results arrive over several updates.
fn pump(harness: &mut Harness, centre: ChunkCoord, settled: impl Fn(&GameWorld) -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        harness.streamer.update(&mut harness.world, centre);
        if settled(&harness.world) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

fn resident(world: &GameWorld, coord: ChunkCoord) -> bool {
    world.voxels().get_chunk(coord).is_some()
}

/// Whether the whole load area around `centre` is resident.
fn area_around(world: &GameWorld, centre: ChunkCoord) -> bool {
    let horizontal = AREA.horizontal_radius();
    let vertical = AREA.vertical_radius();
    (-horizontal..=horizontal).all(|dx| {
        (-vertical..=vertical).all(|dy| {
            (-horizontal..=horizontal).all(|dz| {
                resident(
                    world,
                    ChunkCoord {
                        x: centre.x + dx,
                        y: centre.y + dy,
                        z: centre.z + dz,
                    },
                )
            })
        })
    })
}

#[test]
fn the_area_around_the_player_fills_in() {
    let mut harness = harness();
    let centre = ChunkCoord { x: 0, y: 8, z: 0 };
    let filled = pump(&mut harness, centre, |world| area_around(world, centre));
    assert!(
        filled,
        "the streamer never filled the area around the player"
    );
    assert_eq!(harness.world.voxels().len(), AREA.chunk_count());
}

/// The point of the whole thing: walk far enough and there is still ground.
#[test]
fn walking_away_generates_new_ground_and_drops_the_old() {
    let mut harness = harness();
    let start = ChunkCoord { x: 0, y: 8, z: 0 };
    assert!(
        pump(&mut harness, start, |world| resident(world, start)),
        "start chunk never loaded"
    );

    // Ten chunks away is well outside both the load area and the margin.
    let destination = ChunkCoord { x: 10, y: 8, z: 0 };
    let arrived = pump(&mut harness, destination, |world| {
        !resident(world, start) && area_around(world, destination)
    });
    assert!(
        arrived,
        "after walking away the new ground never appeared, or the old was never dropped"
    );
    assert_eq!(
        harness.world.voxels().len(),
        AREA.chunk_count(),
        "the resident set should stay bounded as the player moves"
    );
}

#[test]
fn returning_to_an_edited_region_restores_nearby_ground_first() {
    let mut harness = harness();
    let start = ChunkCoord { x: 0, y: 8, z: 0 };
    assert!(pump(&mut harness, start, |world| area_around(world, start)));
    let mut markers = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let coord = ChunkCoord {
                    x,
                    y: start.y + y,
                    z,
                };
                let marker = coord.to_world_pos(LocalPos::new(1, 1, 1));
                harness
                    .world
                    .voxels_mut()
                    .set_voxel(marker, Voxel::solid(7));
                markers.push(marker);
            }
        }
    }

    let away = ChunkCoord { x: 10, ..start };
    assert!(pump(&mut harness, away, |world| area_around(world, away)));
    assert_eq!(harness.streamer.persisted_chunk_count(), markers.len());

    assert!(harness.streamer.update(&mut harness.world, start));
    assert!(resident(&harness.world, start));
    assert!(harness.world.voxels().len() < markers.len());
    assert!(pump(&mut harness, start, |world| area_around(world, start)));
    for marker in markers {
        assert_eq!(harness.world.voxels().get_voxel(marker).material, 7);
    }
}

/// Edited chunks flush to persistence before eviction so RAM stays bounded,
/// backing buffers return to `ChunkPool`, and returning to the chunk restores
/// voxel edits, latent heat, and sparse block entities intact.
#[test]
fn edited_chunk_flushes_before_eviction_and_reloads_intact() {
    let mut harness = harness();
    let start = ChunkCoord { x: 0, y: 8, z: 0 };
    assert!(
        pump(&mut harness, start, |world| resident(world, start)),
        "start chunk never loaded"
    );

    let marker = start.to_world_pos(LocalPos::new(1, 1, 1));
    harness
        .world
        .voxels_mut()
        .set_voxel(marker, Voxel::solid(7));
    harness.world.voxels_mut().set_latent_heat_j(marker, 420.5);
    harness.world.voxels_mut().insert_block_entity(
        marker,
        cosmos_voxel::BlockEntity::Sign("home base".to_owned()),
    );
    assert!(harness.world.voxels().is_storage_dirty(start));

    let destination = ChunkCoord { x: 10, y: 8, z: 0 };
    assert!(
        pump(&mut harness, destination, |world| {
            !resident(world, start) && area_around(world, destination)
        }),
        "edited chunk was pinned in RAM instead of flushing and evicting"
    );
    assert_eq!(
        harness.world.voxels().len(),
        AREA.chunk_count(),
        "resident set must stay bounded even with edited chunks"
    );
    assert!(
        harness.streamer.persisted_chunk_count() >= 1,
        "dirty chunk must flush to persistence before eviction"
    );
    assert!(
        harness.world.voxels().pool().stats().returned > 0,
        "evicted chunks must return backing buffers to ChunkPool"
    );

    // Returning to `start` restores the persisted chunk without losing edits.
    assert!(
        pump(&mut harness, start, |world| resident(world, start)),
        "returning to start chunk failed to reload it"
    );
    assert_eq!(
        harness.world.voxels().get_voxel(marker).material,
        7,
        "the voxel edit did not survive persistence round-trip"
    );
    assert!(
        (harness.world.voxels().latent_heat_j(marker) - 420.5).abs() < 1e-4,
        "sparse latent heat remainder did not survive persistence round-trip"
    );
    assert_eq!(
        harness.world.voxels().get_block_entity(marker),
        Some(&cosmos_voxel::BlockEntity::Sign("home base".to_owned())),
        "sparse block entity did not survive persistence round-trip"
    );
}
