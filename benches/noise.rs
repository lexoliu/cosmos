//! Criterion benchmarks for terrain generation throughput.

mod common;

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::ChunkCoord;
use cosmos_planet::generate_chunks_parallel;
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_noise(c: &mut Criterion) {
    let mut group = c.benchmark_group("noise");
    let planets = compiled_assets::planets();
    let biomes = compiled_assets::biomes();
    let vegetation = compiled_assets::vegetation();
    let pois = compiled_assets::pois();
    let planet = planets
        .get_by_name("start")
        .expect("start planet definition")
        .clone();
    let batch_coords = (0..32)
        .map(|index| ChunkCoord {
            x: index,
            y: 0,
            z: 0,
        })
        .collect::<Vec<_>>();

    group.bench_function("generate_chunk_single", |b| {
        b.iter(|| black_box(common::generated_chunk(ChunkCoord { x: 0, y: 0, z: 0 })));
    });

    group.bench_function("generate_chunk_batch_32", |b| {
        b.iter(|| {
            let chunks = generate_chunks_parallel(
                &planet,
                &biomes,
                &vegetation,
                &pois,
                batch_coords.clone(),
            );
            black_box(chunks);
        });
    });

    group.finish();
}

criterion_group!(benches, bench_noise);
criterion_main!(benches);
