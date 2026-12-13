//! Criterion benchmarks for chunk read/write hot paths.

mod common;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::Voxel;
use cosmos_voxel::ChunkData;
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_chunk_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("chunk_ops");
    let patterned = common::patterned_chunk(ChunkCoord { x: 0, y: 0, z: 0 });
    let uniform = common::uniform_chunk(ChunkCoord { x: 1, y: 0, z: 0 });

    group.bench_function("get_all_voxels", |b| {
        b.iter(|| {
            let mut material_sum = 0_u64;
            for index in 0..CHUNK_VOLUME {
                material_sum += u64::from(patterned.get(LocalPos::from_index(index)).material);
            }
            black_box(material_sum);
        });
    });

    group.bench_function("set_all_voxels", |b| {
        b.iter_batched(
            || ChunkData::new(ChunkCoord { x: 4, y: 0, z: 0 }),
            |mut chunk| {
                for index in 0..CHUNK_VOLUME {
                    let material = u16::try_from((index % 7) + 1)
                        .expect("benchmark material id overflowed u16");
                    let offset = f32::from(u8::try_from(index % 9).expect("offset fits u8"));
                    let _ = chunk.set(
                        LocalPos::from_index(index),
                        Voxel::solid(material).with_temperature_kelvin(293.0 + offset),
                    );
                }
                black_box(chunk);
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("uniform_check_uniform", |b| {
        b.iter(|| black_box(uniform.is_uniform()));
    });

    group.bench_function("uniform_check_patterned", |b| {
        b.iter(|| black_box(patterned.is_uniform()));
    });

    group.finish();
}

criterion_group!(benches, bench_chunk_ops);
criterion_main!(benches);
