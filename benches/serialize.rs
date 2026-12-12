//! Criterion benchmarks for network serialization paths.

mod common;

use cosmos_core::coord::ChunkCoord;
use cosmos_net::{ChunkDataPacket, ServerFrame};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_serialize(c: &mut Criterion) {
    let mut group = c.benchmark_group("serialize");
    let chunk = common::generated_chunk(ChunkCoord { x: 3, y: 0, z: -2 });
    let chunk_packet = ChunkDataPacket::encode_chunk(&chunk).expect("encode benchmark chunk");
    let frame = common::sample_server_frame();
    let encoded_frame = frame.encode();

    group.bench_function("chunk_packet_encode", |b| {
        b.iter(|| black_box(ChunkDataPacket::encode_chunk(&chunk).expect("encode chunk packet")));
    });

    group.bench_function("chunk_packet_decode", |b| {
        b.iter(|| black_box(chunk_packet.decode_chunk().expect("decode chunk packet")));
    });

    group.bench_function("server_frame_encode", |b| {
        b.iter(|| black_box(frame.encode()));
    });

    group.bench_function("server_frame_decode", |b| {
        b.iter(|| black_box(ServerFrame::decode(&encoded_frame).expect("decode server frame")));
    });

    group.finish();
}

criterion_group!(benches, bench_serialize);
criterion_main!(benches);
