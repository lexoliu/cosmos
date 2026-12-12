//! Criterion benchmarks for simulation step throughput.

mod common;

use cosmos_simulate::{
    FluidStepConfig, ThermalStepConfig, step_fluid, step_granular, step_thermal,
};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_simulation(c: &mut Criterion) {
    let mut group = c.benchmark_group("simulation");

    group.bench_function("thermal_step_4_chunks", |b| {
        b.iter_batched(
            common::populated_simulation_world,
            |(mut world, active, materials)| {
                black_box(step_thermal(
                    &mut world,
                    &active,
                    &materials,
                    ThermalStepConfig::default(),
                ));
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("fluid_step_4_chunks", |b| {
        b.iter_batched(
            common::populated_simulation_world,
            |(mut world, active, materials)| {
                black_box(step_fluid(
                    &mut world,
                    &active,
                    &materials,
                    FluidStepConfig::default(),
                    8,
                ));
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("granular_step_4_chunks", |b| {
        b.iter_batched(
            common::populated_simulation_world,
            |(mut world, active, materials)| {
                black_box(step_granular(&mut world, &active, &materials));
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(benches, bench_simulation);
criterion_main!(benches);
