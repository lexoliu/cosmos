# 04. Simulation, Physics, and Actors

## Simulation systems

The simulation crate (`cosmos-simulate`) is structured around explicit subsystem passes. Each subsystem operates on its own set of active chunks and can be independently scheduled.

### Active chunk tracking

`simulate/src/active.rs` maintains per-subsystem active sets:

```
ActiveChunks {
    thermal: FxHashSet<ChunkCoord>,
    fluid: FxHashSet<ChunkCoord>,
    granular: FxHashSet<ChunkCoord>,
    burning: FxHashSet<ChunkCoord>,
    signal: FxHashSet<ChunkCoord>,
    agriculture: FxHashSet<ChunkCoord>,
    vegetation: FxHashSet<ChunkCoord>,  // tree growth ticks (spec 04b)
    fauna: FxHashSet<ChunkCoord>,       // creature AI ticks (spec 04b)
    logistics: FxHashSet<ChunkCoord>,
    weather: FxHashSet<ChunkCoord>,
}
```

Activation rules:

- Voxel modification registers the chunk into the relevant subsystem sets based on material type
- Consecutive N ticks with no change → removal from active set
- Adjacent chunk activation also activates boundary neighbors (cross-chunk simulation requires neighbor reads)

This avoids simulating the entire world every tick — only chunks with active phenomena are processed.

### Thermal system (conduction + convection + radiation)

Three heat transfer mechanisms are simulated:

**Conduction**: the primary thermal mechanism.

```
delta_T = k_effective * (T_neighbor - T_self) * dt / (density * specific_heat)
```

Uses double-buffering: reads from `temperature`, writes to `temperature_next`, swap at tick end. Cross-chunk boundary: reads from neighbor chunks only (no write conflict).

**SoA thermal property cache**: the inner conduction loop needs `thermal_conductivity` (an `f32` in `MaterialDef`) for every voxel, but the chunk stores only `MaterialId` (`u16`). Per-voxel indirect lookup (`registry[material].thermal_conductivity`) breaks SIMD contiguous-read patterns. When a chunk enters the thermal active set, a pre-expanded `[f32; CHUNK_VOLUME]` conductivity cache is built from the material registry and stored alongside the chunk's extension data. The conduction kernel reads conductivity from this contiguous `f32` array — SIMD-friendly, no indirection. The cache is invalidated and rebuilt only when voxels in the chunk change material.

**Convection** (fluid voxels only): vertically adjacent fluid voxels of the same type, where the lower voxel is hotter than the upper by more than a threshold → probabilistic swap (hot fluid rises). Probability is proportional to temperature difference, simulating natural convection.

**Radiation** (high-temperature objects): voxels with `T > 800K` radiate energy to adjacent vacuum or gas. Simplified Stefan-Boltzmann: `delta_T = -k_rad * (T/1000)⁴ * dt`. This ensures lava and furnaces dissipate heat correctly even without conduction paths.

### Phase change

Executed after thermal pass:

- `T > boiling_point` → liquid→gas, consuming `latent_heat_vaporization`
- `T > melting_point` → solid→liquid, consuming `latent_heat_fusion`
- `T < melting_point` → liquid→solid, releasing `latent_heat_fusion`

Phase change modifies `fluid_type` and `fluid_level` but does not change `MaterialId`. Energy is conserved across transitions.

### Unified fluid system

A single fluid simulation handles water, lava, acid, oil, and any future fluid type:

```
transfer_rate = (1.0 / viscosity).min(1.0)
```

Priority order: downward flow → horizontal equalization → density sorting (lighter fluids float).

**Pressure equalization sub-step**: after level-based flow, BFS flood-fill connects same-type same-height fluid bodies → computes average level → redistributes. This eliminates "staircase water surface" artifacts. Runs every 4 ticks to amortize cost.

**Upgrade path note**: the current cellular automata model is sufficient for large-scale fluid. A future upgrade can apply GPU Lattice Boltzmann Method (LBM) to a subset of camera-nearby "detail water" chunks for wave and splash effects.

### Granular material

Simulates sand, gravel, and other particulate materials:

- Traverses bottom-to-top (prevents double-movement within a single tick)
- Below is empty or lower-density fluid → fall (swap)
- Otherwise: probabilistic diagonal slide based on `slide_angle`

### Combustion

Conditions: `T > ignition_point` and adjacent oxygen present.

Effects: releases heat + consumes self (→ ash/air) + reduces neighbor oxygen. Heat propagates via conduction → may ignite neighbors, enabling fire spread.

### Chemistry

Traverses all active chunks, checks adjacent voxel pairs against the reaction registry (brute-force matching — the reaction table is only tens of entries). Matching pairs undergo product and heat delta application.

### Wind and weather

`simulate/src/weather.rs`:

- **Wind field**: per-chunk 3D wind vector (sparse `FxHashMap`, not per-voxel — wind is a macroscopic phenomenon)
- **Thermally driven**: inter-chunk temperature gradients drive wind direction. `wind_delta = -gradient(temperature_field) * convection_constant`
- **Update frequency**: every 20 ticks (1 second at 20 Hz), not every tick
- **Planetary base wind**: `PlanetDef` defines planet-level wind patterns (trade winds, polar circulation); thermal effects add local perturbation
- **Gameplay coupling**:
  - Particle trajectories: smoke, embers, rain drift with wind
  - Water surface: wind speed modulates Gerstner wave amplitude in `water.wgsl`
  - Fire spread: wind direction biases combustion propagation
  - Cloud movement: wind offsets weather map UV in `clouds.wgsl`
  - Sound: wind noise volume scales with wind speed

## Simulation scheduling direction

The active strategy emphasizes **single-machine throughput** over distributed complexity:

- **Spatial grouping**: checkerboard partitioning ensures chunks in the same group have no direct boundary write conflicts
- **Rayon-driven parallel work**: `par_iter` over safe chunk groups within each subsystem
- **Fine-grained progression**: a chunk that finishes thermal can immediately enter phase change / fluid, without waiting for a global barrier across all chunks
- **Locality-aware scheduling**: chunks stored in contiguous memory, processed in spatial order for cache efficiency

## Physics systems

The physics crate (`cosmos-physics`) handles rigid body dynamics for voxel-constructed objects.

### VoxelBody

```
VoxelBody {
    id: u64,
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    position: DVec3,          // f64 world position
    rotation: DQuat,
    velocity: DVec3,
    angular_velocity: DVec3,
    // cached, recomputed on voxel change
    mass: f64,
    center_of_mass: DVec3,
    inertia_tensor: DMat3,
}
```

### Mass property computation

```
mass = Σ density_i * voxel_volume
center_of_mass = Σ (pos_i * mass_i) / total_mass
inertia_tensor = Σ m_i * (|r_i|² * I₃ - r_i ⊗ r_i)
```

Computed via `rayon::par_iter` over all chunks. Results are cached and recomputed only when voxels change (dirty flag).

### Rigid body integration

60 Hz fixed timestep, semi-implicit Euler:

- Gravity: `F = -G * M_planet * m_body / r² * r̂` (iterates over all planets)
- Linear: `v += (F/m) * dt`, `pos += v * dt`
- Rotational: `ω += I⁻¹ * τ * dt`, `q += 0.5 * ω_quat * q * dt`, normalize

Multiple VoxelBody integrations are independent → `rayon::par_iter` parallelism. Collision broadphase is also parallelized; narrowphase executes sequentially per interaction pair.

### Collision detection

- VoxelBody vs world: surface voxels of the body are world-transformed → query against world voxels
- VoxelBody vs VoxelBody: AABB broadphase → voxel-level narrowphase
- Collision response: penetration normal + impulse separation

### Structural connectivity and fracture

When voxels are destroyed:

1. `petgraph::UnionFind` checks connectivity of the remaining structure
2. Disconnected components → split into new `VoxelBody` instances
3. New bodies inherit velocity + angular velocity contribution from the parent
4. Large structure flood fill runs asynchronously via `tokio::spawn_blocking`

### Buoyancy and fluid drag

```
buoyancy = Σ fluid_density * g * V_voxel * UP    (per submerged voxel)
drag = -0.5 * ρ * C_d * A * v²
```

### Orbital mechanics

`physics/src/orbit.rs`:

```
KeplerOrbit {
    semi_major_axis: f64,
    eccentricity: f64,
    inclination: f64,
    longitude_ascending: f64,
    argument_periapsis: f64,
    mean_anomaly_epoch: f64,
}
```

**On-rails vs active physics**: VoxelBodies far from planet surfaces with engines off switch to Kepler analytic propagation (zero cost). Engine activation or surface proximity switches back to N-body integration.

- Switch condition: `distance_to_nearest_surface > threshold AND velocity_change < epsilon for N ticks`

**Sphere of influence (SOI)**: each planet has an SOI radius. Entering/leaving SOI switches the gravitational reference body. Uses patched conics approximation (KSP-style).

**Hohmann transfer helper**: given current and target orbits, computes two-impulse burns. Exposed to Python scripting API:

```python
orbit.current()              # returns orbital elements
orbit.hohmann(target_alt)    # returns (burn1_dv, burn2_dv, transfer_time)
orbit.circularize()          # delta-v needed to circularize current orbit
```

## Actor model

Chunk actors remain part of the architecture, but the active interpretation is local rather than distributed.

### ChunkActor

```
ChunkActor {
    coord: ChunkCoord,
    data: ChunkData,
    active_systems: SmallVec<[SimKind; 4]>,
    mailbox: flume channel,       // explicitly process-local, not networked
}
```

### Message system

```
ChunkMessage {
    FluidFlow,
    HeatTransfer,
    QueryVoxel(oneshot),
}
```

Messages are process-internal scheduling signals only. High-frequency neighbor reads use shared-memory direct access; messages are for scheduling, invalidation, async queries, and low-frequency control flow.

### Local scheduler

- `petgraph` DAG topological sort + rayon parallel dispatch of dependency-free tasks
- **Adaptive tick rate**: high-activity regions prioritized, low-activity regions reduced to every 2-4 ticks
- **Budget control**: per-tick CPU time budget, overflow defers low-priority chunks
- **Checkerboard parallel**: spatial even/odd grouping ensures no direct boundary write conflicts within a group
- **Fine-grained pipeline**: individual chunks progress through heat → phase change → fluid immediately after completion, without global barriers

## Memory locality and NUMA

The project prioritizes memory locality because modern servers provide a very high vertical-scaling ceiling:

- **Contiguous memory pools**: chunk storage evolves from `FxHashMap<ChunkCoord, Box<ChunkData>>` toward `Vec/Slab + index table`, avoiding scattered small-object allocation
- **Spatial ordering**: chunks in physical memory ordered by spatial locality (Hilbert or Morton curve as memory layout strategy, not as distributed partition strategy)
- **NUMA awareness**: threads prefer to process chunks in their local NUMA node's contiguous range, reducing cross-node memory access
- **Target platform assumption**: modern single-machine servers reach 96-192 cores and 1-2 TB RAM; vertical scaling is prioritized over distribution
