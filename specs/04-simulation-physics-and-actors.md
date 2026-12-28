# 04. Simulation, Physics, and Actors

The simulation crate (`cosmos-simulate`) is structured around explicit subsystem passes. Each subsystem operates on its own set of active chunks, can be independently scheduled, and obeys the conservation laws stated in spec 10. Every formula in this document uses the SI units defined in spec 03.

## Determinism guarantee

Determinism is an iron law (spec 10). Every probabilistic decision in this crate uses a seeded RNG derived from a stable key, never a global thread-local generator:

```
fn chunk_rng(world_seed: u64, coord: ChunkCoord, tick: u64, salt: SimSalt) -> Pcg64 {
    Pcg64::seeded_from(world_seed, coord, tick, salt.as_u64())
}
```

`SimSalt` variants are fixed at compile time in `cosmos_core::sim` (`Convection`, `GranularSlide`, `CombustionSpread`, `CaveDecor`, `TreePlacement`, `LSystem`, `CreatureSpawn`, `CreatureVariation`, etc.). Passing `world_seed` explicitly works identically on planetary surfaces and in deep space outside any planet's SOI. Two replays of the same input from the same world snapshot must produce identical `blake3` world hashes at every checkpoint tick across any thread count.

## Active chunk tracking

`simulate/src/active.rs` maintains a per-subsystem active set inside an `EnumMap`-backed registry — there is no hardcoded field-per-subsystem struct, so adding a new simulation kind is a one-line enum extension and a registry insert:

```
#[derive(EnumIter, EnumCount, Eq, PartialEq, Hash, Copy, Clone)]
enum SimKind {
    Thermal,
    Fluid,
    Granular,
    Combustion,
    Chemistry,
    Signal,
    Agriculture,
    Vegetation,     // sapling growth ticks (spec 04b)
    Fauna,          // creature AI ticks (spec 04b)
    Logistics,
    Weather,
}

struct ActiveChunks {
    sets: EnumMap<SimKind, FxHashSet<ChunkCoord>>,
}
```

Activation rules:

- Voxel modification registers the chunk into the relevant subsystem sets based on the changed material's behavioural tags.
- A chunk that runs N consecutive ticks without state change in a subsystem is removed from that subsystem's active set.
- Adjacent-chunk activation also activates boundary neighbours (cross-chunk simulation requires neighbour reads).

This avoids simulating the entire world every tick — only chunks with active phenomena are processed.

## Thermal system

Three heat-transfer mechanisms are simulated. All run in a double-buffered pass: read from `temperature`, write to `temperature_next`, swap at tick end. Cross-chunk boundaries read neighbour chunks only (no write conflict).

### SoA thermal property cache

The inner conduction loop needs `thermal_conductivity`, `specific_heat`, `density`, and `emissivity` for every voxel, but the chunk stores only `MaterialId`. Per-voxel indirect lookup breaks SIMD contiguous-read patterns. When a chunk enters the thermal active set, a pre-expanded `[ThermalProps; CHUNK_VOLUME]` cache is built from the material registry and stored alongside the chunk's extension data. The conduction kernel reads from this contiguous array — SIMD-friendly, no indirection. The cache is invalidated and rebuilt only when voxels in the chunk change material.

### Conduction (Fourier law)

For each 6-connected voxel pair across an interface of area `1 m²` and centre spacing `L = 1 m`:

```
q     = k_eff · (T_neighbour - T_self) / L          // heat flux density, W/m²
ΔT    = q · dt_sub / (ρ · c_p · L)                  // K
k_eff = 2 · k_self · k_neighbour / (k_self + k_neighbour)   // harmonic mean across the interface
```

Stability: on a **3D 6-neighbour** Cartesian grid, explicit FTCS stability requires `dt_sub ≤ (1/6) · ρ · c_p · L² / k_max` (the 1D `0.5` bound diverges by 3× in 3D). The thermal pass computes the minimum stable timestep across active materials in the chunk (clamped with a 0.9 safety factor, `dt_sub ≤ 0.15 · min(ρ · c_p) · L² / k_max`) and subdivides the 50 ms tick into `ceil(0.05 / dt_sub)` substeps whenever high-conductivity metals demand it, accumulating sub-kelvin fractional energy before writing fixed-point `temperature` so small gradients neither stall nor drift in total energy.

### Convection (radial buoyancy in fluids)

Along the chunk's dominant radial gravity axis `g_dir: Direction` (derived from `planet.center - chunk_center`; skipped in microgravity where `g_local < 0.05 m/s²`), a pair of fluid voxels sharing the same `fluid_type` where the lower-potential cell (closer to `planet.center`) is hotter than the higher-potential cell by `ΔT > ΔT_crit` swaps with dimensionless buoyancy probability:

```
p_swap = clamp((ΔT / T_mean) · sqrt(g_local · L) · dt / (L + ν_kinematic / sqrt(g_local · L)), 0.0, 1.0)
```

where `ν_kinematic = viscosity / density` (`m²/s`) and `T_mean = 0.5 · (T_low + T_high)`. Sampling uses `chunk_rng(world_seed, coord, tick, SimSalt::Convection)` in deterministic checkerboard order.

### Radiation (Stefan-Boltzmann)

Voxels facing vacuum or transparent gas radiate energy:

```
q_rad = ε · σ · (T⁴ - T_env⁴)               // W/m², σ = 5.670 374 × 10⁻⁸
ΔT    = -q_rad · dt / (ρ · c_p · L)
```

This ensures lava and furnaces dissipate heat correctly even without conduction paths. Surrounding gas absorbs `q_rad · α_band` per spectral band derived from the material's `absorption` property — the same data the renderer uses for volumetric absorption.

## Phase change

Executed after the thermal pass, exchanging mass and enthalpy cleanly between structural solids (`material`) and mobile fluids/gases (`fluid_type`, `fluid_level`):

- **Melting** (`material != 0`, `T > melting_point`): thermal energy above `melting_point` transfers into the chunk's sparse `latent_heat_j[local_pos]` accumulator (`J`), clamping `T` at `melting_point`. Once `latent_heat_j >= m_solid · latent_heat_fusion` (`m_solid = ρ_solid · 1 m³`), `material` transitions to `0` and `fluid_type` becomes the melted material ID with mass-conserving `fluid_level` (overflowing excess liquid volume into adjacent open cells if `ρ_solid > ρ_liquid`), carrying any residual enthalpy back into sensible temperature.
- **Freezing / solidification** (`material == 0 && fluid_type != 0`, `Phase == Liquid`, `T < melting_point`): thermal deficit accumulates negatively in `latent_heat_j[local_pos]`, releasing latent heat at `melting_point`; once enough mass solidifies (`|latent_heat_j| >= m_fluid · latent_heat_fusion`), `fluid_type`/`fluid_level` clear to `0` and `material` becomes the solid `MaterialId`.
- **Boiling & condensation** (`T > boiling_point(P_local)` or gas cooling below `boiling_point(P_local)`): exchanges mass between liquid `fluid_level` and gas `fluid_level` / `pressure`, consuming or releasing `m · latent_heat_vaporisation`.

Boiling point is pressure-dependent via molar Clausius-Clapeyron (`ΔH_vap_mol = latent_heat_vaporisation · molar_mass`, in `J/mol`, matching `R = 8.314 462 6 J/(mol·K)`):

```
ln(P / P0) = -(latent_heat_vaporisation · molar_mass / R) · (1 / T_boil - 1 / T_boil_ref)
```

The Clausius-Clapeyron curve is precomputed per material into a compact lookup table at startup. Tracking sub-transition enthalpy in `latent_heat_j` avoids `0.0625 K` fixed-point quantization loss, conserving both mass and total thermal + latent energy to within `1e-6`.

## Unified fluid system

A single radial fluid solver handles water, lava, acid, oil, and gases across spherical planets and microgravity:

```
ν_kinematic   = viscosity / density                                     // m²/s
transfer_rate = clamp(C_flow · sqrt(max(g_local, 0.1) · L) · dt / (1.0 + ν_kinematic / ν_ref), 0.0, 1.0)
```

where `ν_ref = 1.0e-4 m²/s` and `C_flow = 0.5` are dimensionless/kinematic scaling constants — low-viscosity water (`ν ≈ 1e-6 m²/s`) flows briskly while viscous lava (`ν ≈ 1e-1 m²/s`) creeps orders of magnitude slower, and `viscosity == 0.0` never divides by zero.

**Radial hydrostatic potential**: inside a planet's SOI, every voxel's gravitational head is radial: `Φ(pos) = |pos - planet.center| + (fluid_level / 255.0) · L`. Priority order: flow toward neighbours with strictly lower radial distance `|pos - planet.center|` → lateral equalisation across neighbours in the same radial shell (`||pos_n - center| - |pos - center|| <= 0.5 m`), splitting outflow evenly across all eligible lower-head neighbours so no Cartesian axis is favoured → buoyancy density sorting along `r_hat` (lighter immiscible fluids rise radially above denser fluids).

**Equipotential surface sub-step**: every 4 ticks, BFS flood-fill connects contiguous same-type liquid cells within the same radial shell band → averages `Φ` → redistributes `fluid_level`, settling planetary oceans and lakes onto smooth spherical equipotentials without staircase artefacts.

**Real-gas pressure**: gas voxels (`fluid_type` whose material is in the gas phase at `(T, P)`) fill the entire `V = 1 m³` cell volume; `fluid_level` encodes gas mass `m_gas = (fluid_level / 128.0) · ρ_ref · 1 m³`, yielding molar count `n = m_gas / molar_mass` and pressure via the ideal-gas law `P = n · R · T / V`. Heating a sealed room raises `pressure` proportionally; breaching a wall into vacuum drives mass flux down the pressure gradient until `P → 0`.

**Upgrade path note**: the current cellular automata model is sufficient for large-scale fluid. A future upgrade can apply GPU Lattice Boltzmann Method (LBM) to a subset of camera-nearby "detail water" chunks for wave and splash effects. The data layout already supports a tile being marked `LbmTile` and switched to a finer-grained solver without disturbing surrounding cellular tiles.

## Granular material

Removing support detaches the exposed column of sand, gravel or other granular solids. Each grain becomes a moving body. The engine integrates it under the dominant local gravity source in three 1/60 s substeps per world tick. Buoyancy and drag use the surrounding medium. A swept contact test visits the cells crossed during the substep and preserves momentum at a missing chunk until that chunk loads.

Airborne cells belong exclusively to their body. Deposition transfers the complete voxels, latent heat and player placement flags to the grid together, displacing fluid into available space. Reject a placement that would intersect a moving cell. Rendering interpolates the two tick positions without advancing physics.

### Parallelism vs bottom-up traversal

A local edit wakes only potential source cells sharing its faces and edges, including across chunk boundaries. Each accepted slide propagates activity around both exchanged cells. Missing terrain cannot receive a grain.

A bottom-to-top sweep prevents double-movement within a single tick, but it conflicts with rayon parallelisation. The granular pass therefore uses a **two-stage scheme** per tick:

1. **Stage A (parallel)**: each chunk independently proposes moves (`source → destination`) toward radial inward neighbours (`-r_hat`) or diagonal radial-tangent neighbours exceeding `MaterialDef.slide_angle` (in radians).
2. **Stage B (sequential deterministic merge)**: proposals are sorted by `(radial_shell_index_ascending, sign_biased_morton_code)` — radial inner shells first (generalising bottom-to-top traversal to spherical planets), then Morton order — applying compatible moves and rejecting destination conflicts across all granular species.

Diagonal slide tie-breaking uses `chunk_rng(world_seed, coord, tick, SimSalt::GranularSlide)` so replays match bitwise.

## Combustion

Conditions: `material != 0`, `ignition_point.is_some_and(|T_ig| T >= T_ig)`, and an adjacent open voxel carrying oxygen (`fluid_type == oxygen` or breathable `air` with sufficient oxygen partial pressure `P_O2 >= P_min_combustion`).

Effects: injects stoichiometric reaction enthalpy (J) into the burning voxel and adjacent gas scaled by volumetric heat capacity `ρ · c_p` → decrements neighbour oxygen mass / partial pressure and emits `CO₂` gas (`MaterialId(carbon_dioxide)`) → consumes the burning solid voxel itself once its combustion progress reaches full voxel mass, replacing `material` with granular `ash` (`MaterialId(ash)`). In vacuum (`P_O2 == 0`), flames extinguish immediately. Heat propagates via conduction and wind-biased convection to ignite neighbouring fuel.

`ash` and `carbon_dioxide` are first-class SI entries in `materials.toml`: `ash` is granular, low density, non-flammable; `carbon_dioxide` is a dense non-breathable gas with its own optical absorption spectrum.

## Chemistry

Traverses active chunks and evaluates each 6-connected interface pair **once** (owning chunk evaluates `+X, +Y, +Z` internal/active pairs plus `-X, -Y, -Z` boundary faces whose neighbour chunk is not in `ActiveChunks[SimKind::Chemistry]`) against `ReactionRegistry`. Matching pairs transform reactant materials into products and partition `enthalpy_per_voxel_j` across the two voxels according to `ΔT_i = (0.5 · enthalpy_per_voxel_j) / (ρ_i · c_p_i · 1 m³)`.

## Wind and weather (CPU-authoritative)

`simulate/src/weather.rs`:

- **Wind field**: per-chunk 3D tangent wind vector (`FxHashMap<ChunkCoord, Vec3>`, in m/s).
- **Planetary + thermal forcing**: combines Coriolis/latitudinal circulation derived from `PlanetDef.axial_tilt_rad` and `rotation_period_seconds` with local inter-chunk thermal pressure gradients (`-gradient(T_field) · convection_gain`), updated every 20 ticks (1 s at 20 Hz).
- Seed the spherical cloud grid from the mean of biome precipitation and local humidity on worlds with water seas and atmospheres. Advect it in the planet's spin frame. Evaporation scales with exposed liquid area and elapsed simulation seconds. Water depth, solid ice and sheltered water contribute no additional flux.
- Resolve each precipitation column from the outermost resident layer toward the ground. Deposit rain, snow or hail immediately above the first surface, including a roof or canopy across a chunk boundary. Replace the gas fill with the deposited amount. Wake the affected thermal and flow or granular cells. Keep the deposit positions and kinds alongside the weather tick for particle emission.
- **Gameplay coupling**:
  - Particle trajectories drift with wind.
  - Water surface: wind speed modulates Gerstner wave amplitude in `water.wgsl`.
  - Fire spread: wind direction biases combustion propagation.
  - The weather map wraps in longitude and clamps at the poles. Integrate wind velocity to advect the fine cloud noise between updates.
  - Sound: wind noise volume scales with wind speed.

## Simulation scheduling

The active strategy emphasises **single-machine throughput**:

- **Spatial grouping**: checkerboard partitioning ensures chunks in the same group have no direct boundary write conflicts.
- **Rayon-driven parallel work**: `par_iter` over safe chunk groups within each subsystem.
- **Fine-grained progression**: a chunk that finishes thermal can immediately enter phase change / fluid, without waiting for a global barrier across all chunks.
- **Locality-aware scheduling**: chunks stored in contiguous memory, processed in spatial order for cache efficiency.
- **Deterministic order**: chunk visit order within each parallel group is pre-sorted by Morton code, not by hash-iteration order, so floating-point summation order is reproducible.

## Physics systems

The physics crate (`cosmos-physics`) handles rigid body dynamics for voxel-constructed objects.

### VoxelBody

```
VoxelBody {
    id: u64,
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    position: DVec3,            // f64 world position (m)
    rotation: DQuat,
    velocity: DVec3,            // m/s
    angular_velocity: DVec3,    // rad/s
    // cached, recomputed on voxel change
    mass_kg: f64,
    center_of_mass: DVec3,
    inertia_tensor: DMat3,      // kg·m²
}
```

### Mass property computation

For occupied solid voxels (edge `L = 1 m`) ordered deterministically by sign-biased Morton code:

```
mass           = Σ (ρ_i · 1 m³)                                            // kg
center_of_mass = Σ (pos_i · m_i) / mass                                    // m (body-local)
I_voxel_self_i = (1 / 6) · m_i · L² · I₃                                   // intrinsic inertia of a 1 m³ cube
I_body         = Σ (I_voxel_self_i + m_i · (|r_i|² · I₃ - r_i ⊗ r_i))      // kg·m², r_i = pos_i - center_of_mass
```

Including `I_voxel_self_i` ensures even a single-voxel projectile or debris block has a symmetric positive-definite invertible inertia tensor (`(1/6) m I₃`). When computed in two passes per chunk via `rayon`, each chunk's tensor about its chunk CoM `c_k` is shifted to `center_of_mass` using Steiner's parallel-axis theorem `M_k · (|d_k|² · I₃ - d_k ⊗ d_k)` (`d_k = c_k - center_of_mass`) and summed in deterministic chunk Morton order. Results are cached behind a dirty flag set on voxel edits.

### Rigid body integration

60 Hz fixed timestep (`dt = 1/60 s`), semi-implicit Euler about `center_of_mass`:

- Spherical gravity: `F_grav = Σ_{planet ∈ SOI} -G · M_planet · mass / |r|² · r̂` (`G = 6.674 30 × 10⁻¹¹ N·m²/kg²`, `r = world_com - planet.center`).
- Linear: `v += (F_total / mass) · dt`, `world_com += v · dt`.
- Rotational (Euler equations with world-space inertia transform and gyroscopic torque):
  ```
  R           = mat3_from_quat(rotation)
  I_world     = R · I_body · Rᵀ
  I_world_inv = R · I_body⁻¹ · Rᵀ
  ω          += I_world_inv · (τ_total - ω × (I_world · ω)) · dt
  rotation    = normalize(rotation + 0.5 · DQuat::from_xyzw(ω.x, ω.y, ω.z, 0.0) * rotation · dt)
  ```

Multiple `VoxelBody` integrations run in parallel via `rayon::par_iter`. Collision broadphase (rotated world-space OBBs) runs in parallel; narrowphase executes in deterministic `(min_id, max_id)` pair order.

### Collision detection

- `VoxelBody` vs world: body surface voxels (or coarse S64 occupied nodes) transform by `(world_com, rotation)` into world space and test against `VoxelWorld` S64 occupancy.
- `VoxelBody` vs `VoxelBody`: rotated OBB broadphase → S64 hierarchical cull → voxel-level narrowphase respecting both bodies' rotations.
- Collision response: mass- and inertia-weighted impulse at contact point `p_c` (`r_a = p_c - com_a`, `r_b = p_c - com_b`) conserving total linear momentum and total angular momentum, plus Baumgarte/split-impulse positional depenetration inversely weighted by mass.

### Structural connectivity and fracture

When voxels are destroyed on a `VoxelBody`:

1. `petgraph::UnionFind` evaluates 6-face adjacency across all **occupied voxels** of the body (spanning cross-chunk faces — never mere `ChunkCoord` key adjacency).
2. Disconnected voxel components split into new `VoxelBody` instances with recomputed mass properties.
3. Each child body inherits linear velocity `v_child = v_parent + ω_parent × (com_child - com_parent)` and angular velocity `ω_child = ω_parent`, conserving momentum and angular momentum across the split.
4. Multi-chunk structure flood-fill offloads via `rayon` worker tasks when voxel count exceeds an inline threshold.

### Buoyancy and fluid drag

```
F_buoyancy = Σ ρ_fluid · (fluid_level / 255.0) · g_local · 1 m³ · r_hat   // radial outward per submerged voxel
F_drag     = -0.5 · ρ_medium · C_d · A_projected · v_rel · |v_rel|        // ρ_medium from local liquid or ideal gas
```

### Orbital mechanics

`physics/src/orbit.rs`:

```
KeplerOrbit {
    semi_major_axis_m: f64,
    eccentricity: f64,
    inclination_rad: f64,
    longitude_ascending: f64,
    argument_periapsis: f64,
    mean_anomaly_epoch: f64,
}
```

**On-rails vs active physics**: VoxelBodies far from planet surfaces with engines off switch to Kepler analytic propagation (zero cost). Engine activation or surface proximity switches back to N-body integration.

- Switch condition: `distance_to_nearest_surface > threshold_m AND |Δv| < epsilon for N ticks`.

**Sphere of influence (SOI)**: each planet has an SOI radius derived from `r_soi = a · (m_planet / M_star)^(2/5)` (patched-conics approximation). Entering/leaving SOI switches the gravitational reference body without abrupt trajectory snap — the patch is applied at the SOI boundary.

**Hohmann transfer helper**: given current and target orbits, computes two-impulse burns. Exposed to scripting through the orbit capability (see spec 08).

## Chunk scheduling (in `cosmos-engine` / `cosmos-simulate`)

Chunk-level task scheduling is strictly local to the authoritative engine — never placed in `cosmos-net`:

- `petgraph` DAG topological sort + `rayon` parallel dispatch of dependency-free subsystem passes.
- **Sign-biased Morton ordering**: `ChunkCoord` (`i32`) components add `0x8000_0000u32` (`coord ^ i32::MIN`) before 3D bit interleaving so spatial monotonicity holds smoothly across negative and positive coordinates.
- **Checkerboard parallel**: `(x & 1, y & 1, z & 1)` 8-colour spatial grouping guarantees zero cross-boundary write races within a parallel dispatch.
- **Adaptive tick cadence & deterministic budgeting**: distant low-activity chunks step at fixed power-of-two tick divisors (`tick % 4 == 0`), determined purely by tick number and spatial band — never by wall-clock CPU timers that would break cross-machine replay determinism.

## Memory locality and NUMA

The project prioritises memory locality because modern servers provide a high vertical-scaling ceiling:

- **Contiguous memory pools**: chunk storage evolves from `FxHashMap<ChunkCoord, Box<ChunkData>>` toward `Vec/Slab + index table`, avoiding scattered small-object allocation.
- **Spatial ordering**: chunks in physical memory ordered by Hilbert or Morton curve as a memory-layout strategy.
- **NUMA awareness**: threads prefer to process chunks in their local NUMA node's contiguous range, reducing cross-node memory access.
- **Target platform assumption**: high-end single-machine servers reach 96-192 cores and 1-2 TB RAM and benefit fully; commodity machines (8-16 cores, 32 GB) get the same scheduler with reduced concurrent active-chunk counts. The minimum host profile that must remain playable is documented in spec 11.
