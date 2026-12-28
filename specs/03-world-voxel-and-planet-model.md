# 03. World, Voxel, and Planet Model

## Canonical scale and units

Cosmos commits to one set of physical units everywhere — in storage, simulation, scripting, and the renderer's uniform buffers. There is no gameplay-vs-simulation unit split.

| Quantity | Unit | Notes |
|---|---|---|
| Length | metre (m) | One voxel edge = **1 m** exactly. A 2-voxel-tall player is 2 m tall. |
| Mass | kilogram (kg) | Material `density` is kg/m³. Voxel mass = `density × 1 m³`. |
| Time | second (s) | Server tick = 50 ms (20 Hz). Client predicted tick = 16.67 ms (60 Hz). |
| Temperature | kelvin (K) | See encoding below. |
| Pressure | pascal (Pa) | See encoding below. |
| Energy | joule (J) | All `latent_heat_*` and `specific_heat` use SI. |
| Force | newton (N) | Thrusters, gravity, drag. |
| Angle | radian (rad) | Internal. UI may display degrees; conversion happens at the boundary. |

**Voxel scale is non-negotiable.** Every gameplay number, every physics formula, every shader uniform assumes 1 voxel = 1 m. A "27-voxel shelter" is therefore 27 m³ — a small but realistic survival cell. A "5000-voxel-radius starter planet" has a 5 km surface radius and a 314 km² surface area.

## Coordinate model

Three coordinate types in `core/src/coord.rs`:

- `WorldPos { x: i64, y: i64, z: i64 }` — absolute world coordinate in voxels (= metres). i64 range is astronomically large.
- `ChunkCoord { x: i32, y: i32, z: i32 }` — chunk grid coordinate, derived from `WorldPos` by Euclidean division.
- `LocalPos { x: u8, y: u8, z: u8 }` — position within a chunk (0..32), derived from Euclidean remainder.

Constants:

- `CHUNK_SIZE: usize = 32` (voxels per chunk edge)
- `CHUNK_VOLUME: usize = 32_768`
- `CHUNK_EDGE_METRES: f32 = 32.0`

### Conversions

```
WorldPos::to_chunk_and_local() -> (ChunkCoord, LocalPos)
ChunkCoord::to_world_pos(LocalPos) -> WorldPos
LocalPos::to_index() -> usize          // x + y * 32 + z * 1024
LocalPos::from_index(usize) -> LocalPos
```

Euclidean division/remainder is required (not truncating division) so negative coordinates land in the correct chunk. Truncating division would misplace voxels across chunk boundaries at negative coordinates — proptest enforces this invariant with random `i64` triples.

### Direction

`core/src/direction.rs` defines `Direction` with six variants (PosX, NegX, PosY, NegY, PosZ, NegZ), providing `offset() -> (i32, i32, i32)` and `all() -> [Direction; 6]`.

## Voxel payload

A voxel carries 9 bytes of physical payload (10 bytes in memory including 1 byte of `u16` alignment padding) optimised for cache density:

| Field | Type | Encoding | Purpose |
|---|---|---|---|
| `material` | `MaterialId` (`u16`) | direct | Structural solid material occupying this voxel (`0` = no solid block, up to 65 535 kinds). |
| `fluid_type` | `MaterialId` (`u16`) | direct | Mobile liquid or gas species occupying non-solid space (`0` = no fluid or gas). Uses the same `MaterialId` registry as `material`. |
| `fluid_level` | `u8` | direct | For liquids (`Phase::Liquid`): fill fraction `0..=255` mapped linearly to `0..=1 m³`. For gases (`Phase::Gas`): normalized mass density `0..=255` mapped linearly to `0..=2 · ρ_ref` (at `293.15 K, 101 325 Pa`), coupled to `pressure` via the ideal-gas law. |
| `temperature` | `u16` | `round(kelvin × 16.0)` | Range `0–4095.9375 K`, resolution `0.0625 K`. Covers cryogenic (`1 K`) to high-temperature metallurgical and flame (`3000 K+`) regimes. |
| `pressure` | `u16` | `round(pascal / 16.0)` | Range `0–1 048 560 Pa` (`= 0–10.35 atm`), resolution `16 Pa`. Higher pressures (deep-sea trenches, gas-giant interiors) saturate at `u16::MAX`, treated as a high-pressure ceiling by the fluid solver. |

**Vacuum criterion**: a voxel is vacuum if and only if `material == 0 && fluid_level == 0 && pressure == 0`. Open planetary atmosphere has `material == 0`, `fluid_type = air` (or the planet's dominant gas), `fluid_level > 0`, and `pressure > 0`.

The fixed-point scales live in `core/src/voxel.rs` as `pub const TEMPERATURE_UNITS_PER_KELVIN: f32 = 16.0;` (`K = f32::from(raw) / 16.0`) and `pub const PASCALS_PER_PRESSURE_UNIT: f32 = 16.0;` (`Pa = f32::from(raw) * 16.0`). Raw `u16` fields are private to `cosmos-core` and accessed only through `Voxel::temperature_kelvin()`, `Voxel::set_temperature_kelvin()`, `Voxel::pressure_pascal()`, `Voxel::set_pressure_pascal()`, and `Voxel::is_vacuum()`.

## Material system

The material model in `core/src/material.rs` uses SI units throughout.

### Physical properties

| Field | Type | Unit | Purpose |
|---|---|---|---|
| `density` | `f32` | kg/m³ | Mass per voxel = density × 1 m³. |
| `phase_at_293k` | `Phase` | — | Solid / Liquid / Gas / Plasma at 293.15 K, 101 325 Pa. |
| `melting_point` | `f32` | K | Solid↔liquid transition at 1 atm. |
| `boiling_point` | `f32` | K | Liquid↔gas transition at 1 atm. Adjusted at runtime by Clausius-Clapeyron when local pressure deviates. |
| `ignition_point` | `Option<f32>` | K | Combustion onset (None = non-flammable). |
| `molar_mass` | `f32` | kg/mol | Required for ideal-gas calculations. |

### Thermal properties

| Field | Type | Unit | Purpose |
|---|---|---|---|
| `thermal_conductivity` | `f32` | W/(m·K) | Conduction kernel coefficient. |
| `specific_heat` | `f32` | J/(kg·K) | Energy required to raise 1 kg by 1 K. |
| `latent_heat_fusion` | `f32` | J/kg | Solid↔liquid transition. |
| `latent_heat_vaporisation` | `f32` | J/kg | Liquid↔gas transition. |
| `viscosity` | `f32` | Pa·s | Dynamic viscosity for fluid flow rate. |
| `emissivity` | `f32` | 0..1 | Stefan-Boltzmann radiation coefficient. |

### Mechanical properties

| Field | Type | Unit | Purpose |
|---|---|---|---|
| `hardness` | `f32` | Mohs-equivalent | Tool-tier gating and break time. |
| `tensile_strength` | `f32` | Pa | Fracture threshold under tension. |
| `compressive_strength` | `f32` | Pa | Fracture threshold under compression. |
| `slide_angle` | `f32` | rad | Granular slope threshold. |

### Acoustic properties

| Field | Type | Unit | Purpose |
|---|---|---|---|
| `sound_absorption` | `[f32; 3]` | 0..1 per band | Low/mid/high frequency absorption coefficients (Sabine-style). |
| `sound_speed` | `f32` | m/s | Phase velocity through the bulk material. Air ≈ 343, water ≈ 1480, steel ≈ 5960. |

### Optical properties

`OpticalProps` is a nested struct, also uploaded to GPU verbatim for shading.

| Field | Type | Purpose |
|---|---|---|
| `albedo` | `[f32; 3]` | Base diffuse colour (linear sRGB). |
| `roughness` | `f32` | GGX α (perceptual roughness squared in shader). |
| `metallic` | `f32` | 0 = dielectric, 1 = conductor. |
| `emission` | `f32` | Emissive radiance multiplier (HDR; uncapped). |
| `ior` | `f32` | Index of refraction (Fresnel). |
| `opacity` | `f32` | 1 = fully opaque. |
| `absorption` | `[f32; 3]` | Volumetric absorption per metre (water, ice, glass). |
| `subsurface` | `f32` | Subsurface scattering intensity. |
| `subsurface_color` | `[f32; 3]` | Tint of light that re-emerges. |

`OpticalProps` derives `bytemuck::Pod` and `encase::ShaderType` for zero-copy GPU upload.

### Behavioural tags

| Field | Type | Purpose |
|---|---|---|
| `granular` | `bool` | Falls like sand. |
| `signal` | `SignalBehavior` | Role in signal network. |
| `is_soil` | `bool` | Can host soil overlay. |
| `is_farmland` | `bool` | Can host crop overlay. |

### MaterialRegistry and fail-fast loading

`MaterialRegistry` loads `assets/materials.toml` at startup. `MaterialId(0)` is reserved for `None` (absence of solid or fluid); `MaterialId(1)` is reserved for `air` (`Phase::Gas`, `molar_mass = 0.02897 kg/mol`). Display names in `materials.toml` are localization keys (`material.stone`, `material.water`, etc.) resolved at the UI boundary. Any TOML reference to an undefined material or any non-SI / out-of-range physical or optical field causes registry construction to fail fast with a typed `MaterialLoadError` (per `AGENTS.md`). There is no silent fallback.

`assets/materials.toml` carries ~35 physical and structural materials with complete SI parameters (`kg/m³`, `J/(kg·K)`, `J/kg`, `Pa·s`, `rad`, `Pa`), including `air`, `oxygen`, `carbon_dioxide`, `ash`, `water`, `ice`, `snow`, `lava`, `stone`, `dirt`, `grass`, `sand`, `wood`, `leaves`, `glass`, `iron_ore`, `iron`, `copper_ore`, `copper`, `steel`, and biological tissues (`flesh`, `bone`, `chitin`, `scale`).

## Reactions

`core/src/reaction.rs`:

```
Reaction {
    reactant_a: MaterialId,
    reactant_b: MaterialId,
    min_temp_k: f32,
    product_a: MaterialId,
    product_b: MaterialId,
    enthalpy_per_voxel_j: f32,        // signed: positive = exothermic, negative = endothermic
}
```

`ReactionRegistry` loads from `assets/reactions.toml` and provides `find(a, b, temp_k) -> Option<&Reaction>`. Lookup is symmetric: `find(a, b, t)` and `find(b, a, t)` return the same result.

Reaction logic is part of the simulation stack, not crafting. Two adjacent voxels at sufficient temperature undergo reactions through the simulation tick — never through a player menu.

Loading is fail-fast: undefined material references are a panic.

## Chunk storage

### ChunkData

`voxel/src/chunk.rs` separates dense material data from sparse extension data:

```
ChunkData {
    coord: ChunkCoord,
    material: Box<[MaterialId; CHUNK_VOLUME]>,   // 64 KB (u16 × 32 768), recycled via ChunkPool
    ext: Option<Box<ChunkExtData>>,              // allocated on first fluid/gas/thermal activity
    latent_heat_j: Option<FxHashMap<LocalPos, f32>>, // sparse sub-step enthalpy accumulator for active phase transitions
}

ChunkExtData {
    fluid_type: [MaterialId; CHUNK_VOLUME],      // 64 KB (u16)
    fluid_level: [u8; CHUNK_VOLUME],             // 32 KB
    temperature: [u16; CHUNK_VOLUME],            // 64 KB (round(kelvin × 16))
    pressure: [u16; CHUNK_VOLUME],               // 64 KB (round(pascal / 16))
}
```

Design rationale:

- `material` uses `Box` to avoid stack overflow (64 KB exceeds stack limits)
- `ext` is `Option<Box<...>>` — a single heap allocation for all extension data, created only when a chunk first encounters fluid or thermal activity. Most chunks (uniform stone, uniform vacuum) never allocate it.
- `get(LocalPos) -> Voxel` / `set(LocalPos, Voxel)` with lazy `ext` allocation on write
- `is_uniform() -> bool` for fast detection of chunks where all voxels share the same material (enables S64 compression to a single node)

### Chunk memory pool

Chunk material arrays (`Box<[MaterialId; CHUNK_VOLUME]>`, 64 KB each) are allocated and dropped frequently as the player moves — view-distance edge chunks are created and discarded every few seconds. Routing every allocation through the system allocator adds measurable overhead under load.

A dedicated pool pre-allocates a fixed number of material arrays. When a chunk is unloaded, its backing array returns to the pool instead of being freed; when a new chunk is needed, the pool hands out a recycled array (zeroed on return) instead of calling the allocator. This is distinct from `bumpalo` (per-frame scratch memory) — chunk arrays are long-lived, cross-frame data.

Pool sizing: initial capacity ≈ the volume of the active sphere at default view distance. For a default view radius of 8 chunks (= 256 m), that is `(4/3)·π·8³ ≈ 2 145` chunks rounded up to 2 200. Grows on demand, shrinks on sustained low usage.

## World indexing

`voxel/src/world.rs` implements `VoxelWorld`:

```
VoxelWorld {
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    render_dirty: FxHashMap<ChunkCoord, [u64; 8]>, // 512-bit L1 (4×4×4 sub-block) dirty mask per modified chunk
    storage_dirty: FxHashSet<ChunkCoord>,          // chunks modified since last redb checkpoint
}
```

Operations: `get_chunk`, `get_chunk_mut`, `get_or_create_chunk`, `get_voxel(WorldPos)`, `set_voxel(WorldPos, Voxel)`, `remove_chunk`, `take_render_dirty()`, `take_storage_dirty()`.

Setting a voxel sets the corresponding bit in the chunk's 512-bit `render_dirty` mask (enabling partial S64 subtree rebuilds and incremental GPU upload) and inserts the chunk into `storage_dirty`. Before recycling a modified chunk's backing arrays in `ChunkPool`, retain a lossless packed snapshot in the world. A lookup restores that snapshot before considering procedural generation. The next terrain checkpoint includes changes outside the streaming radius together with resident edits and airborne fragments (spec 07).

`VoxelWorld` is owned by exactly one thread — `cosmos-engine`'s authoritative game thread. All other consumers (render, audio, script, network, storage) read immutable snapshots delivered over bounded typed channels. There is no shared `RwLock`/`Mutex` over the world (see spec 07).

### Future storage evolution

The current `FxHashMap` is acceptable for early development. The active direction pushes toward a more locality-aware storage model for server-scale execution:

- contiguous pools (Vec/slab-backed storage with index tables)
- spatial ordering of chunks in memory (Hilbert or Morton curve as memory layout strategy)
- separate index tables for O(1) lookup
- NUMA-aware allocation for high-core-count servers

This is treated as an optimisation pass, not a blocking redesign.

## Planets

### Planet definition

```
PlanetDef {
    name: String,
    kind: PlanetKind,                   // Starter, Desert, Frozen, Volcanic, GasGiant, AsteroidBelt, Radiation
    center: WorldPos,
    radius_voxels: i64,                 // surface radius in voxels = metres
    mass_kg: f64,                       // for spherical gravity: g = G·M/r²
    seed: u64,
    surface_material: MaterialId,
    subsurface_material: MaterialId,
    core_material: MaterialId,
    has_atmosphere: bool,
    atmosphere_height_voxels: i64,      // metres above surface
    scale_height_m: f32,                // barometric scale height H (m), e.g. 1 200 m on starter planet
    atmosphere_gas: MaterialId,         // e.g. MaterialId(1) = air, or CO₂ / He-H₂
    surface_pressure_pa: f32,           // 1 atm = 101 325 Pa for Earth-like
    surface_temperature_k: f32,         // mean equatorial surface temperature (K)
    sea_level_voxels: Option<i64>,      // radial distance from planet.center (None = dry planet)
    sea_material: MaterialId,
    sea_ice: Option<SeaIce>,            // ice material and m²/K growth coefficient
    axial_tilt_rad: f32,
    rotation_period_seconds: f32,
    noise_params: NoiseParams,
    spawn_point: Option<WorldPos>,
    biome_table: Vec<BiomeId>,
    cave_params: CaveParams,
    satellites: Vec<SatelliteDef>,
}
```

`PlanetRegistry` resolves `assets/planets.toml` against the loaded materials. A freshwater planet can specify `initial_ice` with a solid material and a positive cold-season duration in seconds. The compiled asset and runtime loaders use the same thermal conductivity `k`, solid density `ρ` and specific latent heat of fusion `L`. Resolve `2 k t / (ρ L)` once per planet.

The world model is a **single shared voxel space**. A planet is not a special scene type — it is a region with particular density, terrain, atmosphere, ocean, and resource parameters. Travelling between planets means flying through the same coordinate space.

### Reference values for the starter planet

| Parameter | Value | Note |
|---|---|---|
| Radius | 5 000 m (5 km) | Small enough that horizon is reachable in minutes; large enough that orbit feels meaningful. |
| Surface gravity | 9.81 m/s² | Earth-like; mass derived as `g·r²/G`. |
| Atmosphere height | 8 000 m | Scale height ≈ 1 200 m → atmosphere thins exponentially above the surface. |
| Surface pressure | 101 325 Pa | 1 atm. |
| Surface temperature | 288 K | 15 °C average. |
| Day length | 1 200 s real time | 20 minutes; matches the day/night cycle (24 000 ticks × 50 ms). |

Other planet types scale these parameters — desert worlds have higher surface temperature and lower pressure, frozen worlds cluster around 200 K, gas giants have enormous radius and pressure ceiling.

### Chunk generation

`planet/src/generator.rs` provides `generate_chunk(planet: &PlanetDef, registries: &PlanetGenRegistries, coord: ChunkCoord) -> ChunkData`. Every spatial quantity is radial in 3D relative to `planet.center` — never projected onto a flat `(x, z)` plane or `+Y` hemisphere.

For each voxel:

1. Compute world coordinate `p` → radial vector `r_vec = p - planet.center`, radial distance `d = |r_vec|` in metres, and unit surface normal `r_hat = r_vec / max(d, 1.0)`.
2. Evaluate 3D domain-warped simplex noise on the radial unit sphere `r_hat * planet.radius_voxels` → terrain height offset `h` (`surface_radius = radius + h`).
3. Fill solid and fluid layers solely from radial distance `d`:
   - `d < 0.30 · radius + h_core` → `material = core_material`
   - Below the outer metre, use the local subsoil and the seeded ore distribution.
   - The outer metre uses the biome surface cover. From one metre above sea level through three metres below it, use the local shore deposit. Deeper basins use the seabed deposit.
   - Between the terrain and sea level, fill liquid cells with `sea_material` at full capacity. At generation, conductively grown ice reaches a radial depth `h = sqrt(2 k t max(Tm − T, 0) / (ρ L))`. Solid ice has zero liquid fill and a linear temperature profile from the surface to its melting point. Below the ice, fresh water warms toward its maximum density at 277.13 K at the bed. Shallow basins can freeze through. Use the same surface phase in the distant map. The phase solver takes over after generation.
   - `has_atmosphere && d < (radius + atmosphere_height_voxels) as f64` → `material = 0`, `fluid_type = atmosphere_gas`, `pressure` from step 4, `fluid_level` from ideal-gas density
   - else → true vacuum (`material = 0, fluid_type = 0, fluid_level = 0, pressure = 0`)
4. Set atmospheric pressure via radial barometric formula: `P = surface_pressure_pa · exp(-max(d - radius, 0) / scale_height_m)`.
5. Set temperature from 3D spherical latitude `sin(lat) = dot(r_hat, planet_spin_axis)` (`cos²(lat)` insolation modulation) plus tropospheric altitude lapse rate (`-0.0065 K/m` above `max(surface_radius, sea_level)`).

The function is pure and deterministic — same planet definition and chunk coordinate always produce bitwise-identical chunk data. Any RNG inside generation is seeded via `chunk_rng(planet.seed, coord, 0, salt)` (see spec 04).

### Lazy generation and caching

`VoxelWorld` integrates with `PlanetRegistry`:

- on `get_chunk()` cache miss: check whether the coordinate falls within any planet's bounding sphere → generate on demand and cache
- coordinates outside all planet ranges → `None` (vacuum)
- ray march shader treats missing chunks as vacuum — rays pass straight through

### Batch parallel generation

When a player moves to a new area, all missing chunks within view distance are collected → `rayon::par_iter` parallel-generates them (pure function, inherently dependency-free) → batch-inserted into `VoxelWorld`.

Async bridge: `tokio::task::spawn_blocking(|| rayon_batch_generate(...))` bridges to the IO thread pool, with results returned via oneshot channel to the game thread.

### Biome system

Each planet has a biome map generated from layered noise. Biome type determines surface material, vegetation species, creature roster, ore distribution, and weather parameters.

```
BiomeDef {
    name: String,
    surface_material: MaterialId,
    subsurface_material: MaterialId,
    shore_material: MaterialId,
    seabed_material: MaterialId,
    vegetation_density: f32,            // 0..1
    tree_species: Vec<String>,
    creature_species: Vec<String>,
    ore_weights: Vec<(MaterialId, f32)>,
    base_temperature: f32,              // K
    precipitation: f32,                 // 0 (arid) .. 1 (rain forest)
}
```

Sample the 3D temperature and moisture fields on the radial unit sphere scaled to the planetary radius. Latitude uses the same spin pole as circulation. Insolation, coastal humidity, the subtropical dry belt and the lapse rate shape local conditions. `surface_habitat` and the batch surface sampler resolve these fields with the same noise seeds and biome table as chunk generation.

The (temperature, moisture) pair maps to a biome via a Whittaker-style classification grid:

| | Dry | Moderate | Wet |
|---|---|---|---|
| **Hot** | Desert | Savanna | Tropical forest |
| **Temperate** | Grassland | Temperate forest | Swamp at the water table, temperate forest on higher ground |
| **Cold** | Tundra | Boreal forest, thinning to taiga below 265 K | Snow forest |
| **Frozen** | Ice desert | Ice desert | Glacier |

At the cold forest margin, sites too dark or too cold for frost pine seedlings become tundra. Below 245 K only wet regions accumulate glaciers. The mangrove root zone extends two metres above sea level. Local moisture relative to the biome’s usual precipitation limits tree establishment and projected canopy cover alike.

Each planet resolves classes against its own biome table. Relief changes continuously with the geological province. Sand settles in asymmetric dunes in desert basins, ice sheets smooth lowlands around exposed peaks, and rocky worlds distinguish collapsed vents, eroded caps and impact rims. Mineral biomes have their own deposits and no unregistered vegetation or animals.

`assets/biomes.toml` defines all biome types.

### Cave generation

Underground cave systems are generated with 3D worm noise.

**Algorithm**: `fastnoise_lite::Cellular` (Worley) in 3D after applying `domain_warp_3d` to the voxel's world coordinates. Voxels within `[min_depth_m, max_depth_m]` radially below `surface_radius` where the warped noise value exceeds `threshold` are carved to atmospheric gas (or vacuum on airless bodies), producing interconnected tunnel networks.

**Parameters per planet**:

```
CaveParams {
    frequency: f32,                     // 0.02 = sparse, 0.05 = dense
    threshold: f32,                     // higher = fewer caves
    warp_amplitude: f32,                // 3D domain-warp displacement (m)
    min_depth_m: i64,                   // radial depth below surface_radius
    max_depth_m: i64,
    lake_chance: f32,                   // probability of underground water pool per chamber
    crystal_chance: f32,                // probability of crystal/ore cluster per wall
    mushroom_chance: f32,               // probability of bioluminescent fungi per floor
}
```

**Cave features** (post-carve decoration pass, using radial inward/outward directions `-r_hat` / `+r_hat` rather than Cartesian `±Y` and independent RNG salts per feature):

- **Underground lakes**: detect enclosed cave-floor basins below a local radial minimum → flood-fill with `fluid_type = water, fluid_level = 255`
- **Ore clusters**: cave-wall voxels adjacent to carved space → seeded-RNG replacement with biome-weighted ore `MaterialId`
- **Stalactites/stalagmites**: detect radial ceiling (`+r_hat` solid) and floor (`-r_hat` solid) positions → grow tapered stone columns inward/outward along `∓r_hat`
- **Bioluminescent fungi**: radial floor voxels in caves → seeded-RNG placement of bioluminescent fungi material (`emission > 0`)

All probabilistic placement uses RNG seeded by `(planet.seed, chunk.x, chunk.y, chunk.z, "cave_decor")` so that regenerating a chunk reproduces identical results.

### Points of Interest (POI)

POIs are generated during chunk generation as deterministic structures placed at seed-determined locations.

A coarse-grained noise layer (period ≈ 2 000 m) identifies POI candidate positions. Each candidate is assigned a POI type based on altitude, biome, and planet type.

```
PoiDef {
    name: String,
    structure: PoiStructure,
    loot_table: Vec<(ItemId, u8, f32)>, // (item, max_count, probability)
    creature_spawns: Vec<(String, u8)>, // (species, count) — guardians
    min_spacing_m: u32,
}

PoiStructure {
    Ruin { footprint_m: (u8, u8), height_m: u8, material: MaterialId, decay: f32 },
    Cave { room_count: u8, corridor_width_m: u8 },
    Wreck { template: String },         // ship-wreck voxel template
    Anomaly { effect: AnomalyEffect },
}

AnomalyEffect {
    AntiGravity { radius_m: u8 },
    Radiation { intensity_sv_per_h: f32 },
    TemperatureExtreme { temperature_k: f32 },
}
```

POI definitions live in `assets/pois.toml`.

**Surface ruins**: BSP-subdivided footprints. Walls are stone or metal with seeded-RNG decay (voxels probabilistically removed based on `decay`). Interiors contain loot containers (block entities) and guardian creatures.

**Space debris**: abandoned ship wrecks in planetary orbits, generated as VoxelBody instances at orbit-height positions. Players can EVA into them, explore corridors, and salvage components.

**Anomaly zones**: special regions with modified physics parameters (anti-gravity = 0 m/s², radiation = high `radiation_flux`, extreme temperature). Contain rare minerals only found under these conditions.

All POI generation is deterministic: `generate_poi(planet, region_coord, seed) -> Option<PoiInstance>`. Same seed + same coordinate = same POI every time.

### Vegetation generation

After terrain layer fill, the chunk generator places mature vegetation oriented along the local radial surface normal `r_hat`:

1. Enumerate deterministic spherical Poisson-disk tree anchor candidates across `coord` and its 26 neighbouring chunks (any neighbour within maximum canopy radius `R_max = 32 m`), seeded by `(planet.seed, anchor_chunk_coord, "trees")` so `min_spacing_m` holds seamlessly across chunk boundaries.
2. Confirm each anchor lies on the true exterior planetary surface (`|d - surface_radius| <= 1.5 m`, solid below along `-r_hat`, open atmosphere above along `+r_hat` — never inside underground caves).
3. Select biome and tree species from `BiomeDef`, evaluate the deterministic L-system + space-colonization skeleton in a local tangent frame aligned to `r_hat`, trace a face-connected spine along each segment and retain the full branch radius. Resolve corner crossings before clipping to the destination chunk so that branches meet across boundaries.
4. Grass/flowers: probabilistic single-voxel placement on exterior soil-type surface voxels (`+r_hat` cell).

This is part of the pure deterministic `generate_chunk` function. Trees produced this way are **mature**: no `ActiveChunks.vegetation` registration. Only player-planted saplings go through the growth simulation in spec 04b. The boundary is therefore: terrain generation produces fully-grown forests; player agriculture produces growing saplings.

## Camera-relative rendering

World coordinates use `i64`, providing astronomical range. GPU shaders operate in `f32`, where precision degrades beyond ~2¹⁶ units from the origin (visible as vertex/surface jitter). The rendering system uses **camera-relative coordinates**: all positions are transformed to `(world_pos - camera_pos)` on the CPU before GPU upload, keeping shader-space values small and centred near zero. This applies to:

- Ray march origin and chunk offsets in `raymarch.wgsl`
- VoxelBody positions in physics rendering
- Atmospheric and cloud integration points
- Light source positions

The camera itself is always at the origin in shader space. This is a standard technique (used in KSP, Star Citizen, Space Engineers) that eliminates floating-point jitter at any world coordinate.

## Block entity state

Certain blocks (processing blocks, containers, machines, signs) carry state beyond the material/fluid/thermal voxel payload. This state is stored in **sparse per-chunk overlays** indexed by `LocalPos`, following the same pattern as the agriculture overlay:

- `ChunkBlockEntities: FxHashMap<LocalPos, BlockEntity>`
- `BlockEntity` covers stateful blocks: `Container(Inventory)`, `Processor(ScriptState)`, `Machine(MachineState)`, `Mechanical(MechanicalState)`, `MarketTerminal(MarketTerminalState)`, `Sign(String)`, or a small named-slot composition where one block hosts both a processor and a machine.
- Only chunks with block entities allocate the map — the vast majority of chunks have none.
- Block entity state is persisted alongside chunk data in `CHUNK_TABLE` (bitcode-serialised inside the compressed chunk record) and retained in the packed snapshot on eviction.

This avoids bloating the per-voxel struct while providing extensible per-block state for industrial, scripting, and decoration systems.
