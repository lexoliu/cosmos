# 03. World, Voxel, and Planet Model

## Coordinate model

The codebase defines three coordinate types in `core/src/coord.rs`:

- `WorldPos { x: i64, y: i64, z: i64 }` — absolute world coordinate, sufficient for an astronomically large space
- `ChunkCoord { x: i32, y: i32, z: i32 }` — chunk grid coordinate, derived from `WorldPos` by Euclidean division
- `LocalPos { x: u8, y: u8, z: u8 }` — position within a chunk (0..31), derived from Euclidean remainder

Constants:

- `CHUNK_SIZE: usize = 32`
- `CHUNK_VOLUME: usize = 32 * 32 * 32 = 32768`

### Conversions

```
WorldPos::to_chunk_and_local() -> (ChunkCoord, LocalPos)
ChunkCoord::to_world_pos(LocalPos) -> WorldPos
LocalPos::to_index() -> usize          // x + y * 32 + z * 1024
LocalPos::from_index(usize) -> LocalPos
```

Euclidean division/remainder is used (not truncating division) to handle negative coordinates correctly. This is a critical invariant — truncating division would misplace voxels across chunk boundaries at negative coordinates.

### Direction

`core/src/direction.rs` defines `Direction` with six variants (PosX, NegX, PosY, NegY, PosZ, NegZ), providing `offset() -> (i32, i32, i32)` and `all() -> [Direction; 6]`.

## Voxel payload

A voxel carries the following data (defined conceptually in `core/src/voxel.rs`):

| Field | Type | Purpose |
|-------|------|---------|
| `material` | `MaterialId` (`u16`) | Material identity, 0 = vacuum, up to 65536 kinds |
| `fluid_type` | `u8` | Fluid species occupying this voxel |
| `fluid_level` | `u8` | Fluid fill level (0-255) |
| `temperature` | `u16` | Temperature in some encoded unit |
| `pressure` | `u16` | Pressure in some encoded unit |

This is intentionally compact and generic enough to support thermal, fluid, atmospheric, and industrial systems without per-voxel extensibility overhead.

## Material system

The material model in `core/src/material.rs` expresses the following properties for each material:

### Physical properties

| Field | Type | Purpose |
|-------|------|---------|
| `density` | `f32` | kg/m³, used for mass computation, buoyancy, and fluid layering |
| `phase_at_293k` | `Phase` | Solid / Liquid / Gas at room temperature |
| `melting_point` | `f32` | Temperature at which solid→liquid transition occurs |
| `boiling_point` | `f32` | Temperature at which liquid→gas transition occurs |
| `ignition_point` | `Option<f32>` | Temperature at which combustion begins (None = non-flammable) |

### Thermal properties

| Field | Type | Purpose |
|-------|------|---------|
| `thermal_conductivity` | `f32` | Heat transfer rate through the material |
| `specific_heat` | `f32` | Energy required to raise temperature by 1K per unit mass |
| `latent_heat_fusion` | `f32` | Energy absorbed/released during solid↔liquid transition |
| `latent_heat_vaporization` | `f32` | Energy absorbed/released during liquid↔gas transition |
| `viscosity` | `f32` | Fluid flow resistance, controls flow transfer rate |

### Mechanical properties

| Field | Type | Purpose |
|-------|------|---------|
| `hardness` | `f32` | Resistance to tool-based breaking |
| `tensile_strength` | `f32` | Resistance to being pulled apart (fracture threshold) |
| `compressive_strength` | `f32` | Resistance to compression |
| `slide_angle` | `f32` | Granular material slope threshold for sliding |

### Acoustic properties

| Field | Type | Purpose |
|-------|------|---------|
| `sound_absorption` | `[f32; 3]` | Low/mid/high frequency absorption coefficients |
| `sound_speed` | `f32` | Speed of sound through this material |

### Optical properties

`OpticalProps` is a nested struct, also uploaded to GPU for shading:

| Field | Type | Purpose |
|-------|------|---------|
| `albedo` | `[f32; 3]` | Base color (linear RGB) |
| `roughness` | `f32` | Surface roughness for Cook-Torrance BRDF |
| `metallic` | `f32` | Metallic vs dielectric (0.0-1.0) |
| `emission` | `f32` | Emissive intensity (HDR, can exceed 1.0) |
| `ior` | `f32` | Index of refraction (Fresnel computation) |
| `opacity` | `f32` | Transparency (1.0 = fully opaque) |
| `absorption` | `[f32; 3]` | Volumetric absorption per meter (used in SSS and water) |
| `subsurface` | `f32` | Subsurface scattering intensity (0.0 = opaque, 1.0 = translucent). Used for ice, wax, leaves, thin stone |
| `subsurface_color` | `[f32; 3]` | Subsurface scattering tint, defaults to albedo |

`OpticalProps` derives `bytemuck::Pod` and `encase::ShaderType` for zero-copy GPU upload.

### Behavioral tags

| Field | Type | Purpose |
|-------|------|---------|
| `granular` | `bool` | Whether this material falls like sand |
| `signal` | `SignalBehavior` | Role in signal network (wire, gate, sensor, actuator, timer, or none) |
| `is_soil` | `bool` | Whether this material can host soil state overlay |
| `is_farmland` | `bool` | Whether this material can host crop state overlay |

### MaterialRegistry

`MaterialRegistry` loads all material definitions from `assets/materials.toml` at startup. Materials are assigned contiguous `MaterialId` values, with vacuum always at ID 0. The registry provides `&self[MaterialId] -> &MaterialDef` for fast lookup.

The materials TOML file contains approximately 30 materials with complete physical parameters.

## Reactions

The codebase includes a material reaction registry in `core/src/reaction.rs`:

```
Reaction {
    reactant_a: MaterialId,
    reactant_b: MaterialId,
    min_temp: f32,
    product_a: MaterialId,
    product_b: MaterialId,
    heat_delta: f32,
}
```

`ReactionRegistry` loads from `assets/reactions.toml` and provides `find(a, b, temp) -> Option<&Reaction>`. The lookup is symmetric — `find(a, b, t)` and `find(b, a, t)` return the same result.

Reaction logic is treated as part of the simulation stack, not as a crafting table. Two adjacent voxels at sufficient temperature undergo reactions through the simulation tick, not through player menu actions.

## Chunk storage

### ChunkData

The chunk representation in `voxel/src/chunk.rs` separates dense material data from sparse extension data:

```
ChunkData {
    coord: ChunkCoord,
    material: Box<[MaterialId; CHUNK_VOLUME]>,   // 64 KB (u16 × 32768), always allocated
    ext: Option<Box<ChunkExtData>>,              // allocated on first fluid/thermal activity
}

ChunkExtData {
    fluid_type: [u8; CHUNK_VOLUME],     // 32 KB
    fluid_level: [u8; CHUNK_VOLUME],    // 32 KB
    temperature: [u16; CHUNK_VOLUME],   // 64 KB
    pressure: [u16; CHUNK_VOLUME],      // 64 KB
}
```

Design rationale:

- `material` uses `Box` to avoid stack overflow (64 KB is too large for the stack)
- `ext` is `Option<Box<...>>` — a single heap allocation for all extension data, created only when a chunk first encounters fluid or thermal activity. Most chunks (uniform air, solid rock) never allocate extension data.
- `get(LocalPos) -> Voxel` / `set(LocalPos, Voxel)` with lazy `ext` allocation on write
- `is_uniform() -> bool` for fast detection of chunks where all voxels share the same material (enables S64 compression to a single node)

### Chunk memory pool

Chunk material arrays (`Box<[MaterialId; CHUNK_VOLUME]>`, 128 KB each) are allocated and dropped frequently as the player moves — view-distance edge chunks are created and discarded every few seconds. Routing every allocation through the system allocator adds measurable overhead under load.

A dedicated chunk pool pre-allocates a fixed number of material arrays. When a chunk is unloaded, its backing array returns to the pool instead of being freed; when a new chunk is needed, the pool hands out a recycled array (zeroed on return) instead of calling the allocator. This is distinct from `bumpalo` (per-frame scratch memory) — chunk arrays are long-lived, cross-frame data.

Pool sizing: initial capacity = view-distance shell volume (e.g., 2,000 for 8-chunk radius), grows on demand, shrinks on sustained low usage.

## World indexing

`voxel/src/world.rs` implements `VoxelWorld`:

```
VoxelWorld {
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    dirty: FxHashSet<ChunkCoord>,
}
```

Operations: `get_chunk`, `get_chunk_mut`, `get_or_create_chunk`, `get_voxel(WorldPos)`, `set_voxel(WorldPos, Voxel)`, `remove_chunk`, `dirty_chunks() -> impl Iterator<Item = ChunkCoord>`.

Setting a voxel automatically marks the containing chunk as dirty for S64 rebuild and GPU re-upload.

### Future storage evolution

The current `FxHashMap` is acceptable for early development. The active direction pushes toward a more locality-aware storage model for server-scale execution:

- contiguous pools (Vec/slab-backed storage with index tables)
- spatial ordering of chunks in memory (Hilbert or Morton curve as memory layout strategy)
- separate index tables for O(1) lookup
- NUMA-aware allocation for high-core-count servers

This is treated as an optimization pass (Phase 11), not a blocking redesign.

## Planets

### Planet definition

Planets are modeled as deterministic definitions in `planet/src/`:

```
PlanetDef {
    name: String,
    center: WorldPos,
    radius: i64,
    seed: u64,
    surface_material: MaterialId,
    subsurface_material: MaterialId,
    core_material: MaterialId,
    has_atmosphere: bool,
    atmosphere_height: i64,
    sea_level: Option<i64>,
    sea_material: MaterialId,
    noise_params: NoiseParams,
    spawn_point: Option<WorldPos>,    // required for the starter planet
}
```

`PlanetRegistry` loads definitions from `assets/planets.toml`.

The world model is a **single shared voxel space**. A planet is not a special scene type — it is a region with particular density, terrain, atmosphere, ocean, and resource parameters. Traveling between planets means flying through the same coordinate space.

### Chunk generation

`planet/src/generator.rs` provides `generate_chunk(planet: &PlanetDef, coord: ChunkCoord) -> ChunkData`:

For each voxel, the generator:

1. Computes world coordinate → distance to planet center `d`
2. Runs fastnoise-lite 3D domain-warped simplex noise → terrain height offset `h`
3. Fills layers based on distance:
   - `d < radius * 0.3 + h_core` → `core_material` (planetary core)
   - `d < radius - 5 + h_sub` → `subsurface_material`
   - `d < radius + h_surface` → `surface_material`
   - `sea_level.is_some() && d < sea_level && d >= radius + h` → `sea_material` (liquid fill)
   - `d < radius + atmosphere_height` → air (`MaterialId = 1`)
   - else → vacuum (`MaterialId = 0`)
4. Sets atmospheric pressure via exponential decay: `P0 * exp(-altitude / scale_height)`
5. Sets temperature via altitude linear decrease + latitude modulation

The function is pure and deterministic — same planet definition and chunk coordinate always produce the same chunk data.

### Lazy generation and caching

`VoxelWorld` integrates with `PlanetRegistry`:

- On `get_chunk()` cache miss: check if the coordinate falls within any planet's range → generate on demand and cache
- Coordinates outside all planet ranges → `None` (vacuum)
- Ray march shader treats missing chunks as vacuum — rays pass straight through

### Batch parallel generation

When a player moves to a new area, all missing chunks within view distance are collected → `rayon::par_iter` parallel-generates them (pure function, inherently dependency-free) → batch-inserted into `VoxelWorld`.

Async bridge: `tokio::task::spawn_blocking(|| rayon_batch_generate(...))` bridges to the IO thread pool, with results returned via oneshot channel to the game thread.

### Planet diversity and biomes

The plan extends generation toward:

- richer biome systems within each planet
- weather coupling (wind, precipitation)
- atmospheric composition variation
- POI placement (caves, ruins, resource clusters)
- exploration reward distribution

These are future extensions of the same deterministic generation pipeline.

## Camera-relative rendering

World coordinates use `i64`, providing astronomical range. However, GPU shaders operate in `f32`, where precision degrades beyond ~2¹⁶ units from the origin (visible as vertex/surface jitter). The rendering system uses **camera-relative coordinates**: all positions are transformed to `(world_pos - camera_pos)` on the CPU before GPU upload, keeping shader-space values small and centered near zero. This applies to:

- Ray march origin and chunk offsets in `raymarch.wgsl`
- VoxelBody positions in physics rendering
- Atmospheric and cloud integration points
- Light source positions

The camera itself is always at the origin in shader space. This is a standard technique (used in KSP, Star Citizen, Space Engineers) that eliminates floating-point jitter at any world coordinate.

## Block entity state

Certain blocks (processing blocks, containers, machines, signs) carry state beyond the material/fluid/thermal voxel payload. This state is stored in **sparse per-chunk overlays** indexed by `LocalPos`, following the same pattern as the agriculture overlay:

- `ChunkBlockEntities: FxHashMap<LocalPos, BlockEntity>`
- `BlockEntity` is an enum: `Container(Inventory)`, `Processor(ScriptState)`, `Machine(MachineState)`, `Sign(String)`, etc.
- Only chunks with block entities allocate the map — the vast majority of chunks have none
- Block entity state is persisted alongside chunk data in `CHUNK_TABLE` (bitcode-serialized)

This avoids bloating the per-voxel struct while providing extensible per-block state for industrial, scripting, and decoration systems.
