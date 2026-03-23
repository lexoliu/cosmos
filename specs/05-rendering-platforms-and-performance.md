# 05. Rendering, Platforms, and Performance

## Rendering philosophy

The project is built around a compute-first rendering stack. There are no vertex/fragment shaders, no meshes, and no draw calls. Every pixel is produced by compute shader dispatches.

All intermediate textures use `rgba16float` (HDR). Conversion to display format happens only in the final composite pass. All random sampling is driven by precomputed Spatiotemporal Blue Noise (STBN) textures.

## Sparse 64-Tree (S64)

### Why not flat arrays?

A flat array (32³ = 32768 × u16) costs 64 KB per chunk. Most chunks are uniform (all stone, all air), wasting memory.

### Why not octrees?

Traditional SVOs have only 8 children per node, requiring 5 levels to cover 32³. Each level requires an indirect memory access.

### S64 design

Based on 2024 research by dubiousconst282:

- Each node has 64 children (4×4×4), covering 32³ in only 3 levels
- A `u64` bitmask marks non-empty children; population count computes offsets
- Memory: ~0.19 bytes/voxel (uniform regions have near-zero overhead)
- GPU ray march skips entire 4×4×4 empty blocks, 2-3× faster than per-voxel DDA

### CPU/GPU split

- **CPU side**: flat array (`Box<[MaterialId; CHUNK_VOLUME]>`) for easy modification. Dirty chunks trigger S64 rebuild.
- **GPU side**: S64 structure for efficient ray marching. Uploaded as compressed tree data.

S64 rebuild is parallelized: dirty chunks are processed via `rayon::par_iter` (each rebuild is a pure function `&ChunkData → S64`, inherently dependency-free).

**Fine-grained dirty tracking**: dirty state is tracked at L1 granularity (64 sub-nodes of 4×4×4 voxels each) via a `u64` bitmask per chunk. A single-voxel edit sets only the corresponding L1 bit; the S64 rebuild traverses only the flagged L1 subtree branches instead of the full 32,768-voxel array. Point edits (the most common case — player placing/breaking a block) cost up to 1/64th of a full rebuild. Bulk edits (explosions, generation) set all bits and rebuild the entire tree as before.

The codebase implements S64 in `render/src/s64/mod.rs` with `S64` (containing `data: Box<[u64]>`) and `S64Builder`.

## GPU architecture

### Bindless resources

All chunk S64 data lives in a single large storage buffer. An index table maps `ChunkCoord → buffer offset`. Shaders access any chunk by looking up the index table — no per-chunk rebinding.

### Indirect dispatch

The CPU does not determine exact compute workload. The GPU uses indirect dispatch based on visible chunk count, self-dispatching the appropriate work volume.

### Async compute

Transfer (chunk upload) and compute (ray march, shading) are built as independent `CommandEncoder` submissions via separate `queue.submit()` calls, allowing driver-level overlap.

### Ring buffer streaming upload

Chunk data uploads use a pre-allocated ring staging buffer to avoid per-frame allocation. Only dirty chunks are uploaded.

### UMA zero-copy path

On unified memory platforms (especially Apple Silicon):

- If `MAPPABLE_PRIMARY_BUFFERS` is supported: use shared `MAP_WRITE | STORAGE` buffers for S64 uploads
- CPU rebuilds chunk S64 data (via rayon) → writes directly into GPU-visible shared memory
- GPU ray march passes read from that shared buffer directly
- **Fallback**: platforms without UMA support use `queue.write_buffer()` + staging buffer

This is expressed as a capability path, not a hardcoded platform check.

## Level of detail (LOD) via S64 hierarchy

The S64 tree is inherently a multi-level LOD structure. The rendering system exploits this to provide vast view distances without loading every distant chunk at full precision. The goal is: **distant terrain has visible silhouettes — no void, no fog wall** — while keeping memory bounded.

### Distance bands

| Distance | Chunk count | S64 level | Per-chunk memory | Total memory | Visual |
|----------|------------|-----------|-----------------|--------------|--------|
| 0-8 chunks | ~2,000 | L2 (full leaf) | 64 KB | 128 MB | Full voxel precision, per-voxel ray march |
| 8-32 chunks | ~30,000 | L1 | ~2 KB | 60 MB | 4× resolution reduction, ray steps jump 4 voxels. Indistinguishable at distance. |
| 32-128 chunks | ~200,000 | L0 | ~64 B | 12 MB | Entire chunk as 64-bit bitmask. Ray steps jump 32 voxels. Mountain silhouettes correct, details blurred. |
| 128+ chunks | — | Impostor/sphere | 0 | ~few MB | No voxel data loaded. Planets rendered as spheres with atmosphere shader. |

**Total**: approximately **200 MB** of voxel data provides 128 chunk = 4096 voxel ≈ 4 km all-directional view distance with continuous terrain from feet to horizon to sky.

### Why this works visually

**Atmospheric scattering covers LOD transitions.** The aerial perspective system physically correctly overlays blue haze on distant objects — real mountains kilometers away appear bluish too. This naturally masks precision loss at LOD boundaries. Players see "distance naturally blending into atmosphere," not "suddenly getting blurry."

**Planetary curvature helps.** With finite planet radius (e.g., starter planet radius ~5000 voxels ≈ 160 m), the horizon cuts off the view line a few hundred meters away on the surface. Infinite view distance is unnecessary. The only scenario requiring extreme distance is viewing planets from space — but a planet from orbit is just a sphere with atmosphere and procedural surface coloring, not per-voxel rendering.

### LOD transition: no pop-in

When a player approaches, chunks upgrade from L0 → L1 → L2. Instantaneous switching would cause visible detail pop-in. Solutions:

- **Temporal fade**: new LOD fades in while old LOD fades out
- **Denoise integration**: the temporal reprojection in the denoise pass naturally smooths transitions over several frames
- **Atmospheric cover**: distance haze at the transition boundary already provides visual masking

### Mobile viability

L1 and L0 data is tiny — 128-chunk view distance adds only ~70 MB of distant data. The real mobile constraint is GPU ray march step count, but distant L0/L1 rays take huge steps (32 voxels per step at L0), making far-field ray march cost negligible — most rays traverse the entire distant range in tens of steps.

### View distance frustum culling

Regardless of LOD level, chunks outside the camera frustum are skipped entirely. Frustum culling checks chunk AABBs against the 6 frustum planes.

**CPU-side culling drives selective GPU upload**: after the frustum test, only chunks in the visible set have their S64 data uploaded (or kept resident) in the GPU storage buffer. The bindless index table is rebuilt per-frame to reference only visible chunks. This bounds GPU storage buffer size to the visible working set rather than the full loaded world, and reduces ray march index-table search space proportionally.

## Rendering pipeline

The full compute pipeline processes frames in the following order:

```
Ray March (primary rays)
    → G-buffer (position/depth, normal/material, motion vectors)
        → Shade (direct lighting, Cook-Torrance GGX BRDF)
            → Shadow rays (soft shadows via STBN-jittered sun direction)
                → Global Illumination (ReSTIR GI, 1 ray per pixel at half resolution)
                    → Temporal-Spatial Denoise
                        → Reflections (GGX importance sampling at half resolution)
                            → Subsurface Scattering (ice, wax, leaves)
                                → Atmosphere (Bruneton/Hillaire LUT-based)
                                    → Aerial Perspective (froxel volume)
                                        → Volumetric Light Shafts
                                            → Volumetric Clouds
                                                → Bloom (threshold extract + progressive downsample/upsample)
                                                    → Eye Adaptation (luminance histogram + pupil model)
                                                        → Tone Mapping (AgX)
                                                            → Composite + egui overlay → Surface
```

All passes are compute shaders. Shader modules are composed via naga-oil `#import` directives.

### Primary ray march — `raymarch.wgsl`

- `@compute @workgroup_size(8, 8, 1)` — 64 pixels per workgroup
- Uniform buffer: camera position (`vec3f`), rotation (`mat3x3f`), FOV, resolution
- Storage buffer: chunk S64 tree data (bindless index table)
- Storage buffer: material optical properties table
- **S64 accelerated traversal**: ray enters chunk → check L0 bitmask → empty chunk skipped entirely → L1 4×4×4 blocks skip large empty regions → leaf level does per-voxel DDA
- Outputs G-buffer (storage textures):
  - `position_depth`: `rgba32float` — xyz = relative position, w = depth
  - `normal_material`: `rgba32uint` — xyz = encoded normal, w = materialId
  - `motion`: `rg16float` — motion vectors

### Shading — `shade.wgsl`

Reads G-buffer + material optical properties table.

**Cook-Torrance GGX BRDF** (physically correct):

```
F0 = mix(((ior - 1) / (ior + 1))², albedo, metallic)
Diffuse = (1.0 - metallic) * albedo / PI     (energy-conserving)
Specular = D_GGX * G_Smith * F_Schlick / (4 * NdotV * NdotL)
Lo = (kD * diffuse + specular) * NdotL * sun_radiance
```

Shared BRDF functions in `assets/shaders/common/brdf.wgsl`:

- `D_GGX(NdotH, roughness)` — GGX normal distribution
- `G_Smith(NdotV, NdotL, roughness)` — geometric occlusion
- `F_Schlick(cos_theta, F0)` — Fresnel
- `cook_torrance(N, V, L, albedo, roughness, metallic, ior)` — combined

Additional per-pixel:

- Voxel AO: check 8 corner neighbors of the hit voxel for occupancy
- Emission: `albedo * emission` in HDR space (not clamped, values can far exceed 1.0)

Output: `storage texture 2d<rgba16float>` (HDR intermediate buffer).

### Shadows — `shadow.wgsl`

Per G-buffer pixel: cast ray toward sun direction using S64-accelerated march → shadow mask texture. STBN-jittered sun sample direction provides soft shadows.

### Global illumination — `gi.wgsl` (ReSTIR GI)

Replaces brute-force multi-ray sampling:

- Each pixel fires **1 GI ray** (STBN-driven direction sampling)
- **Default half resolution**: GI and reservoir operate at half-res, upsampled via motion vectors + denoise
- Per-pixel reservoir maintains candidate sample + weight + M count
- **Temporal reuse**: motion vectors fetch history samples from previous frame's reservoir
- **Spatial reuse**: resample 3-5 candidates from neighboring pixel reservoirs
- Output: indirect light color + confidence texture
- Result: 4× performance improvement over traditional 4-ray approaches at equivalent quality

### Temporal-spatial denoise — `denoise.wgsl`

- Temporal reprojection via motion vectors
- Weighted blend (~0.05 current + ~0.95 history; ReSTIR already significantly denoises, allowing aggressive history weight)
- Disocclusion detection (depth/normal inconsistency) → increase current frame weight
- Optional: à-trous wavelet spatial filter (3-5 passes, exponentially expanding kernel)

### Reflections — `reflect.wgsl`

- Trigger: `metallic > 0.0 || roughness < 0.5`
- **Default half resolution** (including Ultra preset)
- **GGX importance sampling**: STBN-driven random values sample microfacet normal H → reflection direction `R = reflect(-V, H)`. Naturally produces sharp reflections on smooth surfaces, blurry on rough surfaces.
- **Fresnel weighting**: `F_Schlick(VdotH, F0)` controls reflection intensity. Dielectrics (glass, water) reflect strongly at grazing angles.
- **Kulla-Conty energy compensation**: precomputed 32×32 `r16float` LUT (GPU compute at startup), prevents rough metals from being too dark.
- Reflection hits on emissive surfaces contribute indirect lighting (unified with ReSTIR reservoir).
- Shared utilities: `assets/shaders/common/importance_sample.wgsl` (GGX importance sampling + PDF)

### Subsurface scattering — `sss.wgsl`

For ice, wax, leaves, thin stone, and other translucent materials:

- Triggered when `OpticalProps.subsurface > 0`
- Cast short ray along `-N` (inward) using S64 traversal, count same-material voxels traversed → thickness estimate
- `sss = subsurface_color * exp(-thickness * absorption) * wrap_diffuse(N, L, subsurface)`
- `wrap_diffuse(N, L, w) = max(0, (dot(N,L) + w) / (1 + w))²` — light wrapping around object edges
- Additive to shade pass output
- Visual effect: ice glows blue-white when backlit, leaves transmit sunlight, thin stone subtly translucent

### Atmosphere — Bruneton/Hillaire precomputed LUT model

**Precomputation** (`atmosphere_lut.wgsl`):

- Per-planet, generated once (regenerated on atmosphere parameter changes)
- **Transmittance LUT**: 256×64 `rg16float`, indexed by (altitude, sun_zenith_cos) → Rayleigh + Mie optical depth
- **Multi-scattering LUT**: 32×32 `rg16float`, 2nd+ order multiple scattering
- Parameters derived from `PlanetDef`: `atmosphere_height` → Rayleigh/Mie scale heights

**Runtime rendering** (`atmosphere.wgsl` + `aerial_perspective.wgsl`):

- **Sky**: rays that miss geometry → 16-32 sample steps along view ray using LUT lookups (far cheaper than raw integration)
- **Aerial perspective**: rays that hit geometry → accumulate inscattered light + transmittance between camera and hit point. Stored in 3D froxel volume (160×90×64 `rgba16float`, ~7.4 MB). Froxels update at reduced frequency (every 2 frames or on wind/sun change), stabilized with temporal reprojection.
- **Sun disk**: limb darkening + transmittance LUT provides correct reddening at sunset

### Water rendering — `water.wgsl`

Water surface height + Gerstner wave normals + Fresnel + Snell refraction + per-meter underwater absorption. Wind speed from weather system modulates Gerstner wave amplitude.

**Underwater rendering**: when the camera is submerged, the pipeline switches to an underwater mode:

- **Volumetric absorption**: exponential color attenuation along the view ray using `OpticalProps.absorption` per meter (red light absorbed first, producing the characteristic blue-green tint at depth)
- **Underwater god rays**: volumetric light shafts cast through the water surface, modulated by wave normal refraction (sunlight caustic patterns on the seabed)
- **Scattering fog**: forward-scattering Henyey-Greenstein phase function produces the characteristic underwater haze, density increasing with depth
- **Surface seen from below**: total internal reflection at steep angles (Snell's law, IOR 1.33), Fresnel-weighted sky visibility at shallow angles

### Procedural material textures — `procedural_tex.wgsl`

- GPU-side 3D noise with triplanar projection → albedo/roughness modulation
- **Normal mapping**: noise function partial derivatives (finite differences or analytical) generate surface normal perturbation, adding micro-detail to flat voxel faces
- **Parallax occlusion mapping**: height-field noise → parallax UV offset, simulating bumps and grooves on voxel surfaces (stone cracks, brick grooves)

### Volumetric effects

**Volumetric light shafts** (`volumetric.wgsl`): atmospheric path of sunlight → god rays. Leverages transmittance LUT for acceleration.

**Volumetric clouds** (`clouds.wgsl`):

- Ray-march spherical shell region (cloud_base_altitude → cloud_top_altitude, per-planet)
- **Density field**: 3D Worley noise base shape (128³ tile, GPU-precomputed at startup) + high-frequency 3D noise erosion (32³) + 2D weather map controlling coverage and type
- **Lighting**: per sample point, march 6 steps toward sun to estimate in-scatter using transmittance LUT
- **Scattering**: dual-lobe Henyey-Greenstein phase function (forward + backward scattering → silver lining effect)
- **Performance**: half resolution + temporal-spatial reprojection + 4-frame checkerboard
- **Wind coupling**: weather map UV offset by wind field → clouds move with wind

### Spatiotemporal Blue Noise (STBN)

Precomputed 128×128×64 blue noise texture (Void-and-Cluster algorithm), including scalar and vec2/vec3 variants. Uploaded as 3D texture.

Shader sampling: `fract(stbn[pixel % 128][frame % 64] + golden_ratio * frame)` — eliminates inter-frame correlation while maintaining spatial blue noise properties.

All random sampling in the pipeline (GI, AO, shadow softness, reflection blur) is STBN-driven. Converges 2-4× faster than white noise at the same sample count.

### Point lights — `shade.wgsl`

The shading pass handles both the sun (directional light) and in-world point light sources:

**Light sources**: any voxel with `OpticalProps.emission > 0` is a potential point light. Torches, campfires, furnaces, lava, bioluminescent fungi, glowing creature parts, thruster flames, and powered lamp blocks all produce light through the same mechanism.

**Light collection**: each frame, the CPU scans active chunks near the camera for emissive voxels and uploads the brightest N (default: 64) as a structured buffer of point lights:

```
PointLight {
    position: vec3f,                    // camera-relative
    color: vec3f,                       // emission color (from OpticalProps.albedo * emission)
    intensity: f32,                     // emission strength
    radius: f32,                        // attenuation radius (based on intensity)
}
```

**Shading integration**: the shade pass iterates over the point light buffer for each pixel. Attenuation: `1.0 / (1.0 + dist² / radius²)`. The same Cook-Torrance BRDF is used for point lights as for sunlight. Shadow rays for point lights are optional and budget-limited (top 4 brightest lights cast shadows via S64 ray march).

**Emissive voxel glow**: emissive voxels write their emission color directly to the HDR buffer in the shade pass, independent of external lighting. Bloom then naturally produces the glow halo. Combined with GI (ReSTIR), emissive voxels bounce colored light onto surrounding surfaces — a torch illuminates a cave with warm orange indirect light.

### Particle system — `particle.wgsl`

A GPU-driven particle system implemented entirely in compute shaders:

**Particle buffer**: a fixed-size structured buffer (default: 100,000 particles) managed as a free-list on the GPU.

```
Particle {
    position: vec3f,
    velocity: vec3f,
    color: vec4f,                       // RGBA, alpha for opacity fade
    size: f32,
    life: f32,                          // remaining lifetime (seconds)
    max_life: f32,
    emitter_type: u32,                  // determines behavior in update shader
}
```

**Three compute passes per frame**:

1. **Emit** (`particle_emit.wgsl`): CPU uploads emitter commands (position, type, count) via a small command buffer. Compute shader allocates particles from the free-list and initializes them.

2. **Update** (`particle_update.wgsl`): each particle advances by `dt`. Gravity, wind (from weather system), drag, and type-specific forces applied. Life decremented. Dead particles return to free-list. S64 collision: particles that enter solid voxels are killed (or bounce, depending on type).

3. **Render** (`particle_render.wgsl`): particles are rendered as small quads (billboard-facing camera) into the HDR buffer. Depth-tested against the G-buffer depth. Additive blending for fire/sparks, alpha blending for smoke/dust.

**Particle emitter types**:

| Type | Visual | Trigger |
|------|--------|---------|
| Mining debris | Small stone/dirt fragments, ballistic arc, short life | Block broken |
| Block place | Dust puff, fade out | Block placed |
| Fire | Orange-yellow flickering points, upward drift, fade | Burning voxels |
| Smoke | Gray-dark billowing, upward drift, slow fade | Fire, furnace, exhaust |
| Sparks | Bright points, ballistic + bounce | Welding, metal impact |
| Rain | Vertical streaks, wind-drifted | Weather system precipitation |
| Snow | Slow-falling white flakes, wind-drifted | Weather system, frozen biome |
| Thruster exhaust | Bright cone, high velocity | Ship thruster active |
| Explosion | Radial burst + debris + smoke | TNT, projectile impact |
| Water splash | Upward spray, short life | Entity enters water |
| Leaf rustle | Green specks drifting downward | Wind through tree canopy |
| Lava bubble | Orange-red, upward pop, short life | Lava surface |

**Performance**: particle update and render are compute dispatches — no CPU per-particle work after emission. The fixed buffer size caps GPU cost. DRS reduces particle render resolution along with the main pipeline.

### Celestial rendering — `sky.wgsl`

The sky beyond the atmosphere contains stars, distant planets, and the sun disk:

**Star field**: a precomputed cubemap (1024×1024 per face, `r11g11b10float`) generated at startup from a deterministic star catalog (seed-based):

- ~5000 visible stars with varying brightness and color temperature (blue-white to orange-red)
- Milky Way band: high-density star region along a great circle (Perlin noise density modulation)
- Stars twinkle via per-star phase offset + atmospheric scintillation model (amplitude decreases with altitude)

The star cubemap is sampled for rays that miss all geometry and atmosphere. Stars are visible through the atmosphere with atmospheric extinction applied (dimming near horizon).

**Sun**: the sun is a directional light source. Its position is determined by world time:

```
Day/night cycle:
- One full cycle = 24,000 ticks (20 minutes real time at 20 Hz)
- Sun angle = 2π * (world_tick % 24000) / 24000
- Sun direction = (cos(angle), sin(angle), 0) rotated by planet axial tilt
```

The sun disk is rendered in the atmosphere shader with limb darkening and transmittance-based reddening at sunset. Bloom produces the sun's visible corona.

**Planets in sky**: other planets visible from a planet's surface or from space are rendered as spheres with:

- Albedo based on planet surface material (blue-green for temperate, red for volcanic, white for frozen)
- Atmospheric rim glow (reusing atmosphere LUT with the target planet's parameters)
- Phase illumination (crescent/gibbous based on sun-planet-viewer angle)
- Angular size computed from actual distance and radius

**Moon/satellite rendering**: planets can define satellites in `planets.toml`. Satellites orbit their parent and are rendered as smaller planetary spheres with the same pipeline.

**Space background**: in deep space (no nearby planet), the full star cubemap is visible in all directions. The atmospheric layer only applies when within a planet's `atmosphere_height`.

### Final composite — HDR pipeline

Composition order:

```
shade (direct light + point lights, BRDF) → HDR buffer
+ GI (indirect light) → additive
+ reflections → additive
+ SSS → additive
+ particles → blend/additive
+ atmosphere / aerial perspective → blend
+ clouds → composite
+ volumetric light shafts → additive
+ celestial (stars, planets) → background
→ bloom pass
→ eye adaptation
→ tone mapping (AgX) → sRGB → surface
```

**Bloom** (`bloom.wgsl`):

- Threshold extraction: `luminance > bloom_threshold` (HDR space, default 1.0 — any pixel brighter than "white")
- 6-level downsample (13-tap tent filter) + progressive upsample blend
- Weight ~0.04, producing glow on emission, sun, lava, explosions

**Eye adaptation** (`exposure.wgsl`):

Not camera exposure — a pupil model:

- Compute current frame luminance histogram (64 bins, compute parallel reduction)
- Pupil contraction model: `target_adaptation = log2(avg_luminance)`
  - Bright → dark: slow (~5 seconds), modeling pupil dilation + rhodopsin resynthesis
  - Dark → bright: fast (~1 second), modeling pupil contraction
  - `adaptation = lerp(adaptation, target, speed * dt)`
- Output: `exposure` uniform for tone mapping

**Tone mapping**: AgX (superior to ACES — better highlight color preservation; flames and lava do not shift orange). WGSL implementation is approximately 20 lines (matrix transform + 1D curve).

**HDR display output**: when surface format is `Rgba16Float`, skip tone mapping and output scRGB linear values directly. When surface is `Bgra8UnormSrgb`, apply tone mapping + sRGB OETF. Controlled by a uniform flag.

**HDR surface format negotiation**: `render/src/context.rs` queries `surface.get_capabilities(adapter)` at initialization, preferring `TextureFormat::Rgba16Float` for HDR display output, with fallback to `Bgra8UnormSrgb`.

## Quality philosophy: console-grade unified rendering

The rendering quality model follows a **console-game philosophy**: every visual feature is always enabled. Different hardware produces images that differ in resolution and clarity, **never in content**. A player on low-end hardware sees the same GI, reflections, clouds, SSS, and atmosphere as a player on high-end hardware — just at lower internal resolution.

This is a deliberate departure from traditional PC quality presets that toggle features on/off. The rationale:

- **Visual consistency**: all players see the same game. No "I turned off reflections and the puzzle hint disappeared."
- **DRS handles performance**: dynamic resolution scaling, temporal upscaling, and frame interpolation absorb hardware variance far more gracefully than feature toggles.
- **Simplicity**: fewer knobs = fewer combinations to test = fewer bugs.

### Quality tiers

`render/src/quality.rs` defines a minimal set of quality tiers. All tiers run the full rendering pipeline (ray march, GI, reflections, atmosphere, clouds, SSS, bloom, volumetrics). The differences are purely in **sampling quality** — how many samples, at what resolution:

| Setting | Standard | High |
|---------|----------|------|
| Shadows | Soft 4 tap | Soft 16 tap |
| Reflections | Half res, single bounce | Half res, multi-bounce |
| Clouds | Half-res volumetric | Full-res volumetric |
| Denoise | Temporal + spatial 3 pass | Temporal + spatial 5 pass |
| Bloom | Half-res 4 levels | Full-res 6 levels |

Features that are **always on at full quality** regardless of tier: GI (ReSTIR 1 ray at ½ res), atmosphere (LUT sky + aerial perspective + froxels), SSS (thickness model).

**Default**: High. DRS automatically adapts internal resolution to maintain frame budget.

### No feature toggles

The following are **never disabled**:

- Ray tracing (S64 compute or hardware-accelerated — always active)
- Global illumination (ReSTIR GI)
- Subsurface scattering
- Atmospheric scattering and aerial perspective
- Eye adaptation and HDR pipeline
- Bloom

If hardware cannot sustain the frame budget at minimum internal resolution (50%), the DRS controller reduces sampling counts (cloud steps, volumetric steps, GI candidates) before ever considering feature removal.

## Dynamic resolution scaling (DRS)

Console-grade adaptive resolution is the **primary** mechanism for hardware variance, not quality presets:

- Target frame time: 16.6 ms (60 fps)
- **GPU time measurement**: prefer `wgpu::QueryType::Timestamp` for GPU-side timing; fall back to CPU frame time when unavailable
- **Unified upscaler/DRS control**: `DynamicResolutionController` outputs not just `RenderScale` but also jitter sequence, history reset, and upscaler sharpen strength, ensuring stable visual quality
- **Feedback controller**: GPU time drives smooth control (EMA + PID-like gain limiting), preventing resolution oscillation
- On GPU overbudget: progressively lower internal resolution (1.0 → 0.9 → ... → 0.5), simultaneously reduce cloud ray-march steps, volumetric steps, and GI candidate count
- On GPU headroom: gradually restore to 1.0

Combined with temporal upscaling (ComputeTAAU / MetalFX / DLSS) and optional frame interpolation, even low-end hardware maintains a consistent visual experience at reduced resolution rather than a degraded feature set.

**Architecture**: DRS does not scatter across passes. `DynamicResolutionController` (Rust) outputs a single `RenderScale` (0.5..=1.0). All resolution-dependent textures and dispatches read from this single source.

## Platform capability layer

`render/src/platform.rs` encodes platform selection policy. The `PlatformCapabilities` struct detects GPU capabilities at initialization and selects backends:

### Ray tracing backends

| Backend | Description | Platform |
|---------|-------------|----------|
| `S64ComputeRayTracer` | Default. Pure WGSL, pure wgpu. All platforms. | Universal |
| `MetalIntersectorTracer` | Apple-native. Uses `wgpu::hal` to access Metal device, calls `MTLIntersector` API. M3/A17 Pro+ get hardware RT acceleration; M1/M2 get Metal's optimized software fallback. | Apple |
| `WgpuRayQueryTracer` | Future. When `wgpu::Features::RAY_TRACING` stabilizes on target backends. | Vulkan/DX12 |

**Apple strategy**: Apple platforms prefer Metal-native ray tracing over waiting for wgpu's experimental Metal RT. `MetalIntersectorTracer` is a single implementation — it does not distinguish "hardware" from "software" path. Metal handles that transparently.

**Hybrid voxel traversal**: the plan does not assume one AABB per voxel. Instead, the Apple path is hybrid:

- Coarse S64 hierarchy (L0/L1 nodes) exported as AABB acceleration structure entries
- `MTLIntersector` handles coarse intersection → quickly determines hit region
- Compute/DDA handles fine voxel traversal within the hit region

This preserves voxel data structure advantages while exploiting Apple-native RT acceleration.

### Upscaler backends

```
TemporalUpscaler trait
├── ComputeTAAU          // default, cross-platform (FSR2-style)
├── MetalFxUpscaler      // Apple
├── DlssUpscaler         // NVIDIA
└── DirectSrUpscaler     // Windows
```

All backends consume the same semantic inputs: `hdr_color`, `depth`, `motion`, `normal`, `exposure`, `reactive_mask`, `transparency_mask`, `jitter_offset`.

Backend selection priority:

1. User-explicit override
2. Platform-native: MetalFX (Apple) / DirectSR (Windows, when mature)
3. Vendor-accelerated: DLSS / XeSS
4. Seamless fallback to `ComputeTAAU`

### Denoiser backends

```
Denoiser trait
├── ComputeDenoiser
└── MetalFxDenoisedUpscaler
```

### Frame interpolation backends

```
FrameInterpolator trait
├── None
├── MetalFxInterpolator
└── DlssFrameGen
```

### Inference backends (far-future)

```
InferenceEngine trait
├── OrtCpuEngine
├── WgpuComputeEngine
└── CoreMlEngine
```

## Platform optimization matrix

### Apple (M1+)

| Optimization | Mechanism | Requires hal escape | Impact |
|-------------|-----------|---------------------|--------|
| UMA zero-copy | `MAPPABLE_PRIMARY_BUFFERS`, `MAP_WRITE \| STORAGE` | No (pure wgpu) | Eliminate staging copy for dirty chunks |
| MetalFX temporal upscaling | Low-res render → MetalFX upscale | Yes | Significant render cost reduction |
| MetalFX denoise+upscale | Few rays + noisy image → simultaneous denoise and upscale | Yes | Can replace custom denoise pass |
| MetalFX frame interpolation | Generate intermediate frame every 2 frames | Yes | Increase perceived framerate |
| Hardware RT (M3/A17 Pro+) | `MTLIntersector`, M1/M2 software fallback | Yes | Ray intersection acceleration |
| FP16 pipeline | WGSL `f16` + `SHADER_F16` feature | No | Halve bandwidth for reservoir/denoise/bloom |
| Dynamic Caching (M3+) | Automatic hardware register/resource optimization | No | Fully transparent |
| Neural Engine inference | Core ML / ANE, does not consume GPU | Yes (native FFI) | Far-future AI inference |
| Memoryless render targets | Frame-internal temporary RTs stay in tile memory | Requires hal or wgpu support | Reduce system memory bandwidth |

### Windows / NVIDIA

| Optimization | Mechanism | Requires hal escape | Impact |
|-------------|-----------|---------------------|--------|
| DLSS upscaling | Tensor Core temporal upscaling | Yes | Quality + performance |
| DLSS frame generation | AI frame generation | Yes | Perceived framerate increase |
| DLSS ray reconstruction | AI ray tracing result reconstruction | Yes | May replace traditional denoiser |
| Hardware RT (RT Core) | Vulkan / D3D12 ray query | When wgpu stabilizes | RTX GPU acceleration |
| FP16 | Same as above | No | Bandwidth reduction |

### Linux / Vulkan

| Optimization | Mechanism | Impact |
|-------------|-----------|--------|
| Hardware RT | Vulkan backend ray query | NVIDIA/AMD acceleration |
| XeSS | Via Vulkan | Intel Arc benefit |

### Universal (pure wgpu baseline)

| Optimization | Mechanism | Impact |
|-------------|-----------|--------|
| UMA detection | `MAPPABLE_PRIMARY_BUFFERS` feature | Apple Silicon + integrated GPUs benefit |
| FP16 pipeline | `SHADER_F16` feature | All FP16-capable GPUs |
| ComputeTAAU fallback | Custom temporal upscale shader | Runs on any platform |
| Custom denoiser | Temporal + à-trous wavelet | Runs on any platform |
| S64 compute ray march | Software ray tracing | Always-available baseline |
| DRS | GPU timestamp feedback control | Adapts to all hardware |

## Performance strategy

The performance strategy is layered:

1. **Fully portable wgpu baseline**: every rendering feature has a pure-wgpu compute implementation that runs on all platforms
2. **Capability-based pure-wgpu optimizations**: UMA zero-copy and FP16 are activated via feature detection, no platform-specific code
3. **Optional platform integration modules**: behind traits and feature gates, accessed via `wgpu::hal` escape hatches where needed

**Development order**: Phase 1-5 implement the full pure-wgpu baseline. After stabilization, `platform/` modules incrementally integrate UMA zero-copy, MetalFX, MetalIntersector, DLSS, DirectSR, Core ML, etc. Each optimization is independent, disableable, and fallback-safe. No platform-specific logic pollutes the main render graph.

**Design constraint**: the upper render pipeline depends only on trait interfaces (`TemporalUpscaler`, `Denoiser`, `RayTracer`, `FrameInterpolator`). No backend-specific branching in the render graph.
