# 05. Rendering, Platforms, and Performance

## Rendering philosophy

Cosmos uses a compute-driven 3D rendering stack: every 3D world, ray-tracing, lighting, volumetric, screen-tile-binned particle, and post-processing pass executes in `wgpu` compute shaders with zero scene meshes or scene vertex/fragment shaders. Raster `RenderPass` draw calls exist solely in the final `egui-wgpu` UI overlay pass composited onto the swapchain after upscaling.

Two output modes share the same scene representation, material palette, S64 traversal, and BRDF code:

- **Real-time mode** (default): the full compute pipeline below — ReSTIR direct + indirect illumination, temporal-spatial denoising, dynamic resolution scaling (DRS), and temporal upscaling (`ComputeTAAU` or platform-native upscalers). Targets 60 fps within a fixed pre-allocated render-target pool.
- **Path-traced reference mode**: the same scene rendered without temporal accumulation, without upscaling, and without denoising — unbiased multi-bounce path tracing with multiple importance sampling (BSDF + Next Event Estimation). Exposes both pre-tonemap linear HDR radiance (ground truth for CI lighting/reflection/volumetric/atmosphere regression tests; see spec 10) and AgX-tonemapped PNG screenshots.

All HDR colour intermediates use `rgba16float`. G-buffer attachments use higher-precision integer/float formats specified per attachment below.

All random sampling is driven by precomputed Spatiotemporal Blue Noise (STBN) textures so that two frames with the same inputs produce the same image.

## Sparse 64-Tree (S64)

### Why not flat arrays?

A flat array (32³ = 32 768 × u16) costs 64 KB per chunk. Most chunks are uniform (all stone, all air), wasting memory.

### Why not octrees?

Traditional SVOs have only 8 children per node, requiring 5 levels to cover 32³. Each level requires an indirect memory access.

### Hybrid `32³` S64 design (`2³ → 4³ → 4³`)

Because a chunk has edge length `32 = 2 × 4 × 4` (`32³ = 32 768` voxels, whereas three uniform 64-ary `4×4×4` levels would span `64³`), Cosmos uses a 3-level hybrid sparse hierarchy tailored to `32³`:

- **Level 0 (root, `2×2×2` = 8 children of `16³` voxels)**: 8-bit `root_mask` + dominant `MaterialId` summary for the chunk.
- **Level 1 (branch, `4×4×4` = 64 children of `4³` voxels per `16³` octant; 512 sub-blocks per chunk)**: `u64` child occupancy bitmask + population-count rank offset + per-branch dominant `MaterialId` table for L1 LOD shading.
- **Level 2 (leaf, `4×4×4` = 64 voxels)**: either a single uniform-leaf descriptor (`UNIFORM_LEAF_FLAG | MaterialId`) when all 64 voxels match, or 16 `u64` words packing 64 `u16` `MaterialId`s. Bits 48–55 in the mixed descriptor flag uniform 2×2×2 octants in x, y, z bit order. Surface rays can skip empty space and full water. Volume and extinction rays can cross a uniform octant in one step. Resolve partial liquid levels and detailed foliage shadows per voxel.
- **Memory**: ≈ `0.19–0.5 B/voxel` (`~6–16 KB` per non-trivial terrain chunk; uniform chunks collapse to a handful of words).
- **Traversal**: CPU and GPU traversal skip empty 32 m chunks, 16 m octants and 4 m leaves in one DDA step. When all eight bits for an aligned 2×2×2 group of leaves are clear in the branch mask, skip the entire 8 m cube.

Bits 56–59 of a mixed leaf mark uniform 4×4×1 layers. Bits 60–61 select the axis with the most such layers. A ray inside a continuous medium may advance to the nearest face of a matching layer. Partial liquids always use the local free surface. For grass, a uniform region of bare ground can rule out the whole blade interval only when it contains both endpoints.

### CPU/GPU split

- **CPU side**: dense `Box<[MaterialId; CHUNK_VOLUME]>` (64 KB) for `O(1)` simulation reads/writes.
- **GPU side**: compressed S64 word slices uploaded into a persistent GPU storage arena plus a GPU hash/index table mapping `ChunkCoord → payload_offset` and a dynamic `VoxelBody` OBB/S64 instance table.

S64 rebuilds run in parallel across `rayon::par_iter`.

**Fine-grained 512-bit L1 dirty tracking**: each chunk tracks a `[u64; 8]` (512-bit) dirty mask — one bit for each of the `8 × 64 = 512` `4×4×4` L2 leaves in the `32³` chunk. A single-voxel edit sets one bit in `[u64; 8]`; the incremental S64 builder re-encodes only the touched `4×4×4` leaf (1/512th of the chunk array) and splices the updated slice into the ring upload buffer. Bulk edits (generation, large explosions) set `[u64::MAX; 8]` for a full chunk build.

The codebase implements S64 in `render/src/s64/mod.rs` with `S64` (containing `data: Box<[u64]>`) and `S64Builder`.

## GPU architecture

### Bindless resources

All chunk S64 data lives in a single large storage buffer. An index table maps `ChunkCoord → buffer offset`. Shaders access any chunk by looking up the index table — no per-chunk rebinding.

The interactive camera reserves 1 MiB between the scene header and S64 payload for a read-only terrain index. Both layouts address the existing voxel data. Liquid fill still comes from the palette. Moving bodies keep their own transforms and S64 data. The reference renderer walks S64 directly.

When the full-detail resident box fits, store eight branch headers per chunk and a 64-word page per occupied 16 m branch. Share two air pages for missing chunks and missing branches. A header holds the page index, the 16-bit L0 material and the address of the first mixed payload in the branch. Constant entries store a 16-bit material and skip extent. A mixed entry stores the L1 material in bits 0–10, a relative index in units of 16 S64 words in bits 11–16 and both uniformity masks in bits 17–30. Bit 31 marks constants. Refresh only changed headers and pages on edits and relocation. Recycle pages on removal and rebuild the directory when the resident box changes.

For a larger box, a coarse resident chunk or a mixed leaf that cannot be encoded exactly, use a 128 m cube centred on the nearest chunk boundary. Wrap its 4×4×4 chunk pages modulo four. Each page has 512 eight-byte entries holding either a constant or the absolute payload address, dominant material and masks. Refresh incoming pages on camera movement and changed pages on edits and eviction. L0 and queries outside this window use S64.

Track the number of occupied branches across edits and return to the full directory as soon as the resident box fits again. The camera and ice kernels can omit the tree walk when the full box is indexed. Omit intersections within individual voxels only if the scene also has no partial liquids, grass blades, porous foliage or detached terrain. Use the same material inventory for streamed edits and full rebuilds. Preserve moving objects and their shadows.

### Indirect dispatch

The CPU does not determine exact compute workload. The GPU uses indirect dispatch based on visible chunk count, self-dispatching the appropriate work volume.

### Async compute

Transfer (chunk upload) and compute (ray march, shading) are built as independent `CommandEncoder` submissions via separate `queue.submit()` calls, allowing driver-level overlap.

### Incremental scene uploads

The header addresses the S64 payload at the front of the buffer and the hash index at the back. Both grow into the free space between them. Rehash only the index when its capacity changes. On buffer growth, copy the old payload on the GPU and apply the batched dirty ranges after the copy in the same submission. The initial upload skips unused space.

Keep the bounds of all resident chunks for terrain and horizon transitions. The final two header words record empty outer layers at the low and high faces, with ten bits per axis measured in chunks. Clip optical and shadow rays against the occupied bounds. Preserve the near grass interval where blades can extend into an empty chunk.

Track the highest occupied corner along local up at the camera window. Enclose each occupied 4 m leaf and each resident L0 branch. Allow for expansion to a 16 m parent on rays that can reach L0. Test this bound at cell crossings so it removes empty steps without clipping a transmission interval. Update it on edits, removal and camera window changes. Test moving bodies separately.

Use shared primary storage on devices with `MAPPABLE_PRIMARY_BUFFERS`. Map at creation and stream subsequent edits through `queue.write_buffer()` so frames reading this storage never need to drain for a new CPU mapping. Use reusable staging buffers on other devices and for ordered writes during growth.

## Level of detail (LOD) via S64 hierarchy

The S64 tree is inherently a multi-level LOD structure. The rendering system exploits this to provide vast view distances without loading every distant chunk at full precision. The goal is: **distant terrain has visible silhouettes — no void, no fog wall** — while keeping memory bounded.

### Distance bands

| Distance | Chunk count (approx.) | S64 level | Per-chunk GPU S64 | Total GPU memory | Visual |
|---|---|---|---|---|---|
| 0-8 chunks (≤ 256 m) | ~2 200 | L2 (full leaf) | ~8–16 KB (avg sparse/surface) | ~30 MB (140 MB CPU flat pool) | Full 1 m voxel precision + dynamic `VoxelBody` instances |
| 8-32 chunks (≤ 1 km) | ~30 000 | L1 (`4³` summary + dominant `MaterialId`) | ~2.5 KB | ~75 MB | 4 m macro-voxels shaded with real material optical properties |
| 32-128 chunks (≤ 4 km) | ~200 000 | L0 (`16³`/chunk mask + dominant `MaterialId`) | ~96 B | ~20 MB | 16–32 m mountain/biome silhouettes shaded with real surface albedo under aerial perspective |
| 128+ chunks | — | Analytic sphere impostor | 0 | a few MB | Terrain and canopy map, phase lighting and atmospheric rim |

**Total**: well under **220 MB** of GPU voxel residency provides a 4 km all-directional shaded horizon with continuous terrain from feet to orbit.

### Why this works visually

**Atmospheric scattering covers LOD transitions.** The aerial perspective system physically correctly overlays blue haze on distant objects — real mountains kilometres away appear bluish too. This naturally masks precision loss at LOD boundaries. Players see "distance naturally blending into atmosphere," not "suddenly getting blurry."

For an observer at height `h` above a spherical surface of radius `R`, the distance to the tangent point is `sqrt(h * (2R + h))`. At 2 m above the starter planet (R = 5 km) the level horizon is about 141 m away. Peaks rise above that horizon. Beyond resident voxels a six-face map (192 × 192 samples per face) stores albedo and relief sampled from the terrain, sea, ice and projected canopy. A 1024 × 1024 tangent-plane map at 1 m spacing resolves terrain and separate branch and leaf occupancy above it, using the same climate, roots and growth stages as chunk generation. The maps blend in linear albedo and metres across the outer 128 m. A co-registered R8 cube stores the fraction of dry grass, computed from the same temperature and moisture sample as the biome. Primary hits, reflected light, the regional surface and the reference renderer sample this field in the planet frame. The global map averages shaded roots and blade tips before blending in the canopy. Both renderers begin this search beyond the resident voxel scene and account for slope, terrain shadows, clouds and atmospheric transmission.

### LOD transition: no pop-in

When a player approaches, chunks upgrade L0 → L1 → L2. Instantaneous switching would cause visible detail pop-in. Solutions:

- **Temporal fade**: new LOD fades in while old LOD fades out.
- **Denoise integration**: the temporal reprojection in the denoise pass naturally smooths transitions over several frames.
- **Atmospheric cover**: distance haze at the transition boundary already provides visual masking.

### Mobile viability

L1 and L0 data is tiny — 128-chunk view distance adds only ~70 MB of distant data. The real mobile constraint is GPU ray march step count, but distant L0/L1 rays take huge steps (32 voxels per step at L0), making far-field ray march cost negligible — most rays traverse the entire distant range in tens of steps.

### Spherical neighbourhood residency vs frustum scheduling

Ray-traced shadows, reflections, and ReSTIR GI bounce rays routinely strike geometry outside the primary camera frustum (behind-camera sun blockers, rear emissive walls, off-screen reflectors). **GPU chunk residency is therefore spherical around the camera across the L2/L1/L0 LOD bands — never evicted by camera frustum planes.** This keeps off-frustum shadow casters and bounce surfaces intact without lighting pop-in on camera rotation, and preserves the dirty-only ring-buffer upload contract. Camera frustum planes are used strictly to prioritise initial chunk streaming order and cull screen-space particle tiles.

## Rendering pipeline (real-time mode)

The real-time graph uses preallocated render targets. Each group of dependent dispatches shares a compute pass. Profiled frames isolate individual dispatches for timestamp queries.

1. Trace the primary ray through terrain and moving bodies. Write camera-relative position, depth, normal, material and motion. Prepare the cloud illumination map.
2. Above water, launch the surface reflection and refraction paths as soon as cloud lighting is available. They can overlap the air-side shadow rays.
3. Evaluate direct lighting and cache the visible surface finish. Underwater, use this cache to light the bed and trace the eye’s access to the sun and sky. Ice and glass use the current surface cache on both sides of the waterline.
4. Trace and denoise indirect light at half resolution. In air, also resolve GGX reflections and subsurface scattering. These paths can run independently of the interface rays.
5. Combine the lighting with the interface transport at full resolution. Capture linear lighting for verification here. Above water, apply aerial perspective, celestial background and clouds. Resolve volumetric light shafts.
6. Simulate, bin and composite particles. Adapt exposure, apply bloom, composite in the selected display range and run the temporal upscaler. Rasterize the UI onto the swapchain last.

### Primary ray march — `raymarch.wgsl`

- `@compute @workgroup_size(8, 8, 1)` — 64 pixels per workgroup.
- Parallel-transport the walking frame as the radial vertical changes. Compose yaw and pitch in that frame. Camera rays, interaction rays, the HUD and reference images share the resulting axes. Motion vectors project against the previous eye position and axes.
- Storage buffer: chunk S64 tree data (bindless index table).
- Storage buffer: material optical properties table.
- **S64-accelerated traversal**: ray enters chunk → check L0 bitmask → empty chunk skipped entirely → L1 4×4×4 blocks skip large empty regions → leaf level does per-voxel DDA.
- Outputs G-buffer (storage textures, formats chosen per attachment for precision):
  - `position_depth`: `rgba32float` — xyz = camera-relative position, w = depth. 32-bit precision required because per-pixel positions feed reprojection across frames.
  - `normal_material`: `rgba32uint` — encoded normal + material ID.
  - `motion`: `rg16float` — motion vectors.

### Shading — `shade.wgsl`

Reads G-buffer + material optical properties table.

**Cook-Torrance GGX BRDF** (physically correct):

```
F0      = mix(((ior - 1) / (ior + 1))², albedo, metallic)
Diffuse = (1.0 - metallic) · albedo / π                    // energy-conserving
Specular = D_GGX · G_Smith · F_Schlick / (4 · NdotV · NdotL)
Lo       = (kD · diffuse + specular) · NdotL · L_in
```

Shared BRDF functions in `assets/shaders/common/brdf.wgsl`:

- `D_GGX(NdotH, roughness)` — GGX normal distribution.
- `G_Smith(NdotV, NdotL, roughness)` — geometric occlusion.
- `F_Schlick(cos_theta, F0)` — Fresnel.
- `cook_torrance(N, V, L, albedo, roughness, metallic, ior)` — combined.

Additional per-pixel:

- Voxel AO: check 8 corner neighbours of the hit voxel for occupancy.
- Emission: `albedo · emission` in HDR space (uncapped, values can far exceed 1.0).

Output: `storage texture 2d<rgba16float>` (HDR intermediate buffer).

### Direct illumination — ReSTIR DI

Trace the solar disc separately. For emissive voxels, draw candidates proportional to light power. Reproject the previous temporal reservoir with motion vectors. Reject occluded winners before reuse. Combine surface-compatible neighbours and check the final connection against the current scene.

For each exposed face toward the receiver, compute its projected solid angle from that face’s distance, area and orientation. Sum the first angular moments to obtain the incident direction and weight. Sample a face in proportion to its solid angle, then sample a point on its square. Integrate RGB extinction along the segment to the receiver. Water contributes only its occupied length. Glass, ice and foliage filter the light by wavelength. Apply transmission once to the selected direct or secondary light sample, including shadows from moving bodies.

Detached terrain keeps its source grid for procedural materials and wind. Resolve leaf gaps, spectral extinction, bark orientation and inward scattering thickness in the moving shape. Combine rigid displacement with wind for reprojection. Interaction rays still target whole cells.

### Shadows — `shadow.wgsl`

Trace from the visible surface toward the solar disc through the S64 scene. Jitter the direction with spatiotemporal blue noise to resolve soft shadows in the RGB visibility mask.

### Global illumination — `gi.wgsl` (ReSTIR GI)

Trace one cosine-weighted diffuse path per sampled half-resolution pixel. At the first surface evaluate direct sunlight, emissive lights and a second cosine-weighted direction. A continuation can reach the sky above the local horizon through clouds or strike another sunlit surface. This lets skylight reach vertical walls even when the sun is hidden and lets bright ground illuminate overhangs. The sky term excludes the solar disc.

For both direct and indirect light, keep only the temporal reservoirs across frames. The spatial pass resolves directly to radiance. Replacing or removing resident terrain or changing the material palette invalidates lighting and denoiser history even when the visible surface and emitter list stay fixed. A surface crossing also resets temporal reconstruction. Trace the full half-resolution GI grid when lighting history resets, then alternate checkerboard samples with validated reprojection.

Reproject each reservoir with the motion vector and validate the previous surface before reusing the weight and sample count. Reject secondary hits on moving parts across frames. Resample neighbouring reservoirs with a change of solid angle and verify visibility against the scene. Resolve indirect irradiance against the full-resolution geometry.

### Temporal-spatial denoise — `denoise.wgsl`

- Temporal reprojection via motion vectors.
- Weighted blend (~0.05 current + ~0.95 history; ReSTIR already significantly denoises, allowing aggressive history weight).
- Disocclusion detection (depth/normal inconsistency) → history clamp + increase current frame weight up to 0.5 for the affected pixels.
- À-trous wavelet spatial filter (3-5 passes, exponentially expanding kernel).

### Reflections — `reflect.wgsl`

- Trace metals, finishes with roughness below 0.5 and transparent crystal interfaces. Both tracing and reconstruction use the resolved surface roughness, including the water film on a damp bank.
- **Default half resolution** (including Ultra preset).
- **GGX importance sampling**: STBN-driven random values sample microfacet normal H → reflection direction `R = reflect(-V, H)`. Naturally produces sharp reflections on smooth surfaces, blurry on rough surfaces.
- For opaque surfaces, weight the sampled microfacet by `F_Schlick(VdotH, F0)`. At a transparent ice or glass boundary, use the same unpolarized dielectric reflectance and resolved normal as transmission. GGX distributes the reflected share over directions. The rays account for emissive voxels, so exclude these interfaces from local light reservoirs. Resolve the solar glint separately at the half-vector of the incoming beam.
- **Kulla-Conty energy compensation**: precomputed 32×32 `r16float` LUT (GPU compute at startup), prevents rough metals from being too dark.
- Trace the first reflection from ice or glass through the full 256 m detail range used for secondary rays in the reference renderer. A distant bank or emitter remains visible in the reflection up to that distance.
- When either specular bounce reaches transparent terrain, split the light at the resolved ice or glass surface. Trace the transmitted share through the same media as an eye ray, including frost, volume scattering, extinction and internal reflection. The interface contributes no opaque diffuse light. Retain the sky, solid backing or emitter behind each pane. Apply each Fresnel weight once, combining returns from the last bounce back to the eye.
- Shared utilities: `assets/shaders/common/importance_sample.wgsl` (GGX importance sampling + PDF).

### Glass and ice — `water.wgsl`

Keep the front face in the primary depth, motion and interaction buffers. For transparent crystal terrain, resolve the specular surface separately from transmission. An opaque backing such as a solar panel retains its ordinary surface response. Follow the refracted ray through connected cells to the next material change, bending at each interface by Snell’s law. Compute unpolarized Fresnel weights and retain the incident medium on total internal reflection. The real-time pass allows two crossings per reflection bounce plus a pair for internal reflection. The reference renderer independently samples the two lobes up to its path depth. Paths through transparent interfaces retain the solar disc unless a reflected glint already accounts for it.

Use the same rotating 2×2 sampling pattern as water for secondary paths on smooth sheets. At the high tier’s lowest adaptive sampling budget, rotate one path pair through 2×3 pixels and interpolate by distance between the sampled rows. For a 2×3 group, limit reuse to the larger of 0.25 m and the group’s projected pixel-centre diagonal on the face, always below 1 m. Other groups retain the 0.25 m limit. Gather independent boundary paths into dense workgroup batches. Surface frost and colour remain per pixel. Share only across matching materials, planes and sides of the critical angle at entry and at a parallel exit. Trace the projected critical rim and unjittered frames independently. Compute the entry Fresnel split and the water segment to the eye per pixel.

Eye rays through thin sheets stay in one workgroup. When a full-detail 4 m cube consists entirely of transparent ice or glass, compact unfinished rays across tiles after each crossing. Keep the two lobes, air gaps, critical-angle tests and per-pixel resolve identical to the direct pass. Use GPU-written indirect dispatch counts and reuse at most 24 MiB of scratch space. A tile stays on one page so every tap sees its own leaders. Larger views process as many pages as needed without dropping paths.

For queued eye paths, classify and resolve a tile with one invocation per pixel. Publish the leading samples before their neighbours test compatibility or filter the returned light. Keep each tile’s tickets until its page resolves.

On Metal devices with subgroup operations, reserve a contiguous range per active subgroup and use the exclusive prefix sum of requested counts to give each lane its slots. Other devices reserve per lane. Queue order must not affect how light contributions are combined.

After the eye rays resolve, reuse their queue and sky cache for reflections. A half-resolution pixel can launch one transmitted path per specular contact. Reserve two slots per pixel before assigning a 64-pixel strip. Return a slot immediately for each finished contribution. Only continuing paths use a 128-byte ray record. Keep the completed light and both transmission weights in a 32-byte record alongside the first live ray. Sum both contributions in specular bounce order. The next page starts at the first unassigned strip.

Keep sky and solar transmission separate. On sunlit upper ice faces, reuse the solar-disc shadow sample and attenuate it over the distance to the interior probe. For submerged 2×3 groups, compute both light terms for the first horizontal contact before tracing the two lobes. The shadow mask and scene colour carry these terms until the crystal pass reads them. Steep faces retain their lateral sky integral.

Integrate RGB absorption over the actual distance in each medium. Model ice inclusions with scattering coefficient `-ln(1 - opacity) × subsurface` per metre and a tinted, isotropic single-scattering source. Steep faces integrate the outward half of the sky with two-point Gauss quadrature in both azimuth and sine of elevation so a snow cap can shade the top while admitting light through the side. Bilinearly interpolate the diffuse visibility at the four corners of the metre face, sampling just inside the cell. Use the excess roughness of frost and fractures above the clear finish to partition the transmitted lobe between a diffuse surface layer and the ice volume. Clear glass has neither kind of scattering. For a water column under ice, transmit the solar beam through both interfaces and account for the lid’s extinction. Use the crystal volume integral in place of the surface scattering approximation.

Evaluate each corner in its own radial frame. The real-time pass can reuse the four RGB transmittances for the same grid vertex and signed face. Keep at most 65,536 faces in a 4 MiB cache. A miss always evaluates the full integral. Publish completed entries in a separate compute dispatch, expire unused entries after six frames and invalidate on terrain, material, water identity or planet centre changes. Recompute direct sunlight, moving shadows, cloud visibility and sky radiance each frame. The reference renderer integrates the corners independently of the cache and queue.

### Subsurface scattering — `sss.wgsl`

For wax, leaves, thin stone, and other diffusely scattering materials:

- Triggered when `OpticalProps.subsurface > 0`.
- Cast short ray along `-N` (inward) using S64 traversal, count same-material voxels traversed → thickness estimate.
- `sss = subsurface_color · exp(-thickness · absorption) · wrap_diffuse(N, L, subsurface)`.
- `wrap_diffuse(N, L, w) = max(0, (dot(N,L) + w) / (1 + w))²` — light wrapping around object edges.
- Additive to shade pass output.
- Leaves transmit sunlight and thin stone appears subtly translucent.

### Atmosphere — Bruneton/Hillaire precomputed LUT model

**Precomputation** (`atmosphere_lut.wgsl`):

- Per-planet, generated once (regenerated on atmosphere parameter changes).
- **Transmittance LUT**: 256×64 `rgba16float`, indexed by altitude and solar zenith cosine, stores RGB transmission through gas, aerosols and trace absorbers.
- **Multi-scattering LUT**: 32×32 `rgba16float`, second and higher orders of scattering.
- Parameters derived from `PlanetDef`: `atmosphere_height_voxels` → Rayleigh/Mie scale heights, `surface_pressure_pa` → optical depth normalisation, atmospheric composition (mostly nitrogen vs CO₂ vs methane) → Rayleigh coefficients per RGB channel. Earth-like planets get the canonical (5.802, 13.558, 33.1) × 10⁻⁶ m⁻¹.

**Runtime rendering** (`atmosphere.wgsl` + `aerial_perspective.wgsl`):

Sky rays use quadratically spaced samples along the atmospheric segment. Aerial perspective integrates scattering and RGB transmission to the hit distance. Sample the 160×90×64 volumes at slice centres using distance along a unit camera ray. Reproject only the scattered light. Refresh both volumes on camera motion or projection changes and at half rate for a fixed view. Both paths and the reference integrator share Rayleigh and Mie densities, solar transmission and multiple scattering. Within the first 96 m, transfer the near direct component to the shadowed light-shaft pass in proportion to its angular contribution. Count it once even for a sample spanning the split.

Use a solar angular radius of 0.00465 radians for disc coverage and penumbrae. Integrate coverage over the pixel footprint. Transport the stellar spectrum in full precision through air and water, applying each medium once. At half-precision storage boundaries, scale all channels together if the peak exceeds the finite range.

### Water rendering — `water.wgsl`

The rendering snapshot resolves liquid fill levels into per-session palette entries. A full cell retains its optical material id. A partially filled cell records the same id and the occupied fraction of a metre along the local radial cardinal axis. Clip primary, bounce, shadow, particle and interaction rays to this interval. Use the eye position to decide whether the camera is in water. Changes of level dirty only the affected leaf, and gases do not form surfaces.

Sediment faces touching water darken through the reduced escape cone of saturated grains. Estimate wetting in the adjoining metre with Jurin’s law using the local gravitational acceleration and the material’s effective pore radius. Blend asymmetric wind deposits into intersecting, nearly symmetric ripple trains as sand saturates. Anchor their crests to the bed, vary surface normals with the height gradient and filter each harmonic by its projected wavelength. Reveal sediment beds on the bank. Shrinkage cracks in clay close as its pores fill. Distinguish a damp bank with an air–water film from submerged sediment where water contacts the grains directly.

Real-time and reference rendering share the wave field, dielectric interface, absorption coefficients and submerged light path. Six wave bands anchored to the planet propagate with deep-water angular frequency `sqrt(g * k)` for local gravity `g` and wavenumber `k`. Wind controls energy while phase stays continuous. Four short bands centred between 24 cm and 2.4 cm include surface tension with `ω² = g k + σ k³ / ρ`. Use six antipodal axes per band, rotating an icosahedron for each band and approximating the golden ratio in its vertex coordinates by 21/13 to fit the tile. Before saturation the squared wind projections sum to `2 |wind|²` in each band. The mean-square slope projected onto the local tangent plane varies by less than 0.1% with orientation at fixed tangential wind speed. Use integer cycles on the 128 m lattice for continuous phase across tile boundaries. Filter projected wavelengths between four and two pixels. Transfer unresolved mean-square ripple slope into the GGX width for the solar reflection. The reference renderer samples the solar disc separately from the reflected sky. Long waves focus sunlight onto the bed. Use the distance from the bed to the free surface along the refracted solar beam for the focusing Jacobian. A solid cover transmits light without free-surface wave focusing. Trace direct solar visibility separately from diffuse sky access so an object shadow does not extinguish skylight. Refraction follows the water volume until a solid, a dynamic body or another interface. Integrate wavelength-dependent extinction and in-scattering over the actual distance in water. The reference renderer samples reflection and transmission over multiple bounces. Compare shallow and deep pools in linear light before display mapping.

Share rays only across matching interface orientations, heights and optical paths. Reconstruct reflected and transmitted light with slope weights from the local GGX width. Keep internal reflection separate from transmission. Reuse bed visibility on matching materials and resolve sediment colour, caustics and water extinction for each eye ray. Trace independent paths at discontinuities and in unjittered views. Spatial samples from the current frame remain valid when the temporal history is reset. When the projected pixel width on water is below one eighth of the shortest capillary wavelength, one sample per 2×2 quad resolves at least four samples per wavelength. Increase diagonal sampling smoothly up to the available budget as the width reaches one quarter of that wavelength.

**Underwater rendering**. A submerged eye traces to the first solid, moving body or exit interface. Store its actual depth, normal, material, body slot and motion in the primary G-buffer. Cache the procedural colour, roughness and normal of the first solid, including moving bodies. Use the hit in water shading and temporal reconstruction. Evaluate refracted and internally reflected bed materials along the actual path, scaling the ray cone by the refractive index ratio at each crossing. Resolve GGX reflectance relative to the incident medium. Apply corner occlusion to indirect light without counting liquid extinction again. Trace the light reaching the eye once per submerged frame. Invalidate history on crossing the surface. Retain emissive direct light, indirect light and denoising on submerged solids. Secondary paths account for spectral attenuation along the selected segment, refracted sunlight, shadowed caustics, transmission through ice and internal reflection. Combine their contribution with the refracted sun, surface emission and in-scattering once along the eye segment. Skip aerial perspective and keep cloud illumination, particles and post-processing.

- **Volumetric absorption**: exponential colour attenuation along the view ray using `OpticalProps.absorption` per metre (red light absorbed first, producing the characteristic blue-green tint at depth).
- **Underwater god rays**: volumetric light shafts cast through the water surface, modulated by wave normal refraction (sunlight caustic patterns on the seabed).
- **Scattering fog**: forward-scattering Henyey-Greenstein phase function produces the characteristic underwater haze, density increasing with depth.
- **Surface seen from below**: total internal reflection at steep angles (Snell's law, IOR 1.33), Fresnel-weighted sky visibility at shallow angles.

### Procedural material textures — `procedural_tex.wgsl`

Resolve the face against radial gravity. Turf grows on the outer face, roots transition into soil on the sides and the underside exposes earth. Wood grain follows the trunk, with transverse markings on birch and growth rings on cut ends. The camera, shadow and reference rays share moving leaf clusters and near-field grass blades. Their previous position contributes to the motion vector.

Articulated animals carry a local coat direction. Guard hairs follow the back towards the tail and lie down the limbs. Filter clumps and finer bundles by their projected size, round normals only at exposed edges and shade tear film and the moist snout as aqueous interfaces. Primary and reflected light share each animal’s colour variation.

- GPU-side 3D noise with triplanar projection → albedo/roughness modulation.
- **Normal mapping**: noise function partial derivatives (finite differences or analytical) generate surface normal perturbation, adding micro-detail to flat voxel faces.
- **Parallax occlusion mapping**: height-field noise → parallax UV offset, simulating bumps and grooves on voxel surfaces (stone cracks, brick grooves).

### Volumetric effects

**Volumetric light shafts** (`volumetric.wgsl`): atmospheric path of sunlight → god rays. Leverages transmittance LUT for acceleration.

**Volumetric clouds** (`clouds.wgsl`):

- Ray-march spherical shell region (`cloud_base_altitude_m → cloud_top_altitude_m`, per-planet).
- **Density field**: 3D Worley noise base shape (128³ tile, GPU-precomputed at startup) + high-frequency 3D noise erosion (32³) + 2D weather map controlling coverage and type.
- **Lighting**: per sample point, march 6 steps toward the sun to estimate inscatter using the transmittance LUT.
- **Multi-scattering approximation**: octave summation of 3 scattering bounces with decreasing extinction and phase coefficients (Wrenninge 2015 / Hillaire 2016 method) — produces the bright billows interior of cumulus clouds without true multi-bounce path tracing cost.
- **Scattering**: dual-lobe Henyey-Greenstein phase function (forward + backward scattering → silver lining).
- March visible cloud intervals at the internal resolution with blue-noise jitter. Skip empty space and resolve the leading edge when a coarse sample detects water. Apply the near air column to the opacity-weighted cloud radiance.
- Project premultiplied cloud radiance and opacity onto a 160² Lambert equal-area map. Look up secondary reflections by direction and direct sun visibility from the receiver projected into the cloud layer. Terrain, bounced light, leaf transmission, water, shafts and particles share that field. Diffuse sky access remains independent.
- Reference captures use the same weather, star catalogue and moving cloud density with 128 samples along primary rays and 64 along receiver-to-sun rays, without the directional cache or empty-space skipping.
- **Wind & authoritative weather coupling**: cloud coverage and water-column density are sampled directly from the authoritative CPU weather snapshot produced by `cosmos-simulate` (spec 04) — never fed back from GPU to server, preserving headless server authority and cross-client determinism.

### Spatiotemporal Blue Noise (STBN)

Precomputed 128×128×64 blue noise texture (Void-and-Cluster algorithm), including scalar and vec2/vec3 variants. Uploaded as 3D texture.

Shader sampling: `fract(stbn[pixel % 128][frame % 64] + golden_ratio · frame)` — eliminates inter-frame correlation while maintaining spatial blue noise properties.

All random sampling in the pipeline (DI, GI, AO, shadow softness, reflection blur) is STBN-driven. Converges 2-4× faster than white noise at the same sample count.

### Particle system — `particle.wgsl`

A GPU-driven particle system implemented entirely in compute shaders.

**Particle buffer**: a fixed-size structured buffer (default: 100 000 particles) managed as a free-list on the GPU.

```
Particle {
    position_m: vec3f,
    velocity_m_per_s: vec3f,
    color: vec4f,                       // RGBA, alpha for opacity fade
    size_m: f32,
    life_s: f32,
    max_life_s: f32,
    emitter_type: u32,
}
```

**Three compute passes per frame**:

1. **Emit** (`particle_emit.wgsl`): CPU uploads emitter commands (position, type, count) via a small command buffer. Compute shader allocates particles from the free-list and initialises them.
2. **Update** (`particle_update.wgsl`): each particle advances by `dt`. Gravity, wind (from weather system), drag, and type-specific forces applied. Life decremented. Dead particles return to the free-list. S64 collision: particles that enter solid voxels are killed (or bounce, depending on type).
3. **Tile-binned Render** (`particle_render.wgsl`): because WGSL storage textures lack hardware blending and `rgba16float` atomics, screen space is partitioned into `16×16`-pixel tiles. Alive particles bin into overlapping tiles, sort back-to-front by camera depth in workgroup shared memory (depth-tested against G-buffer `position_depth.w`), and composite deterministically in registers (alpha blend for smoke/dust/snow, additive radiance for fire/sparks/thrusters) before a single conflict-free `textureStore` per pixel into the HDR buffer.

**Particle emitter types**:

| Type | Visual | Trigger |
|---|---|---|
| Mining debris | Small stone/dirt fragments, ballistic arc, short life | Block broken |
| Block place | Dust puff, fade out | Block placed |
| Fire | Orange-yellow flickering points, upward drift, fade | Burning voxels |
| Smoke | Gray-dark billowing, upward drift, slow fade | Fire, furnace, exhaust |
| Sparks | Bright points, ballistic + bounce | Welding, metal impact |
| Rain | Projected velocity streaks, radial gravity and wind drag | Weather system precipitation event |
| Snow | Slow-falling white flakes, wind-drifted | Weather system precipitation event |
| Thruster exhaust | Bright cone, high velocity | Ship thruster active |
| Explosion | Radial burst + debris + smoke | TNT, projectile impact |
| Water splash | Upward spray, short life | Entity enters water |
| Leaf rustle | Two-sided tumbling leaves with local foliage albedo | Wind through exposed canopy |
| Lava bubble | Orange-red, upward pop, short life | Lava surface |

**Performance**: particle update and render are compute dispatches — no CPU per-particle work after emission. The fixed buffer size caps GPU cost. DRS reduces particle render resolution along with the main pipeline.

### Celestial rendering — `sky.wgsl`

The sky beyond the atmosphere contains stars, distant planets, and the sun disk:

**Star field**: a precomputed cubemap (1 024 × 1 024 per face, `r11g11b10float`) generated at startup from a deterministic star catalogue (seed-based):

- ~5 000 visible stars with varying brightness and colour temperature (blue-white to orange-red).
- Milky Way band: high-density star region along a great circle (Perlin noise density modulation).
- Stars twinkle via per-star phase offset + atmospheric scintillation model (amplitude decreases with altitude).

The star cubemap is sampled for rays that miss all geometry and atmosphere. Stars are visible through the atmosphere with atmospheric extinction applied (dimming near horizon).

The sun, power grid and animal light probes share the planet's rotation period and spin pole. Resolve the day length in simulation ticks and reduce whole days before conversion to floating point. At the prime meridian phase zero is midnight, one quarter is sunrise and one half is noon. A fresh local world starts at 35% of a rotation.

The sun disk is rendered in the atmosphere shader with limb darkening and transmittance-based reddening at sunset. Bloom produces the sun's visible corona.

**Planets in sky**: other planets visible from a planet's surface or from space are rendered as spheres with:

- Albedo and relief from the surface map for terrain and the registered material for a satellite.
- Atmospheric rim from the target planet’s density, scale height and scattering tint.
- Phase illumination (crescent/gibbous based on sun-planet-viewer angle).
- Angular size computed from actual distance and radius.

Each satellite follows its parent-centred orbit with the registered period, inclination and initial phase. Rotate the orbit into the planet frame before subtracting the camera position. The satellite's radius and surface material determine apparent size and reflectance. Illumination follows the actual sun, surface normal and viewing direction.

**Space background**: in deep space (no nearby planet), the full star cubemap is visible in all directions. The atmospheric layer only applies when within a planet's `atmosphere_height_voxels`.

### Final composite — HDR pipeline

Composition order:

```
shade (direct light + ReSTIR DI, BRDF) → HDR buffer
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

- Threshold extraction: `luminance > bloom_threshold` (HDR space, default 1.0 — any pixel brighter than "white").
- 6-level downsample (13-tap tent filter) + progressive upsample blend.
- Weight ≈ 0.04, producing glow on emission, sun, lava, explosions.

**Eye adaptation** (`exposure.wgsl`):

Not camera exposure — a pupil model:

- Pool each 2×2 area in linear radiance, weight by its actual pixel count and position, then reduce a 64-bin histogram. Reserve bin zero for black and use 63 equal intervals in log luminance. Odd edges stop at the active resolution.
- Pause retains the adapted state. A reference screenshot uses the displayed frame’s adaptation when exporting to PNG. The reference radiance stays linear.
- Pupil contraction model: `target_adaptation = log2(avg_luminance)`.
  - Bright → dark: slow (~5 s), modelling pupil dilation + rhodopsin resynthesis.
  - Dark → bright: fast (~1 s), modelling pupil contraction.
  - `adaptation = lerp(adaptation, target, speed · dt)`.
- Output: `exposure` uniform for tone mapping.

The CPU reference image writer and WGSL display path use the same neutral AgX transform with the same exposure bounds, colour transforms, contrast curve and output transfer function.

Prefer an available linear scRGB float surface. Keep scene lighting and temporal reconstruction in linear HDR on that surface. With HDR output enabled, present the exposed radiance. With it disabled, apply AgX after reconstruction and undo the display transfer for linear compositing. Changing the display range retains temporal history and resident GPU resources. Eight-bit sRGB surfaces always use the display-referred AgX result.

## Path-traced reference mode

A second compute entry point reuses the exact same scene buffer, dynamic `VoxelBody` instances, `MaterialGpu` palette, S64 traversal, Bruneton atmosphere LUTs, and Cook-Torrance/SSS/volumetric BSDFs, bypassing real-time approximations:

- **No upscaling or DRS** — render at the requested target resolution directly.
- **No temporal accumulation or ReSTIR** — frames are stateless, sampling lights and BSDFs via Multiple Importance Sampling (MIS + Next Event Estimation).
- **Multi-bounce transport** — configurable bounce depth (default 8) and sample count (default 256 spp accumulated before readback).
- **No spatial denoiser, bloom, or stateful pupil adaptation** — exposes both the raw pre-tonemap **linear HDR radiance buffer** (`rgba32float`) and an AgX-tonemapped PNG image.

This mode serves two roles:

- **CI physical transport ground truth** (spec 10): real-time passes (after temporal warmup) compare their pre-post-process linear HDR radiance against the reference linear HDR radiance within tolerance; screen-space post-processing passes (Bloom, Eye Adaptation, DRS/`ComputeTAAU`) have dedicated unit/integration assertions rather than being conflated with path-traced transport.
- **In-game Screenshot Mode** uses the displayed scene, resident terrain, weather, camera and moving bodies at the pause point. It leaves the real-time scene intact.

Bound each dispatch to 65,536 primary paths, partitioning in screen space and then sample space. Count completed samples in each pixel. An incomplete image returns a typed error before normalisation or PNG export.

The reference mode shares WGSL modules with the real-time pipeline through compile-time shader specialization (`REFERENCE_MODE`).

## Quality philosophy: console-grade unified rendering

Every visual feature is always enabled. Different hardware produces images that differ in resolution and clarity, **never in content**. A player on low-end hardware sees the same DI, GI, reflections, clouds, SSS, and atmosphere as a player on high-end hardware — just at lower internal resolution.

This is a deliberate departure from traditional PC quality presets that toggle features on/off. The rationale:

- **Visual consistency**: all players see the same game. No "I turned off reflections and the puzzle hint disappeared."
- **DRS handles performance**: dynamic resolution scaling, temporal upscaling, and frame interpolation absorb hardware variance far more gracefully than feature toggles.
- **Simplicity**: fewer knobs = fewer combinations to test = fewer bugs.

### Quality tiers

`render/src/quality.rs` defines a minimal set of quality tiers. All tiers run the full rendering pipeline. The differences are purely in **sampling quality** — how many samples, at what resolution:

| Setting | Standard | High |
|---|---|---|
| Sun soft-shadow / DI spatial taps | 1 visibility ray + 3 spatial reservoir taps | 1 visibility ray + 5 spatial reservoir taps |
| Reflections | Half res, single bounce | Half res, 2-bounce specular chain |
| Clouds | Half-res volumetric (32 steps) | Full-res volumetric (64 steps) |
| Denoise | Temporal + spatial 3-pass à-trous | Temporal + spatial 5-pass à-trous |
| Bloom | Half-res 4-mip 13-tap chain | Full-res 6-mip 13-tap chain |

Features that are **always on at full quality** regardless of tier: ReSTIR DI, ReSTIR GI (half-resolution paths), atmosphere (LUT sky + aerial perspective + froxels), SSS (thickness model), multi-scattered clouds.

**Default**: High. DRS automatically adapts internal resolution to maintain frame budget.

### No feature toggles

The following are **never disabled**:

- Ray tracing (S64 compute or hardware-accelerated — always active).
- Direct illumination via ReSTIR DI.
- Global illumination (ReSTIR GI).
- Subsurface scattering.
- Atmospheric scattering and aerial perspective.
- Eye adaptation and HDR pipeline.
- Bloom.

If hardware cannot sustain the frame budget at the active upscaler’s minimum internal resolution, the DRS controller reduces sampling counts (cloud steps, volumetric steps, GI candidates) before ever considering feature removal.

## Dynamic resolution scaling (DRS)

Console-grade adaptive resolution is the **primary** mechanism for hardware variance, not quality presets:

- Target frame time: 16.67 ms (60 fps).
- **Zero-allocation fixed texture pool**: all G-buffer, lighting, reservoir, history, and HDR intermediate textures are allocated **once** at full swapchain output resolution (reallocated only when the OS window itself resizes). Changing the active `RenderScale` adjusts active compute dispatch dimensions and sub-rectangle UV bounds within those fixed textures — **never** destroying or reallocating GPU textures on DRS adjustments.
- **GPU time measurement**: prefer `wgpu::QueryType::Timestamp` (`TIMESTAMP_QUERY` feature negotiated on adapter startup) for true GPU frame timing; fall back to smoothed CPU submission intervals only when hardware timestamps are unsupported.
- **Unified upscaler/DRS control**: `DynamicResolutionController` outputs not just `RenderScale` but also jitter sequence, history reset, and upscaler sharpen strength, ensuring stable visual quality.
- **Feedback controller**: GPU time drives smooth control (EMA + PID-like gain limiting), preventing resolution oscillation.
- On sustained overload, progressively lower internal resolution to 50%. A temporal backend with a larger supported reconstruction range may continue down to its device limit or one third, whichever is higher. Reduce the sampling budget only at this floor. Keep every lighting pass active.
- On GPU headroom: gradually restore to 1.0.

Combined with temporal upscaling (ComputeTAAU / MetalFX / DLSS) and optional frame interpolation, even low-end hardware maintains a consistent visual experience at reduced resolution rather than a degraded feature set.

**Architecture**: DRS does not scatter across passes. `DynamicResolutionController` (Rust) outputs a single `RenderScale` bounded by the active reconstruction backend and the player’s ceiling. All resolution-dependent textures and dispatches read from this single source.

## Minimum host profile

The lowest hardware the renderer must remain usable on:

- 4-core CPU (any desktop class from the last 8 years).
- 8 GB RAM.
- GPU exposing wgpu's `DOWNLEVEL_DEFAULTS` features plus compute storage textures (essentially any GPU from the last 6 years on Vulkan/Metal/DX12).

On this profile DRS may settle at 50% internal resolution on the `Standard` sampling tier with cloud and volumetric step counts scaled down, while keeping every rendering stage active. The path-traced reference mode is not expected to be interactive on this profile — it remains usable for offline screenshots and CI.

## Platform capability layer

`render/src/platform.rs` encodes platform selection policy. The `PlatformCapabilities` struct detects GPU capabilities at initialisation and selects backends.

### Ray tracing backends

| Backend | Description | Platform |
|---|---|---|
| `S64ComputeRayTracer` | Default. Pure WGSL, pure wgpu. All platforms. | Universal |
| `MetalIntersectorTracer` | Apple-native. Uses `wgpu::hal` to access Metal device, calls `MTLIntersector` API. M3/A17 Pro+ get hardware RT acceleration; M1/M2 get Metal's optimised software fallback. | Apple |
| `WgpuRayQueryTracer` | When `wgpu::Features::EXPERIMENTAL_RAY_QUERY` is supported by the backend. | Vulkan/DX12 |

**Apple strategy**: Apple platforms prefer Metal-native ray tracing over waiting for wgpu's experimental Metal RT. `MetalIntersectorTracer` is a single implementation — it does not distinguish "hardware" from "software" path. Metal handles that transparently.

**Hybrid voxel traversal**: the plan does not assume one AABB per voxel. Instead, the Apple path is hybrid:

- Coarse S64 hierarchy (L0/L1 nodes) exported as AABB acceleration structure entries.
- `MTLIntersector` handles coarse intersection → quickly determines hit region.
- Compute/DDA handles fine voxel traversal within the hit region.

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

On macOS the MetalFX temporal scaler consumes the active colour rectangle, reverse-Z depth and unjittered previous-minus-current motion in input pixels. Pass the negative of the camera ray sample offset on both axes as the projection jitter. The renderer encodes it on the same Metal queue after the scene command buffer and resets its history on camera cuts and resize. The portable path remains available when the native scaler is unavailable.

The window receives linear HDR from either temporal upscaler with a texture copy. This keeps the native scaler's output private and allows the UI to load the result on shared Metal drawables. SDR, resampling and packed readbacks keep the display resolve.

An offscreen RGBA16F storage target can receive the MetalFX result directly if it has the requested size, private storage and all required usage flags. Register the destination with wgpu before reconstruction so initialization precedes the native write. Release the target after encoding. For linear MetalFX presentation, read the first and last Metal command buffers’ GPU start and end times on completion. This covers reconstruction and the optional window copy even when independent compute work overlaps them. ComputeTAAU and display resolves take their end timestamp on the final image dispatch.

Backend selection priority:

1. User-explicit override.
2. Platform-native: MetalFX (Apple) / DirectSR (Windows, when mature).
3. Vendor-accelerated: DLSS / XeSS.
4. Seamless fallback to `ComputeTAAU`.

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

## Platform optimisation matrix

### Apple (M1+)

| Optimisation | Mechanism | Requires hal escape | Impact |
|---|---|---|---|
| Shared primary storage | `MAPPABLE_PRIMARY_BUFFERS`, `MAP_WRITE \| STORAGE` | No (pure wgpu) | Map at creation, stream edits without a mapping wait |
| MetalFX temporal upscaling | Low-res render → MetalFX upscale | Yes | Significant render cost reduction |
| MetalFX denoise+upscale | Few rays + noisy image → simultaneous denoise and upscale | Yes | Can replace custom denoise pass |
| MetalFX frame interpolation | Generate intermediate frame every 2 frames | Yes | Increase perceived framerate |
| Hardware RT (M3/A17 Pro+) | `MTLIntersector`, M1/M2 software fallback | Yes | Ray intersection acceleration |
| FP16 pipeline | WGSL `f16` + `SHADER_F16` feature | No | Halve bandwidth for reservoir/denoise/bloom |
| Dynamic Caching (M3+) | Automatic hardware register/resource optimisation | No | Fully transparent |
| Neural Engine inference | Core ML / ANE, does not consume GPU | Yes (native FFI) | Far-future AI inference |
| Memoryless render targets | Frame-internal temporary RTs stay in tile memory | Requires hal or wgpu support | Reduce system memory bandwidth |

### Windows / NVIDIA

| Optimisation | Mechanism | Requires hal escape | Impact |
|---|---|---|---|
| DLSS upscaling | Tensor Core temporal upscaling | Yes | Quality + performance |
| DLSS frame generation | AI frame generation | Yes | Perceived framerate increase |
| DLSS ray reconstruction | AI ray tracing result reconstruction | Yes | May replace traditional denoiser |
| Hardware RT (RT Core) | Vulkan / D3D12 ray query | When wgpu stabilises | RTX GPU acceleration |
| FP16 | Same as above | No | Bandwidth reduction |

### Linux / Vulkan

| Optimisation | Mechanism | Impact |
|---|---|---|
| Hardware RT | Vulkan backend ray query | NVIDIA/AMD acceleration |
| XeSS | Via Vulkan | Intel Arc benefit |

### Universal (pure wgpu baseline)

| Optimisation | Mechanism | Impact |
|---|---|---|
| UMA detection | `MAPPABLE_PRIMARY_BUFFERS` feature | Apple Silicon + integrated GPUs benefit |
| FP16 pipeline | `SHADER_F16` feature | All FP16-capable GPUs |
| ComputeTAAU fallback | Custom temporal upscale shader | Runs on any platform |
| Custom denoiser | Temporal + à-trous wavelet | Runs on any platform |
| S64 compute ray march | Software ray tracing | Always-available baseline |
| DRS | GPU timestamp feedback control | Adapts to all hardware |

## Performance strategy

The performance strategy is layered:

1. **Fully portable wgpu baseline**: every rendering feature has a pure-wgpu compute implementation that runs on all platforms (this is the current commitment).
2. **Capability-based pure-wgpu optimisations**: UMA zero-copy and FP16 are activated via feature detection, no platform-specific code.
3. **Optional platform integration modules**: behind traits and feature gates, accessed via `wgpu::hal` escape hatches where needed.

**Development order**: implement and verify the portable pure-wgpu compute baseline across all passes first, then layer capability-detected optimisations (`MAPPABLE_PRIMARY_BUFFERS`, `SHADER_F16`, `TIMESTAMP_QUERY`) and optional `wgpu::hal` platform modules (`MetalFX`, `MetalIntersector`, `DLSS`, `DirectSR`) behind the traits above. Each backend is fallback-safe so no platform-specific branching enters the render graph.

## Pinned versions

Dependency versions are governed exclusively by the workspace `Cargo.toml` (`wgpu`, `winit`, `naga`, `encase`, `egui`, `egui-wgpu`, `egui-winit`; see spec 11).
