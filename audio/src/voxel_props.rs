//! Internal voxel and material property adapters for `cosmos-audio`.
//!
//! Isolates fixed-point `Voxel` and `MaterialDef` lookups behind a single
//! boundary so upstream SI unit migrations remain localized.

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::chunk::ChunkData;
use cosmos_voxel::world::VoxelWorld;
use rustc_hash::FxHashMap;
use std::sync::Arc;

use crate::acoustics::{AcousticS64, AcousticS64Builder};

/// Liquid fill threshold (0..=255) above which a voxel counts as submerged liquid.
pub const SUBMERGED_FLUID_LEVEL_THRESHOLD: u8 = 128;

/// Standard dry-air density at sea level (kg/m^3).
pub const STANDARD_AIR_DENSITY_KG_M3: f32 = 1.225;

/// Standard atmosphere pressure (Pa).
pub const STANDARD_ATMOSPHERE_PA: f32 = 101_325.0;

/// Thin-atmosphere upper threshold (Pa).
pub const THIN_ATMOSPHERE_MAX_PA: f32 = 50_000.0;

/// Extracted physical properties of a single voxel for acoustic evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticVoxelSample {
    /// Solid/gas material identifier (`0` is empty/vacuum).
    pub material: MaterialId,
    /// Fluid material identifier (`0` if no fluid).
    pub fluid_type: MaterialId,
    /// Fluid level (`0..=255`).
    pub fluid_level: u8,
    /// Local temperature in Kelvin.
    pub temperature_k: f32,
    /// Local pressure in Pascals.
    pub pressure_pa: f32,
    /// True when the voxel cannot carry acoustic waves (`P_local == 0 && fluid_level == 0`).
    pub is_vacuum: bool,
}

impl Default for AcousticVoxelSample {
    fn default() -> Self {
        Self {
            material: 0,
            fluid_type: 0,
            fluid_level: 0,
            temperature_k: 293.0,
            pressure_pa: 0.0,
            is_vacuum: true,
        }
    }
}

impl AcousticVoxelSample {
    /// Converts a `cosmos_core::voxel::Voxel` into an SI acoustic sample.
    #[must_use]
    pub fn from_voxel(voxel: Voxel, air_material_id: Option<MaterialId>) -> Self {
        let temperature_k = f32::from(voxel.temperature);
        let pressure_pa = f32::from(voxel.pressure);
        let fluid_type = MaterialId::from(voxel.fluid_type);
        let is_gas_or_empty = voxel.material == 0 || Some(voxel.material) == air_material_id;
        let is_vacuum = is_gas_or_empty && voxel.fluid_level == 0 && pressure_pa <= 0.0;
        Self {
            material: voxel.material,
            fluid_type,
            fluid_level: voxel.fluid_level,
            temperature_k,
            pressure_pa,
            is_vacuum,
        }
    }

    /// Returns true if the listener head at this voxel is submerged in liquid.
    #[must_use]
    pub fn is_underwater(self, materials: &MaterialRegistry) -> bool {
        let fluid_is_liquid = self.fluid_level > SUBMERGED_FLUID_LEVEL_THRESHOLD
            && self.fluid_type != 0
            && materials
                .get(self.fluid_type)
                .is_some_and(|def| def.phase_at_293k == Phase::Liquid);
        if fluid_is_liquid {
            return true;
        }
        self.material != 0
            && materials
                .get(self.material)
                .is_some_and(|def| def.phase_at_293k == Phase::Liquid)
    }

    /// Returns the acoustic blocking/interface material at this voxel, if solid or submerged liquid.
    #[must_use]
    pub fn acoustic_material(self, materials: &MaterialRegistry) -> Option<MaterialId> {
        if self.material != 0
            && let Some(def) = materials.get(self.material)
            && def.phase_at_293k != Phase::Gas
        {
            return Some(self.material);
        }
        if self.fluid_level > SUBMERGED_FLUID_LEVEL_THRESHOLD
            && self.fluid_type != 0
            && materials
                .get(self.fluid_type)
                .is_some_and(|def| def.phase_at_293k == Phase::Liquid)
        {
            return Some(self.fluid_type);
        }
        None
    }
}

/// Returns the material density in SI `kg/m^3`.
#[must_use]
pub fn material_density_kg_m3(def: &MaterialDef) -> f32 {
    // Pre-#15 `assets/materials.toml` encodes densities in g/cm^3 (e.g. water = 1.0, stone = 2.5),
    // while SI `MaterialDef` uses kg/m^3 (water = 1000.0). Both share identical ratios when scaled
    // cleanly for impedance calculations, and values >= 50 for solid/liquid are already kg/m^3.
    if def.phase_at_293k != Phase::Gas && def.density > 0.0 && def.density < 50.0 {
        def.density * 1000.0
    } else {
        def.density.max(0.0)
    }
}

/// Read-only acoustic world query interface used by ray tracing and flood-fill reverb.
pub trait AcousticWorldView {
    /// Samples the voxel at `world_pos`.
    fn sample_voxel(
        &self,
        world_pos: WorldPos,
        materials: &MaterialRegistry,
    ) -> AcousticVoxelSample;

    /// Returns a prebuilt `AcousticS64` acceleration structure for `coord`, if resident.
    fn acoustic_s64(&self, _coord: ChunkCoord) -> Option<&AcousticS64> {
        None
    }

    /// Returns true if the chunk at `coord` is loaded in this acoustic snapshot.
    fn has_chunk(&self, coord: ChunkCoord) -> bool;
}

/// Thread-local chunk & S64 cache owned exclusively by the audio worker.
#[derive(Debug, Default)]
pub struct AcousticChunkCache {
    chunks: FxHashMap<ChunkCoord, CachedAcousticChunk>,
    air_material_id: Option<MaterialId>,
}

#[derive(Debug)]
struct CachedAcousticChunk {
    data: Arc<ChunkData>,
    s64: AcousticS64,
}

impl AcousticChunkCache {
    /// Creates an empty acoustic chunk cache.
    #[must_use]
    pub fn new(air_material_id: Option<MaterialId>) -> Self {
        Self {
            chunks: FxHashMap::default(),
            air_material_id,
        }
    }

    /// Inserts or replaces a chunk and rebuilds its `AcousticS64` hierarchy.
    pub fn upsert_chunk(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
        materials: &MaterialRegistry,
    ) {
        let mut builder = AcousticS64Builder::new();
        let s64 = builder.build_for_chunk(&chunk, materials);
        self.chunks
            .insert(coord, CachedAcousticChunk { data: chunk, s64 });
    }

    /// Removes an unloaded chunk from the audio cache.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) {
        self.chunks.remove(&coord);
    }

    /// Removes all chunks from the cache.
    pub fn clear(&mut self) {
        self.chunks.clear();
    }

    /// Number of resident chunks in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Returns true if no chunks are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Updates the air material identifier used to distinguish open air from vacuum.
    pub const fn set_air_material_id(&mut self, air_material_id: Option<MaterialId>) {
        self.air_material_id = air_material_id;
    }
}

impl AcousticWorldView for AcousticChunkCache {
    fn sample_voxel(
        &self,
        world_pos: WorldPos,
        _materials: &MaterialRegistry,
    ) -> AcousticVoxelSample {
        let (chunk_coord, local_pos) = world_pos.to_chunk_and_local();
        let Some(entry) = self.chunks.get(&chunk_coord) else {
            return AcousticVoxelSample::default();
        };
        AcousticVoxelSample::from_voxel(entry.data.get(local_pos), self.air_material_id)
    }

    fn acoustic_s64(&self, coord: ChunkCoord) -> Option<&AcousticS64> {
        self.chunks.get(&coord).map(|entry| &entry.s64)
    }

    fn has_chunk(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }
}

/// Extracts acoustic material array (`0` for non-occluding air/vacuum) from a chunk.
///
/// # Panics
///
/// Panics only if boxed slice conversion length mismatches `CHUNK_VOLUME` (unreachable).
#[must_use]
pub fn extract_acoustic_materials(
    chunk: &ChunkData,
    materials: &MaterialRegistry,
) -> Box<[MaterialId; CHUNK_VOLUME]> {
    let mut out: Box<[MaterialId; CHUNK_VOLUME]> = vec![0 as MaterialId; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("boxed slice has CHUNK_VOLUME elements");
    for (index, slot) in out.iter_mut().enumerate() {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        let sample = AcousticVoxelSample::from_voxel(voxel, materials.id_of("air"));
        *slot = sample.acoustic_material(materials).unwrap_or(0);
    }
    out
}

/// Adapter borrowing a `VoxelWorld` directly for synchronous tests or single-thread callers.
#[derive(Debug)]
pub struct VoxelWorldAcousticView<'a> {
    world: &'a VoxelWorld,
    s64_map: FxHashMap<ChunkCoord, AcousticS64>,
    air_material_id: Option<MaterialId>,
}

impl<'a> VoxelWorldAcousticView<'a> {
    /// Builds S64 acoustic indices for all resident chunks in `world`.
    #[must_use]
    pub fn new(world: &'a VoxelWorld, materials: &MaterialRegistry) -> Self {
        let mut builder = AcousticS64Builder::new();
        let mut s64_map = FxHashMap::default();
        for (&coord, chunk) in world.iter_chunks() {
            s64_map.insert(coord, builder.build_for_chunk(chunk, materials));
        }
        Self {
            world,
            s64_map,
            air_material_id: materials.id_of("air"),
        }
    }
}

impl AcousticWorldView for VoxelWorldAcousticView<'_> {
    fn sample_voxel(
        &self,
        world_pos: WorldPos,
        _materials: &MaterialRegistry,
    ) -> AcousticVoxelSample {
        AcousticVoxelSample::from_voxel(self.world.get_voxel(world_pos), self.air_material_id)
    }

    fn acoustic_s64(&self, coord: ChunkCoord) -> Option<&AcousticS64> {
        self.s64_map.get(&coord)
    }

    fn has_chunk(&self, coord: ChunkCoord) -> bool {
        self.world.get_chunk(coord).is_some()
    }
}
