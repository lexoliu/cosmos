//! Per-chunk dense material storage, lazy SI extension slabs, sparse phase-change
//! enthalpy remainders, sparse block entities, and 512-bit L1 dirty tracking.

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::{MaterialId, Voxel};
use rustc_hash::FxHashMap;

use crate::block_entity::{BlockEntity, ChunkBlockEntities};
use crate::dirty::{L1_DIRTY_ALL, L1_DIRTY_EMPTY, L1DirtyMask, l1_set_dirty};
use crate::pool::alloc_zeroed_material_buffer;

/// Reference default chunk temperature in SI kelvin (`293.0 K`, exact fixed-point `4688`).
pub const DEFAULT_TEMPERATURE_KELVIN: f32 = 293.0;

/// Reference default chunk pressure in SI pascal (`0 Pa` = vacuum).
pub const DEFAULT_PRESSURE_PASCAL: f32 = 0.0;

/// Fixed-point raw temperature encoding of [`DEFAULT_TEMPERATURE_KELVIN`]
/// (`round(293.0 * 16.0) = 4688`).
pub const DEFAULT_TEMPERATURE_RAW: u16 = 4688;

/// Fixed-point raw pressure encoding of [`DEFAULT_PRESSURE_PASCAL`] (`0`).
pub const DEFAULT_PRESSURE_RAW: u16 = 0;

/// Isolated bridge between `ChunkExtData`'s SI fixed-point storage and
/// `cosmos-core`'s `Voxel` type.
///
/// Once issue #15 lands SI fixed-point `Voxel` accessors in `cosmos-core`,
/// this module routes directly through `cosmos_core::voxel` conversion helpers.
mod voxel_codec {
    use cosmos_core::voxel::{MaterialId, Voxel};

    use super::{DEFAULT_PRESSURE_RAW, DEFAULT_TEMPERATURE_RAW};

    const TEMPERATURE_UNITS_PER_KELVIN: f32 = 16.0;
    const PASCALS_PER_PRESSURE_UNIT: f32 = 16.0;

    #[must_use]
    pub fn encode_temperature_kelvin(kelvin: f32) -> u16 {
        assert!(
            kelvin.is_finite(),
            "temperature must be finite kelvin, got {kelvin}"
        );
        let scaled = (kelvin.max(0.0) * TEMPERATURE_UNITS_PER_KELVIN).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            scaled.clamp(0.0, f32::from(u16::MAX)) as u16
        }
    }

    #[must_use]
    pub fn decode_temperature_kelvin(raw: u16) -> f32 {
        f32::from(raw) / TEMPERATURE_UNITS_PER_KELVIN
    }

    #[must_use]
    pub fn encode_pressure_pascal(pascal: f32) -> u16 {
        assert!(
            pascal.is_finite(),
            "pressure must be finite pascal, got {pascal}"
        );
        let scaled = (pascal.max(0.0) / PASCALS_PER_PRESSURE_UNIT).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            scaled.clamp(0.0, f32::from(u16::MAX)) as u16
        }
    }

    #[must_use]
    pub fn decode_pressure_pascal(raw: u16) -> f32 {
        f32::from(raw) * PASCALS_PER_PRESSURE_UNIT
    }

    #[must_use]
    pub fn from_raw_fields(
        material: MaterialId,
        fluid_type: MaterialId,
        fluid_level: u8,
        temperature_raw: u16,
        pressure_raw: u16,
    ) -> Voxel {
        let temperature = if temperature_raw == DEFAULT_TEMPERATURE_RAW {
            Voxel::VACUUM.temperature
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                decode_temperature_kelvin(temperature_raw)
                    .round()
                    .clamp(0.0, f32::from(u16::MAX)) as u16
            }
        };
        let pressure = if pressure_raw == DEFAULT_PRESSURE_RAW {
            0
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                decode_pressure_pascal(pressure_raw)
                    .round()
                    .clamp(0.0, f32::from(u16::MAX)) as u16
            }
        };
        Voxel {
            material,
            fluid_type: u8::try_from(fluid_type).unwrap_or(u8::MAX),
            fluid_level,
            temperature,
            pressure,
        }
    }

    #[must_use]
    pub fn to_raw_fields(voxel: Voxel) -> (MaterialId, MaterialId, u8, u16, u16) {
        let temperature_raw = if voxel.temperature == Voxel::VACUUM.temperature {
            DEFAULT_TEMPERATURE_RAW
        } else {
            encode_temperature_kelvin(f32::from(voxel.temperature))
        };
        let pressure_raw = if voxel.pressure == 0 {
            DEFAULT_PRESSURE_RAW
        } else {
            encode_pressure_pascal(f32::from(voxel.pressure))
        };
        (
            voxel.material,
            MaterialId::from(voxel.fluid_type),
            voxel.fluid_level,
            temperature_raw,
            pressure_raw,
        )
    }
}

/// Optional per-chunk fluid, gas, thermal, and pressure payload.
///
/// Allocated lazily only when a chunk deviates from solid-only ambient defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkExtData {
    /// Liquid or gas species per voxel (`0` = none), using the shared [`MaterialId`] registry.
    pub fluid_type: [MaterialId; CHUNK_VOLUME],
    /// Liquid fill fraction (`0..=255`) or normalized gas density (`0..=255`).
    pub fluid_level: [u8; CHUNK_VOLUME],
    /// Fixed-point temperature (`round(kelvin * 16.0)`).
    pub temperature: [u16; CHUNK_VOLUME],
    /// Fixed-point pressure (`round(pascal / 16.0)`).
    pub pressure: [u16; CHUNK_VOLUME],
}

impl ChunkExtData {
    /// Allocates a boxed default extension slab directly on the heap,
    /// initialized to vacuum fluids, [`DEFAULT_TEMPERATURE_RAW`] (`293.0 K`),
    /// and `0 Pa`, without placing a 224 KB temporary on the stack.
    #[must_use]
    pub fn new_default_boxed() -> Box<Self> {
        let mut uninit = Box::<Self>::new_uninit();
        // SAFETY: `ChunkExtData` consists solely of primitive integer arrays
        // (`[MaterialId; CHUNK_VOLUME]`, `[u8; CHUNK_VOLUME]`, `[u16; CHUNK_VOLUME]`),
        // for which an all-zero bit pattern is a valid initialized value.
        let mut ext = unsafe {
            std::ptr::write_bytes(uninit.as_mut_ptr(), 0, 1);
            uninit.assume_init()
        };
        ext.temperature.fill(DEFAULT_TEMPERATURE_RAW);
        ext
    }

    /// Clones this extension slab directly into a fresh heap allocation without
    /// placing a 224 KB temporary on the stack.
    #[must_use]
    pub fn clone_boxed(&self) -> Box<Self> {
        let mut uninit = Box::<Self>::new_uninit();
        // SAFETY: `self` is a valid initialized `ChunkExtData` and `uninit`
        // points to a distinct, properly aligned heap allocation of `Self`.
        unsafe {
            std::ptr::copy_nonoverlapping(self, uninit.as_mut_ptr(), 1);
            uninit.assume_init()
        }
    }

    /// Resets all arrays in place back to SI default values for pool reuse.
    pub fn reset_to_default(&mut self) {
        self.fluid_type.fill(0);
        self.fluid_level.fill(0);
        self.temperature.fill(DEFAULT_TEMPERATURE_RAW);
        self.pressure.fill(DEFAULT_PRESSURE_RAW);
    }

    /// Returns `true` if every voxel in this slab holds default values.
    #[must_use]
    pub fn is_all_default(&self) -> bool {
        self.fluid_type.iter().all(|&v| v == 0)
            && self.fluid_level.iter().all(|&v| v == 0)
            && self
                .temperature
                .iter()
                .all(|&v| v == DEFAULT_TEMPERATURE_RAW)
            && self.pressure.iter().all(|&v| v == DEFAULT_PRESSURE_RAW)
    }

    /// Returns the SI temperature in kelvin at `local_pos`.
    #[must_use]
    pub fn temperature_kelvin(&self, local_pos: LocalPos) -> f32 {
        voxel_codec::decode_temperature_kelvin(self.temperature[local_pos.to_index()])
    }

    /// Sets the SI temperature in kelvin at `local_pos` (clamped to fixed-point range).
    pub fn set_temperature_kelvin(&mut self, local_pos: LocalPos, kelvin: f32) {
        self.temperature[local_pos.to_index()] = voxel_codec::encode_temperature_kelvin(kelvin);
    }

    /// Returns the SI pressure in pascal at `local_pos`.
    #[must_use]
    pub fn pressure_pascal(&self, local_pos: LocalPos) -> f32 {
        voxel_codec::decode_pressure_pascal(self.pressure[local_pos.to_index()])
    }

    /// Sets the SI pressure in pascal at `local_pos` (clamped to fixed-point range).
    pub fn set_pressure_pascal(&mut self, local_pos: LocalPos, pascal: f32) {
        self.pressure[local_pos.to_index()] = voxel_codec::encode_pressure_pascal(pascal);
    }
}

/// Dense `32x32x32` chunk storage paired with lazy physical, thermal, and
/// block-entity overlays.
#[derive(Debug)]
pub struct ChunkData {
    coord: ChunkCoord,
    /// Dense 64 KB structural material array (`u16 * 32 768`), recycled via [`crate::ChunkPool`].
    pub material: Box<[MaterialId; CHUNK_VOLUME]>,
    /// Optional fluid/gas/temperature/pressure extension slab.
    pub ext: Option<Box<ChunkExtData>>,
    /// Sparse sub-step latent heat accumulator (`J`) for active phase transitions.
    pub latent_heat_j: Option<FxHashMap<LocalPos, f32>>,
    /// Sparse per-chunk block entity overlay for stateful blocks.
    pub block_entities: Option<Box<ChunkBlockEntities>>,
    /// Per-chunk 512-bit L1 (`4x4x4` sub-block) render dirty mask.
    l1_dirty: L1DirtyMask,
}

impl Clone for ChunkData {
    fn clone(&self) -> Self {
        let mut material = alloc_zeroed_material_buffer();
        material.copy_from_slice(self.material.as_slice());
        Self {
            coord: self.coord,
            material,
            ext: self.ext.as_deref().map(ChunkExtData::clone_boxed),
            latent_heat_j: self.latent_heat_j.clone(),
            block_entities: self.block_entities.clone(),
            l1_dirty: self.l1_dirty,
        }
    }
}

impl PartialEq for ChunkData {
    fn eq(&self, other: &Self) -> bool {
        self.coord == other.coord
            && self.material == other.material
            && self.ext == other.ext
            && self.latent_heat_j == other.latent_heat_j
            && self.block_entities == other.block_entities
    }
}

impl ChunkData {
    /// Creates an empty vacuum chunk at `coord` with a heap-allocated 64 KB buffer.
    #[must_use]
    pub fn new(coord: ChunkCoord) -> Self {
        Self {
            coord,
            material: alloc_zeroed_material_buffer(),
            ext: None,
            latent_heat_j: None,
            block_entities: None,
            l1_dirty: L1_DIRTY_EMPTY,
        }
    }

    /// Creates a chunk from its dense material buffer and optional extension slab.
    #[must_use]
    pub const fn from_parts(
        coord: ChunkCoord,
        material: Box<[MaterialId; CHUNK_VOLUME]>,
        ext: Option<Box<ChunkExtData>>,
    ) -> Self {
        Self {
            coord,
            material,
            ext,
            latent_heat_j: None,
            block_entities: None,
            l1_dirty: L1_DIRTY_EMPTY,
        }
    }

    /// Creates a chunk from all persisted overlays (material, ext, latent heat, block entities).
    #[must_use]
    pub fn from_parts_full(
        coord: ChunkCoord,
        material: Box<[MaterialId; CHUNK_VOLUME]>,
        ext: Option<Box<ChunkExtData>>,
        latent_heat_j: Option<FxHashMap<LocalPos, f32>>,
        block_entities: Option<Box<ChunkBlockEntities>>,
    ) -> Self {
        let latent_heat_j = latent_heat_j.filter(|map| !map.is_empty());
        let block_entities = block_entities.filter(|map| !map.is_empty());
        Self {
            coord,
            material,
            ext,
            latent_heat_j,
            block_entities,
            l1_dirty: L1_DIRTY_EMPTY,
        }
    }

    /// Consumes the chunk and returns its pooled backing buffers.
    #[must_use]
    pub fn into_buffers(self) -> (Box<[MaterialId; CHUNK_VOLUME]>, Option<Box<ChunkExtData>>) {
        (self.material, self.ext)
    }

    /// Returns this chunk's grid coordinate.
    #[must_use]
    pub const fn coord(&self) -> ChunkCoord {
        self.coord
    }

    /// Reads the solid [`MaterialId`] at `local_pos`.
    #[must_use]
    pub fn material(&self, local_pos: LocalPos) -> MaterialId {
        self.material[local_pos.to_index()]
    }

    /// Writes only the solid [`MaterialId`] at `local_pos`, marking its L1 sub-block dirty.
    pub fn set_material(&mut self, local_pos: LocalPos, material: MaterialId) -> MaterialId {
        let index = local_pos.to_index();
        let prev = self.material[index];
        self.material[index] = material;
        l1_set_dirty(&mut self.l1_dirty, local_pos);
        prev
    }

    /// Reads the fluid/gas [`MaterialId`] at `local_pos` (`0` = none).
    #[must_use]
    pub fn fluid_type(&self, local_pos: LocalPos) -> MaterialId {
        self.ext
            .as_deref()
            .map_or(0, |ext| ext.fluid_type[local_pos.to_index()])
    }

    /// Reads the fluid/gas fill level (`0..=255`) at `local_pos`.
    #[must_use]
    pub fn fluid_level(&self, local_pos: LocalPos) -> u8 {
        self.ext
            .as_deref()
            .map_or(0, |ext| ext.fluid_level[local_pos.to_index()])
    }

    /// Updates fluid/gas type and level at `local_pos`, allocating or reclaiming
    /// `ext` as needed and marking the L1 sub-block dirty.
    pub fn set_fluid(&mut self, local_pos: LocalPos, fluid_type: MaterialId, fluid_level: u8) {
        let index = local_pos.to_index();
        if fluid_type != 0 || fluid_level != 0 {
            let ext = self.ext.get_or_insert_with(ChunkExtData::new_default_boxed);
            ext.fluid_type[index] = fluid_type;
            ext.fluid_level[index] = fluid_level;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            ext.fluid_type[index] = 0;
            ext.fluid_level[index] = 0;
            if ext.is_all_default() {
                self.ext = None;
            }
        }
        l1_set_dirty(&mut self.l1_dirty, local_pos);
    }

    /// Returns the SI temperature in kelvin at `local_pos`.
    #[must_use]
    pub fn temperature_kelvin(&self, local_pos: LocalPos) -> f32 {
        self.ext.as_deref().map_or_else(
            || voxel_codec::decode_temperature_kelvin(DEFAULT_TEMPERATURE_RAW),
            |ext| ext.temperature_kelvin(local_pos),
        )
    }

    /// Sets the SI temperature in kelvin at `local_pos`, lazily allocating or
    /// reclaiming `ext` as needed.
    pub fn set_temperature_kelvin(&mut self, local_pos: LocalPos, kelvin: f32) {
        let raw = voxel_codec::encode_temperature_kelvin(kelvin);
        let index = local_pos.to_index();
        if raw != DEFAULT_TEMPERATURE_RAW {
            let ext = self.ext.get_or_insert_with(ChunkExtData::new_default_boxed);
            ext.temperature[index] = raw;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            ext.temperature[index] = DEFAULT_TEMPERATURE_RAW;
            if ext.is_all_default() {
                self.ext = None;
            }
        }
    }

    /// Returns the SI pressure in pascal at `local_pos`.
    #[must_use]
    pub fn pressure_pascal(&self, local_pos: LocalPos) -> f32 {
        self.ext.as_deref().map_or(DEFAULT_PRESSURE_PASCAL, |ext| {
            ext.pressure_pascal(local_pos)
        })
    }

    /// Sets the SI pressure in pascal at `local_pos`, lazily allocating or
    /// reclaiming `ext` as needed.
    pub fn set_pressure_pascal(&mut self, local_pos: LocalPos, pascal: f32) {
        let raw = voxel_codec::encode_pressure_pascal(pascal);
        let index = local_pos.to_index();
        if raw != DEFAULT_PRESSURE_RAW {
            let ext = self.ext.get_or_insert_with(ChunkExtData::new_default_boxed);
            ext.pressure[index] = raw;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            ext.pressure[index] = DEFAULT_PRESSURE_RAW;
            if ext.is_all_default() {
                self.ext = None;
            }
        }
    }

    /// Reads the combined [`Voxel`] payload at `local_pos`.
    #[must_use]
    pub fn get(&self, local_pos: LocalPos) -> Voxel {
        let index = local_pos.to_index();
        let material = self.material[index];

        let Some(ext) = self.ext.as_deref() else {
            return voxel_codec::from_raw_fields(
                material,
                0,
                0,
                DEFAULT_TEMPERATURE_RAW,
                DEFAULT_PRESSURE_RAW,
            );
        };

        voxel_codec::from_raw_fields(
            material,
            ext.fluid_type[index],
            ext.fluid_level[index],
            ext.temperature[index],
            ext.pressure[index],
        )
    }

    /// Writes `voxel` at `local_pos`, updating lazy `ext` storage and marking
    /// the corresponding 512-bit L1 sub-block dirty. Returns the previous voxel.
    pub fn set(&mut self, local_pos: LocalPos, voxel: Voxel) -> Voxel {
        let index = local_pos.to_index();
        let prev = self.get(local_pos);
        let (material, fluid_type, fluid_level, temperature, pressure) =
            voxel_codec::to_raw_fields(voxel);

        self.material[index] = material;

        let needs_ext = fluid_type != 0
            || fluid_level != 0
            || temperature != DEFAULT_TEMPERATURE_RAW
            || pressure != DEFAULT_PRESSURE_RAW;

        if needs_ext {
            let ext = self.ext.get_or_insert_with(ChunkExtData::new_default_boxed);
            ext.fluid_type[index] = fluid_type;
            ext.fluid_level[index] = fluid_level;
            ext.temperature[index] = temperature;
            ext.pressure[index] = pressure;
        } else if let Some(ext) = self.ext.as_deref_mut() {
            ext.fluid_type[index] = 0;
            ext.fluid_level[index] = 0;
            ext.temperature[index] = DEFAULT_TEMPERATURE_RAW;
            ext.pressure[index] = DEFAULT_PRESSURE_RAW;

            if ext.is_all_default() {
                self.ext = None;
            }
        }

        l1_set_dirty(&mut self.l1_dirty, local_pos);
        prev
    }

    /// Fills the entire chunk with `material` and marks all 512 L1 sub-blocks dirty.
    ///
    /// # Panics
    ///
    /// Panics if `ext` contains non-default values, preventing accidental silent
    /// discard of active fluid/thermal state.
    pub fn fill_material(&mut self, material: MaterialId) {
        self.material.fill(material);
        if let Some(ext) = self.ext.as_deref() {
            assert!(
                ext.is_all_default(),
                "fill_material called but ext contains non-default values"
            );
        }
        self.ext = None;
        self.l1_dirty = L1_DIRTY_ALL;
    }

    /// Returns `true` if every voxel shares one solid material and default extension values.
    #[must_use]
    pub fn is_uniform(&self) -> bool {
        let Some((&first, rest)) = self.material.split_first() else {
            return true;
        };

        if !rest.iter().all(|&m| m == first) {
            return false;
        }

        self.ext.as_deref().is_none_or(ChunkExtData::is_all_default)
    }

    /// Reads the sparse phase-change latent heat remainder (`J`) at `local_pos`.
    #[must_use]
    pub fn latent_heat_j(&self, local_pos: LocalPos) -> f32 {
        self.latent_heat_j
            .as_ref()
            .and_then(|map| map.get(&local_pos).copied())
            .unwrap_or(0.0)
    }

    /// Sets the sparse phase-change latent heat remainder (`J`) at `local_pos`.
    ///
    /// Passing `0.0` removes the entry and frees the sparse map when empty.
    ///
    /// # Panics
    ///
    /// Panics if `joules` is NaN or infinite.
    pub fn set_latent_heat_j(&mut self, local_pos: LocalPos, joules: f32) {
        assert!(
            joules.is_finite(),
            "latent heat remainder must be finite joules, got {joules}"
        );
        if joules == 0.0 {
            self.clear_latent_heat_j(local_pos);
        } else {
            self.latent_heat_j
                .get_or_insert_with(FxHashMap::default)
                .insert(local_pos, joules);
        }
    }

    /// Adds `delta_joules` to the sparse latent heat accumulator at `local_pos`
    /// and returns the updated remainder (`J`).
    ///
    /// # Panics
    ///
    /// Panics if `delta_joules` or the resulting sum is non-finite.
    pub fn add_latent_heat_j(&mut self, local_pos: LocalPos, delta_joules: f32) -> f32 {
        assert!(
            delta_joules.is_finite(),
            "latent heat delta must be finite joules, got {delta_joules}"
        );
        let updated = self.latent_heat_j(local_pos) + delta_joules;
        self.set_latent_heat_j(local_pos, updated);
        updated
    }

    /// Removes any latent heat accumulator entry at `local_pos`, reclaiming the
    /// sparse map if it becomes empty.
    pub fn clear_latent_heat_j(&mut self, local_pos: LocalPos) {
        if let Some(map) = self.latent_heat_j.as_mut() {
            map.remove(&local_pos);
            if map.is_empty() {
                self.latent_heat_j = None;
            }
        }
    }

    /// Returns `true` if any voxel in this chunk has a non-zero latent heat remainder.
    #[must_use]
    pub fn has_latent_heat(&self) -> bool {
        self.latent_heat_j.as_ref().is_some_and(|m| !m.is_empty())
    }

    /// Returns all non-zero latent heat remainders sorted deterministically by
    /// `LocalPos::to_index()`.
    #[must_use]
    pub fn latent_heat_entries(&self) -> Vec<(LocalPos, f32)> {
        let Some(map) = self.latent_heat_j.as_ref() else {
            return Vec::new();
        };
        let mut entries: Vec<(LocalPos, f32)> = map.iter().map(|(&pos, &j)| (pos, j)).collect();
        entries.sort_unstable_by_key(|(pos, _)| pos.to_index());
        entries
    }

    /// Returns the sparse block-entity map if allocated.
    #[must_use]
    pub fn block_entities(&self) -> Option<&ChunkBlockEntities> {
        self.block_entities.as_deref()
    }

    /// Returns a mutable reference to the sparse block-entity map, lazily
    /// allocating it on first access.
    pub fn block_entities_mut(&mut self) -> &mut ChunkBlockEntities {
        self.block_entities
            .get_or_insert_with(|| Box::new(FxHashMap::default()))
    }

    /// Looks up a block entity at `local_pos`.
    #[must_use]
    pub fn get_block_entity(&self, local_pos: LocalPos) -> Option<&BlockEntity> {
        self.block_entities
            .as_deref()
            .and_then(|map| map.get(&local_pos))
    }

    /// Looks up a mutable block entity at `local_pos`.
    #[must_use]
    pub fn get_block_entity_mut(&mut self, local_pos: LocalPos) -> Option<&mut BlockEntity> {
        self.block_entities
            .as_deref_mut()
            .and_then(|map| map.get_mut(&local_pos))
    }

    /// Inserts or replaces a block entity at `local_pos`, lazily allocating the
    /// sparse overlay.
    pub fn insert_block_entity(
        &mut self,
        local_pos: LocalPos,
        entity: BlockEntity,
    ) -> Option<BlockEntity> {
        self.block_entities_mut().insert(local_pos, entity)
    }

    /// Removes the block entity at `local_pos`, freeing the sparse overlay map
    /// when the last entry is removed.
    pub fn remove_block_entity(&mut self, local_pos: LocalPos) -> Option<BlockEntity> {
        let removed = self.block_entities.as_deref_mut()?.remove(&local_pos);
        if self
            .block_entities
            .as_deref()
            .is_some_and(FxHashMap::is_empty)
        {
            self.block_entities = None;
        }
        removed
    }

    /// Returns `true` if this chunk currently holds any block entities.
    #[must_use]
    pub fn has_block_entities(&self) -> bool {
        self.block_entities
            .as_deref()
            .is_some_and(|map| !map.is_empty())
    }

    /// Returns all block entities sorted deterministically by `LocalPos::to_index()`.
    #[must_use]
    pub fn block_entity_entries(&self) -> Vec<(LocalPos, BlockEntity)> {
        let Some(map) = self.block_entities.as_deref() else {
            return Vec::new();
        };
        let mut entries: Vec<(LocalPos, BlockEntity)> = map
            .iter()
            .map(|(&pos, entity)| (pos, entity.clone()))
            .collect();
        entries.sort_unstable_by_key(|(pos, _)| pos.to_index());
        entries
    }

    /// Returns this chunk's 512-bit L1 (`4x4x4` sub-block) dirty mask.
    #[must_use]
    pub const fn l1_dirty_mask(&self) -> &L1DirtyMask {
        &self.l1_dirty
    }

    /// Takes and clears this chunk's 512-bit L1 dirty mask.
    pub const fn take_l1_dirty_mask(&mut self) -> L1DirtyMask {
        let mask = self.l1_dirty;
        self.l1_dirty = L1_DIRTY_EMPTY;
        mask
    }

    /// Clears this chunk's 512-bit L1 dirty mask.
    pub const fn clear_l1_dirty_mask(&mut self) {
        self.l1_dirty = L1_DIRTY_EMPTY;
    }

    /// Marks the `4x4x4` L1 sub-block containing `local_pos` as dirty.
    pub const fn mark_l1_dirty(&mut self, local_pos: LocalPos) {
        l1_set_dirty(&mut self.l1_dirty, local_pos);
    }

    /// Marks all 512 L1 sub-blocks in this chunk as dirty.
    pub const fn mark_all_l1_dirty(&mut self) {
        self.l1_dirty = L1_DIRTY_ALL;
    }
}
