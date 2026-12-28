//! Per-subsystem active-chunk tracking and deterministic checkerboard Morton dispatch.

use enum_map::{Enum, EnumMap};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::signal::SignalBehavior;
use cosmos_core::voxel::{MaterialId, Voxel};

/// Default number of consecutive idle ticks before a chunk sleeps in a subsystem.
pub const DEFAULT_IDLE_SLEEP_TICKS: u32 = 16;

/// Number of 3D checkerboard parity colours (`(x & 1, y & 1, z & 1)`).
pub const CHECKERBOARD_COLORS: usize = 8;

const MAX_LOCAL_COORD: u8 = 31;
const _: () = assert!(CHUNK_SIZE == MAX_LOCAL_COORD as usize + 1 && CHUNK_SIZE.is_power_of_two());

pub(crate) const fn adjacent_chunk(coord: ChunkCoord, dir: Direction) -> ChunkCoord {
    let (dx, dy, dz) = dir.offset();
    ChunkCoord {
        x: coord.x + dx,
        y: coord.y + dy,
        z: coord.z + dz,
    }
}

// A face step changes only one coordinate. When it leaves this chunk,
// wrap that axis into the neighbouring chunk before indexing its arrays.
pub(crate) const fn step_face(mut local: LocalPos, dir: Direction) -> (LocalPos, bool) {
    let (axis, step) = match dir {
        Direction::PosX => (&mut local.x, 1),
        Direction::NegX => (&mut local.x, -1),
        Direction::PosY => (&mut local.y, 1),
        Direction::NegY => (&mut local.y, -1),
        Direction::PosZ => (&mut local.z, 1),
        Direction::NegZ => (&mut local.z, -1),
    };
    let next = axis.wrapping_add_signed(step);
    *axis = next & MAX_LOCAL_COORD;
    (local, next > MAX_LOCAL_COORD)
}

/// Simulation subsystems tracked by [`ActiveChunks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Enum)]
pub enum SimKind {
    /// Heat conduction, radial buoyancy convection, radiation, and phase change.
    Thermal,
    /// Liquid and real-gas radial fluid transport.
    Fluid,
    /// Falling and sliding granular solids.
    Granular,
    /// Oxygen-coupled combustion and ash formation.
    Combustion,
    /// Pairwise interface chemical reactions.
    Chemistry,
    /// Multi-channel logic signals.
    Signal,
    /// Crop and soil moisture ticks.
    Agriculture,
    /// Sapling growth ticks.
    Vegetation,
    /// Creature AI ticks.
    Fauna,
    /// Belts, pipes, and machine logistics.
    Logistics,
    /// Planetary wind and precipitation updates.
    Weather,
}

impl SimKind {
    /// Legacy alias for [`SimKind::Combustion`].
    #[allow(non_upper_case_globals)]
    pub const Burning: Self = Self::Combustion;

    /// Total number of simulation subsystems.
    pub const COUNT: usize = 11;

    /// All simulation subsystems in canonical declaration order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Thermal,
        Self::Fluid,
        Self::Granular,
        Self::Combustion,
        Self::Chemistry,
        Self::Signal,
        Self::Agriculture,
        Self::Vegetation,
        Self::Fauna,
        Self::Logistics,
        Self::Weather,
    ];

    /// Iterates over every simulation subsystem in canonical order.
    pub fn iter() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter()
    }
}

/// Registry of active chunks per simulation subsystem with idle-sleep tracking.
#[derive(Debug, Clone)]
pub struct ActiveChunks {
    sets: EnumMap<SimKind, FxHashSet<ChunkCoord>>,
    // A missing entry on an active chunk means an explicit whole-chunk pass.
    grain_cells: FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    idle_ticks: EnumMap<SimKind, FxHashMap<ChunkCoord, u32>>,
    sleep_after_idle_ticks: u32,
}

impl Default for ActiveChunks {
    fn default() -> Self {
        Self::with_idle_sleep_ticks(DEFAULT_IDLE_SLEEP_TICKS)
    }
}

impl ActiveChunks {
    /// Creates an empty active-chunk registry using [`DEFAULT_IDLE_SLEEP_TICKS`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty active-chunk registry with a custom idle-sleep threshold.
    ///
    /// A value of `0` is clamped to `1` so active chunks always run at least one tick.
    #[must_use]
    pub fn with_idle_sleep_ticks(sleep_after_idle_ticks: u32) -> Self {
        Self {
            sets: EnumMap::default(),
            grain_cells: FxHashMap::default(),
            idle_ticks: EnumMap::default(),
            sleep_after_idle_ticks: sleep_after_idle_ticks.max(1),
        }
    }

    /// Returns the number of consecutive idle ticks before a chunk is put to sleep.
    #[must_use]
    pub const fn idle_sleep_ticks(&self) -> u32 {
        self.sleep_after_idle_ticks
    }

    /// Sets the number of consecutive idle ticks before a chunk is put to sleep.
    pub fn set_idle_sleep_ticks(&mut self, sleep_after_idle_ticks: u32) {
        self.sleep_after_idle_ticks = sleep_after_idle_ticks.max(1);
    }

    /// Marks `coord` active for `kind` and resets its idle tick counter to zero.
    pub fn activate(&mut self, kind: SimKind, coord: ChunkCoord) {
        if kind == SimKind::Granular {
            self.grain_cells.remove(&coord);
        }
        self.sets[kind].insert(coord);
        self.idle_ticks[kind].insert(coord, 0);
    }

    /// Removes `coord` from `kind`'s active set and clears its idle counter.
    pub fn deactivate(&mut self, kind: SimKind, coord: ChunkCoord) {
        if kind == SimKind::Granular {
            self.grain_cells.remove(&coord);
        }
        self.sets[kind].remove(&coord);
        self.idle_ticks[kind].remove(&coord);
    }

    /// Returns `true` if `coord` is currently active in `kind`.
    #[must_use]
    pub fn is_active(&self, kind: SimKind, coord: ChunkCoord) -> bool {
        self.sets[kind].contains(&coord)
    }

    /// Returns the consecutive idle tick count for `(kind, coord)` (`0` if newly woken or inactive).
    #[must_use]
    pub fn idle_ticks(&self, kind: SimKind, coord: ChunkCoord) -> u32 {
        self.idle_ticks[kind].get(&coord).copied().unwrap_or(0)
    }

    /// Activates all 6 face-adjacent neighbour chunks of `coord` in `kind`.
    pub fn activate_neighbors_6(&mut self, kind: SimKind, coord: ChunkCoord) {
        for dir in Direction::all() {
            self.activate(kind, adjacent_chunk(coord, dir));
        }
    }

    /// Activates `coord` and all 6 of its face-adjacent neighbour chunks in `kind`.
    pub fn activate_with_neighbors_6(&mut self, kind: SimKind, coord: ChunkCoord) {
        self.activate(kind, coord);
        self.activate_neighbors_6(kind, coord);
    }

    /// Include a possible source if the changed cell could be its side,
    /// inward neighbour, or diagonal slide destination. No slide in the
    /// radial solver crosses a corner along all three axes at once.
    fn wake_grain_neighbours(&mut self, p: WorldPos) {
        let kind = SimKind::Granular;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if x != 0 && y != 0 && z != 0 {
                        continue;
                    }
                    let (coord, local) = WorldPos {
                        x: p.x + x,
                        y: p.y + y,
                        z: p.z + z,
                    }
                    .to_chunk_and_local();
                    if self.sets[kind].insert(coord) {
                        self.grain_cells.insert(coord, FxHashSet::default());
                    }
                    if let Some(cells) = self.grain_cells.get_mut(&coord) {
                        cells.insert(local);
                    }
                    self.idle_ticks[kind].insert(coord, 0);
                }
            }
        }
    }

    pub(crate) fn grain_cells(&self, coord: ChunkCoord) -> Option<Vec<LocalPos>> {
        let mut cells: Vec<_> = self.grain_cells.get(&coord)?.iter().copied().collect();
        cells.sort_unstable_by_key(|local| local.to_index());
        Some(cells)
    }

    /// Activates the cells sharing a face with `local` and, for slope
    /// relaxation, the possible diagonal sources as well.
    pub fn activate_with_boundary_neighbors(
        &mut self,
        kind: SimKind,
        coord: ChunkCoord,
        local: LocalPos,
    ) {
        if kind == SimKind::Granular {
            self.wake_grain_neighbours(coord.to_world_pos(local));
            return;
        }
        self.activate(kind, coord);
        for dir in Direction::all() {
            if step_face(local, dir).1 {
                self.activate(kind, adjacent_chunk(coord, dir));
            }
        }
    }

    /// Wakes adjacent chunks indicated by a 6-bit face mask matching [`Direction::all()`].
    pub fn wake_boundary_faces(&mut self, kind: SimKind, coord: ChunkCoord, face_mask: u8) {
        for (bit, dir) in Direction::all().into_iter().enumerate() {
            if (face_mask & (1u8 << bit)) != 0 {
                self.activate(kind, adjacent_chunk(coord, dir));
            }
        }
    }

    /// Activates subsystems impacted by modifying a voxel from `prev` to `next`.
    ///
    /// Inspects both previous and new solid/fluid materials' behavioural tags
    /// and wakes boundary neighbours when `world_pos` lies on a chunk face.
    pub fn on_voxel_modified(
        &mut self,
        world_pos: WorldPos,
        prev: Voxel,
        next: Voxel,
        materials: &MaterialRegistry,
    ) {
        let (coord, local) = world_pos.to_chunk_and_local();

        let prev_fluid = prev.fluid_type;
        let next_fluid = next.fluid_type;
        let temp_changed = (prev.temperature_kelvin() - next.temperature_kelvin()).abs() > 0.0;
        let pressure_changed = (prev.pressure_pascal() - next.pressure_pascal()).abs() > 0.0;
        let solid_changed = prev.material != next.material;
        let fluid_changed = prev_fluid != next_fluid || prev.fluid_level != next.fluid_level;

        if !(solid_changed || fluid_changed || temp_changed || pressure_changed) {
            return;
        }

        // Any material, fluid, temperature, or pressure change can drive thermal fluxes.
        self.activate_with_boundary_neighbors(SimKind::Thermal, coord, local);

        // Removing a solid block opens space for neighbouring fluids and granular columns.
        if prev.material != 0 && next.material == 0 {
            self.activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
            self.activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        }

        if fluid_changed || pressure_changed || prev.fluid_level > 0 || next.fluid_level > 0 {
            self.activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
        }

        if solid_changed || fluid_changed {
            self.activate_with_boundary_neighbors(SimKind::Chemistry, coord, local);
        }

        for mat_id in [prev.material, next.material, prev_fluid, next_fluid] {
            if mat_id != 0 {
                self.activate_for_material_tags(coord, local, mat_id, materials);
            }
        }
    }

    /// Activates subsystems implied by a material's behavioural tags.
    pub fn activate_for_material_tags(
        &mut self,
        coord: ChunkCoord,
        local: LocalPos,
        material_id: MaterialId,
        materials: &MaterialRegistry,
    ) {
        let Some(def) = materials.get(material_id) else {
            return;
        };

        if def.granular {
            self.activate_with_boundary_neighbors(SimKind::Granular, coord, local);
        }
        if matches!(
            def.phase_at_293k,
            Phase::Liquid | Phase::Gas | Phase::Plasma
        ) {
            self.activate_with_boundary_neighbors(SimKind::Fluid, coord, local);
        }
        if def.ignition_point.is_some_and(|t| t > 0.0) {
            self.activate_with_boundary_neighbors(SimKind::Combustion, coord, local);
        }
        if def.signal != SignalBehavior::None {
            self.activate_with_boundary_neighbors(SimKind::Signal, coord, local);
        }
        if def.is_soil || def.is_farmland {
            self.activate_with_boundary_neighbors(SimKind::Agriculture, coord, local);
        }
        if def.is_soil {
            self.activate_with_boundary_neighbors(SimKind::Vegetation, coord, local);
        }
    }

    /// Records whether an active chunk changed state on the current tick.
    ///
    /// Resets the idle counter on activity; increments it on inactivity and puts
    /// the chunk to sleep once it reaches [`Self::idle_sleep_ticks`]. Returns
    /// `true` if the chunk remains active, or `false` if it was deactivated.
    pub fn record_chunk_activity(
        &mut self,
        kind: SimKind,
        coord: ChunkCoord,
        changed: bool,
    ) -> bool {
        if !self.sets[kind].contains(&coord) {
            if changed {
                self.activate(kind, coord);
                return true;
            }
            return false;
        }

        if changed {
            self.idle_ticks[kind].insert(coord, 0);
            true
        } else {
            let next_idle = self.idle_ticks[kind].get(&coord).copied().unwrap_or(0) + 1;
            if next_idle >= self.sleep_after_idle_ticks {
                self.deactivate(kind, coord);
                false
            } else {
                self.idle_ticks[kind].insert(coord, next_idle);
                true
            }
        }
    }

    /// Updates idle counters for all active chunks of `kind` after a simulation tick.
    ///
    /// Chunks present in `changed_chunks` have their idle counters reset to `0`;
    /// all other active chunks increment their idle counters and sleep once they
    /// reach [`Self::idle_sleep_ticks`]. Returns the number of chunks put to sleep.
    pub fn record_tick_results(
        &mut self,
        kind: SimKind,
        changed_chunks: &FxHashSet<ChunkCoord>,
    ) -> usize {
        let coords: Vec<ChunkCoord> = self.sets[kind].iter().copied().collect();
        let mut slept = 0usize;
        for coord in coords {
            let changed = changed_chunks.contains(&coord);
            if !self.record_chunk_activity(kind, coord, changed) {
                slept += 1;
            }
        }
        slept
    }

    /// Iterates over active chunks for `kind` (unordered hash iteration).
    pub fn iter(&self, kind: SimKind) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.sets[kind].iter().copied()
    }

    /// Returns the active chunks for `kind` sorted deterministically by sign-biased Morton code.
    #[must_use]
    pub fn sorted_morton(&self, kind: SimKind) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self.sets[kind].iter().copied().collect();
        coords.sort_unstable_by_key(|&coord| chunk_morton_code(coord));
        coords
    }

    /// Partitions active chunks for `kind` into 8 checkerboard parity groups,
    /// each sorted by sign-biased Morton code.
    #[must_use]
    pub fn checkerboard_groups(&self, kind: SimKind) -> [Vec<ChunkCoord>; CHECKERBOARD_COLORS] {
        let mut groups: [Vec<ChunkCoord>; CHECKERBOARD_COLORS] = Default::default();
        for &coord in &self.sets[kind] {
            groups[checkerboard_color(coord)].push(coord);
        }
        for group in &mut groups {
            group.sort_unstable_by_key(|&coord| chunk_morton_code(coord));
        }
        groups
    }

    /// Dispatches `f` across active chunks for `kind` in deterministic 8-colour
    /// checkerboard Morton order using `rayon`.
    pub fn dispatch_checkerboard_par<T, F>(&self, kind: SimKind, f: F) -> Vec<(ChunkCoord, T)>
    where
        T: Send,
        F: Fn(ChunkCoord) -> T + Sync,
    {
        let groups = self.checkerboard_groups(kind);
        let mut results = Vec::with_capacity(self.len(kind));
        for group in &groups {
            if group.is_empty() {
                continue;
            }
            let mut batch: Vec<(ChunkCoord, T)> =
                group.par_iter().map(|&coord| (coord, f(coord))).collect();
            results.append(&mut batch);
        }
        results
    }

    /// Number of currently active chunks in `kind`.
    #[must_use]
    pub fn len(&self, kind: SimKind) -> usize {
        self.sets[kind].len()
    }

    /// Returns `true` if `kind` has no active chunks.
    #[must_use]
    pub fn is_empty(&self, kind: SimKind) -> bool {
        self.sets[kind].is_empty()
    }

    /// Returns the underlying `EnumMap` of active chunk sets.
    #[must_use]
    pub const fn sets(&self) -> &EnumMap<SimKind, FxHashSet<ChunkCoord>> {
        &self.sets
    }
}

/// Computes the lossless 96-bit sign-biased 3D Morton code for `coord`.
///
/// Biases each `i32` component by `0x8000_0000` (`coord ^ i32::MIN`) before
/// bit-interleaving so spatial ordering increases monotonically across
/// negative and positive coordinates.
#[must_use]
pub const fn chunk_morton_code(coord: ChunkCoord) -> u128 {
    let bx = coord.x.cast_unsigned() ^ 0x8000_0000;
    let by = coord.y.cast_unsigned() ^ 0x8000_0000;
    let bz = coord.z.cast_unsigned() ^ 0x8000_0000;
    spread_bits_32_to_96(bx) | (spread_bits_32_to_96(by) << 1) | (spread_bits_32_to_96(bz) << 2)
}

const fn spread_bits_32_to_96(v: u32) -> u128 {
    let mut out = 0u128;
    let mut bit = 0u32;
    while bit < 32 {
        out |= (((v >> bit) & 1) as u128) << (bit * 3);
        bit += 1;
    }
    out
}

/// Computes the 15-bit 3D Morton code for a chunk-local coordinate (`0..32` per axis).
#[must_use]
pub const fn local_morton_code(local: LocalPos) -> u16 {
    spread_bits_5_to_15(local.x)
        | (spread_bits_5_to_15(local.y) << 1)
        | (spread_bits_5_to_15(local.z) << 2)
}

const fn spread_bits_5_to_15(v: u8) -> u16 {
    let x = (v & 0x1F) as u16;
    let mut out = 0u16;
    let mut bit = 0u32;
    while bit < 5 {
        out |= ((x >> bit) & 1) << (bit * 3);
        bit += 1;
    }
    out
}

/// Computes the exact 111-bit sign-biased 3D Morton key for a [`WorldPos`].
///
/// Combines the 96-bit sign-biased [`ChunkCoord`] Morton code with the 15-bit
/// [`LocalPos`] Morton code so spatial ordering increases monotonically across
/// negative and positive world coordinates without precision loss.
#[must_use]
pub fn world_pos_morton_code(pos: WorldPos) -> (u128, u16) {
    let (coord, local) = pos.to_chunk_and_local();
    (chunk_morton_code(coord), local_morton_code(local))
}

/// Returns the 3D checkerboard parity colour in `0..8` for `coord`.
///
/// Adjacent chunks along any cardinal axis always receive distinct colours.
#[must_use]
pub const fn checkerboard_color(coord: ChunkCoord) -> usize {
    let px = (coord.x & 1).cast_unsigned() as usize;
    let py = (coord.y & 1).cast_unsigned() as usize;
    let pz = (coord.z & 1).cast_unsigned() as usize;
    px | (py << 1) | (pz << 2)
}

/// Returns a deduplicated list of `coords` sorted by sign-biased Morton code.
#[must_use]
pub fn sort_chunks_morton(coords: &[ChunkCoord]) -> Vec<ChunkCoord> {
    let mut sorted = coords.to_vec();
    sorted.sort_unstable_by_key(|&coord| chunk_morton_code(coord));
    sorted.dedup();
    sorted
}

/// Partitions `coords` into 8 deduplicated checkerboard parity groups sorted by
/// sign-biased Morton code.
#[must_use]
pub fn checkerboard_groups_from_slice(coords: &[ChunkCoord]) -> [Vec<ChunkCoord>; 8] {
    let mut groups: [Vec<ChunkCoord>; CHECKERBOARD_COLORS] = Default::default();
    for &coord in coords {
        groups[checkerboard_color(coord)].push(coord);
    }
    for group in &mut groups {
        group.sort_unstable_by_key(|&coord| chunk_morton_code(coord));
        group.dedup();
    }
    groups
}

/// Dispatches `f` over `coords` in deterministic 8-colour checkerboard Morton
/// order using `rayon`, preserving exact Morton order within each colour across
/// arbitrary thread counts.
pub fn dispatch_checkerboard_par<T, F>(coords: &[ChunkCoord], f: F) -> Vec<(ChunkCoord, T)>
where
    T: Send,
    F: Fn(ChunkCoord) -> T + Sync,
{
    let groups = checkerboard_groups_from_slice(coords);
    let mut results = Vec::with_capacity(coords.len());
    for group in &groups {
        if group.is_empty() {
            continue;
        }
        let mut batch: Vec<(ChunkCoord, T)> =
            group.par_iter().map(|&coord| (coord, f(coord))).collect();
        results.append(&mut batch);
    }
    results
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use rustc_hash::FxHashSet;

    use super::{
        ActiveChunks, SimKind, checkerboard_color, checkerboard_groups_from_slice,
        chunk_morton_code, dispatch_checkerboard_par,
    };

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    #[test]
    fn activate_and_deactivate_chunks() {
        let mut active = ActiveChunks::new();
        let coord = ChunkCoord { x: 1, y: 2, z: 3 };
        active.activate(SimKind::Thermal, coord);
        assert!(active.is_active(SimKind::Thermal, coord));
        assert_eq!(active.len(SimKind::Thermal), 1);
        active.deactivate(SimKind::Thermal, coord);
        assert!(!active.is_active(SimKind::Thermal, coord));
        assert!(active.is_empty(SimKind::Thermal));
    }

    #[test]
    fn neighbor_activation_marks_six_faces() {
        let mut active = ActiveChunks::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        active.activate_neighbors_6(SimKind::Fluid, coord);
        assert_eq!(active.len(SimKind::Fluid), 6);
        assert!(active.is_active(SimKind::Fluid, ChunkCoord { x: 1, y: 0, z: 0 }));
        assert!(active.is_active(SimKind::Fluid, ChunkCoord { x: -1, y: 0, z: 0 }));
    }

    #[test]
    fn material_tag_activation_and_boundary_neighbour_waking() {
        let materials = test_materials();
        let dirt = materials.id_of("dirt").expect("dirt");
        let wood = materials.id_of("wood").expect("wood");
        let water = materials.id_of("water").expect("water");

        let mut active = ActiveChunks::new();

        // Place granular soil on the +X boundary of chunk (0,0,0) -> wakes (1,0,0).
        let boundary_pos = WorldPos {
            x: cosmos_core::coord::CHUNK_SIZE_I64 - 1,
            y: 4,
            z: 4,
        };
        active.on_voxel_modified(boundary_pos, Voxel::VACUUM, Voxel::solid(dirt), &materials);
        let origin = ChunkCoord { x: 0, y: 0, z: 0 };
        let east = ChunkCoord { x: 1, y: 0, z: 0 };
        let west = ChunkCoord { x: -1, y: 0, z: 0 };

        assert!(active.is_active(SimKind::Thermal, origin));
        assert!(active.is_active(SimKind::Thermal, east));
        assert!(!active.is_active(SimKind::Thermal, west));
        assert!(active.is_active(SimKind::Granular, origin));
        assert!(active.is_active(SimKind::Granular, east));
        assert!(active.is_active(SimKind::Agriculture, origin));
        assert!(active.is_active(SimKind::Vegetation, origin));

        // Flammable wood wakes Combustion.
        active.on_voxel_modified(
            WorldPos { x: 5, y: 5, z: 5 },
            Voxel::VACUUM,
            Voxel::solid(wood),
            &materials,
        );
        assert!(active.is_active(SimKind::Combustion, origin));
        assert!(active.is_active(SimKind::Burning, origin));

        // Liquid water at -Y boundary wakes Fluid on (0,-1,0).
        active.on_voxel_modified(
            WorldPos { x: 5, y: 0, z: 5 },
            Voxel::VACUUM,
            Voxel::VACUUM.with_fluid(water, 255),
            &materials,
        );
        assert!(active.is_active(SimKind::Fluid, origin));
        assert!(active.is_active(SimKind::Fluid, ChunkCoord { x: 0, y: -1, z: 0 }));
    }

    #[test]
    fn idle_chunks_sleep_after_n_ticks_and_reset_on_activity() {
        let mut active = ActiveChunks::with_idle_sleep_ticks(3);
        let a = ChunkCoord { x: 0, y: 0, z: 0 };
        let b = ChunkCoord { x: 1, y: 0, z: 0 };
        active.activate(SimKind::Thermal, a);
        active.activate(SimKind::Thermal, b);

        let mut changed = FxHashSet::default();
        changed.insert(b);

        assert_eq!(active.record_tick_results(SimKind::Thermal, &changed), 0);
        assert_eq!(active.idle_ticks(SimKind::Thermal, a), 1);
        assert_eq!(active.idle_ticks(SimKind::Thermal, b), 0);

        assert_eq!(active.record_tick_results(SimKind::Thermal, &changed), 0);
        assert_eq!(active.idle_ticks(SimKind::Thermal, a), 2);
        assert!(active.is_active(SimKind::Thermal, a));

        // Third idle tick puts `a` to sleep while `b` remains active.
        assert_eq!(active.record_tick_results(SimKind::Thermal, &changed), 1);
        assert!(!active.is_active(SimKind::Thermal, a));
        assert!(active.is_active(SimKind::Thermal, b));

        // Re-activating `a` resets its idle counter.
        active.activate(SimKind::Thermal, a);
        assert!(active.is_active(SimKind::Thermal, a));
        assert_eq!(active.idle_ticks(SimKind::Thermal, a), 0);
    }

    #[test]
    fn morton_code_is_monotonic_across_negative_and_positive_coords() {
        let neg = chunk_morton_code(ChunkCoord { x: -2, y: 0, z: 0 });
        let neg_one = chunk_morton_code(ChunkCoord { x: -1, y: 0, z: 0 });
        let zero = chunk_morton_code(ChunkCoord { x: 0, y: 0, z: 0 });
        let pos_one = chunk_morton_code(ChunkCoord { x: 1, y: 0, z: 0 });
        assert!(neg < neg_one);
        assert!(neg_one < zero);
        assert!(zero < pos_one);
    }

    #[test]
    fn checkerboard_colors_never_place_adjacent_chunks_in_same_group() {
        for x in -2..=2 {
            for y in -2..=2 {
                for z in -2..=2 {
                    let coord = ChunkCoord { x, y, z };
                    let color = checkerboard_color(coord);
                    assert!(color < 8);
                    for dir in Direction::all() {
                        let (dx, dy, dz) = dir.offset();
                        let neighbor = ChunkCoord {
                            x: x + dx,
                            y: y + dy,
                            z: z + dz,
                        };
                        assert_ne!(
                            color,
                            checkerboard_color(neighbor),
                            "adjacent chunks {coord:?} and {neighbor:?} collided in checkerboard color"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn checkerboard_dispatch_order_is_identical_across_thread_counts() {
        let mut coords = Vec::new();
        for x in -2..=2 {
            for y in -1..=2 {
                for z in -2..=1 {
                    coords.push(ChunkCoord { x, y, z });
                }
            }
        }
        // Reverse input to verify sorting independence.
        let reversed: Vec<ChunkCoord> = coords.iter().copied().rev().collect();
        let groups_a = checkerboard_groups_from_slice(&coords);
        let groups_b = checkerboard_groups_from_slice(&reversed);
        assert_eq!(groups_a, groups_b);

        let run_on_pool = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("build rayon pool");
            pool.install(|| dispatch_checkerboard_par(&reversed, chunk_morton_code))
        };

        let out_1 = run_on_pool(1);
        let out_4 = run_on_pool(4);
        let out_16 = run_on_pool(16);
        assert_eq!(out_1, out_4);
        assert_eq!(out_4, out_16);
        assert_eq!(out_1.len(), coords.len());
    }

    #[test]
    fn face_step_matches_world_coordinates_in_all_directions() {
        let coord = ChunkCoord { x: -1, y: 0, z: 1 };
        for index in 0..cosmos_core::coord::CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let pos = coord.to_world_pos(local);
            for dir in Direction::all() {
                let (dx, dy, dz) = dir.offset();
                let expected = WorldPos {
                    x: pos.x + i64::from(dx),
                    y: pos.y + i64::from(dy),
                    z: pos.z + i64::from(dz),
                };
                let (neighbor, crossed) = super::step_face(local, dir);
                let at = if crossed {
                    super::adjacent_chunk(coord, dir)
                } else {
                    coord
                };
                assert_eq!(at.to_world_pos(neighbor), expected);
            }
        }
    }

    #[test]
    fn boundary_neighbor_helper_wakes_only_touched_faces() {
        let mut active = ActiveChunks::new();
        let origin = ChunkCoord { x: 0, y: 0, z: 0 };
        active.activate_with_boundary_neighbors(SimKind::Thermal, origin, LocalPos::new(0, 15, 31));
        assert!(active.is_active(SimKind::Thermal, origin));
        assert!(active.is_active(SimKind::Thermal, ChunkCoord { x: -1, y: 0, z: 0 }));
        assert!(active.is_active(SimKind::Thermal, ChunkCoord { x: 0, y: 0, z: 1 }));
        assert_eq!(active.len(SimKind::Thermal), 3);
    }
}
