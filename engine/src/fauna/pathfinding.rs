//! Two-level voxel-native pathfinding with incremental chunk-face connectivity and 3D JPS.
//!
//! Combines a coarse chunk-face portal connectivity graph with resumable 3D Jump Point Search
//! (JPS) voxel A*, bounded by a strict round-robin `50_000`-expansion/tick global budget
//! (`specs/04b-vegetation-fauna-and-player-body.md`). All vertical/gravity directions are
//! computed radially from the dominant planetary center (`AGENTS.md`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_SIZE_I64, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::LocomotionType;
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_voxel::VoxelWorld;
use rustc_hash::{FxHashMap, FxHashSet};

/// Default per-tick global node expansion cap shared round-robin across all creatures (`specs/04b`).
pub const DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK: usize = 50_000;

/// Hard per-segment fine-level JPS expansion limit preventing pathological searches (`specs/04b`).
pub const MAX_FINE_SEGMENT_EXPANSIONS: usize = 4_096;

/// Round-robin per-slice expansion quantum so no single creature monopolises a tick's budget.
const ROUND_ROBIN_SLICE_QUANTUM: usize = 256;

/// Maximum step-down drop (in metres) a walking creature will pathfind off a ledge.
const WALKING_MAX_DROP_M: i64 = 3;

/// Base integer movement cost for traversing one open/air/fluid voxel (fixed-point ×10).
const COST_CARDINAL_OPEN: u32 = 10;

/// Integer movement cost for burrowing through soft solid material (prefers existing tunnels).
const COST_CARDINAL_BURROW: u32 = 25;

/// Planetary spatial reference used to derive radial local vertical directions and altitudes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetaryFrame {
    /// Center of the dominant gravitational body in shared `i64` world coordinates.
    pub planet_center: WorldPos,
    /// Mean surface radius of the planet in metres (used for `Flying::max_altitude`).
    pub surface_radius_m: f64,
}

impl Default for PlanetaryFrame {
    fn default() -> Self {
        Self {
            planet_center: WorldPos {
                x: 0,
                y: -10_000,
                z: 0,
            },
            surface_radius_m: 10_000.0,
        }
    }
}

impl PlanetaryFrame {
    /// Computes the dominant cardinal radial `up` direction at `pos` relative to `planet_center`.
    #[must_use]
    pub const fn radial_up_direction(&self, pos: WorldPos) -> Direction {
        let dx = pos.x.saturating_sub(self.planet_center.x);
        let dy = pos.y.saturating_sub(self.planet_center.y);
        let dz = pos.z.saturating_sub(self.planet_center.z);
        let ax = dx.unsigned_abs();
        let ay = dy.unsigned_abs();
        let az = dz.unsigned_abs();
        if ax == 0 && ay == 0 && az == 0 {
            return Direction::PosY;
        }
        if ay >= ax && ay >= az {
            if dy >= 0 {
                Direction::PosY
            } else {
                Direction::NegY
            }
        } else if ax >= az {
            if dx >= 0 {
                Direction::PosX
            } else {
                Direction::NegX
            }
        } else if dz >= 0 {
            Direction::PosZ
        } else {
            Direction::NegZ
        }
    }

    /// Computes radial altitude above `surface_radius_m` in metres.
    #[must_use]
    pub fn radial_altitude_m(&self, pos: WorldPos) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let dx = (pos.x - self.planet_center.x) as f64;
        #[allow(clippy::cast_precision_loss)]
        let dy = (pos.y - self.planet_center.y) as f64;
        #[allow(clippy::cast_precision_loss)]
        let dz = (pos.z - self.planet_center.z) as f64;
        dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt() - self.surface_radius_m
    }
}

/// Hashable key characterizing a locomotion mode's voxel traversability class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocomotionProfileKey {
    /// Walking with quantized jump height and swim capability.
    Walking {
        /// Maximum step-up height in metres.
        jump_height: u8,
        /// Whether fluid voxels are traversable.
        can_swim: bool,
    },
    /// Flying with quantized altitude ceiling in decimetres.
    Flying {
        /// Ceiling in decimetres (`max_altitude * 10`).
        max_altitude_dm: u32,
    },
    /// Burrowing with quantized hardness threshold (`max_hardness * 1000`).
    Burrowing {
        /// Hardness threshold in milli-units.
        max_hardness_milli: u32,
    },
    /// Climbing with quantized max angle (`max_angle * 1000`).
    Climbing {
        /// Max angle in milliradians.
        max_angle_mrad: u32,
    },
    /// Aquatic with surface traversal flag.
    Aquatic {
        /// Whether air directly above fluid is traversable.
        surface_ok: bool,
    },
}

impl From<LocomotionType> for LocomotionProfileKey {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn from(value: LocomotionType) -> Self {
        match value {
            LocomotionType::Walking {
                jump_height,
                can_swim,
            } => Self::Walking {
                jump_height,
                can_swim,
            },
            LocomotionType::Flying { max_altitude } => Self::Flying {
                max_altitude_dm: (max_altitude.max(0.0) * 10.0).round() as u32,
            },
            LocomotionType::Burrowing { max_hardness } => Self::Burrowing {
                max_hardness_milli: (max_hardness.max(0.0) * 1000.0).round() as u32,
            },
            LocomotionType::Climbing { max_angle } => Self::Climbing {
                max_angle_mrad: (max_angle.max(0.0) * 1000.0).round() as u32,
            },
            LocomotionType::Aquatic { surface_ok } => Self::Aquatic { surface_ok },
        }
    }
}

/// Per-chunk 6-face portal connectivity summary for coarse chunk-graph A*.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkFaceSummary {
    /// Whether each of the 6 chunk faces (`±X, ±Y, ±Z`) contains at least one traversable voxel.
    pub face_traversable: [bool; 6],
    /// Representative traversable local portal voxel on each face (if traversable).
    pub face_portal: [Option<LocalPos>; 6],
    /// 6-bit reachability mask per face: bit `j` is set iff face `i` connects internally to face `j`.
    pub face_connected: [u8; 6],
    /// Monotonic revision bumped whenever this chunk's connectivity is incrementally refreshed.
    pub revision: u64,
}

impl ChunkFaceSummary {
    /// Returns `true` if `from_face` can reach `to_face` inside this chunk.
    #[must_use]
    pub const fn connects(&self, from_face: Direction, to_face: Direction) -> bool {
        let from_idx = direction_index(from_face);
        let to_idx = direction_index(to_face);
        (self.face_connected[from_idx] & (1_u8 << to_idx)) != 0
    }
}

/// Incremental chunk-face portal connectivity cache shared across all creatures.
#[derive(Debug, Default)]
pub struct ChunkConnectivityGraph {
    summaries: FxHashMap<(ChunkCoord, LocomotionProfileKey), ChunkFaceSummary>,
    dirty_faces: FxHashMap<ChunkCoord, u8>,
    recompute_count: u64,
}

impl ChunkConnectivityGraph {
    /// Creates an empty chunk connectivity graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns total incremental chunk summary computations performed (useful for diagnostics).
    #[must_use]
    pub const fn recompute_count(&self) -> u64 {
        self.recompute_count
    }

    /// Marks the chunk containing `pos` (and any neighboring chunk if `pos` lies on a boundary
    /// face `0` or `31`) dirty for incremental face-pair recomputation.
    pub fn mark_voxel_dirty(&mut self, pos: WorldPos) {
        let (chunk, local) = pos.to_chunk_and_local();
        let mut mask = 0b0011_1111_u8;
        // Always mark all faces of the modified chunk as potentially affected internally,
        // and mark only the abutting face of adjacent chunks when touching a border.
        *self.dirty_faces.entry(chunk).or_insert(0) |= mask;

        let max_edge = u8::try_from(CHUNK_SIZE - 1).unwrap_or(31);
        mask = 0;
        if local.x == 0 {
            let neighbor = ChunkCoord {
                x: chunk.x - 1,
                y: chunk.y,
                z: chunk.z,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::PosX);
        } else if local.x == max_edge {
            let neighbor = ChunkCoord {
                x: chunk.x + 1,
                y: chunk.y,
                z: chunk.z,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::NegX);
        }
        if local.y == 0 {
            let neighbor = ChunkCoord {
                x: chunk.x,
                y: chunk.y - 1,
                z: chunk.z,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::PosY);
        } else if local.y == max_edge {
            let neighbor = ChunkCoord {
                x: chunk.x,
                y: chunk.y + 1,
                z: chunk.z,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::NegY);
        }
        if local.z == 0 {
            let neighbor = ChunkCoord {
                x: chunk.x,
                y: chunk.y,
                z: chunk.z - 1,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::PosZ);
        } else if local.z == max_edge {
            let neighbor = ChunkCoord {
                x: chunk.x,
                y: chunk.y,
                z: chunk.z + 1,
            };
            *self.dirty_faces.entry(neighbor).or_insert(0) |=
                1_u8 << direction_index(Direction::NegZ);
        }
        let _ = mask;
    }

    /// Retrieves (or incrementally recomputes) the [`ChunkFaceSummary`] for `chunk` and `locomotion`.
    pub fn get_or_compute(
        &mut self,
        chunk: ChunkCoord,
        locomotion: LocomotionType,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
    ) -> &ChunkFaceSummary {
        let key = (chunk, LocomotionProfileKey::from(locomotion));
        let dirty_mask = self.dirty_faces.get(&chunk).copied().unwrap_or(0);
        let needs_build = !self.summaries.contains_key(&key) || dirty_mask != 0;

        if needs_build {
            let prev_rev = self.summaries.get(&key).map_or(0, |s| s.revision);
            let updated = if let (Some(existing), true) = (
                self.summaries.get(&key).cloned(),
                dirty_mask != 0 && dirty_mask != 0b0011_1111,
            ) {
                recompute_dirty_faces(
                    chunk, locomotion, world, materials, frame, existing, dirty_mask,
                )
            } else {
                compute_chunk_face_summary(chunk, locomotion, world, materials, frame, prev_rev + 1)
            };
            self.recompute_count = self.recompute_count.saturating_add(1);
            self.summaries.insert(key, updated);
            self.dirty_faces.remove(&chunk);
        }

        &self.summaries[&key]
    }

    /// Coarse A* over the chunk-face portal connectivity graph from `start` to `goal`.
    ///
    /// Returns an ordered sequence of [`ChunkCoord`] forming the coarse corridor.
    #[allow(clippy::too_many_arguments)]
    pub fn find_coarse_chunk_path(
        &mut self,
        start: WorldPos,
        goal: WorldPos,
        locomotion: LocomotionType,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
        max_chunk_expansions: usize,
    ) -> Option<Vec<ChunkCoord>> {
        let (start_chunk, _) = start.to_chunk_and_local();
        let (goal_chunk, _) = goal.to_chunk_and_local();
        if start_chunk == goal_chunk {
            return Some(vec![start_chunk]);
        }

        // State is (chunk, entry_face_index_or_6_for_start).
        let mut open = BinaryHeap::<CoarseNode>::new();
        let mut g_score: FxHashMap<(ChunkCoord, u8), u32> = FxHashMap::default();
        let mut came_from: FxHashMap<(ChunkCoord, u8), (ChunkCoord, u8)> = FxHashMap::default();
        let mut closed: FxHashSet<(ChunkCoord, u8)> = FxHashSet::default();

        let start_state = (start_chunk, 6_u8);
        g_score.insert(start_state, 0);
        open.push(CoarseNode {
            f_score: chunk_heuristic(start_chunk, goal_chunk),
            g_score: 0,
            state: start_state,
        });

        let mut expansions = 0_usize;
        while let Some(current) = open.pop() {
            if !closed.insert(current.state) {
                continue;
            }
            let (chunk, entry_face) = current.state;
            if chunk == goal_chunk {
                let mut rev = vec![chunk];
                let mut cursor = current.state;
                while let Some(&prev) = came_from.get(&cursor) {
                    if rev.last() != Some(&prev.0) {
                        rev.push(prev.0);
                    }
                    cursor = prev;
                }
                rev.reverse();
                return Some(rev);
            }

            expansions += 1;
            if expansions > max_chunk_expansions {
                return None;
            }

            let summary = self
                .get_or_compute(chunk, locomotion, world, materials, frame)
                .clone();

            for exit_dir in Direction::all() {
                let exit_idx = direction_index(exit_dir);
                if !summary.face_traversable[exit_idx] {
                    continue;
                }
                if entry_face < 6
                    && (summary.face_connected[usize::from(entry_face)] & (1_u8 << exit_idx)) == 0
                {
                    continue;
                }
                let (dx, dy, dz) = exit_dir.offset();
                let next_chunk = ChunkCoord {
                    x: chunk.x + dx,
                    y: chunk.y + dy,
                    z: chunk.z + dz,
                };
                // Only expand into loaded chunks or chunks along the bounding box between start & goal.
                if world.get_chunk(next_chunk).is_none()
                    && !chunk_within_search_margin(next_chunk, start_chunk, goal_chunk, 2)
                {
                    continue;
                }
                let next_entry = direction_index(opposite_direction(exit_dir));
                let next_summary =
                    self.get_or_compute(next_chunk, locomotion, world, materials, frame);
                if !next_summary.face_traversable[next_entry] {
                    continue;
                }

                let next_state = (next_chunk, u8::try_from(next_entry).unwrap_or(0));
                let tentative_g = current.g_score.saturating_add(10);
                if tentative_g < g_score.get(&next_state).copied().unwrap_or(u32::MAX) {
                    g_score.insert(next_state, tentative_g);
                    came_from.insert(next_state, current.state);
                    let f = tentative_g.saturating_add(chunk_heuristic(next_chunk, goal_chunk));
                    open.push(CoarseNode {
                        f_score: f,
                        g_score: tentative_g,
                        state: next_state,
                    });
                }
            }
        }

        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoarseNode {
    f_score: u32,
    g_score: u32,
    state: (ChunkCoord, u8),
}

impl Ord for CoarseNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .cmp(&self.f_score)
            .then_with(|| other.g_score.cmp(&self.g_score))
            .then_with(|| chunk_cmp_key(other.state.0).cmp(&chunk_cmp_key(self.state.0)))
            .then_with(|| other.state.1.cmp(&self.state.1))
    }
}

impl PartialOrd for CoarseNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const fn chunk_cmp_key(c: ChunkCoord) -> (i32, i32, i32) {
    (c.x, c.y, c.z)
}

fn chunk_heuristic(a: ChunkCoord, b: ChunkCoord) -> u32 {
    let dx = f64::from(a.x - b.x);
    let dy = f64::from(a.y - b.y);
    let dz = f64::from(a.z - b.z);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt() * 10.0).round() as u32;
    out
}

fn chunk_within_search_margin(
    c: ChunkCoord,
    start: ChunkCoord,
    goal: ChunkCoord,
    margin: i32,
) -> bool {
    let min_x = start.x.min(goal.x).saturating_sub(margin);
    let max_x = start.x.max(goal.x).saturating_add(margin);
    let min_y = start.y.min(goal.y).saturating_sub(margin);
    let max_y = start.y.max(goal.y).saturating_add(margin);
    let min_z = start.z.min(goal.z).saturating_sub(margin);
    let max_z = start.z.max(goal.z).saturating_add(margin);
    c.x >= min_x && c.x <= max_x && c.y >= min_y && c.y <= max_y && c.z >= min_z && c.z <= max_z
}

fn compute_chunk_face_summary(
    chunk_coord: ChunkCoord,
    locomotion: LocomotionType,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    frame: &PlanetaryFrame,
    revision: u64,
) -> ChunkFaceSummary {
    // Fast path for completely uniform chunks.
    if let Some(chunk_data) = world.get_chunk(chunk_coord) {
        if chunk_data.is_uniform() {
            let mat = chunk_data.material[0];
            let is_gas_or_vacuum = mat == 0
                || materials
                    .get(mat)
                    .is_some_and(|m| m.phase_at_293k == Phase::Gas);
            if is_gas_or_vacuum {
                if matches!(
                    locomotion,
                    LocomotionType::Flying { .. } | LocomotionType::Burrowing { .. }
                ) {
                    let center = LocalPos::new(16, 16, 16);
                    let portals = [
                        Some(LocalPos::new(31, 16, 16)),
                        Some(LocalPos::new(0, 16, 16)),
                        Some(LocalPos::new(16, 31, 16)),
                        Some(LocalPos::new(16, 0, 16)),
                        Some(LocalPos::new(16, 16, 31)),
                        Some(LocalPos::new(16, 16, 0)),
                    ];
                    let _ = center;
                    return ChunkFaceSummary {
                        face_traversable: [true; 6],
                        face_portal: portals,
                        face_connected: [0b0011_1111; 6],
                        revision,
                    };
                }
            } else if let Some(mdef) = materials.get(mat)
                && mdef.phase_at_293k == Phase::Solid
            {
                if let LocomotionType::Burrowing { max_hardness } = locomotion
                    && mdef.hardness <= max_hardness
                {
                    return ChunkFaceSummary {
                        face_traversable: [true; 6],
                        face_portal: [
                            Some(LocalPos::new(31, 16, 16)),
                            Some(LocalPos::new(0, 16, 16)),
                            Some(LocalPos::new(16, 31, 16)),
                            Some(LocalPos::new(16, 0, 16)),
                            Some(LocalPos::new(16, 16, 31)),
                            Some(LocalPos::new(16, 16, 0)),
                        ],
                        face_connected: [0b0011_1111; 6],
                        revision,
                    };
                }
                return ChunkFaceSummary {
                    face_traversable: [false; 6],
                    face_portal: [None; 6],
                    face_connected: [0; 6],
                    revision,
                };
            }
        }
    } else if matches!(locomotion, LocomotionType::Flying { .. }) {
        return ChunkFaceSummary {
            face_traversable: [true; 6],
            face_portal: [
                Some(LocalPos::new(31, 16, 16)),
                Some(LocalPos::new(0, 16, 16)),
                Some(LocalPos::new(16, 31, 16)),
                Some(LocalPos::new(16, 0, 16)),
                Some(LocalPos::new(16, 16, 31)),
                Some(LocalPos::new(16, 16, 0)),
            ],
            face_connected: [0b0011_1111; 6],
            revision,
        };
    }

    recompute_dirty_faces(
        chunk_coord,
        locomotion,
        world,
        materials,
        frame,
        ChunkFaceSummary {
            face_traversable: [false; 6],
            face_portal: [None; 6],
            face_connected: [0; 6],
            revision: revision.saturating_sub(1),
        },
        0b0011_1111,
    )
}

fn recompute_dirty_faces(
    chunk_coord: ChunkCoord,
    locomotion: LocomotionType,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    frame: &PlanetaryFrame,
    mut summary: ChunkFaceSummary,
    dirty_mask: u8,
) -> ChunkFaceSummary {
    // Sample traversable boundary portals on each dirty face (stride-2 grid + exact border
    // scan for sparse surfaces) and flood-fill inside the chunk to determine exact face pairs.
    let mut face_seeds: [Vec<LocalPos>; 6] = std::array::from_fn(|_| Vec::new());

    for dir in Direction::all() {
        let idx = direction_index(dir);
        if (dirty_mask & (1_u8 << idx)) == 0 {
            continue;
        }
        summary.face_traversable[idx] = false;
        summary.face_portal[idx] = None;
        summary.face_connected[idx] = 0;

        for_each_face_local(dir, |local| {
            let wp = chunk_coord.to_world_pos(local);
            if is_voxel_traversable(world, materials, wp, locomotion, frame) {
                if summary.face_portal[idx].is_none() {
                    summary.face_portal[idx] = Some(local);
                }
                summary.face_traversable[idx] = true;
                if face_seeds[idx].len() < 16 {
                    face_seeds[idx].push(local);
                }
            }
        });
    }

    // For each dirty traversable face, run a bounded internal BFS inside the chunk to find
    // all reachable faces.
    for dir in Direction::all() {
        let idx = direction_index(dir);
        if (dirty_mask & (1_u8 << idx)) == 0 || !summary.face_traversable[idx] {
            continue;
        }
        let reachable = bfs_reachable_faces_in_chunk(
            chunk_coord,
            &face_seeds[idx],
            locomotion,
            world,
            materials,
            frame,
        );
        summary.face_connected[idx] = reachable | (1_u8 << idx);
        // Maintain symmetry with non-dirty faces.
        for other in 0..6 {
            if (summary.face_connected[idx] & (1_u8 << other)) != 0 {
                summary.face_connected[other] |= 1_u8 << idx;
            } else if (dirty_mask & (1_u8 << other)) == 0 {
                summary.face_connected[other] &= !(1_u8 << idx);
            }
        }
    }

    summary.revision = summary.revision.saturating_add(1);
    summary
}

fn for_each_face_local(dir: Direction, mut f: impl FnMut(LocalPos)) {
    let max = u8::try_from(CHUNK_SIZE - 1).unwrap_or(31);
    let coords = 0..=max;
    match dir {
        Direction::PosX => {
            for z in coords.clone() {
                for y in coords.clone() {
                    f(LocalPos::new(max, y, z));
                }
            }
        }
        Direction::NegX => {
            for z in coords.clone() {
                for y in coords.clone() {
                    f(LocalPos::new(0, y, z));
                }
            }
        }
        Direction::PosY => {
            for z in coords.clone() {
                for x in coords.clone() {
                    f(LocalPos::new(x, max, z));
                }
            }
        }
        Direction::NegY => {
            for z in coords.clone() {
                for x in coords.clone() {
                    f(LocalPos::new(x, 0, z));
                }
            }
        }
        Direction::PosZ => {
            for y in coords.clone() {
                for x in coords.clone() {
                    f(LocalPos::new(x, y, max));
                }
            }
        }
        Direction::NegZ => {
            for y in coords.clone() {
                for x in coords.clone() {
                    f(LocalPos::new(x, y, 0));
                }
            }
        }
    }
}

fn bfs_reachable_faces_in_chunk(
    chunk_coord: ChunkCoord,
    seeds: &[LocalPos],
    locomotion: LocomotionType,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    frame: &PlanetaryFrame,
) -> u8 {
    let mut visited = vec![false; CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE];
    let mut queue = VecDeque::new();
    let mut reached_faces = 0_u8;
    let max = u8::try_from(CHUNK_SIZE - 1).unwrap_or(31);

    for &seed in seeds {
        let idx = seed.to_index();
        if !visited[idx] {
            visited[idx] = true;
            queue.push_back(seed);
        }
    }

    let mut steps = 0_usize;
    while let Some(local) = queue.pop_front() {
        if local.x == max {
            reached_faces |= 1_u8 << direction_index(Direction::PosX);
        }
        if local.x == 0 {
            reached_faces |= 1_u8 << direction_index(Direction::NegX);
        }
        if local.y == max {
            reached_faces |= 1_u8 << direction_index(Direction::PosY);
        }
        if local.y == 0 {
            reached_faces |= 1_u8 << direction_index(Direction::NegY);
        }
        if local.z == max {
            reached_faces |= 1_u8 << direction_index(Direction::PosZ);
        }
        if local.z == 0 {
            reached_faces |= 1_u8 << direction_index(Direction::NegZ);
        }
        if reached_faces == 0b0011_1111 {
            break;
        }
        steps += 1;
        if steps > 8_192 {
            break;
        }

        let wp = chunk_coord.to_world_pos(local);
        for (next_wp, _cost) in locomotion_neighbors(world, materials, wp, locomotion, frame) {
            let (next_chunk, next_local) = next_wp.to_chunk_and_local();
            if next_chunk != chunk_coord {
                continue;
            }
            let nidx = next_local.to_index();
            if !visited[nidx] {
                visited[nidx] = true;
                queue.push_back(next_local);
            }
        }
    }

    reached_faces
}

/// Checks whether a voxel is solid under `MaterialRegistry`.
#[must_use]
pub fn is_solid_voxel(world: &VoxelWorld, materials: &MaterialRegistry, pos: WorldPos) -> bool {
    let v = world.get_voxel(pos);
    v.material != 0
        && materials
            .get(v.material)
            .is_some_and(|m| m.phase_at_293k == Phase::Solid)
}

/// Checks whether a voxel contains liquid fluid.
#[must_use]
pub fn is_fluid_voxel(world: &VoxelWorld, materials: &MaterialRegistry, pos: WorldPos) -> bool {
    let v = world.get_voxel(pos);
    v.fluid_level > 0
        || (v.material != 0
            && materials
                .get(v.material)
                .is_some_and(|m| m.phase_at_293k == Phase::Liquid))
}

/// Checks whether a voxel is open air/gas (neither solid nor liquid).
#[must_use]
pub fn is_air_voxel(world: &VoxelWorld, materials: &MaterialRegistry, pos: WorldPos) -> bool {
    !is_solid_voxel(world, materials, pos) && !is_fluid_voxel(world, materials, pos)
}

/// Evaluates whether a creature using `locomotion` may occupy `pos`.
#[must_use]
pub fn is_voxel_traversable(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
    locomotion: LocomotionType,
    frame: &PlanetaryFrame,
) -> bool {
    let up = frame.radial_up_direction(pos);
    let down_pos = step_world_pos(pos, opposite_direction(up));

    match locomotion {
        LocomotionType::Walking { can_swim, .. } => {
            if is_air_voxel(world, materials, pos) {
                is_solid_voxel(world, materials, down_pos)
                    || (can_swim && is_fluid_voxel(world, materials, down_pos))
            } else {
                can_swim && is_fluid_voxel(world, materials, pos)
            }
        }
        LocomotionType::Flying { max_altitude } => {
            if !is_air_voxel(world, materials, pos) {
                return false;
            }
            if max_altitude > 0.0 {
                frame.radial_altitude_m(pos) <= f64::from(max_altitude)
            } else {
                true
            }
        }
        LocomotionType::Burrowing { max_hardness } => {
            let v = world.get_voxel(pos);
            if v.material == 0 || is_air_voxel(world, materials, pos) {
                return true;
            }
            materials
                .get(v.material)
                .is_some_and(|m| m.phase_at_293k == Phase::Solid && m.hardness <= max_hardness)
        }
        LocomotionType::Climbing { max_angle } => {
            if !is_air_voxel(world, materials, pos) {
                return false;
            }
            if is_solid_voxel(world, materials, down_pos) {
                return true;
            }
            if max_angle <= 0.0 {
                return false;
            }
            Direction::all()
                .into_iter()
                .any(|dir| is_solid_voxel(world, materials, step_world_pos(pos, dir)))
        }
        LocomotionType::Aquatic { surface_ok } => {
            is_fluid_voxel(world, materials, pos)
                || (surface_ok
                    && is_air_voxel(world, materials, pos)
                    && is_fluid_voxel(world, materials, down_pos))
        }
    }
}

/// Computes single-step traversable neighbors and integer traversal costs for `locomotion`.
#[must_use]
pub fn locomotion_neighbors(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
    locomotion: LocomotionType,
    frame: &PlanetaryFrame,
) -> Vec<(WorldPos, u32)> {
    let mut out = Vec::with_capacity(12);
    let up = frame.radial_up_direction(pos);
    let down = opposite_direction(up);

    match locomotion {
        LocomotionType::Walking {
            jump_height,
            can_swim,
        } => {
            let max_step_up = i64::from(jump_height.max(1));
            for dir in tangent_directions(up) {
                let horiz = step_world_pos(pos, dir);
                // Flat walk
                if is_voxel_traversable(world, materials, horiz, locomotion, frame) {
                    out.push((horiz, COST_CARDINAL_OPEN));
                    continue;
                }
                // Step-up ledge (1..=jump_height)
                let mut stepped = false;
                for h in 1..=max_step_up {
                    let head_clear = offset_along(pos, up, h);
                    let dest = offset_along(horiz, up, h);
                    let head_passable = is_air_voxel(world, materials, head_clear)
                        || (can_swim && is_fluid_voxel(world, materials, head_clear));
                    if !head_passable {
                        break;
                    }
                    if is_voxel_traversable(world, materials, dest, locomotion, frame) {
                        let extra = u32::try_from(h).unwrap_or(1) * 4;
                        out.push((dest, COST_CARDINAL_OPEN + extra));
                        stepped = true;
                        break;
                    }
                }
                if stepped {
                    continue;
                }
                // Step/drop down onto lower solid/fluid surface
                if is_air_voxel(world, materials, horiz)
                    || (can_swim && is_fluid_voxel(world, materials, horiz))
                {
                    for d in 1..=WALKING_MAX_DROP_M {
                        let dest = offset_along(horiz, down, d);
                        if is_voxel_traversable(world, materials, dest, locomotion, frame) {
                            let extra = u32::try_from(d).unwrap_or(1) * 3;
                            out.push((dest, COST_CARDINAL_OPEN + extra));
                            break;
                        }
                        if is_solid_voxel(world, materials, dest) {
                            break;
                        }
                    }
                }
            }
            if can_swim && is_fluid_voxel(world, materials, pos) {
                for dir in [up, down] {
                    let next = step_world_pos(pos, dir);
                    if is_voxel_traversable(world, materials, next, locomotion, frame) {
                        out.push((next, COST_CARDINAL_OPEN));
                    }
                }
            }
        }
        LocomotionType::Flying { .. }
        | LocomotionType::Climbing { .. }
        | LocomotionType::Aquatic { .. } => {
            for dir in Direction::all() {
                let next = step_world_pos(pos, dir);
                if is_voxel_traversable(world, materials, next, locomotion, frame) {
                    out.push((next, COST_CARDINAL_OPEN));
                }
            }
        }
        LocomotionType::Burrowing { .. } => {
            for dir in Direction::all() {
                let next = step_world_pos(pos, dir);
                if is_voxel_traversable(world, materials, next, locomotion, frame) {
                    let cost = if is_solid_voxel(world, materials, next) {
                        COST_CARDINAL_BURROW
                    } else {
                        COST_CARDINAL_OPEN
                    };
                    out.push((next, cost));
                }
            }
        }
    }

    out
}

/// Outcome of advancing a resumable [`FineJpsSearch`] by a bounded expansion slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchOutcome {
    /// Search still has open frontier nodes and will resume next tick.
    InProgress,
    /// Complete voxel-by-voxel path found from start to goal.
    Found(Vec<WorldPos>),
    /// Fine-level expansion cap reached without reaching goal.
    Exhausted,
    /// Open set emptied; no traversable path exists.
    Unreachable,
}

/// Step result returned by [`FineJpsSearch::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchStepResult {
    /// Number of node expansions consumed during this call.
    pub expansions_used: usize,
    /// Updated search status.
    pub outcome: SearchOutcome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpenJpsNode {
    f_score: u32,
    g_score: u32,
    pos: WorldPos,
}

impl Ord for OpenJpsNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .cmp(&self.f_score)
            .then_with(|| other.g_score.cmp(&self.g_score))
            .then_with(|| world_cmp_key(other.pos).cmp(&world_cmp_key(self.pos)))
    }
}

impl PartialOrd for OpenJpsNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const fn world_cmp_key(p: WorldPos) -> (i64, i64, i64) {
    (p.x, p.y, p.z)
}

/// Resumable fine-level 3D Jump Point Search (JPS) voxel A* search state.
#[derive(Debug, Clone)]
pub struct FineJpsSearch {
    start: WorldPos,
    goal: WorldPos,
    locomotion: LocomotionType,
    corridor_chunks: FxHashSet<ChunkCoord>,
    open: BinaryHeap<OpenJpsNode>,
    g_score: FxHashMap<WorldPos, u32>,
    came_from: FxHashMap<WorldPos, WorldPos>,
    closed: FxHashSet<WorldPos>,
    expansions_used: usize,
    max_expansions: usize,
    jps_jumps_skipped: usize,
}

impl FineJpsSearch {
    /// Creates a new resumable 3D JPS search constrained to `coarse_corridor` (with a 1-chunk
    /// local maneuvering margin around each corridor chunk) and bounded by `max_expansions`.
    #[must_use]
    pub fn new(
        start: WorldPos,
        goal: WorldPos,
        locomotion: LocomotionType,
        coarse_corridor: &[ChunkCoord],
        max_expansions: usize,
    ) -> Self {
        let mut corridor_chunks = FxHashSet::default();
        for &c in coarse_corridor {
            corridor_chunks.insert(c);
            for dir in Direction::all() {
                let (dx, dy, dz) = dir.offset();
                corridor_chunks.insert(ChunkCoord {
                    x: c.x + dx,
                    y: c.y + dy,
                    z: c.z + dz,
                });
            }
        }
        corridor_chunks.insert(start.to_chunk_and_local().0);
        corridor_chunks.insert(goal.to_chunk_and_local().0);

        let mut open = BinaryHeap::new();
        let mut g_score = FxHashMap::default();
        g_score.insert(start, 0);
        open.push(OpenJpsNode {
            f_score: voxel_heuristic(start, goal),
            g_score: 0,
            pos: start,
        });

        Self {
            start,
            goal,
            locomotion,
            corridor_chunks,
            open,
            g_score,
            came_from: FxHashMap::default(),
            closed: FxHashSet::default(),
            expansions_used: 0,
            max_expansions: max_expansions.max(1),
            jps_jumps_skipped: 0,
        }
    }

    /// Total node expansions consumed so far across all ticks.
    #[must_use]
    pub const fn expansions_used(&self) -> usize {
        self.expansions_used
    }

    /// Total interior uniform voxels skipped via Jump Point Search jumps.
    #[must_use]
    pub const fn jps_jumps_skipped(&self) -> usize {
        self.jps_jumps_skipped
    }

    /// Goal voxel of this search.
    #[must_use]
    pub const fn goal(&self) -> WorldPos {
        self.goal
    }

    /// Corridor chunks touched by this search (for chunk-level invalidation).
    #[must_use]
    pub const fn corridor_chunks(&self) -> &FxHashSet<ChunkCoord> {
        &self.corridor_chunks
    }

    /// Advances the search by up to `budget` node expansions.
    pub fn step(
        &mut self,
        budget: usize,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
    ) -> SearchStepResult {
        if self.start == self.goal {
            return SearchStepResult {
                expansions_used: 0,
                outcome: SearchOutcome::Found(vec![self.start]),
            };
        }
        if budget == 0 {
            return SearchStepResult {
                expansions_used: 0,
                outcome: SearchOutcome::InProgress,
            };
        }

        let mut slice_used = 0_usize;
        while slice_used < budget {
            if self.expansions_used >= self.max_expansions {
                return SearchStepResult {
                    expansions_used: slice_used,
                    outcome: SearchOutcome::Exhausted,
                };
            }
            let Some(current) = self.open.pop() else {
                return SearchStepResult {
                    expansions_used: slice_used,
                    outcome: SearchOutcome::Unreachable,
                };
            };
            if !self.closed.insert(current.pos) {
                continue;
            }
            slice_used += 1;
            self.expansions_used += 1;

            if current.pos == self.goal {
                let path = self.reconstruct_full_path();
                return SearchStepResult {
                    expansions_used: slice_used,
                    outcome: SearchOutcome::Found(path),
                };
            }

            let successors = self.jps_successors(current.pos, world, materials, frame);
            for (next_pos, step_cost) in successors {
                if self.closed.contains(&next_pos) {
                    continue;
                }
                let tentative_g = current.g_score.saturating_add(step_cost);
                if tentative_g < self.g_score.get(&next_pos).copied().unwrap_or(u32::MAX) {
                    self.g_score.insert(next_pos, tentative_g);
                    self.came_from.insert(next_pos, current.pos);
                    let f = tentative_g.saturating_add(voxel_heuristic(next_pos, self.goal));
                    self.open.push(OpenJpsNode {
                        f_score: f,
                        g_score: tentative_g,
                        pos: next_pos,
                    });
                }
            }
        }

        SearchStepResult {
            expansions_used: slice_used,
            outcome: if self.open.is_empty() {
                SearchOutcome::Unreachable
            } else {
                SearchOutcome::InProgress
            },
        }
    }

    fn jps_successors(
        &mut self,
        pos: WorldPos,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
    ) -> Vec<(WorldPos, u32)> {
        let mut successors = Vec::with_capacity(12);
        let direct_neighbors = locomotion_neighbors(world, materials, pos, self.locomotion, frame);

        for (neighbor, base_cost) in direct_neighbors {
            if !self
                .corridor_chunks
                .contains(&neighbor.to_chunk_and_local().0)
            {
                continue;
            }
            if neighbor == self.goal {
                successors.push((neighbor, base_cost));
                continue;
            }

            // Identify pure cardinal motion suitable for JPS straight-line jumping.
            if let Some(dir) = cardinal_direction_between(pos, neighbor) {
                let (jump_target, total_cost, skipped) =
                    self.jump_cardinal(pos, dir, base_cost, world, materials, frame);
                self.jps_jumps_skipped = self.jps_jumps_skipped.saturating_add(skipped);
                successors.push((jump_target, total_cost));
            } else {
                // Elevation step-up / step-down transition: keep exact voxel node.
                successors.push((neighbor, base_cost));
            }
        }

        successors
    }

    /// Slides straight along cardinal direction `dir` across uniform traversable voxels until
    /// encountering the goal, a forced neighbor (wall corner / elevation change / cost transition),
    /// a chunk boundary, or the maximum jump stride.
    fn jump_cardinal(
        &self,
        origin: WorldPos,
        dir: Direction,
        first_step_cost: u32,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
    ) -> (WorldPos, u32, usize) {
        let mut cur = step_world_pos(origin, dir);
        let mut acc_cost = first_step_cost;
        let mut skipped = 0_usize;
        let start_chunk = cur.to_chunk_and_local().0;
        let max_jump = CHUNK_SIZE.saturating_sub(1);

        for _ in 0..max_jump {
            if cur == self.goal {
                return (cur, acc_cost, skipped);
            }
            // Stop at goal axis alignment so orthogonal turns toward the goal are never overshot!
            if aligned_with_goal_axis(cur, self.goal, dir) {
                return (cur, acc_cost, skipped);
            }
            // Stop at forced neighbor (wall corner or newly open side passage).
            if has_forced_neighbor(cur, dir, world, materials, self.locomotion, frame) {
                return (cur, acc_cost, skipped);
            }

            let next = step_world_pos(cur, dir);
            let next_chunk = next.to_chunk_and_local().0;
            if next_chunk != start_chunk || !self.corridor_chunks.contains(&next_chunk) {
                return (cur, acc_cost, skipped);
            }
            if !is_voxel_traversable(world, materials, next, self.locomotion, frame) {
                return (cur, acc_cost, skipped);
            }
            let next_cost = step_cost_for(world, materials, next, self.locomotion);
            if next_cost != first_step_cost {
                return (cur, acc_cost, skipped);
            }

            cur = next;
            acc_cost = acc_cost.saturating_add(next_cost);
            skipped += 1;
        }

        (cur, acc_cost, skipped)
    }

    fn reconstruct_full_path(&self) -> Vec<WorldPos> {
        let mut jump_points = vec![self.goal];
        let mut cursor = self.goal;
        while let Some(&prev) = self.came_from.get(&cursor) {
            jump_points.push(prev);
            if prev == self.start {
                break;
            }
            cursor = prev;
        }
        jump_points.reverse();

        // Expand JPS jump segments back into step-by-step voxel waypoints.
        let mut full = Vec::with_capacity(jump_points.len() * 2);
        for window in jump_points.windows(2) {
            let a = window[0];
            let b = window[1];
            if full.is_empty() {
                full.push(a);
            }
            if let Some(dir) = aligned_cardinal_direction(a, b) {
                let mut cur = a;
                while cur != b {
                    cur = step_world_pos(cur, dir);
                    full.push(cur);
                }
            } else {
                full.push(b);
            }
        }
        if full.is_empty() {
            full.push(self.start);
        }
        full
    }
}

fn step_cost_for(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
    locomotion: LocomotionType,
) -> u32 {
    if matches!(locomotion, LocomotionType::Burrowing { .. })
        && is_solid_voxel(world, materials, pos)
    {
        COST_CARDINAL_BURROW
    } else {
        COST_CARDINAL_OPEN
    }
}

const fn aligned_with_goal_axis(cur: WorldPos, goal: WorldPos, dir: Direction) -> bool {
    match dir {
        Direction::PosX | Direction::NegX => cur.x == goal.x,
        Direction::PosY | Direction::NegY => cur.y == goal.y,
        Direction::PosZ | Direction::NegZ => cur.z == goal.z,
    }
}

fn has_forced_neighbor(
    pos: WorldPos,
    dir: Direction,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    locomotion: LocomotionType,
    frame: &PlanetaryFrame,
) -> bool {
    let prev = step_world_pos(pos, opposite_direction(dir));
    let forward = step_world_pos(pos, dir);
    let perp_dirs = perpendicular_directions(dir);
    for side in perp_dirs {
        let prev_side_pos = step_world_pos(prev, side);
        let side_pos = step_world_pos(pos, side);
        let side_forward = step_world_pos(forward, side);
        let prev_side_open =
            is_voxel_traversable(world, materials, prev_side_pos, locomotion, frame);
        let side_open = is_voxel_traversable(world, materials, side_pos, locomotion, frame);
        let side_forward_open =
            is_voxel_traversable(world, materials, side_forward, locomotion, frame);
        // Classic JPS forced neighbor: we just emerged past a side obstacle (`!prev_side && side`)
        // so turning into `side` right at `pos` is optimal, OR a side obstacle is ending/starting
        // one step ahead.
        if (!prev_side_open && side_open) || (side_open != side_forward_open) {
            return true;
        }
    }
    false
}

/// Cached completed voxel path tracked by [`PathfindingScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedPath {
    /// Ordered voxel-by-voxel path from start to goal.
    pub waypoints: Vec<WorldPos>,
    /// Set of chunks traversed by `waypoints` (for O(1) chunk-level invalidation).
    pub traversed_chunks: FxHashSet<ChunkCoord>,
    /// Destination voxel.
    pub goal: WorldPos,
    /// Locomotion mode used to compute this path.
    pub locomotion: LocomotionProfileKey,
    /// Total node expansions spent to compute this path.
    pub total_expansions: usize,
    /// Interior uniform voxels skipped by JPS.
    pub jps_jumps_skipped: usize,
}

#[derive(Debug, Clone)]
struct PendingSearch {
    start: WorldPos,
    goal: WorldPos,
    locomotion: LocomotionType,
    fine: Option<FineJpsSearch>,
}

/// Diagnostic summary returned by [`PathfindingScheduler::step_tick`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathfindingTickReport {
    /// Total node expansions executed across all creatures during this tick.
    pub total_expansions: usize,
    /// Creatures whose paths finished during this tick.
    pub completed_creatures: Vec<u64>,
    /// Creatures whose paths failed/exhausted during this tick.
    pub failed_creatures: Vec<u64>,
    /// Creatures still carrying an open JPS frontier into the next tick.
    pub pending_creatures: usize,
}

/// Server-wide two-level pathfinding scheduler enforcing the strict round-robin per-tick
/// expansion budget (`50_000` expansions/tick default) and chunk-level path invalidation.
#[derive(Debug)]
pub struct PathfindingScheduler {
    global_budget_per_tick: usize,
    max_fine_segment_expansions: usize,
    connectivity: ChunkConnectivityGraph,
    pending: BTreeMap<u64, PendingSearch>,
    round_robin: VecDeque<u64>,
    cached_paths: FxHashMap<u64, CachedPath>,
    invalidated_creatures: BTreeSet<u64>,
}

impl Default for PathfindingScheduler {
    fn default() -> Self {
        Self::new(DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK)
    }
}

impl PathfindingScheduler {
    /// Creates a scheduler with the specified per-tick global node expansion budget.
    #[must_use]
    pub fn new(global_budget_per_tick: usize) -> Self {
        Self {
            global_budget_per_tick: global_budget_per_tick.max(1),
            max_fine_segment_expansions: MAX_FINE_SEGMENT_EXPANSIONS,
            connectivity: ChunkConnectivityGraph::new(),
            pending: BTreeMap::new(),
            round_robin: VecDeque::new(),
            cached_paths: FxHashMap::default(),
            invalidated_creatures: BTreeSet::new(),
        }
    }

    /// Returns the configured per-tick global node expansion cap.
    #[must_use]
    pub const fn global_budget_per_tick(&self) -> usize {
        self.global_budget_per_tick
    }

    /// Returns read-only access to the incremental chunk-face connectivity graph.
    #[must_use]
    pub const fn connectivity(&self) -> &ChunkConnectivityGraph {
        &self.connectivity
    }

    /// Queues or updates a pathfinding request for `creature_id`.
    pub fn request_path(
        &mut self,
        creature_id: u64,
        start: WorldPos,
        goal: WorldPos,
        locomotion: LocomotionType,
    ) {
        self.cached_paths.remove(&creature_id);
        self.invalidated_creatures.remove(&creature_id);
        let already_queued = self.pending.contains_key(&creature_id);
        self.pending.insert(
            creature_id,
            PendingSearch {
                start,
                goal,
                locomotion,
                fine: None,
            },
        );
        if !already_queued {
            self.round_robin.push_back(creature_id);
        }
    }

    /// Cancels any pending or cached path for `creature_id` (e.g., on death or 128-chunk freeze).
    pub fn cancel_creature(&mut self, creature_id: u64) {
        self.pending.remove(&creature_id);
        self.cached_paths.remove(&creature_id);
        self.invalidated_creatures.remove(&creature_id);
    }

    /// Retrieves the cached completed path for `creature_id`, if available.
    #[must_use]
    pub fn cached_path(&self, creature_id: u64) -> Option<&CachedPath> {
        self.cached_paths.get(&creature_id)
    }

    /// Returns `true` if `creature_id` has an active in-progress search frontier.
    #[must_use]
    pub fn has_pending(&self, creature_id: u64) -> bool {
        self.pending.contains_key(&creature_id)
    }

    /// Notifies the pathfinder that a voxel changed at `pos`, incrementally dirtying the chunk
    /// connectivity graph and invalidating every cached or in-progress path traversing that chunk.
    ///
    /// Returns the sorted list of creature IDs whose paths were invalidated.
    pub fn on_voxel_modified(
        &mut self,
        pos: WorldPos,
        current_positions: &FxHashMap<u64, (WorldPos, LocomotionType)>,
    ) -> Vec<u64> {
        self.connectivity.mark_voxel_dirty(pos);
        let (chunk, _) = pos.to_chunk_and_local();

        let mut affected = BTreeSet::new();
        for (&creature_id, cached) in &self.cached_paths {
            if cached.traversed_chunks.contains(&chunk) {
                affected.insert(creature_id);
            }
        }
        for (&creature_id, pending) in &self.pending {
            let touches = pending.fine.as_ref().map_or_else(
                || {
                    pending.start.to_chunk_and_local().0 == chunk
                        || pending.goal.to_chunk_and_local().0 == chunk
                },
                |f| f.corridor_chunks().contains(&chunk),
            );
            if touches {
                affected.insert(creature_id);
            }
        }

        let affected_vec: Vec<u64> = affected.into_iter().collect();
        for &creature_id in &affected_vec {
            let prev_goal = self
                .cached_paths
                .remove(&creature_id)
                .map(|c| c.goal)
                .or_else(|| self.pending.get(&creature_id).map(|p| p.goal));

            if let (Some(goal), Some(&(cur_pos, loco))) =
                (prev_goal, current_positions.get(&creature_id))
            {
                self.request_path(creature_id, cur_pos, goal, loco);
            } else if let Some(pending) = self.pending.get_mut(&creature_id) {
                // Reset fine search so it re-plans on the modified terrain next tick.
                pending.fine = None;
            }
            self.invalidated_creatures.insert(creature_id);
        }

        affected_vec
    }

    /// Advances all pending creature pathfinding requests round-robin within
    /// `self.global_budget_per_tick`.
    pub fn step_tick(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
    ) -> PathfindingTickReport {
        let mut report = PathfindingTickReport::default();

        // Compact stale queue entries deterministically.
        let mut active_queue = VecDeque::with_capacity(self.pending.len());
        let mut seen = FxHashSet::default();
        while let Some(id) = self.round_robin.pop_front() {
            if self.pending.contains_key(&id) && seen.insert(id) {
                active_queue.push_back(id);
            }
        }
        for &id in self.pending.keys() {
            if seen.insert(id) {
                active_queue.push_back(id);
            }
        }

        while report.total_expansions < self.global_budget_per_tick && !active_queue.is_empty() {
            let Some(creature_id) = active_queue.pop_front() else {
                break;
            };
            let Some(mut req) = self.pending.remove(&creature_id) else {
                continue;
            };

            let remaining_budget = self
                .global_budget_per_tick
                .saturating_sub(report.total_expansions);
            if remaining_budget == 0 {
                self.pending.insert(creature_id, req);
                active_queue.push_front(creature_id);
                break;
            }

            let fine = req.fine.get_or_insert_with(|| {
                let coarse = self
                    .connectivity
                    .find_coarse_chunk_path(
                        req.start,
                        req.goal,
                        req.locomotion,
                        world,
                        materials,
                        frame,
                        256,
                    )
                    .unwrap_or_else(|| {
                        vec![
                            req.start.to_chunk_and_local().0,
                            req.goal.to_chunk_and_local().0,
                        ]
                    });
                let segment_cap = self
                    .max_fine_segment_expansions
                    .saturating_mul(coarse.len().max(1));
                FineJpsSearch::new(req.start, req.goal, req.locomotion, &coarse, segment_cap)
            });

            let active_count = active_queue.len() + 1;
            let fair_share = (remaining_budget / active_count)
                .clamp(1, ROUND_ROBIN_SLICE_QUANTUM)
                .min(remaining_budget);

            let step_result = fine.step(fair_share, world, materials, frame);

            report.total_expansions = report
                .total_expansions
                .saturating_add(step_result.expansions_used);

            match step_result.outcome {
                SearchOutcome::Found(waypoints) => {
                    let traversed_chunks: FxHashSet<ChunkCoord> = waypoints
                        .iter()
                        .map(|wp| wp.to_chunk_and_local().0)
                        .collect();
                    let total_expansions = fine.expansions_used();
                    let jps_jumps_skipped = fine.jps_jumps_skipped();
                    self.cached_paths.insert(
                        creature_id,
                        CachedPath {
                            waypoints,
                            traversed_chunks,
                            goal: req.goal,
                            locomotion: LocomotionProfileKey::from(req.locomotion),
                            total_expansions,
                            jps_jumps_skipped,
                        },
                    );
                    report.completed_creatures.push(creature_id);
                }
                SearchOutcome::InProgress => {
                    self.pending.insert(creature_id, req);
                    active_queue.push_back(creature_id);
                }
                SearchOutcome::Exhausted | SearchOutcome::Unreachable => {
                    report.failed_creatures.push(creature_id);
                }
            }
        }

        self.round_robin = active_queue;
        report.pending_creatures = self.pending.len();
        report
    }
}

fn voxel_heuristic(a: WorldPos, b: WorldPos) -> u32 {
    let dx = a.x.abs_diff(b.x);
    let dy = a.y.abs_diff(b.y);
    let dz = a.z.abs_diff(b.z);
    let manhattan = dx.saturating_add(dy).saturating_add(dz);
    u32::try_from(manhattan.saturating_mul(u64::from(COST_CARDINAL_OPEN))).unwrap_or(u32::MAX)
}

#[must_use]
const fn direction_index(dir: Direction) -> usize {
    match dir {
        Direction::PosX => 0,
        Direction::NegX => 1,
        Direction::PosY => 2,
        Direction::NegY => 3,
        Direction::PosZ => 4,
        Direction::NegZ => 5,
    }
}

#[must_use]
const fn opposite_direction(dir: Direction) -> Direction {
    match dir {
        Direction::PosX => Direction::NegX,
        Direction::NegX => Direction::PosX,
        Direction::PosY => Direction::NegY,
        Direction::NegY => Direction::PosY,
        Direction::PosZ => Direction::NegZ,
        Direction::NegZ => Direction::PosZ,
    }
}

#[must_use]
const fn tangent_directions(up: Direction) -> [Direction; 4] {
    match up {
        Direction::PosY | Direction::NegY => [
            Direction::PosX,
            Direction::NegX,
            Direction::PosZ,
            Direction::NegZ,
        ],
        Direction::PosX | Direction::NegX => [
            Direction::PosY,
            Direction::NegY,
            Direction::PosZ,
            Direction::NegZ,
        ],
        Direction::PosZ | Direction::NegZ => [
            Direction::PosX,
            Direction::NegX,
            Direction::PosY,
            Direction::NegY,
        ],
    }
}

#[must_use]
const fn perpendicular_directions(dir: Direction) -> [Direction; 4] {
    tangent_directions(dir)
}

/// Steps one voxel in `dir`.
#[must_use]
pub const fn step_world_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + dx as i64,
        y: pos.y + dy as i64,
        z: pos.z + dz as i64,
    }
}

#[must_use]
const fn offset_along(pos: WorldPos, dir: Direction, steps: i64) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + (dx as i64) * steps,
        y: pos.y + (dy as i64) * steps,
        z: pos.z + (dz as i64) * steps,
    }
}

const fn cardinal_direction_between(a: WorldPos, b: WorldPos) -> Option<Direction> {
    match (b.x - a.x, b.y - a.y, b.z - a.z) {
        (1, 0, 0) => Some(Direction::PosX),
        (-1, 0, 0) => Some(Direction::NegX),
        (0, 1, 0) => Some(Direction::PosY),
        (0, -1, 0) => Some(Direction::NegY),
        (0, 0, 1) => Some(Direction::PosZ),
        (0, 0, -1) => Some(Direction::NegZ),
        _ => None,
    }
}

const fn aligned_cardinal_direction(a: WorldPos, b: WorldPos) -> Option<Direction> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    match (dx != 0, dy != 0, dz != 0) {
        (true, false, false) => Some(if dx > 0 {
            Direction::PosX
        } else {
            Direction::NegX
        }),
        (false, true, false) => Some(if dy > 0 {
            Direction::PosY
        } else {
            Direction::NegY
        }),
        (false, false, true) => Some(if dz > 0 {
            Direction::PosZ
        } else {
            Direction::NegZ
        }),
        _ => None,
    }
}

/// Computes the Euclidean chunk distance (in chunks, 32 m per chunk) between two world positions.
#[must_use]
pub fn chunk_distance_between(a: WorldPos, b: WorldPos) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let dx = (a.x - b.x) as f64 / CHUNK_SIZE_I64 as f64;
    #[allow(clippy::cast_precision_loss)]
    let dy = (a.y - b.y) as f64 / CHUNK_SIZE_I64 as f64;
    #[allow(clippy::cast_precision_loss)]
    let dz = (a.z - b.z) as f64 / CHUNK_SIZE_I64 as f64;
    #[allow(clippy::cast_possible_truncation)]
    let dist = dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt() as f32;
    dist
}
