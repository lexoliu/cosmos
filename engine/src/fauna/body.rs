//! Multi-voxel creature [`CreatureBody`] built on [`cosmos_physics::VoxelBody`].
//!
//! Provides regional body-part tagging, deterministic procedural variation, capability
//! degradation, and 6-connected limb fracture (`specs/04b-vegetation-fauna-and-player-body.md`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::{AabbRegion, BodyPartDef, BodyPlan, BodyVariation, PartFunction};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_physics::{PhysicsStep, VoxelBody};
use cosmos_voxel::ChunkData;
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::fauna::vox::{VoxColor, VoxFile};

/// Deterministic per-individual visual and scale variation sampled at spawn time via
/// `blake3(world_seed, spawn_chunk, spawn_tick, "creature_variation")`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureVariationInstance {
    /// Deterministic seed hash digest prefix used to reproduce this creature's variation.
    pub seed_hash: u64,
    /// Size scale multiplier sampled uniformly in `BodyVariation::size_scale`.
    pub size_scale: f32,
    /// Per-channel RGB jitter offsets in `[-color_jitter, +color_jitter]`.
    pub color_jitter_rgb: [f32; 3],
}

impl CreatureVariationInstance {
    /// Deterministically samples variation from `(world_seed, spawn_chunk, spawn_tick, salt)`
    /// so identical replays always yield identical individuals.
    #[must_use]
    pub fn sample(
        world_seed: u64,
        spawn_chunk: ChunkCoord,
        spawn_tick: u64,
        variation: BodyVariation,
        salt: &str,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"creature_variation");
        hasher.update(&world_seed.to_le_bytes());
        hasher.update(&spawn_chunk.x.to_le_bytes());
        hasher.update(&spawn_chunk.y.to_le_bytes());
        hasher.update(&spawn_chunk.z.to_le_bytes());
        hasher.update(&spawn_tick.to_le_bytes());
        hasher.update(salt.as_bytes());
        Self::from_hash(hasher.finalize(), variation)
    }

    /// Appearance keyed by a replicated actor ID, independent of the observer's
    /// first visible chunk, render time and session re-entry.
    #[must_use]
    pub fn for_actor(id: u64, species: &str, variation: BodyVariation) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"creature_appearance");
        hasher.update(&id.to_le_bytes());
        hasher.update(species.as_bytes());
        Self::from_hash(hasher.finalize(), variation)
    }

    fn from_hash(hash: blake3::Hash, variation: BodyVariation) -> Self {
        let bytes = hash.as_bytes();

        let seed_hash = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let u0 = unit_f32_from_bytes(&bytes[8..12]);
        let u1 = unit_f32_from_bytes(&bytes[12..16]);
        let u2 = unit_f32_from_bytes(&bytes[16..20]);
        let u3 = unit_f32_from_bytes(&bytes[20..24]);

        let min_scale = variation.size_scale[0]
            .min(variation.size_scale[1])
            .max(0.1);
        let max_scale = variation.size_scale[0]
            .max(variation.size_scale[1])
            .max(min_scale);
        let size_scale = (max_scale - min_scale).mul_add(u0, min_scale);
        let jitter = variation.color_jitter.clamp(0.0, 1.0);
        let color_jitter_rgb = [
            u1.mul_add(2.0, -1.0) * jitter,
            u2.mul_add(2.0, -1.0) * jitter,
            u3.mul_add(2.0, -1.0) * jitter,
        ];

        Self {
            seed_hash,
            size_scale,
            color_jitter_rgb,
        }
    }

    /// Applies this creature's colour jitter to a base `.vox` palette colour.
    #[must_use]
    pub fn apply_color_jitter(self, base: VoxColor) -> VoxColor {
        let apply = |c: u8, delta: f32| -> u8 {
            let scaled = (f32::from(c) / 255.0 + delta).clamp(0.0, 1.0) * 255.0;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let out = scaled.round() as u8;
            out
        };
        VoxColor::new(
            apply(base.r, self.color_jitter_rgb[0]),
            apply(base.g, self.color_jitter_rgb[1]),
            apply(base.b, self.color_jitter_rgb[2]),
            base.a,
        )
    }
}

fn unit_f32_from_bytes(slice: &[u8]) -> f32 {
    let raw = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    // Keep top 24 bits for exact IEEE-754 mantissa precision in [0, 1].
    let mantissa = raw >> 8;
    #[allow(clippy::cast_precision_loss)]
    let denom = ((1_u32 << 24) - 1) as f32;
    #[allow(clippy::cast_precision_loss)]
    let numer = mantissa as f32;
    numer / denom
}

/// Runtime tracking state for a single tagged body-part region on a creature.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyPartState {
    /// Body part name (`"head"`, `"torso"`, `"front_legs"`, `"jaws"`, etc.).
    pub name: String,
    /// Template-space bounding box of this part.
    pub region: AabbRegion,
    /// Functional role degraded by voxel loss.
    pub function: PartFunction,
    /// Voxel count present in this region when the creature was instantiated.
    pub initial_voxels: usize,
    /// Voxel count currently attached to the creature in this region.
    pub remaining_voxels: usize,
}

impl BodyPartState {
    /// Fraction of template voxels still attached (`0.0..=1.0`).
    #[must_use]
    pub fn integrity_ratio(&self) -> f32 {
        if self.initial_voxels == 0 {
            return 1.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let ratio = self.remaining_voxels as f32 / self.initial_voxels as f32;
        ratio.clamp(0.0, 1.0)
    }

    /// Effective capability multiplier for this part following `specs/04b`:
    /// - `0%` remaining -> `0.0` (capability lost entirely)
    /// - `< 50%` remaining -> degraded to at most `0.5` (halved and scaled down proportionally)
    /// - `>= 50%` remaining -> degrades proportionally with remaining voxel fraction
    #[must_use]
    pub fn capability_factor(&self) -> f32 {
        if self.initial_voxels == 0 {
            return 1.0;
        }
        if self.remaining_voxels == 0 {
            return 0.0;
        }
        let ratio = self.integrity_ratio();
        if self.remaining_voxels * 2 < self.initial_voxels {
            ratio.min(0.5)
        } else {
            ratio
        }
    }
}

/// Aggregated capability multipliers derived from a creature's surviving body-part voxels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapabilityStatus {
    /// Multiplier applied to sight, hearing, and smell ranges (`0.0..=1.0`).
    pub perception_multiplier: f32,
    /// Multiplier applied to locomotion speed and jump/flight power (`0.0..=1.0`).
    pub locomotion_multiplier: f32,
    /// Multiplier applied to melee/ranged natural attack damage (`0.0..=1.0`).
    pub attack_multiplier: f32,
    /// Surviving voxel ratio of the `Core` (torso) parts (`0.0..=1.0`).
    pub core_integrity: f32,
    /// `true` when all `Core` voxels have been destroyed (fatal).
    pub core_destroyed: bool,
}

/// Independent falling voxel debris created when a body part disconnects from a creature's core.
#[derive(Debug, Clone)]
pub struct SeveredLimbDebris {
    /// Source creature identifier.
    pub source_creature_id: u64,
    /// Names of body parts whose voxels were included in the severed fragment.
    pub severed_part_names: Vec<String>,
    /// Number of voxels in this severed fragment.
    pub voxel_count: usize,
    /// Independent physical [`VoxelBody`] simulated under radial gravity.
    pub body: VoxelBody,
}

impl SeveredLimbDebris {
    /// Advances the severed debris body by one physics substep under radial gravity.
    pub fn integrate(&mut self, step: PhysicsStep) {
        self.body.integrate(step);
    }
}

/// Result returned when voxels are damaged on a [`CreatureBody`].
#[derive(Debug, Clone)]
pub struct BodyDamageOutcome {
    /// Number of voxels directly removed by the impact.
    pub directly_destroyed: usize,
    /// Number of additional voxels lost due to severed disconnected limbs.
    pub severed_voxels: usize,
    /// Names of parts that lost voxels during this hit (directly or via fracture).
    pub affected_parts: Vec<String>,
    /// Newly detached falling [`SeveredLimbDebris`] bodies spawned by 6-connected fracture.
    pub debris: Vec<SeveredLimbDebris>,
    /// Updated capability multipliers after damage and fracture.
    pub capabilities: CapabilityStatus,
}

/// Multi-voxel creature body wrapping [`cosmos_physics::VoxelBody`] with regional part tracking
/// and voxel-level structural fracture.
#[derive(Debug, Clone)]
pub struct CreatureBody {
    /// Backing physics rigid body containing the creature's live voxels.
    pub physics_body: VoxelBody,
    /// Template bounding box dimensions `[x, y, z]`.
    pub size: [u8; 3],
    /// Material assigned to intact voxels in the physics `ChunkData`.
    pub material: MaterialId,
    /// Deterministic visual/scale variation sampled on spawn.
    pub variation: CreatureVariationInstance,
    /// Occupied voxel grid mapping `[x, y, z]` -> `(material, palette_index)`.
    voxels: BTreeMap<[u8; 3], (MaterialId, u8)>,
    /// Original template voxel coordinates (retained so removed voxels can be serialized cleanly).
    template_voxels: BTreeSet<[u8; 3]>,
    /// Regional part trackers derived from [`BodyPlan::parts`].
    parts: Vec<BodyPartState>,
    /// Next unique debris body id offset.
    next_debris_seq: u64,
}

impl CreatureBody {
    /// Instantiates a multi-voxel [`CreatureBody`] from a parsed [`VoxFile`] and [`BodyPlan`].
    #[must_use]
    pub fn from_vox(
        body_id: u64,
        world_position: DVec3,
        body_plan: &BodyPlan,
        vox: &VoxFile,
        material: MaterialId,
        variation: CreatureVariationInstance,
        materials: &MaterialRegistry,
    ) -> Self {
        let mut voxels = BTreeMap::new();
        let mut template_voxels = BTreeSet::new();
        let effective_material = if material <= 1 { 32 } else { material };

        if let Some(model) = vox.models.first() {
            for v in &model.voxels {
                if usize::from(v.x) < CHUNK_SIZE
                    && usize::from(v.y) < CHUNK_SIZE
                    && usize::from(v.z) < CHUNK_SIZE
                {
                    let coord = [v.x, v.y, v.z];
                    voxels.insert(coord, (effective_material, v.color_index));
                    template_voxels.insert(coord);
                }
            }
        }

        // Ensure non-empty body even for degenerate custom templates.
        if voxels.is_empty() {
            voxels.insert([0, 0, 0], (effective_material, 1));
            template_voxels.insert([0, 0, 0]);
        }

        let parts = body_plan
            .parts
            .iter()
            .map(|part_def| {
                let count = voxels
                    .keys()
                    .filter(|&&coord| region_contains(part_def.region, coord))
                    .count();
                BodyPartState {
                    name: part_def.name.clone(),
                    region: part_def.region,
                    function: part_def.function,
                    initial_voxels: count,
                    remaining_voxels: count,
                }
            })
            .collect();

        let mut physics_body = VoxelBody::new(body_id);
        physics_body.position = world_position;
        rebuild_physics_chunks(&mut physics_body, &voxels, materials);

        Self {
            physics_body,
            size: body_plan.size,
            material: effective_material,
            variation,
            voxels,
            template_voxels,
            parts,
            next_debris_seq: 1,
        }
    }

    /// Returns the number of currently intact voxels attached to this creature.
    #[must_use]
    pub const fn voxel_count(&self) -> usize {
        self.voxels.len()
    }

    /// Returns the original voxel count when instantiated from its `.vox` template.
    #[must_use]
    pub const fn initial_voxel_count(&self) -> usize {
        self.template_voxels.len()
    }

    /// Returns `true` if the template-local voxel coordinate is currently occupied.
    #[must_use]
    pub fn has_voxel(&self, coord: [u8; 3]) -> bool {
        self.voxels.contains_key(&coord)
    }

    /// Iterates over all intact template-local voxel coordinates in deterministic order.
    pub fn occupied_coords(&self) -> impl Iterator<Item = [u8; 3]> + '_ {
        self.voxels.keys().copied()
    }

    /// Returns the list of template voxel coordinates that have been destroyed/removed,
    /// suitable for deterministic persistence in `CreatureFreezeRecord`.
    #[must_use]
    pub fn removed_voxels(&self) -> Vec<[u8; 3]> {
        self.template_voxels
            .iter()
            .copied()
            .filter(|coord| !self.voxels.contains_key(coord))
            .collect()
    }

    /// Re-applies a list of removed voxel coordinates (used when restoring a frozen creature)
    /// and updates part counts and physics mass properties without spawning duplicate debris.
    pub fn apply_removed_voxels(&mut self, removed: &[[u8; 3]], materials: &MaterialRegistry) {
        for coord in removed {
            self.voxels.remove(coord);
        }
        self.recompute_part_counts();
        rebuild_physics_chunks(&mut self.physics_body, &self.voxels, materials);
    }

    /// Returns all tracked body parts.
    #[must_use]
    pub fn parts(&self) -> &[BodyPartState] {
        &self.parts
    }

    /// Looks up a tracked body part by name.
    #[must_use]
    pub fn part(&self, name: &str) -> Option<&BodyPartState> {
        self.parts.iter().find(|p| p.name == name)
    }

    /// Computes the head/sensor world position (centroid of the first `Perception` part relative
    /// to the template's bounding-box center at creature sub-voxel scale `0.1 m/voxel`).
    #[must_use]
    pub fn head_world_pos(&self) -> WorldPos {
        const CREATURE_SUBVOXEL_M: f64 = 0.1;
        let center_x = f64::from(self.size[0]) * 0.5;
        let center_z = f64::from(self.size[2]) * 0.5;
        let head_part = self
            .parts
            .iter()
            .find(|p| matches!(p.function, PartFunction::Perception { .. }));
        let local_offset = head_part.map_or_else(
            || [0.0, f64::from(self.size[1]) * 0.5, 0.0],
            |part| {
                [
                    f64::midpoint(f64::from(part.region.min[0]), f64::from(part.region.max[0]))
                        - center_x,
                    f64::midpoint(f64::from(part.region.min[1]), f64::from(part.region.max[1])),
                    f64::midpoint(f64::from(part.region.min[2]), f64::from(part.region.max[2]))
                        - center_z,
                ]
            },
        );
        let scale = f64::from(self.variation.size_scale) * CREATURE_SUBVOXEL_M;
        let scaled_local = DVec3::new(
            local_offset[0] * scale,
            local_offset[1] * scale,
            local_offset[2] * scale,
        );
        let world_offset = self.physics_body.rotation.normalize() * scaled_local;
        let world = self.physics_body.position + world_offset;
        #[allow(clippy::cast_possible_truncation)]
        WorldPos {
            x: world.x.round() as i64,
            y: world.y.round() as i64,
            z: world.z.round() as i64,
        }
    }

    /// Computes current capability multipliers (`perception`, `locomotion`, `attack`, `core`)
    /// from surviving part voxel counts.
    #[must_use]
    pub fn capabilities(&self) -> CapabilityStatus {
        let mut perc_weighted = 0.0_f32;
        let mut perc_weight = 0.0_f32;
        let mut loco_weighted = 0.0_f32;
        let mut loco_weight = 0.0_f32;
        let mut atk_weighted = 0.0_f32;
        let mut atk_weight = 0.0_f32;
        let mut core_initial = 0_usize;
        let mut core_remaining = 0_usize;

        for part in &self.parts {
            let factor = part.capability_factor();
            match part.function {
                PartFunction::Perception { range_factor } => {
                    let w = range_factor.max(0.01);
                    perc_weighted = factor.mul_add(w, perc_weighted);
                    perc_weight += w;
                }
                PartFunction::Locomotion { speed_factor } => {
                    let w = speed_factor.max(0.01);
                    loco_weighted = factor.mul_add(w, loco_weighted);
                    loco_weight += w;
                }
                PartFunction::Attack { damage_factor } => {
                    let w = damage_factor.max(0.01);
                    atk_weighted = factor.mul_add(w, atk_weighted);
                    atk_weight += w;
                }
                PartFunction::Core => {
                    core_initial += part.initial_voxels;
                    core_remaining += part.remaining_voxels;
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let core_integrity = if core_initial == 0 {
            if self.voxels.is_empty() { 0.0 } else { 1.0 }
        } else {
            (core_remaining as f32 / core_initial as f32).clamp(0.0, 1.0)
        };
        let core_destroyed = (core_initial > 0 && core_remaining == 0) || self.voxels.is_empty();

        CapabilityStatus {
            perception_multiplier: if perc_weight > 0.0 {
                (perc_weighted / perc_weight).clamp(0.0, 1.0)
            } else {
                1.0
            },
            locomotion_multiplier: if loco_weight > 0.0 {
                (loco_weighted / loco_weight).clamp(0.0, 1.0)
            } else {
                1.0
            },
            attack_multiplier: if atk_weight > 0.0 {
                (atk_weighted / atk_weight).clamp(0.0, 1.0)
            } else {
                1.0
            },
            core_integrity,
            core_destroyed,
        }
    }

    /// Removes the specified template-local voxel coordinates, runs 6-connected fracture
    /// analysis to detach any severed limbs as independent [`SeveredLimbDebris`] [`VoxelBody`]
    /// instances, and recomputes part capabilities and rigid-body inertia.
    pub fn remove_voxels(
        &mut self,
        targets: &[[u8; 3]],
        materials: &MaterialRegistry,
    ) -> BodyDamageOutcome {
        let mut directly_destroyed = 0_usize;
        let mut affected_set = BTreeSet::new();

        for &coord in targets {
            if self.voxels.remove(&coord).is_some() {
                directly_destroyed += 1;
                for part in &self.parts {
                    if region_contains(part.region, coord) {
                        affected_set.insert(part.name.clone());
                    }
                }
            }
        }

        let mut debris = Vec::new();
        let mut severed_voxels = 0_usize;

        if directly_destroyed > 0 && !self.voxels.is_empty() {
            let components = find_6_connected_components(&self.voxels);
            if components.len() > 1 {
                let core_idx = self.select_core_component(&components);
                for (idx, component) in components.into_iter().enumerate() {
                    if idx == core_idx {
                        continue;
                    }
                    let mut frag_voxels = BTreeMap::new();
                    let mut frag_parts = BTreeSet::new();
                    for coord in component {
                        if let Some(entry) = self.voxels.remove(&coord) {
                            frag_voxels.insert(coord, entry);
                            severed_voxels += 1;
                            for part in &self.parts {
                                if region_contains(part.region, coord) {
                                    frag_parts.insert(part.name.clone());
                                    affected_set.insert(part.name.clone());
                                }
                            }
                        }
                    }
                    if !frag_voxels.is_empty() {
                        let debris_id = self
                            .physics_body
                            .id
                            .wrapping_mul(1_000_003)
                            .wrapping_add(self.next_debris_seq);
                        self.next_debris_seq = self.next_debris_seq.saturating_add(1);
                        let mut debris_body = VoxelBody::new(debris_id);
                        debris_body.position = self.physics_body.position;
                        debris_body.velocity = self.physics_body.velocity;
                        rebuild_physics_chunks(&mut debris_body, &frag_voxels, materials);
                        debris.push(SeveredLimbDebris {
                            source_creature_id: self.physics_body.id,
                            severed_part_names: frag_parts.into_iter().collect(),
                            voxel_count: frag_voxels.len(),
                            body: debris_body,
                        });
                    }
                }
            }
        }

        self.recompute_part_counts();
        rebuild_physics_chunks(&mut self.physics_body, &self.voxels, materials);
        let capabilities = self.capabilities();

        BodyDamageOutcome {
            directly_destroyed,
            severed_voxels,
            affected_parts: affected_set.into_iter().collect(),
            debris,
            capabilities,
        }
    }

    /// Removes up to `count` voxels belonging to the named body part in deterministic order.
    pub fn damage_part_voxels(
        &mut self,
        part_name: &str,
        count: usize,
        materials: &MaterialRegistry,
    ) -> BodyDamageOutcome {
        let Some(region) = self.part(part_name).map(|p| p.region) else {
            return BodyDamageOutcome {
                directly_destroyed: 0,
                severed_voxels: 0,
                affected_parts: Vec::new(),
                debris: Vec::new(),
                capabilities: self.capabilities(),
            };
        };

        let targets: Vec<[u8; 3]> = self
            .voxels
            .keys()
            .copied()
            .filter(|&coord| region_contains(region, coord))
            .take(count)
            .collect();

        self.remove_voxels(&targets, materials)
    }

    /// Removes all voxels inside a template-space sphere centered at `center` with `radius_voxels`.
    pub fn damage_sphere(
        &mut self,
        center: [f32; 3],
        radius_voxels: f32,
        materials: &MaterialRegistry,
    ) -> BodyDamageOutcome {
        let r_sq = radius_voxels.max(0.0) * radius_voxels.max(0.0);
        let targets: Vec<[u8; 3]> = self
            .voxels
            .keys()
            .copied()
            .filter(|&[x, y, z]| {
                let dx = f32::from(x) - center[0];
                let dy = f32::from(y) - center[1];
                let dz = f32::from(z) - center[2];
                dz.mul_add(dz, dy.mul_add(dy, dx * dx)) <= r_sq
            })
            .collect();
        self.remove_voxels(&targets, materials)
    }

    fn recompute_part_counts(&mut self) {
        for part in &mut self.parts {
            part.remaining_voxels = self
                .voxels
                .keys()
                .filter(|&&coord| region_contains(part.region, coord))
                .count();
        }
    }

    fn select_core_component(&self, components: &[Vec<[u8; 3]>]) -> usize {
        let core_regions: Vec<AabbRegion> = self
            .parts
            .iter()
            .filter(|p| matches!(p.function, PartFunction::Core))
            .map(|p| p.region)
            .collect();

        components
            .iter()
            .enumerate()
            .max_by_key(|(idx, comp)| {
                let core_hits = comp
                    .iter()
                    .filter(|&&c| core_regions.iter().any(|&r| region_contains(r, c)))
                    .count();
                // Prefer most core voxels, then largest component, then deterministic index.
                (core_hits, comp.len(), usize::MAX - *idx)
            })
            .map_or(0, |(idx, _)| idx)
    }
}

/// Returns `true` if `coord` lies inside the inclusive template-space `region`.
#[must_use]
pub const fn region_contains(region: AabbRegion, coord: [u8; 3]) -> bool {
    coord[0] >= region.min[0]
        && coord[0] <= region.max[0]
        && coord[1] >= region.min[1]
        && coord[1] <= region.max[1]
        && coord[2] >= region.min[2]
        && coord[2] <= region.max[2]
}

fn find_6_connected_components(voxels: &BTreeMap<[u8; 3], (MaterialId, u8)>) -> Vec<Vec<[u8; 3]>> {
    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    let mut queue = VecDeque::new();

    for &start in voxels.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            for next in neighbors_6_local(cur) {
                if voxels.contains_key(&next) && visited.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        components.push(comp);
    }

    components
}

fn neighbors_6_local(coord: [u8; 3]) -> impl Iterator<Item = [u8; 3]> {
    let [x, y, z] = coord;
    let mut out = [None; 6];
    let mut len = 0;
    if x > 0 {
        out[len] = Some([x - 1, y, z]);
        len += 1;
    }
    if usize::from(x) + 1 < CHUNK_SIZE {
        out[len] = Some([x + 1, y, z]);
        len += 1;
    }
    if y > 0 {
        out[len] = Some([x, y - 1, z]);
        len += 1;
    }
    if usize::from(y) + 1 < CHUNK_SIZE {
        out[len] = Some([x, y + 1, z]);
        len += 1;
    }
    if z > 0 {
        out[len] = Some([x, y, z - 1]);
        len += 1;
    }
    if usize::from(z) + 1 < CHUNK_SIZE {
        out[len] = Some([x, y, z + 1]);
    }
    out.into_iter().flatten()
}

fn rebuild_physics_chunks(
    body: &mut VoxelBody,
    voxels: &BTreeMap<[u8; 3], (MaterialId, u8)>,
    materials: &MaterialRegistry,
) {
    body.chunks.clear();
    if !voxels.is_empty() {
        let origin = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut chunk = ChunkData::new(origin);
        for (&[x, y, z], &(mat, _palette)) in voxels {
            let local = LocalPos::new(x, y, z);
            chunk.material[local.to_index()] = mat;
        }
        body.insert_chunk(origin, chunk);
    }
    let _ = body.recompute_mass_properties(materials);
}

/// Helper to construct a custom [`BodyPartDef`] concisely when testing or authoring templates.
#[must_use]
pub fn body_part_def(
    name: impl Into<String>,
    min: [u8; 3],
    max: [u8; 3],
    function: PartFunction,
) -> BodyPartDef {
    BodyPartDef {
        name: name.into(),
        region: AabbRegion { min, max },
        function,
    }
}
