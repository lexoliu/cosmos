//! Habitat placement and collision checks shared by local and hosted worlds.

use cosmos_core::coord::WorldPos;
use cosmos_core::creature::{CreatureDef, LocomotionType, spawn_allows_planet_type_runtime};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_planet::{GameWorld, PlanetDef, generator::surface_habitat};

use super::{chunk_spawn_rng_u64, habitat::habitat_light, step_candidates};

/// Plan one species at a time in stable order. An initial population or a
/// server restoring an absent species may request a group between intervals.
pub fn spawning_species(
    world: &GameWorld,
    planet: &PlanetDef,
    tick: u64,
    populate: impl Fn(&str) -> bool,
) -> Vec<CreatureDef> {
    let mut species = world
        .creatures()
        .iter()
        .filter(|def| {
            let conditions = &def.spawn_conditions;
            (tick.is_multiple_of(u64::from(conditions.spawn_interval_ticks)) || populate(&def.name))
                && spawn_allows_planet_type_runtime(conditions, planet.planet_kind.tag())
        })
        .cloned()
        .collect::<Vec<_>>();
    species.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    species
}

/// Authoritative terrain probe. Only the owner knows about players, structures
/// and the other actors that currently occupy the queried cells.
#[derive(Debug)]
pub struct HabitatTerrain<'a, Occupied> {
    /// Resident or lazily generated terrain.
    pub world: &'a mut GameWorld,
    /// Local vertical and atmospheric conditions.
    pub planet: &'a PlanetDef,
    /// Ticks per simulated second on this owner.
    pub rate: std::num::NonZeroU32,
    /// Soil, liquid and species properties.
    pub materials: &'a MaterialRegistry,
    /// True for any cell already claimed by a different entity.
    pub occupied: Occupied,
}

pub(super) fn submerged(v: Voxel, materials: &MaterialRegistry) -> bool {
    v.fluid_level > 0
        && matches!(
            materials[v.fluid_type].phase_at_293k,
            Phase::Solid | Phase::Liquid
        )
}

pub(super) fn diggable(
    locomotion: LocomotionType,
    materials: &MaterialRegistry,
    material: MaterialId,
) -> bool {
    if material == 0 {
        return false;
    }
    let layer = &materials[material];
    matches!(locomotion, LocomotionType::Burrowing { max_hardness }
        if (layer.granular || layer.is_soil) && layer.hardness <= max_hardness)
}

impl<Occupied: Fn(WorldPos) -> bool> HabitatTerrain<'_, Occupied> {
    /// Resolve a pack without mutating the world until the caller installs it.
    pub fn spawn_group(
        &mut self,
        def: &CreatureDef,
        origin: WorldPos,
        tick: u64,
        mut residents: Vec<WorldPos>,
        slots: usize,
    ) -> Vec<WorldPos> {
        let chunk = origin.to_chunk_and_local().0;
        let roll = chunk_spawn_rng_u64(self.planet.seed, chunk, tick, &def.name);
        let [min, max] = def.spawn_conditions.group_size;
        if slots < usize::from(min) {
            return Vec::new();
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the remainder is bounded by max - min, both u8"
        )]
        let count = min + (roll % (u64::from(max - min) + 1)) as u8;
        let existing = residents.len();
        residents.reserve(usize::from(count).min(slots));
        let sun = crate::power_net::sun_direction_for_planet(tick, self.planet, self.rate);
        let mut anchor = origin;
        for ordinal in (0..count).take(slots) {
            let seed = roll.rotate_left(u32::from(ordinal));
            let Some(pos) = self.find_site(def, anchor, sun, seed, ordinal == 0, &residents) else {
                break;
            };
            if ordinal == 0 {
                anchor = pos;
            }
            residents.push(pos);
        }
        residents.drain(..existing);
        if residents.len() < usize::from(min) {
            residents.clear();
        }
        residents
    }

    fn find_site(
        &mut self,
        def: &CreatureDef,
        anchor: WorldPos,
        sun: glam::Vec3,
        seed: u64,
        first: bool,
        residents: &[WorldPos],
    ) -> Option<WorldPos> {
        let conditions = &def.spawn_conditions;
        let [low, high] = conditions.altitude_range;
        let [cold, hot] = conditions.temperature_range;
        let [dark, bright] = conditions.light_range;
        // Rotate through all 32 candidate directions in the 64-bit roll.
        for attempt in 0..32 {
            let Some(column) = self.planet.habitat_column(
                self.world.biomes(),
                def,
                anchor,
                seed.rotate_left(attempt * 2),
                first,
            ) else {
                continue;
            };
            for pos in column {
                if !(low..=high).contains(&self.planet.altitude_m(pos)) || residents.contains(&pos)
                {
                    continue;
                }
                let chunk = pos.to_chunk_and_local().0;
                let count = residents
                    .iter()
                    .filter(|p| p.to_chunk_and_local().0 == chunk)
                    .count();
                if count >= usize::from(conditions.max_per_chunk)
                    || !self.can_occupy(def, pos, false)
                    || !self.turning_room(def, pos, residents)
                {
                    continue;
                }
                // Curvature and slopes can move the final foot voxel across a climate boundary.
                let local = surface_habitat(self.planet, self.world.biomes(), pos);
                if local.biome.creature_species.contains(&def.name)
                    && (cold..=hot).contains(&local.temperature_k)
                    && (dark..=bright).contains(&habitat_light(
                        self.planet,
                        sun,
                        pos,
                        self.world.voxels(),
                        self.materials,
                    ))
                {
                    return Some(pos);
                }
            }
        }
        None
    }

    // A newly placed walker can face any cardinal direction. Its muzzle
    // extends into the next cell even when its feet fit in the centre one.
    // Tall walkers also plant their feet beyond the central support voxel.
    fn turning_room(&mut self, def: &CreatureDef, pos: WorldPos, residents: &[WorldPos]) -> bool {
        if !matches!(
            def.locomotion,
            LocomotionType::Walking { .. } | LocomotionType::Burrowing { .. }
        ) {
            return true;
        }
        let up = self.planet.surface_up(pos);
        // The plates sweep either side of the entrance during a turn. A
        // one-cell dune crest has no cover along its flanks or corners.
        if matches!(def.locomotion, LocomotionType::Burrowing { .. }) {
            for east in -1..=1 {
                for north in -1..=1 {
                    let soil = up.surface_offset(pos, east, -1, north);
                    if (self.occupied)(soil)
                        || !diggable(
                            def.locomotion,
                            self.materials,
                            self.world.get_voxel_lazy(soil).material,
                        )
                    {
                        return false;
                    }
                }
            }
        }
        let tall = def.senses.eye_height_m * def.body_plan.variation.size_scale[1] > 1.0;
        for (east, north) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let side = up.surface_offset(pos, east, 0, north);
            if residents.contains(&side)
                || (self.occupied)(side)
                || self.world.get_voxel_lazy(side).material != 0
            {
                return false;
            }
            if tall {
                let head = up.surface_offset(side, 0, 1, 0);
                let foot = up.surface_offset(side, 0, -1, 0);
                if (self.occupied)(head)
                    || self.world.get_voxel_lazy(head).material != 0
                    || (self.occupied)(foot)
                    || self.world.get_voxel_lazy(foot).material == 0
                {
                    return false;
                }
            }
        }
        true
    }

    /// Choose a reachable one-metre step in the animal's local gravity frame.
    pub fn next_step(
        &mut self,
        def: &CreatureDef,
        origin: WorldPos,
        target: WorldPos,
    ) -> Option<WorldPos> {
        if !matches!(def.locomotion, LocomotionType::Walking { .. }) {
            return step_candidates(self.planet, def, origin, target)
                .find(|&pos| self.can_occupy(def, pos, true));
        }
        let frame = super::PlanetaryFrame::from(self.planet);
        let up = self.planet.surface_up(origin);
        super::FineJpsSearch::surface_step(origin, target, def.locomotion, up, |from| {
            let mut steps = super::locomotion_neighbors(
                self.world.voxels(),
                self.materials,
                from,
                def.locomotion,
                &frame,
            );
            steps.retain(|&(pos, _)| {
                // A single pose spans at most one step in either direction.
                // Reject a route that clears the feet but clips the head.
                let vertical = self.planet.surface_up(from);
                let (dx, dz) = vertical.surface_delta(from, pos);
                let flat = vertical.surface_offset(from, dx, 0, dz);
                // The walker's marker disappears on the first step. A route
                // that climbs back onto it would lose its footing on every replan.
                if (dx == 0 && dz == 0)
                    || super::squared_dist_i64(flat, pos) > 1
                    || self.planet.habitat_offset(pos, 0, -1, 0) == origin
                    || !self.can_occupy(def, pos, true)
                {
                    return false;
                }
                let ahead = vertical.surface_offset(pos, dx, 0, dz);
                let above = vertical.surface_offset(ahead, 0, 1, 0);
                let voxels = self.world.voxels();
                voxels.get_voxel(ahead).material == 0 || voxels.get_voxel(above).material == 0
            });
            steps
        })
    }

    fn can_occupy(&mut self, def: &CreatureDef, pos: WorldPos, moving: bool) -> bool {
        if (self.occupied)(pos) {
            return false;
        }
        // Path expansion never causes chunk generation. Placement may
        // still seed a habitat just beyond the current resident set.
        let mut sample = |p: WorldPos| {
            if moving && matches!(def.locomotion, LocomotionType::Walking { .. }) {
                let (coord, local) = p.to_chunk_and_local();
                self.world
                    .voxels()
                    .get_chunk(coord)
                    .map(|chunk| chunk.get(local))
            } else {
                Some(self.world.get_voxel_lazy(p))
            }
        };
        let Some(cell) = sample(pos) else {
            return false;
        };
        if cell.material != 0 {
            return moving && diggable(def.locomotion, self.materials, cell.material);
        }
        if matches!(def.locomotion, LocomotionType::Aquatic { .. }) {
            return self.planet.sea_material != 0
                && cell.fluid_level > 0
                && cell.fluid_type == self.planet.sea_material;
        }
        let head = self.planet.habitat_offset(pos, 0, 1, 0);
        let Some(above) = sample(head) else {
            return false;
        };
        if above.material != 0 || (self.occupied)(head) || submerged(above, self.materials) {
            return false;
        }
        if submerged(cell, self.materials) {
            return moving
                && matches!(
                    def.locomotion,
                    LocomotionType::Walking { can_swim: true, .. }
                )
                && self.materials.id_of("water") == Some(cell.fluid_type);
        }
        if let LocomotionType::Flying { max_altitude } = def.locomotion {
            let altitude = super::PlanetaryFrame::from(self.planet).radial_altitude_m(pos);
            return max_altitude <= 0.0 || altitude <= f64::from(max_altitude);
        }
        let support = self.planet.habitat_offset(pos, 0, -1, 0);
        let Some(Voxel {
            material: ground, ..
        }) = sample(support)
        else {
            return false;
        };
        if ground == 0 || (self.occupied)(support) {
            return false;
        }
        if !moving && matches!(def.locomotion, LocomotionType::Burrowing { .. }) {
            return diggable(def.locomotion, self.materials, ground);
        }
        !self
            .world
            .vegetation()
            .iter()
            .any(|plant| plant.leaf_material == ground || plant.trunk_material == ground)
    }
}

/// Place the occupancy marker in open air or water. A buried animal stays
/// behind the undisturbed sediment, which also supports it when it emerges.
///
/// # Panics
///
/// A non-burrowing creature cannot share a solid cell with another material.
pub fn occupy(
    world: &mut GameWorld,
    pos: WorldPos,
    material: MaterialId,
    def: &CreatureDef,
    materials: &MaterialRegistry,
) -> MaterialId {
    let mut cell = world.get_voxel_lazy(pos);
    if cell.material == 0 {
        cell.material = material;
        let _ = world.set_voxel_lazy(pos, cell);
    } else {
        assert!(
            cell.material == material || diggable(def.locomotion, materials, cell.material),
            "creature at {pos:?} overlaps material {}",
            cell.material
        );
    }
    cell.material
}

/// Remove the cover over a burrow without harvesting the animal.
pub fn excavate(
    world: &mut GameWorld,
    materials: &MaterialRegistry,
    pos: WorldPos,
    occupant: Option<MaterialId>,
) -> Option<MaterialId> {
    let Some(marker) = occupant else {
        return cosmos_planet::remove_voxel_or_liquid_for_player(world, materials, pos);
    };
    let mut cell = world.get_voxel_lazy(pos);
    if cell.material == marker || cell.material == 0 {
        return None;
    }
    let cover = cell.material;
    cell.material = marker;
    let _ = world.set_voxel_lazy(pos, cell);
    Some(cover)
}

/// Lift only the actor's marker, preserving soil, gas, water, pressure and temperature.
pub fn vacate(world: &mut GameWorld, pos: WorldPos, material: MaterialId) -> MaterialId {
    let mut cell = world.get_voxel_lazy(pos);
    if cell.material == material {
        cell.material = 0;
        let _ = world.set_voxel_lazy(pos, cell);
    }
    cell.material
}
