//! Registry of active [`VoxelBody`] instances with parallel broadphase, deterministic
//! `(min_id, max_id)` narrowphase collision resolution, and multi-body integration.

use glam::DVec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use cosmos_voxel::VoxelWorld;

use crate::body::{BodyObb, VoxelBody};
use crate::collision::{
    CollisionImpulseReport, CollisionMaterial, detect_body_vs_body_contacts,
    detect_body_vs_world_contacts, obb_sat_overlap, resolve_body_vs_body_contacts,
    resolve_body_vs_world_contacts,
};
use crate::gravity::{DEFAULT_DRAG_COEFFICIENT, GravityField, MediumSampler};

/// World-level step summary for one collision pass across [`BodyRegistry`].
#[derive(Debug, Clone, Default)]
pub struct RegistryCollisionReport {
    /// Body-vs-body contact impulse reports keyed by `(min_id, max_id)` in deterministic order.
    pub body_pairs: Vec<(u64, u64, Vec<CollisionImpulseReport>)>,
    /// Body-vs-world terrain impulse reports keyed by `body_id` in deterministic ascending order.
    pub body_world: Vec<(u64, Vec<CollisionImpulseReport>)>,
}

/// Deterministic container and stepped solver for rigid [`VoxelBody`] entities.
#[derive(Debug, Default)]
pub struct BodyRegistry {
    bodies: FxHashMap<u64, VoxelBody>,
}

impl BodyRegistry {
    /// Creates an empty [`BodyRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a [`VoxelBody`] keyed by `body.id`.
    pub fn insert(&mut self, body: VoxelBody) -> Option<VoxelBody> {
        self.bodies.insert(body.id, body)
    }

    /// Returns whether a body with `id` exists in the registry.
    #[must_use]
    pub fn contains(&self, id: u64) -> bool {
        self.bodies.contains_key(&id)
    }

    /// Returns a shared reference to the body with `id`.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&VoxelBody> {
        self.bodies.get(&id)
    }

    /// Returns a mutable reference to the body with `id`.
    pub fn get_mut(&mut self, id: u64) -> Option<&mut VoxelBody> {
        self.bodies.get_mut(&id)
    }

    /// Removes and returns the body with `id`.
    pub fn remove(&mut self, id: u64) -> Option<VoxelBody> {
        self.bodies.remove(&id)
    }

    /// Number of bodies in the registry.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// Whether the registry contains no bodies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Iterates over all `(id, body)` pairs in hash order.
    pub fn iter(&self) -> impl Iterator<Item = (&u64, &VoxelBody)> {
        self.bodies.iter()
    }

    /// Returns all registered body IDs sorted in ascending deterministic order.
    #[must_use]
    pub fn sorted_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.bodies.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Integrates all registered bodies in parallel via `rayon` under spherical SOI gravity
    /// and optional fluid/atmosphere buoyancy and drag.
    ///
    /// Because each body's integration depends only on its own state and immutable fields,
    /// parallel integration produces bitwise-identical results across thread counts.
    pub fn integrate_all(
        &mut self,
        dt_seconds: f64,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
    ) {
        let mut bodies: Vec<&mut VoxelBody> = self.bodies.values_mut().collect();
        bodies.par_iter_mut().for_each(|body| {
            body.integrate_in_environment(
                dt_seconds,
                gravity,
                medium,
                DEFAULT_DRAG_COEFFICIENT,
                DVec3::ZERO,
                DVec3::ZERO,
            );
        });
    }

    /// Executes parallel rotated-OBB broadphase followed by deterministic `(min_id, max_id)`
    /// narrowphase collision resolution between all bodies and optionally against `world`.
    pub fn step_collisions(
        &mut self,
        world: Option<&VoxelWorld>,
        material: CollisionMaterial,
    ) -> RegistryCollisionReport {
        let ids = self.sorted_ids();
        let mut report = RegistryCollisionReport::default();

        // 1. Parallel rotated-OBB broadphase across all bodies.
        let obbs: Vec<(u64, Option<BodyObb>)> = ids
            .par_iter()
            .map(|&id| (id, self.bodies.get(&id).and_then(VoxelBody::obb)))
            .collect();

        let mut candidate_pairs: Vec<(u64, u64)> = (0..obbs.len())
            .into_par_iter()
            .flat_map_iter(|i| {
                let (id_a, obb_a) = obbs[i];
                let obbs_ref = &obbs;
                ((i + 1)..obbs_ref.len()).filter_map(move |j| {
                    let (id_b, obb_b) = obbs_ref[j];
                    let (Some(oa), Some(ob)) = (obb_a, obb_b) else {
                        return None;
                    };
                    obb_sat_overlap(oa, ob).map(|_| (id_a.min(id_b), id_a.max(id_b)))
                })
            })
            .collect();
        candidate_pairs.sort_unstable();

        // 2. Deterministic `(min_id, max_id)` narrowphase & momentum-conserving impulse resolution.
        for (id_a, id_b) in candidate_pairs {
            let Some(mut body_a) = self.bodies.remove(&id_a) else {
                continue;
            };
            let Some(mut body_b) = self.bodies.remove(&id_b) else {
                self.bodies.insert(id_a, body_a);
                continue;
            };

            let contacts = detect_body_vs_body_contacts(&body_a, &body_b);
            if !contacts.is_empty() {
                let impulses =
                    resolve_body_vs_body_contacts(&mut body_a, &mut body_b, &contacts, material);
                report.body_pairs.push((id_a, id_b, impulses));
            }

            self.bodies.insert(id_a, body_a);
            self.bodies.insert(id_b, body_b);
        }

        // 3. Deterministic ascending-ID body-vs-world terrain narrowphase & resolution.
        if let Some(voxel_world) = world {
            for id in ids {
                if let Some(body) = self.bodies.get_mut(&id) {
                    let contacts = detect_body_vs_world_contacts(body, voxel_world);
                    if !contacts.is_empty() {
                        let impulses = resolve_body_vs_world_contacts(body, &contacts, material);
                        report.body_world.push((id, impulses));
                    }
                }
            }
        }

        report
    }
}

#[cfg(test)]
mod tests {
    use super::BodyRegistry;
    use crate::VoxelBody;

    #[test]
    fn insert_and_get_body() {
        let mut registry = BodyRegistry::new();
        registry.insert(VoxelBody::new(7));
        assert!(registry.contains(7));
        assert!(registry.get(7).is_some());
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.iter().count(), 1);
        assert!(registry.remove(7).is_some());
        assert!(!registry.contains(7));
    }
}
