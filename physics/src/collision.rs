//! Rotated OBB broadphase, voxel-level narrowphase, and momentum-conserving impulse resolution.

use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos, WorldPos};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::body::{BodyObb, VoxelBody, world_pos_center};
use crate::morton::chunk_morton_key;

/// Number of Projected Gauss-Seidel sequential impulse iterations per contact manifold.
const SOLVER_ITERATIONS: usize = 12;

/// Penetration slop in metres before positional depenetration engages.
const PENETRATION_SLOP_M: f64 = 1e-4;

/// Positional depenetration fraction applied per resolution call (`1.0` = full separation).
const DEPENETRATION_FACTOR: f64 = 0.8;

/// Closing speed threshold in `m/s` below which restitution is suppressed to prevent resting jitter.
const RESTITUTION_VELOCITY_THRESHOLD_M_S: f64 = 0.05;

/// Contact point and penetration geometry between two colliding solids (`A` and `B`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionContact {
    /// World-space contact point in metres.
    pub point: DVec3,
    /// Unit contact normal pointing from `A` toward `B` (separating `A` along `-normal`
    /// and `B` along `+normal`).
    pub normal: DVec3,
    /// Alias of `normal` retained for clarity with axis-aligned penetration code.
    pub penetration_axis: DVec3,
    /// Positive overlap depth along `normal` in metres.
    pub penetration_depth: f64,
    /// Body-local coordinate of the contacting voxel on body `A`, if applicable.
    pub voxel_a: Option<WorldPos>,
    /// Body-local (or world) coordinate of the contacting voxel on `B`, if applicable.
    pub voxel_b: Option<WorldPos>,
}

/// Surface restitution and Coulomb friction parameters for collision impulse resolution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CollisionMaterial {
    /// Coefficient of restitution `e ∈ [0, 1]` (`0` = perfectly inelastic, `1` = perfectly elastic).
    pub restitution: f64,
    /// Static Coulomb friction coefficient `μ_s >= 0`.
    pub static_friction: f64,
    /// Dynamic (kinetic) Coulomb friction coefficient `μ_d >= 0`.
    pub dynamic_friction: f64,
    /// Effective impact duration in seconds used to convert impulse (`N·s`) to peak stress (`Pa`).
    pub impact_duration_seconds: f64,
}

impl Default for CollisionMaterial {
    fn default() -> Self {
        Self {
            restitution: 0.2,
            static_friction: 0.5,
            dynamic_friction: 0.4,
            impact_duration_seconds: 1.0 / 60.0,
        }
    }
}

/// Resolved impulse magnitudes and estimated contact stress for one [`CollisionContact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionImpulseReport {
    /// Underlying geometric contact.
    pub contact: CollisionContact,
    /// Total applied normal impulse magnitude in `N·s`.
    pub normal_impulse_ns: f64,
    /// Total applied tangent friction impulse magnitude in `N·s`.
    pub tangent_impulse_ns: f64,
    /// Estimated normal impact stress `j_n / (dt · 1 m²)` in pascals (`Pa`).
    pub impact_stress_pa: f64,
}

/// Result of a 15-axis Separating Axis Theorem (SAT) overlap test between two OBBs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SatOverlap {
    /// Unit separating normal pointing from OBB `A` toward OBB `B`.
    pub normal: DVec3,
    /// Positive penetration depth in metres.
    pub depth: f64,
}

/// Tests whether two rotated [`BodyObb`]s overlap via exact 15-axis SAT.
///
/// Returns `Some(SatOverlap)` with the minimum penetration axis oriented from `a` toward `b`,
/// or `None` if a separating axis exists.
#[must_use]
pub fn obb_sat_overlap(a: BodyObb, b: BodyObb) -> Option<SatOverlap> {
    let rot_a = DMat3::from_quat(a.rotation.normalize());
    let rot_b = DMat3::from_quat(b.rotation.normalize());
    let axes_a = [rot_a.x_axis, rot_a.y_axis, rot_a.z_axis];
    let axes_b = [rot_b.x_axis, rot_b.y_axis, rot_b.z_axis];
    let delta = b.center - a.center;

    let mut best_depth = f64::INFINITY;
    let mut best_axis = DVec3::X;

    // 6 face axes (3 from A, 3 from B).
    for axis in axes_a.into_iter().chain(axes_b) {
        let overlap = axis_overlap(axis, delta, axes_a, a.half_extents, axes_b, b.half_extents)?;
        if overlap < best_depth {
            best_depth = overlap;
            best_axis = axis;
        }
    }

    // 9 edge-edge cross-product axes. Small relative tolerance favors face axes on ties.
    for ea in axes_a {
        for eb in axes_b {
            let cross = ea.cross(eb);
            let len_sq = cross.length_squared();
            if len_sq < 1e-12 {
                continue;
            }
            let axis = cross / len_sq.sqrt();
            let overlap =
                axis_overlap(axis, delta, axes_a, a.half_extents, axes_b, b.half_extents)?;
            if overlap + 1e-6 < best_depth {
                best_depth = overlap;
                best_axis = axis;
            }
        }
    }

    if best_axis.dot(delta) < 0.0 {
        best_axis = -best_axis;
    }

    Some(SatOverlap {
        normal: best_axis,
        depth: best_depth,
    })
}

#[inline]
fn axis_overlap(
    axis: DVec3,
    delta: DVec3,
    axes_a: [DVec3; 3],
    half_a: DVec3,
    axes_b: [DVec3; 3],
    half_b: DVec3,
) -> Option<f64> {
    let proj_a = axes_a[0].dot(axis).abs().mul_add(
        half_a.x,
        axes_a[1]
            .dot(axis)
            .abs()
            .mul_add(half_a.y, axes_a[2].dot(axis).abs() * half_a.z),
    );
    let proj_b = axes_b[0].dot(axis).abs().mul_add(
        half_b.x,
        axes_b[1]
            .dot(axis)
            .abs()
            .mul_add(half_b.y, axes_b[2].dot(axis).abs() * half_b.z),
    );
    let dist = delta.dot(axis).abs();
    let pen = (proj_a + proj_b) - dist;
    (pen > 0.0).then_some(pen)
}

/// Computes a compact 512-bit L1 (`4×4×4` sub-block) occupancy mask for a chunk.
fn chunk_subblock_mask(chunk: &ChunkData) -> [u64; 8] {
    let mut mask = [0u64; 8];
    for (index, &mat) in chunk.material.iter().enumerate() {
        if mat == 0 {
            continue;
        }
        let local = LocalPos::from_index(index);
        let root = usize::from(local.x >> 4)
            + (usize::from(local.y >> 4) << 1)
            + (usize::from(local.z >> 4) << 2);
        let leaf = usize::from((local.x & 15) >> 2)
            + (usize::from((local.y & 15) >> 2) << 2)
            + (usize::from((local.z & 15) >> 2) << 4);
        mask[root] |= 1u64 << leaf;
    }
    mask
}

/// Precomputed spatial context for body-vs-body rotated voxel narrowphase.
struct BodyPairNarrowphaseCtx<'a> {
    body_a: &'a VoxelBody,
    body_b: &'a VoxelBody,
    rot_a: DQuat,
    rot_b: DQuat,
    obb_b: BodyObb,
    b_min_grid: [i64; 3],
    b_max_grid: [i64; 3],
    voxel_a_half_in_b: DVec3,
}

/// Detects rotated voxel-level collision contacts between `body_a` and `body_b`.
///
/// Uses a three-level hierarchy:
/// 1. Rotated body OBB broadphase (15-axis SAT)
/// 2. Chunk OBB + `4×4×4` L1 sub-block occupancy culling
/// 3. Surface-voxel vs local-grid-neighborhood 15-axis unit-OBB SAT narrowphase
#[must_use]
pub fn detect_body_vs_body_contacts(
    body_a: &VoxelBody,
    body_b: &VoxelBody,
) -> Vec<CollisionContact> {
    let (Some(obb_a), Some(obb_b)) = (body_a.obb(), body_b.obb()) else {
        return Vec::new();
    };
    if obb_sat_overlap(obb_a, obb_b).is_none() {
        return Vec::new();
    }

    let Some((b_min, b_max)) = body_b.local_bounds() else {
        return Vec::new();
    };

    let rot_a = body_a.rotation.normalize();
    let rot_b = body_b.rotation.normalize();
    let rel_rot = DMat3::from_quat(rot_b.conjugate() * rot_a);
    let voxel_a_half_in_b = DVec3::new(
        (rel_rot.x_axis.x.abs() + rel_rot.y_axis.x.abs() + rel_rot.z_axis.x.abs()) * 0.5,
        (rel_rot.x_axis.y.abs() + rel_rot.y_axis.y.abs() + rel_rot.z_axis.y.abs()) * 0.5,
        (rel_rot.x_axis.z.abs() + rel_rot.y_axis.z.abs() + rel_rot.z_axis.z.abs()) * 0.5,
    );

    let ctx = BodyPairNarrowphaseCtx {
        body_a,
        body_b,
        rot_a,
        rot_b,
        obb_b,
        b_min_grid: [
            floor_to_i64(b_min.x),
            floor_to_i64(b_min.y),
            floor_to_i64(b_min.z),
        ],
        b_max_grid: [
            ceil_to_i64(b_max.x) - 1,
            ceil_to_i64(b_max.y) - 1,
            ceil_to_i64(b_max.z) - 1,
        ],
        voxel_a_half_in_b,
    };

    let mut chunks_a: Vec<(u128, ChunkCoord, &ChunkData)> = body_a
        .chunks
        .iter()
        .map(|(&coord, chunk)| (chunk_morton_key(coord), coord, chunk))
        .collect();
    chunks_a.sort_unstable_by_key(|(key, _, _)| *key);

    let mut contacts = Vec::new();
    let chunk_half = DVec3::splat(usize_to_f64(CHUNK_SIZE) * 0.5);

    for (_, coord_a, chunk_a) in chunks_a {
        let chunk_origin = coord_a.to_world_pos(LocalPos::new(0, 0, 0));
        let chunk_local_center = DVec3::new(
            i64_to_f64(chunk_origin.x) + chunk_half.x,
            i64_to_f64(chunk_origin.y) + chunk_half.y,
            i64_to_f64(chunk_origin.z) + chunk_half.z,
        );
        let chunk_obb_a = BodyObb {
            center: body_a.local_to_world(chunk_local_center),
            half_extents: chunk_half,
            rotation: rot_a,
        };
        if obb_sat_overlap(chunk_obb_a, obb_b).is_none() {
            continue;
        }

        let subblock_mask = chunk_subblock_mask(chunk_a);
        for (root, &word) in subblock_mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let leaf = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let base_x = ((root & 1) << 4) + ((leaf & 3) << 2);
                let base_y = (((root >> 1) & 1) << 4) + (((leaf >> 2) & 3) << 2);
                let base_z = (((root >> 2) & 1) << 4) + (((leaf >> 4) & 3) << 2);
                test_subblock_vs_body(
                    &ctx,
                    coord_a,
                    chunk_a,
                    chunk_origin,
                    [base_x, base_y, base_z],
                    &mut contacts,
                );
            }
        }
    }

    contacts
}

fn test_subblock_vs_body(
    ctx: &BodyPairNarrowphaseCtx<'_>,
    coord_a: ChunkCoord,
    chunk_a: &ChunkData,
    chunk_origin: WorldPos,
    base: [usize; 3],
    contacts: &mut Vec<CollisionContact>,
) {
    let sub_local_center = DVec3::new(
        i64_to_f64(chunk_origin.x) + usize_to_f64(base[0]) + 2.0,
        i64_to_f64(chunk_origin.y) + usize_to_f64(base[1]) + 2.0,
        i64_to_f64(chunk_origin.z) + usize_to_f64(base[2]) + 2.0,
    );
    let sub_obb = BodyObb {
        center: ctx.body_a.local_to_world(sub_local_center),
        half_extents: DVec3::splat(2.0),
        rotation: ctx.rot_a,
    };
    if obb_sat_overlap(sub_obb, ctx.obb_b).is_none() {
        return;
    }

    let half_voxel = DVec3::splat(0.5);
    for dz in 0..4usize {
        for dy in 0..4usize {
            for dx in 0..4usize {
                let local = LocalPos::new(
                    u8::try_from(base[0] + dx).unwrap_or(0),
                    u8::try_from(base[1] + dy).unwrap_or(0),
                    u8::try_from(base[2] + dz).unwrap_or(0),
                );
                if chunk_a.material[local.to_index()] == 0 {
                    continue;
                }
                let wp_a = coord_a.to_world_pos(local);
                if !is_surface_voxel(ctx.body_a, wp_a) {
                    continue;
                }

                let center_a_world = ctx.body_a.local_to_world(world_pos_center(wp_a));
                let center_a_in_b = ctx.body_b.world_to_local(center_a_world);

                let lo_x =
                    floor_to_i64(center_a_in_b.x - ctx.voxel_a_half_in_b.x).max(ctx.b_min_grid[0]);
                let hi_x =
                    floor_to_i64(center_a_in_b.x + ctx.voxel_a_half_in_b.x).min(ctx.b_max_grid[0]);
                let lo_y =
                    floor_to_i64(center_a_in_b.y - ctx.voxel_a_half_in_b.y).max(ctx.b_min_grid[1]);
                let hi_y =
                    floor_to_i64(center_a_in_b.y + ctx.voxel_a_half_in_b.y).min(ctx.b_max_grid[1]);
                let lo_z =
                    floor_to_i64(center_a_in_b.z - ctx.voxel_a_half_in_b.z).max(ctx.b_min_grid[2]);
                let hi_z =
                    floor_to_i64(center_a_in_b.z + ctx.voxel_a_half_in_b.z).min(ctx.b_max_grid[2]);

                if lo_x > hi_x || lo_y > hi_y || lo_z > hi_z {
                    continue;
                }

                let vox_obb_a = BodyObb {
                    center: center_a_world,
                    half_extents: half_voxel,
                    rotation: ctx.rot_a,
                };

                for zb in lo_z..=hi_z {
                    for yb in lo_y..=hi_y {
                        for xb in lo_x..=hi_x {
                            let wp_b = WorldPos {
                                x: xb,
                                y: yb,
                                z: zb,
                            };
                            if !ctx.body_b.has_solid_voxel(wp_b) {
                                continue;
                            }
                            let voxel_b_center = ctx.body_b.local_to_world(world_pos_center(wp_b));
                            let vox_obb_b = BodyObb {
                                center: voxel_b_center,
                                half_extents: half_voxel,
                                rotation: ctx.rot_b,
                            };
                            if let Some(sat) = obb_sat_overlap(vox_obb_a, vox_obb_b) {
                                let point = compute_obb_contact_point(
                                    vox_obb_a, vox_obb_b, sat.normal, sat.depth,
                                );
                                contacts.push(CollisionContact {
                                    point,
                                    normal: sat.normal,
                                    penetration_axis: sat.normal,
                                    penetration_depth: sat.depth,
                                    voxel_a: Some(wp_a),
                                    voxel_b: Some(wp_b),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Detects rotated voxel-level collision contacts between `body` (`A`) and static solid terrain
/// voxels in `world` (`B`).
///
/// Contact normals point from `body` toward the colliding world voxel so moving `body` along
/// `-normal` separates it from terrain.
#[must_use]
pub fn detect_body_vs_world_contacts(
    body: &VoxelBody,
    world: &VoxelWorld,
) -> Vec<CollisionContact> {
    if body.chunks.is_empty() || world.is_empty() {
        return Vec::new();
    }

    let rot = body.rotation.normalize();
    let rot_mat = DMat3::from_quat(rot);
    let half_voxel = DVec3::splat(0.5);
    let rotated_voxel_half_world = DVec3::new(
        (rot_mat.x_axis.x.abs() + rot_mat.y_axis.x.abs() + rot_mat.z_axis.x.abs()) * 0.5,
        (rot_mat.x_axis.y.abs() + rot_mat.y_axis.y.abs() + rot_mat.z_axis.y.abs()) * 0.5,
        (rot_mat.x_axis.z.abs() + rot_mat.y_axis.z.abs() + rot_mat.z_axis.z.abs()) * 0.5,
    );

    let mut contacts = Vec::new();

    for sv in body.surface_voxels() {
        let wp_a = sv.local_pos;
        let center_a_world = body.local_to_world(world_pos_center(wp_a));
        let lo_x = floor_to_i64(center_a_world.x - rotated_voxel_half_world.x);
        let hi_x = floor_to_i64(center_a_world.x + rotated_voxel_half_world.x);
        let lo_y = floor_to_i64(center_a_world.y - rotated_voxel_half_world.y);
        let hi_y = floor_to_i64(center_a_world.y + rotated_voxel_half_world.y);
        let lo_z = floor_to_i64(center_a_world.z - rotated_voxel_half_world.z);
        let hi_z = floor_to_i64(center_a_world.z + rotated_voxel_half_world.z);

        let vox_obb_a = BodyObb {
            center: center_a_world,
            half_extents: half_voxel,
            rotation: rot,
        };

        for wz in lo_z..=hi_z {
            for wy in lo_y..=hi_y {
                for wx in lo_x..=hi_x {
                    let wp_w = WorldPos {
                        x: wx,
                        y: wy,
                        z: wz,
                    };
                    if world.get_voxel(wp_w).material == 0 {
                        continue;
                    }
                    let vox_obb_w = BodyObb {
                        center: world_pos_center(wp_w),
                        half_extents: half_voxel,
                        rotation: DQuat::IDENTITY,
                    };
                    if let Some(sat) = obb_sat_overlap(vox_obb_a, vox_obb_w) {
                        let point =
                            compute_obb_contact_point(vox_obb_a, vox_obb_w, sat.normal, sat.depth);
                        contacts.push(CollisionContact {
                            point,
                            normal: sat.normal,
                            penetration_axis: sat.normal,
                            penetration_depth: sat.depth,
                            voxel_a: Some(wp_a),
                            voxel_b: Some(wp_w),
                        });
                    }
                }
            }
        }
    }

    contacts
}

/// Resolves velocity impulses for a contact manifold between two dynamic bodies via
/// Projected Gauss-Seidel sequential impulses with restitution and Coulomb friction,
/// without modifying body positions.
///
/// Strictly conserves total linear momentum and total angular momentum about any world origin
/// to floating-point precision.
pub fn resolve_body_vs_body_impulses(
    body_a: &mut VoxelBody,
    body_b: &mut VoxelBody,
    contacts: &[CollisionContact],
    material: CollisionMaterial,
) -> Vec<CollisionImpulseReport> {
    if contacts.is_empty() || (body_a.mass <= 0.0 && body_b.mass <= 0.0) {
        return Vec::new();
    }

    let inv_mass_a = if body_a.mass > 0.0 {
        1.0 / body_a.mass
    } else {
        0.0
    };
    let inv_mass_b = if body_b.mass > 0.0 {
        1.0 / body_b.mass
    } else {
        0.0
    };
    if inv_mass_a + inv_mass_b <= 0.0 {
        return Vec::new();
    }

    let inv_i_a = body_a.world_inverse_inertia_tensor();
    let inv_i_b = body_b.world_inverse_inertia_tensor();
    let com_a = body_a.world_center_of_mass();
    let com_b = body_b.world_center_of_mass();

    let (normal_impulses, tangent_impulses) = solve_pgs_manifold(
        &mut body_a.velocity,
        &mut body_a.angular_velocity,
        com_a,
        inv_mass_a,
        inv_i_a,
        &mut body_b.velocity,
        &mut body_b.angular_velocity,
        com_b,
        inv_mass_b,
        inv_i_b,
        contacts,
        material,
    );

    build_impulse_reports(contacts, &normal_impulses, &tangent_impulses, material)
}

/// Resolves a contact manifold between two dynamic bodies via Projected Gauss-Seidel
/// sequential impulses with restitution, Coulomb friction, and mass-weighted depenetration.
///
/// Conserves total linear momentum and system center of mass across the full step, and
/// conserves total angular momentum exactly during the impulse phase.
pub fn resolve_body_vs_body_contacts(
    body_a: &mut VoxelBody,
    body_b: &mut VoxelBody,
    contacts: &[CollisionContact],
    material: CollisionMaterial,
) -> Vec<CollisionImpulseReport> {
    let reports = resolve_body_vs_body_impulses(body_a, body_b, contacts, material);
    if reports.is_empty() {
        return reports;
    }

    let inv_mass_a = if body_a.mass > 0.0 {
        1.0 / body_a.mass
    } else {
        0.0
    };
    let inv_mass_b = if body_b.mass > 0.0 {
        1.0 / body_b.mass
    } else {
        0.0
    };
    let total_inv_mass = inv_mass_a + inv_mass_b;

    if total_inv_mass > 0.0
        && let Some(deepest) = contacts
            .iter()
            .max_by(|a, b| a.penetration_depth.total_cmp(&b.penetration_depth))
    {
        let corr_depth = (deepest.penetration_depth - PENETRATION_SLOP_M).max(0.0);
        if corr_depth > 0.0 {
            let corr = deepest.normal * (corr_depth * DEPENETRATION_FACTOR / total_inv_mass);
            body_a.position -= corr * inv_mass_a;
            body_b.position += corr * inv_mass_b;
        }
    }

    reports
}

/// Resolves a contact manifold between a dynamic [`VoxelBody`] (`A`) and static world terrain (`B`).
pub fn resolve_body_vs_world_contacts(
    body: &mut VoxelBody,
    contacts: &[CollisionContact],
    material: CollisionMaterial,
) -> Vec<CollisionImpulseReport> {
    if contacts.is_empty() || body.mass <= 0.0 {
        return Vec::new();
    }

    let inv_mass = 1.0 / body.mass;
    let inv_i = body.world_inverse_inertia_tensor();
    let com = body.world_center_of_mass();
    let mut static_vel = DVec3::ZERO;
    let mut static_omega = DVec3::ZERO;

    let (normal_impulses, tangent_impulses) = solve_pgs_manifold(
        &mut body.velocity,
        &mut body.angular_velocity,
        com,
        inv_mass,
        inv_i,
        &mut static_vel,
        &mut static_omega,
        DVec3::ZERO,
        0.0,
        DMat3::ZERO,
        contacts,
        material,
    );

    if let Some(deepest) = contacts
        .iter()
        .max_by(|a, b| a.penetration_depth.total_cmp(&b.penetration_depth))
    {
        let corr_depth = (deepest.penetration_depth - PENETRATION_SLOP_M).max(0.0);
        if corr_depth > 0.0 {
            body.position -= deepest.normal * (corr_depth * DEPENETRATION_FACTOR);
        }
    }

    build_impulse_reports(contacts, &normal_impulses, &tangent_impulses, material)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_pgs_manifold(
    vel_a: &mut DVec3,
    omega_a: &mut DVec3,
    com_a: DVec3,
    inv_mass_a: f64,
    inv_i_a: DMat3,
    vel_b: &mut DVec3,
    omega_b: &mut DVec3,
    com_b: DVec3,
    inv_mass_b: f64,
    inv_i_b: DMat3,
    contacts: &[CollisionContact],
    material: CollisionMaterial,
) -> (Vec<f64>, Vec<DVec3>) {
    let restitution = material.restitution.clamp(0.0, 1.0);
    let mu_static = material.static_friction.max(0.0);
    let mu_dynamic = material.dynamic_friction.max(0.0);

    let count = contacts.len();
    let mut normal_impulses = vec![0.0_f64; count];
    let mut tangent_impulses = vec![DVec3::ZERO; count];

    let initial_ke = pair_kinetic_energy(
        *vel_a, *omega_a, inv_mass_a, inv_i_a, *vel_b, *omega_b, inv_mass_b, inv_i_b,
    );

    // Record which contacts exceeded the restitution closing-speed threshold initially.
    let eligible_for_bounce: Vec<bool> = contacts
        .iter()
        .map(|c| {
            let r_a = c.point - com_a;
            let r_b = c.point - com_b;
            let v_rel = (*vel_b + omega_b.cross(r_b)) - (*vel_a + omega_a.cross(r_a));
            v_rel.dot(c.normal) < -RESTITUTION_VELOCITY_THRESHOLD_M_S
        })
        .collect();

    // Phase 1: Inelastic compression + Coulomb friction via Projected Gauss-Seidel.
    // Guarantees strictly non-increasing kinetic energy across arbitrary multi-contact manifolds.
    let iterations = if count == 1 { 1 } else { SOLVER_ITERATIONS };
    for _ in 0..iterations {
        for (idx, c) in contacts.iter().enumerate() {
            let n = c.normal;
            let r_a = c.point - com_a;
            let r_b = c.point - com_b;

            let v_rel = (*vel_b + omega_b.cross(r_b)) - (*vel_a + omega_a.cross(r_a));
            let vn = v_rel.dot(n);
            let k_n = effective_mass_denom(inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b, n);
            if k_n > 1e-15 {
                let delta_jn = -vn / k_n;
                let next_jn = (normal_impulses[idx] + delta_jn).max(0.0);
                let applied_jn = next_jn - normal_impulses[idx];
                normal_impulses[idx] = next_jn;

                let impulse_n = n * applied_jn;
                *vel_a -= impulse_n * inv_mass_a;
                *omega_a -= inv_i_a * r_a.cross(impulse_n);
                *vel_b += impulse_n * inv_mass_b;
                *omega_b += inv_i_b * r_b.cross(impulse_n);
            }

            if (mu_static > 0.0 || mu_dynamic > 0.0) && normal_impulses[idx] > 0.0 {
                let v_rel_after = (*vel_b + omega_b.cross(r_b)) - (*vel_a + omega_a.cross(r_a));
                let v_t = v_rel_after - n * v_rel_after.dot(n);
                let vt_len = v_t.length();
                if vt_len > 1e-12 {
                    let t_dir = v_t / vt_len;
                    let k_t = effective_mass_denom(
                        inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b, t_dir,
                    );
                    if k_t > 1e-15 {
                        let delta_jt = -vt_len / k_t;
                        let candidate = tangent_impulses[idx] + t_dir * delta_jt;
                        let cand_len = candidate.length();
                        let max_static = mu_static * normal_impulses[idx];
                        let clamped = if cand_len <= max_static {
                            candidate
                        } else if cand_len > 1e-15 {
                            candidate * (mu_dynamic * normal_impulses[idx] / cand_len)
                        } else {
                            DVec3::ZERO
                        };
                        let applied_jt = clamped - tangent_impulses[idx];
                        tangent_impulses[idx] = clamped;

                        *vel_a -= applied_jt * inv_mass_a;
                        *omega_a -= inv_i_a * r_a.cross(applied_jt);
                        *vel_b += applied_jt * inv_mass_b;
                        *omega_b += inv_i_b * r_b.cross(applied_jt);
                    }
                }
            }
        }
    }

    // Phase 2: Poisson restitution with Stronge energetic bound.
    // Applies proportional rebound impulses `e * J_comp` across eligible contacts, scaling
    // uniformly if coupled non-parallel contacts would otherwise exceed `initial_ke`.
    if restitution > 0.0 {
        let mut d_vel_a = DVec3::ZERO;
        let mut d_omega_a = DVec3::ZERO;
        let mut d_vel_b = DVec3::ZERO;
        let mut d_omega_b = DVec3::ZERO;
        let mut rebound_jn = vec![0.0_f64; count];

        for (idx, c) in contacts.iter().enumerate() {
            if !eligible_for_bounce[idx] || normal_impulses[idx] <= 0.0 {
                continue;
            }
            let jr = restitution * normal_impulses[idx];
            rebound_jn[idx] = jr;
            let impulse = c.normal * jr;
            let r_a = c.point - com_a;
            let r_b = c.point - com_b;
            d_vel_a -= impulse * inv_mass_a;
            d_omega_a -= inv_i_a * r_a.cross(impulse);
            d_vel_b += impulse * inv_mass_b;
            d_omega_b += inv_i_b * r_b.cross(impulse);
        }

        let cand_ke = pair_kinetic_energy(
            *vel_a + d_vel_a,
            *omega_a + d_omega_a,
            inv_mass_a,
            inv_i_a,
            *vel_b + d_vel_b,
            *omega_b + d_omega_b,
            inv_mass_b,
            inv_i_b,
        );

        let scale = if cand_ke <= initial_ke + 1e-12 {
            1.0
        } else {
            // Bisect alpha in [0, 1] for exact energetic bound KE(v_comp + alpha * dv) <= initial_ke.
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            for _ in 0..32 {
                let mid = f64::midpoint(lo, hi);
                let mid_ke = pair_kinetic_energy(
                    *vel_a + d_vel_a * mid,
                    *omega_a + d_omega_a * mid,
                    inv_mass_a,
                    inv_i_a,
                    *vel_b + d_vel_b * mid,
                    *omega_b + d_omega_b * mid,
                    inv_mass_b,
                    inv_i_b,
                );
                if mid_ke <= initial_ke {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        if scale > 0.0 {
            *vel_a += d_vel_a * scale;
            *omega_a += d_omega_a * scale;
            *vel_b += d_vel_b * scale;
            *omega_b += d_omega_b * scale;
            for idx in 0..count {
                normal_impulses[idx] = rebound_jn[idx].mul_add(scale, normal_impulses[idx]);
            }
        }
    }

    (normal_impulses, tangent_impulses)
}

#[allow(clippy::too_many_arguments)]
fn pair_kinetic_energy(
    vel_a: DVec3,
    omega_a: DVec3,
    inv_mass_a: f64,
    inv_i_a: DMat3,
    vel_b: DVec3,
    omega_b: DVec3,
    inv_mass_b: f64,
    inv_i_b: DMat3,
) -> f64 {
    let ke_lin_a = if inv_mass_a > 0.0 {
        0.5 * vel_a.length_squared() / inv_mass_a
    } else {
        0.0
    };
    let ke_lin_b = if inv_mass_b > 0.0 {
        0.5 * vel_b.length_squared() / inv_mass_b
    } else {
        0.0
    };
    let ke_rot_a = rotational_ke_from_inv_inertia(omega_a, inv_i_a);
    let ke_rot_b = rotational_ke_from_inv_inertia(omega_b, inv_i_b);
    ke_lin_a + ke_lin_b + ke_rot_a + ke_rot_b
}

fn rotational_ke_from_inv_inertia(omega: DVec3, inv_i: DMat3) -> f64 {
    let det = inv_i.determinant();
    if !det.is_finite() || det <= 1e-24 {
        return 0.0;
    }
    0.5 * omega.dot(inv_i.inverse() * omega)
}

fn build_impulse_reports(
    contacts: &[CollisionContact],
    normal_impulses: &[f64],
    tangent_impulses: &[DVec3],
    material: CollisionMaterial,
) -> Vec<CollisionImpulseReport> {
    let dt_impact = material.impact_duration_seconds.max(1e-6);
    contacts
        .iter()
        .enumerate()
        .map(|(idx, &contact)| {
            let j_n = normal_impulses[idx];
            CollisionImpulseReport {
                contact,
                normal_impulse_ns: j_n,
                tangent_impulse_ns: tangent_impulses[idx].length(),
                impact_stress_pa: j_n / dt_impact,
            }
        })
        .collect()
}

#[inline]
fn effective_mass_denom(
    inv_mass_a: f64,
    inv_i_a: DMat3,
    r_a: DVec3,
    inv_mass_b: f64,
    inv_i_b: DMat3,
    r_b: DVec3,
    dir: DVec3,
) -> f64 {
    let ang_a = (inv_i_a * r_a.cross(dir)).cross(r_a).dot(dir);
    let ang_b = (inv_i_b * r_b.cross(dir)).cross(r_b).dot(dir);
    inv_mass_a + inv_mass_b + ang_a + ang_b
}

#[inline]
fn is_surface_voxel(body: &VoxelBody, wp: WorldPos) -> bool {
    !body.has_solid_voxel(WorldPos {
        x: wp.x + 1,
        y: wp.y,
        z: wp.z,
    }) || !body.has_solid_voxel(WorldPos {
        x: wp.x - 1,
        y: wp.y,
        z: wp.z,
    }) || !body.has_solid_voxel(WorldPos {
        x: wp.x,
        y: wp.y + 1,
        z: wp.z,
    }) || !body.has_solid_voxel(WorldPos {
        x: wp.x,
        y: wp.y - 1,
        z: wp.z,
    }) || !body.has_solid_voxel(WorldPos {
        x: wp.x,
        y: wp.y,
        z: wp.z + 1,
    }) || !body.has_solid_voxel(WorldPos {
        x: wp.x,
        y: wp.y,
        z: wp.z - 1,
    })
}

/// Computes an accurate world-space contact point for two overlapping OBBs along `normal`.
fn compute_obb_contact_point(obb_a: BodyObb, obb_b: BodyObb, normal: DVec3, depth: f64) -> DVec3 {
    let support_a = obb_support_vertices(obb_a, normal);
    let support_b = obb_support_vertices(obb_b, -normal);

    if support_a.len() == 1 {
        return support_a[0] - normal * (0.5 * depth);
    }
    if support_b.len() == 1 {
        return support_b[0] + normal * (0.5 * depth);
    }
    if support_a.len() == 2 && support_b.len() == 2 {
        let (pa, pb) =
            closest_points_on_segments(support_a[0], support_a[1], support_b[0], support_b[1]);
        return (pa + pb) * 0.5;
    }

    let (tangent_u, tangent_v) = orthonormal_basis(normal);
    let avg_a = average_points(&support_a);
    let avg_b = average_points(&support_b);
    let plane_origin = (avg_a + avg_b) * 0.5;

    let poly_a = project_and_sort_ccw(&support_a, plane_origin, tangent_u, tangent_v);
    let poly_b = project_and_sort_ccw(&support_b, plane_origin, tangent_u, tangent_v);

    let clipped = if poly_b.len() >= 3 {
        clip_polygon_2d(&poly_a, &poly_b)
    } else {
        poly_a
    };

    if !clipped.is_empty() {
        let mut cx = 0.0;
        let mut cy = 0.0;
        for &(x, y) in &clipped {
            cx += x;
            cy += y;
        }
        let inv = 1.0 / usize_to_f64(clipped.len());
        return plane_origin + tangent_u * (cx * inv) + tangent_v * (cy * inv);
    }

    plane_origin
}

fn obb_support_vertices(obb: BodyObb, direction: DVec3) -> Vec<DVec3> {
    let rot = DMat3::from_quat(obb.rotation.normalize());
    let ax = rot.x_axis * obb.half_extents.x;
    let ay = rot.y_axis * obb.half_extents.y;
    let az = rot.z_axis * obb.half_extents.z;

    let mut corners = [DVec3::ZERO; 8];
    let mut dots = [0.0_f64; 8];
    let mut max_dot = f64::NEG_INFINITY;
    let mut idx = 0;

    for sx in [-1.0_f64, 1.0] {
        for sy in [-1.0_f64, 1.0] {
            for sz in [-1.0_f64, 1.0] {
                let p = obb.center + ax * sx + ay * sy + az * sz;
                let d = p.dot(direction);
                corners[idx] = p;
                dots[idx] = d;
                if d > max_dot {
                    max_dot = d;
                }
                idx += 1;
            }
        }
    }

    let mut result = Vec::with_capacity(4);
    for i in 0..8 {
        if max_dot - dots[i] <= 1e-5 {
            result.push(corners[i]);
        }
    }
    result
}

fn average_points(points: &[DVec3]) -> DVec3 {
    if points.is_empty() {
        return DVec3::ZERO;
    }
    let sum: DVec3 = points.iter().copied().sum();
    sum / usize_to_f64(points.len())
}

fn orthonormal_basis(normal: DVec3) -> (DVec3, DVec3) {
    let helper = if normal.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let u = normal.cross(helper).normalize();
    let v = normal.cross(u).normalize();
    (u, v)
}

fn project_and_sort_ccw(points: &[DVec3], origin: DVec3, u: DVec3, v: DVec3) -> Vec<(f64, f64)> {
    let mut pts: Vec<(f64, f64)> = points
        .iter()
        .map(|&p| {
            let rel = p - origin;
            (rel.dot(u), rel.dot(v))
        })
        .collect();
    if pts.len() <= 2 {
        return pts;
    }
    let inv = 1.0 / usize_to_f64(pts.len());
    let cx = pts.iter().map(|p| p.0).sum::<f64>() * inv;
    let cy = pts.iter().map(|p| p.1).sum::<f64>() * inv;
    pts.sort_by(|a, b| {
        let ang_a = (a.1 - cy).atan2(a.0 - cx);
        let ang_b = (b.1 - cy).atan2(b.0 - cx);
        ang_a.total_cmp(&ang_b)
    });
    pts
}

fn clip_polygon_2d(subject: &[(f64, f64)], clipper_ccw: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut output = subject.to_vec();
    let m = clipper_ccw.len();
    for i in 0..m {
        if output.is_empty() {
            break;
        }
        let a = clipper_ccw[i];
        let b = clipper_ccw[(i + 1) % m];
        let input = std::mem::take(&mut output);
        let len = input.len();
        for j in 0..len {
            let curr = input[j];
            let prev = input[(j + len - 1) % len];
            let curr_in = cross_2d(a, b, curr) >= -1e-9;
            let prev_in = cross_2d(a, b, prev) >= -1e-9;
            if curr_in {
                if !prev_in && let Some(inter) = line_intersect_2d(prev, curr, a, b) {
                    output.push(inter);
                }
                output.push(curr);
            } else if prev_in && let Some(inter) = line_intersect_2d(prev, curr, a, b) {
                output.push(inter);
            }
        }
    }
    output
}

#[inline]
fn cross_2d(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> f64 {
    (b.0 - a.0).mul_add(p.1 - a.1, -((b.1 - a.1) * (p.0 - a.0)))
}

fn line_intersect_2d(
    p1: (f64, f64),
    p2: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
) -> Option<(f64, f64)> {
    let d1 = (p2.0 - p1.0, p2.1 - p1.1);
    let d2 = (b.0 - a.0, b.1 - a.1);
    let denom = d1.0.mul_add(d2.1, -(d1.1 * d2.0));
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = (a.0 - p1.0).mul_add(d2.1, -((a.1 - p1.1) * d2.0)) / denom;
    Some((t.mul_add(d1.0, p1.0), t.mul_add(d1.1, p1.1)))
}

fn closest_points_on_segments(p1: DVec3, p2: DVec3, q1: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let seg1 = p2 - p1;
    let seg2 = q2 - q1;
    let offset = p1 - q1;
    let len_sq_1 = seg1.length_squared();
    let len_sq_2 = seg2.length_squared();
    let proj_2 = seg2.dot(offset);

    let (param_s, param_t) = if len_sq_1 <= 1e-12 && len_sq_2 <= 1e-12 {
        (0.0, 0.0)
    } else if len_sq_1 <= 1e-12 {
        (0.0, (proj_2 / len_sq_2).clamp(0.0, 1.0))
    } else {
        let proj_1 = seg1.dot(offset);
        if len_sq_2 <= 1e-12 {
            ((-proj_1 / len_sq_1).clamp(0.0, 1.0), 0.0)
        } else {
            let dot_12 = seg1.dot(seg2);
            let denom = len_sq_1.mul_add(len_sq_2, -(dot_12 * dot_12));
            let mut s_val = if denom.abs() > 1e-12 {
                (dot_12.mul_add(proj_2, -(proj_1 * len_sq_2)) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t_nom = dot_12.mul_add(s_val, proj_2);
            let t_val = if t_nom < 0.0 {
                s_val = (-proj_1 / len_sq_1).clamp(0.0, 1.0);
                0.0
            } else if t_nom > len_sq_2 {
                s_val = ((dot_12 - proj_1) / len_sq_1).clamp(0.0, 1.0);
                1.0
            } else {
                t_nom / len_sq_2
            };
            (s_val, t_val)
        }
    };

    (p1 + seg1 * param_s, q1 + seg2 * param_t)
}

#[inline]
#[allow(clippy::cast_precision_loss)]
const fn i64_to_f64(value: i64) -> f64 {
    value as f64
}

#[inline]
#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn floor_to_i64(value: f64) -> i64 {
    value.floor() as i64
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn ceil_to_i64(value: f64) -> i64 {
    value.ceil() as i64
}
