//! Exact mass, center-of-mass, and 3x3 inertia tensor computation for voxel chunks and bodies.

use std::collections::HashMap;
use std::hash::BuildHasher;

use glam::{DMat3, DVec3};
use rayon::prelude::*;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::ChunkData;

use crate::morton::{chunk_morton_key, local_morton_decode};

/// Edge length of one voxel in metres (SI).
pub const VOXEL_EDGE_M: f64 = 1.0;

/// Volume of one voxel in cubic metres (SI).
pub const VOXEL_VOLUME_M3: f64 = VOXEL_EDGE_M * VOXEL_EDGE_M * VOXEL_EDGE_M;

/// Cached rigid-body mass properties in SI units (`kg`, `m`, `kg·m²`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassProperties {
    /// Total mass in kilograms.
    pub mass: f64,
    /// Body-local center of mass in metres.
    pub center_of_mass: DVec3,
    /// Body-local 3x3 symmetric inertia tensor about `center_of_mass` in `kg·m²`.
    pub inertia_tensor: DMat3,
}

impl Default for MassProperties {
    fn default() -> Self {
        Self {
            mass: 0.0,
            center_of_mass: DVec3::ZERO,
            inertia_tensor: DMat3::ZERO,
        }
    }
}

impl MassProperties {
    /// Returns the inverse of `inertia_tensor`, or [`DMat3::ZERO`] when mass is zero
    /// or the tensor is singular.
    #[must_use]
    pub fn inverse_inertia_tensor(&self) -> DMat3 {
        if self.mass <= 0.0 {
            return DMat3::ZERO;
        }
        let det = self.inertia_tensor.determinant();
        if !det.is_finite() || det <= 1e-15 {
            return DMat3::ZERO;
        }
        symmetrize(self.inertia_tensor.inverse())
    }
}

/// Intrinsic inertia tensor of a single solid cube voxel (`L = 1 m`) about its own center:
/// `(1 / 6) · m · L² · I₃`.
#[must_use]
pub fn voxel_self_inertia(mass: f64) -> DMat3 {
    let diag = (1.0 / 6.0) * mass * VOXEL_EDGE_M * VOXEL_EDGE_M;
    DMat3::from_diagonal(DVec3::splat(diag))
}

/// Steiner parallel-axis shift `m · (|d|² · I₃ - d ⊗ d)` for shifting a mass `m` by offset `d`.
#[must_use]
pub fn point_mass_inertia(mass: f64, offset: DVec3) -> DMat3 {
    let distance_sq = offset.length_squared();
    let diagonal = DMat3::from_diagonal(DVec3::splat(distance_sq));
    let outer = DMat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
    (diagonal - outer) * mass
}

/// Computes exact mass properties for a single chunk in deterministic local Morton order,
/// including each voxel's `(1/6) · m · L² · I₃` cube self-inertia and parallel-axis offset.
///
/// # Panics
///
/// Panics if a chunk contains a material ID absent from `materials`.
#[must_use]
pub fn accumulate_chunk_mass(chunk: &ChunkData, materials: &MaterialRegistry) -> MassProperties {
    let mut mass = 0.0_f64;
    let mut weighted_pos = DVec3::ZERO;

    for morton in 0..CHUNK_VOLUME {
        let local = local_morton_decode(u16::try_from(morton).expect("chunk volume fits u16"));
        let material_id = chunk.material[local.to_index()];
        if material_id == 0 {
            continue;
        }
        let voxel_mass = f64::from(materials[material_id].density) * VOXEL_VOLUME_M3;
        if voxel_mass <= 0.0 {
            continue;
        }
        let pos = voxel_center(chunk.coord(), local);
        mass += voxel_mass;
        weighted_pos += pos * voxel_mass;
    }

    if mass <= 0.0 {
        return MassProperties::default();
    }

    let center_of_mass = weighted_pos / mass;
    let mut inertia_tensor = DMat3::ZERO;

    for morton in 0..CHUNK_VOLUME {
        let local = local_morton_decode(u16::try_from(morton).expect("chunk volume fits u16"));
        let material_id = chunk.material[local.to_index()];
        if material_id == 0 {
            continue;
        }
        let voxel_mass = f64::from(materials[material_id].density) * VOXEL_VOLUME_M3;
        if voxel_mass <= 0.0 {
            continue;
        }
        let offset = voxel_center(chunk.coord(), local) - center_of_mass;
        inertia_tensor += voxel_self_inertia(voxel_mass) + point_mass_inertia(voxel_mass, offset);
    }

    MassProperties {
        mass,
        center_of_mass,
        inertia_tensor: symmetrize(inertia_tensor),
    }
}

/// Computes exact mass properties across multiple chunks via two-pass Steiner parallel-axis
/// theorem in deterministic sign-biased chunk Morton order.
///
/// Individual chunks are accumulated in parallel via `rayon`, and the resulting per-chunk
/// tensors are shifted and reduced sequentially in sorted Morton order so floating-point
/// summation is bitwise-identical across any thread count.
///
/// # Panics
///
/// Panics if any chunk contains a material ID absent from `materials`.
#[must_use]
pub fn accumulate_chunks_mass<S: BuildHasher>(
    chunks: &HashMap<ChunkCoord, ChunkData, S>,
    materials: &MaterialRegistry,
) -> MassProperties {
    if chunks.is_empty() {
        return MassProperties::default();
    }

    let mut ordered: Vec<(u128, &ChunkData)> = chunks
        .iter()
        .map(|(&coord, chunk)| (chunk_morton_key(coord), chunk))
        .collect();
    ordered.sort_unstable_by_key(|(key, _)| *key);

    let per_chunk: Vec<MassProperties> = ordered
        .par_iter()
        .map(|(_, chunk)| accumulate_chunk_mass(chunk, materials))
        .collect();

    let mut total_mass = 0.0_f64;
    let mut weighted_center = DVec3::ZERO;
    for props in &per_chunk {
        if props.mass > 0.0 {
            total_mass += props.mass;
            weighted_center += props.center_of_mass * props.mass;
        }
    }

    if total_mass <= 0.0 {
        return MassProperties::default();
    }

    let center_of_mass = weighted_center / total_mass;
    let mut total_inertia = DMat3::ZERO;
    for props in &per_chunk {
        if props.mass > 0.0 {
            let shift = props.center_of_mass - center_of_mass;
            total_inertia += props.inertia_tensor + point_mass_inertia(props.mass, shift);
        }
    }

    MassProperties {
        mass: total_mass,
        center_of_mass,
        inertia_tensor: symmetrize(total_inertia),
    }
}

#[inline]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn voxel_center(coord: ChunkCoord, local: LocalPos) -> DVec3 {
    let world = coord.to_world_pos(local);
    DVec3::new(
        world.x as f64 + 0.5,
        world.y as f64 + 0.5,
        world.z as f64 + 0.5,
    )
}

#[inline]
pub(crate) const fn symmetrize(m: DMat3) -> DMat3 {
    let xy = f64::midpoint(m.x_axis.y, m.y_axis.x);
    let xz = f64::midpoint(m.x_axis.z, m.z_axis.x);
    let yz = f64::midpoint(m.y_axis.z, m.z_axis.y);
    DMat3::from_cols(
        DVec3::new(m.x_axis.x, xy, xz),
        DVec3::new(xy, m.y_axis.y, yz),
        DVec3::new(xz, yz, m.z_axis.z),
    )
}

#[cfg(test)]
mod tests {
    use glam::DVec3;
    use rustc_hash::FxHashMap;

    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_voxel::ChunkData;

    use super::{accumulate_chunk_mass, accumulate_chunks_mass};

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    #[test]
    fn vacuum_chunk_has_zero_mass() {
        let materials = test_materials();
        let chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        let props = accumulate_chunk_mass(&chunk, &materials);
        assert_eq!(props.mass, 0.0);
        assert_eq!(props.inertia_tensor.determinant(), 0.0);
    }

    #[test]
    fn single_voxel_has_exact_cube_self_inertia() {
        let materials = test_materials();
        let stone = materials.id_of("stone").expect("stone material");
        let rho = f64::from(materials[stone].density);

        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.material[LocalPos::new(3, 4, 5).to_index()] = stone;

        let props = accumulate_chunk_mass(&chunk, &materials);
        assert!((props.mass - rho).abs() < 1e-12);
        assert!((props.center_of_mass - DVec3::new(3.5, 4.5, 5.5)).length() < 1e-12);

        let expected = rho / 6.0;
        assert!((props.inertia_tensor.x_axis.x - expected).abs() < 1e-12);
        assert!((props.inertia_tensor.y_axis.y - expected).abs() < 1e-12);
        assert!((props.inertia_tensor.z_axis.z - expected).abs() < 1e-12);
        assert!(props.inertia_tensor.x_axis.y.abs() < 1e-12);
        assert!(props.inertia_tensor.x_axis.z.abs() < 1e-12);
        assert!(props.inertia_tensor.y_axis.z.abs() < 1e-12);
        assert!(props.inertia_tensor.determinant() > 0.0);
        assert!(
            (props.inertia_tensor * props.inverse_inertia_tensor() - glam::DMat3::IDENTITY)
                .abs_diff_eq(glam::DMat3::ZERO, 1e-12)
        );
    }

    #[test]
    fn solid_prism_matches_analytical_continuous_inertia() {
        let materials = test_materials();
        let iron = materials.id_of("iron").expect("iron material");
        let rho = f64::from(materials[iron].density);

        let (a, b, c) = (4u8, 6u8, 8u8);
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        for x in 0..a {
            for y in 0..b {
                for z in 0..c {
                    chunk.material[LocalPos::new(x, y, z).to_index()] = iron;
                }
            }
        }

        let props = accumulate_chunk_mass(&chunk, &materials);
        let af = f64::from(a);
        let bf = f64::from(b);
        let cf = f64::from(c);
        let expected_mass = rho * af * bf * cf;
        let expected_ixx = expected_mass * bf.mul_add(bf, cf * cf) / 12.0;
        let expected_iyy = expected_mass * af.mul_add(af, cf * cf) / 12.0;
        let expected_izz = expected_mass * af.mul_add(af, bf * bf) / 12.0;

        assert!((props.mass - expected_mass).abs() / expected_mass < 1e-12);
        assert!((props.center_of_mass - DVec3::new(2.0, 3.0, 4.0)).length() < 1e-12);
        assert!((props.inertia_tensor.x_axis.x - expected_ixx).abs() / expected_ixx < 1e-12);
        assert!((props.inertia_tensor.y_axis.y - expected_iyy).abs() / expected_iyy < 1e-12);
        assert!((props.inertia_tensor.z_axis.z - expected_izz).abs() / expected_izz < 1e-12);
        assert!(props.inertia_tensor.x_axis.y.abs() < 1e-10);
        assert!(props.inertia_tensor.x_axis.z.abs() < 1e-10);
        assert!(props.inertia_tensor.y_axis.z.abs() < 1e-10);
    }

    #[test]
    fn multi_chunk_steiner_matches_exact_analytical_bar() {
        let materials = test_materials();
        let stone = materials.id_of("stone").expect("stone material");
        let rho = f64::from(materials[stone].density);

        // Two unit cubes at x = 0 (chunk 0) and x = 32 (chunk 1), separation d = 32 m.
        let mut c0 = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        c0.material[LocalPos::new(0, 0, 0).to_index()] = stone;
        let mut c1 = ChunkData::new(ChunkCoord { x: 1, y: 0, z: 0 });
        c1.material[LocalPos::new(0, 0, 0).to_index()] = stone;

        let mut chunks = FxHashMap::default();
        chunks.insert(c0.coord(), c0);
        chunks.insert(c1.coord(), c1);

        let props = accumulate_chunks_mass(&chunks, &materials);
        let expected_mass = 2.0 * rho;
        let half_sep = 16.0_f64;
        // About CoM (16.5, 0.5, 0.5):
        // I_xx = 2 * (1/6 * rho)
        // I_yy = I_zz = 2 * (1/6 * rho + rho * 16^2)
        let expected_ixx = 2.0 * (rho / 6.0);
        let expected_iyy = 2.0 * (rho * half_sep).mul_add(half_sep, rho / 6.0);

        assert!((props.mass - expected_mass).abs() < 1e-12);
        assert!((props.center_of_mass - DVec3::new(16.5, 0.5, 0.5)).length() < 1e-12);
        assert!((props.inertia_tensor.x_axis.x - expected_ixx).abs() / expected_ixx < 1e-12);
        assert!((props.inertia_tensor.y_axis.y - expected_iyy).abs() / expected_iyy < 1e-12);
        assert!((props.inertia_tensor.z_axis.z - expected_iyy).abs() / expected_iyy < 1e-12);
    }

    #[test]
    fn multi_chunk_mass_is_bitwise_deterministic_across_thread_counts() {
        let materials = test_materials();
        let stone = materials.id_of("stone").expect("stone material");
        let iron = materials.id_of("iron").expect("iron material");

        let mut chunks = FxHashMap::default();
        for cx in -2..=2 {
            for cy in -1..=1 {
                let coord = ChunkCoord { x: cx, y: cy, z: 0 };
                let mut chunk = ChunkData::new(coord);
                chunk.material[LocalPos::new(1, 2, 3).to_index()] = stone;
                chunk.material[LocalPos::new(17, 5, 11).to_index()] = iron;
                chunks.insert(coord, chunk);
            }
        }

        let compute_with_threads = |n: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("build thread pool");
            pool.install(|| accumulate_chunks_mass(&chunks, &materials))
        };

        let r1 = compute_with_threads(1);
        let r4 = compute_with_threads(4);
        let r8 = compute_with_threads(8);
        assert_eq!(r1.mass.to_bits(), r4.mass.to_bits());
        assert_eq!(r1.mass.to_bits(), r8.mass.to_bits());
        assert_eq!(r1.center_of_mass.x.to_bits(), r4.center_of_mass.x.to_bits());
        assert_eq!(r1.center_of_mass.y.to_bits(), r8.center_of_mass.y.to_bits());
        assert_eq!(r1.inertia_tensor, r4.inertia_tensor);
        assert_eq!(r1.inertia_tensor, r8.inertia_tensor);
    }
}
