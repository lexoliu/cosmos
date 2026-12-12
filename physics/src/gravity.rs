//! Spherical gravitational fields, radial buoyancy, and quadratic fluid/atmosphere drag.

use glam::DVec3;

use cosmos_core::coord::WorldPos;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::VoxelWorld;

/// Newtonian gravitational constant `G` in SI units (`m³ / (kg · s²)`).
pub const GRAVITATIONAL_CONSTANT: f64 = 6.674_30e-11;

/// Default aerodynamic/hydrodynamic drag coefficient for boxy voxel hulls.
pub const DEFAULT_DRAG_COEFFICIENT: f64 = 1.05;

/// A spherical gravitating body (star, planet, or moon) in shared world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravitySource {
    /// Stable identifier for deterministic ordering and SOI transitions.
    pub id: u64,
    /// Center of mass in world metres.
    pub center: DVec3,
    /// Velocity of the gravitating body in world `m/s` (used for SOI frame handoffs).
    pub velocity: DVec3,
    /// Total mass in kilograms.
    pub mass_kg: f64,
    /// Mean solid surface radius in metres.
    pub surface_radius_m: f64,
    /// Sphere of Influence (SOI) radius in metres (`f64::INFINITY` for the root body).
    pub soi_radius_m: f64,
    /// Optional parent body ID in the orbital hierarchy (`None` for the root star).
    pub parent_id: Option<u64>,
}

impl GravitySource {
    /// Creates a stationary spherical gravitating body with an unbounded SOI.
    #[must_use]
    pub const fn new(id: u64, center: DVec3, mass_kg: f64, surface_radius_m: f64) -> Self {
        Self {
            id,
            center,
            velocity: DVec3::ZERO,
            mass_kg,
            surface_radius_m,
            soi_radius_m: f64::INFINITY,
            parent_id: None,
        }
    }

    /// Standard gravitational parameter `μ = G · M` in `m³ / s²`.
    #[must_use]
    pub fn mu(&self) -> f64 {
        GRAVITATIONAL_CONSTANT * self.mass_kg
    }

    /// Computes the patched-conics Sphere of Influence radius:
    /// `r_soi = a · (m_body / M_parent)^(2/5)`.
    #[must_use]
    pub fn soi_radius_from_orbit(
        semi_major_axis_m: f64,
        body_mass_kg: f64,
        parent_mass_kg: f64,
    ) -> f64 {
        if semi_major_axis_m <= 0.0 || body_mass_kg <= 0.0 || parent_mass_kg <= 0.0 {
            return 0.0;
        }
        semi_major_axis_m * (body_mass_kg / parent_mass_kg).powf(0.4)
    }

    /// Returns whether `world_pos` lies inside (or on the boundary of) this body's SOI.
    #[must_use]
    pub fn contains_in_soi(&self, world_pos: DVec3) -> bool {
        if !self.soi_radius_m.is_finite() {
            return self.soi_radius_m.is_sign_positive();
        }
        let dist_sq = (world_pos - self.center).length_squared();
        dist_sq <= self.soi_radius_m * self.soi_radius_m
    }

    /// Unit radial-outward ("local up") vector from this body's center to `world_pos`.
    #[must_use]
    pub fn radial_up(&self, world_pos: DVec3) -> DVec3 {
        (world_pos - self.center).normalize_or_zero()
    }

    /// Altitude above `surface_radius_m` in metres (negative below the mean surface).
    #[must_use]
    pub fn altitude_m(&self, world_pos: DVec3) -> f64 {
        (world_pos - self.center).length() - self.surface_radius_m
    }

    /// Surface gravitational acceleration magnitude `G · M / R²` in `m/s²`.
    #[must_use]
    pub fn surface_gravity_m_s2(&self) -> f64 {
        if self.surface_radius_m <= 0.0 || self.mass_kg <= 0.0 {
            return 0.0;
        }
        self.mu() / (self.surface_radius_m * self.surface_radius_m)
    }

    /// Radial spherical gravitational acceleration vector `-G · M / |r|² · r̂` in `m/s²`.
    ///
    /// Returns [`DVec3::ZERO`] at the exact center singularity (`|r| < 1e-6 m`).
    #[must_use]
    pub fn acceleration_at(&self, world_pos: DVec3) -> DVec3 {
        if self.mass_kg <= 0.0 {
            return DVec3::ZERO;
        }
        let offset = world_pos - self.center;
        let dist_sq = offset.length_squared();
        if dist_sq < 1e-12 {
            return DVec3::ZERO;
        }
        let dist = dist_sq.sqrt();
        offset * (-self.mu() / (dist_sq * dist))
    }
}

/// Collection of spherical gravitating bodies evaluated deterministically by body ID.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GravityField {
    sources: Vec<GravitySource>,
}

impl GravityField {
    /// Creates an empty gravitational field (deep-space zero gravity).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sources: Vec::new(),
        }
    }

    /// Inserts or replaces a [`GravitySource`], keeping sources sorted by `id` for
    /// deterministic summation order.
    pub fn insert(&mut self, source: GravitySource) {
        if let Some(existing) = self.sources.iter_mut().find(|s| s.id == source.id) {
            *existing = source;
        } else {
            self.sources.push(source);
            self.sources.sort_by_key(|s| s.id);
        }
    }

    /// Returns all registered gravity sources in deterministic `id` order.
    #[must_use]
    pub fn sources(&self) -> &[GravitySource] {
        &self.sources
    }

    /// Looks up a gravity source by its stable `id`.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&GravitySource> {
        self.sources
            .binary_search_by_key(&id, |s| s.id)
            .ok()
            .map(|idx| &self.sources[idx])
    }

    /// Total spherical gravitational acceleration `Σ_{body ∈ SOI} -G·M/|r|² · r̂` in `m/s²`
    /// summed in deterministic `id` order across every source whose SOI contains `world_pos`.
    #[must_use]
    pub fn acceleration_at(&self, world_pos: DVec3) -> DVec3 {
        let mut total = DVec3::ZERO;
        for source in &self.sources {
            if source.contains_in_soi(world_pos) {
                total += source.acceleration_at(world_pos);
            }
        }
        total
    }

    /// Returns the dominant gravitating source governing `world_pos`.
    ///
    /// When nested SOIs overlap (for example a moon inside a planet's SOI inside a star's SOI),
    /// the containing source with the smallest `soi_radius_m` wins (breaking ties by highest
    /// local gravity magnitude, then lowest `id`). If `world_pos` lies outside every finite SOI,
    /// falls back to the source exerting the strongest gravitational pull.
    #[must_use]
    pub fn dominant_source(&self, world_pos: DVec3) -> Option<&GravitySource> {
        let mut best_in_soi: Option<(&GravitySource, f64)> = None;
        for source in &self.sources {
            if !source.contains_in_soi(world_pos) {
                continue;
            }
            let g_sq = source.acceleration_at(world_pos).length_squared();
            best_in_soi = match best_in_soi {
                None => Some((source, g_sq)),
                Some((prev, prev_g_sq)) => {
                    let narrower_soi = source.soi_radius_m < prev.soi_radius_m;
                    let same_soi = (source.soi_radius_m - prev.soi_radius_m).abs() < 1e-9
                        || (!source.soi_radius_m.is_finite() && !prev.soi_radius_m.is_finite());
                    if narrower_soi || (same_soi && g_sq > prev_g_sq) {
                        Some((source, g_sq))
                    } else {
                        Some((prev, prev_g_sq))
                    }
                }
            };
        }
        if let Some((source, _)) = best_in_soi {
            return Some(source);
        }

        self.sources.iter().max_by(|a, b| {
            let ga = a.acceleration_at(world_pos).length_squared();
            let gb = b.acceleration_at(world_pos).length_squared();
            ga.total_cmp(&gb).then_with(|| b.id.cmp(&a.id))
        })
    }

    /// Minimum surface altitude across all registered gravity sources in metres.
    #[must_use]
    pub fn nearest_surface_altitude_m(&self, world_pos: DVec3) -> f64 {
        self.sources
            .iter()
            .map(|s| s.altitude_m(world_pos))
            .fold(f64::INFINITY, f64::min)
    }
}

/// Local fluid or gas medium sample at a world point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MediumSample {
    /// Effective medium density at this point in `kg/m³`
    /// (`ρ_fluid · (fluid_level / 255.0)` for liquids, or local ideal-gas density for gases).
    pub density_kg_m3: f64,
    /// Bulk velocity of the fluid or wind medium in `m/s`.
    pub velocity_m_s: DVec3,
}

impl MediumSample {
    /// Vacuum medium (zero density, zero velocity).
    pub const VACUUM: Self = Self {
        density_kg_m3: 0.0,
        velocity_m_s: DVec3::ZERO,
    };
}

/// Trait providing local fluid/atmosphere density and velocity samples for buoyancy and drag.
pub trait MediumSampler: Sync {
    /// Samples the surrounding fluid or gas medium at `world_pos` (in metres).
    fn sample_medium(&self, world_pos: DVec3) -> MediumSample;
}

/// Uniform fluid/gas medium across all space (useful for analytical drag and buoyancy tests).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformMedium {
    /// Sample returned at every point.
    pub sample: MediumSample,
}

impl MediumSampler for UniformMedium {
    fn sample_medium(&self, _world_pos: DVec3) -> MediumSample {
        self.sample
    }
}

/// Samples fluid/gas density directly from a [`VoxelWorld`] and [`MaterialRegistry`].
#[derive(Debug)]
pub struct VoxelWorldMedium<'a> {
    world: &'a VoxelWorld,
    materials: &'a MaterialRegistry,
    wind_velocity: DVec3,
}

impl<'a> VoxelWorldMedium<'a> {
    /// Creates a medium sampler backed by `world` and `materials`.
    #[must_use]
    pub const fn new(
        world: &'a VoxelWorld,
        materials: &'a MaterialRegistry,
        wind_velocity: DVec3,
    ) -> Self {
        Self {
            world,
            materials,
            wind_velocity,
        }
    }
}

impl MediumSampler for VoxelWorldMedium<'_> {
    #[allow(clippy::cast_possible_truncation)]
    fn sample_medium(&self, world_pos: DVec3) -> MediumSample {
        let wp = WorldPos {
            x: world_pos.x.floor() as i64,
            y: world_pos.y.floor() as i64,
            z: world_pos.z.floor() as i64,
        };
        let voxel = self.world.get_voxel(wp);
        if voxel.material != 0 || voxel.fluid_type == 0 || voxel.fluid_level == 0 {
            return MediumSample::VACUUM;
        }
        let fluid_id = MaterialId::from(voxel.fluid_type);
        let Some(mat) = self.materials.get(fluid_id) else {
            return MediumSample::VACUUM;
        };
        let base_density = f64::from(mat.density);
        if base_density <= 0.0 {
            return MediumSample::VACUUM;
        }
        let density_kg_m3 = match mat.phase_at_293k {
            Phase::Liquid => base_density * (f64::from(voxel.fluid_level) / 255.0),
            Phase::Gas => base_density * (f64::from(voxel.fluid_level) / 128.0),
            Phase::Solid => 0.0,
        };
        MediumSample {
            density_kg_m3,
            velocity_m_s: self.wind_velocity,
        }
    }
}
