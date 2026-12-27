//! Radial terrain and vegetation between the loaded voxels and the planet map.

use crate::vegetation::rasterise_tree;
use cosmos_core::biome::{PlantLayer, SurfaceColumn};
use rustc_hash::FxHashSet;

use super::{
    BiomeRegistry, BiomeSampler, PlanetBiomes, PlanetDef, TerrainNoise, TreeArea,
    VegetationRegistry, WorldPos, build_cave_noise, climate_sampler, exposed_ground,
    generate_tree_skeleton, normalize3, radial_distance_and_unit, radial_position,
    radial_tangent_frame, sample_tree_anchors_internal,
};

/// A local map of terrain, sea and individual tree voxels in a
/// tangent plane. Directions are measured from the planet centre.
#[derive(Debug)]
pub struct SurfaceRegion {
    /// Unit axes of increasing column and row. Their cross product points up.
    pub axes: [[f32; 3]; 2],
    /// Row-major columns on the tangent grid.
    pub samples: Vec<SurfaceColumn>,
}

// Resolve priority even when two species meet at the same height.
fn merge_layer(target: &mut PlantLayer, mut layer: PlantLayer) {
    if layer.mask == 0 {
        return;
    }
    if target.mask == 0 || (layer.top_m, layer.material) > (target.top_m, target.material) {
        std::mem::swap(target, &mut layer);
    }
    let depth = target.top_m.abs_diff(layer.top_m);
    target.mask |= layer.mask.checked_shl(depth).unwrap_or_default();
}

struct Projection {
    u: [f64; 3],
    up: [f64; 3],
    v: [f64; 3],
    edge: usize,
    radius_in_texels: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[expect(clippy::cast_precision_loss, reason = "texture coordinates fit in f64")]
impl Projection {
    fn direction(&self, index: usize) -> [f64; 3] {
        let offset =
            |i: usize| 0.5f64.mul_add(-(self.edge as f64), i as f64 + 0.5) / self.radius_in_texels;
        let x = offset(index % self.edge);
        let y = offset(index / self.edge);
        normalize3(std::array::from_fn(|i| {
            x.mul_add(self.u[i], y.mul_add(self.v[i], self.up[i]))
        }))
    }

    fn index(&self, direction: [f64; 3]) -> Option<usize> {
        let distance = dot(direction, self.up);
        if distance <= 0.0 {
            return None;
        }
        let scale = self.radius_in_texels / distance;
        let axis = |t| {
            let value = dot(direction, t).mul_add(scale, 0.5 * self.edge as f64);
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "take the containing texel after clipping to the patch"
            )]
            (value >= 0.0 && value < self.edge as f64).then_some(value as usize)
        };
        Some(axis(self.u)? + self.edge * axis(self.v)?)
    }
}

/// Sample a square tangent to the planet below the observer. Project tree
/// crowns from the same seeded growth stages and branches as chunk generation.
///
/// # Panics
///
/// Panics for a zero edge length or non-positive sample spacing.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "planet radii fit in f64 and map elevations and unit vectors fit in f32"
)]
pub fn surface_region(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    observer: WorldPos,
    edge: usize,
    spacing_m: f64,
) -> SurfaceRegion {
    assert!(
        edge > 0 && spacing_m > 0.0,
        "surface grid must have a positive extent"
    );
    let (_, direction) = radial_distance_and_unit(planet, observer);
    let (u, up, v) = radial_tangent_frame(direction);
    let projection = Projection {
        u,
        up,
        v,
        edge,
        radius_in_texels: planet.radius as f64 / spacing_m,
    };
    let field = climate_sampler(planet, biomes);
    // A single background job owns the grid. Avoid a second root-sized
    // allocation and parallel reductions competing with live chunk streaming.
    let mut samples = Vec::with_capacity(edge * edge);
    let mut chunks = FxHashSet::default();
    let plants = planet.has_atmosphere && !vegetation.is_empty();
    for i in 0..edge * edge {
        let dir = projection.direction(i);
        let (radius, sample) = field(dir);
        let ground = exposed_ground(planet, &sample, radius);
        if plants
            && sample.biome.vegetation_density > 0.0
            && planet.sea_level.is_none_or(|sea| radius > sea as f64 + 0.5)
        {
            chunks.insert(radial_position(planet, dir, radius).to_chunk_and_local().0);
        }
        samples.push(SurfaceColumn {
            material: ground.material,
            elevation_m: ground.elevation_m,
            wood: PlantLayer::default(),
            leaves: PlantLayer::default(),
        });
    }
    if !chunks.is_empty() {
        let terrain = TerrainNoise::new(planet.seed, planet.noise_params);
        let caves = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
        let climate = BiomeSampler::new(planet);
        let table = PlanetBiomes::new(planet, biomes);
        for coord in chunks {
            let anchors = sample_tree_anchors_internal(
                planet,
                &table,
                vegetation,
                &terrain,
                &caves,
                &climate,
                TreeArea {
                    coord,
                    reach_m: 0.0,
                },
            );
            for anchor in anchors {
                project_tree(planet, &projection, &anchor, &mut samples);
            }
        }
    }
    SurfaceRegion {
        axes: [u, v].map(|axis| axis.map(|x| x as f32)),
        samples,
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "planetary coordinates are exact in f64 and local relief fits in whole i32 metres"
)]
fn project_tree(
    planet: &PlanetDef,
    projection: &Projection,
    anchor: &super::TreeAnchor<'_>,
    samples: &mut [SurfaceColumn],
) {
    let pos = anchor.world_pos;
    let skeleton = generate_tree_skeleton(anchor.species, planet.seed, pos);
    let frame = radial_tangent_frame(anchor.r_hat);
    // Branch and leaf traversal clip to the skeleton's own extents.
    rasterise_tree(
        &skeleton,
        pos,
        frame,
        anchor.species.trunk_material,
        anchor.species.leaf_material,
        [(i64::MIN, i64::MAX); 3],
        |world, material, is_wood| {
            let delta = [
                (world.x - planet.center.x) as f64,
                (world.y - planet.center.y) as f64,
                (world.z - planet.center.z) as f64,
            ];
            if let Some(i) = projection.index(delta) {
                let radius = dot(delta, delta).sqrt();
                let column = &mut samples[i];
                let layer = if is_wood {
                    &mut column.wood
                } else {
                    &mut column.leaves
                };
                merge_layer(
                    layer,
                    PlantLayer {
                        material,
                        top_m: (radius - planet.radius as f64).round() as i32,
                        mask: 1,
                    },
                );
            }
        },
    );
}
