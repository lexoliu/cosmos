//! Transfer the current planetary sky to the presenter once per weather step.

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{CHUNK_SIZE, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::sim::{SimSalt, chunk_rng, rand_core::Rng};
use cosmos_engine::{AuthoritativeSimulation, config::TICK_RATE, sun_direction_for_planet};
use cosmos_planet::{PlanetDef, VegetationRegistry};
use cosmos_render::{
    ComputePresenter, ParticleEmitterRequest, ParticleEmitterType, PlanetSurfaceMap,
    PlanetSurfaceRegion, PlanetSurfaceSample, WeatherTexel,
};
use cosmos_simulate::{PrecipitationEvent, PrecipitationKind};
use glam::Vec3;

use crate::ingame::InGameSession;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SurfaceKey {
    center: WorldPos,
    radius: i64,
    seed: u64,
}

impl From<&PlanetDef> for SurfaceKey {
    fn from(planet: &PlanetDef) -> Self {
        Self {
            center: planet.center,
            radius: planet.radius,
            seed: planet.seed,
        }
    }
}

// A map stays visible until a complete replacement is available. Leaving
// a world drops the receiver so late results cannot land on another planet.
struct SurfaceLayer<T> {
    current: Option<T>,
    pending: Option<flume::Receiver<T>>,
}

impl<T: Send + 'static> SurfaceLayer<T> {
    const fn empty() -> Self {
        Self {
            current: None,
            pending: None,
        }
    }

    fn start(&mut self, build: impl FnOnce() -> T + Send + 'static) {
        let (tx, rx) = flume::bounded(1);
        self.pending = Some(rx);
        rayon::spawn(move || {
            if !tx.is_disconnected() {
                let _ = tx.try_send(build());
            }
        });
    }

    fn update(&mut self) -> Option<&T> {
        match self.pending.as_ref()?.try_recv() {
            Ok(result) => {
                self.pending = None;
                Some(self.current.insert(result))
            }
            Err(flume::TryRecvError::Empty) => None,
            Err(flume::TryRecvError::Disconnected) => {
                self.pending = None;
                tracing::error!("planet surface worker exited without a result");
                debug_assert!(false, "planet surface worker exited without a result");
                None
            }
        }
    }
}

struct SurfaceMaps {
    planet: SurfaceKey,
    globe: SurfaceLayer<PlanetSurfaceMap>,
    region: SurfaceLayer<(Vec3, PlanetSurfaceRegion)>,
}

impl SurfaceMaps {
    #[expect(
        clippy::cast_precision_loss,
        reason = "planet radii fit exactly in f64"
    )]
    fn region_center(&self, observer: WorldPos) -> Option<Vec3> {
        if self.region.pending.is_some() {
            return None;
        }
        let relative = cosmos_engine::player_sim::relative_position_m(
            observer,
            Vec3::ZERO,
            self.planet.center,
        );
        let radius = self.planet.radius as f64;
        let width = f64::from(PlanetSurfaceRegion::WIDTH_M);
        // From orbit the whole-planet map already covers the visible limb.
        if (relative.length() - radius).abs() > width * 0.5 {
            return None;
        }
        let up = relative.normalize().as_vec3();
        // Move the map by one eighth of its width. The loaded chunks
        // stay inside the full-resolution interior during a refresh.
        if let Some((center, _)) = &self.region.current
            && f64::from(center.distance(up)) * radius < width * 0.125
        {
            return None;
        }
        Some(up)
    }
}

#[derive(Default)]
pub(super) struct WeatherVisuals {
    uploaded: Option<(WorldPos, u64)>,
    has_clouds: bool,
    texels: Vec<WeatherTexel>,
    surface: Option<SurfaceMaps>,
}

impl WeatherVisuals {
    /// Generate distant terrain alongside spawn chunks. Never hold up the
    /// render loop during a planet change or a remote join.
    pub(super) fn prepare_surface(
        &mut self,
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        materials: &MaterialRegistry,
        observer: Option<WorldPos>,
    ) {
        let key = SurfaceKey::from(planet);
        if self.surface.as_ref().is_some_and(|maps| maps.planet != key) {
            self.surface = None;
        }
        let maps = self.surface.get_or_insert_with(|| SurfaceMaps {
            planet: key,
            globe: SurfaceLayer::empty(),
            region: SurfaceLayer::empty(),
        });
        if maps.globe.current.is_none() && maps.globe.pending.is_none() {
            let planet = planet.clone();
            let biomes = biomes.clone();
            let vegetation = vegetation.clone();
            let palette = materials.clone();
            maps.globe.start(move || {
                let sample =
                    cosmos_planet::generator::surface_cover_sampler(&planet, &biomes, &vegetation);
                let grass = palette.id_of("grass");
                let color = |material: u16| palette[material].optical.albedo;
                PlanetSurfaceMap::from_sampler(|direction| {
                    let cover = sample(direction);
                    let senescence = cover.grass_senescence();
                    let mut ground = color(cover.material);
                    if Some(cover.material) == grass {
                        ground = PlanetSurfaceSample::turf_albedo(ground, senescence);
                    }
                    let albedo = cover.canopy.map_or(ground, |(material, fraction)| {
                        Vec3::from_array(ground)
                            .lerp(Vec3::from_array(color(material)), fraction)
                            .to_array()
                    });
                    PlanetSurfaceSample {
                        albedo,
                        elevation_m: cover.elevation_m,
                        senescence,
                    }
                })
            });
        }
        if let Some(observer) = observer
            && let Some(center) = maps.region_center(observer)
        {
            let planet = planet.clone();
            let biomes = biomes.clone();
            let vegetation = vegetation.clone();
            maps.region.start(move || {
                let region = cosmos_planet::generator::surface_region(
                    &planet,
                    &biomes,
                    &vegetation,
                    observer,
                    PlanetSurfaceRegion::EDGE as usize,
                    f64::from(PlanetSurfaceRegion::SPACING_M),
                );
                (
                    center,
                    PlanetSurfaceRegion::new(region.axes, &region.samples),
                )
            });
        }
    }

    pub(super) fn sync(
        &mut self,
        session: &InGameSession,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &mut ComputePresenter,
    ) {
        self.sync_weather(session, device, queue, presenter);
        self.prepare_surface(
            session.active_planet(),
            session.world().biomes(),
            session.world().vegetation(),
            session.materials(),
            Some(session.player_position()),
        );
        if let Some(maps) = &mut self.surface {
            if let Some(surface) = maps.globe.update() {
                presenter.upload_planet_surface(queue, surface);
            }
            if let Some((_, region)) = maps.region.update() {
                presenter.upload_surface_region(queue, region);
            }
        }
    }

    pub(super) fn sync_thumbnail(
        &self,
        session: &InGameSession,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &mut ComputePresenter,
    ) {
        Self::default().sync_weather(session, device, queue, presenter);
        if let Some(maps) = &self.surface
            && maps.planet == SurfaceKey::from(session.active_planet())
        {
            if let Some(surface) = &maps.globe.current {
                presenter.upload_planet_surface(queue, surface);
            }
            if let Some((_, region)) = &maps.region.current {
                presenter.upload_surface_region(queue, region);
            }
        }
    }

    fn sync_weather(
        &mut self,
        session: &InGameSession,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        presenter: &mut ComputePresenter,
    ) {
        let planet = session.active_planet();
        let sun = sun_direction_for_planet(session.world_tick(), planet, TICK_RATE);
        presenter.set_sun_direction(sun.x, sun.y, sun.z);
        let mut cfg = super::ClientRuntime::planet_atmosphere_config(planet);
        cfg.wind_velocity_m_s = session.local_wind();
        let weather = session.weather();
        let stamp = (planet.center, weather.last_updated_tick());
        if self.uploaded != Some(stamp) {
            self.uploaded = Some(stamp);
            let params = AuthoritativeSimulation::weather_planet_params(planet);
            let (height, width) = weather.grid_dimensions();
            self.texels.clear();
            for lat in 0..height {
                for lon in 0..width {
                    let water = weather.cloud_water_at_bin(lat, lon);
                    self.texels
                        .push(cloud_texel(water / params.saturation_threshold_kg_m2));
                }
            }
            self.has_clouds = self.texels.iter().any(|t| t.coverage != 0);
            if self.has_clouds {
                presenter.upload_weather_map(
                    device,
                    queue,
                    u32::try_from(width).expect("weather grid fits a GPU texture"),
                    u32::try_from(height).expect("weather grid fits a GPU texture"),
                    &self.texels,
                );
            }
            let mut rng = chunk_rng(
                planet.seed,
                session.player_position().to_chunk_and_local().0,
                stamp.1,
                SimSalt::WeatherPrecipitation,
            );
            for &event in session.precipitation() {
                presenter.queue_particle_emitter(precipitation_emitter(
                    event,
                    planet.center,
                    cfg.surface_gravity_m_s2,
                    rng.next_u32(),
                ));
            }
            let wind = Vec3::from_array(cfg.wind_velocity_m_s);
            if let Some(leaf) = falling_leaf(session, wind, &mut rng) {
                presenter.queue_particle_emitter(leaf);
            }
        }
        if !self.has_clouds {
            cfg.cloud_density_scale = 0.0;
        }
        presenter.set_atmosphere(cfg);
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "coverage, storm excess and cloud type map to normalized RGBA8 channels"
)]
fn cloud_texel(saturation: f32) -> WeatherTexel {
    let amount = saturation.clamp(0.0, 1.0);
    WeatherTexel {
        coverage: (amount * 255.0).round() as u8,
        water_density: (amount * 255.0).round() as u8,
        cloud_type: (amount.sqrt() * 255.0).round() as u8,
        precipitation: ((saturation - 1.0).clamp(0.0, 1.0) * 255.0).round() as u8,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "particle origins use the GPU scene coordinates"
)]
fn cell_center(pos: WorldPos) -> Vec3 {
    Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32) + Vec3::splat(0.5)
}

fn precipitation_emitter(
    event: PrecipitationEvent,
    center: WorldPos,
    gravity: f32,
    random_key: u32,
) -> ParticleEmitterRequest {
    // A deposit represents a short shower across the surrounding column.
    // Hail uses the same tumbling solid and restitution as other ice fragments.
    let (kind, speed, count) = match event.kind {
        PrecipitationKind::Rain => (ParticleEmitterType::Rain, 14.0, 96),
        PrecipitationKind::Snow => (ParticleEmitterType::Snow, 1.8, 48),
        PrecipitationKind::Hail => (ParticleEmitterType::MiningDebris, 11.0, 24),
    };
    let up = cosmos_engine::power_net::local_radial_up(event.pos, center);
    let mut e = ParticleEmitterRequest::preset(kind, [0.0; 3], count, random_key);
    if event.kind == PrecipitationKind::Hail {
        e.color = [0.65, 0.79, 0.92, 1.0];
        e.size_m = 0.05;
        e.life_s = 1.6;
        e.bounce_restitution = 0.45;
        e.velocity_jitter_m_s = 0.6;
    } else {
        // Typical raindrop and snowflake radii. The raster footprint is
        // filtered to at least one pixel by the compute particle pass.
        e.size_m = if event.kind == PrecipitationKind::Rain {
            0.002
        } else {
            0.009
        };
        // Balance linear drag at the desired terminal speed on this planet.
        e.gravity_scale = e.drag * speed / gravity;
    }
    let height = speed * (e.life_s - 0.5);
    e.origin_m = (cell_center(event.pos) + up * height).to_array();
    e.origin_spread_m = speed * 0.5;
    e.velocity_m_s = (-up * speed).to_array();
    e
}

fn falling_leaf(
    session: &InGameSession,
    wind: Vec3,
    rng: &mut impl Rng,
) -> Option<ParticleEmitterRequest> {
    let planet = session.active_planet();
    let player = session.player_position();
    let speed = wind.length();
    // Fresh breezes detach more leaves. Probe one column per metre of a
    // chunk edge, across a half-chunk patch, without loading new terrain.
    if f32::from(rng.next_u32().to_le_bytes()[0]) * (10.0 / 255.0) > speed || speed == 0.0 {
        return None;
    }
    let world = session.world();
    let up = planet.surface_up(player);
    for _ in 0..CHUNK_SIZE {
        let [east, north, _, _] = rng.next_u32().to_le_bytes();
        let dx = i64::from(east % 16) - 8;
        let dz = i64::from(north % 16) - 8;
        for h in 1..=16 {
            let pos = up.surface_offset(player, dx, h, dz);
            let mat = world.voxels().get_voxel(pos).material;
            if mat == 0 {
                continue;
            }
            if world
                .vegetation()
                .iter()
                .any(|tree| tree.leaf_material == mat)
            {
                let source = up.surface_offset(pos, 0, -1, 0);
                if world.voxels().get_voxel(source).material != 0 {
                    break;
                }
                let mut e = ParticleEmitterRequest::preset(
                    ParticleEmitterType::LeafRustle,
                    cell_center(source).to_array(),
                    1,
                    rng.next_u32(),
                );
                e.origin_spread_m = 0.25;
                e.size_m = 0.075;
                e.velocity_m_s = (wind * 0.2
                    - cosmos_engine::power_net::local_radial_up(pos, planet.center) * 0.7)
                    .to_array();
                let [red, green, blue] = session.materials()[mat].optical.albedo;
                e.color = [red, green, blue, 1.0];
                return Some(e);
            }
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_columns_distinguish_clear_cloud_and_precipitation() {
        let clear = cloud_texel(0.0);
        let cloudy = cloud_texel(0.7);
        let wet = cloud_texel(1.2);
        assert_eq!(clear.coverage, 0);
        assert!(cloudy.coverage > clear.coverage && cloudy.cloud_type < wet.cloud_type);
        assert_eq!(cloudy.precipitation, 0);
        assert!(wet.precipitation > 0);
    }

    #[test]
    fn precipitation_falls_inward_above_all_six_faces() {
        let center = WorldPos {
            x: 100,
            y: 200,
            z: 300,
        };
        for dir in cosmos_core::direction::Direction::all() {
            let pos = dir.surface_offset(center, 0, 5000, 0);
            for kind in [
                PrecipitationKind::Rain,
                PrecipitationKind::Snow,
                PrecipitationKind::Hail,
            ] {
                let event = PrecipitationEvent {
                    pos,
                    kind,
                    temperature_k: 270.0,
                };
                let e = precipitation_emitter(event, center, 6.5, 32);
                let relative = Vec3::from_array(e.origin_m) - cell_center(pos);
                let velocity = Vec3::from_array(e.velocity_m_s);
                assert!(relative.dot(velocity) < 0.0);
                assert!(relative.length() > e.origin_spread_m);
                assert!(relative.length() < velocity.length() * e.life_s);
            }
        }
    }
}
