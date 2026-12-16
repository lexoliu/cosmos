//! Deterministic `blake3` world checksums for replay verification.

use std::collections::HashMap;
use std::fmt;
use std::hash::BuildHasher;

use bitcode::{Decode, Encode};
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_industry::{ChunkAgriData, GeneratorKind, PowerGridState, SignalNetworkState};
use cosmos_net::PlayerId;
use cosmos_physics::BodyRegistry;
use cosmos_simulate::WeatherState;
use cosmos_voxel::{ChunkData, VoxelWorld, encode_block_entities};
use glam::{DQuat, DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Deterministic 32-byte `blake3` digest of authoritative world state at a specific tick.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Encode, Decode)]
pub struct WorldDigest {
    /// Authoritative simulation tick at which this digest was captured.
    pub tick: u64,
    /// Raw 32-byte `blake3` hash bytes.
    pub hash: [u8; 32],
}

impl WorldDigest {
    /// Formats the 32-byte digest as lowercase hexadecimal.
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.hash {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

impl fmt::Debug for WorldDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorldDigest")
            .field("tick", &self.tick)
            .field("hash", &self.to_hex())
            .finish()
    }
}

impl fmt::Display for WorldDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tick={} blake3={}", self.tick, self.to_hex())
    }
}

/// Minimal deterministic projection of a player for world checksumming.
#[derive(Debug, Clone, Copy)]
pub struct PlayerDigestInput<'a> {
    /// Authoritative player identifier.
    pub player_id: PlayerId,
    /// Display name.
    pub name: &'a str,
    /// Authoritative world voxel position.
    pub position: WorldPos,
    /// Linear velocity in SI `m/s`.
    pub velocity: Vec3,
    /// Camera yaw in radians.
    pub yaw: f32,
    /// Camera pitch in radians.
    pub pitch: f32,
}

/// Borrowed authoritative world references hashed by [`compute_world_digest`].
#[derive(Debug)]
pub struct WorldDigestInputs<'a, S> {
    /// Authoritative simulation tick counter.
    pub tick: u64,
    /// Deterministic world seed.
    pub world_seed: u64,
    /// Authoritative voxel world.
    pub voxels: &'a VoxelWorld,
    /// Authoritative dynamic body registry.
    pub bodies: &'a BodyRegistry,
    /// Authoritative player snapshots.
    pub players: &'a [PlayerDigestInput<'a>],
    /// Authoritative CPU weather field.
    pub weather: &'a WeatherState,
    /// Authoritative signal network state.
    pub signals: &'a SignalNetworkState,
    /// Authoritative electrical power grid state.
    pub power: &'a PowerGridState,
    /// Authoritative per-chunk agriculture overlays.
    pub agriculture: &'a HashMap<ChunkCoord, ChunkAgriData, S>,
}

/// Computes a deterministic `blake3` checksum across the entire authoritative world state.
///
/// Every hash map is sorted by its canonical key (`ChunkCoord`, `body_id`, `PlayerId`,
/// `WorldPos`, `LocalPos`) before hashing so the digest is bitwise-identical across thread
/// counts and runs regardless of `HashMap` bucket ordering.
#[must_use]
pub fn compute_world_digest<S: BuildHasher>(inputs: &WorldDigestInputs<'_, S>) -> WorldDigest {
    let tick = inputs.tick;
    let world_seed = inputs.world_seed;
    let voxels = inputs.voxels;
    let bodies = inputs.bodies;
    let players = inputs.players;
    let weather = inputs.weather;
    let signals = inputs.signals;
    let agriculture = inputs.agriculture;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cosmos-engine-world-v1");
    hasher.update(&world_seed.to_le_bytes());
    hasher.update(&tick.to_le_bytes());

    // 1. Voxel chunks sorted by (x, y, z).
    let mut chunk_coords: Vec<ChunkCoord> = voxels.iter_chunks().map(|(&coord, _)| coord).collect();
    chunk_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    hasher.update(&(chunk_coords.len() as u64).to_le_bytes());
    for coord in chunk_coords {
        if let Some(chunk) = voxels.get_chunk(coord) {
            hash_chunk(&mut hasher, chunk);
        }
    }

    // 2. Dynamic physics bodies sorted by body id.
    let mut body_ids: Vec<u64> = bodies.iter().map(|(&id, _)| id).collect();
    body_ids.sort_unstable();
    hasher.update(&(body_ids.len() as u64).to_le_bytes());
    for id in body_ids {
        if let Some(body) = bodies.get(id) {
            hasher.update(&body.id.to_le_bytes());
            hash_dvec3(&mut hasher, body.position);
            hash_dquat(&mut hasher, body.rotation);
            hash_dvec3(&mut hasher, body.velocity);
            hash_dvec3(&mut hasher, body.angular_velocity);
            hash_f64(&mut hasher, body.mass);
            let mut body_coords: Vec<ChunkCoord> = body.chunks.keys().copied().collect();
            body_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
            hasher.update(&(body_coords.len() as u64).to_le_bytes());
            for coord in body_coords {
                if let Some(chunk) = body.chunks.get(&coord) {
                    hash_chunk(&mut hasher, chunk);
                }
            }
        }
    }

    // 3. Players sorted by PlayerId.
    let mut sorted_players: Vec<PlayerDigestInput<'_>> = players.to_vec();
    sorted_players.sort_unstable_by_key(|p| p.player_id.0);
    hasher.update(&(sorted_players.len() as u64).to_le_bytes());
    for player in sorted_players {
        hasher.update(&player.player_id.0.to_le_bytes());
        hasher.update(&(player.name.len() as u64).to_le_bytes());
        hasher.update(player.name.as_bytes());
        hash_world_pos(&mut hasher, player.position);
        hash_vec3(&mut hasher, player.velocity);
        hash_f32(&mut hasher, player.yaw);
        hash_f32(&mut hasher, player.pitch);
    }

    // 4. Weather wind field sorted by ChunkCoord.
    let mut wind_coords: Vec<ChunkCoord> = weather.wind.keys().copied().collect();
    wind_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    hasher.update(&(wind_coords.len() as u64).to_le_bytes());
    for coord in wind_coords {
        hash_chunk_coord(&mut hasher, coord);
        if let Some(&wind) = weather.wind.get(&coord) {
            hash_vec3(&mut hasher, wind);
        }
    }

    // 5. Signal network sorted by WorldPos.
    let mut signal_positions: Vec<WorldPos> = signals.voxels.keys().copied().collect();
    signal_positions.sort_unstable_by_key(|p| (p.x, p.y, p.z));
    hasher.update(&(signal_positions.len() as u64).to_le_bytes());
    for pos in signal_positions {
        hash_world_pos(&mut hasher, pos);
        if let Some(voxel) = signals.voxels.get(&pos) {
            hasher.update(&[voxel.channel, voxel.strength]);
        }
    }

    // 6. Agriculture overlays sorted by ChunkCoord and LocalPos index.
    hash_agriculture(&mut hasher, agriculture);

    // 7. Authoritative electrical power grid sorted canonically by WorldPos and network id.
    hash_power_grid(&mut hasher, inputs.power);

    WorldDigest {
        tick,
        hash: *hasher.finalize().as_bytes(),
    }
}

fn hash_power_grid(hasher: &mut blake3::Hasher, power: &PowerGridState) {
    let mut gen_positions: Vec<WorldPos> = power.generators.keys().copied().collect();
    gen_positions.sort_unstable_by_key(|p| (p.x, p.y, p.z));
    hasher.update(&(gen_positions.len() as u64).to_le_bytes());
    for pos in gen_positions {
        hash_world_pos(hasher, pos);
        if let Some(gen_state) = power.generators.get(&pos) {
            hasher.update(&[u8::from(gen_state.enabled)]);
            hash_f32(hasher, gen_state.last_output_watts);
            match gen_state.kind {
                GeneratorKind::Fuel {
                    max_output_watts,
                    fuel_energy_joules,
                    burn_rate_watts,
                    efficiency,
                } => {
                    hasher.update(&[0]);
                    hash_f32(hasher, max_output_watts);
                    hash_f32(hasher, fuel_energy_joules);
                    hash_f32(hasher, burn_rate_watts);
                    hash_f32(hasher, efficiency);
                }
                GeneratorKind::Solar { peak_output_watts } => {
                    hasher.update(&[1]);
                    hash_f32(hasher, peak_output_watts);
                }
                GeneratorKind::Nuclear {
                    max_output_watts,
                    fuel_energy_joules,
                    throttle,
                } => {
                    hasher.update(&[2]);
                    hash_f32(hasher, max_output_watts);
                    hash_f32(hasher, fuel_energy_joules);
                    hash_f32(hasher, throttle);
                }
            }
        }
    }

    let mut con_positions: Vec<WorldPos> = power.consumers.keys().copied().collect();
    con_positions.sort_unstable_by_key(|p| (p.x, p.y, p.z));
    hasher.update(&(con_positions.len() as u64).to_le_bytes());
    for pos in con_positions {
        hash_world_pos(hasher, pos);
        if let Some(consumer) = power.consumers.get(&pos) {
            hash_f32(hasher, consumer.demand_watts);
            hasher.update(&[u8::from(consumer.active)]);
        }
    }

    let mut extra_wires: Vec<WorldPos> = power.extra_wires.iter().copied().collect();
    extra_wires.sort_unstable_by_key(|p| (p.x, p.y, p.z));
    hasher.update(&(extra_wires.len() as u64).to_le_bytes());
    for pos in extra_wires {
        hash_world_pos(hasher, pos);
    }

    let mut networks: Vec<&cosmos_industry::PowerNetwork> = power.networks.iter().collect();
    networks.sort_unstable_by_key(|n| n.id);
    hasher.update(&(networks.len() as u64).to_le_bytes());
    for net in networks {
        hasher.update(&net.id.to_le_bytes());
        hash_f32(hasher, net.total_supply);
        hash_f32(hasher, net.total_demand);
        hash_f32(hasher, net.satisfaction);
    }
}

fn hash_agriculture<S: BuildHasher>(
    hasher: &mut blake3::Hasher,
    agriculture: &HashMap<ChunkCoord, ChunkAgriData, S>,
) {
    let mut agri_coords: Vec<ChunkCoord> = agriculture.keys().copied().collect();
    agri_coords.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    hasher.update(&(agri_coords.len() as u64).to_le_bytes());
    for coord in agri_coords {
        hash_chunk_coord(hasher, coord);
        if let Some(chunk_agri) = agriculture.get(&coord) {
            let mut soil_keys: Vec<_> = chunk_agri.soils.keys().copied().collect();
            soil_keys.sort_unstable_by_key(|l| l.to_index());
            hasher.update(&(soil_keys.len() as u64).to_le_bytes());
            for local in soil_keys {
                hasher.update(&[local.x, local.y, local.z]);
                if let Some(soil) = chunk_agri.soils.get(&local) {
                    hash_f32(hasher, soil.moisture);
                    hash_f32(hasher, soil.nutrient);
                }
            }

            let mut crop_keys: Vec<_> = chunk_agri.crops.keys().copied().collect();
            crop_keys.sort_unstable_by_key(|l| l.to_index());
            hasher.update(&(crop_keys.len() as u64).to_le_bytes());
            for local in crop_keys {
                hasher.update(&[local.x, local.y, local.z]);
                if let Some(crop) = chunk_agri.crops.get(&local) {
                    hasher.update(&crop.crop_id.to_le_bytes());
                    hasher.update(&crop.resting_material.to_le_bytes());
                    hasher.update(&[crop.stage, u8::from(crop.harvestable)]);
                    hasher.update(&crop.progress.to_le_bytes());
                    hash_f32(hasher, crop.water_deficit);
                    hash_f32(hasher, crop.nutrient_deficit);
                }
            }
        }
    }
}

fn hash_chunk(hasher: &mut blake3::Hasher, chunk: &ChunkData) {
    hash_chunk_coord(hasher, chunk.coord());
    for &material in chunk.material.as_slice() {
        hasher.update(&material.to_le_bytes());
    }
    match chunk.ext.as_deref() {
        None => {
            hasher.update(&[0]);
        }
        Some(ext) => {
            hasher.update(&[1]);
            for &fluid_type in &ext.fluid_type {
                hasher.update(&fluid_type.to_le_bytes());
            }
            hasher.update(&ext.fluid_level);
            for &temp in &ext.temperature {
                hasher.update(&temp.to_le_bytes());
            }
            for &pressure in &ext.pressure {
                hasher.update(&pressure.to_le_bytes());
            }
        }
    }

    // Hash sparse latent-heat remainders in deterministic sorted LocalPos order.
    let latent = chunk.latent_heat_entries();
    hasher.update(&(latent.len() as u64).to_le_bytes());
    for (local, joules) in latent {
        hasher.update(&[local.x, local.y, local.z]);
        hash_f32(hasher, joules);
    }

    // Hash sparse block entities deterministically.
    match chunk.block_entities() {
        None => {
            hasher.update(&[0]);
        }
        Some(entities) if entities.is_empty() => {
            hasher.update(&[0]);
        }
        Some(entities) => {
            hasher.update(&[1]);
            let encoded = encode_block_entities(entities);
            hasher.update(&(encoded.len() as u64).to_le_bytes());
            hasher.update(&encoded);
        }
    }
}

fn hash_chunk_coord(hasher: &mut blake3::Hasher, coord: ChunkCoord) {
    hasher.update(&coord.x.to_le_bytes());
    hasher.update(&coord.y.to_le_bytes());
    hasher.update(&coord.z.to_le_bytes());
}

fn hash_world_pos(hasher: &mut blake3::Hasher, pos: WorldPos) {
    hasher.update(&pos.x.to_le_bytes());
    hasher.update(&pos.y.to_le_bytes());
    hasher.update(&pos.z.to_le_bytes());
}

fn hash_f32(hasher: &mut blake3::Hasher, value: f32) {
    // Normalize -0.0 to +0.0 for cross-platform bit stability.
    let canonical = if value == 0.0 { 0.0_f32 } else { value };
    hasher.update(&canonical.to_bits().to_le_bytes());
}

fn hash_f64(hasher: &mut blake3::Hasher, value: f64) {
    let canonical = if value == 0.0 { 0.0_f64 } else { value };
    hasher.update(&canonical.to_bits().to_le_bytes());
}

fn hash_vec3(hasher: &mut blake3::Hasher, v: Vec3) {
    hash_f32(hasher, v.x);
    hash_f32(hasher, v.y);
    hash_f32(hasher, v.z);
}

fn hash_dvec3(hasher: &mut blake3::Hasher, v: DVec3) {
    hash_f64(hasher, v.x);
    hash_f64(hasher, v.y);
    hash_f64(hasher, v.z);
}

fn hash_dquat(hasher: &mut blake3::Hasher, q: DQuat) {
    hash_f64(hasher, q.x);
    hash_f64(hasher, q.y);
    hash_f64(hasher, q.z);
    hash_f64(hasher, q.w);
}
