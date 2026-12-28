//! Per-client spatial interest filtering for chunks, voxel edits, entities, and proximity voice.
//!
//! Ensures the server never broadcasts world updates globally to clients outside the relevant
//! spatial region and streams chunks ordered closest-first.

use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, WorldPos};
use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::endpoint::chunk_distance_sq;
use crate::protocol::{DatagramPacket, ServerPacket, SessionId};

/// Default chunk streaming view radius (8 chunks = 256 m).
pub const DEFAULT_CHUNK_VIEW_RADIUS: u32 = 8;

/// Default proximity voice hearing radius in SI metres.
pub const DEFAULT_VOICE_RADIUS_M: f64 = 64.0;

/// Result of updating a client's spatial interest center chunk.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChunkInterestDiff {
    /// Newly relevant chunks ordered closest-first (deterministic coordinate tie-breaking).
    pub to_load: Vec<ChunkCoord>,
    /// Previously loaded chunks that moved outside the view sphere.
    pub to_unload: Vec<ChunkCoord>,
}

/// Per-client spatial interest state in the shared universe coordinate space.
#[derive(Debug, Clone)]
pub struct SpatialInterest {
    center_pos: DVec3,
    center_chunk: ChunkCoord,
    chunk_radius: u32,
    entity_radius_m: f64,
    voice_radius_m: f64,
    loaded_chunks: FxHashSet<ChunkCoord>,
}

impl SpatialInterest {
    /// Creates a new [`SpatialInterest`] centered at `center_pos` with `chunk_radius`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn new(center_pos: DVec3, chunk_radius: u32, voice_radius_m: f64) -> Self {
        let entity_radius_m = f64::from(chunk_radius.max(1)) * (CHUNK_SIZE as f64);
        Self {
            center_pos,
            center_chunk: chunk_coord_from_dvec3(center_pos),
            chunk_radius,
            entity_radius_m,
            voice_radius_m: voice_radius_m.max(0.0),
            loaded_chunks: FxHashSet::default(),
        }
    }

    /// Overrides the entity/creature visibility radius in SI metres.
    #[must_use]
    pub const fn with_entity_radius_m(mut self, entity_radius_m: f64) -> Self {
        self.entity_radius_m = entity_radius_m.max(0.0);
        self
    }

    /// Returns the player's current continuous world position in SI metres.
    #[must_use]
    pub const fn center_pos(&self) -> DVec3 {
        self.center_pos
    }

    /// Returns the player's current center [`ChunkCoord`].
    #[must_use]
    pub const fn center_chunk(&self) -> ChunkCoord {
        self.center_chunk
    }

    /// Returns the active spherical chunk view radius.
    #[must_use]
    pub const fn chunk_radius(&self) -> u32 {
        self.chunk_radius
    }

    /// Returns the set of chunk coordinates currently tracked as streamed to this client.
    #[must_use]
    pub const fn loaded_chunks(&self) -> &FxHashSet<ChunkCoord> {
        &self.loaded_chunks
    }

    /// Marks `coord` as having been streamed to this client.
    pub fn mark_chunk_loaded(&mut self, coord: ChunkCoord) {
        self.loaded_chunks.insert(coord);
    }

    /// Updates the client's continuous world position and returns any chunk load/unload diff.
    pub fn update_position(&mut self, new_pos: DVec3) -> ChunkInterestDiff {
        self.center_pos = new_pos;
        let new_chunk = chunk_coord_from_dvec3(new_pos);
        self.update_region(new_chunk, self.chunk_radius)
    }

    /// Updates the client's chunk view sphere and returns distance-sorted chunks to load/unload.
    pub fn update_region(&mut self, new_center: ChunkCoord, new_radius: u32) -> ChunkInterestDiff {
        self.center_chunk = new_center;
        self.chunk_radius = new_radius;
        let r = i32::try_from(new_radius).unwrap_or(i32::MAX);
        let radius_sq = u64::from(new_radius).saturating_mul(u64::from(new_radius));

        let mut to_unload: Vec<ChunkCoord> = self
            .loaded_chunks
            .iter()
            .copied()
            .filter(|&coord| chunk_distance_sq(new_center, coord) > radius_sq)
            .collect();
        for coord in &to_unload {
            self.loaded_chunks.remove(coord);
        }
        to_unload.sort_by_key(|c| (c.x, c.y, c.z));

        let mut to_load = Vec::new();
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    let coord = ChunkCoord {
                        x: new_center.x.saturating_add(dx),
                        y: new_center.y.saturating_add(dy),
                        z: new_center.z.saturating_add(dz),
                    };
                    if chunk_distance_sq(new_center, coord) <= radius_sq
                        && !self.loaded_chunks.contains(&coord)
                    {
                        to_load.push(coord);
                    }
                }
            }
        }
        to_load.sort_by_key(|&coord| {
            (
                chunk_distance_sq(new_center, coord),
                coord.x,
                coord.y,
                coord.z,
            )
        });

        ChunkInterestDiff { to_load, to_unload }
    }

    /// Returns `true` if `coord` lies within this client's spherical chunk view region.
    #[must_use]
    pub fn contains_chunk(&self, coord: ChunkCoord) -> bool {
        let radius_sq = u64::from(self.chunk_radius).saturating_mul(u64::from(self.chunk_radius));
        chunk_distance_sq(self.center_chunk, coord) <= radius_sq
    }

    /// Returns `true` if a voxel edit at `pos` affects a chunk inside this client's view sphere.
    #[must_use]
    pub fn is_voxel_relevant(&self, pos: WorldPos) -> bool {
        let (chunk, _) = pos.to_chunk_and_local();
        self.contains_chunk(chunk)
    }

    /// Returns `true` if an entity at `world_pos` is within this client's entity interest radius.
    #[must_use]
    pub fn is_entity_visible(&self, world_pos: DVec3) -> bool {
        self.center_pos.distance_squared(world_pos) <= self.entity_radius_m * self.entity_radius_m
    }

    /// Returns `true` if a voice source at `source_pos` is within this client's voice hearing radius.
    #[must_use]
    pub fn is_voice_audible(&self, source_pos: DVec3) -> bool {
        self.center_pos.distance_squared(source_pos) <= self.voice_radius_m * self.voice_radius_m
    }

    /// Returns `true` if `packet` should be delivered to this client under spatial interest rules.
    #[must_use]
    pub fn should_receive_server_packet(&self, packet: &ServerPacket) -> bool {
        match packet {
            ServerPacket::ChunkData(chunk) => self.contains_chunk(chunk.coord),
            ServerPacket::VoxelChange(change) => self.is_voxel_relevant(change.pos),
            // Pose deltas refer to shapes delivered on an earlier tick.
            // This stateless filter cannot drop part of that ordered stream
            // when an observer crosses the visibility boundary.
            ServerPacket::Terrain(update) => {
                !update.spawned.is_empty()
                    || !update.moved.is_empty()
                    || !update.settled.is_empty()
                    || update
                        .edits
                        .iter()
                        .any(|cell| self.is_voxel_relevant(cell.pos))
            }
            ServerPacket::EntityUpdate { position, .. } => {
                self.is_entity_visible(position.to_dvec3())
            }
            ServerPacket::CreatureSpawn(spawn) => {
                self.is_entity_visible(world_pos_center(spawn.pose.position))
            }
            ServerPacket::CreatureUpdate(update) => {
                self.is_entity_visible(world_pos_center(update.pose.position))
            }
            ServerPacket::CreatureDeath(death) => {
                self.is_entity_visible(world_pos_center(death.pose.position))
            }
            ServerPacket::VoiceFrame { position, .. } => self.is_voice_audible(position.to_dvec3()),
            ServerPacket::ScriptOutput { pos, .. } | ServerPacket::ScriptError { pos, .. } => {
                self.is_voxel_relevant(*pos)
            }
            ServerPacket::ScriptData { script } => self.is_voxel_relevant(script.pos),
            // Global session/control packets always deliver to the client.
            ServerPacket::Welcome { .. }
            | ServerPacket::AuthChallenge { .. }
            | ServerPacket::Pong { .. }
            | ServerPacket::Ack { .. }
            | ServerPacket::PlayerJoined { .. }
            | ServerPacket::PlayerLeft { .. }
            | ServerPacket::PlayerRoster { .. }
            | ServerPacket::ChatBroadcast { .. }
            | ServerPacket::ScriptSaved { .. }
            | ServerPacket::AchievementUnlock { .. }
            | ServerPacket::TimeSync { .. }
            | ServerPacket::Error { .. } => true,
        }
    }

    /// Returns `true` if `datagram` lies within this client's spatial interest region.
    #[must_use]
    pub fn should_receive_datagram(&self, datagram: &DatagramPacket) -> bool {
        match datagram {
            DatagramPacket::EntityState { position, .. } => {
                self.is_entity_visible(position.to_dvec3())
            }
            DatagramPacket::CreatureState { update, .. } => {
                self.is_entity_visible(world_pos_center(update.pose.position))
            }
            DatagramPacket::ServerVoice { position, .. } => {
                self.is_voice_audible(position.to_dvec3())
            }
            DatagramPacket::ClientVoice { .. } => false,
        }
    }
}

/// Manages spatial interest regions for all connected sessions on the server.
#[derive(Debug, Default)]
pub struct InterestManager {
    clients: FxHashMap<SessionId, SpatialInterest>,
}

impl InterestManager {
    /// Creates an empty [`InterestManager`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a client's spatial interest state.
    pub fn register(&mut self, session: SessionId, interest: SpatialInterest) {
        self.clients.insert(session, interest);
    }

    /// Removes a disconnected client from interest tracking.
    pub fn remove(&mut self, session: SessionId) -> Option<SpatialInterest> {
        self.clients.remove(&session)
    }

    /// Returns immutable access to a client's spatial interest state.
    #[must_use]
    pub fn get(&self, session: SessionId) -> Option<&SpatialInterest> {
        self.clients.get(&session)
    }

    /// Returns mutable access to a client's spatial interest state.
    pub fn get_mut(&mut self, session: SessionId) -> Option<&mut SpatialInterest> {
        self.clients.get_mut(&session)
    }

    /// Returns all sessions whose view sphere covers the chunk containing `pos`.
    #[must_use]
    pub fn recipients_for_voxel(&self, pos: WorldPos) -> Vec<SessionId> {
        let mut out: Vec<SessionId> = self
            .clients
            .iter()
            .filter_map(|(&session, interest)| interest.is_voxel_relevant(pos).then_some(session))
            .collect();
        out.sort_by_key(|session| session.0);
        out
    }

    /// Returns all sessions within entity visibility range of `world_pos` (optionally excluding `exclude`).
    #[must_use]
    pub fn recipients_for_entity(
        &self,
        world_pos: DVec3,
        exclude: Option<SessionId>,
    ) -> Vec<SessionId> {
        let mut out: Vec<SessionId> = self
            .clients
            .iter()
            .filter_map(|(&session, interest)| {
                if Some(session) == exclude {
                    return None;
                }
                interest.is_entity_visible(world_pos).then_some(session)
            })
            .collect();
        out.sort_by_key(|session| session.0);
        out
    }

    /// Returns all sessions within proximity voice hearing radius of `source_pos`, excluding `sender`.
    #[must_use]
    pub fn recipients_for_voice(&self, source_pos: DVec3, sender: SessionId) -> Vec<SessionId> {
        let mut out: Vec<SessionId> = self
            .clients
            .iter()
            .filter_map(|(&session, interest)| {
                if session == sender {
                    return None;
                }
                interest.is_voice_audible(source_pos).then_some(session)
            })
            .collect();
        out.sort_by_key(|session| session.0);
        out
    }

    /// Filters a slice of server packets to only those relevant to `session`.
    #[must_use]
    pub fn filter_packets_for(
        &self,
        session: SessionId,
        packets: &[ServerPacket],
    ) -> Vec<ServerPacket> {
        let Some(interest) = self.clients.get(&session) else {
            return Vec::new();
        };
        packets
            .iter()
            .filter(|packet| interest.should_receive_server_packet(packet))
            .cloned()
            .collect()
    }
}

/// Converts a continuous SI world position (metres) into its containing [`ChunkCoord`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn chunk_coord_from_dvec3(pos: DVec3) -> ChunkCoord {
    let voxel = WorldPos {
        x: pos.x.floor() as i64,
        y: pos.y.floor() as i64,
        z: pos.z.floor() as i64,
    };
    let (chunk, _) = voxel.to_chunk_and_local();
    chunk
}

/// Converts an integer voxel coordinate to its voxel center in SI metres.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn world_pos_center(pos: WorldPos) -> DVec3 {
    DVec3::new(pos.x as f64 + 0.5, pos.y as f64 + 0.5, pos.z as f64 + 0.5)
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use glam::DVec3;

    use super::{InterestManager, SpatialInterest};
    use crate::protocol::{
        DatagramPacket, PlayerId, ServerPacket, SessionId, Tick, Vec3Wire, VoxelChange,
    };

    #[test]
    fn spatial_interest_filters_distant_entities_voice_and_voxels() {
        let mut manager = InterestManager::new();
        manager.register(
            SessionId(1),
            SpatialInterest::new(DVec3::new(0.0, 0.0, 0.0), 2, 40.0),
        );
        manager.register(
            SessionId(2),
            SpatialInterest::new(DVec3::new(500.0, 0.0, 0.0), 2, 40.0),
        );

        // Voxel edit near origin only reaches session 1.
        let voxel_targets = manager.recipients_for_voxel(WorldPos { x: 5, y: 0, z: 5 });
        assert_eq!(voxel_targets, vec![SessionId(1)]);

        // Voice at (20, 0, 0) from session 1 reaches nobody (session 2 is 480 m away).
        assert_eq!(
            manager.recipients_for_voice(DVec3::new(20.0, 0.0, 0.0), SessionId(1)),
            Vec::<SessionId>::new()
        );

        // Move session 2 within 30 m of origin -> voice and entity updates now reach session 2.
        manager
            .get_mut(SessionId(2))
            .expect("session 2 exists")
            .update_position(DVec3::new(30.0, 0.0, 0.0));
        assert_eq!(
            manager.recipients_for_voice(DVec3::new(5.0, 0.0, 0.0), SessionId(1)),
            vec![SessionId(2)]
        );
        assert_eq!(
            manager.recipients_for_entity(DVec3::new(5.0, 0.0, 0.0), Some(SessionId(1))),
            vec![SessionId(2)]
        );

        // Datagram filtering respects voice vs entity radius.
        let near_interest = manager.get(SessionId(1)).expect("session 1");
        let far_voice = DatagramPacket::ServerVoice {
            seq: 1,
            sender: PlayerId(2),
            position: Vec3Wire::new(100.0, 0.0, 0.0),
            opus_data: vec![1, 2, 3],
        };
        assert!(!near_interest.should_receive_datagram(&far_voice));

        let far_entity = DatagramPacket::EntityState {
            seq: 2,
            tick: Tick(5),
            player: PlayerId(2),
            position: Vec3Wire::new(500.0, 0.0, 0.0),
            velocity: Vec3Wire::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            grounded: true,
        };
        assert!(!near_interest.should_receive_datagram(&far_entity));

        // Packet list filter drops far voxel changes while retaining chat broadcasts.
        let filtered = manager.filter_packets_for(
            SessionId(1),
            &[
                ServerPacket::VoxelChange(VoxelChange {
                    pos: WorldPos {
                        x: 1000,
                        y: 0,
                        z: 0,
                    },
                    material: 2,
                }),
                ServerPacket::chat_broadcast("host", "hello"),
            ],
        );
        assert_eq!(filtered.len(), 1);
        assert!(matches!(filtered[0], ServerPacket::ChatBroadcast { .. }));
    }

    #[test]
    fn moving_terrain_keeps_its_shape_across_visibility_changes() {
        use cosmos_core::terrain::{FallingBody, FallingPose, TerrainCell, TerrainUpdate};
        use cosmos_core::voxel::Voxel;
        let mut observer = SpatialInterest::new(DVec3::ZERO, 1, 32.);
        let origin = WorldPos { x: 500, y: 2, z: 0 };
        let cell = TerrainCell {
            pos: WorldPos { x: 0, y: 0, z: 0 },
            voxel: Voxel::solid(3),
            latent_heat_j: 0.,
            placed: false,
        };
        let pose = FallingPose {
            id: 1,
            position_m: [500., 2., 0.],
            previous_position_m: [500., 2., 0.],
            velocity_m_s: [0.; 3],
        };
        let shape = FallingBody {
            origin,
            cells: [cell].into(),
            center_of_mass_m: [0.5; 3],
            pose,
        };
        let update = |frame| ServerPacket::Terrain(frame);
        let spawn = update(TerrainUpdate {
            spawned: vec![shape],
            ..TerrainUpdate::default()
        });
        let moving = update(TerrainUpdate {
            moved: vec![pose],
            ..TerrainUpdate::default()
        });
        let edits = vec![TerrainCell {
            pos: origin,
            ..cell
        }];
        let grid = update(TerrainUpdate {
            edits: edits.clone(),
            ..TerrainUpdate::default()
        });
        let landing = update(TerrainUpdate {
            edits,
            settled: vec![1],
            ..TerrainUpdate::default()
        });
        assert!(observer.should_receive_server_packet(&spawn));
        assert!(!observer.should_receive_server_packet(&grid));
        observer.update_position(DVec3::from_array(pose.position_m));
        assert!(observer.should_receive_server_packet(&moving));
        assert!(observer.should_receive_server_packet(&grid));
        observer.update_position(DVec3::ZERO);
        assert!(observer.should_receive_server_packet(&moving));
        assert!(observer.should_receive_server_packet(&landing));
    }

    #[test]
    fn chunk_diff_orders_nearest_first() {
        let mut interest = SpatialInterest::new(DVec3::ZERO, 2, 64.0);
        let diff = interest.update_region(ChunkCoord { x: 0, y: 0, z: 0 }, 2);
        assert_eq!(
            diff.to_load.first().copied(),
            Some(ChunkCoord { x: 0, y: 0, z: 0 })
        );
        for window in diff.to_load.windows(2) {
            let d0 = crate::endpoint::chunk_distance_sq(ChunkCoord { x: 0, y: 0, z: 0 }, window[0]);
            let d1 = crate::endpoint::chunk_distance_sq(ChunkCoord { x: 0, y: 0, z: 0 }, window[1]);
            assert!(d0 <= d1);
        }
    }
}
