use std::path::PathBuf;

use clap::Parser;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::item::{Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_net::{
    ChunkDataPacket, ClientPacket, PlayerId, PredictedInput, PredictedState, PredictionHistory,
    RoutedPacket, ScriptId, ServerPacket, SessionId, Tick,
};
use cosmos_planet::{
    GameWorld, PlanetDef, PlanetRegistry, VegetationRegistry, gather_event_for_material,
    insert_stack, place_voxel_for_player, remove_voxel_for_player, starter_inventory,
};
use cosmos_script::{
    ComputeChip, GlobalScriptBudget, ProcessorId, ProcessorInstance, ScriptModule, ScriptRuntime,
    ScriptSource, ScriptValidator,
};
use cosmos_storage::{ChunkRecord, StorageDatabase, chunk_coord_key};
use tracing::info;

#[derive(Debug, Parser)]
struct ServerArgs {
    #[arg(long, default_value = "cosmos-server.redb")]
    storage: PathBuf,
    #[arg(long, default_value_t = 1)]
    prewarm_radius: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ServerConfig {
    protocol: u32,
    prewarm_radius: i32,
    script_budget: GlobalScriptBudget,
}

impl ServerConfig {
    const CURRENT_PROTOCOL: u32 = 1;

    const fn new(prewarm_radius: i32) -> Self {
        Self {
            protocol: Self::CURRENT_PROTOCOL,
            prewarm_radius,
            script_budget: GlobalScriptBudget {
                fuel_ceiling_per_tick: 1_000_000,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConnectedClient {
    player: PlayerId,
    session: SessionId,
    subscribed_region: Option<cosmos_net::SubscribeRegion>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlayerState {
    player: PlayerId,
    session: SessionId,
    position: WorldPos,
    connected: bool,
    inventory: Inventory,
    achievements: PlayerAchievements,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptSaveRequest {
    id: ScriptId,
    pos: WorldPos,
    source_code: String,
    wasm_bytes: Vec<u8>,
}

#[derive(Debug)]
struct Server {
    config: ServerConfig,
    tick: Tick,
    world: GameWorld,
    active_planet: PlanetDef,
    items: ItemRegistry,
    materials: MaterialRegistry,
    achievements: AchievementRegistry,
    clients: Vec<ConnectedClient>,
    players: Vec<PlayerState>,
    prediction: PredictionHistory,
    script_runtime: ScriptRuntime,
    script_validator: ScriptValidator,
    storage: StorageDatabase,
    next_player_id: u64,
}

impl Server {
    fn new(storage_path: impl Into<PathBuf>) -> Self {
        let storage_path = storage_path.into();
        let planets = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("failed to parse assets/planets.toml");
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("failed to parse assets/materials.toml");
        let items = ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("failed to parse assets/items.toml");
        let biomes = BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("failed to parse assets/biomes.toml");
        let vegetation = VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("failed to parse assets/vegetation.toml");
        let achievements = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/achievements.toml"
        )))
        .expect("failed to parse assets/achievements.toml");
        let pois = PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("failed to parse assets/pois.toml");
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        let mut world = GameWorld::new(planets, biomes, vegetation, pois);
        world.prewarm_spawn_area(&active_planet, 1);
        let script_validator = ScriptValidator::new().expect("create script validator");
        let storage = StorageDatabase::open(storage_path).expect("open server storage");
        Self {
            config: ServerConfig::new(1),
            tick: Tick(0),
            world,
            active_planet,
            items,
            materials,
            achievements,
            clients: Vec::new(),
            players: Vec::new(),
            prediction: PredictionHistory::new(),
            script_runtime: ScriptRuntime::new(),
            script_validator,
            storage,
            next_player_id: 1,
        }
    }

    fn with_config(storage_path: impl Into<PathBuf>, config: ServerConfig) -> Self {
        let mut server = Self::new(storage_path);
        server.config = config;
        server.world = GameWorld::new(
            PlanetRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/planets.toml"
            )))
            .expect("failed to parse assets/planets.toml"),
            BiomeRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/biomes.toml"
            )))
            .expect("failed to parse assets/biomes.toml"),
            VegetationRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/vegetation.toml"
            )))
            .expect("failed to parse assets/vegetation.toml"),
            PoiRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/pois.toml"
            )))
            .expect("failed to parse assets/pois.toml"),
        );
        server
            .world
            .prewarm_spawn_area(&server.active_planet, config.prewarm_radius);
        server
    }

    fn connect(&mut self, session: SessionId, protocol: u32) -> Vec<RoutedPacket<ServerPacket>> {
        let player = PlayerId(self.next_player_id);
        self.next_player_id += 1;
        let spawn = self
            .active_planet
            .spawn_point
            .expect("start planet spawn point missing");
        self.clients.push(ConnectedClient {
            player,
            session,
            subscribed_region: None,
        });
        self.players.push(PlayerState {
            player,
            session,
            position: spawn,
            connected: true,
            inventory: starter_inventory(&self.items, &self.materials, &self.active_planet),
            achievements: PlayerAchievements::new(),
        });
        let mut outgoing = vec![ServerPacket::welcome(self.config.protocol).into_routed()];
        if protocol != self.config.protocol {
            outgoing.push(
                ServerPacket::error(format!(
                    "client protocol {} does not match server protocol {}",
                    protocol, self.config.protocol
                ))
                .into_routed(),
            );
        }
        outgoing.push(ServerPacket::PlayerJoined { player }.into_routed());
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(spawn),
            }
            .into_routed(),
        );
        outgoing
    }

    fn disconnect(&mut self, session: SessionId) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(index) = self
            .clients
            .iter()
            .position(|client| client.session == session)
        else {
            return Vec::new();
        };
        let player = self.clients.remove(index).player;
        let state = self.player_mut(player);
        state.connected = false;
        vec![ServerPacket::PlayerLeft { player }.into_routed()]
    }

    fn handle_client_packet(
        &mut self,
        session: SessionId,
        packet: ClientPacket,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        match packet {
            ClientPacket::Hello { session, protocol } => self.connect(session, protocol),
            ClientPacket::Ping { at } => vec![ServerPacket::pong(at).into_routed()],
            ClientPacket::Subscribe { region } => self.handle_subscribe(session, region),
            ClientPacket::Input { tick } => self.handle_input(session, tick),
            ClientPacket::PlaceVoxel { pos, material } => {
                self.handle_place_voxel(session, pos, material)
            }
            ClientPacket::RemoveVoxel { pos } => self.handle_remove_voxel(session, pos),
            ClientPacket::ChatSend { content } => {
                vec![ServerPacket::chat_broadcast(player_name(session), content).into_routed()]
            }
            ClientPacket::ScriptSave {
                id,
                pos,
                source_code,
                wasm_bytes,
            } => self.handle_script_save(
                session,
                ScriptSaveRequest {
                    id,
                    pos,
                    source_code,
                    wasm_bytes,
                },
            ),
            ClientPacket::ScriptRun { pos } => vec![
                ServerPacket::ScriptOutput {
                    pos,
                    text: format!("processor at {:?} scheduled", pos),
                }
                .into_routed(),
            ],
            ClientPacket::ScriptStop { pos } => vec![
                ServerPacket::ScriptOutput {
                    pos,
                    text: format!("processor at {:?} paused", pos),
                }
                .into_routed(),
            ],
            ClientPacket::VoiceFrame { opus_data } => {
                let player = self.player_for_session(session).player;
                let position = player_position_wire(self.player_for_session(session).position);
                vec![
                    ServerPacket::VoiceFrame {
                        sender: player,
                        opus_data,
                        position,
                    }
                    .into_routed(),
                ]
            }
        }
    }

    fn handle_subscribe(
        &mut self,
        session: SessionId,
        region: cosmos_net::SubscribeRegion,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(client) = self
            .clients
            .iter_mut()
            .find(|client| client.session == session)
        else {
            return vec![ServerPacket::error("unknown session").into_routed()];
        };
        client.subscribed_region = Some(region.clone());
        self.chunk_packets_for_region(&region)
            .into_iter()
            .map(|packet| ServerPacket::ChunkData(packet).into_routed())
            .collect()
    }

    fn handle_input(&mut self, session: SessionId, tick: Tick) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let position = {
            let state = self.player_mut(player);
            state.position.x += 1;
            state.position
        };
        self.prediction.push_input(PredictedInput { tick });
        self.prediction.push_state(PredictedState {
            tick,
            player_pos: position,
        });
        vec![
            ServerPacket::Ack { tick }.into_routed(),
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(position),
            }
            .into_routed(),
        ]
    }

    fn handle_place_voxel(
        &mut self,
        session: SessionId,
        pos: WorldPos,
        material: u16,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let placed = place_voxel_for_player(&mut self.world, &self.materials, pos, material);
        let mut outgoing = vec![
            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material }).into_routed(),
        ];
        if placed {
            let unlocked = {
                let registry = self.achievements.clone();
                self.player_mut(player)
                    .achievements
                    .apply_event("build_shelter", 1, &registry)
            };
            for achievement in unlocked {
                outgoing.push(
                    ServerPacket::AchievementUnlock {
                        achievement_id: achievement.as_str().to_owned(),
                    }
                    .into_routed(),
                );
            }
        }
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(self.player_for_session(session).position),
            }
            .into_routed(),
        );
        outgoing
    }

    fn handle_remove_voxel(
        &mut self,
        session: SessionId,
        pos: WorldPos,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let Some(material) = remove_voxel_for_player(&mut self.world, pos) else {
            return Vec::new();
        };
        let mut outgoing = vec![
            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material: 0 }).into_routed(),
        ];
        let item = self
            .items
            .item_for_material(material)
            .unwrap_or_else(|| panic!("missing item for material {material}"));
        let durability = self.items[item].default_durability();
        let items = self.items.clone();
        {
            let player_state = self.player_mut(player);
            insert_stack(
                &mut player_state.inventory,
                &items,
                ItemStack {
                    item,
                    count: 1,
                    durability,
                },
            );
        }
        if let Some(event) = gather_event_for_material(&self.materials, material) {
            let unlocked = {
                let registry = self.achievements.clone();
                self.player_mut(player)
                    .achievements
                    .apply_event(event, 1, &registry)
            };
            for achievement in unlocked {
                outgoing.push(
                    ServerPacket::AchievementUnlock {
                        achievement_id: achievement.as_str().to_owned(),
                    }
                    .into_routed(),
                );
            }
        }
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(self.player_for_session(session).position),
            }
            .into_routed(),
        );
        outgoing
    }

    fn handle_script_save(
        &mut self,
        session: SessionId,
        request: ScriptSaveRequest,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let processor = ProcessorInstance::new(
            ProcessorId(request.id.0),
            request.pos,
            ComputeChip::SiliconControl,
            ScriptSource {
                processor_pos: request.pos,
                source_code: request.source_code.clone().into_bytes(),
            },
            ScriptModule {
                processor_pos: request.pos,
                wasm_bytes: request.wasm_bytes.clone(),
            },
        );
        match self
            .script_runtime
            .validate_and_upsert(&self.script_validator, processor)
        {
            Ok(()) => vec![
                ServerPacket::ScriptSaved {
                    id: request.id,
                    tick: self.tick,
                }
                .into_routed(),
                ServerPacket::ScriptData {
                    script: cosmos_net::ScriptData {
                        pos: request.pos,
                        source_code: request.source_code,
                        wasm_bytes: request.wasm_bytes,
                    },
                }
                .into_routed(),
                ServerPacket::EntityUpdate {
                    player,
                    position: player_position_wire(self.player_for_session(session).position),
                }
                .into_routed(),
            ],
            Err(error) => vec![
                ServerPacket::ScriptError {
                    pos: request.pos,
                    error: error.to_string(),
                }
                .into_routed(),
            ],
        }
    }

    fn tick_n(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.tick = Tick(self.tick.0 + 1);
        }
    }

    fn player_position(&self, player_index: usize) -> WorldPos {
        self.players[player_index].position
    }

    fn generate_and_modify_world(&mut self) {
        let spawn = self.active_planet.spawn_point.expect("spawn point missing");
        let _ = self.world.set_voxel_lazy(
            spawn,
            Voxel {
                material: 7,
                temperature: 333,
                ..Voxel::VACUUM
            },
        );
        self.persist_dirty_chunks();
    }

    fn world_hash(&self) -> u64 {
        let mut hash = 0u64;
        for (coord, chunk) in self.world.voxels().iter_chunks() {
            hash ^= coord_hash(*coord);
            let packet = ChunkDataPacket::encode_chunk(chunk).expect("encode chunk packet");
            for byte in packet.compressed_bytes {
                hash = hash.rotate_left(5) ^ u64::from(byte);
            }
        }
        hash
    }

    fn reload_chunk(&mut self, coord: ChunkCoord) {
        let Some(record) = self
            .storage
            .load_chunk(chunk_coord_key(coord))
            .expect("load persisted chunk")
        else {
            return;
        };
        let packet = ChunkDataPacket {
            coord: record.coord,
            compressed_bytes: record.compressed_chunk,
        };
        let chunk = packet.decode_chunk().expect("decode persisted chunk");
        self.world.voxels_mut().insert_chunk(chunk);
    }

    fn persist_dirty_chunks(&mut self) {
        let dirty = self.world.voxels().dirty_chunks().collect::<Vec<_>>();
        let records = dirty
            .iter()
            .map(|&coord| {
                let chunk = self
                    .world
                    .voxels()
                    .get_chunk(coord)
                    .expect("dirty chunk must exist for persistence");
                let packet = ChunkDataPacket::encode_chunk(chunk).expect("encode dirty chunk");
                ChunkRecord {
                    coord,
                    compressed_chunk: packet.compressed_bytes,
                }
            })
            .collect::<Vec<_>>();
        let batch = records
            .into_iter()
            .map(|record| cosmos_storage::DirtyChunk { record })
            .collect::<Vec<_>>();
        self.storage
            .write_chunk_batch(&batch)
            .expect("persist dirty chunks");
        self.world.voxels_mut().clear_dirty();
    }

    fn chunk_packets_for_region(
        &mut self,
        region: &cosmos_net::SubscribeRegion,
    ) -> Vec<ChunkDataPacket> {
        let mut packets = Vec::new();
        for coord in chunk_coords_in_radius(region.center, region.radius) {
            let chunk = self
                .world
                .ensure_chunk(coord)
                .expect("subscribe region must map to a generated chunk");
            packets.push(ChunkDataPacket::encode_chunk(chunk).expect("encode subscribed chunk"));
        }
        packets.sort_by_key(|packet| manhattan_distance(packet.coord, region.center));
        packets
    }

    fn player_for_session(&self, session: SessionId) -> &PlayerState {
        let player = self
            .clients
            .iter()
            .find(|client| client.session == session)
            .expect("connected session missing client")
            .player;
        self.players
            .iter()
            .find(|state| state.player == player)
            .expect("connected client missing player state")
    }

    fn player_mut(&mut self, player: PlayerId) -> &mut PlayerState {
        self.players
            .iter_mut()
            .find(|state| state.player == player)
            .expect("player state missing")
    }
}

fn coord_hash(coord: ChunkCoord) -> u64 {
    (coord.x as u64).wrapping_mul(0x9E37_79B1)
        ^ (coord.y as u64).wrapping_mul(0x85EB_CA77)
        ^ (coord.z as u64).wrapping_mul(0xC2B2_AE3D)
}

fn player_name(session: SessionId) -> String {
    format!("player-{}", session.0)
}

fn player_position_wire(pos: WorldPos) -> cosmos_net::Vec3Wire {
    cosmos_net::Vec3Wire::new(pos.x as f32, pos.y as f32, pos.z as f32)
}

fn manhattan_distance(a: ChunkCoord, b: ChunkCoord) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()
}

fn chunk_coords_in_radius(center: ChunkCoord, radius: u32) -> Vec<ChunkCoord> {
    let radius = i32::try_from(radius).expect("subscribe radius overflowed i32");
    let mut coords = Vec::new();
    for dz in -radius..=radius {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                coords.push(ChunkCoord {
                    x: center.x + dx,
                    y: center.y + dy,
                    z: center.z + dz,
                });
            }
        }
    }
    coords
}

fn main() {
    tracing_subscriber::fmt::init();
    let args = ServerArgs::parse();
    let mut server = Server::with_config(args.storage, ServerConfig::new(args.prewarm_radius));
    info!(
        tick = server.tick.0,
        chunks = server.world.len(),
        "server bootstrap complete"
    );
    server.tick_n(1);
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::{Server, ServerConfig};
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_net::{
        ChunkDataPacket, ChunkSnapshotField, ClientPacket, PacketKind, ProtocolError, ScriptId,
        ServerPacket, SessionId, StreamChannel,
    };

    #[test]
    fn hello_and_subscribe_stream_spawn_chunks_in_distance_order() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));

        let hello = server.handle_client_packet(SessionId(7), ClientPacket::hello(SessionId(7), 1));
        assert!(matches!(hello[0].packet, ServerPacket::Welcome { .. }));
        assert_eq!(hello[0].route.channel, StreamChannel::Chat);

        let packets = server.handle_client_packet(
            SessionId(7),
            ClientPacket::Subscribe {
                region: cosmos_net::SubscribeRegion {
                    center: ChunkCoord { x: 0, y: 0, z: 0 },
                    radius: 1,
                },
            },
        );
        assert_eq!(packets.len(), 27);
        assert!(
            packets
                .iter()
                .all(|packet| packet.route.channel == StreamChannel::ChunkData)
        );
        let distances = packets
            .iter()
            .map(|packet| match &packet.packet {
                ServerPacket::ChunkData(chunk) => {
                    chunk.coord.x.abs() + chunk.coord.y.abs() + chunk.coord.z.abs()
                }
                _ => unreachable!("subscribe only emits chunk packets"),
            })
            .collect::<Vec<_>>();
        assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn input_and_voxel_ops_emit_ack_and_authoritative_updates() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(1), ClientPacket::hello(SessionId(1), 1));

        let input = server.handle_client_packet(
            SessionId(1),
            ClientPacket::Input {
                tick: cosmos_net::Tick(3),
            },
        );
        assert!(matches!(input[0].packet, ServerPacket::Ack { .. }));
        assert!(matches!(input[1].packet, ServerPacket::EntityUpdate { .. }));

        let voxel = server.handle_client_packet(
            SessionId(1),
            ClientPacket::PlaceVoxel {
                pos: WorldPos { x: 0, y: 0, z: 0 },
                material: 4,
            },
        );
        assert!(matches!(voxel[0].packet, ServerPacket::VoxelChange(_)));
        assert_eq!(voxel[0].route.channel, StreamChannel::VoxelOps);
        assert_eq!(
            server
                .world
                .get_voxel_lazy(WorldPos { x: 0, y: 0, z: 0 })
                .material,
            4
        );
    }

    #[test]
    fn script_save_validates_and_returns_script_packets() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(2), ClientPacket::hello(SessionId(2), 1));

        let packets = server.handle_client_packet(
            SessionId(2),
            ClientPacket::ScriptSave {
                id: ScriptId(9),
                pos: WorldPos { x: 1, y: 2, z: 3 },
                source_code: "pass".into(),
                wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
            },
        );
        assert!(matches!(
            packets[0].packet,
            ServerPacket::ScriptSaved { .. }
        ));
        assert!(matches!(packets[1].packet, ServerPacket::ScriptData { .. }));
        assert_eq!(packets[0].route.channel, StreamChannel::Scripts);
        assert_eq!(packets[1].route.channel, StreamChannel::Scripts);
    }

    #[test]
    fn chunk_packets_round_trip_chunk_data() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let packets = server.chunk_packets_for_region(&cosmos_net::SubscribeRegion {
            center: ChunkCoord { x: 0, y: 0, z: 0 },
            radius: 0,
        });
        let chunk = packets[0].decode_chunk().expect("decode chunk");
        let round_trip = ChunkDataPacket::encode_chunk(&chunk).expect("re-encode chunk");
        assert_eq!(round_trip.coord, packets[0].coord);
    }

    #[test]
    fn world_state_persists_across_restart() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        server.generate_and_modify_world();
        let snapshot_hash = server.world_hash();
        drop(server);

        let mut server2 = Server::with_config(&path, ServerConfig::new(1));
        let spawn = server2.active_planet.spawn_point.expect("spawn point");
        let (coord, _) = spawn.to_chunk_and_local();
        server2.reload_chunk(coord);
        let recovered_hash = server2.world_hash();
        assert_eq!(snapshot_hash, recovered_hash);
    }

    #[test]
    fn protocol_error_helpers_are_typed() {
        let error = ProtocolError::packet_decode(PacketKind::Server, "bad packet");
        assert!(matches!(
            error,
            ProtocolError::PacketDecode {
                kind: PacketKind::Server,
                ..
            }
        ));
        let mismatch = ProtocolError::chunk_snapshot_len(ChunkSnapshotField::Pressure, 32, 1);
        assert!(matches!(
            mismatch,
            ProtocolError::ChunkSnapshotLenMismatch {
                field: ChunkSnapshotField::Pressure,
                expected: 32,
                actual: 1,
            }
        ));
    }

    #[test]
    fn disconnect_marks_player_offline_and_emits_leave_packet() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(3), ClientPacket::hello(SessionId(3), 1));
        assert_eq!(
            server.player_position(0),
            server.active_planet.spawn_point.expect("spawn point")
        );

        let packets = server.disconnect(SessionId(3));
        assert!(matches!(packets[0].packet, ServerPacket::PlayerLeft { .. }));
        assert!(!server.players[0].connected);
    }
}
