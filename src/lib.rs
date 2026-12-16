//! Cosmos voxel sandbox client library.

/// Client-side NPC and creature actor interpolation.
pub mod actors;
/// Portable `.cosmosbp` blueprint serialization and QR export.
pub mod blueprint;
/// First-person camera state and orientation helpers.
pub mod camera;
/// Continuous SI-gravity falling granular block physics and dynamic-body rendering.
pub mod falling_blocks;
/// Playable singleplayer and multiplayer game modes.
pub mod game_mode;
/// Runtime localization loader and template interpolation.
pub mod i18n;
/// Local Ed25519 player identity, BIP-39 recovery, and friend list.
pub mod identity;
/// Active in-game session state, simulation loop, and HUD snapshots.
pub mod ingame;
/// Player block interaction, crafting, inventory, and build tools.
pub mod interaction;
/// Loading screen phases and progress tracking.
pub mod loading;
/// Start menu state and navigation actions.
pub mod menu;
/// Textual/headless view-model helpers for start menu and loading screens.
pub mod menu_view;
/// Client-side QUIC networking transport and handshake.
pub mod network_client;
/// Background multiplayer session coordinator and channel types.
pub mod network_session;
pub mod player;
/// Singleplayer world save slots, metadata, and zip archive export/import.
pub mod save;
/// Client-side processor script registry and execution helpers.
pub mod scripting;
/// Persisted client settings, keybindings, and settings UI state.
pub mod settings;
/// Dynamic GPU renderer bridge for mobile voxel ships.
pub mod ship_render;
pub mod streaming;
pub mod world_time;
