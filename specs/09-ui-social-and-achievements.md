# 09. UI, Social Systems, and Achievements

## UI stack

The UI is built on:

- **winit** 0.30 for windowing and input event handling (`ApplicationHandler` trait API).
- **egui** 0.33 for all in-game UI (immediate mode).
- **egui-wgpu** 0.33 for rendering egui into the compute-driven pipeline (direct integration, no eframe).
- **egui-winit** 0.33 for bridging winit input events to egui.
- A compute-presented launch shell for menu and loading screens, sharing the same render infrastructure as the game.

## Application lifecycle

`src/app.rs` defines `AppScreen` as an explicit state machine:

```
AppScreen {
    StartMenu,
    Loading,
    InGame,
    Settings,
    Exiting,
}
```

### Start menu

The application always enters `StartMenu` first — never auto-skips to game. The start menu provides:

- New game / continue / settings / exit.
- Language selection (immediately effective).
- All text is localised via the `Localizer` system.

### Loading screen

`Loading` performs real world pre-warming, not a single-frame placeholder:

- Progress comes from actual spawn-area chunk generation: `completed_steps / total_steps`.
- Visible animation (spinner / pulse) using the same compute presenter pipeline — no second rendering architecture.
- Localised loading text updates with language changes.

### Settings

Settings is split into the categories defined in the table at the bottom of this spec.

## Localisation (i18n)

The `Localizer` (`src/i18n.rs`) provides runtime string lookup by key, with language-specific string tables loaded from locale files.

### Architecture

```
Localizer {
    current_locale: String,             // e.g. "en", "zh-CN", "ja"
    strings: FxHashMap<String, String>, // key → localised string
}
```

Locale files stored in `assets/i18n/`:

```
assets/i18n/
├── en.toml                            // English (default / fallback)
├── zh-CN.toml                         // Simplified Chinese
├── ja.toml                            // Japanese
├── ko.toml                            // Korean
└── ...
```

Each locale file maps string keys to localised text.

### TOML data file integration

Content-defining TOML files (`materials.toml`, `items.toml`, `creatures.toml`, `achievements.toml`, etc.) use i18n keys instead of hardcoded display names:

```toml
# materials.toml
[[material]]
id = "stone"
name = "material.stone"               # i18n key, resolved at display time
density = 2700.0
# ...
```

The `name` field in all registry definitions is an i18n key. Display code calls `localizer.get(def.name)` to obtain the localised string. Adding a new language requires only a new locale TOML file — no changes to material/item/creature definitions.

### Runtime switching & CJK typography

- Selected language persists in `settings.toml` across restarts (startup never resets the user's saved locale).
- Language can be changed at any time via the start menu or settings menu, reloading the `FxHashMap` locale table and updating `winit::Window::set_title` immediately without restart.
- Font fallback resolves cross-platform CJK proportional glyphs and preserves a true monospace family for the script editor and debug HUD across macOS, Linux, and Windows.
- Server-originated notifications, system broadcasts, and rejection errors transmit `(locale_key, params)` pairs rather than pre-formatted English strings so every connected client renders messages in its own active language.

### Fallback

Missing keys fall back to the English locale file. If the English key is also missing, the raw key string is displayed (e.g., "material.stone") — this makes missing translations immediately visible during development.

## In-game HUD

### Layout

```
┌──────────────────────────────────────────────────────────────┐
│ [Coords*]         [Compass/Direction]    [Achievement toast] │
│                                          [System messages]   │
│                                                              │
│                                                              │
│                         [+]  ← crosshair                     │
│                                                              │
│                                                              │
│                                                              │
│ [Chat messages]          [ selected item name ]              │
│                      [Temp/Rad/Injury*]  [O₂ bubbles*]       │
│                      [♥♥♥♥♥♥♥♥♥♥]        [🍗🍗🍗🍗🍗🍗🍗🍗🍗🍗]   │
│                      [1][2][3][4][5][6][7][8][9] ← hotbar    │
└──────────────────────────────────────────────────────────────┘
  * shown contextually only when active / non-nominal / enabled
```

### Survival indicators

- **Above hotbar, bottom centre** (aligned to hotbar width, no bottom-left panel):
  - **Primary row (always visible)**: Health hearts on the left, hunger icons on the right (10 discrete icons each, half-icon precision).
  - **Smart contextual row (shown only when non-nominal)**:
    - **Oxygen (`O₂`)**: 10 air bubbles right-aligned directly above hunger when oxygen drops below 100% or enters warning/critical.
    - **Body temperature (K)** and **Radiation (Sv)**: compact SI status pills left-aligned above health only when outside safe bounds or non-zero.
    - **Body part injury badge**: compact damaged-limb indicator left-aligned above health only when any body part falls below 100% (colour-coded green → yellow → red → dark, pulsing below 50%).
- **Warning overlay**: screen edge vignette effects for critical states (red pulse = low HP, blue tint = freezing, orange = overheating, green haze = radiation, darkening = low O₂).

### Hotbar

- Bottom centre: 9 slots showing 3D isometric voxel/tool icons.
- Number keys 1-9 for quick-select, scroll wheel to cycle.
- Selected slot highlighted with border.
- Selected item name floats cleanly above the survival status strip.
- Durability bar tucked inside the bottom edge of tool slots.

### Crosshair and interaction

- Centre crosshair for voxel targeting.
- Hit position + face normal from ray march GPU readback (one pixel read-back per frame).
- Target block highlight rendered in the compute composite pass as a thin, depth-occluded perimeter hairline on visible outer faces only — never drawing X-ray back/buried edges or tinting the block's surface material (no generic Break/Place popup over ordinary terrain; diagnostics appear only when holding the Signal Probe).

### Compass

- Top centre: cardinal direction indicator (N/S/E/W) with degree heading.
- Waypoint markers for: spawn point, bed, death location (temporary), custom markers.
- Planet name when looking at a planet in space.

### Coordinates

- Debug overlay (toggle with F3): world position (WorldPos), chunk coordinate, biome, light level, temperature (K), pressure (kPa), FPS, entity count.

## Chat system

Minecraft-style quick chat for player communication.

### Input

- **`T` key** opens chat input box.
- Enter sends message, Escape cancels.
- `/` prefix for commands (`/whisper <player> <msg>`, `/w`).

### Display

- Bottom-left of screen.
- Newest messages at bottom.
- Old messages auto-fade after 5 seconds.
- Scrollable history.

### Channels

- Default: global chat.
- `/w <name>` for private messaging (whisper).
- System messages displayed in distinct colours: player join/leave, achievement unlocks, death notifications.

### Player interaction

- Click player name → quick whisper / mute options.

### Transport

- Reliable ordered QUIC stream (stream 0).
- Server relays and persists (see storage spec).

## Machine and industry UI

- **Signal debug overlay**: when holding a "signal probe" tool, voxel surfaces display signal strength numbers (similar to Minecraft F3 redstone debug).
- **Power overlay**: shows wire network connectivity and power supply/demand ratio.
- **Machine GUI** (egui): click machine → popup panel showing input/output buffers, recipe selection dropdown, progress bar, power status.
- **Logistics visualisation**: conveyor direction arrows, pipe flow direction indicators.

## Script editor UI

- egui panel: code editing area (monospace font + syntax highlighting) + output terminal + run/stop/reset buttons.
- Prominently displays: installed chip tier / fuel_per_tick / memory limit / power status.
- Local edit supports two runtime targets:
  - Python: immediate RustPython run for interactive feedback.
  - Wasm: authoring buffer + deployable component payload; save sends editor text separately from executable program bytes.
- Error messages in terminal panel, distinguishing:
  - Python parse/runtime errors.
  - Wasm component build/validation errors.
  - Server validation errors (artifact format, size, component compatibility).
  - Runtime traps (fuel exhaustion, memory limit, API errors).

## Building tools UI

### Basic

- Left click: break hit voxel (set to air).
- Right click: place selected material on adjacent face.
- Number keys 1-9: quick material selection.

### Advanced

- **Brush system**: point / line / plane / cuboid / sphere / cylinder + size → batch VoxelChange.
- **Mirror and symmetry**: symmetry plane definition → automatic mirrored VoxelChange generation.
- **Blueprint**: see schema below.
- **Multi-resolution voxels**: octree local subdivision + placement UI resolution selector.

### Blueprint schema

A blueprint is a portable structure that captures a finite voxel region for replay. The on-disk format is bitcode-serialised inside `.cosmosbp` files (Magic header `b"COSBP" + u32 schema version + bitcode payload`):

```
Blueprint {
    schema_version: u32,                // matches META_TABLE schema version
    name: String,
    author_pubkey: [u8; 32],            // ed25519 public key (spec identity below)
    created_unix: u64,
    size: (u16, u16, u16),              // bounding box in voxels
    palette: Vec<MaterialId>,           // local-id → MaterialId
    voxels: Vec<u8>,                    // RLE-compressed indices into palette
    block_entities: Vec<(LocalPos, BlockEntity)>,
    metadata: BlueprintMetadata,
}

BlueprintMetadata {
    description: String,
    tags: Vec<String>,
    minimum_age: TechAge,               // gates which players can stamp this
    estimated_materials: Vec<(MaterialId, u32)>,
}
```

The palette indirection means a blueprint is portable across worlds — when the receiver's MaterialRegistry uses different IDs for the same named material, the loader rewrites palette entries by name lookup. Unknown materials cause a typed `BlueprintLoadError::UnknownMaterial { name }` so the player learns immediately what is missing rather than getting a silently-degraded stamp.

Blueprints are saved to `dirs::data_dir()/cosmos/blueprints/` and shared as `.cosmosbp` files; compact blueprints whose compressed `.cosmosbp` payload fits within `<= 2 048` bytes can also be exported as QR codes.

## Achievement UI

### Toast notifications

- Top-right corner of screen.
- Brief popup on achievement unlock with icon and name.
- Auto-dismiss after a few seconds.

### Achievement menu

- Tree-structured display matching the achievement hierarchy.
- Shows: completed / in-progress / locked / hidden achievements.
- Progress-type achievements show percentage/count (e.g., "3/5 planets explored").
- Parent achievement reveals child achievements when unlocked.

## Progress communication philosophy

The client startup shell already demonstrates the design preference for:

- Visible progress (real chunk generation counts, not fake bars).
- Localised text throughout.
- Stateful loading rather than instant transitions.

This philosophy carries into all future UI work: construction progress, automation status, exploration discovery, and progression surfaces should all communicate real state to the player.

## Tutorial and guidance

No forced tutorial — guidance is emergent through lightweight hints and the achievement system:

### Task hints

- Small text prompt at top of screen, triggered by context: "Find trees to gather wood" (on first spawn), "Build a shelter before nightfall" (as sun sets), "Place ore in the furnace" (when near furnace with ore in hand).
- Hints are suppressed once the corresponding achievement is unlocked.
- Hints can be globally disabled in settings.
- All hint text goes through the Localizer.

### Achievement-driven guidance

The achievement tree (spec 02) doubles as a progression guide. Locked achievements display "???" descriptions until their parent is unlocked, revealing the next objective. The achievement menu serves as an implicit quest log.

### No tutorial popups, no cutscenes, no forced sequences

The design philosophy is Minecraft-style discovery: the world teaches through consequence. Fire burns you, vacuum suffocates you, cold freezes you. Hints point the player toward survival actions, but never lock controls or force interaction sequences. Adventure mode follows the same rule: bosses and ruin guardians arise from the same simulation as everything else (a creature with `aggressive_herbivore` or `territorial_guardian` behaviour); no scripted trigger volumes, no input lock.

## Save management

### Singleplayer saves

```
SaveMeta {
    name: String,
    schema_version: u32,                // matches storage META_TABLE schema_version
    created_unix: u64,
    last_played_unix: u64,
    play_time_seconds: u64,
    world_seed: u64,
    game_mode: GameMode,
}
```

Save data is stored in `dirs::data_dir()/cosmos/saves/<save_name>/`:

- `world.redb` — the redb database (chunks, scripts, players, events).
- `meta.toml` — lightweight TOML metadata (never embeds raw JPEG bytes).
- `thumbnail.jpg` — last screenshot (`320×180`), loaded alongside `meta.toml` when present.
- UI displays `last_played_unix` formatted in the player's local wall-clock time without `"UTC"` suffixes.

### Save list UI

Start menu "Continue" → list of saves sorted by `last_played_unix`:

- Each entry shows: name, game mode, play time, last played date, thumbnail.
- Actions: Load / Rename / Delete / Export (zip) / Import (zip).
- "New Game" creates a new save directory with generated world seed.
- Saves with `schema_version > current` are listed but greyed out with a "save was created by a newer version" tooltip.
- Saves with `schema_version < current` are auto-migrated on load (see spec 07 schema migration).

### Multiplayer server saves

Dedicated servers store world data in a configured directory. Server config controls:

- Auto-save interval (default: 5 minutes).
- Backup rotation (keep last N saves, default: 5).
- Manual backup via admin command `/backup`.

## Settings menu

### Categories

| Category | Settings |
|---|---|
| Graphics | Quality tier (Standard/High), render scale override, VSync, FPS cap, HDR toggle, screenshot mode (path-traced reference, see spec 05) |
| Audio | Master / Music / Effects / Voice / Ambient volume sliders |
| Controls | Key bindings (fully rebindable), mouse sensitivity, invert Y, gamepad bindings |
| Language | Language selection (runtime switch, immediate effect) |
| Gameplay | FOV slider (60-120°), crosshair style, hint toggle, coordinate display toggle |
| Accessibility | Colourblind mode, subtitle size, UI scale |
| Identity | Show short code, export identity (mnemonic), import identity, friend list management |

Settings persist to `dirs::config_dir()/cosmos/settings.toml`.

## Server administration

### Admin commands

Chat commands prefixed with `/`, available only to players whose public key is in `ServerConfig.admins`:

| Command | Effect |
|---|---|
| `/kick <player>` | Disconnect player |
| `/ban <player>` | Add to ban list + disconnect |
| `/unban <player>` | Remove from ban list |
| `/tp <player> <x> <y> <z>` | Teleport player |
| `/give <player> <item> <count>` | Spawn items in player inventory |
| `/gamemode <player> <mode>` | Change game mode |
| `/time <ticks>` | Set world time |
| `/weather <type>` | Force weather |
| `/backup` | Trigger immediate world backup |
| `/whitelist add/remove <key>` | Manage whitelist |
| `/invite <player>` | Generate invitation code (see identity system) |

### Server configuration

`server.toml`:

```toml
[server]
name = "My Cosmos Server"
max_players = 32
tick_rate = 20
view_distance_chunks = 8
pvp = true
game_mode = "survival"

[access]
whitelist_enabled = false             # open server by default
invite_only = false                   # optional invitation system, default off
# Full 32-byte Ed25519 public keys (64-char hex) — never truncated short codes
admins = ["8f4b2e9c1a7d3065b4c8e2f190a3d7c5e1b8f4a29c0d6e3f7a1b5c9d2e4f8a01"]
banned = []
whitelist = []

[world]
seed = 42
auto_save_interval_seconds = 300
backup_count = 5

[performance]
max_creatures = 500
creature_view_distance_chunks = 128
pathfinding_budget_per_tick = 50000
script_fuel_ceiling_per_tick = 1000000
```

## Player identity and authentication

### Asymmetric key identity

Player identity is based on a local ed25519 key pair. No central authentication server, no account registration, no email, no password.

```
PlayerIdentity {
    public_key: ed25519::PublicKey,     // permanent identity
    display_name: String,
    signature: ed25519::Signature,      // signature over display_name
}
```

On first launch, the client generates an ed25519 key pair:

- Private key stored at `dirs::data_dir()/cosmos/identity.key`.
- Public key derived from private key.
- The public key **is** the player identity — globally unique, unforgeable.

### Display short codes vs full-key authorization

For friend sharing and in-game UI badges, a player's public key formats as a 13-character RFC 4648 Base32 short code encoding the first 8 bytes (64 bits, zero-padded to 65 bits):

```
COSMOS-<first 8 bytes of public key, RFC 4648 Base32 without padding = 13 chars>
Example: COSMOS-R5FS5HA2PUI2W
```

Short codes are **display and client-side friend-hint identifiers only**. Every security boundary — `PLAYER_TABLE` keys, `ServerConfig.admins`, `banned`, `whitelist`, territory ACLs, and `AuthRequest` handshakes — compares the **full 32-byte Ed25519 public key**, preventing GPU prefix-collision impersonation or ban evasion.

### Identity export and recovery

The private key file is the entire identity. Losing it means losing the account, achievements, friend connections, and access to player-claimed territory. The settings menu therefore provides an explicit export/import flow:

- **Export → mnemonic seed**: derives a 24-word BIP-39 mnemonic from the private key. The wallet-style phrase is shown once, not stored anywhere on disk by Cosmos. The user is expected to write it down or transfer it to a password manager.
- **Export → key file**: copies `identity.key` to a user-chosen location.
- **Import → mnemonic seed**: rebuilds `identity.key` from a 24-word phrase.
- **Import → key file**: copies an external key file into place. The previous file is renamed `identity.key.bak.<timestamp>` rather than overwritten, so the player cannot lose an identity by mis-clicking.

There is no server-side recovery. The whole point of the identity model is that the server has nothing to give back — only the player has the key.

### Connection handshake

After QUIC TLS 1.3 handshake (Quinn already provides encrypted transport):

1. Server sends a random challenge nonce.
2. Client signs `(challenge_nonce, timestamp)` with private key → sends `AuthRequest { identity, timestamp, challenge_signature }`.
3. Server verifies signature against public key → confirms client holds the private key.
4. Server checks: not banned, whitelist pass (if enabled), invitation valid (if invite-only), player count below max.
5. Accept or reject with reason.

### Invitation system

When `invite_only = true` in server config:

- Only players with a valid invitation can join.
- Admins generate invitation codes via `/invite` command → produces a signed token containing the server's public key + expiry.
- Invitation codes are short strings (e.g., `INV-7K3M-P2NX-YYYY`) shareable out-of-band (chat, email).
- First connection with a valid invitation code registers the player's public key on the server's allowed list.
- Subsequent connections from the same public key no longer need the invitation code.
- Invitations can have expiry times and usage limits (single-use or multi-use).

### Friend system

Entirely client-side, no server involvement:

- Player A shares their short code (or QR code) with Player B.
- Player B adds the short code to their local friend list.
- When connecting to a server, the client checks if any friends' public keys appear in the player list → shows friend indicators in the player list / chat.
- Friend list stored at `dirs::data_dir()/cosmos/friends.toml`.

### Why not centralised accounts

- No single point of failure — server operation does not depend on any external service.
- Offline-capable — LAN games work without internet.
- Data sovereignty — the player owns their identity, not a platform.
- Ban evasion cost — regenerating a key pair loses all saved data, achievements, reputation, and friend connections associated with the old identity.

### Dependency

`ed25519-dalek` crate: pure Rust, no unsafe, ~200 KB. Signature verification: microseconds. Mnemonic conversion uses the `bip39` crate.

## Gamepad support

`gilrs` provides cross-platform gamepad/controller input (winit does not natively support gamepads). Controller bindings are configurable through the settings UI.
