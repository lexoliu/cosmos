# 09. UI, Social Systems, and Achievements

## UI stack

The UI is built on:

- **winit** for windowing and input event handling (`ApplicationHandler` trait API)
- **egui** for all in-game UI (immediate mode)
- **egui-wgpu** for rendering egui into the compute-driven pipeline (direct integration, no eframe)
- **egui-winit** for bridging winit input events to egui
- A compute-presented launch shell for menu and loading screens, sharing the same render infrastructure as the game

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

- New game / continue / settings / exit
- Language selection (immediately effective)
- All text is localized via the `Localizer` system

### Loading screen

`Loading` performs real world pre-warming, not a single-frame placeholder:

- Progress comes from actual spawn-area chunk generation: `completed_steps / total_steps`
- Visible animation (spinner / pulse) using the same compute presenter pipeline — no second rendering architecture
- Localized loading text updates with language changes

### Settings

Minimum functionality:

- Language switching (window title and subsequent text update immediately)
- Return to start menu
- Quality tier selection (Standard / High)
- Audio volume controls
- Input bindings

## Localization (i18n)

The `Localizer` (`src/i18n.rs`) provides:

- Runtime language switching
- Coverage across start menu, loading, settings, and in-game UI
- Window title localization
- All user-facing strings go through the localizer — no hardcoded display text

## In-game HUD

The planned HUD layers (egui-based):

### Survival indicators

- Health, hunger, oxygen, body temperature, radiation — displayed as bars or icons
- Warning states (low oxygen, extreme temperature) trigger visual alerts

### Hotbar

- Material/item quick-select (number keys 1-9)
- Currently selected material indicator

### Crosshair and interaction

- Center crosshair for voxel targeting
- Hit position + face normal from ray march readback
- Context-sensitive interaction prompts (place, break, open, harvest)

### Minimap / compass

- Directional indicator
- Starter area map marker (unlocked via achievement)

## Chat system

Minecraft-style quick chat for player communication:

### Input

- **`T` key** opens chat input box
- Enter sends message, Escape cancels
- `/` prefix for commands (`/whisper <player> <msg>`, `/w`)

### Display

- Bottom-left of screen
- Newest messages at bottom
- Old messages auto-fade after 5 seconds
- Scrollable history

### Channels

- Default: global chat
- `/w <name>` for private messaging (whisper)
- System messages displayed in distinct colors:
  - Player join/leave
  - Achievement unlocks
  - Death notifications

### Player interaction

- Click player name → quick whisper / mute options

### Transport

- Reliable ordered QUIC stream (stream 0)
- Server relays and persists (see storage spec)

## Machine and industry UI

- **Signal debug overlay**: when holding a "signal probe" tool, voxel surfaces display signal strength numbers (similar to Minecraft F3 redstone debug)
- **Power overlay**: shows wire network connectivity and power supply/demand ratio
- **Machine GUI** (egui): click machine → popup panel showing input/output buffers, recipe selection dropdown, progress bar, power status
- **Logistics visualization**: conveyor direction arrows, pipe flow direction indicators

## Script editor UI

- egui panel: code editing area (monospace font + syntax highlighting) + output terminal + run/stop/reset buttons
- Prominently displays: installed chip tier / fuel_per_tick / memory limit / power status
- Local edit → client Waspy compile → save sends source_code + wasm_bytes to server
- Error messages in terminal panel, distinguishing:
  - Waspy compile errors (syntax, type errors)
  - Server validation errors (wasm format, size)
  - Runtime traps (fuel exhaustion, memory limit, API errors)

## Building tools UI

### Basic (available from Phase 2)

- Left click: break hit voxel (set to air)
- Right click: place selected material on adjacent face
- Number keys 1-9: quick material selection

### Advanced (Phase 10)

- **Brush system**: point / line / plane / cuboid / sphere / cylinder + size → batch VoxelChange
- **Mirror and symmetry**: symmetry plane definition → automatic mirrored VoxelChange generation
- **Blueprint**: selection box → `Blueprint { size, voxels }` → save / share / script-driven construction
- **Multi-resolution voxels**: octree local subdivision + placement UI resolution selector

## Achievement UI

### Toast notifications

- Top-right corner of screen
- Brief popup on achievement unlock with icon and name
- Auto-dismiss after a few seconds

### Achievement menu

- Tree-structured display matching the achievement hierarchy
- Shows: completed / in-progress / locked / hidden achievements
- Progress-type achievements show percentage/count (e.g., "3/5 planets explored")
- Parent achievement reveals child achievements when unlocked

## Progress communication philosophy

The client startup shell already demonstrates the design preference for:

- Visible progress (real chunk generation counts, not fake bars)
- Localized text throughout
- Stateful loading rather than instant transitions

This philosophy carries into all future UI work: construction progress, automation status, exploration discovery, and progression surfaces should all communicate real state to the player.

## Gamepad support

`gilrs` provides cross-platform gamepad/controller input (winit does not natively support gamepads). Controller bindings are configurable through the settings UI.
