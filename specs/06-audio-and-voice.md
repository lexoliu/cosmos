# 06. Audio and Voice Communication

## Audio engine

The audio system is built on **kira** for game audio playback, **cpal** for microphone/system audio capture, and **opus** for voice codec.

### Kira integration

`cosmos-audio` wraps kira's `AudioManager` with a game-specific event dispatcher:

- Main mixer track with sub-tracks for: ambient, effects, UI, voice, music
- Spatial audio positioning based on listener (camera) world position
- Tween-based smooth volume/pan transitions
- Clock system for synchronized audio events

The audio thread is managed internally by kira. The game thread communicates via the `AudioManager` handle — no direct thread management needed.

## Acoustic ray tracing

Sound propagation is simulated using the same voxel DDA traversal as the rendering pipeline:

- **Source limit**: nearest 16 active sound sources per frame
- **Rays per source**: 32 rays cast from each source position
- **Update frequency**: every 4-8 frames (amortized cost)
- **Material interaction**: each ray hit reads `MaterialDef.sound_absorption` coefficients (low/mid/high frequency bands) to attenuate the signal
- **Occlusion**: rays that cannot reach the listener through any path → source is occluded → low-pass filter applied proportional to voxel count traversed
- **Reflection**: rays that bounce off hard surfaces contribute to early reflections with appropriate delay

## Dynamic reverb

Room acoustics are estimated via flood fill from the listener position:

- Estimate enclosed space volume by flood-filling air voxels (capped at a practical limit)
- Compute average absorption coefficient of bounding surfaces
- Apply **Sabine formula**: `RT60 = 0.161 * V / A` where V = volume, A = total absorption area
- Feed RT60 into kira's reverb effect processor
- Result: small rooms sound dry, large halls have long reverb, outdoor spaces have minimal reverb

## Medium effects

The acoustic environment changes based on the voxel medium the listener occupies:

| Medium | Effect |
|--------|--------|
| Vacuum | Complete silence — no sound propagation possible |
| Underwater | Low-pass filter at ~800 Hz, muffled quality |
| Thin atmosphere | High-frequency attenuation proportional to atmospheric density |
| Normal atmosphere | Standard propagation |

**Atmospheric composition coupling**: `MaterialDef.sound_speed` varies by gas type (e.g., helium atmosphere → higher pitch, dense CO₂ → lower pitch). The acoustic engine reads the atmospheric material at the listener's position and adjusts propagation speed accordingly, affecting both pitch perception and delay calculations for spatial audio.

**Doppler effect**: moving sound sources have their pitch shifted based on relative velocity between source and listener. The Doppler shift uses the local `sound_speed` (atmosphere-dependent, not hardcoded 343 m/s). Applied to ships, projectiles, and other fast-moving objects.

## Spatial voice communication

### Core distinction from traditional VoIP

Voice is not mixed and transmitted as a flat audio stream. Instead, player voice is treated as an **in-world point sound source** and processed through the game's acoustic engine, just like any other game sound. The result: voice behaves like real sound in the voxel world.

### Audio input pipeline

**Microphone capture** (cpal):

- `cpal::default_input_device()` → 48 kHz mono PCM
- Voice Activity Detection (VAD): silence detection suppresses transmission when the player is not speaking

**System audio sharing** (loopback):

- macOS: `screen-capture-kit` audio stream capture
- Windows: WASAPI loopback (cpal native support)
- Linux: PulseAudio monitor source (cpal support)

**Input selection**: egui dropdown to choose "Microphone" / "System Audio" / "Mixed"

### Encoding and transport

- **Opus codec**: 48 kHz → Opus frames (20 ms per frame = 50 fps), bitrate 24-64 kbps
- **Transport**: QUIC unreliable stream (latency priority — frame loss is tolerable for voice)
- **Routing**: client → server → server routes to players within spatial range

### Spatial reception

When the server receives a voice frame, it does **not** perform traditional mixing. Instead:

- The voice frame is injected as a point sound source into the acoustic engine at the speaking player's world position
- The acoustic engine applies the same processing as any game sound:
  - Distance attenuation (1/r²)
  - Acoustic ray tracing → occlusion attenuation (through-wall muffling)
  - Dynamic reverb (hall echo vs small-room dry sound)
  - Medium effects (vacuum = no voice propagation; underwater = distorted)
  - Doppler effect (ships flying past at high speed)

**Example**: players discussing battle plans inside an enclosed ship are completely inaudible to players outside. A player underwater hears distorted voice. In vacuum, voice does not propagate at all.

### System audio sharing gameplay

A player places a "music player block" in their base → selects "System Audio" input → other players walking into the base hear the music. The music block's sound goes through the acoustic engine: volume decreases with distance, walls muffle it, underwater distorts it.

**Emergent gameplay**: concert halls (large reverberant buildings), radio stations (long-range signal relay), ambient soundscapes in bases.

### Safety and anti-abuse

- **Client-side VAD**: silence suppression — no transmission when not speaking
- **Server-side volume limiting**: prevents volume attacks
- **Per-player controls**: individual mute/volume adjustment (egui UI)

## Audio data structures

The audio crate defines:

```
VoiceFrame {
    sender: PlayerId,
    opus_data: Vec<u8>,
    position: Vec3,
}

VoiceCaptureConfig {
    // microphone device selection, sample rate, channel config
}

VoiceCodecConfig {
    // Opus encoder/decoder settings, bitrate, complexity
}
```

Voice frames are transmitted via the networking layer's unreliable QUIC stream channel. The server broadcasts received frames to spatially relevant clients, attaching the sender's world position for spatial processing.

## Audio asset catalog

All sound effects are stored in `assets/audio/` as Ogg Vorbis files. Each sound has 3-5 variants to avoid repetition (randomly selected on play). Variants are indexed as `<name>_01.ogg` through `<name>_05.ogg`.

### Player sounds

| Sound | Trigger | Variants | Notes |
|-------|---------|----------|-------|
| `footstep_stone` | Walking on stone material | 5 | Pitch/volume varies with speed |
| `footstep_dirt` | Walking on dirt/grass | 5 | |
| `footstep_metal` | Walking on metal | 5 | |
| `footstep_sand` | Walking on sand | 4 | |
| `footstep_snow` | Walking on snow/ice | 4 | |
| `footstep_water` | Walking in shallow water | 4 | Splash component |
| `swim` | Swimming | 3 | |
| `jump` | Jump | 3 | |
| `land_soft` | Landing (low velocity) | 3 | |
| `land_hard` | Landing (high velocity) | 3 | |
| `hurt` | Taking damage | 4 | |
| `death` | Player death | 2 | |
| `eat` | Consuming food | 3 | |
| `breathe_heavy` | Low oxygen warning | 2 | Looping |
| `heartbeat` | Low HP warning | 1 | Looping, rate increases with lower HP |

Footstep material is determined by the voxel below the player: `MaterialDef` maps to a footstep sound category.

### Interaction sounds

| Sound | Trigger | Variants |
|-------|---------|----------|
| `mine_stone` | Mining stone-class material | 5 |
| `mine_dirt` | Mining dirt-class material | 4 |
| `mine_metal` | Mining metal-class material | 4 |
| `mine_wood` | Mining wood-class material | 4 |
| `place_block` | Placing any block | 3 |
| `item_pickup` | Picking up item | 2 |
| `tool_break` | Tool durability reaches 0 | 1 |
| `door_open` | Opening hinged block | 2 |
| `door_close` | Closing hinged block | 2 |
| `chest_open` | Opening container | 2 |
| `chest_close` | Closing container | 2 |

### Environment sounds

| Sound | Trigger | Notes |
|-------|---------|-------|
| `wind` | Always (outdoor) | Volume scales with wind speed, pitch shifts |
| `rain` | Precipitation active | Looping, volume scales with intensity |
| `thunder` | Lightning event | Rare, distance-based delay |
| `fire_crackle` | Burning voxels nearby | Looping, spatial |
| `lava_bubble` | Lava surface nearby | Looping, spatial |
| `water_flow` | Flowing water nearby | Looping, spatial |
| `cave_ambience` | Underground | Looping, low-frequency drips and echoes |
| `space_silence` | In vacuum | Complete silence (absence of sound) |

### Machine sounds

| Sound | Trigger | Notes |
|-------|---------|-------|
| `furnace_burn` | Furnace active | Looping, spatial |
| `conveyor_hum` | Conveyor belt running | Looping, spatial |
| `motor_run` | Motor block active | Looping, pitch scales with RPM |
| `piston_extend` | Piston extending | One-shot, spatial |
| `generator_hum` | Generator active | Looping, spatial |
| `steam_hiss` | Steam engine | Looping, spatial |

### Combat sounds

| Sound | Trigger | Variants |
|-------|---------|----------|
| `sword_swing` | Melee attack | 3 |
| `sword_hit` | Melee hit entity | 3 |
| `arrow_fire` | Projectile launched | 2 |
| `arrow_hit` | Projectile impact | 2 |
| `explosion` | TNT/grenade detonation | 3 |
| `shield_block` | Damage absorbed by armor | 2 |

### UI sounds

| Sound | Trigger |
|-------|---------|
| `ui_click` | Button press |
| `ui_hover` | Mouse over interactive element |
| `achievement_unlock` | Achievement earned |
| `chat_message` | Incoming chat message |
| `warning_beep` | Critical stat warning |

### Creature sounds

Defined per species in `creatures.toml`, referencing audio files in `assets/audio/creatures/`:

```toml
[creature.wolf]
sound_idle = "wolf_howl"              # 3 variants
sound_alert = "wolf_growl"            # 3 variants
sound_attack = "wolf_bark"            # 3 variants
sound_hurt = "wolf_whimper"           # 2 variants
sound_death = "wolf_death"            # 2 variants
sound_footstep = "animal_run"         # 4 variants
```

## Dynamic music system

Background music adapts to the player's context using kira's mixer and tween system:

### Music layers

The music system uses horizontal layering — multiple stems play simultaneously, with volume crossfading to match the current context:

```
MusicContext {
    Peaceful,                           // exploring surface, building, farming
    Underground,                        // in caves, underground exploration
    Space,                              // in space, zero-g, orbital
    Combat,                             // hostile creature nearby, PvP engagement
    Industrial,                         // inside factory, near active machines
    Discovery,                          // entering new biome, finding POI, first planet visit
}
```

Each context has a set of ambient music tracks (procedurally selected from a pool). Transitions between contexts use 3-second crossfades. Combat music triggers immediately (0.5s fade-in) on threat detection and fades out 10 seconds after the last threat is eliminated.

### Implementation

- Music tracks stored in `assets/audio/music/` as Ogg Vorbis
- `MusicManager` in `cosmos-audio` monitors game state (player location, nearby entities, combat status) via a flume channel from the game thread
- Track selection uses weighted randomization from the context pool (no immediate repeats)
- Master music volume respects the settings slider
- Music is ducked (volume reduced) during voice communication
