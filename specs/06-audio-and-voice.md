# 06. Audio and Voice Communication

## Audio engine

The audio system is built on **kira** for game audio playback, **cpal** for microphone/system audio capture, and **opus** for voice codec.

### Kira integration

`cosmos-audio` is a **client-only** crate (`cosmos-engine` and headless `cosmos-server` never depend on `cosmos-audio`). It wraps kira's `AudioManager` with a game-specific event dispatcher:

- Main mixer track with sub-tracks for: ambient, effects, UI, voice, music.
- Spatial audio positioning based on listener (camera) world position and velocity.
- Tween-based smooth volume/pan transitions.
- Clock system for synchronised audio events.

The audio thread is managed internally by kira. The client runtime forwards `AudioSnapshot` updates from `cosmos-engine` over a bounded `flume` channel — there is no shared mutable state between the authoritative game thread and the audio thread.

## Acoustic ray tracing

Sound propagation reuses the same S64 DDA hierarchy as the rendering pipeline so spatial geometry is shared, while evaluating **acoustic** rather than optical material properties (optically transparent glass blocks sound; opaque thin cloth transmits low frequencies):

- **Source limit**: nearest 16 active sound sources per frame.
- **Rays per source**: 32 rays cast from each source position.
- **Update frequency**: every 4-8 frames (amortised cost).
- **Material interaction**: each solid/fluid boundary reads `MaterialDef.sound_absorption` (low/mid/high frequency bands) and density-derived transmission loss to compute reflected vs transmitted energy.
- **Occlusion**: rays that cannot reach the listener through any path → source is occluded → low-pass filter applied proportional to voxel count traversed.
- **Reflection**: rays that bounce off hard surfaces contribute to early reflections with appropriate delay.

### Audio budget controller

Acoustic ray work shares CPU with simulation. An `AudioBudgetController` mirrors the renderer's `DynamicResolutionController` (spec 05): it measures the per-frame audio thread cost, then scales `rays_per_source` (8-64) and `source_limit` (4-16) to hold the audio thread under its budget. The first sources to be culled when budget is tight are those with the lowest distance-attenuated power, never UI sounds or sounds the player explicitly triggered.

## Dynamic reverb

Room acoustics are estimated via flood fill from the listener position:

- Estimate enclosed-space volume by flood-filling air voxels (capped at a practical limit).
- Compute average absorption coefficient of bounding surfaces.
- Apply **Sabine formula**: `RT60_seconds = 0.161 · V_m³ / A_m²` (V = enclosed volume, A = total absorption area).
- Feed RT60 into kira's reverb effect processor.
- Result: small rooms sound dry, large halls have long reverb, outdoor spaces have minimal reverb.

## Medium effects

The acoustic environment changes based on the voxel medium the listener occupies. All formulas use the SI units defined in spec 03.

| Medium | Detection criterion | Effect |
|---|---|---|
| Vacuum | `P_local == 0 && fluid_level == 0` (never `material == 0` alone, since open atmosphere has `material == 0` with `P_local > 0`) | Complete silence — no acoustic wave propagation. |
| Underwater | Liquid voxel (`fluid_level > 128`) at listener head position | Low-pass filter at ≈ 800 Hz, muffled quality, sound speed ≈ 1 480 m/s. |
| Thin atmosphere | Gas medium with `0 < P_local < 50 kPa` | Gain and high-frequency roll-off scaled by `P_local / 50 kPa`. |
| Normal atmosphere | Gas medium with `P_local >= 50 kPa` | Standard propagation with local gas `sound_speed`. |

### Sound speed table (default values in `materials.toml`)

| Material | Sound speed (m/s) | Notes |
|---|---|---|
| Air (293 K, 1 atm) | 343 | |
| Helium atmosphere | 1 007 | High pitch shift |
| CO₂ atmosphere | 267 | Low pitch shift |
| Water | 1 480 | |
| Steel | 5 960 | Used by structure-borne propagation |
| Stone (granite) | 5 000 | |
| Ice | 3 230 | |
| Vacuum | 0 | No propagation |

### Atmospheric absorption (ISO 9613-1 simplified)

For propagation through gas, the `audio` crate applies an ISO-9613-1-style absorption model with frequency-dependent coefficients:

```
α_dB_per_m = α_classical(T, P) + α_O2(T, P, humidity) + α_N2(T, P, humidity)
```

In code this is a small lookup table indexed by (temperature_band, pressure_band, humidity_band, frequency_band). The renderer's atmospheric data feeds the same parameters: a player on a dry, hot desert planet hears distant sounds reach them noticeably more clearly than the same player would in dense humid air.

### Doppler effect

Moving sound sources have their pitch shifted based on relative velocity between source and listener. The Doppler shift uses the local `sound_speed` from the voxel-medium table (atmosphere-dependent, not hardcoded 343 m/s). Applied to ships, projectiles, and other fast-moving objects.

## Spatial voice communication

### Core distinction from traditional VoIP

Voice is not mixed and transmitted as a flat audio stream. Instead, player voice is treated as an **in-world point sound source** and processed through the game's acoustic engine, just like any other game sound. The result: voice behaves like real sound in the voxel world.

### Audio input pipeline

**Microphone capture** (cpal):

- `cpal::default_input_device()` → 48 kHz mono PCM.
- Voice Activity Detection (VAD): silence detection suppresses transmission when the player is not speaking.

**System audio sharing** (loopback):

- macOS: `screen-capture-kit` audio stream capture.
- Windows: WASAPI loopback (cpal native support).
- Linux: PulseAudio monitor source (cpal support).

**Input selection**: egui dropdown to choose "Microphone" / "System Audio" / "Mixed".

### Encoding and transport

- **Opus codec**: 48 kHz → Opus frames (20 ms per frame = 50 fps), bitrate 24-64 kbps, bounded payload size (`<= 256 B` per 20 ms frame).
- **Transport**: **RFC 9221 QUIC Unreliable Datagrams** (zero head-of-line blocking against chunk streams or control packets; packet loss is concealed natively by Opus PLC).
- **Server routing (no server-side audio decoding)**: client → server → server enforces packet-rate and payload-byte caps and forwards undecoded Opus datagrams (attaching authoritative sender `WorldPos` and velocity) strictly to clients within spatial acoustic range. `cosmos-server` never links `cosmos-audio` or `opus`.

### Client-side spatial reception

Each receiving client decodes incoming `VoiceFrame` Opus packets on its audio worker, applies a per-source peak limiter (preventing volume-spike abuse), and injects the PCM stream as an **in-world point sound source** at the speaker's authoritative position and velocity. The local acoustic engine then applies the exact same physical pipeline as any world sound:

- Distance attenuation (`1/r²`) + ISO 9613-1 gas absorption.
- S64 acoustic ray tracing → wall occlusion muffling and early reflections.
- Flood-fill Sabine dynamic reverb (hall echo vs small-room dry sound).
- Medium effects (`P_local == 0` vacuum = complete silence; underwater = 800 Hz muffled low-pass).
- Relative-velocity Doppler shift (ships flying past at high speed).

**Result**: players discussing plans inside a sealed ship hull are heavily occluded or inaudible outside; EVA players in vacuum cannot hear unsuited acoustic speech; underwater speech sounds submerged.

### System audio sharing gameplay

A player links a "music player block" in their base → selects "System Audio" input → nearby clients receive the Opus datagram stream anchored to the block's `WorldPos` and spatialise it locally through room reverb, wall muffling, and distance falloff.

### Safety and anti-abuse

- **Client-side VAD**: silence suppression — no datagrams sent while silent.
- **Server-side rate & byte caps**: drops oversized or >60 Hz datagram floods per client without decoding audio.
- **Receiver-side peak limiter & per-player mute/gain**: brick-wall loudness clamp before spatial mixing plus per-player mute/volume sliders in `egui`.

## Audio data structures

The audio crate defines:

```
VoiceFrame {
    sender: PlayerId,
    opus_data: Vec<u8>,
    position_m: Vec3,
}

VoiceCaptureConfig {
    // microphone device selection, sample rate, channel config
}

VoiceCodecConfig {
    // Opus encoder/decoder settings, bitrate, complexity
}
```

Voice frames are transmitted via the networking layer's unreliable QUIC stream channel. The server broadcasts received frames to spatially relevant clients, attaching the sender's world position for spatial processing.

## Audio asset catalogue

All sound effects are stored in `assets/audio/` as Ogg Vorbis files. Each sound has 3-5 variants to avoid repetition (selected via the same chunk-seeded RNG used elsewhere when the trigger is world-tied; UI sounds use a per-event RNG). Variants are indexed as `<name>_01.ogg` through `<name>_05.ogg`.

### Player sounds

| Sound | Trigger | Variants | Notes |
|---|---|---|---|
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
|---|---|---|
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
|---|---|---|
| `wind` | Always (outdoor) | Volume scales with wind speed, pitch shifts |
| `rain` | Precipitation event from spec 04 weather | Looping, volume scales with intensity |
| `thunder` | Lightning event | Rare, distance-based delay |
| `fire_crackle` | Burning voxels nearby | Looping, spatial |
| `lava_bubble` | Lava surface nearby | Looping, spatial |
| `water_flow` | Flowing water nearby | Looping, spatial |
| `cave_ambience` | Underground | Looping, low-frequency drips and echoes |
| `space_silence` | In vacuum | Complete silence (absence of sound) |

### Machine sounds

| Sound | Trigger | Notes |
|---|---|---|
| `furnace_burn` | Furnace active | Looping, spatial |
| `conveyor_hum` | Conveyor belt running | Looping, spatial |
| `motor_run` | Motor block active | Looping, pitch scales with RPM |
| `piston_extend` | Piston extending | One-shot, spatial |
| `generator_hum` | Generator active | Looping, spatial |
| `steam_hiss` | Steam engine | Looping, spatial |

### Combat sounds

| Sound | Trigger | Variants |
|---|---|---|
| `sword_swing` | Melee attack | 3 |
| `sword_hit` | Melee hit entity | 3 |
| `arrow_fire` | Projectile launched | 2 |
| `arrow_hit` | Projectile impact | 2 |
| `explosion` | TNT/grenade detonation | 3 |
| `shield_block` | Damage absorbed by armour | 2 |

### UI sounds

| Sound | Trigger |
|---|---|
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

Background music adapts to the player's context using kira's mixer and tween system.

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

Each context has a set of ambient music tracks (procedurally selected from a pool). Transitions between contexts use 3-second crossfades. Combat music triggers immediately (0.5 s fade-in) on threat detection and fades out 10 seconds after the last threat is eliminated.

### Implementation

- Music tracks stored in `assets/audio/music/` as Ogg Vorbis.
- `MusicManager` in `cosmos-audio` monitors game state (player location, nearby entities, combat status) via a flume channel from the game thread.
- Track selection uses weighted randomisation from the context pool (no immediate repeats).
- Master music volume respects the settings slider.
- Music is ducked (volume reduced) during voice communication.
