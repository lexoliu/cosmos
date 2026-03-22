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
