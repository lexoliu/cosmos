use cosmos_core::coord::WorldPos;
use kira::{AudioManager, DefaultBackend};

use crate::voice::VoiceFrame;

pub const STANDARD_AIR_SOUND_SPEED_MPS: f32 = 343.0;
pub const UNDERWATER_LOW_PASS_HZ: u16 = 800;

pub type GameAudioManager = AudioManager<DefaultBackend>;
pub type GameAudioBackend = DefaultBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioBus {
    Ambient,
    Effects,
    Ui,
    Voice,
    Music,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioMixState {
    pub ambient_gain: f32,
    pub effects_gain: f32,
    pub ui_gain: f32,
    pub voice_gain: f32,
    pub music_gain: f32,
}

impl Default for AudioMixState {
    fn default() -> Self {
        Self {
            ambient_gain: 1.0,
            effects_gain: 1.0,
            ui_gain: 1.0,
            voice_gain: 1.0,
            music_gain: 1.0,
        }
    }
}

impl AudioMixState {
    #[must_use]
    pub const fn gain(self, bus: AudioBus) -> f32 {
        match bus {
            AudioBus::Ambient => self.ambient_gain,
            AudioBus::Effects => self.effects_gain,
            AudioBus::Ui => self.ui_gain,
            AudioBus::Voice => self.voice_gain,
            AudioBus::Music => self.music_gain,
        }
    }

    pub fn set_gain(&mut self, bus: AudioBus, gain: f32) {
        match bus {
            AudioBus::Ambient => self.ambient_gain = gain,
            AudioBus::Effects => self.effects_gain = gain,
            AudioBus::Ui => self.ui_gain = gain,
            AudioBus::Voice => self.voice_gain = gain,
            AudioBus::Music => self.music_gain = gain,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcousticTracingConfig {
    pub max_sources_per_frame: u8,
    pub rays_per_source: u8,
    pub update_interval_frames: u8,
}

impl Default for AcousticTracingConfig {
    fn default() -> Self {
        Self {
            max_sources_per_frame: 16,
            rays_per_source: 32,
            update_interval_frames: 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverbModelConfig {
    pub max_flood_fill_voxels: u32,
    pub sabine_constant: f32,
}

impl Default for ReverbModelConfig {
    fn default() -> Self {
        Self {
            max_flood_fill_voxels: 16_384,
            sabine_constant: 0.161,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AcousticMedium {
    Vacuum,
    Underwater,
    ThinAtmosphere { density: f32, sound_speed: f32 },
    Atmosphere { sound_speed: f32 },
}

impl Default for AcousticMedium {
    fn default() -> Self {
        Self::Atmosphere {
            sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MediumEffect {
    pub gain: f32,
    pub low_pass_hz: Option<u16>,
    pub pitch_ratio: f32,
}

impl AcousticMedium {
    #[must_use]
    pub const fn sound_speed(self) -> f32 {
        match self {
            Self::Vacuum => 0.0,
            Self::Underwater => 1480.0,
            Self::ThinAtmosphere { sound_speed, .. } | Self::Atmosphere { sound_speed } => {
                sound_speed
            }
        }
    }

    #[must_use]
    pub fn effect(self) -> MediumEffect {
        match self {
            Self::Vacuum => MediumEffect {
                gain: 0.0,
                low_pass_hz: Some(0),
                pitch_ratio: 1.0,
            },
            Self::Underwater => MediumEffect {
                gain: 0.7,
                low_pass_hz: Some(UNDERWATER_LOW_PASS_HZ),
                pitch_ratio: 0.96,
            },
            Self::ThinAtmosphere {
                density,
                sound_speed,
            } => MediumEffect {
                gain: density.clamp(0.0, 1.0),
                low_pass_hz: Some((800.0 + density.clamp(0.0, 1.0) * 7_200.0) as u16),
                pitch_ratio: sound_speed / STANDARD_AIR_SOUND_SPEED_MPS,
            },
            Self::Atmosphere { sound_speed } => MediumEffect {
                gain: 1.0,
                low_pass_hz: None,
                pitch_ratio: sound_speed / STANDARD_AIR_SOUND_SPEED_MPS,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioSourceId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListenerState {
    pub position: WorldPos,
    pub medium: AcousticMedium,
}

impl Default for AudioListenerState {
    fn default() -> Self {
        Self {
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpatialAudioSource {
    pub id: AudioSourceId,
    pub bus: AudioBus,
    pub position: WorldPos,
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AudioEvent {
    SetListener(AudioListenerState),
    PlaySpatial(SpatialAudioSource),
    StopSource(AudioSourceId),
    SubmitVoiceFrame(VoiceFrame),
}

#[derive(Debug, Default)]
pub struct AudioSystem {
    listener: AudioListenerState,
    tracing: AcousticTracingConfig,
    reverb: ReverbModelConfig,
    mix: AudioMixState,
    queued_events: Vec<AudioEvent>,
}

impl AudioSystem {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn listener(&self) -> AudioListenerState {
        self.listener
    }

    #[must_use]
    pub fn tracing(&self) -> AcousticTracingConfig {
        self.tracing
    }

    #[must_use]
    pub fn reverb(&self) -> ReverbModelConfig {
        self.reverb
    }

    #[must_use]
    pub fn mix(&self) -> AudioMixState {
        self.mix
    }

    pub fn set_bus_gain(&mut self, bus: AudioBus, gain: f32) {
        self.mix.set_gain(bus, gain.max(0.0));
    }

    pub fn queue_event(&mut self, event: AudioEvent) {
        if let AudioEvent::SetListener(listener) = event {
            self.listener = listener;
            self.queued_events.push(AudioEvent::SetListener(listener));
            return;
        }
        self.queued_events.push(event);
    }

    #[must_use]
    pub fn drain_events(&mut self) -> Vec<AudioEvent> {
        std::mem::take(&mut self.queued_events)
    }

    #[must_use]
    pub fn prioritized_sources(&self, sources: &[SpatialAudioSource]) -> Vec<SpatialAudioSource> {
        let mut prioritized = sources.to_vec();
        prioritized.sort_by_key(|source| distance_sq_key(source.position, self.listener.position));
        prioritized.truncate(usize::from(self.tracing.max_sources_per_frame));
        prioritized
    }

    #[must_use]
    pub fn estimate_rt60(&self, volume_m3: f32, absorption_area: f32) -> f32 {
        if volume_m3 <= 0.0 || absorption_area <= 0.0 {
            return 0.0;
        }
        self.reverb.sabine_constant * volume_m3 / absorption_area
    }

    #[must_use]
    pub fn propagation_delay_seconds(&self, source: WorldPos) -> f32 {
        let sound_speed = self.listener.medium.sound_speed();
        if sound_speed <= 0.0 {
            return f32::INFINITY;
        }
        world_distance(source, self.listener.position) / sound_speed
    }
}

fn distance_sq_key(a: WorldPos, b: WorldPos) -> i128 {
    let dx = i128::from(a.x - b.x);
    let dy = i128::from(a.y - b.y);
    let dz = i128::from(a.z - b.z);
    dx * dx + dy * dy + dz * dz
}

fn world_distance(a: WorldPos, b: WorldPos) -> f32 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    (dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use super::{
        AcousticMedium, AcousticTracingConfig, AudioBus, AudioEvent, AudioListenerState,
        AudioSourceId, AudioSystem, SpatialAudioSource, UNDERWATER_LOW_PASS_HZ,
    };

    #[test]
    fn prioritized_sources_choose_nearest_entries() {
        let mut system = AudioSystem::new();
        system.queue_event(AudioEvent::SetListener(AudioListenerState {
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
        }));
        let sources = [
            SpatialAudioSource {
                id: AudioSourceId(1),
                bus: AudioBus::Effects,
                position: WorldPos { x: 10, y: 0, z: 0 },
                gain: 1.0,
            },
            SpatialAudioSource {
                id: AudioSourceId(2),
                bus: AudioBus::Effects,
                position: WorldPos { x: 2, y: 0, z: 0 },
                gain: 1.0,
            },
            SpatialAudioSource {
                id: AudioSourceId(3),
                bus: AudioBus::Effects,
                position: WorldPos { x: 1, y: 0, z: 0 },
                gain: 1.0,
            },
        ];
        let prioritized = system.prioritized_sources(&sources);
        assert_eq!(prioritized[0].id, AudioSourceId(3));
        assert_eq!(prioritized[1].id, AudioSourceId(2));
    }

    #[test]
    fn tracing_defaults_match_plan_budget() {
        let config = AcousticTracingConfig::default();
        assert_eq!(config.max_sources_per_frame, 16);
        assert_eq!(config.rays_per_source, 32);
        assert!(config.update_interval_frames >= 4);
    }

    #[test]
    fn medium_effects_match_expected_filters() {
        let underwater = AcousticMedium::Underwater.effect();
        assert_eq!(underwater.low_pass_hz, Some(UNDERWATER_LOW_PASS_HZ));
        assert!(underwater.gain < 1.0);
        let vacuum = AcousticMedium::Vacuum.effect();
        assert_eq!(vacuum.gain, 0.0);
    }

    #[test]
    fn reverb_estimate_and_delay_are_positive_for_air() {
        let mut system = AudioSystem::new();
        system.queue_event(AudioEvent::SetListener(AudioListenerState {
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
        }));
        assert!(system.estimate_rt60(50.0, 10.0) > 0.0);
        assert!(system.propagation_delay_seconds(WorldPos { x: 34, y: 0, z: 0 }) > 0.0);
    }
}
