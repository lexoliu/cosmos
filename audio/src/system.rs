//! Core Kira audio mixer, bounded `flume` snapshot channel, and physical acoustic pipeline.

use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::chunk::ChunkData;
use glam::{DVec3, Quat, Vec3};
use kira::backend::{Backend, DefaultBackend};
use kira::effect::filter::{FilterBuilder, FilterHandle, FilterMode};
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
use kira::listener::ListenerHandle;
use kira::sound::static_sound::StaticSoundHandle;
use kira::track::{
    SendTrackBuilder, SendTrackHandle, SpatialTrackBuilder, SpatialTrackDistances,
    SpatialTrackHandle, TrackBuilder, TrackHandle,
};
use kira::{AudioManager, AudioManagerSettings, Decibels, Easing, Mix, PlaybackRate, Tween};
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::acoustics::{AcousticRayTracer, AcousticTraceRequest, AcousticTraceResult};
use crate::bank::{SoundBank, SoundId};
use crate::budget::{AudioBudgetController, BudgetSourceCandidate};
use crate::music::{MusicManager, MusicStateSnapshot};
use crate::physics::{
    Iso9613LookupTable, SabineReverbEstimate, SabineReverbEstimator, classify_voxel_medium,
    compute_doppler_pitch_ratio,
};
use crate::voice::{
    VoiceError, VoiceFrame, VoiceParticipantMix, VoiceReceiverMixer, VoiceStreamHandle,
    VoiceStreamSink, voice_stream_pair,
};
use crate::voxel_props::{AcousticChunkCache, AcousticWorldView, STANDARD_ATMOSPHERE_PA};

/// Standard air speed of sound at 293 K, 1 atm (m/s).
pub const STANDARD_AIR_SOUND_SPEED_MPS: f32 = 343.0;

/// Underwater low-pass filter cutoff frequency (Hz).
pub const UNDERWATER_LOW_PASS_HZ: u16 = 800;

/// Default Kira spatial audio manager type alias.
pub type GameAudioManager = AudioManager<DefaultBackend>;

/// Default Kira backend type alias.
pub type GameAudioBackend = DefaultBackend;

/// Errors returned by [`KiraAudioEngine`] initialization or playback.
#[derive(Debug, Error)]
pub enum AudioEngineError {
    /// Failed to initialize the Kira audio backend.
    #[error("kira backend initialization failed: {0}")]
    BackendInit(String),
    /// Failed to allocate a Kira mixer track, listener, or send track.
    #[error("kira resource limit reached: {0}")]
    ResourceLimit(#[from] kira::ResourceLimitReached),
    /// Failed to start playback of a static sound.
    #[error("failed to play static sound: {0}")]
    PlayStatic(String),
    /// Failed to start playback of a streaming voice/music sound.
    #[error("failed to play streaming sound: {0}")]
    PlayStream(String),
    /// Opus voice decoding failure.
    #[error("voice codec error: {0}")]
    Voice(#[from] VoiceError),
}

/// Logical mixer sub-track buses in `cosmos-audio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioBus {
    /// Environmental wind, weather, caves, fire/water loops.
    Ambient,
    /// Gameplay footsteps, mining, combat, and machine SFX.
    Effects,
    /// Non-spatial menu, button, and notification audio.
    Ui,
    /// Spatial player `VoIP` voice channels.
    Voice,
    /// Adaptive horizontal music stems and spatial music-player blocks.
    Music,
}

/// Per-bus linear gain settings (`>= 0.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioMixState {
    /// Ambient bus linear gain.
    pub ambient_gain: f32,
    /// Effects bus linear gain.
    pub effects_gain: f32,
    /// UI bus linear gain.
    pub ui_gain: f32,
    /// Voice bus linear gain.
    pub voice_gain: f32,
    /// Music bus linear gain.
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
    /// Returns the linear gain for `bus`.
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

    /// Sets the linear gain for `bus`.
    pub const fn set_gain(&mut self, bus: AudioBus, gain: f32) {
        match bus {
            AudioBus::Ambient => self.ambient_gain = gain,
            AudioBus::Effects => self.effects_gain = gain,
            AudioBus::Ui => self.ui_gain = gain,
            AudioBus::Voice => self.voice_gain = gain,
            AudioBus::Music => self.music_gain = gain,
        }
    }
}

/// Configuration for S64 acoustic ray tracing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcousticTracingConfig {
    /// Maximum active spatial world sources traced per frame (`4..=16`, default `16`).
    pub max_sources_per_frame: u8,
    /// Rays cast per source (`8..=64`, default `32`).
    pub rays_per_source: u8,
    /// Amortized frame interval between full ray-trace refreshes (`4..=8`).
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

/// Configuration for air-voxel flood-fill Sabine reverb estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverbModelConfig {
    /// Maximum air voxels visited by the listener flood fill (default `16_384`).
    pub max_flood_fill_voxels: u32,
    /// Sabine constant (`0.161` for SI metres and seconds).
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

/// Local acoustic medium surrounding a listener or sound source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AcousticMedium {
    /// Zero-pressure vacuum (`P_local == 0 && fluid_level == 0`): total acoustic silence.
    Vacuum,
    /// Submerged liquid (`fluid_level > 128` or liquid voxel): 800 Hz LPF, `1480 m/s`.
    Underwater,
    /// Low-pressure gas (`0 < P_local < 50 kPa`): gain & HF roll-off scaled by `P / 50 kPa`.
    ThinAtmosphere {
        /// Normalized pressure ratio `P_local / 50_000 Pa` (`0.0..=1.0`).
        density: f32,
        /// Local gas speed of sound in m/s.
        sound_speed: f32,
    },
    /// Standard atmosphere (`P_local >= 50 kPa`).
    Atmosphere {
        /// Local gas speed of sound in m/s.
        sound_speed: f32,
    },
}

impl Default for AcousticMedium {
    fn default() -> Self {
        Self::Atmosphere {
            sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
        }
    }
}

/// Derived filter and gain adjustments for an [`AcousticMedium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MediumEffect {
    /// Linear medium propagation gain (`0.0` in vacuum).
    pub gain: f32,
    /// Optional low-pass cutoff frequency in Hz (`Some(800)` underwater).
    pub low_pass_hz: Option<u16>,
    /// Medium-induced pitch ratio relative to standard air.
    pub pitch_ratio: f32,
}

impl AcousticMedium {
    /// Local speed of sound in m/s (`0.0` in vacuum, `1480.0` underwater).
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

    /// Computes medium gain, low-pass cutoff, and pitch ratio.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
                low_pass_hz: Some(density.clamp(0.0, 1.0).mul_add(7_200.0, 800.0) as u16),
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

/// Unique identifier for a spatial or UI audio source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioSourceId(pub u64);

/// Legacy/server listener state summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListenerState {
    /// Listener integer voxel position.
    pub position: WorldPos,
    /// Listener acoustic medium.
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

/// Legacy/lightweight spatial audio source descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialAudioSource {
    /// Source identifier.
    pub id: AudioSourceId,
    /// Target mixer bus.
    pub bus: AudioBus,
    /// World voxel coordinates.
    pub position: WorldPos,
    /// Linear emission gain.
    pub gain: f32,
}

/// Discrete audio commands queued into [`AudioSystem`].
#[derive(Debug, Clone, PartialEq)]
pub enum AudioEvent {
    /// Updates listener pose and medium.
    SetListener(AudioListenerState),
    /// Triggers or updates a spatial sound source.
    PlaySpatial(SpatialAudioSource),
    /// Stops an active source.
    StopSource(AudioSourceId),
    /// Submits an incoming Opus voice datagram.
    SubmitVoiceFrame(VoiceFrame),
}

/// Lightweight deterministic audio facade used for source prioritization and RT60 queries.
#[derive(Debug, Default)]
pub struct AudioSystem {
    listener: AudioListenerState,
    tracing: AcousticTracingConfig,
    reverb: ReverbModelConfig,
    mix: AudioMixState,
    queued_events: Vec<AudioEvent>,
}

impl AudioSystem {
    /// Creates an [`AudioSystem`] with default listener, tracing, reverb, and mix settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current listener state.
    #[must_use]
    pub const fn listener(&self) -> AudioListenerState {
        self.listener
    }

    /// Acoustic tracing configuration.
    #[must_use]
    pub const fn tracing(&self) -> AcousticTracingConfig {
        self.tracing
    }

    /// Sabine reverb configuration.
    #[must_use]
    pub const fn reverb(&self) -> ReverbModelConfig {
        self.reverb
    }

    /// Current per-bus mix gains.
    #[must_use]
    pub const fn mix(&self) -> AudioMixState {
        self.mix
    }

    /// Sets linear gain (`>= 0.0`) on `bus`.
    pub const fn set_bus_gain(&mut self, bus: AudioBus, gain: f32) {
        self.mix.set_gain(bus, gain.max(0.0));
    }

    /// Queues an [`AudioEvent`] for dispatch.
    pub fn queue_event(&mut self, event: AudioEvent) {
        if let AudioEvent::SetListener(listener) = event {
            self.listener = listener;
            self.queued_events.push(AudioEvent::SetListener(listener));
            return;
        }
        self.queued_events.push(event);
    }

    /// Drains all queued events.
    #[must_use]
    pub fn drain_events(&mut self) -> Vec<AudioEvent> {
        std::mem::take(&mut self.queued_events)
    }

    /// Returns the nearest `max_sources_per_frame` sources to the listener.
    #[must_use]
    pub fn prioritized_sources(&self, sources: &[SpatialAudioSource]) -> Vec<SpatialAudioSource> {
        let mut prioritized = sources.to_vec();
        prioritized.sort_by_key(|source| distance_sq_key(source.position, self.listener.position));
        prioritized.truncate(usize::from(self.tracing.max_sources_per_frame));
        prioritized
    }

    /// Applies Sabine formula `RT60 = sabine_constant * volume_m3 / absorption_area`.
    #[must_use]
    pub fn estimate_rt60(&self, volume_m3: f32, absorption_area: f32) -> f32 {
        if volume_m3 <= 0.0 || absorption_area <= 0.0 {
            return 0.0;
        }
        self.reverb.sabine_constant * volume_m3 / absorption_area
    }

    /// Acoustic propagation delay in seconds from `source` to the listener.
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

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn world_distance(a: WorldPos, b: WorldPos) -> f32 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    (dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt()) as f32
}

/// Listener pose and atmospheric parameters inside an immutable [`AudioSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListenerSnapshot {
    /// Camera/listener world position in SI metres (`i64`-scale precision).
    pub position_m: DVec3,
    /// Camera orientation quaternion.
    pub orientation: Quat,
    /// Listener linear velocity in m/s.
    pub velocity_mps: Vec3,
    /// Optional explicit medium override; if `None`, classified from voxel at `position_m`.
    pub medium_override: Option<AcousticMedium>,
    /// Ambient atmospheric temperature (K).
    pub temperature_k: f32,
    /// Ambient atmospheric pressure (Pa).
    pub pressure_pa: f32,
    /// Relative humidity (`0.0..=1.0`).
    pub relative_humidity_01: f32,
}

impl Default for AudioListenerSnapshot {
    fn default() -> Self {
        Self {
            position_m: DVec3::ZERO,
            orientation: Quat::IDENTITY,
            velocity_mps: Vec3::ZERO,
            medium_override: None,
            temperature_k: 293.15,
            pressure_pa: STANDARD_ATMOSPHERE_PA,
            relative_humidity_01: 0.5,
        }
    }
}

/// Active or triggered sound source emitted in an [`AudioSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotAudioSource {
    /// Stable source identifier.
    pub id: AudioSourceId,
    /// Target mixer bus.
    pub bus: AudioBus,
    /// Procedural/override sound identifier.
    pub sound: SoundId,
    /// Deterministic variant seed (chunk-seeded for world events, per-event for UI).
    pub variant_seed: u64,
    /// World position in SI metres.
    pub position_m: DVec3,
    /// Source velocity in m/s for Doppler shift.
    pub velocity_mps: Vec3,
    /// Base linear emission gain.
    pub gain: f32,
    /// True if triggered directly by the local player (exempt from budget culling).
    pub player_triggered: bool,
    /// True for spatial music-player blocks playing shared system audio.
    pub is_music_player_block: bool,
}

/// Immutable per-tick snapshot sent from `cosmos-engine` to the audio worker over `flume`.
#[derive(Debug, Clone)]
pub struct AudioSnapshot {
    /// Monotonic simulation tick index.
    pub tick: u64,
    /// Elapsed delta time since previous audio snapshot in seconds.
    pub dt_seconds: f32,
    /// Listener pose and atmosphere.
    pub listener: AudioListenerSnapshot,
    /// Active continuous world/UI sound sources.
    pub sources: Vec<SnapshotAudioSource>,
    /// Newly triggered one-shot sounds on this tick.
    pub triggers: Vec<SnapshotAudioSource>,
    /// Adaptive music context state.
    pub music_state: MusicStateSnapshot,
    /// Mixer bus gain overrides.
    pub mix: AudioMixState,
    /// Newly generated or modified chunks copied-on-write via `Arc<ChunkData>`.
    pub updated_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    /// Chunks evicted from the listener acoustic sphere.
    pub unloaded_chunks: Vec<ChunkCoord>,
}

impl Default for AudioSnapshot {
    fn default() -> Self {
        Self {
            tick: 0,
            dt_seconds: 0.05,
            listener: AudioListenerSnapshot::default(),
            sources: Vec::new(),
            triggers: Vec::new(),
            music_state: MusicStateSnapshot::default(),
            mix: AudioMixState::default(),
            updated_chunks: Vec::new(),
            unloaded_chunks: Vec::new(),
        }
    }
}

/// Non-blocking sender wrapper over a bounded `flume` snapshot channel.
#[derive(Debug, Clone)]
pub struct AudioSnapshotSender {
    tx: flume::Sender<AudioSnapshot>,
}

impl AudioSnapshotSender {
    /// Sends `snapshot` without blocking the authoritative game thread.
    ///
    /// Returns `false` if the bounded channel is currently full or disconnected.
    #[must_use]
    pub fn try_send(&self, snapshot: AudioSnapshot) -> bool {
        self.tx.try_send(snapshot).is_ok()
    }
}

/// Creates a bounded `flume` channel carrying immutable [`AudioSnapshot`] updates.
#[must_use]
pub fn audio_snapshot_channel(
    capacity: usize,
) -> (AudioSnapshotSender, flume::Receiver<AudioSnapshot>) {
    let (tx, rx) = flume::bounded(capacity.max(1));
    (AudioSnapshotSender { tx }, rx)
}

/// Per-source computed physical state exposed for diagnostics and headless verification.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedSourceState {
    /// Source identifier.
    pub id: AudioSourceId,
    /// Final linear gain after distance, medium, ISO 9613-1, and occlusion.
    pub effective_gain: f32,
    /// Effective low-pass cutoff frequency in Hz.
    pub low_pass_hz: f32,
    /// Medium-aware Doppler pitch ratio.
    pub pitch_ratio: f32,
    /// Ray-traced occlusion result.
    pub trace: AcousticTraceResult,
}

/// Per-frame output summary produced by [`KiraAudioEngine::process_snapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrameDiagnostics {
    /// Tick processed.
    pub tick: u64,
    /// Active listener acoustic medium.
    pub listener_medium: AcousticMedium,
    /// Estimated room reverb (`RT60`, volume, wet mix).
    pub reverb: SabineReverbEstimate,
    /// Evaluated world sources on this tick.
    pub evaluated_sources: Vec<EvaluatedSourceState>,
    /// Active `AudioBudgetController` rays per source.
    pub rays_per_source: u8,
    /// Active `AudioBudgetController` source limit.
    pub source_limit: u8,
    /// Rays cast during this frame.
    pub rays_used: u32,
    /// Active adaptive music context.
    pub music_context: crate::music::MusicContext,
}

struct ActiveSpatialEmitter {
    track: SpatialTrackHandle,
    filter: FilterHandle,
    sound_handle: StaticSoundHandle,
    last_trace: AcousticTraceResult,
}

struct ActiveMusicBlock {
    track: SpatialTrackHandle,
    filter: FilterHandle,
    stream_handle: VoiceStreamHandle,
    sink: VoiceStreamSink,
    last_trace: AcousticTraceResult,
}

struct ActiveVoiceEmitter {
    track: SpatialTrackHandle,
    filter: FilterHandle,
    stream_handle: VoiceStreamHandle,
    sink: VoiceStreamSink,
    position_m: DVec3,
    velocity_mps: Vec3,
    last_trace: AcousticTraceResult,
}

/// Client Kira spatial audio engine integrating S64 ray tracing, Sabine reverb,
/// medium filters, ISO 9613-1 gas absorption, Doppler, procedural sound/music, and Opus voice.
///
/// Generic over [`kira::Backend`] so production uses [`DefaultBackend`] and headless CI
/// tests run directly on `kira::backend::mock::MockBackend`.
pub struct KiraAudioEngine<B: Backend = DefaultBackend> {
    manager: AudioManager<B>,
    listener: ListenerHandle,
    reverb_send: SendTrackHandle,
    reverb_effect: ReverbHandle,
    ambient_track: TrackHandle,
    ambient_filter: FilterHandle,
    effects_track: TrackHandle,
    effects_filter: FilterHandle,
    ui_track: TrackHandle,
    voice_track: TrackHandle,
    voice_filter: FilterHandle,
    music_track: TrackHandle,
    music_filter: FilterHandle,
    chunk_cache: AcousticChunkCache,
    ray_tracer: AcousticRayTracer,
    budget: AudioBudgetController,
    iso_table: Iso9613LookupTable,
    sound_bank: SoundBank,
    music_manager: MusicManager,
    voice_receiver: VoiceReceiverMixer,
    active_emitters: FxHashMap<AudioSourceId, ActiveSpatialEmitter>,
    music_blocks: FxHashMap<AudioSourceId, ActiveMusicBlock>,
    voice_emitters: FxHashMap<u64, ActiveVoiceEmitter>,
    last_listener: AudioListenerSnapshot,
    last_medium: AcousticMedium,
    last_reverb: SabineReverbEstimate,
    last_evaluated: FxHashMap<AudioSourceId, EvaluatedSourceState>,
}

impl<B: Backend> std::fmt::Debug for KiraAudioEngine<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KiraAudioEngine")
            .field("last_medium", &self.last_medium)
            .field("last_reverb", &self.last_reverb)
            .field("active_emitters", &self.active_emitters.len())
            .field("music_blocks", &self.music_blocks.len())
            .field("voice_emitters", &self.voice_emitters.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> KiraAudioEngine<B>
where
    B::Error: std::fmt::Debug,
{
    /// Initializes Kira mixer buses, spatial listener, reverb send, and procedural music stems.
    ///
    /// # Errors
    ///
    /// Returns [`AudioEngineError`] if the Kira backend, mixer tracks, or stem playback fails.
    pub fn new(
        settings: AudioManagerSettings<B>,
        air_material_id: Option<cosmos_core::voxel::MaterialId>,
    ) -> Result<Self, AudioEngineError> {
        let mut manager = AudioManager::<B>::new(settings)
            .map_err(|err| AudioEngineError::BackendInit(format!("{err:?}")))?;

        let listener = manager.add_listener(Vec3::ZERO, Quat::IDENTITY)?;

        let mut reverb_builder = SendTrackBuilder::new();
        let reverb_effect = reverb_builder.add_effect(ReverbBuilder::new().mix(Mix(1.0)));
        let reverb_send = manager.add_send_track(reverb_builder)?;

        let (ambient_track, ambient_filter) =
            build_bus_track(&mut manager, Some(&reverb_send), -10.0)?;
        let (effects_track, effects_filter) =
            build_bus_track(&mut manager, Some(&reverb_send), -8.0)?;
        let (ui_track, _) = build_bus_track(&mut manager, None, -60.0)?;
        let (voice_track, voice_filter) = build_bus_track(&mut manager, Some(&reverb_send), -12.0)?;
        let (mut music_track, music_filter) = build_bus_track(&mut manager, None, -60.0)?;

        let mut music_manager = MusicManager::new();
        music_manager
            .attach_kira_track(&mut music_track, 0)
            .map_err(|err| AudioEngineError::PlayStatic(format!("{err:?}")))?;

        Ok(Self {
            manager,
            listener,
            reverb_send,
            reverb_effect,
            ambient_track,
            ambient_filter,
            effects_track,
            effects_filter,
            ui_track,
            voice_track,
            voice_filter,
            music_track,
            music_filter,
            chunk_cache: AcousticChunkCache::new(air_material_id),
            ray_tracer: AcousticRayTracer::new(),
            budget: AudioBudgetController::default(),
            iso_table: Iso9613LookupTable::new(),
            sound_bank: SoundBank::new(),
            music_manager,
            voice_receiver: VoiceReceiverMixer::default(),
            active_emitters: FxHashMap::default(),
            music_blocks: FxHashMap::default(),
            voice_emitters: FxHashMap::default(),
            last_listener: AudioListenerSnapshot::default(),
            last_medium: AcousticMedium::default(),
            last_reverb: SabineReverbEstimate::default(),
            last_evaluated: FxHashMap::default(),
        })
    }

    /// Borrow the underlying [`AudioManager`].
    #[must_use]
    pub const fn manager(&self) -> &AudioManager<B> {
        &self.manager
    }

    /// Borrow the [`AudioBudgetController`].
    #[must_use]
    pub const fn budget(&self) -> &AudioBudgetController {
        &self.budget
    }

    /// Mutably borrow the [`AudioBudgetController`].
    pub const fn budget_mut(&mut self) -> &mut AudioBudgetController {
        &mut self.budget
    }

    /// Borrow the [`MusicManager`].
    #[must_use]
    pub const fn music_manager(&self) -> &MusicManager {
        &self.music_manager
    }

    /// Borrow the cached [`AcousticChunkCache`].
    #[must_use]
    pub const fn chunk_cache(&self) -> &AcousticChunkCache {
        &self.chunk_cache
    }

    /// Updates per-player voice mute/gain controls.
    pub fn set_voice_participant_mix(&mut self, sender_id: u64, mix: VoiceParticipantMix) {
        self.voice_receiver.set_participant_mix(sender_id, mix);
    }

    /// Processes an immutable [`AudioSnapshot`] and returns physical frame diagnostics.
    #[allow(clippy::cast_possible_truncation)]
    pub fn process_snapshot(
        &mut self,
        snapshot: &AudioSnapshot,
        materials: &MaterialRegistry,
    ) -> AudioFrameDiagnostics {
        let start = Instant::now();
        self.budget.begin_frame();
        self.sync_chunk_cache(snapshot, materials);

        let listener_voxel_pos = WorldPos {
            x: snapshot.listener.position_m.x.floor() as i64,
            y: snapshot.listener.position_m.y.floor() as i64,
            z: snapshot.listener.position_m.z.floor() as i64,
        };
        let (medium, reverb) =
            self.evaluate_listener_environment(snapshot.listener, listener_voxel_pos, materials);

        self.apply_listener_and_medium_to_kira(snapshot, medium, reverb);
        self.music_manager
            .update(snapshot.music_state, snapshot.dt_seconds);

        let evaluated_sources = self.update_active_sources(snapshot, medium, materials);
        self.refresh_voice_emitters(
            snapshot.listener,
            medium,
            materials,
            self.budget.should_trace_this_frame(),
            self.budget.rays_per_source(),
        );

        self.last_listener = snapshot.listener;
        self.last_medium = medium;
        self.last_reverb = reverb;

        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        self.budget.update_from_frame_time(elapsed_ms);

        AudioFrameDiagnostics {
            tick: snapshot.tick,
            listener_medium: medium,
            reverb,
            evaluated_sources,
            rays_per_source: self.budget.rays_per_source(),
            source_limit: self.budget.source_limit(),
            rays_used: self.budget.rays_used_this_frame(),
            music_context: self.music_manager.active_context(),
        }
    }

    fn sync_chunk_cache(&mut self, snapshot: &AudioSnapshot, materials: &MaterialRegistry) {
        self.chunk_cache.set_air_material_id(materials.id_of("air"));
        for (coord, chunk) in &snapshot.updated_chunks {
            self.chunk_cache
                .upsert_chunk(*coord, Arc::clone(chunk), materials);
        }
        for coord in &snapshot.unloaded_chunks {
            self.chunk_cache.remove_chunk(*coord);
        }
    }

    fn evaluate_listener_environment(
        &self,
        listener: AudioListenerSnapshot,
        listener_voxel_pos: WorldPos,
        materials: &MaterialRegistry,
    ) -> (AcousticMedium, SabineReverbEstimate) {
        let in_loaded_chunk = self
            .chunk_cache
            .has_chunk(listener_voxel_pos.to_chunk_and_local().0);
        let medium = listener.medium_override.unwrap_or_else(|| {
            if in_loaded_chunk {
                let sample = self.chunk_cache.sample_voxel(listener_voxel_pos, materials);
                classify_voxel_medium(sample, materials)
            } else {
                AcousticMedium::Atmosphere {
                    sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
                }
            }
        });
        let reverb = if in_loaded_chunk {
            SabineReverbEstimator::estimate(
                &self.chunk_cache,
                materials,
                listener_voxel_pos,
                ReverbModelConfig::default(),
            )
        } else {
            SabineReverbEstimate::default()
        };
        (medium, reverb)
    }

    fn update_active_sources(
        &mut self,
        snapshot: &AudioSnapshot,
        medium: AcousticMedium,
        materials: &MaterialRegistry,
    ) -> Vec<EvaluatedSourceState> {
        let candidates: Vec<BudgetSourceCandidate> = snapshot
            .sources
            .iter()
            .map(|src| BudgetSourceCandidate {
                bus: src.bus,
                position_m: src.position_m,
                gain: src.gain,
                player_triggered: src.player_triggered,
            })
            .collect();
        let active_indices = self
            .budget
            .select_active_indices(snapshot.listener.position_m, &candidates);

        let active_ids: Vec<AudioSourceId> = active_indices
            .iter()
            .map(|&idx| snapshot.sources[idx].id)
            .collect();
        self.active_emitters.retain(|id, _| active_ids.contains(id));

        let should_trace = self.budget.should_trace_this_frame();
        let rays_per_source = self.budget.rays_per_source();
        let mut evaluated_sources =
            Vec::with_capacity(active_indices.len() + snapshot.triggers.len());

        for idx in active_indices {
            let source = &snapshot.sources[idx];
            let trace_this_source = should_trace
                || (!source.is_music_player_block
                    && !self.active_emitters.contains_key(&source.id))
                || (source.is_music_player_block && !self.music_blocks.contains_key(&source.id));
            let eval = self.evaluate_spatial_source(
                source,
                snapshot.listener,
                medium,
                materials,
                trace_this_source,
                rays_per_source,
            );
            if source.is_music_player_block {
                self.update_music_block_track(source, snapshot.listener.position_m, &eval);
            } else {
                self.update_spatial_emitter(source, snapshot.listener.position_m, &eval);
            }
            evaluated_sources.push(eval);
        }

        for trigger in &snapshot.triggers {
            let eval = self.evaluate_spatial_source(
                trigger,
                snapshot.listener,
                medium,
                materials,
                true,
                rays_per_source,
            );
            self.play_one_shot_trigger(trigger, snapshot.listener.position_m, &eval);
            evaluated_sources.push(eval);
        }

        evaluated_sources
    }

    /// Decodes an incoming [`VoiceFrame`] and plays it as a spatial point source through
    /// the full S64 occlusion, vacuum, underwater, ISO 9613-1, reverb, and Doppler pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`AudioEngineError`] if Opus decoding fails or Kira cannot allocate the spatial voice track.
    #[allow(clippy::cast_precision_loss)]
    pub fn ingest_voice_frame(
        &mut self,
        frame: &VoiceFrame,
        velocity_mps: Vec3,
        materials: &MaterialRegistry,
    ) -> Result<bool, AudioEngineError> {
        let Some(pcm) = self.voice_receiver.decode_for_playback(frame)? else {
            // Sender muted by receiver.
            self.voice_emitters.remove(&frame.sender_id);
            return Ok(false);
        };

        let pos_m = DVec3::new(
            frame.source_pos.x as f64 + 0.5,
            frame.source_pos.y as f64 + 0.5,
            frame.source_pos.z as f64 + 0.5,
        );

        if !self.voice_emitters.contains_key(&frame.sender_id) {
            let (sink, stream_data) = voice_stream_pair(240);
            let rel_pos = (pos_m - self.last_listener.position_m).as_vec3();
            let mut builder = SpatialTrackBuilder::new()
                .distances(SpatialTrackDistances {
                    min_distance: 1.0,
                    max_distance: 128.0,
                })
                .attenuation_function(Some(Easing::OutPowf(1.5)))
                .with_send(&self.reverb_send, -10.0);
            let filter = builder.add_effect(FilterBuilder::new().cutoff(20_000.0));
            let mut track =
                self.voice_track
                    .add_spatial_sub_track(&self.listener, rel_pos, builder)?;
            let stream_handle = track
                .play(stream_data)
                .map_err(|e| AudioEngineError::PlayStream(format!("{e:?}")))?;
            self.voice_emitters.insert(
                frame.sender_id,
                ActiveVoiceEmitter {
                    track,
                    filter,
                    stream_handle,
                    sink,
                    position_m: pos_m,
                    velocity_mps,
                    last_trace: AcousticTraceResult::default(),
                },
            );
        }

        if let Some(emitter) = self.voice_emitters.get_mut(&frame.sender_id) {
            emitter.position_m = pos_m;
            emitter.velocity_mps = velocity_mps;
            emitter.sink.push_pcm(&pcm);
        }

        self.refresh_voice_emitters(
            self.last_listener,
            self.last_medium,
            materials,
            true,
            self.budget.rays_per_source(),
        );
        Ok(true)
    }

    /// Feeds shared system-audio PCM into a spatial music-player block in the world.
    ///
    /// # Errors
    ///
    /// Returns [`AudioEngineError`] if Kira cannot allocate the spatial music-player track.
    pub fn ingest_music_block_pcm(
        &mut self,
        block_id: AudioSourceId,
        position_m: DVec3,
        velocity_mps: Vec3,
        pcm_mono_48k: &[f32],
    ) -> Result<(), AudioEngineError> {
        if !self.music_blocks.contains_key(&block_id) {
            let (sink, stream_data) = voice_stream_pair(320);
            let rel_pos = (position_m - self.last_listener.position_m).as_vec3();
            let mut builder = SpatialTrackBuilder::new()
                .distances(SpatialTrackDistances {
                    min_distance: 1.5,
                    max_distance: 96.0,
                })
                .with_send(&self.reverb_send, -8.0);
            let filter = builder.add_effect(FilterBuilder::new().cutoff(20_000.0));
            let mut track =
                self.music_track
                    .add_spatial_sub_track(&self.listener, rel_pos, builder)?;
            let stream_handle = track
                .play(stream_data)
                .map_err(|e| AudioEngineError::PlayStream(format!("{e:?}")))?;
            self.music_blocks.insert(
                block_id,
                ActiveMusicBlock {
                    track,
                    filter,
                    stream_handle,
                    sink,
                    last_trace: AcousticTraceResult::default(),
                },
            );
        }
        let _ = velocity_mps;
        if let Some(block) = self.music_blocks.get_mut(&block_id) {
            block.sink.push_pcm(pcm_mono_48k);
        }
        Ok(())
    }

    fn apply_listener_and_medium_to_kira(
        &mut self,
        snapshot: &AudioSnapshot,
        medium: AcousticMedium,
        reverb: SabineReverbEstimate,
    ) {
        let tween = Tween {
            duration: Duration::from_millis(40),
            ..Default::default()
        };
        // Keep Kira listener at origin and express all emitters in camera-relative f32 space.
        self.listener.set_position(Vec3::ZERO, tween);
        self.listener
            .set_orientation(snapshot.listener.orientation, tween);

        let medium_effect = medium.effect();
        let world_scale = if medium == AcousticMedium::Vacuum {
            0.0
        } else {
            medium_effect.gain
        };

        self.ambient_track.set_volume(
            linear_to_decibels(snapshot.mix.ambient_gain * world_scale),
            tween,
        );
        self.effects_track.set_volume(
            linear_to_decibels(snapshot.mix.effects_gain * world_scale),
            tween,
        );
        self.voice_track.set_volume(
            linear_to_decibels(snapshot.mix.voice_gain * world_scale),
            tween,
        );
        self.music_track.set_volume(
            linear_to_decibels(snapshot.mix.music_gain * world_scale),
            tween,
        );
        // UI bus stays audible even in vacuum.
        self.ui_track
            .set_volume(linear_to_decibels(snapshot.mix.ui_gain), tween);

        let cutoff = f64::from(medium_effect.low_pass_hz.unwrap_or(20_000).max(60));
        self.ambient_filter.set_cutoff(cutoff, tween);
        self.effects_filter.set_cutoff(cutoff, tween);
        self.voice_filter.set_cutoff(cutoff, tween);
        self.music_filter.set_cutoff(cutoff, tween);

        self.reverb_effect.set_feedback(reverb.feedback, tween);
        self.reverb_effect.set_damping(reverb.damping, tween);
        self.reverb_effect
            .set_stereo_width(reverb.stereo_width, tween);
        self.reverb_effect
            .set_mix(Mix(reverb.wet_mix.clamp(0.0, 1.0)), tween);
    }

    #[allow(clippy::cast_possible_truncation)]
    fn evaluate_spatial_source(
        &mut self,
        source: &SnapshotAudioSource,
        listener: AudioListenerSnapshot,
        medium: AcousticMedium,
        materials: &MaterialRegistry,
        should_trace: bool,
        rays_per_source: u8,
    ) -> EvaluatedSourceState {
        if source.bus == AudioBus::Ui {
            return EvaluatedSourceState {
                id: source.id,
                effective_gain: source.gain.max(0.0),
                low_pass_hz: 20_000.0,
                pitch_ratio: 1.0,
                trace: AcousticTraceResult::default(),
            };
        }

        let medium_effect = medium.effect();
        if medium == AcousticMedium::Vacuum || medium_effect.gain <= 0.0 {
            return EvaluatedSourceState {
                id: source.id,
                effective_gain: 0.0,
                low_pass_hz: 0.0,
                pitch_ratio: 0.0,
                trace: AcousticTraceResult {
                    blocked_by_vacuum: true,
                    direct_gain: 0.0,
                    occlusion_factor: 1.0,
                    ..AcousticTraceResult::default()
                },
            };
        }

        let dist_m = source.position_m.distance(listener.position_m) as f32;
        let distance_gain = 1.0 / (dist_m * dist_m).mul_add(0.04, 1.0);

        let trace = if should_trace {
            self.ray_tracer.trace_source(
                &self.chunk_cache,
                materials,
                AcousticTraceRequest {
                    source_pos: source.position_m,
                    listener_pos: listener.position_m,
                    sound_speed_mps: medium.sound_speed(),
                    requested_rays: rays_per_source,
                },
                Some(&mut self.budget),
            )
        } else {
            self.active_emitters
                .get(&source.id)
                .map(|e| e.last_trace.clone())
                .or_else(|| self.last_evaluated.get(&source.id).map(|e| e.trace.clone()))
                .unwrap_or_default()
        };

        let iso_bands = self.iso_table.band_transmission(
            listener.temperature_k,
            listener.pressure_pa,
            listener.relative_humidity_01,
            dist_m,
        );
        let iso_gain = (iso_bands[0] + iso_bands[1] + iso_bands[2]) / 3.0;
        let iso_cutoff = if iso_bands[2] < 0.25 {
            4_500.0
        } else if iso_bands[2] < 0.6 {
            10_000.0
        } else {
            20_000.0
        };

        let effective_gain = (source.gain.max(0.0)
            * distance_gain
            * medium_effect.gain
            * trace.direct_gain
            * iso_gain)
            .clamp(0.0, 2.0);
        let low_pass_hz = f32::from(medium_effect.low_pass_hz.unwrap_or(20_000))
            .min(trace.low_pass_cutoff_hz)
            .min(iso_cutoff);
        let pitch_ratio = compute_doppler_pitch_ratio(
            source.position_m,
            source.velocity_mps,
            listener.position_m,
            listener.velocity_mps,
            medium.sound_speed(),
        );

        let eval = EvaluatedSourceState {
            id: source.id,
            effective_gain,
            low_pass_hz,
            pitch_ratio,
            trace,
        };
        self.last_evaluated.insert(source.id, eval.clone());
        eval
    }

    fn update_spatial_emitter(
        &mut self,
        source: &SnapshotAudioSource,
        listener_pos_m: DVec3,
        eval: &EvaluatedSourceState,
    ) {
        let rel_pos = (source.position_m - listener_pos_m).as_vec3();
        let tween = Tween {
            duration: Duration::from_millis(45),
            ..Default::default()
        };

        if !self.active_emitters.contains_key(&source.id) {
            let sound_data = self
                .sound_bank
                .get_for_seed(source.sound, source.variant_seed);
            let mut builder = SpatialTrackBuilder::new()
                .distances(SpatialTrackDistances {
                    min_distance: 1.0,
                    max_distance: 128.0,
                })
                .with_send(&self.reverb_send, -8.0);
            let filter = builder.add_effect(
                FilterBuilder::new()
                    .mode(FilterMode::LowPass)
                    .cutoff(f64::from(eval.low_pass_hz.max(60.0))),
            );
            let parent_track = match source.bus {
                AudioBus::Ambient => &mut self.ambient_track,
                AudioBus::Voice => &mut self.voice_track,
                AudioBus::Music => &mut self.music_track,
                AudioBus::Effects | AudioBus::Ui => &mut self.effects_track,
            };
            if let Ok(mut track) =
                parent_track.add_spatial_sub_track(&self.listener, rel_pos, builder)
                && let Ok(mut handle) = track.play(sound_data)
            {
                let rate = f64::from(eval.pitch_ratio.max(0.25));
                handle.set_playback_rate(PlaybackRate(rate), Tween::default());
                track.set_volume(linear_to_decibels(eval.effective_gain), Tween::default());
                self.active_emitters.insert(
                    source.id,
                    ActiveSpatialEmitter {
                        track,
                        filter,
                        sound_handle: handle,
                        last_trace: eval.trace.clone(),
                    },
                );
            }
            return;
        }

        if let Some(emitter) = self.active_emitters.get_mut(&source.id) {
            emitter.track.set_position(rel_pos, tween);
            emitter
                .track
                .set_volume(linear_to_decibels(eval.effective_gain), tween);
            emitter
                .filter
                .set_cutoff(f64::from(eval.low_pass_hz.max(60.0)), tween);
            emitter
                .sound_handle
                .set_playback_rate(PlaybackRate(f64::from(eval.pitch_ratio.max(0.25))), tween);
            emitter.last_trace = eval.trace.clone();
        }
    }

    fn update_music_block_track(
        &mut self,
        source: &SnapshotAudioSource,
        listener_pos_m: DVec3,
        eval: &EvaluatedSourceState,
    ) {
        let rel_pos = (source.position_m - listener_pos_m).as_vec3();
        let tween = Tween {
            duration: Duration::from_millis(45),
            ..Default::default()
        };
        if let Some(block) = self.music_blocks.get_mut(&source.id) {
            block.track.set_position(rel_pos, tween);
            block
                .track
                .set_volume(linear_to_decibels(eval.effective_gain), tween);
            block
                .filter
                .set_cutoff(f64::from(eval.low_pass_hz.max(60.0)), tween);
            block.stream_handle.set_playback_rate(eval.pitch_ratio);
            block.last_trace = eval.trace.clone();
        }
    }

    fn play_one_shot_trigger(
        &mut self,
        trigger: &SnapshotAudioSource,
        listener_pos_m: DVec3,
        eval: &EvaluatedSourceState,
    ) {
        if trigger.bus != AudioBus::Ui && eval.effective_gain <= 1e-4 {
            return;
        }
        let sound_data = self
            .sound_bank
            .get_for_seed(trigger.sound, trigger.variant_seed)
            .volume(linear_to_decibels(eval.effective_gain))
            .playback_rate(PlaybackRate(f64::from(eval.pitch_ratio.max(0.25))));

        if trigger.bus == AudioBus::Ui {
            let _ = self.ui_track.play(sound_data);
            return;
        }

        let rel_pos = (trigger.position_m - listener_pos_m).as_vec3();
        let builder = SpatialTrackBuilder::new()
            .persist_until_sounds_finish(true)
            .with_effect(
                FilterBuilder::new()
                    .mode(FilterMode::LowPass)
                    .cutoff(f64::from(eval.low_pass_hz.max(60.0))),
            )
            .with_send(&self.reverb_send, -8.0);
        if let Ok(mut track) =
            self.effects_track
                .add_spatial_sub_track(&self.listener, rel_pos, builder)
        {
            let _ = track.play(sound_data);
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn refresh_voice_emitters(
        &mut self,
        listener: AudioListenerSnapshot,
        medium: AcousticMedium,
        materials: &MaterialRegistry,
        should_trace: bool,
        rays_per_source: u8,
    ) {
        let sender_ids: Vec<u64> = self.voice_emitters.keys().copied().collect();
        let tween = Tween {
            duration: Duration::from_millis(40),
            ..Default::default()
        };
        let medium_effect = medium.effect();

        for sender_id in sender_ids {
            let (pos_m, vel_mps, prev_trace) = match self.voice_emitters.get(&sender_id) {
                Some(e) => (e.position_m, e.velocity_mps, e.last_trace.clone()),
                None => continue,
            };

            let (gain, cutoff, rate, trace) = if medium == AcousticMedium::Vacuum {
                (
                    0.0,
                    60.0,
                    1.0,
                    AcousticTraceResult {
                        blocked_by_vacuum: true,
                        direct_gain: 0.0,
                        occlusion_factor: 1.0,
                        ..AcousticTraceResult::default()
                    },
                )
            } else {
                let trace = if should_trace {
                    self.ray_tracer.trace_source(
                        &self.chunk_cache,
                        materials,
                        AcousticTraceRequest {
                            source_pos: pos_m,
                            listener_pos: listener.position_m,
                            sound_speed_mps: medium.sound_speed(),
                            requested_rays: rays_per_source,
                        },
                        Some(&mut self.budget),
                    )
                } else {
                    prev_trace
                };
                let dist_m = pos_m.distance(listener.position_m) as f32;
                let dist_gain = 1.0 / (dist_m * dist_m).mul_add(0.04, 1.0);
                let iso = self.iso_table.band_transmission(
                    listener.temperature_k,
                    listener.pressure_pa,
                    listener.relative_humidity_01,
                    dist_m,
                );
                let iso_gain = (iso[0] + iso[1] + iso[2]) / 3.0;
                let gain =
                    (dist_gain * medium_effect.gain * trace.direct_gain * iso_gain).clamp(0.0, 1.5);
                let cutoff = f32::from(medium_effect.low_pass_hz.unwrap_or(20_000))
                    .min(trace.low_pass_cutoff_hz)
                    .max(60.0);
                let rate = compute_doppler_pitch_ratio(
                    pos_m,
                    vel_mps,
                    listener.position_m,
                    listener.velocity_mps,
                    medium.sound_speed(),
                )
                .max(0.25);
                (gain, cutoff, rate, trace)
            };

            if let Some(emitter) = self.voice_emitters.get_mut(&sender_id) {
                let rel_pos = (pos_m - listener.position_m).as_vec3();
                emitter.track.set_position(rel_pos, tween);
                emitter.track.set_volume(linear_to_decibels(gain), tween);
                emitter.filter.set_cutoff(f64::from(cutoff), tween);
                emitter.stream_handle.set_playback_rate(rate);
                emitter.last_trace = trace;
            }
        }
    }
}

fn build_bus_track<B: Backend>(
    manager: &mut AudioManager<B>,
    reverb_send: Option<&SendTrackHandle>,
    send_db: f32,
) -> Result<(TrackHandle, FilterHandle), kira::ResourceLimitReached> {
    let mut builder = TrackBuilder::new();
    let filter = builder.add_effect(
        FilterBuilder::new()
            .mode(FilterMode::LowPass)
            .cutoff(20_000.0),
    );
    if let Some(send) = reverb_send {
        builder = builder.with_send(send, send_db);
    }
    let track = manager.add_sub_track(builder)?;
    Ok((track, filter))
}

fn linear_to_decibels(gain: f32) -> Decibels {
    if gain <= 1e-4 {
        Decibels::SILENCE
    } else {
        Decibels((20.0 * gain.log10()).clamp(-60.0, 6.0))
    }
}

/// Dedicated background audio worker thread receiving immutable snapshots and voice
/// datagrams over bounded `flume` channels.
#[derive(Debug)]
pub struct AudioWorkerHandle {
    shutdown_tx: flume::Sender<()>,
    join_handle: Option<JoinHandle<()>>,
}

impl AudioWorkerHandle {
    /// Spawns a background audio worker driving `KiraAudioEngine<DefaultBackend>`.
    ///
    /// # Errors
    ///
    /// Returns [`AudioEngineError`] if Kira backend initialization or worker thread creation fails.
    pub fn spawn(
        snapshot_rx: flume::Receiver<AudioSnapshot>,
        voice_rx: flume::Receiver<VoiceFrame>,
        materials: Arc<MaterialRegistry>,
    ) -> Result<Self, AudioEngineError> {
        let mut engine = KiraAudioEngine::<DefaultBackend>::new(
            AudioManagerSettings::default(),
            materials.id_of("air"),
        )?;
        let (shutdown_tx, shutdown_rx) = flume::bounded::<()>(1);
        let join_handle = thread::Builder::new()
            .name("cosmos-audio-worker".to_owned())
            .spawn(move || {
                while shutdown_rx.try_recv().is_err() {
                    let mut processed = false;
                    while let Ok(snapshot) = snapshot_rx.try_recv() {
                        let _ = engine.process_snapshot(&snapshot, &materials);
                        processed = true;
                    }
                    while let Ok(frame) = voice_rx.try_recv() {
                        let _ = engine.ingest_voice_frame(&frame, Vec3::ZERO, &materials);
                        processed = true;
                    }
                    if !processed {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
            })
            .map_err(|err| AudioEngineError::BackendInit(err.to_string()))?;

        Ok(Self {
            shutdown_tx,
            join_handle: Some(join_handle),
        })
    }
}

impl Drop for AudioWorkerHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.try_send(());
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::sync::Arc;

    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::chunk::ChunkData;
    use glam::{DVec3, Vec3};
    use kira::AudioManagerSettings;
    use kira::backend::mock::{MockBackend, MockBackendSettings};

    use crate::bank::SoundId;
    use crate::music::MusicContext;
    use crate::voice::{
        OpusVoiceEncoder, VOICE_FRAME_SAMPLES, VOICE_SAMPLE_RATE_HZ, VoiceCodecConfig, VoiceFrame,
    };

    use super::{
        AcousticMedium, AcousticTracingConfig, AudioBus, AudioEvent, AudioListenerSnapshot,
        AudioListenerState, AudioSnapshot, AudioSourceId, AudioSystem, KiraAudioEngine,
        SnapshotAudioSource, SpatialAudioSource, UNDERWATER_LOW_PASS_HZ, audio_snapshot_channel,
    };

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    fn mock_engine(materials: &MaterialRegistry) -> KiraAudioEngine<MockBackend> {
        let settings = AudioManagerSettings {
            backend_settings: MockBackendSettings {
                sample_rate: 48_000,
            },
            ..Default::default()
        };
        KiraAudioEngine::<MockBackend>::new(settings, materials.id_of("air"))
            .expect("headless mock kira engine")
    }

    fn air_voxel() -> Voxel {
        Voxel {
            material: 0,
            fluid_type: 0,
            fluid_level: 0,
            temperature: 293,
            pressure: 101,
        }
    }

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

    fn build_test_chunk(materials: &MaterialRegistry) -> (ChunkCoord, Arc<ChunkData>) {
        let stone = materials.id_of("stone").expect("stone");
        let water = materials.id_of("water").expect("water");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut chunk = ChunkData::new(coord);
        for x in 0..16u8 {
            for y in 0..8u8 {
                for z in 0..8u8 {
                    chunk.set(LocalPos::new(x, y, z), air_voxel());
                }
            }
        }
        for y in 0..8u8 {
            for z in 0..8u8 {
                chunk.set(
                    LocalPos::new(6, y, z),
                    Voxel {
                        material: stone,
                        ..air_voxel()
                    },
                );
            }
        }
        chunk.set(
            LocalPos::new(10, 4, 4),
            Voxel {
                material: 0,
                fluid_type: u8::try_from(water).expect("water id fits u8"),
                fluid_level: 200,
                temperature: 290,
                pressure: 101,
            },
        );
        chunk.set(
            LocalPos::new(12, 4, 4),
            Voxel {
                material: 0,
                fluid_type: 0,
                fluid_level: 0,
                temperature: 293,
                pressure: 0,
            },
        );
        (coord, Arc::new(chunk))
    }

    #[test]
    fn headless_kira_engine_processes_occlusion_and_vacuum() {
        let materials = test_materials();
        let mut engine = mock_engine(&materials);
        let (sender, receiver) = audio_snapshot_channel(4);
        let (coord, chunk_arc) = build_test_chunk(&materials);

        // 1. Listener in air behind wall relative to approaching source at (2.5, 4.5, 4.5).
        assert!(sender.try_send(AudioSnapshot {
            tick: 4,
            dt_seconds: 0.05,
            listener: AudioListenerSnapshot {
                position_m: DVec3::new(8.5, 4.5, 4.5),
                ..AudioListenerSnapshot::default()
            },
            sources: vec![SnapshotAudioSource {
                id: AudioSourceId(1),
                bus: AudioBus::Effects,
                sound: SoundId::GeneratorHum,
                variant_seed: 1,
                position_m: DVec3::new(2.5, 4.5, 4.5),
                velocity_mps: Vec3::new(25.0, 0.0, 0.0),
                gain: 1.0,
                player_triggered: false,
                is_music_player_block: false,
            }],
            updated_chunks: vec![(coord, chunk_arc)],
            ..AudioSnapshot::default()
        }));

        let snap1 = receiver.recv().expect("snapshot 1");
        let diag1 = engine.process_snapshot(&snap1, &materials);
        assert_eq!(diag1.evaluated_sources.len(), 1);
        assert!(diag1.evaluated_sources[0].trace.occluded_voxels >= 1);
        assert!(diag1.evaluated_sources[0].low_pass_hz < 12_000.0);
        assert!(diag1.evaluated_sources[0].pitch_ratio > 1.05);
        assert_eq!(diag1.music_context, MusicContext::Peaceful);

        // 2. Listener in vacuum (x=12, y=4, z=4, P==0) -> world sources cut out, UI stays audible.
        assert!(sender.try_send(AudioSnapshot {
            tick: 8,
            dt_seconds: 0.05,
            listener: AudioListenerSnapshot {
                position_m: DVec3::new(12.5, 4.5, 4.5),
                ..AudioListenerSnapshot::default()
            },
            sources: vec![
                SnapshotAudioSource {
                    id: AudioSourceId(1),
                    bus: AudioBus::Effects,
                    sound: SoundId::GeneratorHum,
                    variant_seed: 1,
                    position_m: DVec3::new(13.5, 4.5, 4.5),
                    velocity_mps: Vec3::ZERO,
                    gain: 1.0,
                    player_triggered: false,
                    is_music_player_block: false,
                },
                SnapshotAudioSource {
                    id: AudioSourceId(2),
                    bus: AudioBus::Ui,
                    sound: SoundId::UiClick,
                    variant_seed: 7,
                    position_m: DVec3::ZERO,
                    velocity_mps: Vec3::ZERO,
                    gain: 0.8,
                    player_triggered: true,
                    is_music_player_block: false,
                },
            ],
            ..AudioSnapshot::default()
        }));

        let snap2 = receiver.recv().expect("snapshot 2");
        let diag2 = engine.process_snapshot(&snap2, &materials);
        assert_eq!(diag2.listener_medium, AcousticMedium::Vacuum);
        let world_src = diag2
            .evaluated_sources
            .iter()
            .find(|s| s.id == AudioSourceId(1))
            .expect("world src");
        let ui_src = diag2
            .evaluated_sources
            .iter()
            .find(|s| s.id == AudioSourceId(2))
            .expect("ui src");
        assert_eq!(world_src.effective_gain, 0.0);
        assert!(ui_src.effective_gain > 0.0);
    }

    #[test]
    fn headless_kira_engine_processes_underwater_800hz_lpf() {
        let materials = test_materials();
        let mut engine = mock_engine(&materials);
        let (sender, receiver) = audio_snapshot_channel(4);
        let (coord, chunk_arc) = build_test_chunk(&materials);

        assert!(sender.try_send(AudioSnapshot {
            tick: 12,
            dt_seconds: 0.05,
            listener: AudioListenerSnapshot {
                position_m: DVec3::new(10.5, 4.5, 4.5),
                ..AudioListenerSnapshot::default()
            },
            sources: vec![SnapshotAudioSource {
                id: AudioSourceId(1),
                bus: AudioBus::Effects,
                sound: SoundId::GeneratorHum,
                variant_seed: 1,
                position_m: DVec3::new(9.5, 4.5, 4.5),
                velocity_mps: Vec3::ZERO,
                gain: 1.0,
                player_triggered: false,
                is_music_player_block: false,
            }],
            updated_chunks: vec![(coord, chunk_arc)],
            ..AudioSnapshot::default()
        }));
        let snap = receiver.recv().expect("snapshot");
        let diag = engine.process_snapshot(&snap, &materials);
        assert_eq!(diag.listener_medium, AcousticMedium::Underwater);
        assert!(diag.evaluated_sources[0].low_pass_hz <= f32::from(UNDERWATER_LOW_PASS_HZ));
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn headless_kira_engine_ingests_spatial_opus_voice_and_music_block() {
        let materials = test_materials();
        let mut engine = mock_engine(&materials);
        let (coord, chunk_arc) = build_test_chunk(&materials);
        engine.process_snapshot(
            &AudioSnapshot {
                updated_chunks: vec![(coord, chunk_arc)],
                listener: AudioListenerSnapshot {
                    position_m: DVec3::new(10.5, 4.5, 4.5),
                    ..AudioListenerSnapshot::default()
                },
                ..AudioSnapshot::default()
            },
            &materials,
        );

        let mut encoder = OpusVoiceEncoder::new(VoiceCodecConfig::default()).expect("encoder");
        let pcm: Vec<f32> = (0..VOICE_FRAME_SAMPLES)
            .map(|i| 0.3 * (TAU * 350.0 * (i as f32 / VOICE_SAMPLE_RATE_HZ as f32)).sin())
            .collect();
        let opus_data = encoder.encode_frame(&pcm).expect("encode");
        let played = engine
            .ingest_voice_frame(
                &VoiceFrame {
                    sender_id: 77,
                    opus_data,
                    source_pos: WorldPos { x: 9, y: 4, z: 4 },
                },
                Vec3::ZERO,
                &materials,
            )
            .expect("voice frame");
        assert!(played);

        engine
            .ingest_music_block_pcm(
                AudioSourceId(999),
                DVec3::new(9.5, 4.5, 4.5),
                Vec3::ZERO,
                &pcm,
            )
            .expect("music block");
    }
}
