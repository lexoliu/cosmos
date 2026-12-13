//! Client spatial audio, S64 acoustic ray tracing, physical acoustics, adaptive music,
//! and spatial Opus voice communication for Cosmos.

pub mod acoustics;
pub mod bank;
pub mod budget;
pub mod midi;
pub mod music;
pub mod physics;
pub mod synth;
pub mod system;
pub mod voice;
pub mod voxel_props;

pub use acoustics::{
    AcousticRayTracer, AcousticS64, AcousticS64Builder, AcousticTraceRequest, AcousticTraceResult,
    EarlyReflection, MAX_ACOUSTIC_RAY_DISTANCE_M,
};
pub use bank::{SYNTH_SAMPLE_RATE_HZ, SoundBank, SoundId, select_variant, synthesize_sound};
pub use budget::{
    AudioBudgetController, BudgetSourceCandidate, DEFAULT_RAYS_PER_SOURCE, DEFAULT_SOURCE_LIMIT,
    MAX_RAYS_PER_SOURCE, MAX_SOURCE_LIMIT, MAX_UPDATE_INTERVAL_FRAMES, MIN_RAYS_PER_SOURCE,
    MIN_SOURCE_LIMIT, MIN_UPDATE_INTERVAL_FRAMES,
};
pub use midi::{
    ControlPoint, DEFAULT_PPQ, InstrumentPatch, MAX_BPM, MIN_BPM, NoteEvent, Score, ScoreError,
    ScoreMixConfig, ScoreTrack, StaticScore, StaticScoreTrack, TimeSignature, decode_smf,
    encode_smf, midi_note_to_hz, parse_pitch, parse_score_toml,
};
pub use music::{
    COMBAT_EXIT_HOLD_S, COMBAT_FADE_IN_S, MusicContext, MusicManager, MusicStateSnapshot,
    NORMAL_MUSIC_CROSSFADE_S, VARIANTS_PER_CONTEXT, VOICE_DUCK_GAIN, all_soundtrack_scores,
    compiled_score, load_score, synthesize_music_stem, synthesize_music_stem_with_config,
};
pub use physics::{
    ACOUSTIC_BAND_FREQUENCIES_HZ, Iso9613LookupTable, SabineReverbEstimate, SabineReverbEstimator,
    classify_voxel_medium, compute_doppler_pitch_ratio, iso9613_alpha_db_per_m,
};
pub use synth::{MASTER_PEAK_CEILING, RenderConfig, RenderedStem, encode_wav_i16, render_score};
pub use system::{
    AcousticMedium, AcousticTracingConfig, AudioBus, AudioEngineError, AudioFrameDiagnostics,
    AudioListenerSnapshot, AudioListenerState, AudioMixState, AudioSnapshot, AudioSnapshotSender,
    AudioSourceId, AudioSystem, AudioWorkerHandle, EvaluatedSourceState, GameAudioBackend,
    GameAudioManager, KiraAudioEngine, MediumEffect, ReverbModelConfig,
    STANDARD_AIR_SOUND_SPEED_MPS, SnapshotAudioSource, UNDERWATER_LOW_PASS_HZ,
    audio_snapshot_channel,
};
pub use voice::{
    AudioInputMode, CapturedVoicePacket, DEFAULT_VOICE_PEAK_LIMIT, MAX_OPUS_VOICE_FRAME_BYTES,
    MAX_VOICE_BITRATE_BPS, MIN_VOICE_BITRATE_BPS, OpusVoiceDecoder, OpusVoiceEncoder,
    SoftwareVoiceCapturePipeline, VOICE_FRAME_MS, VOICE_FRAME_SAMPLES, VOICE_SAMPLE_RATE_HZ,
    VoiceActivityDetector, VoiceCaptureConfig, VoiceCaptureDeviceInfo, VoiceCaptureSession,
    VoiceCodecConfig, VoiceDelivery, VoiceError, VoiceFrame, VoiceListenerTarget,
    VoiceParticipantMix, VoicePipelineConfig, VoiceReceiverMixer, VoiceRouting, VoiceSenderState,
    VoiceStreamData, VoiceStreamHandle, VoiceStreamSink, VoiceStreamSound, limit_pcm_peaks,
    voice_stream_pair,
};
pub use voxel_props::{
    AcousticChunkCache, AcousticVoxelSample, AcousticWorldView, VoxelWorldAcousticView,
};
