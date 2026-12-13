//! Spatial voice capture (`cpal`), VAD, Opus 20 ms codec, and receiver mixing.
//!
//! Server routing operates strictly on undecoded [`VoiceFrame`] datagrams via
//! [`VoiceRouting`] without linking `opus` playback or decoding. Client
//! reception decodes 20 ms Opus payloads, applies a brick-wall peak limiter and
//! per-player mute/gain controls, and injects PCM into Kira spatial tracks.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use cosmos_core::coord::WorldPos;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use kira::Frame;
use kira::info::Info;
use kira::sound::{Sound, SoundData};
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::system::{AcousticMedium, AudioListenerState, MediumEffect};

/// Canonical voice sample rate required by Opus and Kira (48 kHz).
pub const VOICE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Canonical Opus voice frame duration in milliseconds (50 fps).
pub const VOICE_FRAME_MS: u16 = 20;

/// Mono sample count per 20 ms frame at 48 kHz (`48_000 * 20 / 1000 = 960`).
pub const VOICE_FRAME_SAMPLES: usize = 960;

/// Maximum Opus voice payload bytes per 20 ms frame (spec 06 cap).
pub const MAX_OPUS_VOICE_FRAME_BYTES: usize = 256;

/// Minimum allowed Opus target bitrate (24 kbps).
pub const MIN_VOICE_BITRATE_BPS: u32 = 24_000;

/// Maximum allowed Opus target bitrate (64 kbps).
pub const MAX_VOICE_BITRATE_BPS: u32 = 64_000;

/// Brick-wall peak ceiling applied before spatial mixing.
pub const DEFAULT_VOICE_PEAK_LIMIT: f32 = 0.95;

/// Voice input source selection exposed in client settings (spec 06).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioInputMode {
    /// Capture from microphone device (`cpal::default_input_device()`).
    #[default]
    Microphone,
    /// Capture from platform system audio loopback monitor.
    SystemAudio,
    /// Mix microphone and system audio together.
    Mixed,
}

/// Errors produced by Opus voice encoding/decoding and `cpal` capture setup.
#[derive(Debug, Error)]
pub enum VoiceError {
    /// PCM input buffer length did not match the 20 ms 48 kHz frame size.
    #[error("expected {expected} mono PCM samples for 20 ms frame, got {actual}")]
    InvalidFrameLength {
        /// Expected sample count (`960`).
        expected: usize,
        /// Actual sample count supplied.
        actual: usize,
    },
    /// Incoming Opus payload exceeded [`MAX_OPUS_VOICE_FRAME_BYTES`].
    #[error("opus payload size {len} exceeds maximum {max} bytes")]
    PayloadTooLarge {
        /// Actual payload byte length.
        len: usize,
        /// Maximum allowed payload length (`256`).
        max: usize,
    },
    /// Underlying `libopus` codec error.
    #[error("opus codec error: {0}")]
    Opus(#[from] opus::Error),
    /// No audio input or loopback device is available on the host.
    #[error("no audio input device available")]
    NoInputDevice,
    /// `cpal` device enumeration or stream construction error.
    #[error("cpal audio capture error: {0}")]
    Capture(String),
}

/// Configuration for microphone/system audio capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCaptureConfig {
    /// Target capture sample rate in Hz (default `48_000`).
    pub sample_rate_hz: u32,
    /// Capture channel count (`1` for mono voice).
    pub channels: u16,
    /// Frame duration in milliseconds (`20` ms).
    pub frame_ms: u16,
}

impl Default for VoiceCaptureConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: VOICE_SAMPLE_RATE_HZ,
            channels: 1,
            frame_ms: VOICE_FRAME_MS,
        }
    }
}

/// Configuration for the Opus voice encoder/decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCodecConfig {
    /// Target bitrate in bits/sec (`24_000..=64_000`, default `32_000`).
    pub bitrate_bps: u32,
    /// Encoder computational complexity (`0..=10`, default `5`).
    pub complexity: u8,
}

impl Default for VoiceCodecConfig {
    fn default() -> Self {
        Self {
            bitrate_bps: 32_000,
            complexity: 5,
        }
    }
}

/// Transmitted or received 20 ms Opus voice datagram payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceFrame {
    /// Authoritative sender player/entity ID.
    pub sender_id: u64,
    /// Encoded Opus payload (`<= 256` bytes).
    pub opus_data: Vec<u8>,
    /// Authoritative sender world voxel position.
    pub source_pos: WorldPos,
}

/// Server-side spatial routing constraints for undecoded voice datagrams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceRouting {
    /// Maximum acoustic hearing distance in voxels.
    pub max_distance_voxels: u32,
    /// Upper cap on routed receive gain.
    pub server_gain_limit: f32,
}

impl Default for VoiceRouting {
    fn default() -> Self {
        Self {
            max_distance_voxels: 256,
            server_gain_limit: 1.0,
        }
    }
}

/// Receiver-side per-player mute and volume control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParticipantMix {
    /// Linear receive gain multiplier (`>= 0.0`).
    pub receive_gain: f32,
    /// True when the local user muted this sender.
    pub muted: bool,
}

impl Default for VoiceParticipantMix {
    fn default() -> Self {
        Self {
            receive_gain: 1.0,
            muted: false,
        }
    }
}

/// Authoritative speaker state used for server-side spatial voice filtering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSenderState {
    /// Sender player ID.
    pub sender_id: u64,
    /// Sender world position.
    pub position: WorldPos,
    /// Medium surrounding the sender.
    pub medium: AcousticMedium,
    /// Emission gain multiplier.
    pub emission_gain: f32,
}

impl VoiceSenderState {
    /// Builds sender state from a [`VoiceFrame`] and medium classification.
    #[must_use]
    pub const fn from_frame(frame: &VoiceFrame, medium: AcousticMedium) -> Self {
        Self {
            sender_id: frame.sender_id,
            position: frame.source_pos,
            medium,
            emission_gain: 1.0,
        }
    }
}

/// Listener target evaluated by [`VoiceRouting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceListenerTarget {
    /// Listener player ID.
    pub listener_id: u64,
    /// Listener pose and acoustic medium.
    pub state: AudioListenerState,
    /// Per-sender mute/gain override.
    pub mix: VoiceParticipantMix,
}

impl VoiceListenerTarget {
    /// Creates a target with default unmuted unity mix.
    #[must_use]
    pub const fn new(listener_id: u64, state: AudioListenerState) -> Self {
        Self {
            listener_id,
            state,
            mix: VoiceParticipantMix {
                receive_gain: 1.0,
                muted: false,
            },
        }
    }
}

/// Computed delivery parameters for one sender-listener pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceDelivery {
    /// Target listener player ID.
    pub listener_id: u64,
    /// Source sender player ID.
    pub sender_id: u64,
    /// Combined linear gain.
    pub gain: f32,
    /// Combined medium attenuation/filter effect.
    pub medium_effect: MediumEffect,
    /// Acoustic propagation delay in seconds.
    pub delay_seconds: f32,
}

impl VoiceRouting {
    /// Computes spatial delivery for a single sender-listener pair, or `None` if silent/culled.
    #[must_use]
    pub fn delivery(
        self,
        sender: VoiceSenderState,
        listener: VoiceListenerTarget,
    ) -> Option<VoiceDelivery> {
        if listener.mix.muted || sender.sender_id == listener.listener_id {
            return None;
        }

        let distance_sq = world_distance_sq(sender.position, listener.state.position);
        let max_distance_sq = f64::from(self.max_distance_voxels).powi(2);
        if distance_sq > max_distance_sq {
            return None;
        }

        let sender_effect = sender.medium.effect();
        let listener_effect = listener.state.medium.effect();
        let combined_gain = distance_attenuation(distance_sq)
            * sender.emission_gain.max(0.0)
            * listener.mix.receive_gain.max(0.0)
            * sender_effect.gain
            * listener_effect.gain;
        let gain = combined_gain.min(self.server_gain_limit.max(0.0));
        if gain <= 0.0 {
            return None;
        }

        let sound_speed = listener.state.medium.sound_speed();
        if sound_speed <= 0.0 {
            return None;
        }

        Some(VoiceDelivery {
            listener_id: listener.listener_id,
            sender_id: sender.sender_id,
            gain,
            medium_effect: MediumEffect {
                gain,
                low_pass_hz: min_optional_u16(
                    sender_effect.low_pass_hz,
                    listener_effect.low_pass_hz,
                ),
                pitch_ratio: sender_effect.pitch_ratio * listener_effect.pitch_ratio,
            },
            delay_seconds: f64_to_f32(distance_sq.sqrt()) / sound_speed,
        })
    }

    /// Routes `sender` to all audible listeners.
    #[must_use]
    pub fn route(
        self,
        sender: VoiceSenderState,
        listeners: impl IntoIterator<Item = VoiceListenerTarget>,
    ) -> Vec<VoiceDelivery> {
        listeners
            .into_iter()
            .filter_map(|listener| self.delivery(sender, listener))
            .collect()
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn distance_attenuation(distance_sq: f64) -> f32 {
    if distance_sq <= 1.0 {
        return 1.0;
    }
    (1.0 / distance_sq) as f32
}

#[allow(clippy::cast_precision_loss)]
fn world_distance_sq(a: WorldPos, b: WorldPos) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

#[allow(clippy::cast_possible_truncation)]
const fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

fn min_optional_u16(left: Option<u16>, right: Option<u16>) -> Option<u16> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

/// Combined capture, codec, and spatial routing settings.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VoicePipelineConfig {
    /// Input capture parameters.
    pub capture: VoiceCaptureConfig,
    /// Opus encoder parameters.
    pub codec: VoiceCodecConfig,
    /// Server-side spatial routing limits.
    pub routing: VoiceRouting,
}

/// RMS energy + hangover Voice Activity Detector (VAD) suppressing silence datagrams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceActivityDetector {
    threshold_dbfs: f32,
    hangover_frames: u16,
    remaining_hangover: u16,
}

impl Default for VoiceActivityDetector {
    fn default() -> Self {
        Self::new(-45.0, 10)
    }
}

impl VoiceActivityDetector {
    /// Creates a VAD with `threshold_dbfs` (e.g. `-45.0`) and `hangover_frames` (20 ms steps).
    #[must_use]
    pub const fn new(threshold_dbfs: f32, hangover_frames: u16) -> Self {
        Self {
            threshold_dbfs,
            hangover_frames,
            remaining_hangover: 0,
        }
    }

    /// Computes RMS energy in dBFS for a PCM slice (`-120.0` for digital silence).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn rms_dbfs(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return -120.0;
        }
        let sum_sq: f64 = samples
            .iter()
            .map(|&s| {
                let f = f64::from(s);
                f * f
            })
            .sum();
        let rms = (sum_sq / samples.len() as f64).sqrt();
        if rms <= 1e-6 {
            -120.0
        } else {
            (20.0 * rms.log10()) as f32
        }
    }

    /// Evaluates one 20 ms frame and returns `true` when voice should be transmitted.
    pub fn process_frame(&mut self, samples: &[f32]) -> bool {
        if Self::rms_dbfs(samples) >= self.threshold_dbfs {
            self.remaining_hangover = self.hangover_frames;
            true
        } else if self.remaining_hangover > 0 {
            self.remaining_hangover -= 1;
            true
        } else {
            false
        }
    }

    /// Resets hangover state back to silent.
    pub const fn reset(&mut self) {
        self.remaining_hangover = 0;
    }
}

/// Opus 48 kHz mono 20 ms encoder bounded to `<= 256` byte packets.
pub struct OpusVoiceEncoder {
    encoder: opus::Encoder,
    config: VoiceCodecConfig,
}

impl std::fmt::Debug for OpusVoiceEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpusVoiceEncoder")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OpusVoiceEncoder {
    /// Initializes an Opus `VoIP` encoder with bitrate clamped to `24..=64` kbps.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Opus`] if libopus fails to allocate or configure the encoder.
    pub fn new(config: VoiceCodecConfig) -> Result<Self, VoiceError> {
        let mut encoder = opus::Encoder::new(
            VOICE_SAMPLE_RATE_HZ,
            opus::Channels::Mono,
            opus::Application::Voip,
        )?;
        let bitrate = config
            .bitrate_bps
            .clamp(MIN_VOICE_BITRATE_BPS, MAX_VOICE_BITRATE_BPS);
        let complexity = i32::from(config.complexity.min(10));
        encoder.set_bitrate(opus::Bitrate::Bits(
            i32::try_from(bitrate).unwrap_or(32_000),
        ))?;
        encoder.set_complexity(complexity)?;
        encoder.set_signal(opus::Signal::Voice)?;
        encoder.set_inband_fec(true)?;
        Ok(Self {
            encoder,
            config: VoiceCodecConfig {
                bitrate_bps: bitrate,
                complexity: config.complexity.min(10),
            },
        })
    }

    /// Encodes exactly [`VOICE_FRAME_SAMPLES`] (960) 48 kHz mono samples into `<= 256` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidFrameLength`] if `pcm_mono_48k.len() != 960` or
    /// [`VoiceError::Opus`] if encoding fails.
    pub fn encode_frame(&mut self, pcm_mono_48k: &[f32]) -> Result<Vec<u8>, VoiceError> {
        if pcm_mono_48k.len() != VOICE_FRAME_SAMPLES {
            return Err(VoiceError::InvalidFrameLength {
                expected: VOICE_FRAME_SAMPLES,
                actual: pcm_mono_48k.len(),
            });
        }
        let mut buf = [0u8; MAX_OPUS_VOICE_FRAME_BYTES];
        let encoded_len = self.encoder.encode_float(pcm_mono_48k, &mut buf)?;
        Ok(buf[..encoded_len].to_vec())
    }
}

/// Opus 48 kHz mono 20 ms decoder with Packet Loss Concealment (PLC).
pub struct OpusVoiceDecoder {
    decoder: opus::Decoder,
}

impl std::fmt::Debug for OpusVoiceDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpusVoiceDecoder").finish()
    }
}

impl OpusVoiceDecoder {
    /// Initializes an Opus mono 48 kHz decoder.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Opus`] if libopus fails to initialize the decoder.
    pub fn new() -> Result<Self, VoiceError> {
        let decoder = opus::Decoder::new(VOICE_SAMPLE_RATE_HZ, opus::Channels::Mono)?;
        Ok(Self { decoder })
    }

    /// Decodes a `<= 256` byte Opus packet into 960 mono `f32` samples.
    ///
    /// Pass an empty slice `&[]` to invoke Opus Packet Loss Concealment (PLC).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::PayloadTooLarge`] if `opus_data.len() > 256`, or
    /// [`VoiceError::Opus`] if decoding fails.
    pub fn decode_frame(&mut self, opus_data: &[u8]) -> Result<Vec<f32>, VoiceError> {
        if opus_data.len() > MAX_OPUS_VOICE_FRAME_BYTES {
            return Err(VoiceError::PayloadTooLarge {
                len: opus_data.len(),
                max: MAX_OPUS_VOICE_FRAME_BYTES,
            });
        }
        let mut pcm = vec![0.0_f32; VOICE_FRAME_SAMPLES];
        let samples = self.decoder.decode_float(opus_data, &mut pcm, false)?;
        pcm.truncate(samples);
        Ok(pcm)
    }
}

/// Applies a brick-wall peak limiter (`[-peak_limit, peak_limit]`) to decoded PCM samples.
pub fn limit_pcm_peaks(samples: &mut [f32], peak_limit: f32) {
    let limit = peak_limit.clamp(0.05, 1.0);
    let max_abs = samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if max_abs > limit && max_abs > 1e-6 {
        let scale = limit / max_abs;
        for sample in samples.iter_mut() {
            *sample = (*sample * scale).clamp(-limit, limit);
        }
    }
}

/// Producer handle pushing mono 48 kHz PCM frames into a live Kira [`VoiceStreamDecoder`].
#[derive(Debug, Clone)]
pub struct VoiceStreamSink {
    queue: Arc<Mutex<VecDeque<f32>>>,
    closed: Arc<AtomicBool>,
    max_buffered_samples: usize,
}

impl VoiceStreamSink {
    /// Pushes decoded mono samples into the jitter buffer, dropping oldest samples if full.
    ///
    /// # Panics
    ///
    /// Panics if the jitter buffer mutex is poisoned.
    pub fn push_pcm(&self, samples: &[f32]) {
        let mut guard = self.queue.lock().expect("voice jitter queue poisoned");
        for &sample in samples {
            if guard.len() >= self.max_buffered_samples {
                guard.pop_front();
            }
            guard.push_back(sample);
        }
    }

    /// Marks the stream closed so Kira drops the track cleanly.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    /// Current buffered sample count.
    ///
    /// # Panics
    ///
    /// Panics if the jitter buffer mutex is poisoned.
    #[must_use]
    pub fn buffered_samples(&self) -> usize {
        self.queue
            .lock()
            .expect("voice jitter queue poisoned")
            .len()
    }
}

/// Control handle for a live spatial [`VoiceStreamSound`] playing inside Kira.
#[derive(Debug, Clone)]
pub struct VoiceStreamHandle {
    playback_rate_bits: Arc<AtomicU32>,
    closed: Arc<AtomicBool>,
}

impl VoiceStreamHandle {
    /// Updates the Doppler playback rate multiplier (`0.25..=4.0`).
    pub fn set_playback_rate(&self, rate: f32) {
        self.playback_rate_bits
            .store(rate.clamp(0.25, 4.0).to_bits(), Ordering::Relaxed);
    }

    /// Marks the stream closed so Kira drops it once queued audio finishes.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }
}

/// Kira [`SoundData`] wrapping a live jitter-buffered 48 kHz mono voice/music stream.
#[derive(Debug)]
pub struct VoiceStreamData {
    queue: Arc<Mutex<VecDeque<f32>>>,
    closed: Arc<AtomicBool>,
    playback_rate_bits: Arc<AtomicU32>,
}

/// Active Kira [`Sound`] streaming mono 48 kHz voice/music PCM with Doppler resampling.
#[derive(Debug)]
pub struct VoiceStreamSound {
    queue: Arc<Mutex<VecDeque<f32>>>,
    closed: Arc<AtomicBool>,
    playback_rate_bits: Arc<AtomicU32>,
    prev_sample: f32,
    curr_sample: f32,
    frac_pos: f64,
}

/// Creates a paired [`VoiceStreamSink`] and Kira [`VoiceStreamData`].
#[must_use]
pub fn voice_stream_pair(max_buffer_ms: u32) -> (VoiceStreamSink, VoiceStreamData) {
    let max_buffered_samples =
        ((VOICE_SAMPLE_RATE_HZ as usize) * (max_buffer_ms.max(40) as usize)) / 1000;
    let queue = Arc::new(Mutex::new(VecDeque::with_capacity(max_buffered_samples)));
    let closed = Arc::new(AtomicBool::new(false));
    let playback_rate_bits = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
    (
        VoiceStreamSink {
            queue: Arc::clone(&queue),
            closed: Arc::clone(&closed),
            max_buffered_samples,
        },
        VoiceStreamData {
            queue,
            closed,
            playback_rate_bits,
        },
    )
}

impl SoundData for VoiceStreamData {
    type Error = std::convert::Infallible;
    type Handle = VoiceStreamHandle;

    fn into_sound(self) -> Result<(Box<dyn Sound>, Self::Handle), Self::Error> {
        let handle = VoiceStreamHandle {
            playback_rate_bits: Arc::clone(&self.playback_rate_bits),
            closed: Arc::clone(&self.closed),
        };
        let sound = VoiceStreamSound {
            queue: self.queue,
            closed: self.closed,
            playback_rate_bits: self.playback_rate_bits,
            prev_sample: 0.0,
            curr_sample: 0.0,
            frac_pos: 0.0,
        };
        Ok((Box::new(sound), handle))
    }
}

impl Sound for VoiceStreamSound {
    #[allow(clippy::cast_possible_truncation, clippy::while_float)]
    fn process(&mut self, out: &mut [Frame], dt: f64, _info: &Info) {
        let rate = f64::from(f32::from_bits(
            self.playback_rate_bits.load(Ordering::Relaxed),
        ))
        .clamp(0.25, 4.0);
        let step = dt * f64::from(VOICE_SAMPLE_RATE_HZ) * rate;
        let Ok(mut guard) = self.queue.try_lock() else {
            out.fill(Frame::ZERO);
            return;
        };

        for frame in out.iter_mut() {
            while self.frac_pos >= 1.0 {
                self.frac_pos -= 1.0;
                self.prev_sample = self.curr_sample;
                self.curr_sample = guard.pop_front().unwrap_or(0.0);
            }
            let t = self.frac_pos as f32;
            let s = (self.curr_sample - self.prev_sample).mul_add(t, self.prev_sample);
            *frame = Frame::new(s, s);
            self.frac_pos += step;
        }
    }

    fn finished(&self) -> bool {
        self.closed.load(Ordering::Acquire)
            && self.queue.try_lock().is_ok_and(|guard| guard.is_empty())
    }
}

/// Encoded local microphone/loopback voice packet ready for QUIC Datagram transmission.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedVoicePacket {
    /// Encoded 20 ms Opus payload (`<= 256` bytes).
    pub opus_data: Vec<u8>,
    /// Measured RMS level in dBFS.
    pub rms_dbfs: f32,
}

/// Headless-testable capture pipeline converting arbitrary-rate interleaved PCM into
/// 48 kHz mono 20 ms VAD-gated Opus packets.
#[derive(Debug)]
pub struct SoftwareVoiceCapturePipeline {
    input_sample_rate: u32,
    input_channels: usize,
    resample_cursor: f64,
    prev_mono_sample: f32,
    pending_48k: VecDeque<f32>,
    vad: VoiceActivityDetector,
    encoder: OpusVoiceEncoder,
}

impl SoftwareVoiceCapturePipeline {
    /// Creates a capture pipeline adapting `(input_sample_rate, input_channels)` to 48 kHz mono.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Opus`] if the Opus encoder fails to initialize.
    pub fn new(
        input_sample_rate: u32,
        input_channels: u16,
        vad: VoiceActivityDetector,
        codec: VoiceCodecConfig,
    ) -> Result<Self, VoiceError> {
        Ok(Self {
            input_sample_rate: input_sample_rate.max(8_000),
            input_channels: usize::from(input_channels.max(1)),
            resample_cursor: 0.0,
            prev_mono_sample: 0.0,
            pending_48k: VecDeque::with_capacity(VOICE_FRAME_SAMPLES * 4),
            vad,
            encoder: OpusVoiceEncoder::new(codec)?,
        })
    }

    /// Pushes captured interleaved PCM samples and returns all VAD-active 20 ms Opus packets.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Opus`] if encoding fails.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::while_float
    )]
    pub fn push_interleaved(
        &mut self,
        interleaved: &[f32],
    ) -> Result<Vec<CapturedVoicePacket>, VoiceError> {
        let frames = interleaved.len() / self.input_channels;
        if frames == 0 {
            return Ok(Vec::new());
        }

        if self.input_sample_rate == VOICE_SAMPLE_RATE_HZ {
            for frame_idx in 0..frames {
                let mono = downmix_frame(interleaved, frame_idx, self.input_channels);
                self.pending_48k.push_back(mono);
            }
        } else {
            let step = f64::from(self.input_sample_rate) / f64::from(VOICE_SAMPLE_RATE_HZ);
            let mut mono_buf = Vec::with_capacity(frames + 1);
            mono_buf.push(self.prev_mono_sample);
            for frame_idx in 0..frames {
                mono_buf.push(downmix_frame(interleaved, frame_idx, self.input_channels));
            }
            let frames_f64 = frames as f64;
            while self.resample_cursor < frames_f64 {
                let idx0 = self.resample_cursor.floor() as usize;
                let frac = (self.resample_cursor - idx0 as f64) as f32;
                let s0 = mono_buf[idx0];
                let s1 = mono_buf[(idx0 + 1).min(mono_buf.len() - 1)];
                self.pending_48k.push_back((s1 - s0).mul_add(frac, s0));
                self.resample_cursor += step;
            }
            self.resample_cursor -= frames_f64;
            self.prev_mono_sample = *mono_buf.last().unwrap_or(&0.0);
        }

        let mut packets = Vec::new();
        while self.pending_48k.len() >= VOICE_FRAME_SAMPLES {
            let mut frame = Vec::with_capacity(VOICE_FRAME_SAMPLES);
            for _ in 0..VOICE_FRAME_SAMPLES {
                frame.push(self.pending_48k.pop_front().unwrap_or(0.0));
            }
            let rms_dbfs = VoiceActivityDetector::rms_dbfs(&frame);
            if self.vad.process_frame(&frame) {
                let opus_data = self.encoder.encode_frame(&frame)?;
                packets.push(CapturedVoicePacket {
                    opus_data,
                    rms_dbfs,
                });
            }
        }
        Ok(packets)
    }
}

#[allow(clippy::cast_precision_loss)]
fn downmix_frame(interleaved: &[f32], frame_idx: usize, channels: usize) -> f32 {
    let base = frame_idx * channels;
    let sum: f32 = interleaved[base..base + channels].iter().copied().sum();
    (sum / channels as f32).clamp(-1.0, 1.0)
}

/// Describes a discovered `cpal` audio capture or loopback device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceCaptureDeviceInfo {
    /// Human-readable device name reported by the OS audio host.
    pub name: String,
    /// True if the device name/type looks like a system audio loopback monitor.
    pub is_loopback: bool,
}

/// Active `cpal` capture handle streaming 20 ms Opus packets over a bounded `flume` channel.
pub struct VoiceCaptureSession {
    streams: Vec<Stream>,
    packet_rx: flume::Receiver<CapturedVoicePacket>,
}

impl std::fmt::Debug for VoiceCaptureSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceCaptureSession")
            .field("stream_count", &self.streams.len())
            .field("queued_packets", &self.packet_rx.len())
            .finish_non_exhaustive()
    }
}

impl VoiceCaptureSession {
    /// Enumerates available `cpal` input devices (including PulseAudio/PipeWire monitor sources).
    #[must_use]
    pub fn list_input_devices() -> Vec<VoiceCaptureDeviceInfo> {
        let host = cpal::default_host();
        let Ok(devices) = host.input_devices() else {
            return Vec::new();
        };
        devices
            .map(|dev| {
                let name = dev
                    .description()
                    .map_or_else(|_| String::from("input"), |d| d.name().to_owned());
                let lower = name.to_ascii_lowercase();
                let is_loopback = lower.contains("monitor")
                    || lower.contains("loopback")
                    || lower.contains("stereo mix");
                VoiceCaptureDeviceInfo { name, is_loopback }
            })
            .collect()
    }

    /// Starts live `cpal` capture according to `mode`, forwarding VAD-active Opus packets
    /// over a bounded `flume` channel.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::NoInputDevice`] if no audio device is present, or
    /// [`VoiceError::Capture`] / [`VoiceError::Opus`] if stream setup fails.
    pub fn start(
        mode: AudioInputMode,
        vad: VoiceActivityDetector,
        codec: VoiceCodecConfig,
        channel_capacity: usize,
    ) -> Result<Self, VoiceError> {
        let host = cpal::default_host();
        let (tx, rx) = flume::bounded(channel_capacity.max(8));

        let device = match mode {
            AudioInputMode::Microphone | AudioInputMode::Mixed => host
                .default_input_device()
                .ok_or(VoiceError::NoInputDevice)?,
            AudioInputMode::SystemAudio => find_loopback_device(&host)?,
        };

        let supported = device
            .default_input_config()
            .map_err(|e| VoiceError::Capture(e.to_string()))?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let pipeline = Arc::new(Mutex::new(SoftwareVoiceCapturePipeline::new(
            config.sample_rate,
            config.channels,
            vad,
            codec,
        )?));

        let err_fn = |err| {
            let _ = err;
        };

        let stream = match sample_format {
            SampleFormat::F32 => {
                let p = Arc::clone(&pipeline);
                device.build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        push_and_send(&p, &tx, data);
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::I16 => {
                let p = Arc::clone(&pipeline);
                device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let f32_buf: Vec<f32> =
                            data.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                        push_and_send(&p, &tx, &f32_buf);
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::U16 => {
                let p = Arc::clone(&pipeline);
                device.build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        let f32_buf: Vec<f32> = data
                            .iter()
                            .map(|&s| (f32::from(s) - 32_768.0) / 32_768.0)
                            .collect();
                        push_and_send(&p, &tx, &f32_buf);
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                return Err(VoiceError::Capture(format!(
                    "unsupported cpal sample format: {other:?}"
                )));
            }
        }
        .map_err(|e| VoiceError::Capture(e.to_string()))?;

        stream
            .play()
            .map_err(|e| VoiceError::Capture(e.to_string()))?;

        Ok(Self {
            streams: vec![stream],
            packet_rx: rx,
        })
    }

    /// Bounded receiver of encoded 20 ms Opus voice packets.
    #[must_use]
    pub const fn receiver(&self) -> &flume::Receiver<CapturedVoicePacket> {
        &self.packet_rx
    }
}

fn find_loopback_device(host: &cpal::Host) -> Result<cpal::Device, VoiceError> {
    if let Ok(devices) = host.input_devices() {
        for dev in devices {
            if let Ok(desc) = dev.description() {
                let lower = desc.name().to_ascii_lowercase();
                if lower.contains("monitor")
                    || lower.contains("loopback")
                    || lower.contains("stereo mix")
                {
                    return Ok(dev);
                }
            }
        }
    }
    host.default_input_device().ok_or(VoiceError::NoInputDevice)
}

fn push_and_send(
    pipeline: &Arc<Mutex<SoftwareVoiceCapturePipeline>>,
    sender: &flume::Sender<CapturedVoicePacket>,
    samples: &[f32],
) {
    if let Ok(mut guard) = pipeline.lock()
        && let Ok(packets) = guard.push_interleaved(samples)
    {
        for packet in packets {
            let _ = sender.try_send(packet);
        }
    }
}

/// Client-side voice receiver decoding remote Opus frames, enforcing per-player mute/gain
/// and brick-wall peak limiting before feeding spatial audio tracks.
#[derive(Debug)]
pub struct VoiceReceiverMixer {
    decoders: FxHashMap<u64, OpusVoiceDecoder>,
    mixes: FxHashMap<u64, VoiceParticipantMix>,
    peak_limit: f32,
}

impl Default for VoiceReceiverMixer {
    fn default() -> Self {
        Self::new(DEFAULT_VOICE_PEAK_LIMIT)
    }
}

impl VoiceReceiverMixer {
    /// Creates a receiver mixer with a brick-wall `peak_limit` (`<= 1.0`).
    #[must_use]
    pub fn new(peak_limit: f32) -> Self {
        Self {
            decoders: FxHashMap::default(),
            mixes: FxHashMap::default(),
            peak_limit: peak_limit.clamp(0.05, 1.0),
        }
    }

    /// Updates mute and receive-gain settings for `sender_id`.
    pub fn set_participant_mix(&mut self, sender_id: u64, mix: VoiceParticipantMix) {
        self.mixes.insert(sender_id, mix);
    }

    /// Returns the configured mix for `sender_id`.
    #[must_use]
    pub fn participant_mix(&self, sender_id: u64) -> VoiceParticipantMix {
        self.mixes.get(&sender_id).copied().unwrap_or_default()
    }

    /// Decodes an incoming [`VoiceFrame`] (or invokes PLC if `opus_data` is empty),
    /// applies per-player mute/gain + brick-wall peak limiting, and returns 48 kHz mono PCM.
    ///
    /// Returns `Ok(None)` when the sender is locally muted.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if the Opus payload exceeds 256 bytes or decoding fails.
    pub fn decode_for_playback(
        &mut self,
        frame: &VoiceFrame,
    ) -> Result<Option<Vec<f32>>, VoiceError> {
        let mix = self.participant_mix(frame.sender_id);
        if mix.muted {
            return Ok(None);
        }

        let decoder = match self.decoders.entry(frame.sender_id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(OpusVoiceDecoder::new()?)
            }
        };

        let mut pcm = decoder.decode_frame(&frame.opus_data)?;
        let gain = mix.receive_gain.max(0.0);
        if (gain - 1.0).abs() > 1e-4 {
            for sample in &mut pcm {
                *sample *= gain;
            }
        }
        limit_pcm_peaks(&mut pcm, self.peak_limit);
        Ok(Some(pcm))
    }

    /// Removes per-sender decoder state when a player disconnects or leaves acoustic range.
    pub fn remove_sender(&mut self, sender_id: u64) {
        self.decoders.remove(&sender_id);
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use cosmos_core::coord::WorldPos;
    use kira::backend::mock::{MockBackend, MockBackendSettings};
    use kira::{AudioManager, AudioManagerSettings};

    use crate::system::{AcousticMedium, AudioListenerState, UNDERWATER_LOW_PASS_HZ};

    use super::{
        MAX_OPUS_VOICE_FRAME_BYTES, OpusVoiceDecoder, OpusVoiceEncoder,
        SoftwareVoiceCapturePipeline, VOICE_FRAME_SAMPLES, VOICE_SAMPLE_RATE_HZ,
        VoiceActivityDetector, VoiceCodecConfig, VoiceFrame, VoiceListenerTarget,
        VoiceParticipantMix, VoicePipelineConfig, VoiceReceiverMixer, VoiceRouting,
        VoiceSenderState, limit_pcm_peaks, voice_stream_pair,
    };

    #[test]
    fn default_voice_pipeline_is_consistent() {
        let config = VoicePipelineConfig::default();
        assert_eq!(config.capture.sample_rate_hz, 48_000);
        assert_eq!(config.codec.bitrate_bps, 32_000);
        assert!(config.routing.max_distance_voxels > 0);
        assert!(config.routing.server_gain_limit > 0.0);
    }

    #[test]
    fn codec_complexity_stays_in_small_range() {
        let config = VoiceCodecConfig::default();
        assert!(config.complexity <= 10);
    }

    #[test]
    fn vacuum_blocks_voice_delivery() {
        let routing = VoiceRouting::default();
        let sender = VoiceSenderState {
            sender_id: 7,
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::Vacuum,
            emission_gain: 1.0,
        };
        let listener = VoiceListenerTarget::new(
            8,
            AudioListenerState {
                position: WorldPos { x: 1, y: 0, z: 0 },
                medium: AcousticMedium::default(),
            },
        );

        assert!(routing.delivery(sender, listener).is_none());
    }

    #[test]
    fn underwater_listener_applies_medium_filter() {
        let routing = VoiceRouting::default();
        let sender = VoiceSenderState {
            sender_id: 3,
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
            emission_gain: 1.0,
        };
        let listener = VoiceListenerTarget::new(
            4,
            AudioListenerState {
                position: WorldPos { x: 2, y: 0, z: 0 },
                medium: AcousticMedium::Underwater,
            },
        );

        let delivery = routing
            .delivery(sender, listener)
            .expect("underwater listener should still hear filtered voice");

        assert_eq!(
            delivery.medium_effect.low_pass_hz,
            Some(UNDERWATER_LOW_PASS_HZ)
        );
        assert!(delivery.gain < 1.0);
        assert!(delivery.delay_seconds > 0.0);
    }

    #[test]
    fn routing_cuts_off_distant_listeners() {
        let routing = VoiceRouting {
            max_distance_voxels: 4,
            ..VoiceRouting::default()
        };
        let sender = VoiceSenderState {
            sender_id: 10,
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
            emission_gain: 1.0,
        };
        let listeners = [
            VoiceListenerTarget::new(
                11,
                AudioListenerState {
                    position: WorldPos { x: 2, y: 0, z: 0 },
                    medium: AcousticMedium::default(),
                },
            ),
            VoiceListenerTarget::new(
                12,
                AudioListenerState {
                    position: WorldPos { x: 9, y: 0, z: 0 },
                    medium: AcousticMedium::default(),
                },
            ),
        ];

        let deliveries = routing.route(sender, listeners);

        assert_eq!(deliveries.len(), 1);
        assert_eq!(deliveries[0].listener_id, 11);
    }

    #[test]
    fn participant_mix_can_mute_and_limit_gain() {
        let routing = VoiceRouting {
            server_gain_limit: 0.25,
            ..VoiceRouting::default()
        };
        let sender = VoiceSenderState {
            sender_id: 99,
            position: WorldPos { x: 0, y: 0, z: 0 },
            medium: AcousticMedium::default(),
            emission_gain: 1.0,
        };
        let muted = VoiceListenerTarget {
            listener_id: 100,
            state: AudioListenerState {
                position: WorldPos { x: 1, y: 0, z: 0 },
                medium: AcousticMedium::default(),
            },
            mix: VoiceParticipantMix {
                receive_gain: 1.0,
                muted: true,
            },
        };
        let boosted = VoiceListenerTarget {
            listener_id: 101,
            state: AudioListenerState {
                position: WorldPos { x: 0, y: 0, z: 0 },
                medium: AcousticMedium::default(),
            },
            mix: VoiceParticipantMix {
                receive_gain: 4.0,
                muted: false,
            },
        };

        assert!(routing.delivery(sender, muted).is_none());
        let delivery = routing
            .delivery(sender, boosted)
            .expect("unmuted listener should receive the frame");
        assert_eq!(delivery.gain, 0.25);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn opus_20ms_round_trip_and_plc_work_within_256_byte_cap() {
        let mut encoder = OpusVoiceEncoder::new(VoiceCodecConfig::default()).expect("encoder");
        let mut decoder = OpusVoiceDecoder::new().expect("decoder");

        let mut input = vec![0.0_f32; VOICE_FRAME_SAMPLES];
        for (i, sample) in input.iter_mut().enumerate() {
            let t = i as f32 / VOICE_SAMPLE_RATE_HZ as f32;
            *sample = 0.4 * (TAU * 440.0 * t).sin();
        }

        let packet = encoder.encode_frame(&input).expect("encode 20ms frame");
        assert_ne!(packet, [] as [u8; 0]);
        assert!(packet.len() <= MAX_OPUS_VOICE_FRAME_BYTES);

        let pcm = decoder.decode_frame(&packet).expect("decode 20ms frame");
        assert_eq!(pcm.len(), VOICE_FRAME_SAMPLES);
        let energy: f32 = pcm.iter().map(|s| s * s).sum();
        assert!(energy > 0.1, "decoded signal should carry voice energy");

        // Packet loss concealment (empty slice) produces valid 20 ms frame.
        let concealed = decoder.decode_frame(&[]).expect("PLC frame");
        assert_eq!(concealed.len(), VOICE_FRAME_SAMPLES);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn vad_suppresses_silence_and_capture_resamples_to_opus() {
        let mut pipeline = SoftwareVoiceCapturePipeline::new(
            44_100,
            2,
            VoiceActivityDetector::new(-40.0, 2),
            VoiceCodecConfig::default(),
        )
        .expect("capture pipeline");

        let silence = vec![0.0_f32; 44_100 * 2 / 10]; // 100 ms stereo silence
        let silence_out = pipeline.push_interleaved(&silence).expect("push silence");
        assert!(silence_out.is_empty(), "VAD must suppress silence");

        // 100 ms stereo 44.1 kHz voice tone.
        let mut tone = Vec::with_capacity(4410 * 2);
        for i in 0..4410 {
            let t = i as f32 / 44_100.0;
            let v = 0.35 * (TAU * 300.0 * t).sin();
            tone.push(v);
            tone.push(v);
        }
        let speech_out = pipeline.push_interleaved(&tone).expect("push tone");
        assert!(speech_out.len() >= 3);
        assert!(
            speech_out
                .iter()
                .all(|p| p.opus_data.len() <= MAX_OPUS_VOICE_FRAME_BYTES)
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn receiver_mixer_enforces_mute_gain_peak_limiter_and_streams_to_kira() {
        let mut encoder = OpusVoiceEncoder::new(VoiceCodecConfig::default()).expect("encoder");
        let input: Vec<f32> = (0..VOICE_FRAME_SAMPLES)
            .map(|i| 0.8 * (TAU * 320.0 * (i as f32 / VOICE_SAMPLE_RATE_HZ as f32)).sin())
            .collect();
        let opus_data = encoder.encode_frame(&input).expect("encode");

        let frame = VoiceFrame {
            sender_id: 42,
            opus_data,
            source_pos: WorldPos { x: 4, y: 0, z: 0 },
        };

        let mut mixer = VoiceReceiverMixer::new(0.85);
        mixer.set_participant_mix(
            42,
            VoiceParticipantMix {
                receive_gain: 4.0,
                muted: false,
            },
        );
        let pcm = mixer
            .decode_for_playback(&frame)
            .expect("decode")
            .expect("unmuted");
        assert!(pcm.iter().all(|s| s.abs() <= 0.8501));

        let mut loud = vec![2.5_f32, -5.0, 1.0];
        limit_pcm_peaks(&mut loud, 0.9);
        assert!(loud.iter().all(|s| s.abs() <= 0.9001));

        mixer.set_participant_mix(
            42,
            VoiceParticipantMix {
                receive_gain: 1.0,
                muted: true,
            },
        );
        assert!(mixer.decode_for_playback(&frame).expect("decode").is_none());

        let (sink, stream_data) = voice_stream_pair(200);
        sink.push_pcm(&pcm);
        assert_eq!(sink.buffered_samples(), VOICE_FRAME_SAMPLES);

        let mut manager = AudioManager::<MockBackend>::new(AudioManagerSettings {
            backend_settings: MockBackendSettings {
                sample_rate: VOICE_SAMPLE_RATE_HZ,
            },
            ..Default::default()
        })
        .expect("mock audio manager");
        let handle = manager.play(stream_data).expect("play voice stream");
        handle.set_playback_rate(1.05);
        handle.close();
    }
}
