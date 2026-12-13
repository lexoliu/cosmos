//! Deterministic 48 kHz studio-grade polyphonic synthesizer and master effects bus.
//!
//! Renders [`Score`] compositions (loaded from `assets/audio/scores/*.toml` or decoded from
//! Standard MIDI Files) into seamless wrap-around stereo PCM frames with zero clicks,
//! zero NaNs, and warm peak-limited dynamics (`peak <= 0.92`).

#![allow(clippy::suboptimal_flops)]

use std::f32::consts::PI;
use std::sync::LazyLock;

use kira::Frame;

use crate::bank::SYNTH_SAMPLE_RATE_HZ;
use crate::midi::{InstrumentPatch, Score, ScoreMixConfig, ScoreTrack, midi_note_to_hz};

/// Maximum peak magnitude permitted on the master stereo output (`<= 0.92`).
pub const MASTER_PEAK_CEILING: f32 = 0.90;

/// Control-rate block size in samples (64 samples = 1.33 ms at 48 kHz).
const BLOCK_SIZE: usize = 64;

/// Size of the deterministic sine wavetable (power of two).
const SINE_TABLE_LEN: usize = 4096;

/// Guard-padded 4096-entry sine lookup table for deterministic, fast synthesis.
static SINE_TABLE: LazyLock<Box<[f32; SINE_TABLE_LEN + 1]>> = LazyLock::new(|| {
    let mut table = Box::new([0.0_f32; SINE_TABLE_LEN + 1]);
    for (i, slot) in table.iter_mut().enumerate().take(SINE_TABLE_LEN) {
        #[allow(clippy::cast_precision_loss)]
        let angle = (i as f32 / SINE_TABLE_LEN as f32) * std::f32::consts::TAU;
        *slot = angle.sin();
    }
    table[SINE_TABLE_LEN] = table[0];
    table
});

/// Fast deterministic sine lookup for normalized phase `p` (any finite value; wrapped to `0..1`).
#[inline]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn fast_sin(phase_01: f32) -> f32 {
    let table = &*SINE_TABLE;
    let wrapped = phase_01 - phase_01.floor();
    let idx_f = wrapped * SINE_TABLE_LEN as f32;
    let idx = (idx_f as usize) & (SINE_TABLE_LEN - 1);
    let frac = idx_f - idx as f32;
    let a = table[idx];
    let b = table[idx + 1];
    frac.mul_add(b - a, a)
}

/// `PolyBLEP` residual for anti-aliased bandlimited sawtooth synthesis.
#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let x = t / dt;
        (x + x) - (x * x) - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        (x * x) + (x + x) + 1.0
    } else {
        0.0
    }
}

/// Anti-aliased `PolyBLEP` sawtooth wave in `-1.0..=1.0`.
#[inline]
fn poly_saw(phase_01: f32, dt: f32) -> f32 {
    let raw = phase_01.mul_add(2.0, -1.0);
    raw - poly_blep(phase_01, dt)
}

/// Clean triangle wave in `-1.0..=1.0` from normalized phase `0..1`.
#[inline]
fn triangle_wave(phase_01: f32) -> f32 {
    let wrapped = phase_01 - phase_01.floor();
    4.0_f32.mul_add((wrapped - 0.5).abs(), -1.0)
}

/// Deterministic `SplitMix64` PRNG for voice humanization, stereo spread, and drum noise.
#[derive(Debug, Clone)]
struct SynthRng {
    state: u64,
}

impl SynthRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform float in `-1.0..=1.0`.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn next_bipolar(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)).mul_add(2.0, -1.0)
    }
}

/// Cytomic / trapezoidal Topology-Preserving Transform (TPT) 12 dB/oct state-variable filter.
#[derive(Debug, Clone, Copy, Default)]
struct TptSvf {
    ic1eq: f32,
    ic2eq: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
}

impl TptSvf {
    fn set_params(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let fc = cutoff_hz.clamp(28.0, sample_rate * 0.44);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q.clamp(0.5, 10.0);
        self.k = k;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }

    #[inline]
    fn process_lowpass(&mut self, v0: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1.mul_add(self.ic1eq, self.a2 * v3);
        let v2 = self.ic2eq + self.a2.mul_add(self.ic1eq, self.a3 * v3);
        self.ic1eq = 2.0_f32.mul_add(v1, -self.ic1eq);
        self.ic2eq = 2.0_f32.mul_add(v2, -self.ic2eq);
        v2
    }

    #[inline]
    fn process_bandpass(&mut self, v0: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1.mul_add(self.ic1eq, self.a2 * v3);
        let v2 = self.ic2eq + self.a2.mul_add(self.ic1eq, self.a3 * v3);
        self.ic1eq = 2.0_f32.mul_add(v1, -self.ic1eq);
        self.ic2eq = 2.0_f32.mul_add(v2, -self.ic2eq);
        v1
    }

    #[inline]
    fn process_highpass(&mut self, v0: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1.mul_add(self.ic1eq, self.a2 * v3);
        let v2 = self.ic2eq + self.a2.mul_add(self.ic1eq, self.a3 * v3);
        self.ic1eq = 2.0_f32.mul_add(v1, -self.ic1eq);
        self.ic2eq = 2.0_f32.mul_add(v2, -self.ic2eq);
        v0 - self.k * v1 - v2
    }
}

/// Configuration for [`render_score`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Output sample rate in Hz (default `48_000`).
    pub sample_rate: u32,
    /// Extra tail duration (seconds) rendered past the loop boundary and wrapped smoothly
    /// onto the start of the loop so reverb, delay, and sustained notes have zero seam clicks.
    pub wrap_tail_seconds: f32,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            sample_rate: SYNTH_SAMPLE_RATE_HZ,
            wrap_tail_seconds: 5.5,
        }
    }
}

/// Rendered stereo PCM stem with loudness and seamless-loop diagnostic telemetry.
#[derive(Debug, Clone)]
pub struct RenderedStem {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Seamless looping stereo frames (`left`, `right` in `-1.0..=1.0`).
    pub frames: Vec<Frame>,
    /// Measured absolute peak across all samples.
    pub peak: f32,
    /// Measured RMS loudness across all samples.
    pub rms: f32,
    /// Maximum inter-channel jump across the loop seam (`frame[0] - frame[N-1]`).
    pub seam_delta: f32,
}

#[derive(Debug, Clone, Copy)]
struct ScheduledNote {
    start_frame: usize,
    duration_frames: usize,
    track_idx: usize,
    pitch: u8,
    velocity: f32,
    seed: u64,
}

#[derive(Debug, Clone, Copy)]
enum DrumKind {
    Kick,
    Rim,
    Snare,
    Clap,
    Taiko,
    TomMid,
    TomHigh,
    HatClosed,
    HatOpen,
    Crash,
    Ride,
    Shaker,
}

impl DrumKind {
    const fn from_midi_pitch(pitch: u8) -> Self {
        match pitch {
            35 | 36 => Self::Kick,
            37 => Self::Rim,
            38 | 40 => Self::Snare,
            39 => Self::Clap,
            41 | 43 => Self::Taiko,
            42 | 44 => Self::HatClosed,
            45 | 47 => Self::TomMid,
            46 => Self::HatOpen,
            48 | 50 => Self::TomHigh,
            49 | 55 | 57 => Self::Crash,
            51 | 53 | 59 => Self::Ride,
            _ => Self::Shaker,
        }
    }
}

enum VoiceState {
    FeltPiano {
        p1: f32,
        p2: f32,
        p3: f32,
        p4: f32,
        hammer_lp: f32,
        svf: TptSvf,
        rng: SynthRng,
    },
    ElectricPiano {
        p_car: f32,
        p_mod: f32,
        p_trem: f32,
        svf: TptSvf,
    },
    AnalogPad {
        phases: [f32; 4],
        lfo_phase: f32,
        svf_l: TptSvf,
        svf_r: TptSvf,
    },
    CrystallineBell {
        p_car_l: f32,
        p_car_r: f32,
        p_mod: f32,
        p_shimmer: f32,
        hp: TptSvf,
    },
    Celesta {
        p_car: f32,
        p_oct: f32,
        p_mod: f32,
        svf: TptSvf,
    },
    PluckedHarp {
        delay_buf: Vec<f32>,
        write_idx: usize,
        delay_len_f: f32,
        lp_state: f32,
        damping: f32,
    },
    DeepSubBass {
        p1: f32,
        p2: f32,
        svf: TptSvf,
    },
    SynthBass {
        p_saw1: f32,
        p_saw2: f32,
        p_sub: f32,
        svf: TptSvf,
    },
    CinematicBrass {
        phases: [f32; 3],
        p_vib: f32,
        svf_l: TptSvf,
        svf_r: TptSvf,
    },
    Percussion {
        kind: DrumKind,
        phase: f32,
        p2: f32,
        p3: f32,
        svf: TptSvf,
        rng: SynthRng,
    },
}

struct ActiveVoice {
    track_idx: usize,
    freq_hz: f32,
    velocity: f32,
    age_frames: usize,
    hold_frames: usize,
    release_frames: usize,
    pan_l: f32,
    pan_r: f32,
    state: VoiceState,
}

impl ActiveVoice {
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn spawn(note: ScheduledNote, track: &ScoreTrack, sr: f32) -> Self {
        let freq_hz = midi_note_to_hz(note.pitch);
        let mut rng = SynthRng::new(note.seed);

        // Natural subtle stereo positioning: keyboard instruments gently spread across pitch.
        let pitch_pan = match track.instrument {
            InstrumentPatch::FeltPiano
            | InstrumentPatch::ElectricPiano
            | InstrumentPatch::Celesta
            | InstrumentPatch::PluckedHarp => {
                ((f32::from(note.pitch) - 64.0) / 48.0).clamp(-0.35, 0.35)
            }
            InstrumentPatch::CrystallineBell => rng.next_bipolar() * 0.28,
            _ => 0.0,
        };
        let eff_pan = (track.pan + pitch_pan).clamp(-1.0, 1.0);
        let pan_angle = (eff_pan + 1.0) * 0.25 * PI;
        let pan_l = pan_angle.cos();
        let pan_r = pan_angle.sin();

        let (release_s, state) = match track.instrument {
            InstrumentPatch::FeltPiano => {
                let mut svf = TptSvf::default();
                svf.set_params(1800.0, 0.72, sr);
                (
                    0.55,
                    VoiceState::FeltPiano {
                        p1: rng.next_bipolar().abs() * 0.15,
                        p2: rng.next_bipolar().abs() * 0.3,
                        p3: rng.next_bipolar().abs() * 0.5,
                        p4: rng.next_bipolar().abs() * 0.5,
                        hammer_lp: 0.0,
                        svf,
                        rng,
                    },
                )
            }
            InstrumentPatch::ElectricPiano => {
                let mut svf = TptSvf::default();
                svf.set_params(2600.0, 0.75, sr);
                (
                    0.65,
                    VoiceState::ElectricPiano {
                        p_car: 0.0,
                        p_mod: 0.0,
                        p_trem: rng.next_bipolar().abs(),
                        svf,
                    },
                )
            }
            InstrumentPatch::AnalogPad => {
                let mut svf_l = TptSvf::default();
                let mut svf_r = TptSvf::default();
                svf_l.set_params(950.0, 1.15, sr);
                svf_r.set_params(950.0, 1.15, sr);
                (
                    2.1,
                    VoiceState::AnalogPad {
                        phases: [
                            rng.next_bipolar().abs(),
                            rng.next_bipolar().abs(),
                            rng.next_bipolar().abs(),
                            rng.next_bipolar().abs(),
                        ],
                        lfo_phase: rng.next_bipolar().abs(),
                        svf_l,
                        svf_r,
                    },
                )
            }
            InstrumentPatch::CrystallineBell => {
                let mut hp = TptSvf::default();
                hp.set_params(220.0, 0.7, sr);
                (
                    3.0,
                    VoiceState::CrystallineBell {
                        p_car_l: 0.0,
                        p_car_r: 0.02,
                        p_mod: 0.0,
                        p_shimmer: 0.0,
                        hp,
                    },
                )
            }
            InstrumentPatch::Celesta => {
                let mut svf = TptSvf::default();
                svf.set_params(5200.0, 0.7, sr);
                (
                    1.6,
                    VoiceState::Celesta {
                        p_car: 0.0,
                        p_oct: 0.0,
                        p_mod: 0.0,
                        svf,
                    },
                )
            }
            InstrumentPatch::PluckedHarp => {
                let delay_len_f = (sr / freq_hz.max(40.0)).clamp(16.0, sr / 30.0);
                let buf_len = (delay_len_f.ceil() as usize) + 4;
                let mut delay_buf = vec![0.0_f32; buf_len];
                // Warm finger-plucked excitation: smoothed noise + half-sine pluck impulse.
                let mut prev = 0.0_f32;
                let excite_len = (delay_len_f as usize).min(buf_len);
                let bright = 0.25 + 0.55 * note.velocity;
                for (i, slot) in delay_buf.iter_mut().enumerate().take(excite_len) {
                    let frac = i as f32 / excite_len.max(1) as f32;
                    let noise = rng.next_bipolar();
                    let smoothed = bright.mul_add(noise - prev, prev);
                    prev = smoothed;
                    let pluck_body = (PI * frac).sin() * 0.45;
                    *slot = (smoothed * 0.65 + pluck_body) * 0.85;
                }
                // Remove DC from excitation burst so string stays centered.
                let mean: f32 =
                    delay_buf.iter().take(excite_len).sum::<f32>() / excite_len.max(1) as f32;
                for slot in delay_buf.iter_mut().take(excite_len) {
                    *slot -= mean;
                }
                (
                    1.4,
                    VoiceState::PluckedHarp {
                        delay_buf,
                        write_idx: 0,
                        delay_len_f,
                        lp_state: 0.0,
                        damping: (0.9945 + 0.003 * (1.0 - (freq_hz / 2000.0).min(1.0))).min(0.9982),
                    },
                )
            }
            InstrumentPatch::DeepSubBass => {
                let mut svf = TptSvf::default();
                svf.set_params(240.0, 0.72, sr);
                (
                    0.35,
                    VoiceState::DeepSubBass {
                        p1: 0.0,
                        p2: 0.0,
                        svf,
                    },
                )
            }
            InstrumentPatch::SynthBass => {
                let mut svf = TptSvf::default();
                svf.set_params(800.0, 1.8, sr);
                (
                    0.22,
                    VoiceState::SynthBass {
                        p_saw1: 0.0,
                        p_saw2: 0.17,
                        p_sub: 0.0,
                        svf,
                    },
                )
            }
            InstrumentPatch::CinematicBrass => {
                let mut svf_l = TptSvf::default();
                let mut svf_r = TptSvf::default();
                svf_l.set_params(1100.0, 1.05, sr);
                svf_r.set_params(1100.0, 1.05, sr);
                (
                    0.95,
                    VoiceState::CinematicBrass {
                        phases: [
                            rng.next_bipolar().abs(),
                            rng.next_bipolar().abs(),
                            rng.next_bipolar().abs(),
                        ],
                        p_vib: 0.0,
                        svf_l,
                        svf_r,
                    },
                )
            }
            InstrumentPatch::Percussion => {
                let kind = DrumKind::from_midi_pitch(note.pitch);
                let mut svf = TptSvf::default();
                match kind {
                    DrumKind::Snare => svf.set_params(2400.0, 1.1, sr),
                    DrumKind::Clap => svf.set_params(1700.0, 1.4, sr),
                    DrumKind::HatClosed | DrumKind::HatOpen => svf.set_params(7600.0, 0.9, sr),
                    DrumKind::Crash => svf.set_params(4800.0, 0.7, sr),
                    DrumKind::Ride => svf.set_params(5600.0, 1.2, sr),
                    DrumKind::Shaker => svf.set_params(6400.0, 1.6, sr),
                    DrumKind::Rim => svf.set_params(1600.0, 2.2, sr),
                    DrumKind::Kick | DrumKind::Taiko | DrumKind::TomMid | DrumKind::TomHigh => {
                        svf.set_params(420.0, 0.8, sr);
                    }
                }
                let drum_dur = match kind {
                    DrumKind::Crash => 1.7,
                    DrumKind::Taiko => 0.65,
                    DrumKind::Ride => 0.55,
                    DrumKind::TomMid | DrumKind::TomHigh => 0.42,
                    DrumKind::Kick => 0.34,
                    DrumKind::HatOpen => 0.32,
                    DrumKind::Snare => 0.24,
                    DrumKind::Clap => 0.20,
                    DrumKind::Shaker => 0.12,
                    DrumKind::HatClosed => 0.09,
                    DrumKind::Rim => 0.07,
                };
                (
                    drum_dur,
                    VoiceState::Percussion {
                        kind,
                        phase: 0.0,
                        p2: 0.0,
                        p3: 0.0,
                        svf,
                        rng,
                    },
                )
            }
        };

        let release_frames = ((release_s * sr) as usize).max(64);
        let hold_frames = if matches!(track.instrument, InstrumentPatch::Percussion) {
            0
        } else {
            note.duration_frames
        };

        Self {
            track_idx: note.track_idx,
            freq_hz,
            velocity: note.velocity,
            age_frames: 0,
            hold_frames,
            release_frames,
            pan_l,
            pan_r,
            state,
        }
    }

    const fn is_finished(&self) -> bool {
        self.age_frames >= self.hold_frames + self.release_frames
    }

    /// Renders `count` stereo samples into `out_l`/`out_r`, accumulating at `gain`.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn render_block(
        &mut self,
        count: usize,
        sr: f32,
        expr: f32,
        swell: f32,
        track_gain: f32,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let inv_sr = 1.0 / sr;
        let vel = self.velocity;
        let vel_curve = vel * (0.45 + 0.55 * vel);
        let base_gain = track_gain * expr * vel_curve;
        let t_block_s = self.age_frames as f32 * inv_sr;

        // Update block-rate filter parameters once per 64-sample block for speed & smoothness.
        match &mut self.state {
            VoiceState::FeltPiano { svf, .. } => {
                let brightness = (0.35 + 0.65 * vel) * (0.55 + 0.65 * swell);
                let decay_bright = (-t_block_s * 1.15).exp();
                let cutoff =
                    (520.0 + self.freq_hz * 1.4) + brightness * (1400.0 + 2400.0 * decay_bright);
                svf.set_params(cutoff.min(6200.0), 0.72, sr);
            }
            VoiceState::ElectricPiano { svf, .. } => {
                let cutoff = 1200.0 + 2600.0 * vel * (0.6 + 0.5 * swell);
                svf.set_params(cutoff.min(5400.0), 0.75, sr);
            }
            VoiceState::AnalogPad {
                lfo_phase,
                svf_l,
                svf_r,
                ..
            } => {
                let lfo = fast_sin(*lfo_phase);
                let base_fc = 340.0 + 1950.0 * swell * (0.55 + 0.45 * vel);
                let fc_l = (base_fc * (1.0 + 0.16 * lfo)).clamp(220.0, 3800.0);
                let fc_r = (base_fc * (1.0 - 0.16 * lfo)).clamp(220.0, 3800.0);
                svf_l.set_params(fc_l, 1.08, sr);
                svf_r.set_params(fc_r, 1.08, sr);
                *lfo_phase = (*lfo_phase + 0.17 * count as f32 * inv_sr).fract();
            }
            VoiceState::DeepSubBass { svf, .. } => {
                let fc = (150.0 + 220.0 * swell).clamp(110.0, 420.0);
                svf.set_params(fc, 0.75, sr);
            }
            VoiceState::SynthBass { svf, .. } => {
                let env_mod = (-t_block_s * 9.5).exp();
                let fc = (220.0 + 520.0 * swell + 2200.0 * vel * env_mod).clamp(140.0, 4200.0);
                svf.set_params(fc, 1.65, sr);
            }
            VoiceState::CinematicBrass { svf_l, svf_r, .. } => {
                // Warm French-horn / cinema brass filter bloom (stays rich and non-buzzy on high notes).
                let bloom = 1.0 - (-t_block_s * 4.2).exp();
                let pitch_rolloff = (520.0 / self.freq_hz.max(180.0)).clamp(0.55, 1.15);
                let fc = (340.0
                    + (1250.0 * bloom + 320.0)
                        * pitch_rolloff
                        * (0.45 + 0.55 * vel)
                        * (0.55 + 0.60 * swell))
                    .clamp(280.0, 2350.0);
                svf_l.set_params(fc, 1.12, sr);
                svf_r.set_params(fc * 1.025, 1.12, sr);
            }
            _ => {}
        }

        let hold = self.hold_frames;
        let rel = self.release_frames.max(1) as f32;
        let freq = self.freq_hz;
        let dt = freq * inv_sr;
        let pan_l = self.pan_l;
        let pan_r = self.pan_r;

        for i in 0..count {
            let age = self.age_frames;
            if age >= hold + self.release_frames {
                break;
            }
            let t = age as f32 * inv_sr;
            let rel_env = if age < hold {
                1.0
            } else {
                let r_frac = (age - hold) as f32 / rel;
                let one_minus = (1.0 - r_frac).clamp(0.0, 1.0);
                one_minus * one_minus
            };

            let (sl, sr_sample) = match &mut self.state {
                VoiceState::FeltPiano {
                    p1,
                    p2,
                    p3,
                    p4,
                    hammer_lp,
                    svf,
                    rng,
                } => {
                    let atk = (t / 0.008).min(1.0);
                    let natural_decay = 0.42 * (-t * 1.55).exp() + 0.58 * (-t * 0.42).exp();
                    let env = atk * natural_decay * rel_env;

                    let h1 = fast_sin(*p1);
                    let h2 = fast_sin(*p2) * (0.34 * (-t * 0.9).exp());
                    let h3 = fast_sin(*p3) * (0.14 * (-t * 1.8).exp() * vel);
                    let h4 = fast_sin(*p4) * (0.05 * (-t * 3.0).exp() * vel);

                    // Soft felt hammer knock (very brief warm lowpass noise burst).
                    let hammer = if t < 0.018 {
                        let n = rng.next_bipolar();
                        *hammer_lp = 0.22_f32.mul_add(n - *hammer_lp, *hammer_lp);
                        *hammer_lp * (-t * 210.0).exp() * 0.22 * vel
                    } else {
                        0.0
                    };

                    // Subtle acoustic string stretch tuning on upper partials.
                    *p1 = (*p1 + dt).fract();
                    *p2 = (*p2 + dt * 2.0005).fract();
                    *p3 = (*p3 + dt * 3.0014).fract();
                    *p4 = (*p4 + dt * 4.0028).fract();

                    let raw = (h1 + h2 + h3 + h4) * 0.62 + hammer;
                    let sig = svf.process_lowpass(raw) * env * base_gain * 0.68;
                    (sig * pan_l, sig * pan_r)
                }
                VoiceState::ElectricPiano {
                    p_car,
                    p_mod,
                    p_trem,
                    svf,
                } => {
                    let atk = (t / 0.006).min(1.0);
                    let body_decay = 0.35 * (-t * 1.2).exp() + 0.65 * (-t * 0.38).exp();
                    let env = atk * body_decay * rel_env;

                    let tine_index = 0.48 * vel * (-t * 7.5).exp();
                    let mod_sig = fast_sin(*p_mod) * tine_index;
                    let car = fast_sin(*p_car + mod_sig * 0.16);
                    let warm2 = fast_sin(*p_car * 2.0) * 0.16 * (-t * 1.4).exp();

                    *p_car = (*p_car + dt).fract();
                    *p_mod = (*p_mod + dt * 7.0).fract();
                    *p_trem = (*p_trem + 3.4 * inv_sr).fract();

                    let sig = svf.process_lowpass((car + warm2) * 0.72) * env * base_gain * 0.60;
                    let trem = fast_sin(*p_trem) * 0.12;
                    (sig * pan_l * (1.0 + trem), sig * pan_r * (1.0 - trem))
                }
                VoiceState::AnalogPad {
                    phases,
                    svf_l,
                    svf_r,
                    ..
                } => {
                    // Slow silky pad attack and release.
                    let atk = (t / 0.65).min(1.0);
                    let smooth_atk = atk * atk * (3.0 - 2.0 * atk);
                    let env = smooth_atk * rel_env;

                    let dts = [dt * 0.9948, dt * 0.9982, dt * 1.0018, dt * 1.0052];
                    let s0 = poly_saw(phases[0], dts[0]);
                    let s1 = triangle_wave(phases[1]);
                    let s2 = triangle_wave(phases[2]);
                    let s3 = poly_saw(phases[3], dts[3]);
                    for k in 0..4 {
                        phases[k] = (phases[k] + dts[k]).fract();
                    }

                    let raw_l = s0 * 0.34 + s1 * 0.36 + s2 * 0.18 + s3 * 0.12;
                    let raw_r = s3 * 0.34 + s2 * 0.36 + s1 * 0.18 + s0 * 0.12;
                    let scale = env * base_gain * 0.36;
                    let fl = svf_l.process_lowpass(raw_l) * scale;
                    let fr = svf_r.process_lowpass(raw_r) * scale;
                    // Blend track pan gently while preserving wide stereo chorus.
                    let l = fl * (0.75 + 0.25 * pan_l) + fr * (0.12 * pan_l);
                    let r = fr * (0.75 + 0.25 * pan_r) + fl * (0.12 * pan_r);
                    (l, r)
                }
                VoiceState::CrystallineBell {
                    p_car_l,
                    p_car_r,
                    p_mod,
                    p_shimmer,
                    hp,
                } => {
                    let atk = (t / 0.004).min(1.0);
                    let decay = (-t * 0.85).exp();
                    let env = atk * decay * (0.35 + 0.65 * rel_env);

                    let mod_idx = 1.15 * vel * (-t * 2.6).exp();
                    let mod_val = fast_sin(*p_mod) * mod_idx * 0.16;
                    let shimmer = fast_sin(*p_shimmer) * 0.22 * (-t * 1.5).exp();
                    let bell_l = fast_sin(*p_car_l + mod_val) + shimmer;
                    let bell_r = fast_sin(*p_car_r - mod_val * 0.92) + shimmer * 0.9;

                    *p_car_l = (*p_car_l + dt * 0.9991).fract();
                    *p_car_r = (*p_car_r + dt * 1.0009).fract();
                    *p_mod = (*p_mod + dt * 2.756).fract();
                    *p_shimmer = (*p_shimmer + dt * 2.001).fract();

                    let mono_hp = hp.process_highpass(f32::midpoint(bell_l, bell_r));
                    let side = (bell_l - bell_r) * 0.35;
                    let scale = env * base_gain * 0.42;
                    (
                        (mono_hp + side) * scale * pan_l,
                        (mono_hp - side) * scale * pan_r,
                    )
                }
                VoiceState::Celesta {
                    p_car,
                    p_oct,
                    p_mod,
                    svf,
                } => {
                    let atk = (t / 0.003).min(1.0);
                    let decay = 0.45 * (-t * 2.1).exp() + 0.55 * (-t * 0.95).exp();
                    let env = atk * decay * (0.3 + 0.7 * rel_env);

                    let mallet = fast_sin(*p_mod) * 0.65 * vel * (-t * 22.0).exp();
                    let tone = fast_sin(*p_car + mallet * 0.14)
                        + fast_sin(*p_oct) * 0.22 * (-t * 3.2).exp();

                    *p_car = (*p_car + dt).fract();
                    *p_oct = (*p_oct + dt * 2.0).fract();
                    *p_mod = (*p_mod + dt * 4.0).fract();

                    let sig = svf.process_lowpass(tone * 0.7) * env * base_gain * 0.48;
                    (sig * pan_l, sig * pan_r)
                }
                VoiceState::PluckedHarp {
                    delay_buf,
                    write_idx,
                    delay_len_f,
                    lp_state,
                    damping,
                } => {
                    let len = delay_buf.len();
                    let read_f = (*write_idx as f32 + len as f32) - *delay_len_f;
                    let r0 = (read_f.floor() as usize) % len;
                    let r1 = (r0 + 1) % len;
                    let frac = read_f - read_f.floor();
                    let delayed = frac.mul_add(delay_buf[r1] - delay_buf[r0], delay_buf[r0]);

                    // One-pole lowpass inside the Karplus-Strong string loop.
                    let lp_coeff = 0.42 + 0.24 * swell;
                    *lp_state = lp_coeff.mul_add(delayed - *lp_state, *lp_state);
                    let damp = if age < hold {
                        *damping
                    } else {
                        *damping * 0.992
                    };
                    delay_buf[*write_idx] = *lp_state * damp;
                    *write_idx = (*write_idx + 1) % len;

                    let atk = (t / 0.0025).min(1.0);
                    let sig = delayed * atk * rel_env * base_gain * 0.78;
                    (sig * pan_l, sig * pan_r)
                }
                VoiceState::DeepSubBass { p1, p2, svf } => {
                    let atk = (t / 0.028).min(1.0);
                    let env = atk * rel_env;
                    let sub = fast_sin(*p1) * 0.82 + triangle_wave(*p2) * 0.20;
                    *p1 = (*p1 + dt).fract();
                    *p2 = (*p2 + dt * 2.0).fract();
                    let sig = svf.process_lowpass(sub) * env * base_gain * 0.62;
                    (sig * pan_l, sig * pan_r)
                }
                VoiceState::SynthBass {
                    p_saw1,
                    p_saw2,
                    p_sub,
                    svf,
                } => {
                    let atk = (t / 0.005).min(1.0);
                    let punch = 0.45 * (-t * 5.0).exp() + 0.55;
                    let env = atk * punch * rel_env;
                    let dt1 = dt * 0.997;
                    let dt2 = dt * 1.003;
                    let raw = poly_saw(*p_saw1, dt1) * 0.42
                        + poly_saw(*p_saw2, dt2) * 0.42
                        + fast_sin(*p_sub) * 0.48;
                    *p_saw1 = (*p_saw1 + dt1).fract();
                    *p_saw2 = (*p_saw2 + dt2).fract();
                    *p_sub = (*p_sub + dt * 0.5).fract();
                    let filtered = svf.process_lowpass(raw);
                    let driven = (filtered * 1.35).tanh();
                    let sig = driven * env * base_gain * 0.52;
                    (sig * pan_l, sig * pan_r)
                }
                VoiceState::CinematicBrass {
                    phases,
                    p_vib,
                    svf_l,
                    svf_r,
                } => {
                    let atk = (t / 0.17).min(1.0);
                    let smooth_atk = atk * atk * (3.0 - 2.0 * atk);
                    let env = smooth_atk * rel_env;

                    let vib_depth = ((t - 0.28).clamp(0.0, 0.55) / 0.55) * 0.004;
                    let vib = 1.0 + fast_sin(*p_vib) * vib_depth;
                    *p_vib = (*p_vib + 4.6 * inv_sr).fract();

                    let d0 = dt * 0.9968 * vib;
                    let d1 = dt * vib;
                    let d2 = dt * 1.0032 * vib;
                    let s0 = poly_saw(phases[0], d0);
                    let s1 = poly_saw(phases[1], d1);
                    let s2 = poly_saw(phases[2], d2);
                    // Warm French-horn fundamental + gentle octave warmth stabilizes upper register.
                    let horn_body = fast_sin(phases[1]) * 0.44 + triangle_wave(phases[0]) * 0.16;
                    phases[0] = (phases[0] + d0).fract();
                    phases[1] = (phases[1] + d1).fract();
                    phases[2] = (phases[2] + d2).fract();

                    let raw_l = horn_body + s0 * 0.30 + s1 * 0.22 + s2 * 0.12;
                    let raw_r = horn_body + s2 * 0.30 + s1 * 0.22 + s0 * 0.12;
                    let scale = env * base_gain * 0.44;
                    let fl = svf_l.process_lowpass(raw_l) * scale;
                    let fr = svf_r.process_lowpass(raw_r) * scale;
                    (fl * (0.72 + 0.28 * pan_l), fr * (0.72 + 0.28 * pan_r))
                }
                VoiceState::Percussion {
                    kind,
                    phase,
                    p2,
                    p3,
                    svf,
                    rng,
                } => {
                    // Micro 1.5 ms de-click attack keeps full punch while eliminating sample-0 seam steps.
                    let declick = (t / 0.0015).min(1.0);
                    let sig = render_drum_sample(*kind, t, inv_sr, vel, phase, p2, p3, svf, rng)
                        * declick
                        * base_gain
                        * 0.84;
                    (sig * pan_l, sig * pan_r)
                }
            };

            out_l[i] += sl;
            out_r[i] += sr_sample;
            self.age_frames += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn render_drum_sample(
    kind: DrumKind,
    t: f32,
    inv_sr: f32,
    vel: f32,
    phase: &mut f32,
    p2: &mut f32,
    p3: &mut f32,
    svf: &mut TptSvf,
    rng: &mut SynthRng,
) -> f32 {
    match kind {
        DrumKind::Kick => {
            let pitch_hz = 48.0 + 128.0 * (-t * 38.0).exp();
            *phase = (*phase + pitch_hz * inv_sr).fract();
            let body = fast_sin(*phase) * (-t * 10.5).exp();
            let click = rng.next_bipolar() * (-t * 260.0).exp() * 0.24 * vel;
            ((body * 1.45 + click).tanh()) * 1.02
        }
        DrumKind::Taiko => {
            let pitch_hz = 54.0 + 58.0 * (-t * 16.0).exp();
            *phase = (*phase + pitch_hz * inv_sr).fract();
            *p2 = (*p2 + pitch_hz * 1.52 * inv_sr).fract();
            let membrane = (fast_sin(*phase) + fast_sin(*p2) * 0.25) * (-t * 4.8).exp();
            let thump = svf.process_lowpass(rng.next_bipolar()) * (-t * 24.0).exp() * 0.45;
            (membrane * 0.9 + thump).tanh() * 0.92
        }
        DrumKind::TomMid => {
            let pitch_hz = 88.0 + 56.0 * (-t * 20.0).exp();
            *phase = (*phase + pitch_hz * inv_sr).fract();
            fast_sin(*phase) * (-t * 8.5).exp() * 0.85
        }
        DrumKind::TomHigh => {
            let pitch_hz = 128.0 + 68.0 * (-t * 22.0).exp();
            *phase = (*phase + pitch_hz * inv_sr).fract();
            fast_sin(*phase) * (-t * 10.0).exp() * 0.80
        }
        DrumKind::Snare => {
            let pitch_hz = 138.0 + 62.0 * (-t * 38.0).exp();
            *phase = (*phase + pitch_hz * inv_sr).fract();
            let shell = fast_sin(*phase) * (-t * 19.0).exp() * 0.55;
            let wires = svf.process_bandpass(rng.next_bipolar()) * (-t * 15.0).exp() * 0.85;
            (shell + wires).tanh() * 0.82
        }
        DrumKind::Rim => {
            *phase = (*phase + 820.0 * inv_sr).fract();
            *p2 = (*p2 + 1490.0 * inv_sr).fract();
            let wood = (fast_sin(*phase) + fast_sin(*p2) * 0.45) * (-t * 68.0).exp();
            let snap = svf.process_bandpass(rng.next_bipolar()) * (-t * 95.0).exp() * 0.35;
            (wood * 0.65 + snap) * 0.72
        }
        DrumKind::Clap => {
            let burst = if t < 0.024 {
                let phase_ms = (t * 1000.0) % 8.0;
                (-phase_ms * 0.45).exp()
            } else {
                (-(t - 0.024) * 18.0).exp()
            };
            svf.process_bandpass(rng.next_bipolar()) * burst * 0.85
        }
        DrumKind::HatClosed => {
            let metal = metallic_hat_osc(phase, p2, p3, inv_sr);
            let noise = rng.next_bipolar() * 0.6 + metal * 0.4;
            svf.process_highpass(noise) * (-t * 58.0).exp() * 0.46
        }
        DrumKind::HatOpen => {
            let metal = metallic_hat_osc(phase, p2, p3, inv_sr);
            let noise = rng.next_bipolar() * 0.6 + metal * 0.4;
            svf.process_highpass(noise) * (-t * 9.5).exp() * 0.44
        }
        DrumKind::Crash => {
            let metal = metallic_hat_osc(phase, p2, p3, inv_sr);
            let noise = rng.next_bipolar() * 0.7 + metal * 0.3;
            svf.process_highpass(noise) * (-t * 2.4).exp() * 0.42
        }
        DrumKind::Ride => {
            let metal = metallic_hat_osc(phase, p2, p3, inv_sr);
            let ping = fast_sin(*phase) * (-t * 12.0).exp() * 0.35;
            let wash = svf.process_highpass(rng.next_bipolar() * 0.5 + metal * 0.5)
                * (-t * 5.2).exp()
                * 0.32;
            ping + wash
        }
        DrumKind::Shaker => {
            let env = (t / 0.018).min(1.0) * (-t * 28.0).exp();
            svf.process_bandpass(rng.next_bipolar()) * env * 0.42
        }
    }
}

#[inline]
fn metallic_hat_osc(p1: &mut f32, p2: &mut f32, p3: &mut f32, inv_sr: f32) -> f32 {
    *p1 = (*p1 + 3110.0 * inv_sr).fract();
    *p2 = (*p2 + 4370.0 * inv_sr).fract();
    *p3 = (*p3 + 5890.0 * inv_sr).fract();
    let s1 = if *p1 < 0.5 { 1.0 } else { -1.0 };
    let s2 = if *p2 < 0.5 { 1.0 } else { -1.0 };
    let s3 = if *p3 < 0.5 { 1.0 } else { -1.0 };
    (s1 + s2 + s3) * 0.33
}

// ============================================================================
// Master Bus Effects: Stereo Ping-Pong Delay + 8-Comb Lush Hall Reverb
// ============================================================================

struct StereoPingPongDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    idx_l: usize,
    idx_r: usize,
    feedback: f32,
    lp_l: f32,
    lp_r: f32,
}

impl StereoPingPongDelay {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn new(delay_seconds: f32, feedback: f32, sr: f32) -> Self {
        let len_l = ((delay_seconds * sr).round() as usize).clamp(64, (sr * 3.0) as usize);
        // Subtle 4% stereo offset on the right tap widens echoes naturally.
        let len_r = (((delay_seconds * 1.04) * sr).round() as usize).clamp(64, (sr * 3.2) as usize);
        Self {
            buf_l: vec![0.0; len_l],
            buf_r: vec![0.0; len_r],
            idx_l: 0,
            idx_r: 0,
            feedback: feedback.clamp(0.0, 0.72),
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let out_l = self.buf_l[self.idx_l];
        let out_r = self.buf_r[self.idx_r];

        // Warm analog echo damping (~3.2 kHz rolloff in feedback loop).
        self.lp_l = 0.35_f32.mul_add(out_l - self.lp_l, self.lp_l);
        self.lp_r = 0.35_f32.mul_add(out_r - self.lp_r, self.lp_r);

        // Cross-feed L -> R and R -> L for classic ping-pong stereo echoes.
        self.buf_l[self.idx_l] = in_l + self.lp_r * self.feedback;
        self.buf_r[self.idx_r] = in_r + self.lp_l * self.feedback;

        self.idx_l += 1;
        if self.idx_l >= self.buf_l.len() {
            self.idx_l = 0;
        }
        self.idx_r += 1;
        if self.idx_r >= self.buf_r.len() {
            self.idx_r = 0;
        }
        (out_l, out_r)
    }
}

struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(16)],
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let out = self.buf[self.idx];
        self.filter_store = out.mul_add(damp2, self.filter_store * damp1);
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = buf_out - input;
        self.buf[self.idx] = input + buf_out * 0.5;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Lush stereo hall reverb (Freeverb-derived 8 damped combs + 4 series allpasses per channel).
struct StereoHallReverb {
    combs_l: [CombFilter; 8],
    combs_r: [CombFilter; 8],
    allpasses_l: [AllpassFilter; 4],
    allpasses_r: [AllpassFilter; 4],
    predelay_l: Vec<f32>,
    predelay_r: Vec<f32>,
    predelay_idx: usize,
    feedback: f32,
    damp1: f32,
    damp2: f32,
}

impl StereoHallReverb {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn new(mix: ScoreMixConfig, sr: f32) -> Self {
        // Classic Freeverb prime tunings at 44.1 kHz, rescaled cleanly to `sr`.
        const COMB_TUNINGS_44K: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
        const ALLPASS_TUNINGS_44K: [usize; 4] = [556, 441, 341, 225];
        const STEREO_SPREAD_44K: usize = 23;

        let scale = sr / 44_100.0;
        let scaled = |n: usize| ((n as f32 * scale).round() as usize).max(16);
        let spread = scaled(STEREO_SPREAD_44K);

        let combs_l = std::array::from_fn(|i| CombFilter::new(scaled(COMB_TUNINGS_44K[i])));
        let combs_r =
            std::array::from_fn(|i| CombFilter::new(scaled(COMB_TUNINGS_44K[i]) + spread));
        let allpasses_l =
            std::array::from_fn(|i| AllpassFilter::new(scaled(ALLPASS_TUNINGS_44K[i])));
        let allpasses_r =
            std::array::from_fn(|i| AllpassFilter::new(scaled(ALLPASS_TUNINGS_44K[i]) + spread));

        // 18 ms pre-delay lets dry transients breathe cleanly before hall bloom enters.
        let predelay_len = ((0.018 * sr).round() as usize).max(16);
        let damp1 = mix.reverb_damping.clamp(0.05, 0.85);
        Self {
            combs_l,
            combs_r,
            allpasses_l,
            allpasses_r,
            predelay_l: vec![0.0; predelay_len],
            predelay_r: vec![0.0; predelay_len],
            predelay_idx: 0,
            feedback: mix.reverb_decay.clamp(0.25, 0.94),
            damp1,
            damp2: 1.0 - damp1,
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let pre_l = self.predelay_l[self.predelay_idx];
        let pre_r = self.predelay_r[self.predelay_idx];
        self.predelay_l[self.predelay_idx] = in_l;
        self.predelay_r[self.predelay_idx] = in_r;
        self.predelay_idx += 1;
        if self.predelay_idx >= self.predelay_l.len() {
            self.predelay_idx = 0;
        }

        let mono_in = (pre_l + pre_r) * 0.015;
        let feed_l = mono_in + pre_l * 0.008;
        let feed_r = mono_in + pre_r * 0.008;

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        for c in &mut self.combs_l {
            acc_l += c.process(feed_l, self.feedback, self.damp1, self.damp2);
        }
        for c in &mut self.combs_r {
            acc_r += c.process(feed_r, self.feedback, self.damp1, self.damp2);
        }
        for ap in &mut self.allpasses_l {
            acc_l = ap.process(acc_l);
        }
        for ap in &mut self.allpasses_r {
            acc_r = ap.process(acc_r);
        }

        // Cross-blend slightly for lush cohesive hall image.
        let out_l = acc_l * 0.85 + acc_r * 0.15;
        let out_r = acc_r * 0.85 + acc_l * 0.15;
        (out_l, out_r)
    }
}

/// First-order ~18 Hz DC-blocking filter.
#[derive(Debug, Clone, Copy, Default)]
struct DcBlocker {
    prev_x: f32,
    prev_y: f32,
    coeff: f32,
}

impl DcBlocker {
    fn new(sr: f32) -> Self {
        let rc = 1.0 / (std::f32::consts::TAU * 18.0);
        let dt = 1.0 / sr;
        Self {
            prev_x: 0.0,
            prev_y: 0.0,
            coeff: rc / (rc + dt),
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.coeff * (self.prev_y + x - self.prev_x);
        self.prev_x = x;
        self.prev_y = y;
        y
    }
}

/// Renders a validated [`Score`] into a seamless stereo looping [`RenderedStem`].
///
/// The renderer generates the full loop plus `config.wrap_tail_seconds` of natural reverb,
/// delay, and instrument decay tail, wraps that tail cleanly onto the opening of the loop
/// before master DC-blocking and soft-limiting, and guarantees finite peak-limited output
/// (`peak <= 0.92`) with seamless loop-boundary continuity.
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn render_score(score: &Score, config: RenderConfig) -> RenderedStem {
    let sr = config.sample_rate.max(8_000) as f32;
    let total_beats = score.total_beats();
    let seconds_per_beat = 60.0 / score.bpm;
    let frames_per_beat = seconds_per_beat * sr;
    let loop_frames = ((f64::from(total_beats) * f64::from(seconds_per_beat) * f64::from(sr))
        .round() as usize)
        .max(BLOCK_SIZE);

    let tail_frames = ((config.wrap_tail_seconds.max(0.5) * sr).round() as usize).min(loop_frames);
    let render_frames = loop_frames + tail_frames;

    // Schedule all note events deterministically with optional humanization micro-timing.
    let mut events: Vec<ScheduledNote> = Vec::with_capacity(score.total_notes());
    let mut base_seed = 0x517C_C1B7_2722_0A95_u64;
    for byte in score.id.as_bytes() {
        base_seed = base_seed.wrapping_mul(31).wrapping_add(u64::from(*byte));
    }

    for (track_idx, track) in score.tracks.iter().enumerate() {
        for (note_idx, note) in track.notes.iter().enumerate() {
            let note_seed = base_seed
                ^ ((track_idx as u64) << 32)
                ^ ((note_idx as u64) << 8)
                ^ u64::from(note.pitch);
            let mut rng = SynthRng::new(note_seed);
            let jitter_ms = if track.humanize_ms > 0.0 {
                rng.next_bipolar() * track.humanize_ms
            } else {
                0.0
            };
            let loop_frames_i64 = i64::try_from(loop_frames).unwrap_or(i64::MAX);
            let offset_samples = ((note.micro_offset_ms + jitter_ms) * 0.001 * sr).round() as i64;
            let raw_start = (note.start_beat * frames_per_beat).round() as i64 + offset_samples;
            let start_frame = usize::try_from(raw_start.rem_euclid(loop_frames_i64)).unwrap_or(0);
            let duration_frames =
                ((note.duration_beats * frames_per_beat).round() as usize).max(16);

            events.push(ScheduledNote {
                start_frame,
                duration_frames,
                track_idx,
                pitch: note.pitch,
                velocity: (f32::from(note.velocity) / 127.0).clamp(0.01, 1.0),
                seed: note_seed,
            });
        }
    }
    events.sort_by_key(|e| (e.start_frame, e.track_idx, e.pitch));

    let mut mix_l = vec![0.0_f32; render_frames];
    let mut mix_r = vec![0.0_f32; render_frames];

    let delay_seconds = score.mix.delay_beats * seconds_per_beat;
    let mut ping_pong = StereoPingPongDelay::new(delay_seconds, score.mix.delay_feedback, sr);
    let mut reverb = StereoHallReverb::new(score.mix, sr);

    let mut active_voices: Vec<ActiveVoice> = Vec::with_capacity(64);
    let mut next_event_idx = 0usize;

    let mut voice_l = [0.0_f32; BLOCK_SIZE];
    let mut voice_r = [0.0_f32; BLOCK_SIZE];
    let mut dry_l = [0.0_f32; BLOCK_SIZE];
    let mut dry_r = [0.0_f32; BLOCK_SIZE];
    let mut rev_in_l = [0.0_f32; BLOCK_SIZE];
    let mut rev_in_r = [0.0_f32; BLOCK_SIZE];
    let mut del_in_l = [0.0_f32; BLOCK_SIZE];
    let mut del_in_r = [0.0_f32; BLOCK_SIZE];

    let mut pos = 0usize;
    while pos < render_frames {
        let block_len = BLOCK_SIZE.min(render_frames - pos);
        dry_l[..block_len].fill(0.0);
        dry_r[..block_len].fill(0.0);
        rev_in_l[..block_len].fill(0.0);
        rev_in_r[..block_len].fill(0.0);
        del_in_l[..block_len].fill(0.0);
        del_in_r[..block_len].fill(0.0);

        // Render already-active voices for this block BEFORE spawning new voices in this block
        // so newly triggered notes are never double-rendered inside their opening block.
        let beat_now = pos as f32 / frames_per_beat;
        let mut i = 0usize;
        while i < active_voices.len() {
            let track_idx = active_voices[i].track_idx;
            let track = &score.tracks[track_idx];
            let expr = ScoreTrack::sample_curve(&track.expression, beat_now, total_beats, 1.0);
            let swell = ScoreTrack::sample_curve(&track.filter_swell, beat_now, total_beats, 0.72);

            voice_l[..block_len].fill(0.0);
            voice_r[..block_len].fill(0.0);
            active_voices[i].render_block(
                block_len,
                sr,
                expr,
                swell,
                track.volume,
                &mut voice_l[..block_len],
                &mut voice_r[..block_len],
            );

            for j in 0..block_len {
                let dl = voice_l[j];
                let dr = voice_r[j];
                dry_l[j] += dl;
                dry_r[j] += dr;
                rev_in_l[j] += dl * track.reverb_send;
                rev_in_r[j] += dr * track.reverb_send;
                del_in_l[j] += dl * track.delay_send;
                del_in_r[j] += dr * track.delay_send;
            }

            if active_voices[i].is_finished() {
                active_voices.swap_remove(i);
            } else {
                i += 1;
            }
        }

        // Trigger all notes scheduled inside this block (sample-accurate block offset).
        while next_event_idx < events.len() && events[next_event_idx].start_frame < pos + block_len
        {
            let ev = events[next_event_idx];
            next_event_idx += 1;
            let track = &score.tracks[ev.track_idx];
            let offset = ev.start_frame.saturating_sub(pos);
            let mut voice = ActiveVoice::spawn(ev, track, sr);
            let sub_len = block_len - offset;
            if sub_len > 0 {
                let beat = ev.start_frame as f32 / frames_per_beat;
                let expr = ScoreTrack::sample_curve(&track.expression, beat, total_beats, 1.0);
                let swell = ScoreTrack::sample_curve(&track.filter_swell, beat, total_beats, 0.72);
                voice_l[..sub_len].fill(0.0);
                voice_r[..sub_len].fill(0.0);
                voice.render_block(
                    sub_len,
                    sr,
                    expr,
                    swell,
                    track.volume,
                    &mut voice_l[..sub_len],
                    &mut voice_r[..sub_len],
                );
                for j in 0..sub_len {
                    let dl = voice_l[j];
                    let dr = voice_r[j];
                    let k = offset + j;
                    dry_l[k] += dl;
                    dry_r[k] += dr;
                    rev_in_l[k] += dl * track.reverb_send;
                    rev_in_r[k] += dr * track.reverb_send;
                    del_in_l[k] += dl * track.delay_send;
                    del_in_r[k] += dr * track.delay_send;
                }
            }
            if !voice.is_finished() {
                active_voices.push(voice);
            }
        }

        // Master send effects (ping-pong delay feeds gently into hall reverb too for cohesion).
        let del_mix = score.mix.delay_mix;
        let rev_mix = score.mix.reverb_mix;
        for j in 0..block_len {
            let (d_out_l, d_out_r) = ping_pong.process(del_in_l[j], del_in_r[j]);
            let (r_out_l, r_out_r) = reverb.process(
                rev_in_l[j] + d_out_l * 0.25 * del_mix,
                rev_in_r[j] + d_out_r * 0.25 * del_mix,
            );
            mix_l[pos + j] = dry_l[j] + d_out_l * del_mix + r_out_l * rev_mix;
            mix_r[pos + j] = dry_r[j] + d_out_r * del_mix + r_out_r * rev_mix;
        }

        pos += block_len;
    }

    // Wrap the tail smoothly back onto the start of the loop for seamless continuous playback.
    let fade_tail_len = (tail_frames / 5).max(64).min(tail_frames);
    let fade_start = tail_frames - fade_tail_len;
    for i in 0..tail_frames {
        let fade = if i >= fade_start {
            let x = (i - fade_start) as f32 / fade_tail_len as f32;
            f32::midpoint(1.0, (PI * x).cos())
        } else {
            1.0
        };
        mix_l[i] += mix_l[loop_frames + i] * fade;
        mix_r[i] += mix_r[loop_frames + i] * fade;
    }

    // Warm up the DC blocker on the last 0.25 s of the wrapped loop so its state at sample 0
    // matches sample N-1 seamlessly.
    let mut dc_l = DcBlocker::new(sr);
    let mut dc_r = DcBlocker::new(sr);
    let warmup = ((0.25 * sr) as usize).min(loop_frames);
    for i in (loop_frames - warmup)..loop_frames {
        let _ = dc_l.process(mix_l[i]);
        let _ = dc_r.process(mix_r[i]);
    }

    let mut clean_l = vec![0.0_f32; loop_frames];
    let mut clean_r = vec![0.0_f32; loop_frames];
    let mut raw_peak = 0.0_f32;
    let master_trim = score.mix.master_gain;
    for i in 0..loop_frames {
        let l = dc_l.process(mix_l[i]) * master_trim;
        let r = dc_r.process(mix_r[i]) * master_trim;
        clean_l[i] = l;
        clean_r[i] = r;
        raw_peak = raw_peak.max(l.abs()).max(r.abs());
    }

    // Gentle constant auto-leveling + memoryless warm soft saturation (tanh ceiling).
    // Because the nonlinearity is memoryless, the loop seam stays 100% click-free.
    let pre_scale = if raw_peak > 1.15 {
        1.15 / raw_peak
    } else if raw_peak > 1e-4 && raw_peak < 0.45 {
        (0.68 / raw_peak).min(2.2)
    } else {
        1.0
    };

    let mut frames = Vec::with_capacity(loop_frames);
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;

    for i in 0..loop_frames {
        let xl = clean_l[i] * pre_scale;
        let xr = clean_r[i] * pre_scale;
        let yl = MASTER_PEAK_CEILING * (xl / MASTER_PEAK_CEILING).tanh();
        let yr = MASTER_PEAK_CEILING * (xr / MASTER_PEAK_CEILING).tanh();
        let l = if yl.is_finite() { yl } else { 0.0 };
        let r = if yr.is_finite() { yr } else { 0.0 };
        peak = peak.max(l.abs()).max(r.abs());
        sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
        frames.push(Frame::new(l, r));
    }

    let rms = (sum_sq / (2.0 * loop_frames as f64)).sqrt() as f32;
    let first = frames[0];
    let last = frames[loop_frames - 1];
    let seam_delta = (first.left - last.left)
        .abs()
        .max((first.right - last.right).abs());

    RenderedStem {
        sample_rate: config.sample_rate,
        frames,
        peak,
        rms,
        seam_delta,
    }
}

/// Encodes stereo [`Frame`] samples into a 16-bit PCM WAV byte buffer for auditioning/export.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn encode_wav_i16(frames: &[Frame], sample_rate: u32) -> Vec<u8> {
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * u32::from(num_channels) * u32::from(bits_per_sample / 8);
    let block_align = num_channels * (bits_per_sample / 8);
    let data_bytes = u32::try_from(frames.len() * 4).unwrap_or(u32::MAX);
    let riff_size = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + frames.len() * 4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for f in frames {
        let l = (f.left.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        let r = (f.right.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::midi::parse_score_toml;

    use super::*;

    const SAMPLE_SCORE: &str = r#"
id = "synth_unit_test"
title = "Synth Unit Test"
context = "peaceful"
variant = 0
bpm = 120.0
time_signature = [4, 4]
key = "D Lydian"
bars = 2
reverb_mix = 0.35
delay_mix = 0.15

[[tracks]]
name = "Felt Piano"
instrument = "felt_piano"
volume = 0.85
notes = [
    ["D4", 0.0, 2.0, 82],
    ["F#4", 2.0, 2.0, 78],
    ["A4", 4.0, 2.0, 88],
    ["G#4", 6.0, 2.0, 80],
]

[[tracks]]
name = "Warm Pad"
instrument = "analog_pad"
volume = 0.65
notes = [
    ["D3", 0.0, 4.0, 72],
    ["A3", 0.0, 4.0, 70],
    ["E3", 4.0, 4.0, 72],
    ["B3", 4.0, 4.0, 70],
]
"#;

    #[test]
    fn synth_renders_deterministic_click_free_bounded_stereo() {
        let score = parse_score_toml(SAMPLE_SCORE).expect("parse sample score");
        let cfg = RenderConfig {
            sample_rate: 24_000,
            wrap_tail_seconds: 2.0,
        };
        let r1 = render_score(&score, cfg);
        let r2 = render_score(&score, cfg);

        assert_eq!(r1.frames.len(), 24_000 * 4);
        assert_eq!(r1.frames, r2.frames, "synthesis must be deterministic");
        assert!(r1.peak <= 0.92, "peak {} exceeded ceiling", r1.peak);
        assert!(r1.rms > 0.02, "rms {} too quiet", r1.rms);
        assert!(
            r1.seam_delta < 0.08,
            "loop seam jump {} indicates click",
            r1.seam_delta
        );
        assert!(
            r1.frames
                .iter()
                .all(|f| f.left.is_finite() && f.right.is_finite())
        );

        let wav = encode_wav_i16(&r1.frames, r1.sample_rate);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }
}
