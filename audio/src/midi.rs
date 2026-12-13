//! Pure-text musical score parser and Standard MIDI File (SMF Format 1) encoder/decoder.
//!
//! Scores live as human-readable TOML files under `assets/audio/scores/*.toml` and can be
//! exported to standard `.mid` files (SMF Format 1, 480 PPQ) or decoded back from arbitrary
//! SMF Format 0/1 `.mid` binaries for synthesis by [`crate::synth`].

use std::fmt;

use thiserror::Error;

use crate::music::MusicContext;

/// Pulses (ticks) per quarter note used for Standard MIDI File export.
pub const DEFAULT_PPQ: u16 = 480;

/// Minimum allowed tempo in beats per minute.
pub const MIN_BPM: f32 = 20.0;

/// Maximum allowed tempo in beats per minute.
pub const MAX_BPM: f32 = 240.0;

/// Errors produced while parsing, validating, encoding, or decoding musical scores and MIDI files.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ScoreError {
    /// Syntax error in a pure-text TOML score file.
    #[error("score syntax error at line {line}: {message}")]
    Syntax {
        /// 1-based line number where parsing failed.
        line: usize,
        /// Human-readable error detail.
        message: String,
    },
    /// Required score field is missing.
    #[error("missing required score field '{field}'")]
    MissingField {
        /// Name of the missing field.
        field: String,
    },
    /// Score value violates musical or physical bounds.
    #[error("invalid score value for '{field}': {message}")]
    Validation {
        /// Name of the field failing validation.
        field: String,
        /// Human-readable reason.
        message: String,
    },
    /// Invalid Standard MIDI File binary structure.
    #[error("invalid MIDI data: {0}")]
    InvalidMidi(String),
}

/// Synthesizer instrument patches available to score tracks and MIDI programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstrumentPatch {
    /// Warm intimate felt piano with soft hammer attack and velocity-tracked damping.
    FeltPiano,
    /// Bell-like electric tine piano with subtle stereo tremolo.
    ElectricPiano,
    /// Lush multi-voice detuned stereo analog pad with slow filter movement.
    AnalogPad,
    /// Shimmering FM crystalline bell with stereo detune and long decay.
    CrystallineBell,
    /// Delicate pitched celesta with bright mallet transient and airy tail.
    Celesta,
    /// Karplus-Strong physical-modeling plucked harp/string.
    PluckedHarp,
    /// Warm sub-octave sine/triangle bass for cosmic and cavern foundations.
    DeepSubBass,
    /// Punchy filtered analog saw bass for combat and industrial grooves.
    SynthBass,
    /// Warm detuned cinematic brass section swell.
    CinematicBrass,
    /// Multi-piece percussion kit mapped across General MIDI drum pitches (channel 10).
    Percussion,
}

impl InstrumentPatch {
    /// Parses a patch name from a score TOML file.
    ///
    /// # Errors
    ///
    /// Returns [`ScoreError::Validation`] if `name` is not a known patch.
    pub fn from_name(name: &str) -> Result<Self, ScoreError> {
        match name {
            "felt_piano" => Ok(Self::FeltPiano),
            "electric_piano" => Ok(Self::ElectricPiano),
            "analog_pad" => Ok(Self::AnalogPad),
            "crystalline_bell" => Ok(Self::CrystallineBell),
            "celesta" => Ok(Self::Celesta),
            "plucked_harp" => Ok(Self::PluckedHarp),
            "deep_sub_bass" => Ok(Self::DeepSubBass),
            "synth_bass" => Ok(Self::SynthBass),
            "cinematic_brass" => Ok(Self::CinematicBrass),
            "percussion" => Ok(Self::Percussion),
            other => Err(ScoreError::Validation {
                field: "instrument".to_owned(),
                message: format!("unknown instrument patch '{other}'"),
            }),
        }
    }

    /// Canonical snake-case identifier for this instrument patch.
    #[must_use]
    pub const fn as_name(self) -> &'static str {
        match self {
            Self::FeltPiano => "felt_piano",
            Self::ElectricPiano => "electric_piano",
            Self::AnalogPad => "analog_pad",
            Self::CrystallineBell => "crystalline_bell",
            Self::Celesta => "celesta",
            Self::PluckedHarp => "plucked_harp",
            Self::DeepSubBass => "deep_sub_bass",
            Self::SynthBass => "synth_bass",
            Self::CinematicBrass => "cinematic_brass",
            Self::Percussion => "percussion",
        }
    }

    /// Default General MIDI program number (`0..=127`) for SMF export.
    #[must_use]
    pub const fn default_gm_program(self) -> u8 {
        match self {
            Self::FeltPiano | Self::Percussion => 0,
            Self::ElectricPiano => 4,
            Self::Celesta => 8,
            Self::CrystallineBell => 10,
            Self::SynthBass => 38,
            Self::DeepSubBass => 39,
            Self::PluckedHarp => 46,
            Self::CinematicBrass => 61,
            Self::AnalogPad => 89,
        }
    }

    /// Infers the closest synthesizer patch from a MIDI channel and General MIDI program number.
    #[must_use]
    pub const fn from_midi_program(channel: u8, program: u8) -> Self {
        if channel == 9 {
            return Self::Percussion;
        }
        match program {
            0..=3 => Self::FeltPiano,
            4..=7 => Self::ElectricPiano,
            8 | 9 => Self::Celesta,
            10..=15 => Self::CrystallineBell,
            24..=31 | 45..=47 => Self::PluckedHarp,
            32..=38 => Self::SynthBass,
            39 => Self::DeepSubBass,
            56..=63 => Self::CinematicBrass,
            _ => Self::AnalogPad,
        }
    }
}

/// Time signature expressed as `numerator / denominator` (e.g. `4/4`, `3/4`, `6/8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeSignature {
    /// Beats per bar (`1..=16`).
    pub numerator: u8,
    /// Note value per beat as a power of two (`2`, `4`, `8`, or `16`).
    pub denominator: u8,
}

impl Default for TimeSignature {
    fn default() -> Self {
        Self {
            numerator: 4,
            denominator: 4,
        }
    }
}

impl TimeSignature {
    /// Number of quarter-note beats per bar.
    #[must_use]
    pub fn quarter_beats_per_bar(self) -> f32 {
        f32::from(self.numerator) * (4.0 / f32::from(self.denominator))
    }

    fn validate(self) -> Result<(), ScoreError> {
        if self.numerator == 0 || self.numerator > 16 {
            return Err(ScoreError::Validation {
                field: "time_signature".to_owned(),
                message: format!("numerator {} must be in 1..=16", self.numerator),
            });
        }
        if !matches!(self.denominator, 2 | 4 | 8 | 16) {
            return Err(ScoreError::Validation {
                field: "time_signature".to_owned(),
                message: format!("denominator {} must be 2, 4, 8, or 16", self.denominator),
            });
        }
        Ok(())
    }
}

/// Single timed musical note event within a track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoteEvent {
    /// MIDI note number (`0..=127`, middle C = 60).
    pub pitch: u8,
    /// Start position in quarter-note beats from the beginning of the loop (`>= 0.0`).
    pub start_beat: f32,
    /// Note duration in quarter-note beats (`> 0.0`).
    pub duration_beats: f32,
    /// MIDI velocity (`1..=127`).
    pub velocity: u8,
    /// Optional explicit micro-timing offset in milliseconds (`-50.0..=50.0`).
    pub micro_offset_ms: f32,
}

/// Continuous controller automation point (`beat`, normalized `value` in `0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlPoint {
    /// Position in quarter-note beats (`>= 0.0`).
    pub beat: f32,
    /// Normalized parameter value (`0.0..=1.0`).
    pub value: f32,
}

/// One instrument track inside a [`Score`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreTrack {
    /// Human-readable track label (e.g. `"Felt Piano"`).
    pub name: String,
    /// Synthesizer patch assigned to this track.
    pub instrument: InstrumentPatch,
    /// MIDI channel (`0..=15`; percussion uses channel `9`).
    pub channel: u8,
    /// General MIDI program number (`0..=127`).
    pub program: u8,
    /// Track linear mix volume (`0.0..=2.0`).
    pub volume: f32,
    /// Stereo pan position (`-1.0` = hard left, `0.0` = center, `1.0` = hard right).
    pub pan: f32,
    /// Reverb send level (`0.0..=1.0`).
    pub reverb_send: f32,
    /// Tempo-synced stereo delay send level (`0.0..=1.0`).
    pub delay_send: f32,
    /// Deterministic micro-timing humanization amplitude in milliseconds (`0.0..=25.0`).
    pub humanize_ms: f32,
    /// CC11 expression automation curve (`0.0..=1.0`).
    pub expression: Vec<ControlPoint>,
    /// CC74 filter brightness/cutoff swell automation curve (`0.0..=1.0`).
    pub filter_swell: Vec<ControlPoint>,
    /// Ordered note events on this track.
    pub notes: Vec<NoteEvent>,
}

impl ScoreTrack {
    /// Evaluates a piecewise-linear automation curve at `beat` with wrap-around over `loop_beats`.
    #[must_use]
    pub fn sample_curve(curve: &[ControlPoint], beat: f32, loop_beats: f32, default: f32) -> f32 {
        if curve.is_empty() {
            return default;
        }
        if curve.len() == 1 {
            return curve[0].value.clamp(0.0, 1.0);
        }
        let b = if loop_beats > 0.0 {
            beat.rem_euclid(loop_beats)
        } else {
            beat.max(0.0)
        };
        if b <= curve[0].beat {
            return curve[0].value.clamp(0.0, 1.0);
        }
        for window in curve.windows(2) {
            let p0 = window[0];
            let p1 = window[1];
            if b >= p0.beat && b <= p1.beat {
                let span = (p1.beat - p0.beat).max(1e-6);
                let frac = ((b - p0.beat) / span).clamp(0.0, 1.0);
                return frac.mul_add(p1.value - p0.value, p0.value).clamp(0.0, 1.0);
            }
        }
        // Wrap smoothly from the last control point back to the first across the loop boundary.
        let last = curve[curve.len() - 1];
        let first = curve[0];
        let span = ((loop_beats - last.beat) + first.beat).max(1e-6);
        let frac = ((b - last.beat) / span).clamp(0.0, 1.0);
        frac.mul_add(first.value - last.value, last.value)
            .clamp(0.0, 1.0)
    }
}

/// Master bus effect settings for a [`Score`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreMixConfig {
    /// Stereo hall reverb wet return (`0.0..=0.95`).
    pub reverb_mix: f32,
    /// Reverb feedback decay coefficient (`0.25..=0.96`).
    pub reverb_decay: f32,
    /// Reverb high-frequency damping (`0.05..=0.85`).
    pub reverb_damping: f32,
    /// Tempo-synced ping-pong delay wet return (`0.0..=0.75`).
    pub delay_mix: f32,
    /// Delay tap time in quarter-note beats (`0.125..=2.0`).
    pub delay_beats: f32,
    /// Delay feedback (`0.0..=0.75`).
    pub delay_feedback: f32,
    /// Master trim gain before soft-limiting (`0.1..=2.0`).
    pub master_gain: f32,
}

impl Default for ScoreMixConfig {
    fn default() -> Self {
        Self {
            reverb_mix: 0.34,
            reverb_decay: 0.82,
            reverb_damping: 0.35,
            delay_mix: 0.16,
            delay_beats: 0.75,
            delay_feedback: 0.36,
            master_gain: 0.92,
        }
    }
}

/// Compile-time static track descriptor embedded into binaries by `audio/build.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticScoreTrack {
    /// Human-readable track label.
    pub name: &'static str,
    /// Synthesizer patch assigned to this track.
    pub instrument: InstrumentPatch,
    /// MIDI channel (`0..=15`; percussion uses channel `9`).
    pub channel: u8,
    /// General MIDI program number (`0..=127`).
    pub program: u8,
    /// Track linear mix volume (`0.0..=2.0`).
    pub volume: f32,
    /// Stereo pan position (`-1.0..=1.0`).
    pub pan: f32,
    /// Reverb send level (`0.0..=1.0`).
    pub reverb_send: f32,
    /// Tempo-synced stereo delay send level (`0.0..=1.0`).
    pub delay_send: f32,
    /// Deterministic micro-timing humanization amplitude in milliseconds.
    pub humanize_ms: f32,
    /// CC11 expression automation curve (`0.0..=1.0`).
    pub expression: &'static [ControlPoint],
    /// CC74 filter brightness/cutoff swell automation curve (`0.0..=1.0`).
    pub filter_swell: &'static [ControlPoint],
    /// Ordered note events on this track.
    pub notes: &'static [NoteEvent],
}

/// Compile-time static musical composition embedded into binaries by `audio/build.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticScore {
    /// Stable score identifier.
    pub id: &'static str,
    /// Piece title.
    pub title: &'static str,
    /// Adaptive gameplay music context.
    pub context: MusicContext,
    /// Variant index within `context`.
    pub variant: usize,
    /// Tempo in quarter-note beats per minute.
    pub bpm: f32,
    /// Time signature.
    pub time_signature: TimeSignature,
    /// Descriptive tonal center and mode.
    pub key: &'static str,
    /// Seamless loop length in bars.
    pub bars: u16,
    /// Master reverb/delay/gain settings.
    pub mix: ScoreMixConfig,
    /// Instrument tracks in the piece.
    pub tracks: &'static [StaticScoreTrack],
}

impl StaticScore {
    /// Materializes an owned [`Score`] from this compile-time descriptor.
    #[must_use]
    pub fn to_score(&self) -> Score {
        Score {
            id: self.id.to_owned(),
            title: self.title.to_owned(),
            context: self.context,
            variant: self.variant,
            bpm: self.bpm,
            time_signature: self.time_signature,
            key: self.key.to_owned(),
            bars: self.bars,
            mix: self.mix,
            tracks: self
                .tracks
                .iter()
                .map(|track| ScoreTrack {
                    name: track.name.to_owned(),
                    instrument: track.instrument,
                    channel: track.channel,
                    program: track.program,
                    volume: track.volume,
                    pan: track.pan,
                    reverb_send: track.reverb_send,
                    delay_send: track.delay_send,
                    humanize_ms: track.humanize_ms,
                    expression: track.expression.to_vec(),
                    filter_swell: track.filter_swell.to_vec(),
                    notes: track.notes.to_vec(),
                })
                .collect(),
        }
    }
}

/// Complete multi-track musical composition suitable for both synthesis and SMF export.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    /// Stable score identifier (e.g. `"peaceful_01"`).
    pub id: String,
    /// Piece title (e.g. `"Orbital Dawn"`).
    pub title: String,
    /// Adaptive gameplay music context.
    pub context: MusicContext,
    /// Variant index within `context` (`0`, `1`, ...).
    pub variant: usize,
    /// Tempo in quarter-note beats per minute.
    pub bpm: f32,
    /// Time signature.
    pub time_signature: TimeSignature,
    /// Descriptive tonal center and mode (e.g. `"D Lydian"`).
    pub key: String,
    /// Seamless loop length in bars (`>= 1`).
    pub bars: u16,
    /// Master reverb/delay/gain settings.
    pub mix: ScoreMixConfig,
    /// Instrument tracks in the piece.
    pub tracks: Vec<ScoreTrack>,
}

impl Score {
    /// Total loop length in quarter-note beats.
    #[must_use]
    pub fn total_beats(&self) -> f32 {
        f32::from(self.bars) * self.time_signature.quarter_beats_per_bar()
    }

    /// Total loop duration in seconds.
    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        self.total_beats() * 60.0 / self.bpm
    }

    /// Total number of note events across all tracks.
    #[must_use]
    pub fn total_notes(&self) -> usize {
        self.tracks.iter().map(|t| t.notes.len()).sum()
    }

    /// Validates musical, timing, MIDI, and mix bounds fail-fast.
    ///
    /// # Errors
    ///
    /// Returns [`ScoreError::Validation`] if any field is out of range or tracks are empty.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), ScoreError> {
        if self.id.trim().is_empty() {
            return Err(ScoreError::Validation {
                field: "id".to_owned(),
                message: "score id must not be empty".to_owned(),
            });
        }
        if self.title.trim().is_empty() {
            return Err(ScoreError::Validation {
                field: "title".to_owned(),
                message: "score title must not be empty".to_owned(),
            });
        }
        if !self.bpm.is_finite() || !(MIN_BPM..=MAX_BPM).contains(&self.bpm) {
            return Err(ScoreError::Validation {
                field: "bpm".to_owned(),
                message: format!("bpm {} must be within {MIN_BPM}..={MAX_BPM}", self.bpm),
            });
        }
        self.time_signature.validate()?;
        if self.bars == 0 || self.bars > 128 {
            return Err(ScoreError::Validation {
                field: "bars".to_owned(),
                message: format!("bars {} must be in 1..=128", self.bars),
            });
        }
        validate_range("reverb_mix", self.mix.reverb_mix, 0.0, 0.95)?;
        validate_range("reverb_decay", self.mix.reverb_decay, 0.25, 0.96)?;
        validate_range("reverb_damping", self.mix.reverb_damping, 0.05, 0.85)?;
        validate_range("delay_mix", self.mix.delay_mix, 0.0, 0.75)?;
        validate_range("delay_beats", self.mix.delay_beats, 0.125, 2.0)?;
        validate_range("delay_feedback", self.mix.delay_feedback, 0.0, 0.75)?;
        validate_range("master_gain", self.mix.master_gain, 0.1, 2.0)?;

        if self.tracks.is_empty() {
            return Err(ScoreError::Validation {
                field: "tracks".to_owned(),
                message: "score must contain at least one track".to_owned(),
            });
        }

        let total_beats = self.total_beats();
        let mut any_notes = false;
        for (idx, track) in self.tracks.iter().enumerate() {
            if track.name.trim().is_empty() {
                return Err(ScoreError::Validation {
                    field: format!("tracks[{idx}].name"),
                    message: "track name must not be empty".to_owned(),
                });
            }
            if track.channel > 15 {
                return Err(ScoreError::Validation {
                    field: format!("tracks[{idx}].channel"),
                    message: format!("MIDI channel {} must be in 0..=15", track.channel),
                });
            }
            if track.program > 127 {
                return Err(ScoreError::Validation {
                    field: format!("tracks[{idx}].program"),
                    message: format!("MIDI program {} must be in 0..=127", track.program),
                });
            }
            validate_range(&format!("tracks[{idx}].volume"), track.volume, 0.0, 2.0)?;
            validate_range(&format!("tracks[{idx}].pan"), track.pan, -1.0, 1.0)?;
            validate_range(
                &format!("tracks[{idx}].reverb_send"),
                track.reverb_send,
                0.0,
                1.0,
            )?;
            validate_range(
                &format!("tracks[{idx}].delay_send"),
                track.delay_send,
                0.0,
                1.0,
            )?;
            validate_range(
                &format!("tracks[{idx}].humanize_ms"),
                track.humanize_ms,
                0.0,
                25.0,
            )?;

            validate_curve(
                &format!("tracks[{idx}].expression"),
                &track.expression,
                total_beats,
            )?;
            validate_curve(
                &format!("tracks[{idx}].filter_swell"),
                &track.filter_swell,
                total_beats,
            )?;

            for (n_idx, note) in track.notes.iter().enumerate() {
                any_notes = true;
                if note.pitch > 127 {
                    return Err(ScoreError::Validation {
                        field: format!("tracks[{idx}].notes[{n_idx}].pitch"),
                        message: format!("pitch {} must be in 0..=127", note.pitch),
                    });
                }
                if !note.start_beat.is_finite()
                    || note.start_beat < 0.0
                    || note.start_beat >= total_beats
                {
                    return Err(ScoreError::Validation {
                        field: format!("tracks[{idx}].notes[{n_idx}].start_beat"),
                        message: format!(
                            "start_beat {} must be in 0.0..{total_beats}",
                            note.start_beat
                        ),
                    });
                }
                if !note.duration_beats.is_finite()
                    || note.duration_beats <= 0.0
                    || note.duration_beats > total_beats
                {
                    return Err(ScoreError::Validation {
                        field: format!("tracks[{idx}].notes[{n_idx}].duration_beats"),
                        message: format!(
                            "duration_beats {} must be in (0.0..={total_beats}]",
                            note.duration_beats
                        ),
                    });
                }
                if note.velocity == 0 || note.velocity > 127 {
                    return Err(ScoreError::Validation {
                        field: format!("tracks[{idx}].notes[{n_idx}].velocity"),
                        message: format!("velocity {} must be in 1..=127", note.velocity),
                    });
                }
                validate_range(
                    &format!("tracks[{idx}].notes[{n_idx}].micro_offset_ms"),
                    note.micro_offset_ms,
                    -50.0,
                    50.0,
                )?;
            }
        }
        if !any_notes {
            return Err(ScoreError::Validation {
                field: "tracks".to_owned(),
                message: "score must contain at least one note event".to_owned(),
            });
        }
        Ok(())
    }
}

fn validate_range(field: &str, value: f32, min: f32, max: f32) -> Result<(), ScoreError> {
    if !value.is_finite() || value < min || value > max {
        return Err(ScoreError::Validation {
            field: field.to_owned(),
            message: format!("value {value} must be within {min}..={max}"),
        });
    }
    Ok(())
}

fn validate_curve(field: &str, curve: &[ControlPoint], total_beats: f32) -> Result<(), ScoreError> {
    let mut prev_beat = -1.0_f32;
    for (idx, pt) in curve.iter().enumerate() {
        if !pt.beat.is_finite() || pt.beat < 0.0 || pt.beat > total_beats {
            return Err(ScoreError::Validation {
                field: format!("{field}[{idx}].beat"),
                message: format!("beat {} must be in 0.0..={total_beats}", pt.beat),
            });
        }
        if pt.beat < prev_beat {
            return Err(ScoreError::Validation {
                field: format!("{field}[{idx}].beat"),
                message: "automation points must be sorted by ascending beat".to_owned(),
            });
        }
        validate_range(&format!("{field}[{idx}].value"), pt.value, 0.0, 1.0)?;
        prev_beat = pt.beat;
    }
    Ok(())
}

/// Parses a pitch token into a MIDI note number (`0..=127`).
///
/// Accepts note names (e.g. `"D4"`, `"F#5"`, `"Bb3"`, `"C#2"`), GM percussion aliases
/// (`"kick"`, `"snare"`, `"hat_closed"`, `"hat_open"`, `"shaker"`, `"taiko"`, `"tom_low"`,
/// `"tom_mid"`, `"rim"`, `"crash"`), or decimal MIDI note numbers (`"62"`).
///
/// # Errors
///
/// Returns [`ScoreError::Validation`] if the note string cannot be parsed or is out of range.
pub fn parse_pitch(token: &str) -> Result<u8, ScoreError> {
    let trimmed = token.trim();
    if let Ok(num) = trimmed.parse::<u8>() {
        if num <= 127 {
            return Ok(num);
        }
        return Err(ScoreError::Validation {
            field: "pitch".to_owned(),
            message: format!("MIDI pitch {num} exceeds 127"),
        });
    }

    // General MIDI percussion kit aliases (channel 10).
    let drum_pitch = match trimmed.to_ascii_lowercase().as_str() {
        "kick" | "bd" => Some(36),
        "rim" | "sidestick" => Some(37),
        "snare" | "sd" => Some(38),
        "clap" => Some(39),
        "tom_low" | "taiko" => Some(41),
        "hat_closed" | "ch" => Some(42),
        "tom_mid" => Some(45),
        "hat_open" | "oh" => Some(46),
        "tom_high" => Some(48),
        "crash" => Some(49),
        "ride" => Some(51),
        "shaker" => Some(70),
        _ => None,
    };
    if let Some(p) = drum_pitch {
        return Ok(p);
    }

    let bytes = trimmed.as_bytes();
    if bytes.len() < 2 {
        return Err(ScoreError::Validation {
            field: "pitch".to_owned(),
            message: format!("invalid note name '{trimmed}'"),
        });
    }

    let base_semitone: i16 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => {
            return Err(ScoreError::Validation {
                field: "pitch".to_owned(),
                message: format!("invalid note letter in '{trimmed}'"),
            });
        }
    };

    let (accidental, octave_start): (i16, usize) = match bytes[1] {
        b'#' => (1, 2),
        b'b' => (-1, 2),
        _ => (0, 1),
    };

    let octave_str = &trimmed[octave_start..];
    let octave: i16 = octave_str.parse().map_err(|_| ScoreError::Validation {
        field: "pitch".to_owned(),
        message: format!("invalid octave in note '{trimmed}'"),
    })?;

    let midi = (octave + 1) * 12 + base_semitone + accidental;
    u8::try_from(midi)
        .ok()
        .filter(|&n| n <= 127)
        .ok_or_else(|| ScoreError::Validation {
            field: "pitch".to_owned(),
            message: format!("note '{trimmed}' maps to out-of-range MIDI pitch {midi}"),
        })
}

/// Converts a MIDI pitch (`0..=127`) to frequency in Hz using A4 = 440.0 Hz equal temperament.
#[must_use]
pub fn midi_note_to_hz(pitch: u8) -> f32 {
    440.0 * ((f32::from(pitch) - 69.0) / 12.0).exp2()
}

fn parse_context_name(name: &str) -> Result<MusicContext, ScoreError> {
    match name {
        "peaceful" => Ok(MusicContext::Peaceful),
        "underground" => Ok(MusicContext::Underground),
        "space" => Ok(MusicContext::Space),
        "combat" => Ok(MusicContext::Combat),
        "industrial" => Ok(MusicContext::Industrial),
        "discovery" => Ok(MusicContext::Discovery),
        other => Err(ScoreError::Validation {
            field: "context".to_owned(),
            message: format!("unknown music context '{other}'"),
        }),
    }
}

// ============================================================================
// Pure-Text TOML Score Parser (Zero External Dependencies)
// ============================================================================

#[derive(Debug, Clone)]
enum TomlVal {
    Str(String),
    Int(i64),
    Float(f64),
    Array(Vec<Self>),
}

impl TomlVal {
    fn as_str(&self, field: &str) -> Result<&str, ScoreError> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(ScoreError::Validation {
                field: field.to_owned(),
                message: "expected string".to_owned(),
            }),
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn as_f32(&self, field: &str) -> Result<f32, ScoreError> {
        match self {
            Self::Float(f) => Ok(*f as f32),
            Self::Int(i) => Ok(*i as f32),
            _ => Err(ScoreError::Validation {
                field: field.to_owned(),
                message: "expected number".to_owned(),
            }),
        }
    }

    fn as_u64(&self, field: &str) -> Result<u64, ScoreError> {
        match self {
            Self::Int(i) if *i >= 0 => Ok(u64::try_from(*i).unwrap_or(0)),
            _ => Err(ScoreError::Validation {
                field: field.to_owned(),
                message: "expected non-negative integer".to_owned(),
            }),
        }
    }

    fn as_array(&self, field: &str) -> Result<&[Self], ScoreError> {
        match self {
            Self::Array(items) => Ok(items.as_slice()),
            _ => Err(ScoreError::Validation {
                field: field.to_owned(),
                message: "expected array".to_owned(),
            }),
        }
    }
}

struct TomlCursor<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> TomlCursor<'a> {
    const fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    const fn peek(&self) -> Option<u8> {
        if self.pos < self.src.len() {
            Some(self.src[self.pos])
        } else {
            None
        }
    }

    const fn advance(&mut self) -> Option<u8> {
        if self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'\n' {
                self.line += 1;
            }
            Some(b)
        } else {
            None
        }
    }

    const fn skip_ws_and_comments(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' | b'\n' => {
                    self.advance();
                }
                b'#' => {
                    while let Some(c) = self.advance() {
                        if c == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    const fn skip_inline_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn err(&self, message: impl Into<String>) -> ScoreError {
        ScoreError::Syntax {
            line: self.line,
            message: message.into(),
        }
    }

    fn parse_key(&mut self) -> Result<String, ScoreError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                self.advance();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected identifier key"));
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map(str::to_owned)
            .map_err(|_| self.err("invalid UTF-8 in key"))
    }

    fn parse_string(&mut self) -> Result<String, ScoreError> {
        if self.advance() != Some(b'"') {
            return Err(self.err("expected '\"' to start string"));
        }
        let mut out = String::new();
        while let Some(b) = self.advance() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .advance()
                        .ok_or_else(|| self.err("unterminated escape sequence"))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        other => {
                            return Err(
                                self.err(format!("unsupported escape '\\{}'", char::from(other)))
                            );
                        }
                    }
                }
                b'\n' => return Err(self.err("unterminated string literal before newline")),
                other => out.push(char::from(other)),
            }
        }
        Err(self.err("unterminated string literal at EOF"))
    }

    fn parse_number(&mut self) -> Result<TomlVal, ScoreError> {
        let start = self.pos;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.advance();
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' | b'_' => {
                    self.advance();
                }
                b'.' | b'e' | b'E' => {
                    is_float = true;
                    self.advance();
                    if matches!(b, b'e' | b'E') && matches!(self.peek(), Some(b'+' | b'-')) {
                        self.advance();
                    }
                }
                _ => break,
            }
        }
        let raw = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in number"))?;
        let cleaned = raw.replace('_', "");
        if is_float {
            let f = cleaned
                .parse::<f64>()
                .map_err(|_| self.err(format!("invalid float '{raw}'")))?;
            Ok(TomlVal::Float(f))
        } else {
            let i = cleaned
                .parse::<i64>()
                .map_err(|_| self.err(format!("invalid integer '{raw}'")))?;
            Ok(TomlVal::Int(i))
        }
    }

    fn parse_value(&mut self) -> Result<TomlVal, ScoreError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(b'"') => self.parse_string().map(TomlVal::Str),
            Some(b'[') => self.parse_array(),
            Some(b'0'..=b'9' | b'-' | b'+') => self.parse_number(),
            Some(other) => Err(self.err(format!(
                "unexpected character '{}' in value",
                char::from(other)
            ))),
            None => Err(self.err("unexpected EOF while parsing value")),
        }
    }

    fn parse_array(&mut self) -> Result<TomlVal, ScoreError> {
        if self.advance() != Some(b'[') {
            return Err(self.err("expected '['"));
        }
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.advance();
                return Ok(TomlVal::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.advance();
                }
                Some(b']') => {
                    self.advance();
                    return Ok(TomlVal::Array(items));
                }
                Some(other) => {
                    return Err(self.err(format!(
                        "expected ',' or ']' in array, found '{}'",
                        char::from(other)
                    )));
                }
                None => return Err(self.err("unterminated array at EOF")),
            }
        }
    }
}

#[derive(Default)]
struct TrackBuilder {
    name: Option<String>,
    instrument: Option<InstrumentPatch>,
    channel: Option<u8>,
    program: Option<u8>,
    volume: f32,
    pan: f32,
    reverb_send: f32,
    delay_send: f32,
    humanize_ms: f32,
    expression: Vec<ControlPoint>,
    filter_swell: Vec<ControlPoint>,
    notes: Vec<NoteEvent>,
}

impl TrackBuilder {
    const fn new_defaults() -> Self {
        Self {
            name: None,
            instrument: None,
            channel: None,
            program: None,
            volume: 0.85,
            pan: 0.0,
            reverb_send: 0.35,
            delay_send: 0.15,
            humanize_ms: 0.0,
            expression: Vec::new(),
            filter_swell: Vec::new(),
            notes: Vec::new(),
        }
    }

    fn finish(self, default_channel: u8) -> Result<ScoreTrack, ScoreError> {
        let name = self.name.ok_or_else(|| ScoreError::MissingField {
            field: "tracks.name".to_owned(),
        })?;
        let instrument = self.instrument.ok_or_else(|| ScoreError::MissingField {
            field: "tracks.instrument".to_owned(),
        })?;
        let channel = self.channel.unwrap_or(match instrument {
            InstrumentPatch::Percussion => 9,
            _ => default_channel,
        });
        let program = self
            .program
            .unwrap_or_else(|| instrument.default_gm_program());
        Ok(ScoreTrack {
            name,
            instrument,
            channel,
            program,
            volume: self.volume,
            pan: self.pan,
            reverb_send: self.reverb_send,
            delay_send: self.delay_send,
            humanize_ms: self.humanize_ms,
            expression: self.expression,
            filter_swell: self.filter_swell,
            notes: self.notes,
        })
    }
}

/// Parses and validates a pure-text TOML score definition.
///
/// # Errors
///
/// Returns [`ScoreError`] on syntax errors, missing required fields, or out-of-range values.
#[allow(clippy::too_many_lines)]
pub fn parse_score_toml(input: &str) -> Result<Score, ScoreError> {
    let mut cursor = TomlCursor::new(input);

    let mut id: Option<String> = None;
    let mut title: Option<String> = None;
    let mut context: Option<MusicContext> = None;
    let mut variant: usize = 0;
    let mut bpm: Option<f32> = None;
    let mut time_signature = TimeSignature::default();
    let mut key = String::from("D Lydian");
    let mut bars: Option<u16> = None;
    let mut mix = ScoreMixConfig::default();

    let mut tracks: Vec<ScoreTrack> = Vec::new();
    let mut current_track: Option<TrackBuilder> = None;
    let mut next_auto_channel: u8 = 0;

    loop {
        cursor.skip_ws_and_comments();
        let Some(next) = cursor.peek() else {
            break;
        };

        if next == b'[' {
            cursor.advance();
            if cursor.peek() != Some(b'[') {
                return Err(cursor.err("only '[[tracks]]' array-of-tables headers are supported"));
            }
            cursor.advance();
            let header = cursor.parse_key()?;
            if header != "tracks" {
                return Err(cursor.err(format!("unknown table '[[{header}]]'")));
            }
            if cursor.advance() != Some(b']') || cursor.advance() != Some(b']') {
                return Err(cursor.err("expected ']]' after '[[tracks'"));
            }
            if let Some(tb) = current_track.take() {
                if next_auto_channel == 9 {
                    next_auto_channel = 10;
                }
                let track = tb.finish(next_auto_channel.min(15))?;
                if track.channel != 9 {
                    next_auto_channel = next_auto_channel.saturating_add(1);
                }
                tracks.push(track);
            }
            current_track = Some(TrackBuilder::new_defaults());
            continue;
        }

        let field = cursor.parse_key()?;
        cursor.skip_inline_ws();
        if cursor.advance() != Some(b'=') {
            return Err(cursor.err(format!("expected '=' after key '{field}'")));
        }
        let val = cursor.parse_value()?;

        if let Some(tb) = current_track.as_mut() {
            match field.as_str() {
                "name" => tb.name = Some(val.as_str("tracks.name")?.to_owned()),
                "instrument" => {
                    tb.instrument = Some(InstrumentPatch::from_name(
                        val.as_str("tracks.instrument")?,
                    )?);
                }
                "channel" => {
                    let ch = val.as_u64("tracks.channel")?;
                    tb.channel = Some(u8::try_from(ch).map_err(|_| ScoreError::Validation {
                        field: "tracks.channel".to_owned(),
                        message: format!("channel {ch} out of range"),
                    })?);
                }
                "program" => {
                    let prog = val.as_u64("tracks.program")?;
                    tb.program = Some(u8::try_from(prog).map_err(|_| ScoreError::Validation {
                        field: "tracks.program".to_owned(),
                        message: format!("program {prog} out of range"),
                    })?);
                }
                "volume" => tb.volume = val.as_f32("tracks.volume")?,
                "pan" => tb.pan = val.as_f32("tracks.pan")?,
                "reverb_send" => tb.reverb_send = val.as_f32("tracks.reverb_send")?,
                "delay_send" => tb.delay_send = val.as_f32("tracks.delay_send")?,
                "humanize_ms" => tb.humanize_ms = val.as_f32("tracks.humanize_ms")?,
                "expression" => tb.expression = parse_curve_array(&val, "tracks.expression")?,
                "filter_swell" => {
                    tb.filter_swell = parse_curve_array(&val, "tracks.filter_swell")?;
                }
                "notes" => tb.notes = parse_notes_array(&val)?,
                other => {
                    return Err(ScoreError::Validation {
                        field: format!("tracks.{other}"),
                        message: format!("unknown track field '{other}'"),
                    });
                }
            }
        } else {
            match field.as_str() {
                "id" => id = Some(val.as_str("id")?.to_owned()),
                "title" => title = Some(val.as_str("title")?.to_owned()),
                "context" => context = Some(parse_context_name(val.as_str("context")?)?),
                "variant" => {
                    let v = val.as_u64("variant")?;
                    variant = usize::try_from(v).map_err(|_| ScoreError::Validation {
                        field: "variant".to_owned(),
                        message: "variant out of range".to_owned(),
                    })?;
                }
                "bpm" => bpm = Some(val.as_f32("bpm")?),
                "time_signature" => {
                    let arr = val.as_array("time_signature")?;
                    if arr.len() != 2 {
                        return Err(ScoreError::Validation {
                            field: "time_signature".to_owned(),
                            message: "time_signature must have exactly 2 integers [num, den]"
                                .to_owned(),
                        });
                    }
                    let num = u8::try_from(arr[0].as_u64("time_signature[0]")?).map_err(|_| {
                        ScoreError::Validation {
                            field: "time_signature".to_owned(),
                            message: "numerator out of range".to_owned(),
                        }
                    })?;
                    let den = u8::try_from(arr[1].as_u64("time_signature[1]")?).map_err(|_| {
                        ScoreError::Validation {
                            field: "time_signature".to_owned(),
                            message: "denominator out of range".to_owned(),
                        }
                    })?;
                    time_signature = TimeSignature {
                        numerator: num,
                        denominator: den,
                    };
                }
                "key" => val.as_str("key")?.clone_into(&mut key),
                "bars" => {
                    let b = val.as_u64("bars")?;
                    bars = Some(u16::try_from(b).map_err(|_| ScoreError::Validation {
                        field: "bars".to_owned(),
                        message: format!("bars {b} out of range"),
                    })?);
                }
                "reverb_mix" => mix.reverb_mix = val.as_f32("reverb_mix")?,
                "reverb_decay" => mix.reverb_decay = val.as_f32("reverb_decay")?,
                "reverb_damping" => mix.reverb_damping = val.as_f32("reverb_damping")?,
                "delay_mix" => mix.delay_mix = val.as_f32("delay_mix")?,
                "delay_beats" => mix.delay_beats = val.as_f32("delay_beats")?,
                "delay_feedback" => mix.delay_feedback = val.as_f32("delay_feedback")?,
                "master_gain" => mix.master_gain = val.as_f32("master_gain")?,
                other => {
                    return Err(ScoreError::Validation {
                        field: other.to_owned(),
                        message: format!("unknown top-level score field '{other}'"),
                    });
                }
            }
        }
    }

    if let Some(tb) = current_track {
        if next_auto_channel == 9 {
            next_auto_channel = 10;
        }
        tracks.push(tb.finish(next_auto_channel.min(15))?);
    }

    let score = Score {
        id: id.ok_or_else(|| ScoreError::MissingField {
            field: "id".to_owned(),
        })?,
        title: title.ok_or_else(|| ScoreError::MissingField {
            field: "title".to_owned(),
        })?,
        context: context.ok_or_else(|| ScoreError::MissingField {
            field: "context".to_owned(),
        })?,
        variant,
        bpm: bpm.ok_or_else(|| ScoreError::MissingField {
            field: "bpm".to_owned(),
        })?,
        time_signature,
        key,
        bars: bars.ok_or_else(|| ScoreError::MissingField {
            field: "bars".to_owned(),
        })?,
        mix,
        tracks,
    };

    score.validate()?;
    Ok(score)
}

fn parse_curve_array(val: &TomlVal, field: &str) -> Result<Vec<ControlPoint>, ScoreError> {
    let outer = val.as_array(field)?;
    let mut points = Vec::with_capacity(outer.len());
    for (idx, item) in outer.iter().enumerate() {
        let pair = item.as_array(&format!("{field}[{idx}]"))?;
        if pair.len() != 2 {
            return Err(ScoreError::Validation {
                field: format!("{field}[{idx}]"),
                message: "automation point must be [beat, value]".to_owned(),
            });
        }
        points.push(ControlPoint {
            beat: pair[0].as_f32(&format!("{field}[{idx}][0]"))?,
            value: pair[1].as_f32(&format!("{field}[{idx}][1]"))?,
        });
    }
    Ok(points)
}

fn parse_notes_array(val: &TomlVal) -> Result<Vec<NoteEvent>, ScoreError> {
    let outer = val.as_array("tracks.notes")?;
    let mut notes = Vec::with_capacity(outer.len());
    for (idx, item) in outer.iter().enumerate() {
        let tuple = item.as_array(&format!("tracks.notes[{idx}]"))?;
        if tuple.len() != 4 && tuple.len() != 5 {
            return Err(ScoreError::Validation {
                field: format!("tracks.notes[{idx}]"),
                message: "note tuple must be [pitch, start_beat, duration_beats, velocity] or [pitch, start_beat, duration_beats, velocity, micro_offset_ms]".to_owned(),
            });
        }
        let pitch = match &tuple[0] {
            TomlVal::Str(s) => parse_pitch(s)?,
            TomlVal::Int(n) => u8::try_from(*n).ok().filter(|&p| p <= 127).ok_or_else(|| {
                ScoreError::Validation {
                    field: format!("tracks.notes[{idx}][0]"),
                    message: format!("MIDI pitch {n} must be in 0..=127"),
                }
            })?,
            _ => {
                return Err(ScoreError::Validation {
                    field: format!("tracks.notes[{idx}][0]"),
                    message: "note pitch must be a note name string or MIDI integer".to_owned(),
                });
            }
        };
        let start_beat = tuple[1].as_f32(&format!("tracks.notes[{idx}][1]"))?;
        let duration_beats = tuple[2].as_f32(&format!("tracks.notes[{idx}][2]"))?;
        let vel_u64 = tuple[3].as_u64(&format!("tracks.notes[{idx}][3]"))?;
        let velocity = u8::try_from(vel_u64).map_err(|_| ScoreError::Validation {
            field: format!("tracks.notes[{idx}][3]"),
            message: format!("velocity {vel_u64} out of range"),
        })?;
        let micro_offset_ms = if tuple.len() == 5 {
            tuple[4].as_f32(&format!("tracks.notes[{idx}][4]"))?
        } else {
            0.0
        };
        notes.push(NoteEvent {
            pitch,
            start_beat,
            duration_beats,
            velocity,
            micro_offset_ms,
        });
    }
    notes.sort_by(|a, b| {
        a.start_beat
            .total_cmp(&b.start_beat)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });
    Ok(notes)
}

// ============================================================================
// Standard MIDI File (SMF Format 1) Encoder & Decoder
// ============================================================================

#[derive(Debug, Clone)]
struct TimedMidiMsg {
    tick: u32,
    priority: u8,
    bytes: Vec<u8>,
}

/// Encodes a [`Score`] into a valid Standard MIDI File (SMF Format 1, 480 PPQ).
///
/// Track 0 is the conductor track (title, time signature, tempo); tracks `1..=N` carry
/// per-instrument program changes, mixer CCs (volume, pan, reverb, delay), expression/filter
/// automation (CC11, CC74), and note on/off events.
///
/// # Errors
///
/// Returns [`ScoreError`] if `score` fails validation or has too many tracks for SMF.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn encode_smf(score: &Score) -> Result<Vec<u8>, ScoreError> {
    score.validate()?;
    let track_count = u16::try_from(score.tracks.len() + 1)
        .map_err(|_| ScoreError::InvalidMidi("too many tracks for SMF header".to_owned()))?;

    let mut out = Vec::with_capacity(4096);
    // MThd header chunk (Format 1, N+1 tracks, 480 PPQ).
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&track_count.to_be_bytes());
    out.extend_from_slice(&DEFAULT_PPQ.to_be_bytes());

    let ppq_f = f64::from(DEFAULT_PPQ);
    let loop_ticks = (f64::from(score.total_beats()) * ppq_f).round() as u32;

    // Track 0: Conductor / Tempo / Time Signature / Metadata.
    let mut conductor_events: Vec<TimedMidiMsg> = Vec::new();
    conductor_events.push(TimedMidiMsg {
        tick: 0,
        priority: 0,
        bytes: meta_event(0x03, score.title.as_bytes()),
    });
    let meta_tag = format!(
        "cosmos-score:{}:{}:{}:{}",
        score.id,
        context_slug(score.context),
        score.variant,
        score.bars
    );
    conductor_events.push(TimedMidiMsg {
        tick: 0,
        priority: 1,
        bytes: meta_event(0x01, meta_tag.as_bytes()),
    });

    let den_pow: u8 = match score.time_signature.denominator {
        2 => 1,
        8 => 3,
        16 => 4,
        _ => 2,
    };
    conductor_events.push(TimedMidiMsg {
        tick: 0,
        priority: 2,
        bytes: meta_event(0x58, &[score.time_signature.numerator, den_pow, 24, 8]),
    });

    let us_per_quarter =
        ((60_000_000.0_f64 / f64::from(score.bpm)).round() as u32).clamp(1, 0x00FF_FFFF);
    conductor_events.push(TimedMidiMsg {
        tick: 0,
        priority: 3,
        bytes: meta_event(
            0x51,
            &[
                ((us_per_quarter >> 16) & 0xFF) as u8,
                ((us_per_quarter >> 8) & 0xFF) as u8,
                (us_per_quarter & 0xFF) as u8,
            ],
        ),
    });
    write_track_chunk(&mut out, &mut conductor_events, loop_ticks);

    // Instrument tracks 1..=N.
    for track in &score.tracks {
        let ch = track.channel & 0x0F;
        let mut events: Vec<TimedMidiMsg> = Vec::with_capacity(track.notes.len() * 2 + 12);

        events.push(TimedMidiMsg {
            tick: 0,
            priority: 0,
            bytes: meta_event(0x03, track.name.as_bytes()),
        });
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 1,
            bytes: meta_event(
                0x01,
                format!("cosmos-patch:{}", track.instrument.as_name()).as_bytes(),
            ),
        });
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 2,
            bytes: vec![0xC0 | ch, track.program & 0x7F],
        });
        let vol_cc = ((track.volume / 1.5).clamp(0.0, 1.0) * 127.0).round() as u8;
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 3,
            bytes: vec![0xB0 | ch, 7, vol_cc],
        });
        let pan_cc = (f32::midpoint(track.pan.clamp(-1.0, 1.0), 1.0) * 127.0).round() as u8;
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 4,
            bytes: vec![0xB0 | ch, 10, pan_cc],
        });
        let rev_cc = (track.reverb_send.clamp(0.0, 1.0) * 127.0).round() as u8;
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 5,
            bytes: vec![0xB0 | ch, 91, rev_cc],
        });
        let del_cc = (track.delay_send.clamp(0.0, 1.0) * 127.0).round() as u8;
        events.push(TimedMidiMsg {
            tick: 0,
            priority: 6,
            bytes: vec![0xB0 | ch, 94, del_cc],
        });

        for pt in &track.expression {
            let tick = (f64::from(pt.beat) * ppq_f).round() as u32;
            let cc_val = (pt.value.clamp(0.0, 1.0) * 127.0).round() as u8;
            events.push(TimedMidiMsg {
                tick,
                priority: 7,
                bytes: vec![0xB0 | ch, 11, cc_val],
            });
        }
        for pt in &track.filter_swell {
            let tick = (f64::from(pt.beat) * ppq_f).round() as u32;
            let cc_val = (pt.value.clamp(0.0, 1.0) * 127.0).round() as u8;
            events.push(TimedMidiMsg {
                tick,
                priority: 8,
                bytes: vec![0xB0 | ch, 74, cc_val],
            });
        }

        for note in &track.notes {
            let on_tick = (f64::from(note.start_beat) * ppq_f).round() as u32;
            let dur_ticks = ((f64::from(note.duration_beats) * ppq_f).round() as u32).max(1);
            let off_tick = on_tick.saturating_add(dur_ticks);
            // Note-off has priority 10, note-on has priority 12 so coinciding off+on
            // on the same pitch always releases cleanly before re-triggering.
            events.push(TimedMidiMsg {
                tick: on_tick,
                priority: 12,
                bytes: vec![0x90 | ch, note.pitch & 0x7F, note.velocity & 0x7F],
            });
            events.push(TimedMidiMsg {
                tick: off_tick,
                priority: 10,
                bytes: vec![0x80 | ch, note.pitch & 0x7F, 0],
            });
        }

        write_track_chunk(&mut out, &mut events, loop_ticks);
    }

    Ok(out)
}

fn write_track_chunk(out: &mut Vec<u8>, events: &mut [TimedMidiMsg], end_tick: u32) {
    events.sort_by_key(|e| (e.tick, e.priority));

    let mut body = Vec::with_capacity(events.len() * 6 + 8);
    let mut prev_tick = 0u32;
    for ev in events.iter() {
        let delta = ev.tick.saturating_sub(prev_tick);
        write_vlq(&mut body, delta);
        body.extend_from_slice(&ev.bytes);
        prev_tick = ev.tick;
    }

    let tail_delta = end_tick.saturating_sub(prev_tick);
    write_vlq(&mut body, tail_delta);
    body.extend_from_slice(&[0xFF, 0x2F, 0x00]);

    out.extend_from_slice(b"MTrk");
    let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&body);
}

fn meta_event(meta_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(payload.len() + 6);
    bytes.push(0xFF);
    bytes.push(meta_type);
    let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    write_vlq(&mut bytes, len);
    bytes.extend_from_slice(payload);
    bytes
}

fn write_vlq(out: &mut Vec<u8>, mut value: u32) {
    let mut buf = [0u8; 5];
    let mut count = 0usize;
    buf[count] = (value & 0x7F) as u8;
    count += 1;
    value >>= 7;
    while value > 0 {
        buf[count] = ((value & 0x7F) as u8) | 0x80;
        count += 1;
        value >>= 7;
    }
    for i in (0..count).rev() {
        out.push(buf[i]);
    }
}

/// Decodes a Standard MIDI File (SMF Format 0 or Format 1) into a playable [`Score`].
///
/// # Errors
///
/// Returns [`ScoreError::InvalidMidi`] if the byte stream is malformed or unsupported,
/// or [`ScoreError::Validation`] if the resulting score fails validation.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn decode_smf(bytes: &[u8]) -> Result<Score, ScoreError> {
    if bytes.len() < 14 || &bytes[0..4] != b"MThd" {
        return Err(ScoreError::InvalidMidi(
            "missing MThd header chunk".to_owned(),
        ));
    }
    let header_len = read_u32_be(bytes, 4)?;
    if header_len < 6 {
        return Err(ScoreError::InvalidMidi(format!(
            "MThd length {header_len} < 6"
        )));
    }
    let format = read_u16_be(bytes, 8)?;
    if format > 1 {
        return Err(ScoreError::InvalidMidi(format!(
            "unsupported SMF format {format} (only Format 0 and 1 are supported)"
        )));
    }
    let num_tracks = usize::from(read_u16_be(bytes, 10)?);
    let division = read_u16_be(bytes, 12)?;
    if division == 0 || (division & 0x8000) != 0 {
        return Err(ScoreError::InvalidMidi(
            "SMPTE timecode division is not supported; expected musical PPQ".to_owned(),
        ));
    }
    let ppq = f32::from(division);

    let mut pos = 8usize + usize::try_from(header_len).unwrap_or(6);
    let mut title = String::from("Imported MIDI");
    let mut id = String::from("imported_midi");
    let mut context = MusicContext::Peaceful;
    let mut variant = 0usize;
    let mut explicit_bars: Option<u16> = None;
    let mut bpm = 120.0_f32;
    let mut time_signature = TimeSignature::default();
    let mut max_tick = 0u32;
    let mut tracks: Vec<ScoreTrack> = Vec::new();

    for track_idx in 0..num_tracks {
        if pos + 8 > bytes.len() || &bytes[pos..pos + 4] != b"MTrk" {
            return Err(ScoreError::InvalidMidi(format!(
                "missing MTrk header for track {track_idx}"
            )));
        }
        let chunk_len = usize::try_from(read_u32_be(bytes, pos + 4)?)
            .map_err(|_| ScoreError::InvalidMidi("track chunk length overflow".to_owned()))?;
        pos += 8;
        if pos + chunk_len > bytes.len() {
            return Err(ScoreError::InvalidMidi(format!(
                "truncated MTrk chunk for track {track_idx}"
            )));
        }
        let chunk = &bytes[pos..pos + chunk_len];
        pos += chunk_len;

        let mut cpos = 0usize;
        let mut tick = 0u32;
        let mut running_status: Option<u8> = None;

        let mut track_name: Option<String> = None;
        let mut explicit_patch: Option<InstrumentPatch> = None;
        let mut track_channel: Option<u8> = None;
        let mut program: u8 = 0;
        let mut volume = 0.85_f32;
        let mut pan = 0.0_f32;
        let mut reverb_send = 0.35_f32;
        let mut delay_send = 0.15_f32;
        let mut expression: Vec<ControlPoint> = Vec::new();
        let mut filter_swell: Vec<ControlPoint> = Vec::new();
        let mut notes: Vec<NoteEvent> = Vec::new();
        // Active notes keyed by (channel, pitch) -> stack of (start_tick, velocity).
        let mut active: Vec<((u8, u8), u32, u8)> = Vec::new();

        while cpos < chunk.len() {
            let delta = read_vlq(chunk, &mut cpos)?;
            tick = tick.saturating_add(delta);
            max_tick = max_tick.max(tick);

            if cpos >= chunk.len() {
                break;
            }
            let first = chunk[cpos];
            let status = if first >= 0x80 {
                cpos += 1;
                if first < 0xF0 {
                    running_status = Some(first);
                }
                first
            } else if let Some(rs) = running_status {
                rs
            } else {
                return Err(ScoreError::InvalidMidi(
                    "data byte encountered without running status".to_owned(),
                ));
            };

            match status {
                0xFF => {
                    if cpos >= chunk.len() {
                        return Err(ScoreError::InvalidMidi("truncated meta event".to_owned()));
                    }
                    let meta_type = chunk[cpos];
                    cpos += 1;
                    let len = usize::try_from(read_vlq(chunk, &mut cpos)?).map_err(|_| {
                        ScoreError::InvalidMidi("meta event length overflow".to_owned())
                    })?;
                    if cpos + len > chunk.len() {
                        return Err(ScoreError::InvalidMidi(
                            "truncated meta event payload".to_owned(),
                        ));
                    }
                    let data = &chunk[cpos..cpos + len];
                    cpos += len;

                    match meta_type {
                        0x01 => {
                            if let Ok(text) = std::str::from_utf8(data) {
                                if let Some(rest) = text.strip_prefix("cosmos-score:") {
                                    let parts: Vec<&str> = rest.split(':').collect();
                                    if parts.len() == 4 {
                                        parts[0].clone_into(&mut id);
                                        if let Ok(c) = parse_context_name(parts[1]) {
                                            context = c;
                                        }
                                        if let Ok(v) = parts[2].parse::<usize>() {
                                            variant = v;
                                        }
                                        if let Ok(b) = parts[3].parse::<u16>() {
                                            explicit_bars = Some(b);
                                        }
                                    }
                                } else if let Some(patch_name) = text.strip_prefix("cosmos-patch:")
                                    && let Ok(patch) = InstrumentPatch::from_name(patch_name)
                                {
                                    explicit_patch = Some(patch);
                                }
                            }
                        }
                        0x03 => {
                            if let Ok(name) = std::str::from_utf8(data) {
                                if track_idx == 0 && format == 1 {
                                    name.clone_into(&mut title);
                                } else {
                                    track_name = Some(name.to_owned());
                                }
                            }
                        }
                        0x2F => break,
                        0x51 if data.len() == 3 => {
                            let us = (u32::from(data[0]) << 16)
                                | (u32::from(data[1]) << 8)
                                | u32::from(data[2]);
                            if us > 0 {
                                bpm = (60_000_000.0_f64 / f64::from(us)) as f32;
                            }
                        }
                        0x58 if data.len() >= 2 => {
                            let num = data[0].clamp(1, 16);
                            let den = 1u8.checked_shl(u32::from(data[1])).unwrap_or(4);
                            if matches!(den, 2 | 4 | 8 | 16) {
                                time_signature = TimeSignature {
                                    numerator: num,
                                    denominator: den,
                                };
                            }
                        }
                        _ => {}
                    }
                }
                0xF0 | 0xF7 => {
                    let len = usize::try_from(read_vlq(chunk, &mut cpos)?)
                        .map_err(|_| ScoreError::InvalidMidi("SysEx length overflow".to_owned()))?;
                    if cpos + len > chunk.len() {
                        return Err(ScoreError::InvalidMidi("truncated SysEx event".to_owned()));
                    }
                    cpos += len;
                }
                0x80..=0xEF => {
                    let msg_type = status & 0xF0;
                    let ch = status & 0x0F;
                    let data_len = match msg_type {
                        0xC0 | 0xD0 => 1usize,
                        _ => 2usize,
                    };
                    if cpos + data_len > chunk.len() {
                        return Err(ScoreError::InvalidMidi(
                            "truncated channel voice message".to_owned(),
                        ));
                    }
                    let d1 = chunk[cpos];
                    let d2 = if data_len == 2 { chunk[cpos + 1] } else { 0 };
                    cpos += data_len;

                    if track_channel.is_none() {
                        track_channel = Some(ch);
                    }

                    match msg_type {
                        0x90 if d2 > 0 => {
                            active.push(((ch, d1 & 0x7F), tick, d2 & 0x7F));
                        }
                        0x80 | 0x90 => {
                            let pitch = d1 & 0x7F;
                            if let Some(idx) = active.iter().position(|(k, _, _)| *k == (ch, pitch))
                            {
                                let (_, start_tick, vel) = active.remove(idx);
                                let dur_ticks = tick.saturating_sub(start_tick).max(1);
                                notes.push(NoteEvent {
                                    pitch,
                                    start_beat: start_tick as f32 / ppq,
                                    duration_beats: dur_ticks as f32 / ppq,
                                    velocity: vel,
                                    micro_offset_ms: 0.0,
                                });
                            }
                        }
                        0xC0 => {
                            program = d1 & 0x7F;
                        }
                        0xB0 => {
                            let val_norm = f32::from(d2 & 0x7F) / 127.0;
                            match d1 & 0x7F {
                                7 => volume = val_norm * 1.5,
                                10 => pan = val_norm.mul_add(2.0, -1.0),
                                11 => expression.push(ControlPoint {
                                    beat: tick as f32 / ppq,
                                    value: val_norm,
                                }),
                                74 => filter_swell.push(ControlPoint {
                                    beat: tick as f32 / ppq,
                                    value: val_norm,
                                }),
                                91 => reverb_send = val_norm,
                                94 => delay_send = val_norm,
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                _ => {
                    return Err(ScoreError::InvalidMidi(format!(
                        "unexpected status byte 0x{status:02X}"
                    )));
                }
            }
        }

        // Close any still-held notes at the end of the track.
        for ((_, pitch), start_tick, vel) in active {
            let dur_ticks = tick.saturating_sub(start_tick).max(1);
            notes.push(NoteEvent {
                pitch,
                start_beat: start_tick as f32 / ppq,
                duration_beats: dur_ticks as f32 / ppq,
                velocity: vel,
                micro_offset_ms: 0.0,
            });
        }

        if !notes.is_empty() {
            notes.sort_by(|a, b| {
                a.start_beat
                    .total_cmp(&b.start_beat)
                    .then_with(|| a.pitch.cmp(&b.pitch))
            });
            let ch = track_channel.unwrap_or(0);
            let instrument =
                explicit_patch.unwrap_or_else(|| InstrumentPatch::from_midi_program(ch, program));
            tracks.push(ScoreTrack {
                name: track_name.unwrap_or_else(|| format!("Track {track_idx}")),
                instrument,
                channel: ch,
                program,
                volume: volume.clamp(0.0, 2.0),
                pan: pan.clamp(-1.0, 1.0),
                reverb_send: reverb_send.clamp(0.0, 1.0),
                delay_send: delay_send.clamp(0.0, 1.0),
                humanize_ms: 0.0,
                expression,
                filter_swell,
                notes,
            });
        }
    }

    let beats_per_bar = time_signature.quarter_beats_per_bar();
    let max_note_start = tracks
        .iter()
        .flat_map(|t| t.notes.iter())
        .map(|n| n.start_beat)
        .fold(0.0_f32, f32::max);
    let computed_beats = (max_tick as f32 / ppq).max(max_note_start + 0.25);
    let computed_bars = ((computed_beats / beats_per_bar).ceil() as u16).max(1);
    let bars = explicit_bars.unwrap_or(computed_bars).max(1);

    let total_beats = f32::from(bars) * beats_per_bar;
    for track in &mut tracks {
        for note in &mut track.notes {
            if note.start_beat >= total_beats {
                note.start_beat = note.start_beat.rem_euclid(total_beats);
            }
            if note.duration_beats > total_beats {
                note.duration_beats = total_beats;
            }
        }
        track.expression.retain(|p| p.beat <= total_beats);
        track.filter_swell.retain(|p| p.beat <= total_beats);
    }

    let score = Score {
        id,
        title,
        context,
        variant,
        bpm: bpm.clamp(MIN_BPM, MAX_BPM),
        time_signature,
        key: String::from("Imported"),
        bars,
        mix: ScoreMixConfig::default(),
        tracks,
    };
    score.validate()?;
    Ok(score)
}

fn read_u16_be(bytes: &[u8], offset: usize) -> Result<u16, ScoreError> {
    if offset + 2 > bytes.len() {
        return Err(ScoreError::InvalidMidi(
            "unexpected EOF reading u16".to_owned(),
        ));
    }
    Ok(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]))
}

fn read_u32_be(bytes: &[u8], offset: usize) -> Result<u32, ScoreError> {
    if offset + 4 > bytes.len() {
        return Err(ScoreError::InvalidMidi(
            "unexpected EOF reading u32".to_owned(),
        ));
    }
    Ok(u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]))
}

fn read_vlq(bytes: &[u8], pos: &mut usize) -> Result<u32, ScoreError> {
    let mut val = 0u32;
    for _ in 0..4 {
        if *pos >= bytes.len() {
            return Err(ScoreError::InvalidMidi(
                "unexpected EOF inside VLQ".to_owned(),
            ));
        }
        let b = bytes[*pos];
        *pos += 1;
        val = (val << 7) | u32::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err(ScoreError::InvalidMidi("VLQ exceeds 4 bytes".to_owned()))
}

const fn context_slug(ctx: MusicContext) -> &'static str {
    match ctx {
        MusicContext::Peaceful => "peaceful",
        MusicContext::Underground => "underground",
        MusicContext::Space => "space",
        MusicContext::Combat => "combat",
        MusicContext::Industrial => "industrial",
        MusicContext::Discovery => "discovery",
    }
}

impl fmt::Display for InstrumentPatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_TOML: &str = r#"
id = "test_piece"
title = "Test Piece"
context = "peaceful"
variant = 0
bpm = 96.0
time_signature = [4, 4]
key = "D Lydian"
bars = 2
reverb_mix = 0.32
delay_mix = 0.14

[[tracks]]
name = "Felt Piano"
instrument = "felt_piano"
channel = 0
volume = 0.9
pan = -0.15
reverb_send = 0.45
delay_send = 0.2
expression = [[0.0, 0.8], [4.0, 1.0]]
filter_swell = [[0.0, 0.6], [8.0, 0.9]]
notes = [
    ["D4", 0.0, 1.5, 84],
    ["F#4", 1.5, 0.5, 76],
    ["A4", 2.0, 2.0, 90],
    [73, 4.0, 4.0, 88],
]

[[tracks]]
name = "Drums"
instrument = "percussion"
volume = 0.7
notes = [
    ["kick", 0.0, 0.5, 100],
    ["snare", 2.0, 0.5, 92],
    ["hat_closed", 3.0, 0.25, 65],
]
"#;

    #[test]
    fn pitch_parsing_covers_notes_accidentals_and_drums() {
        assert_eq!(parse_pitch("C4").unwrap(), 60);
        assert_eq!(parse_pitch("A4").unwrap(), 69);
        assert_eq!(parse_pitch("D4").unwrap(), 62);
        assert_eq!(parse_pitch("F#4").unwrap(), 66);
        assert_eq!(parse_pitch("Bb3").unwrap(), 58);
        assert_eq!(parse_pitch("62").unwrap(), 62);
        assert_eq!(parse_pitch("kick").unwrap(), 36);
        assert_eq!(parse_pitch("snare").unwrap(), 38);
        assert_eq!(parse_pitch("taiko").unwrap(), 41);
        assert!(parse_pitch("Z4").is_err());
        assert!(parse_pitch("128").is_err());
    }

    #[test]
    fn toml_parse_and_smf_roundtrip_preserves_notes_and_tempo() {
        let score = parse_score_toml(MINI_TOML).expect("valid score TOML");
        assert_eq!(score.id, "test_piece");
        assert_eq!(score.tracks.len(), 2);
        assert_eq!(score.tracks[0].notes.len(), 4);
        assert_eq!(score.tracks[1].channel, 9);

        let midi_bytes = encode_smf(&score).expect("encode SMF Format 1");
        assert_eq!(&midi_bytes[0..4], b"MThd");

        let decoded = decode_smf(&midi_bytes).expect("decode SMF Format 1");
        assert_eq!(decoded.id, score.id);
        assert_eq!(decoded.title, score.title);
        assert_eq!(decoded.context, score.context);
        assert_eq!(decoded.bars, score.bars);
        assert!((decoded.bpm - score.bpm).abs() < 0.05);
        assert_eq!(decoded.time_signature, score.time_signature);
        assert_eq!(decoded.tracks.len(), score.tracks.len());

        for (orig, dec) in score.tracks.iter().zip(decoded.tracks.iter()) {
            assert_eq!(orig.instrument, dec.instrument);
            assert_eq!(orig.channel, dec.channel);
            assert_eq!(orig.notes.len(), dec.notes.len());
            for (n0, n1) in orig.notes.iter().zip(dec.notes.iter()) {
                assert_eq!(n0.pitch, n1.pitch);
                assert_eq!(n0.velocity, n1.velocity);
                assert!((n0.start_beat - n1.start_beat).abs() < 0.005);
                assert!((n0.duration_beats - n1.duration_beats).abs() < 0.005);
            }
        }
    }

    #[test]
    fn invalid_score_fails_fast_with_typed_error() {
        let bad_bpm = MINI_TOML.replace("bpm = 96.0", "bpm = 500.0");
        assert!(matches!(
            parse_score_toml(&bad_bpm),
            Err(ScoreError::Validation { .. })
        ));

        let bad_pitch = MINI_TOML.replace("\"D4\"", "\"H9\"");
        assert!(matches!(
            parse_score_toml(&bad_pitch),
            Err(ScoreError::Validation { .. })
        ));
    }
}
