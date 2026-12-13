//! Adaptive horizontal stem music system (`MusicManager`) per spec 06.
//!
//! Multiple procedural stems synthesized from pure-text multi-track musical scores
//! (`assets/audio/scores/*.toml`) play concurrently and crossfade smoothly based on
//! `MusicContext`: normal transitions use a 3.0 s crossfade, combat triggers an
//! immediate 0.5 s fade-in and holds for 10.0 s after threat elimination, and active
//! voice communication ducks music volume cleanly.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings};
use kira::track::TrackHandle;
use kira::{Decibels, Tween};

use crate::midi::{Score, ScoreError, parse_score_toml};
use crate::synth::{RenderConfig, render_score};

/// Standard crossfade duration between non-combat music contexts (seconds).
pub const NORMAL_MUSIC_CROSSFADE_S: f32 = 3.0;

/// Fast fade-in duration when entering `MusicContext::Combat` (seconds).
pub const COMBAT_FADE_IN_S: f32 = 0.5;

/// Hold time after the last threat clears before exiting combat music (seconds).
pub const COMBAT_EXIT_HOLD_S: f32 = 10.0;

/// Gain multiplier applied to music while voice communication is active.
pub const VOICE_DUCK_GAIN: f32 = 0.45;

/// Number of distinct composed musical variants shipped per [`MusicContext`].
pub const VARIANTS_PER_CONTEXT: usize = 2;

const EMBEDDED_SCORES: [[&str; VARIANTS_PER_CONTEXT]; 6] = [
    [
        include_str!("../../assets/audio/scores/peaceful_01.toml"),
        include_str!("../../assets/audio/scores/peaceful_02.toml"),
    ],
    [
        include_str!("../../assets/audio/scores/underground_01.toml"),
        include_str!("../../assets/audio/scores/underground_02.toml"),
    ],
    [
        include_str!("../../assets/audio/scores/space_01.toml"),
        include_str!("../../assets/audio/scores/space_02.toml"),
    ],
    [
        include_str!("../../assets/audio/scores/combat_01.toml"),
        include_str!("../../assets/audio/scores/combat_02.toml"),
    ],
    [
        include_str!("../../assets/audio/scores/industrial_01.toml"),
        include_str!("../../assets/audio/scores/industrial_02.toml"),
    ],
    [
        include_str!("../../assets/audio/scores/discovery_01.toml"),
        include_str!("../../assets/audio/scores/discovery_02.toml"),
    ],
];

/// Process-wide cache of synthesized looping stems indexed by `context.index() * 2 + variant`.
static STEM_CACHE: [OnceLock<StaticSoundData>; 12] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

/// Adaptive music contexts defined by spec 06.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MusicContext {
    /// Exploring surface, building, farming.
    Peaceful,
    /// Caves and underground exploration.
    Underground,
    /// Space, zero-g, orbital flight.
    Space,
    /// Hostile creature nearby or `PvP` combat.
    Combat,
    /// Inside factory, near active machines.
    Industrial,
    /// Entering a new biome, finding a POI, or first planet visit.
    Discovery,
}

impl MusicContext {
    /// All six music contexts in canonical stem order.
    pub const ALL: [Self; 6] = [
        Self::Peaceful,
        Self::Underground,
        Self::Space,
        Self::Combat,
        Self::Industrial,
        Self::Discovery,
    ];

    /// Canonical index in `0..6`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Peaceful => 0,
            Self::Underground => 1,
            Self::Space => 2,
            Self::Combat => 3,
            Self::Industrial => 4,
            Self::Discovery => 5,
        }
    }
}

/// Per-tick game state snapshot driving `MusicManager`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicStateSnapshot {
    /// Player's baseline environmental context.
    pub context: MusicContext,
    /// True while an active combat threat is present.
    pub threat_detected: bool,
    /// True while local or incoming voice audio is active (triggers music ducking).
    pub voice_active: bool,
    /// Master music volume setting (`0.0..=1.0`).
    pub master_music_gain: f32,
    /// Deterministic seed for weighted track/variant selection.
    pub selection_seed: u64,
}

impl Default for MusicStateSnapshot {
    fn default() -> Self {
        Self {
            context: MusicContext::Peaceful,
            threat_detected: false,
            voice_active: false,
            master_music_gain: 1.0,
            selection_seed: 0,
        }
    }
}

/// Manages horizontal stem crossfading, combat hysteresis, voice ducking, and Kira music stems.
pub struct MusicManager {
    active_context: MusicContext,
    combat_hold_remaining_s: f32,
    stem_gains: [f32; 6],
    last_variant_per_context: [Option<usize>; 6],
    master_music_gain: f32,
    voice_ducking: bool,
    stem_handles: Option<[StaticSoundHandle; 6]>,
}

impl std::fmt::Debug for MusicManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MusicManager")
            .field("active_context", &self.active_context)
            .field("combat_hold_remaining_s", &self.combat_hold_remaining_s)
            .field("stem_gains", &self.stem_gains)
            .field("last_variant_per_context", &self.last_variant_per_context)
            .field("master_music_gain", &self.master_music_gain)
            .field("voice_ducking", &self.voice_ducking)
            .field("has_kira_handles", &self.stem_handles.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for MusicManager {
    fn default() -> Self {
        Self::new()
    }
}

impl MusicManager {
    /// Creates a headless `MusicManager` starting in `MusicContext::Peaceful`.
    #[must_use]
    pub const fn new() -> Self {
        let mut stem_gains = [0.0; 6];
        stem_gains[MusicContext::Peaceful.index()] = 1.0;
        Self {
            active_context: MusicContext::Peaceful,
            combat_hold_remaining_s: 0.0,
            stem_gains,
            last_variant_per_context: [None; 6],
            master_music_gain: 1.0,
            voice_ducking: false,
            stem_handles: None,
        }
    }

    /// Starts all 6 horizontal music stem loops on `music_track` so crossfades are sample-synced.
    ///
    /// # Errors
    ///
    /// Returns a Kira [`kira::PlaySoundError`] if `music_track` cannot accommodate 6 stems.
    ///
    /// # Panics
    ///
    /// Panics only if internal stem count does not equal 6 (unreachable invariant).
    pub fn attach_kira_track(
        &mut self,
        music_track: &mut TrackHandle,
        seed: u64,
    ) -> Result<(), kira::PlaySoundError<()>> {
        let mut handles: Vec<StaticSoundHandle> = Vec::with_capacity(6);
        for ctx in MusicContext::ALL {
            let variant = self.select_weighted_variant(ctx, seed);
            let stem = synthesize_music_stem(ctx, variant);
            let mut handle = music_track.play(stem)?;
            let initial_db =
                gain_to_decibels(self.stem_gains[ctx.index()] * self.effective_bus_scale());
            handle.set_volume(initial_db, Tween::default());
            handles.push(handle);
        }
        let array: [StaticSoundHandle; 6] = handles
            .try_into()
            .expect("music manager always spawns exactly 6 stems");
        self.stem_handles = Some(array);
        Ok(())
    }

    /// Currently active music context (accounting for combat hysteresis).
    #[must_use]
    pub const fn active_context(&self) -> MusicContext {
        self.active_context
    }

    /// Current linear gain (`0.0..=1.0`) for each horizontal stem in `MusicContext::ALL` order.
    #[must_use]
    pub const fn stem_gains(&self) -> [f32; 6] {
        self.stem_gains
    }

    /// Remaining hold time (seconds) before combat music fades out after threat clearance.
    #[must_use]
    pub const fn combat_hold_remaining_s(&self) -> f32 {
        self.combat_hold_remaining_s
    }

    /// Effective music bus scale incorporating master music slider and voice ducking.
    #[must_use]
    pub fn effective_bus_scale(&self) -> f32 {
        let duck = if self.voice_ducking {
            VOICE_DUCK_GAIN
        } else {
            1.0
        };
        self.master_music_gain.clamp(0.0, 1.0) * duck
    }

    /// Weighted deterministic track/variant selection for `context` avoiding immediate repeats.
    pub fn select_weighted_variant(&mut self, context: MusicContext, seed: u64) -> usize {
        const WEIGHTS: [u64; VARIANTS_PER_CONTEXT] = [55, 45];
        let last = self.last_variant_per_context[context.index()];
        let mut total_weight = 0u64;
        for (idx, &w) in WEIGHTS.iter().enumerate() {
            if last != Some(idx) {
                total_weight += w;
            }
        }
        let roll = splitmix64(seed ^ ((context.index() as u64) << 16)) % total_weight.max(1);
        let mut acc = 0u64;
        let mut chosen = 0usize;
        for (idx, &w) in WEIGHTS.iter().enumerate() {
            if last == Some(idx) {
                continue;
            }
            acc += w;
            if roll < acc {
                chosen = idx;
                break;
            }
        }
        self.last_variant_per_context[context.index()] = Some(chosen);
        chosen
    }

    /// Advances the music state machine and crossfades stems over `dt_seconds`.
    pub fn update(&mut self, snapshot: MusicStateSnapshot, dt_seconds: f32) {
        let dt = dt_seconds.max(0.0);
        self.master_music_gain = snapshot.master_music_gain.clamp(0.0, 1.0);
        self.voice_ducking = snapshot.voice_active;

        let prev_context = self.active_context;
        if snapshot.threat_detected || snapshot.context == MusicContext::Combat {
            self.active_context = MusicContext::Combat;
            self.combat_hold_remaining_s = COMBAT_EXIT_HOLD_S;
        } else if self.active_context == MusicContext::Combat && self.combat_hold_remaining_s > 0.0
        {
            self.combat_hold_remaining_s = (self.combat_hold_remaining_s - dt).max(0.0);
            if self.combat_hold_remaining_s <= 0.0 {
                self.active_context = snapshot.context;
            }
        } else {
            self.active_context = snapshot.context;
        }

        let fade_duration_s = if self.active_context == MusicContext::Combat
            && prev_context != MusicContext::Combat
        {
            COMBAT_FADE_IN_S
        } else {
            NORMAL_MUSIC_CROSSFADE_S
        };

        let target_idx = self.active_context.index();
        let step = if fade_duration_s <= 0.0 {
            1.0
        } else {
            (dt / fade_duration_s).clamp(0.0, 1.0)
        };

        for (idx, gain) in self.stem_gains.iter_mut().enumerate() {
            let target = if idx == target_idx { 1.0 } else { 0.0 };
            if *gain < target {
                *gain = (*gain + step).min(target);
            } else if *gain > target {
                *gain = (*gain - step).max(target);
            }
        }

        self.apply_kira_volumes(fade_duration_s);
    }

    fn apply_kira_volumes(&mut self, fade_duration_s: f32) {
        let bus_scale = self.effective_bus_scale();
        let Some(handles) = self.stem_handles.as_mut() else {
            return;
        };
        let tween = Tween {
            duration: Duration::from_secs_f32(fade_duration_s.min(0.25)),
            ..Default::default()
        };
        for (idx, handle) in handles.iter_mut().enumerate() {
            let db = gain_to_decibels(self.stem_gains[idx] * bus_scale);
            handle.set_volume(db, tween);
        }
    }
}

/// Returns the embedded pure-text TOML score source for `(context, variant)`.
#[must_use]
pub const fn embedded_score_toml(context: MusicContext, variant: usize) -> &'static str {
    EMBEDDED_SCORES[context.index()][variant % VARIANTS_PER_CONTEXT]
}

/// Loads and validates the composed [`Score`] for `(context, variant)`.
///
/// # Errors
///
/// Returns [`ScoreError`] if the embedded score fails parsing or validation.
pub fn load_score(context: MusicContext, variant: usize) -> Result<Score, ScoreError> {
    parse_score_toml(embedded_score_toml(context, variant))
}

/// Loads and validates all 12 original soundtrack scores (6 contexts × 2 variants).
///
/// # Errors
///
/// Returns the first [`ScoreError`] encountered if any score fails validation.
pub fn all_soundtrack_scores() -> Result<Vec<Score>, ScoreError> {
    let mut scores = Vec::with_capacity(MusicContext::ALL.len() * VARIANTS_PER_CONTEXT);
    for ctx in MusicContext::ALL {
        for variant in 0..VARIANTS_PER_CONTEXT {
            scores.push(load_score(ctx, variant)?);
        }
    }
    Ok(scores)
}

/// Deterministically synthesizes a seamless looping horizontal stem for `(context, variant)`
/// using explicit [`RenderConfig`] settings (uncached).
///
/// # Panics
///
/// Panics only if an embedded soundtrack TOML score fails validation (guarded by unit tests).
#[must_use]
pub fn synthesize_music_stem_with_config(
    context: MusicContext,
    variant: usize,
    config: RenderConfig,
) -> StaticSoundData {
    let score = load_score(context, variant)
        .expect("embedded soundtrack score must parse and validate cleanly");
    let rendered = render_score(&score, config);
    StaticSoundData {
        sample_rate: rendered.sample_rate,
        frames: Arc::from(rendered.frames),
        settings: StaticSoundSettings::new().loop_region(0.0..),
        slice: None,
    }
}

/// Deterministically synthesizes (and caches) a seamless looping horizontal stem for
/// `(context, variant)` from the composed soundtrack score.
#[must_use]
pub fn synthesize_music_stem(context: MusicContext, variant: usize) -> StaticSoundData {
    let v = variant % VARIANTS_PER_CONTEXT;
    let slot = context.index() * VARIANTS_PER_CONTEXT + v;
    STEM_CACHE[slot]
        .get_or_init(|| {
            // Use full 48 kHz studio synthesis in release builds, and 24 kHz in debug unit tests
            // so KiraAudioEngine initialization tests execute quickly while rendering the exact
            // same multi-track musical compositions.
            #[cfg(test)]
            let config = RenderConfig {
                sample_rate: 24_000,
                wrap_tail_seconds: 3.5,
            };
            #[cfg(not(test))]
            let config = RenderConfig::default();

            synthesize_music_stem_with_config(context, v, config)
        })
        .clone()
}

fn gain_to_decibels(gain: f32) -> Decibels {
    if gain <= 1e-4 {
        Decibels::SILENCE
    } else {
        Decibels((20.0 * gain.log10()).clamp(-60.0, 6.0))
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::{
        COMBAT_EXIT_HOLD_S, COMBAT_FADE_IN_S, MusicContext, MusicManager, MusicStateSnapshot,
        NORMAL_MUSIC_CROSSFADE_S, VARIANTS_PER_CONTEXT, VOICE_DUCK_GAIN, all_soundtrack_scores,
        load_score, synthesize_music_stem_with_config,
    };
    use crate::midi::{decode_smf, encode_smf};
    use crate::synth::{RenderConfig, render_score};

    #[test]
    fn combat_fades_in_fast_and_holds_10s_after_threat_clears() {
        let mut manager = MusicManager::new();
        assert_eq!(manager.active_context(), MusicContext::Peaceful);

        manager.update(
            MusicStateSnapshot {
                context: MusicContext::Peaceful,
                threat_detected: true,
                ..MusicStateSnapshot::default()
            },
            COMBAT_FADE_IN_S,
        );
        assert_eq!(manager.active_context(), MusicContext::Combat);
        assert!(manager.stem_gains()[MusicContext::Combat.index()] > 0.99);

        // Threat clears: must hold Combat for 10 seconds before crossfading back.
        manager.update(
            MusicStateSnapshot {
                context: MusicContext::Peaceful,
                threat_detected: false,
                ..MusicStateSnapshot::default()
            },
            5.0,
        );
        assert_eq!(manager.active_context(), MusicContext::Combat);
        assert!((manager.combat_hold_remaining_s() - (COMBAT_EXIT_HOLD_S - 5.0)).abs() < 1e-3);

        manager.update(
            MusicStateSnapshot {
                context: MusicContext::Peaceful,
                threat_detected: false,
                ..MusicStateSnapshot::default()
            },
            5.1,
        );
        assert_eq!(manager.active_context(), MusicContext::Peaceful);

        // Complete 3-second crossfade to Peaceful.
        manager.update(
            MusicStateSnapshot {
                context: MusicContext::Peaceful,
                threat_detected: false,
                ..MusicStateSnapshot::default()
            },
            NORMAL_MUSIC_CROSSFADE_S,
        );
        assert!(manager.stem_gains()[MusicContext::Peaceful.index()] > 0.99);
        assert!(manager.stem_gains()[MusicContext::Combat.index()] < 0.01);
    }

    #[test]
    fn voice_ducks_music_and_variant_selection_avoids_immediate_repeats() {
        let mut manager = MusicManager::new();
        let v1 = manager.select_weighted_variant(MusicContext::Discovery, 123);
        let v2 = manager.select_weighted_variant(MusicContext::Discovery, 123);
        assert_ne!(v1, v2);

        manager.update(
            MusicStateSnapshot {
                voice_active: true,
                master_music_gain: 0.8,
                ..MusicStateSnapshot::default()
            },
            0.1,
        );
        assert!((0.8f32.mul_add(-VOICE_DUCK_GAIN, manager.effective_bus_scale())).abs() < 1e-5);
    }

    #[test]
    fn all_twelve_soundtrack_scores_validate_and_roundtrip_smf() {
        let scores = all_soundtrack_scores().expect("all 12 scores must load and validate");
        assert_eq!(scores.len(), MusicContext::ALL.len() * VARIANTS_PER_CONTEXT);

        for score in &scores {
            let dur = score.duration_seconds();
            assert!(
                (24.0..=48.0).contains(&dur),
                "{} duration {dur:.1}s must be within 24..=48s",
                score.id
            );
            assert!(
                score.tracks.len() >= 4,
                "{} must have rich multi-track orchestration",
                score.id
            );
            assert!(
                score.total_notes() >= 40,
                "{} should contain substantial musical phrasing (found {})",
                score.id,
                score.total_notes()
            );

            let smf = encode_smf(score).expect("SMF encode must succeed");
            let decoded = decode_smf(&smf).expect("SMF decode must succeed");
            assert_eq!(decoded.id, score.id);
            assert_eq!(decoded.context, score.context);
            assert_eq!(decoded.bars, score.bars);
            assert!((decoded.bpm - score.bpm).abs() < 0.05);
            assert_eq!(decoded.tracks.len(), score.tracks.len());
            for (orig, dec) in score.tracks.iter().zip(decoded.tracks.iter()) {
                assert_eq!(
                    orig.notes.len(),
                    dec.notes.len(),
                    "note count mismatch in {}",
                    score.id
                );
                assert_eq!(orig.instrument, dec.instrument);
                for (n0, n1) in orig.notes.iter().zip(dec.notes.iter()) {
                    assert_eq!(n0.pitch, n1.pitch);
                    assert_eq!(n0.velocity, n1.velocity);
                    assert!((n0.start_beat - n1.start_beat).abs() < 0.01);
                    assert!((n0.duration_beats - n1.duration_beats).abs() < 0.01);
                }
            }
        }
    }

    #[test]
    fn rendered_stems_are_bounded_click_free_deterministic_and_distinct() {
        let cfg = RenderConfig {
            sample_rate: 16_000,
            wrap_tail_seconds: 3.0,
        };
        let mut rms_by_context = [0.0_f32; 6];
        for ctx in MusicContext::ALL {
            let score = load_score(ctx, 0).expect("load variant 0");
            let stem = render_score(&score, cfg);
            assert!(stem.peak <= 0.95, "{} peak {} clipped", score.id, stem.peak);
            assert!(stem.rms > 0.04, "{} rms {} too silent", score.id, stem.rms);
            assert!(
                stem.seam_delta < 0.05,
                "{} loop seam jump {} indicates audible click",
                score.id,
                stem.seam_delta
            );
            assert!(
                stem.frames
                    .iter()
                    .all(|f| f.left.is_finite() && f.right.is_finite()),
                "{} produced non-finite samples",
                score.id
            );
            rms_by_context[ctx.index()] = stem.rms;
        }

        // Combat should carry noticeably higher average energy than calm Underground/Space ambience.
        assert!(
            rms_by_context[MusicContext::Combat.index()]
                > rms_by_context[MusicContext::Underground.index()],
            "combat RMS ({}) should exceed underground RMS ({})",
            rms_by_context[MusicContext::Combat.index()],
            rms_by_context[MusicContext::Underground.index()]
        );

        // Determinism check via public Kira wrapper.
        let s1 = synthesize_music_stem_with_config(MusicContext::Peaceful, 0, cfg);
        let s2 = synthesize_music_stem_with_config(MusicContext::Peaceful, 0, cfg);
        assert_eq!(s1.frames.as_ref(), s2.frames.as_ref());
    }
}
