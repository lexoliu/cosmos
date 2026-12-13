//! Deterministic procedural sound bank (`StaticSoundData` at 48 kHz stereo).
//!
//! Generates multi-variant sound effects deterministically at runtime without
//! committing binary `.ogg` assets, with optional disk `.ogg` overrides.

use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kira::Frame;
use kira::sound::FromFileError;
use kira::sound::static_sound::{StaticSoundData, StaticSoundSettings};
use rustc_hash::FxHashMap;

/// Output sample rate used by all synthesized sound effects.
pub const SYNTH_SAMPLE_RATE_HZ: u32 = 48_000;

/// Catalogue of game sound identifiers defined by spec 06.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SoundId {
    /// Walking on stone material.
    FootstepStone,
    /// Walking on dirt/grass material.
    FootstepDirt,
    /// Walking on metal material.
    FootstepMetal,
    /// Walking on sand material.
    FootstepSand,
    /// Walking on snow/ice material.
    FootstepSnow,
    /// Walking in shallow water.
    FootstepWater,
    /// Swimming stroke.
    Swim,
    /// Jump impulse.
    Jump,
    /// Soft landing.
    LandSoft,
    /// Hard landing.
    LandHard,
    /// Taking damage.
    Hurt,
    /// Player death.
    Death,
    /// Consuming food.
    Eat,
    /// Low-oxygen heavy breathing loop.
    BreatheHeavy,
    /// Low-HP heartbeat loop.
    Heartbeat,
    /// Mining stone.
    MineStone,
    /// Mining dirt.
    MineDirt,
    /// Mining metal.
    MineMetal,
    /// Mining wood.
    MineWood,
    /// Placing a block.
    PlaceBlock,
    /// Picking up an item.
    ItemPickup,
    /// Tool breaking.
    ToolBreak,
    /// Opening a door.
    DoorOpen,
    /// Closing a door.
    DoorClose,
    /// Opening a chest.
    ChestOpen,
    /// Closing a chest.
    ChestClose,
    /// Outdoor wind loop.
    Wind,
    /// Rain ambience loop.
    Rain,
    /// Distant thunder strike.
    Thunder,
    /// Fire crackle loop.
    FireCrackle,
    /// Lava bubble loop.
    LavaBubble,
    /// Flowing water loop.
    WaterFlow,
    /// Underground cave ambience loop.
    CaveAmbience,
    /// Active furnace loop.
    FurnaceBurn,
    /// Active conveyor belt loop.
    ConveyorHum,
    /// Active motor loop.
    MotorRun,
    /// Piston extension one-shot.
    PistonExtend,
    /// Active generator loop.
    GeneratorHum,
    /// Steam engine hiss loop.
    SteamHiss,
    /// Melee swing.
    SwordSwing,
    /// Melee hit.
    SwordHit,
    /// Projectile fire.
    ArrowFire,
    /// Projectile impact.
    ArrowHit,
    /// Explosive detonation.
    Explosion,
    /// Shield block.
    ShieldBlock,
    /// UI button click.
    UiClick,
    /// UI element hover.
    UiHover,
    /// Achievement unlock chime.
    AchievementUnlock,
    /// Incoming chat notification.
    ChatMessage,
    /// Critical stat warning beep.
    WarningBeep,
    /// Creature or scripted custom sound keyed by hash/id.
    Creature(u32),
}

impl SoundId {
    /// Canonical asset stem name matching spec 06.
    #[must_use]
    pub const fn asset_name(self) -> &'static str {
        match self {
            Self::FootstepStone => "footstep_stone",
            Self::FootstepDirt => "footstep_dirt",
            Self::FootstepMetal => "footstep_metal",
            Self::FootstepSand => "footstep_sand",
            Self::FootstepSnow => "footstep_snow",
            Self::FootstepWater => "footstep_water",
            Self::Swim => "swim",
            Self::Jump => "jump",
            Self::LandSoft => "land_soft",
            Self::LandHard => "land_hard",
            Self::Hurt => "hurt",
            Self::Death => "death",
            Self::Eat => "eat",
            Self::BreatheHeavy => "breathe_heavy",
            Self::Heartbeat => "heartbeat",
            Self::MineStone => "mine_stone",
            Self::MineDirt => "mine_dirt",
            Self::MineMetal => "mine_metal",
            Self::MineWood => "mine_wood",
            Self::PlaceBlock => "place_block",
            Self::ItemPickup => "item_pickup",
            Self::ToolBreak => "tool_break",
            Self::DoorOpen => "door_open",
            Self::DoorClose => "door_close",
            Self::ChestOpen => "chest_open",
            Self::ChestClose => "chest_close",
            Self::Wind => "wind",
            Self::Rain => "rain",
            Self::Thunder => "thunder",
            Self::FireCrackle => "fire_crackle",
            Self::LavaBubble => "lava_bubble",
            Self::WaterFlow => "water_flow",
            Self::CaveAmbience => "cave_ambience",
            Self::FurnaceBurn => "furnace_burn",
            Self::ConveyorHum => "conveyor_hum",
            Self::MotorRun => "motor_run",
            Self::PistonExtend => "piston_extend",
            Self::GeneratorHum => "generator_hum",
            Self::SteamHiss => "steam_hiss",
            Self::SwordSwing => "sword_swing",
            Self::SwordHit => "sword_hit",
            Self::ArrowFire => "arrow_fire",
            Self::ArrowHit => "arrow_hit",
            Self::Explosion => "explosion",
            Self::ShieldBlock => "shield_block",
            Self::UiClick => "ui_click",
            Self::UiHover => "ui_hover",
            Self::AchievementUnlock => "achievement_unlock",
            Self::ChatMessage => "chat_message",
            Self::WarningBeep => "warning_beep",
            Self::Creature(_) => "creature",
        }
    }

    /// Number of distinct variants for this sound.
    #[must_use]
    pub const fn variant_count(self) -> usize {
        match self {
            Self::FootstepStone | Self::FootstepDirt | Self::FootstepMetal | Self::MineStone => 5,
            Self::FootstepSand
            | Self::FootstepSnow
            | Self::FootstepWater
            | Self::Hurt
            | Self::MineDirt
            | Self::MineMetal
            | Self::MineWood => 4,
            Self::Swim
            | Self::Jump
            | Self::LandSoft
            | Self::LandHard
            | Self::Eat
            | Self::PlaceBlock
            | Self::SwordSwing
            | Self::SwordHit
            | Self::Explosion
            | Self::Creature(_) => 3,
            Self::Death
            | Self::BreatheHeavy
            | Self::ItemPickup
            | Self::DoorOpen
            | Self::DoorClose
            | Self::ChestOpen
            | Self::ChestClose
            | Self::ArrowFire
            | Self::ArrowHit
            | Self::ShieldBlock => 2,
            _ => 1,
        }
    }

    /// True if this sound loops seamlessly by default.
    #[must_use]
    pub const fn is_looping(self) -> bool {
        matches!(
            self,
            Self::BreatheHeavy
                | Self::Heartbeat
                | Self::Wind
                | Self::Rain
                | Self::FireCrackle
                | Self::LavaBubble
                | Self::WaterFlow
                | Self::CaveAmbience
                | Self::FurnaceBurn
                | Self::ConveyorHum
                | Self::MotorRun
                | Self::GeneratorHum
                | Self::SteamHiss
        )
    }
}

/// Deterministically selects a variant index in `0..sound.variant_count()` from `seed`.
#[must_use]
pub fn select_variant(sound: SoundId, seed: u64) -> usize {
    let count = sound.variant_count().max(1);
    let mixed = splitmix64(seed ^ u64::from(sound_discriminant(sound)));
    usize::try_from(mixed % (count as u64)).unwrap_or(0)
}

/// Cached bank of deterministic procedural `StaticSoundData` assets.
#[derive(Debug, Default)]
pub struct SoundBank {
    cache: FxHashMap<(SoundId, usize), StaticSoundData>,
    override_dir: Option<PathBuf>,
}

impl SoundBank {
    /// Creates a procedural sound bank with no disk override directory.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a procedural sound bank checking `override_dir` for `<name>_0N.ogg` overrides first.
    #[must_use]
    pub fn with_override_dir(override_dir: impl AsRef<Path>) -> Self {
        Self {
            cache: FxHashMap::default(),
            override_dir: Some(override_dir.as_ref().to_path_buf()),
        }
    }

    /// Retrieves or synthesizes a sound variant deterministically.
    pub fn get_or_synthesize(&mut self, sound: SoundId, variant: usize) -> StaticSoundData {
        let count = sound.variant_count().max(1);
        let idx = variant % count;
        if let Some(existing) = self.cache.get(&(sound, idx)) {
            return existing.clone();
        }

        let data = self
            .try_load_ogg_override(sound, idx)
            .unwrap_or_else(|| synthesize_sound(sound, idx));
        self.cache.insert((sound, idx), data.clone());
        data
    }

    /// Retrieves or synthesizes a sound variant chosen deterministically from `seed`.
    pub fn get_for_seed(&mut self, sound: SoundId, seed: u64) -> StaticSoundData {
        let variant = select_variant(sound, seed);
        self.get_or_synthesize(sound, variant)
    }

    fn try_load_ogg_override(&self, sound: SoundId, variant: usize) -> Option<StaticSoundData> {
        let dir = self.override_dir.as_ref()?;
        let filename = format!("{}_{:02}.ogg", sound.asset_name(), variant + 1);
        let path = dir.join(filename);
        if !path.is_file() {
            return None;
        }
        load_ogg_file(&path).ok()
    }
}

fn load_ogg_file(path: &Path) -> Result<StaticSoundData, FromFileError> {
    StaticSoundData::from_file(path)
}

/// Deterministically synthesizes a 48 kHz stereo `StaticSoundData` for `(sound, variant)`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn synthesize_sound(sound: SoundId, variant: usize) -> StaticSoundData {
    let spec = synth_recipe(sound);
    let seed = splitmix64(
        (u64::from(sound_discriminant(sound)) << 32)
            ^ (variant as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let mut rng = seed;
    let pitch_jitter = next_unit_f32(&mut rng).mul_add(0.12, 0.94);
    let base_freq = spec.base_freq_hz * pitch_jitter;

    let sample_rate = SYNTH_SAMPLE_RATE_HZ;
    let num_frames = ((spec.duration_s * sample_rate as f32).round() as usize).max(256);
    let mut frames = Vec::with_capacity(num_frames);

    let mut phase = 0.0_f32;
    let mut sub_phase = 0.0_f32;
    let mut lp_state = 0.0_f32;
    let alpha =
        (TAU * spec.cutoff_hz / TAU.mul_add(spec.cutoff_hz, sample_rate as f32)).clamp(0.01, 0.99);

    for i in 0..num_frames {
        let t = i as f32 / sample_rate as f32;
        let u = i as f32 / num_frames as f32;

        let env = if spec.looping {
            // Smooth crossfade ends so loops are click-free.
            let fade = 0.05;
            if u < fade {
                u / fade
            } else if u > 1.0 - fade {
                (1.0 - u) / fade
            } else {
                1.0
            }
        } else {
            let attack = (t / spec.attack_s.max(0.001)).min(1.0);
            let decay = (-spec.decay_rate * t).exp();
            attack * decay * (1.0 - u.powi(4))
        };

        let freq = base_freq * spec.pitch_sweep.mul_add(u, 1.0);
        phase = (phase + TAU * freq / sample_rate as f32) % TAU;
        sub_phase = (sub_phase + TAU * (freq * 1.5) / sample_rate as f32) % TAU;

        let tone = sub_phase.sin().mul_add(0.3, phase.sin() * 0.7) * spec.tonal_mix;
        let white = next_unit_f32(&mut rng).mul_add(2.0, -1.0);
        lp_state = alpha.mul_add(white - lp_state, lp_state);
        let noise = lp_state * spec.noise_mix;

        let pulse = if matches!(sound, SoundId::Heartbeat) {
            let beat_phase = (t * 1.6) % 1.0;
            if beat_phase < 0.08 || (0.18..0.25).contains(&beat_phase) {
                1.0
            } else {
                0.05
            }
        } else {
            1.0
        };

        let sample = (tone + noise) * env * pulse * spec.gain;
        let pan_offset = (variant as f32).mul_add(0.05, -0.1).clamp(-0.2, 0.2);
        let left = (sample * (1.0 - pan_offset)).clamp(-0.95, 0.95);
        let right = (sample * (1.0 + pan_offset)).clamp(-0.95, 0.95);
        frames.push(Frame::new(left, right));
    }

    let mut settings = StaticSoundSettings::new();
    if spec.looping {
        settings = settings.loop_region(0.0..);
    }

    StaticSoundData {
        sample_rate,
        frames: Arc::from(frames),
        settings,
        slice: None,
    }
}

#[derive(Debug, Clone, Copy)]
struct SynthRecipe {
    duration_s: f32,
    base_freq_hz: f32,
    pitch_sweep: f32,
    tonal_mix: f32,
    noise_mix: f32,
    cutoff_hz: f32,
    attack_s: f32,
    decay_rate: f32,
    gain: f32,
    looping: bool,
}

impl SynthRecipe {
    #[allow(clippy::too_many_arguments)]
    const fn new(
        duration_s: f32,
        base_freq_hz: f32,
        pitch_sweep: f32,
        tonal_mix: f32,
        noise_mix: f32,
        cutoff_hz: f32,
        attack_s: f32,
        decay_rate: f32,
        gain: f32,
        looping: bool,
    ) -> Self {
        Self {
            duration_s,
            base_freq_hz,
            pitch_sweep,
            tonal_mix,
            noise_mix,
            cutoff_hz,
            attack_s,
            decay_rate,
            gain,
            looping,
        }
    }
}

const fn synth_recipe(sound: SoundId) -> SynthRecipe {
    let looping = sound.is_looping();
    match sound {
        SoundId::FootstepStone => SynthRecipe::new(
            0.12, 160.0, -0.35, 0.35, 0.65, 2400.0, 0.002, 28.0, 0.45, looping,
        ),
        SoundId::FootstepDirt | SoundId::MineDirt => SynthRecipe::new(
            0.15, 110.0, -0.25, 0.2, 0.8, 1200.0, 0.004, 20.0, 0.4, looping,
        ),
        SoundId::FootstepMetal | SoundId::MineMetal | SoundId::ShieldBlock => SynthRecipe::new(
            0.22, 520.0, -0.1, 0.75, 0.25, 5000.0, 0.001, 16.0, 0.45, looping,
        ),
        SoundId::FootstepSand | SoundId::FootstepSnow => SynthRecipe::new(
            0.16, 220.0, -0.15, 0.1, 0.9, 3200.0, 0.008, 18.0, 0.35, looping,
        ),
        SoundId::FootstepWater | SoundId::Swim | SoundId::WaterFlow => SynthRecipe::new(
            if looping { 1.5 } else { 0.28 },
            240.0,
            0.1,
            0.15,
            0.85,
            1400.0,
            0.015,
            9.0,
            0.38,
            looping,
        ),
        SoundId::Jump | SoundId::LandSoft | SoundId::LandHard => SynthRecipe::new(
            0.18, 130.0, -0.45, 0.55, 0.45, 1600.0, 0.003, 18.0, 0.5, looping,
        ),
        SoundId::Explosion | SoundId::Thunder => SynthRecipe::new(
            0.85, 65.0, -0.6, 0.35, 0.75, 600.0, 0.004, 4.0, 0.75, looping,
        ),
        SoundId::UiClick | SoundId::UiHover | SoundId::ChatMessage => SynthRecipe::new(
            0.07, 880.0, 0.15, 0.9, 0.05, 6000.0, 0.001, 45.0, 0.35, looping,
        ),
        SoundId::AchievementUnlock | SoundId::ItemPickup => SynthRecipe::new(
            0.35, 660.0, 0.5, 0.95, 0.02, 8000.0, 0.005, 7.0, 0.4, looping,
        ),
        SoundId::WarningBeep => SynthRecipe::new(
            0.25, 1040.0, 0.0, 0.95, 0.05, 8000.0, 0.002, 8.0, 0.45, looping,
        ),
        SoundId::Heartbeat => {
            SynthRecipe::new(1.25, 55.0, -0.2, 0.9, 0.1, 240.0, 0.01, 4.0, 0.55, true)
        }
        _ if looping => SynthRecipe::new(1.5, 110.0, 0.0, 0.4, 0.6, 1200.0, 0.02, 1.0, 0.35, true),
        _ => SynthRecipe::new(
            0.2, 240.0, -0.2, 0.5, 0.5, 2600.0, 0.003, 14.0, 0.45, looping,
        ),
    }
}

const fn sound_discriminant(sound: SoundId) -> u32 {
    match sound {
        SoundId::FootstepStone => 1,
        SoundId::FootstepDirt => 2,
        SoundId::FootstepMetal => 3,
        SoundId::FootstepSand => 4,
        SoundId::FootstepSnow => 5,
        SoundId::FootstepWater => 6,
        SoundId::Swim => 7,
        SoundId::Jump => 8,
        SoundId::LandSoft => 9,
        SoundId::LandHard => 10,
        SoundId::Hurt => 11,
        SoundId::Death => 12,
        SoundId::Eat => 13,
        SoundId::BreatheHeavy => 14,
        SoundId::Heartbeat => 15,
        SoundId::MineStone => 16,
        SoundId::MineDirt => 17,
        SoundId::MineMetal => 18,
        SoundId::MineWood => 19,
        SoundId::PlaceBlock => 20,
        SoundId::ItemPickup => 21,
        SoundId::ToolBreak => 22,
        SoundId::DoorOpen => 23,
        SoundId::DoorClose => 24,
        SoundId::ChestOpen => 25,
        SoundId::ChestClose => 26,
        SoundId::Wind => 27,
        SoundId::Rain => 28,
        SoundId::Thunder => 29,
        SoundId::FireCrackle => 30,
        SoundId::LavaBubble => 31,
        SoundId::WaterFlow => 32,
        SoundId::CaveAmbience => 33,
        SoundId::FurnaceBurn => 34,
        SoundId::ConveyorHum => 35,
        SoundId::MotorRun => 36,
        SoundId::PistonExtend => 37,
        SoundId::GeneratorHum => 38,
        SoundId::SteamHiss => 39,
        SoundId::SwordSwing => 40,
        SoundId::SwordHit => 41,
        SoundId::ArrowFire => 42,
        SoundId::ArrowHit => 43,
        SoundId::Explosion => 44,
        SoundId::ShieldBlock => 45,
        SoundId::UiClick => 46,
        SoundId::UiHover => 47,
        SoundId::AchievementUnlock => 48,
        SoundId::ChatMessage => 49,
        SoundId::WarningBeep => 50,
        SoundId::Creature(id) => 10_000 + id,
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[allow(clippy::cast_precision_loss)]
fn next_unit_f32(state: &mut u64) -> f32 {
    *state = splitmix64(*state);
    ((*state >> 40) as f32) / ((1u64 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::{SoundBank, SoundId, select_variant, synthesize_sound};

    #[test]
    fn procedural_synthesis_is_deterministic_and_non_empty() {
        let a = synthesize_sound(SoundId::FootstepStone, 0);
        let b = synthesize_sound(SoundId::FootstepStone, 0);
        let c = synthesize_sound(SoundId::FootstepStone, 1);

        assert_eq!(a.frames, b.frames);
        assert_ne!(a.frames, c.frames);
        assert!(!a.frames.is_empty());
        assert!(
            synthesize_sound(SoundId::Wind, 0)
                .settings
                .loop_region
                .is_some()
        );
    }

    #[test]
    fn sound_bank_caches_and_selects_variants_deterministically() {
        let mut bank = SoundBank::new();
        let v1 = select_variant(SoundId::MineStone, 42);
        let v2 = select_variant(SoundId::MineStone, 42);
        assert_eq!(v1, v2);
        assert!(v1 < SoundId::MineStone.variant_count());

        let s1 = bank.get_for_seed(SoundId::MineStone, 42);
        let s2 = bank.get_for_seed(SoundId::MineStone, 42);
        assert_eq!(s1.frames.len(), s2.frames.len());
    }
}
