//! Headless spatial voice proximity and acoustic-medium routing (`specs/07`).
//!
//! Pure physical attenuation logic shared by `cosmos-engine` and `cosmos-server`
//! with **zero** dependency on `cosmos-audio`, `kira`, `cpal`, or `opus`.

use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::{MaterialId, STANDARD_ATMOSPHERE_PASCAL, Voxel};

/// Speed of sound in dry sea-level air at 293 K in SI `m/s`.
pub const STANDARD_AIR_SOUND_SPEED_MPS: f32 = 343.0;

/// Speed of sound in liquid water in SI `m/s`.
pub const WATER_SOUND_SPEED_MPS: f32 = 1_480.0;

/// Low-pass cutoff frequency (Hz) applied to underwater voice propagation.
pub const UNDERWATER_LOW_PASS_HZ: u16 = 800;

/// Relative atmospheric density cutoff below which air is treated as thin atmosphere.
pub const THIN_ATMOSPHERE_DENSITY_CUTOFF: f32 = 0.75;

/// Headless acoustic propagation medium around a voice speaker or listener.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VoiceAcousticMedium {
    /// Vacuum: zero sound transmission.
    Vacuum,
    /// Submerged in liquid water (`1480 m/s`, low-passed).
    Underwater,
    /// Rarefied gas atmosphere with density fraction in `[0, 1]`.
    ThinAtmosphere {
        /// Normalized pressure/density relative to standard atmosphere.
        density: f32,
        /// Local speed of sound in SI `m/s`.
        sound_speed: f32,
    },
    /// Full planetary atmosphere.
    Atmosphere {
        /// Local speed of sound in SI `m/s`.
        sound_speed: f32,
    },
}

impl Default for VoiceAcousticMedium {
    fn default() -> Self {
        Self::Atmosphere {
            sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
        }
    }
}

/// Attenuation and spectral effect induced by a [`VoiceAcousticMedium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceMediumEffect {
    /// Linear amplitude gain multiplier.
    pub gain: f32,
    /// Optional low-pass filter cutoff frequency in Hz.
    pub low_pass_hz: Option<u16>,
    /// Speed-of-sound pitch ratio relative to standard air.
    pub pitch_ratio: f32,
}

impl VoiceAcousticMedium {
    /// Returns the local speed of sound in SI `m/s` (`0.0` in vacuum).
    #[must_use]
    pub const fn sound_speed(self) -> f32 {
        match self {
            Self::Vacuum => 0.0,
            Self::Underwater => WATER_SOUND_SPEED_MPS,
            Self::ThinAtmosphere { sound_speed, .. } | Self::Atmosphere { sound_speed } => {
                sound_speed
            }
        }
    }

    /// Computes the linear gain, low-pass cutoff, and pitch ratio of this medium.
    #[must_use]
    pub fn effect(self) -> VoiceMediumEffect {
        match self {
            Self::Vacuum => VoiceMediumEffect {
                gain: 0.0,
                low_pass_hz: Some(0),
                pitch_ratio: 1.0,
            },
            Self::Underwater => VoiceMediumEffect {
                gain: 0.7,
                low_pass_hz: Some(UNDERWATER_LOW_PASS_HZ),
                pitch_ratio: 0.96,
            },
            Self::ThinAtmosphere {
                density,
                sound_speed,
            } => {
                let clamped = density.clamp(0.0, 1.0);
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let cutoff_hz = clamped.mul_add(7_200.0, 800.0) as u16;
                VoiceMediumEffect {
                    gain: clamped,
                    low_pass_hz: Some(cutoff_hz),
                    pitch_ratio: sound_speed / STANDARD_AIR_SOUND_SPEED_MPS,
                }
            }
            Self::Atmosphere { sound_speed } => VoiceMediumEffect {
                gain: 1.0,
                low_pass_hz: None,
                pitch_ratio: sound_speed / STANDARD_AIR_SOUND_SPEED_MPS,
            },
        }
    }
}

/// Classifies the acoustic propagation medium of a voxel cell using SI pressure and water presence.
#[must_use]
pub fn classify_voice_medium(voxel: Voxel, water_material: MaterialId) -> VoiceAcousticMedium {
    if voxel.material == water_material
        || (voxel.fluid_type == water_material && voxel.fluid_level > 0)
    {
        return VoiceAcousticMedium::Underwater;
    }
    let pressure_pa = voxel.pressure_pascal();
    if pressure_pa <= 0.0 {
        return VoiceAcousticMedium::Vacuum;
    }
    let density = (pressure_pa / STANDARD_ATMOSPHERE_PASCAL).clamp(0.0, 1.0);
    if density < THIN_ATMOSPHERE_DENSITY_CUTOFF {
        VoiceAcousticMedium::ThinAtmosphere {
            density,
            sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
        }
    } else {
        VoiceAcousticMedium::Atmosphere {
            sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
        }
    }
}

/// Headless spatial voice routing policy enforced by hosts and dedicated servers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceRouting {
    /// Maximum Euclidean voice delivery distance in voxels (= SI metres).
    pub max_distance_voxels: u32,
    /// Upper clamp on linear delivery gain.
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

/// Per-participant voice mix preferences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParticipantMix {
    /// Listener's receive gain multiplier.
    pub receive_gain: f32,
    /// Whether the listener muted voice reception.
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

/// Listener position and surrounding acoustic medium for spatial voice routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceListenerState {
    /// Listener world voxel coordinate.
    pub position: WorldPos,
    /// Surrounding acoustic propagation medium.
    pub medium: VoiceAcousticMedium,
}

/// Speaker state for spatial voice routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSenderState {
    /// Unique speaker player ID.
    pub sender_id: u64,
    /// Speaker world voxel coordinate.
    pub position: WorldPos,
    /// Surrounding acoustic propagation medium.
    pub medium: VoiceAcousticMedium,
    /// Linear speaker emission gain.
    pub emission_gain: f32,
}

/// Listener target evaluated for spatial voice delivery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceListenerTarget {
    /// Unique listener player ID.
    pub listener_id: u64,
    /// Listener position and medium.
    pub state: VoiceListenerState,
    /// Participant mix settings.
    pub mix: VoiceParticipantMix,
}

impl VoiceListenerTarget {
    /// Creates a target with default mix settings (`receive_gain = 1.0`, unmuted).
    #[must_use]
    pub fn new(listener_id: u64, state: VoiceListenerState) -> Self {
        Self {
            listener_id,
            state,
            mix: VoiceParticipantMix::default(),
        }
    }
}

/// Computed spatial voice delivery parameters for one `(sender, listener)` pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceDelivery {
    /// Recipient listener ID.
    pub listener_id: u64,
    /// Originating speaker ID.
    pub sender_id: u64,
    /// Final linear amplitude gain after distance and medium attenuation.
    pub gain: f32,
    /// Combined medium spectral effect.
    pub medium_effect: VoiceMediumEffect,
    /// Physical propagation delay in SI seconds.
    pub delay_seconds: f32,
}

impl VoiceRouting {
    /// Computes voice delivery parameters for a `(sender, listener)` pair, or `None` if muted,
    /// out of range, in vacuum, or attenuated to zero.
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

        #[expect(clippy::cast_possible_truncation)]
        let distance_m = distance_sq.sqrt() as f32;
        Some(VoiceDelivery {
            listener_id: listener.listener_id,
            sender_id: sender.sender_id,
            gain,
            medium_effect: VoiceMediumEffect {
                gain,
                low_pass_hz: min_optional_u16(
                    sender_effect.low_pass_hz,
                    listener_effect.low_pass_hz,
                ),
                pitch_ratio: sender_effect.pitch_ratio * listener_effect.pitch_ratio,
            },
            delay_seconds: distance_m / sound_speed,
        })
    }

    /// Evaluates delivery against all `listeners` and returns deliverable targets.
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

#[expect(clippy::cast_possible_truncation)]
fn distance_attenuation(distance_sq: f64) -> f32 {
    if distance_sq <= 1.0 {
        return 1.0;
    }
    (1.0 / distance_sq) as f32
}

#[expect(clippy::cast_precision_loss)]
fn world_distance_sq(a: WorldPos, b: WorldPos) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

fn min_optional_u16(left: Option<u16>, right: Option<u16>) -> Option<u16> {
    match (left, right) {
        (Some(l), Some(r)) => Some(l.min(r)),
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    }
}
