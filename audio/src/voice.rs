use cosmos_core::coord::WorldPos;

use crate::system::{AcousticMedium, AudioListenerState, MediumEffect};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCaptureConfig {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub frame_ms: u16,
}

impl Default for VoiceCaptureConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            channels: 1,
            frame_ms: 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCodecConfig {
    pub bitrate_bps: u32,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceFrame {
    pub sender_id: u64,
    pub opus_data: Vec<u8>,
    pub source_pos: WorldPos,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceRouting {
    pub max_distance_voxels: u32,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParticipantMix {
    pub receive_gain: f32,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSenderState {
    pub sender_id: u64,
    pub position: WorldPos,
    pub medium: AcousticMedium,
    pub emission_gain: f32,
}

impl VoiceSenderState {
    #[must_use]
    pub fn from_frame(frame: &VoiceFrame, medium: AcousticMedium) -> Self {
        Self {
            sender_id: frame.sender_id,
            position: frame.source_pos,
            medium,
            emission_gain: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceListenerTarget {
    pub listener_id: u64,
    pub state: AudioListenerState,
    pub mix: VoiceParticipantMix,
}

impl VoiceListenerTarget {
    #[must_use]
    pub fn new(listener_id: u64, state: AudioListenerState) -> Self {
        Self {
            listener_id,
            state,
            mix: VoiceParticipantMix::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceDelivery {
    pub listener_id: u64,
    pub sender_id: u64,
    pub gain: f32,
    pub medium_effect: MediumEffect,
    pub delay_seconds: f32,
}

impl VoiceRouting {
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
            delay_seconds: distance_sq.sqrt() as f32 / sound_speed,
        })
    }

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

fn distance_attenuation(distance_sq: f64) -> f32 {
    if distance_sq <= 1.0 {
        return 1.0;
    }
    (1.0 / distance_sq) as f32
}

fn world_distance_sq(a: WorldPos, b: WorldPos) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    let dz = (a.z - b.z) as f64;
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

fn min_optional_u16(left: Option<u16>, right: Option<u16>) -> Option<u16> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoicePipelineConfig {
    pub capture: VoiceCaptureConfig,
    pub codec: VoiceCodecConfig,
    pub routing: VoiceRouting,
}

impl Default for VoicePipelineConfig {
    fn default() -> Self {
        Self {
            capture: VoiceCaptureConfig::default(),
            codec: VoiceCodecConfig::default(),
            routing: VoiceRouting::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use crate::system::{AcousticMedium, AudioListenerState, UNDERWATER_LOW_PASS_HZ};

    use super::{
        VoiceCodecConfig, VoiceListenerTarget, VoiceParticipantMix, VoicePipelineConfig,
        VoiceRouting, VoiceSenderState,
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
}
