use cosmos_core::coord::WorldPos;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceRouting {
    pub max_distance_voxels: u32,
}

impl Default for VoiceRouting {
    fn default() -> Self {
        Self {
            max_distance_voxels: 256,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    use super::{VoiceCodecConfig, VoicePipelineConfig};

    #[test]
    fn default_voice_pipeline_is_consistent() {
        let config = VoicePipelineConfig::default();
        assert_eq!(config.capture.sample_rate_hz, 48_000);
        assert_eq!(config.codec.bitrate_bps, 32_000);
        assert!(config.routing.max_distance_voxels > 0);
    }

    #[test]
    fn codec_complexity_stays_in_small_range() {
        let config = VoiceCodecConfig::default();
        assert!(config.complexity <= 10);
    }
}
