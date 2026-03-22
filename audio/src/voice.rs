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
