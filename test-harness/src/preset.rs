/// Preset scenes supported by the headless JPEG renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenePreset {
    /// Empty sky / clear frame baseline.
    Clear,
    /// Standard spawn-surface scene.
    FirstVoxel,
    /// Large voxel showcase scene.
    LargeVoxel,
}

impl ScenePreset {
    /// Encodes the preset as the shader uniform integer selector.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Clear => 0,
            Self::FirstVoxel => 1,
            Self::LargeVoxel => 2,
        }
    }

    /// Parses a CLI preset name into a [`ScenePreset`].
    ///
    /// # Panics
    ///
    /// Panics if `input` is not one of `clear`, `voxel`, `first_voxel`, or `large_voxel`.
    #[must_use]
    pub fn parse(input: &str) -> Self {
        match input {
            "clear" => Self::Clear,
            "voxel" | "first_voxel" => Self::FirstVoxel,
            "large_voxel" => Self::LargeVoxel,
            other => panic!("unknown preset: {other}"),
        }
    }
}
