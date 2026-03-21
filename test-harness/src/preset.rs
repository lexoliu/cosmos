#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenePreset {
    Clear,
    FirstVoxel,
    LargeVoxel,
}

impl ScenePreset {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Clear => 0,
            Self::FirstVoxel => 1,
            Self::LargeVoxel => 2,
        }
    }

    pub fn parse(input: &str) -> Self {
        match input {
            "clear" => Self::Clear,
            "voxel" | "first_voxel" => Self::FirstVoxel,
            "large_voxel" => Self::LargeVoxel,
            other => panic!("unknown preset: {other}"),
        }
    }
}
