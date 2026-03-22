use cosmos_core::coord::WorldPos;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraState {
    pub position: WorldPos,
}

impl CameraState {
    #[must_use]
    pub const fn from_spawn(position: WorldPos) -> Self {
        Self { position }
    }
}
