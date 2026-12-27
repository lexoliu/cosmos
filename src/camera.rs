use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;

/// Relative horizontal camera movement direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMove {
    /// Move in the camera's forward facing direction.
    Forward,
    /// Move opposite the camera's forward facing direction.
    Backward,
    /// Strafe left relative to the camera's heading.
    Left,
    /// Strafe right relative to the camera's heading.
    Right,
}

/// First-person camera position and orientation in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraState {
    /// Integer voxel position of the camera anchor.
    pub position: WorldPos,
    /// Eye offset within `position`, in voxels. x/z sit inside `[0, 1)`; y is
    /// the eye height above the feet, so it is larger than one voxel.
    pub eye_offset: [f32; 3],
    /// Horizontal yaw angle in radians (`0` faces `-Z`).
    pub yaw_radians: f32,
    /// Vertical pitch angle in radians, clamped to `[-1.45, 1.45]`.
    pub pitch_radians: f32,
}

impl CameraState {
    const BASE_LOOK_SENSITIVITY: f32 = 0.0035;
    const MAX_PITCH: f32 = 1.45;

    /// Standing eye height above the feet, matching `PlayerBody`.
    const DEFAULT_EYE_OFFSET: [f32; 3] = [0.5, crate::player::EYE_HEIGHT, 0.5];

    /// Construct a camera placed at `position` with default standing eye height and look angles.
    #[must_use]
    pub const fn from_spawn(position: WorldPos) -> Self {
        Self {
            position,
            eye_offset: Self::DEFAULT_EYE_OFFSET,
            yaw_radians: 0.0,
            pitch_radians: -0.2,
        }
    }

    /// Update the sub-voxel eye offset relative to `position`.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate of `(x, y, z)` is NaN or infinite.
    pub fn set_eye_offset(&mut self, x: f32, y: f32, z: f32) {
        assert!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "eye offset must be finite, got ({x}, {y}, {z})"
        );
        self.eye_offset = [x, y, z];
    }

    /// Set the camera's anchor voxel position.
    pub const fn set_position(&mut self, position: WorldPos) {
        self.position = position;
    }

    /// Return the nearest cardinal direction corresponding to `movement` from the current yaw.
    #[must_use]
    pub fn direction(self, movement: CameraMove) -> Direction {
        let basis = match movement {
            CameraMove::Forward => self.yaw_radians,
            CameraMove::Backward => self.yaw_radians + std::f32::consts::PI,
            CameraMove::Left => self.yaw_radians - std::f32::consts::FRAC_PI_2,
            CameraMove::Right => self.yaw_radians + std::f32::consts::FRAC_PI_2,
        };
        cardinal_direction(basis)
    }

    /// Apply raw pointer deltas using default sensitivity and non-inverted pitch.
    pub fn turn(&mut self, delta_x: f64, delta_y: f64) {
        self.turn_with_profile(delta_x, delta_y, 1.0, false);
    }

    /// Apply raw pointer deltas scaled by `sensitivity` with optional Y-axis inversion.
    pub fn turn_with_profile(
        &mut self,
        delta_x: f64,
        delta_y: f64,
        sensitivity: f32,
        invert_y: bool,
    ) {
        #[allow(clippy::cast_possible_truncation)]
        let (dx, dy) = (delta_x as f32, delta_y as f32);
        let pitch_delta = if invert_y { dy } else { -dy };
        let look_sensitivity = Self::BASE_LOOK_SENSITIVITY * sensitivity;
        self.yaw_radians = dx.mul_add(look_sensitivity, self.yaw_radians);
        self.pitch_radians = pitch_delta
            .mul_add(look_sensitivity, self.pitch_radians)
            .clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    /// Return the nearest cardinal direction the camera is currently facing.
    #[must_use]
    pub fn facing_direction(self) -> Direction {
        cardinal_direction(self.yaw_radians)
    }

    /// Return the camera's yaw wrapped to integer compass degrees in `[0, 360)`.
    #[must_use]
    pub fn heading_degrees(self) -> u16 {
        let degrees = self.yaw_radians.to_degrees().round().rem_euclid(360.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            degrees as u16
        }
    }
}

#[must_use]
fn cardinal_direction(yaw_radians: f32) -> Direction {
    let turns = yaw_radians / std::f32::consts::FRAC_PI_2;
    #[allow(clippy::cast_possible_truncation)]
    let index = turns.round().rem_euclid(4.0) as i32;
    match index {
        0 => Direction::NegZ,
        1 => Direction::PosX,
        2 => Direction::PosZ,
        3 => Direction::NegX,
        other => panic!("invalid cardinal turn index {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{CameraMove, CameraState};
    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;

    #[test]
    fn movement_rotates_with_camera_yaw() {
        let mut camera = CameraState::from_spawn(WorldPos { x: 0, y: 0, z: 0 });
        assert_eq!(camera.direction(CameraMove::Forward), Direction::NegZ);
        camera.turn(600.0, 0.0);
        assert_eq!(camera.direction(CameraMove::Forward), Direction::PosX);
        assert_eq!(camera.direction(CameraMove::Left), Direction::NegZ);
    }

    #[test]
    fn pitch_is_clamped() {
        let mut camera = CameraState::from_spawn(WorldPos { x: 0, y: 0, z: 0 });
        camera.turn(0.0, -10_000.0);
        assert!(camera.pitch_radians <= 1.45);
        camera.turn(0.0, 10_000.0);
        assert!(camera.pitch_radians >= -1.45);
    }

    #[test]
    fn invert_y_changes_pitch_direction() {
        let mut normal = CameraState::from_spawn(WorldPos { x: 0, y: 0, z: 0 });
        let mut inverted = CameraState::from_spawn(WorldPos { x: 0, y: 0, z: 0 });
        normal.turn_with_profile(0.0, 100.0, 1.0, false);
        inverted.turn_with_profile(0.0, 100.0, 1.0, true);
        assert!(normal.pitch_radians < -0.2);
        assert!(inverted.pitch_radians > -0.2);
    }

    #[test]
    fn heading_degrees_wraps_into_compass_range() {
        let mut camera = CameraState::from_spawn(WorldPos { x: 0, y: 0, z: 0 });
        assert_eq!(camera.heading_degrees(), 0);
        camera.turn(600.0, 0.0);
        assert_eq!(camera.heading_degrees(), 120);
        camera.turn(-1_500.0, 0.0);
        assert_eq!(camera.heading_degrees(), 180);
    }
}
