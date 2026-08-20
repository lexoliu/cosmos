use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMove {
    Forward,
    Backward,
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraState {
    pub position: WorldPos,
    /// Eye offset within `position`, in voxels. x/z sit inside `[0, 1)`; y is
    /// the eye height above the feet, so it is larger than one voxel.
    pub eye_offset: [f32; 3],
    pub yaw_radians: f32,
    pub pitch_radians: f32,
}

impl CameraState {
    const BASE_LOOK_SENSITIVITY: f32 = 0.0035;
    const MAX_PITCH: f32 = 1.45;

    /// Standing eye height above the feet, matching `PlayerBody`.
    const DEFAULT_EYE_OFFSET: [f32; 3] = [0.5, 1.62, 0.5];

    #[must_use]
    pub const fn from_spawn(position: WorldPos) -> Self {
        Self {
            position,
            eye_offset: Self::DEFAULT_EYE_OFFSET,
            yaw_radians: 0.0,
            pitch_radians: -0.2,
        }
    }

    pub fn set_eye_offset(&mut self, x: f32, y: f32, z: f32) {
        assert!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "eye offset must be finite, got ({x}, {y}, {z})"
        );
        self.eye_offset = [x, y, z];
    }

    pub fn set_position(&mut self, position: WorldPos) {
        self.position = position;
    }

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

    pub fn turn(&mut self, delta_x: f64, delta_y: f64) {
        self.turn_with_profile(delta_x, delta_y, 1.0, false);
    }

    pub fn turn_with_profile(
        &mut self,
        delta_x: f64,
        delta_y: f64,
        sensitivity: f32,
        invert_y: bool,
    ) {
        let pitch_delta = if invert_y {
            delta_y as f32
        } else {
            -(delta_y as f32)
        };
        let look_sensitivity = Self::BASE_LOOK_SENSITIVITY * sensitivity;
        self.yaw_radians += delta_x as f32 * look_sensitivity;
        self.pitch_radians = (self.pitch_radians + pitch_delta * look_sensitivity)
            .clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    #[must_use]
    pub fn facing_direction(self) -> Direction {
        cardinal_direction(self.yaw_radians)
    }

    #[must_use]
    pub fn heading_degrees(self) -> u16 {
        self.yaw_radians.to_degrees().round().rem_euclid(360.0) as u16
    }
}

#[must_use]
fn cardinal_direction(yaw_radians: f32) -> Direction {
    let turns = yaw_radians / std::f32::consts::FRAC_PI_2;
    match turns.round().rem_euclid(4.0) as i32 {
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
