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
    pub yaw_radians: f32,
    pub pitch_radians: f32,
}

impl CameraState {
    #[must_use]
    pub const fn from_spawn(position: WorldPos) -> Self {
        Self {
            position,
            yaw_radians: 0.0,
            pitch_radians: -0.2,
        }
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
        const LOOK_SENSITIVITY: f32 = 0.0035;
        const MAX_PITCH: f32 = 1.45;

        self.yaw_radians += delta_x as f32 * LOOK_SENSITIVITY;
        self.pitch_radians =
            (self.pitch_radians - delta_y as f32 * LOOK_SENSITIVITY).clamp(-MAX_PITCH, MAX_PITCH);
    }

    #[must_use]
    pub fn facing_direction(self) -> Direction {
        cardinal_direction(self.yaw_radians)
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
}
