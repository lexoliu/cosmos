use cosmos_core::direction::Direction;
use cosmos_core::coord::WorldPos;

use crate::Tick;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictedInput {
    pub tick: Tick,
    pub direction: Direction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictedState {
    pub tick: Tick,
    pub player_pos: WorldPos,
}

#[derive(Debug, Default)]
pub struct PredictionHistory {
    inputs: Vec<PredictedInput>,
    states: Vec<PredictedState>,
}

impl PredictionHistory {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_input(&mut self, input: PredictedInput) {
        self.inputs.push(input);
    }

    pub fn push_state(&mut self, state: PredictedState) {
        self.states.push(state);
    }

    pub fn rollback_to(&mut self, tick: Tick) {
        self.inputs.retain(|input| input.tick.0 >= tick.0);
        self.states.retain(|state| state.tick.0 >= tick.0);
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use super::{PredictedInput, PredictedState, PredictionHistory};
    use crate::Tick;

    fn predicted_state(tick: u64, x: i64) -> PredictedState {
        PredictedState {
            tick: Tick(tick),
            player_pos: WorldPos { x, y: 0, z: 0 },
        }
    }

    #[test]
    fn rollback_keeps_checkpoint_tick_and_newer_history() {
        let mut history = PredictionHistory::new();
        for tick in 1..=4 {
            history.push_input(PredictedInput {
                tick: Tick(tick),
                direction: Direction::PosX,
            });
            history.push_state(predicted_state(tick, tick as i64));
        }

        history.rollback_to(Tick(3));

        assert_eq!(history.inputs.len(), 2);
        assert_eq!(history.inputs[0].tick, Tick(3));
        assert_eq!(history.inputs[0].direction, Direction::PosX);
        assert_eq!(history.inputs[1].tick, Tick(4));
        assert_eq!(history.states.len(), 2);
        assert_eq!(history.states[0], predicted_state(3, 3));
        assert_eq!(history.states[1], predicted_state(4, 4));
    }

    #[test]
    fn rollback_before_history_is_noop() {
        let mut history = PredictionHistory::new();
        history.push_input(PredictedInput {
            tick: Tick(5),
            direction: Direction::NegZ,
        });
        history.push_state(predicted_state(5, 8));

        history.rollback_to(Tick(2));

        assert_eq!(
            history.inputs,
            vec![PredictedInput {
                tick: Tick(5),
                direction: Direction::NegZ,
            }]
        );
        assert_eq!(history.states, vec![predicted_state(5, 8)]);
    }

    #[test]
    fn rollback_after_latest_tick_clears_prediction_history() {
        let mut history = PredictionHistory::new();
        history.push_input(PredictedInput {
            tick: Tick(1),
            direction: Direction::PosY,
        });
        history.push_input(PredictedInput {
            tick: Tick(2),
            direction: Direction::NegY,
        });
        history.push_state(predicted_state(1, 1));
        history.push_state(predicted_state(2, 2));

        history.rollback_to(Tick(3));

        assert!(history.inputs.is_empty());
        assert!(history.states.is_empty());
    }
}
