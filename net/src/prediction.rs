use cosmos_core::coord::WorldPos;

use crate::Tick;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictedInput {
    pub tick: Tick,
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
