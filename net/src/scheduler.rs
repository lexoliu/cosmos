use rustc_hash::FxHashMap;

use cosmos_core::coord::ChunkCoord;

use crate::actor::ChunkActor;
use crate::Tick;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerConfig {
    pub cpu_budget_ms: f32,
    pub low_activity_divisor: u8,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            cpu_budget_ms: 4.0,
            low_activity_divisor: 4,
        }
    }
}

#[derive(Debug, Default)]
pub struct LocalScheduler {
    actors: FxHashMap<ChunkCoord, ChunkActor>,
    config: SchedulerConfig,
}

impl LocalScheduler {
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            actors: FxHashMap::default(),
            config,
        }
    }

    pub fn insert(&mut self, actor: ChunkActor) {
        self.actors.insert(actor.coord, actor);
    }

    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    #[must_use]
    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    pub fn begin_tick(&mut self, tick: Tick) {
        for actor in self.actors.values_mut() {
            actor.last_tick = Some(tick);
        }
    }
}
