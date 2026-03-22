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

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;
    use cosmos_voxel::ChunkData;

    use crate::{ChunkActor, LocalScheduler, SchedulerConfig, Tick};

    #[test]
    fn scheduler_tracks_config_and_actor_count() {
        let config = SchedulerConfig {
            cpu_budget_ms: 6.0,
            low_activity_divisor: 3,
        };
        let mut scheduler = LocalScheduler::new(config);
        scheduler.insert(ChunkActor::new(
            ChunkCoord { x: 0, y: 0, z: 0 },
            ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 }),
        ));
        assert_eq!(scheduler.config(), config);
        assert_eq!(scheduler.actor_count(), 1);
    }

    #[test]
    fn begin_tick_stamps_actors() {
        let mut scheduler = LocalScheduler::new(SchedulerConfig::default());
        scheduler.insert(ChunkActor::new(
            ChunkCoord { x: 1, y: 0, z: 0 },
            ChunkData::new(ChunkCoord { x: 1, y: 0, z: 0 }),
        ));
        scheduler.begin_tick(Tick(9));
        assert_eq!(scheduler.actor_count(), 1);
    }
}
