//! Checkerboard Morton-ordered local chunk actor scheduler.

use std::cmp::Reverse;

use petgraph::algo::toposort;
use petgraph::graph::DiGraph;
use rustc_hash::FxHashMap;

use cosmos_core::coord::ChunkCoord;

use crate::Tick;
use crate::actor::ChunkActor;

/// Budget and low-activity throttling settings for [`LocalScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerConfig {
    /// Approximate per-tick CPU budget in milliseconds.
    pub cpu_budget_ms: f32,
    /// Minimum tick interval before recently ticked chunks without mailbox traffic run again.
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

/// 3D checkerboard parity class separating non-adjacent chunks for safe parallel execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkColor {
    /// Even coordinate parity `(x + y + z) & 1 == 0`.
    Even,
    /// Odd coordinate parity `(x + y + z) & 1 == 1`.
    Odd,
}

impl ChunkColor {
    /// Computes the checkerboard color for `coord`.
    #[must_use]
    pub const fn for_coord(coord: ChunkCoord) -> Self {
        if (coord.x + coord.y + coord.z) & 1 == 0 {
            Self::Even
        } else {
            Self::Odd
        }
    }
}

/// Scheduled work item for a single [`ChunkActor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActorTask {
    /// Chunk coordinate to tick.
    pub coord: ChunkCoord,
    /// Checkerboard parity color.
    pub color: ChunkColor,
    /// Whether this task may be deferred under CPU budget pressure.
    pub low_priority: bool,
    /// Estimated workload units for descending scheduling order.
    pub workload_units: usize,
}

/// Batch of non-adjacent chunk actor tasks sharing a [`ChunkColor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckerboardBatch {
    /// Checkerboard color for all tasks in this batch.
    pub color: ChunkColor,
    /// Ordered list of chunk tasks.
    pub tasks: Vec<ActorTask>,
}

/// Execution summary returned by [`LocalScheduler::begin_tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TickReport {
    /// Number of chunk actors executed.
    pub executed_tasks: usize,
    /// Number of low-priority chunk actors deferred due to budget pressure.
    pub deferred_tasks: usize,
    /// Number of newly activated simulation subsystems.
    pub activated_systems: usize,
    /// Number of mailbox messages drained.
    pub drained_messages: usize,
}

/// Local Morton-sorted checkerboard scheduler for [`ChunkActor`] instances.
#[derive(Debug, Default)]
pub struct LocalScheduler {
    actors: Vec<ChunkActor>,
    actor_index: FxHashMap<ChunkCoord, usize>,
    config: SchedulerConfig,
}

impl LocalScheduler {
    /// Creates an empty [`LocalScheduler`] with `config`.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            actors: Vec::new(),
            actor_index: FxHashMap::default(),
            config,
        }
    }

    /// Inserts or replaces a [`ChunkActor`], maintaining Morton-like spatial ordering.
    pub fn insert(&mut self, actor: ChunkActor) {
        let coord = actor.coord();
        if let Some(&index) = self.actor_index.get(&coord) {
            self.actors[index] = actor;
            return;
        }
        let index = self.actors.len();
        self.actors.push(actor);
        self.actor_index.insert(coord, index);
        self.actors
            .sort_by_key(|actor| hilbert_like_key(actor.coord()));
        self.reindex();
    }

    /// Returns the total number of registered chunk actors.
    #[must_use]
    pub const fn actor_count(&self) -> usize {
        self.actors.len()
    }

    /// Returns the active [`SchedulerConfig`].
    #[must_use]
    pub const fn config(&self) -> SchedulerConfig {
        self.config
    }

    /// Looks up a registered [`ChunkActor`] by coordinate.
    #[must_use]
    pub fn actor(&self, coord: ChunkCoord) -> Option<&ChunkActor> {
        self.actor_index
            .get(&coord)
            .map(|&index| &self.actors[index])
    }

    /// Looks up a mutable [`ChunkActor`] by coordinate.
    pub fn actor_mut(&mut self, coord: ChunkCoord) -> Option<&mut ChunkActor> {
        let index = *self.actor_index.get(&coord)?;
        Some(&mut self.actors[index])
    }

    /// Executes one scheduled tick across planned checkerboard batches, draining actor mailboxes.
    pub fn begin_tick(&mut self, tick: Tick) -> TickReport {
        let batches = self.plan_tick(tick);
        let mut report = TickReport::default();
        let max_tasks = self.max_tasks_per_tick();
        for batch in batches {
            for task in batch.tasks {
                if report.executed_tasks >= max_tasks && task.low_priority {
                    report.deferred_tasks += 1;
                    continue;
                }
                let Some(actor) = self.actor_mut(task.coord) else {
                    continue;
                };
                actor.mark_tick(tick);
                let drain = actor.drain_mailbox();
                report.executed_tasks += 1;
                report.activated_systems += drain.activated_systems;
                report.drained_messages += drain.drained_messages;
            }
        }
        report
    }

    /// Plans checkerboard-ordered batches for `tick`.
    #[must_use]
    pub fn plan_tick(&self, tick: Tick) -> Vec<CheckerboardBatch> {
        let mut even = Vec::new();
        let mut odd = Vec::new();
        for actor in &self.actors {
            if actor.active_systems().is_empty() && !actor.has_pending_messages() {
                continue;
            }
            let low_priority = self.is_low_priority(actor, tick);
            let task = ActorTask {
                coord: actor.coord(),
                color: ChunkColor::for_coord(actor.coord()),
                low_priority,
                workload_units: actor.workload_units(),
            };
            match task.color {
                ChunkColor::Even => even.push(task),
                ChunkColor::Odd => odd.push(task),
            }
        }
        sort_tasks(&mut even);
        sort_tasks(&mut odd);

        let mut graph = DiGraph::<ChunkColor, ()>::new();
        let even_node = graph.add_node(ChunkColor::Even);
        let odd_node = graph.add_node(ChunkColor::Odd);
        graph.add_edge(even_node, odd_node, ());
        let order = toposort(&graph, None).unwrap_or_else(|_| vec![even_node, odd_node]);
        order
            .into_iter()
            .filter_map(|node| match graph[node] {
                ChunkColor::Even if !even.is_empty() => Some(CheckerboardBatch {
                    color: ChunkColor::Even,
                    tasks: even.clone(),
                }),
                ChunkColor::Odd if !odd.is_empty() => Some(CheckerboardBatch {
                    color: ChunkColor::Odd,
                    tasks: odd.clone(),
                }),
                _ => None,
            })
            .collect()
    }

    fn is_low_priority(&self, actor: &ChunkActor, tick: Tick) -> bool {
        if actor.has_pending_messages() {
            return false;
        }
        actor.last_tick().is_some_and(|last_tick| {
            tick.0.saturating_sub(last_tick.0) < u64::from(self.config.low_activity_divisor.max(1))
        })
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    const fn max_tasks_per_tick(&self) -> usize {
        self.config.cpu_budget_ms.ceil().max(1.0) as usize
    }

    fn reindex(&mut self) {
        self.actor_index.clear();
        for (index, actor) in self.actors.iter().enumerate() {
            self.actor_index.insert(actor.coord(), index);
        }
    }
}

fn sort_tasks(tasks: &mut [ActorTask]) {
    tasks.sort_by_key(|task| {
        (
            task.low_priority,
            Reverse(task.workload_units),
            hilbert_like_key(task.coord),
        )
    });
}

fn hilbert_like_key(coord: ChunkCoord) -> u64 {
    let x = u64::from(u32::from_ne_bytes(coord.x.to_ne_bytes()));
    let y = u64::from(u32::from_ne_bytes(coord.y.to_ne_bytes()));
    let z = u64::from(u32::from_ne_bytes(coord.z.to_ne_bytes()));
    interleave_axis_bits(x) | (interleave_axis_bits(y) << 1) | (interleave_axis_bits(z) << 2)
}

const fn interleave_axis_bits(axis: u64) -> u64 {
    let mut value = axis & 0x1f_ffff;
    value = (value | (value << 32)) & 0x001f_0000_0000_ffff;
    value = (value | (value << 16)) & 0x001f_0000_ff00_00ff;
    value = (value | (value << 8)) & 0x100f_00f0_0f00_f00f;
    value = (value | (value << 4)) & 0x10c3_0c30_c30c_30c3;
    value = (value | (value << 2)) & 0x1249_2492_4924_9249;
    value
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_voxel::ChunkData;

    use crate::{ChunkActor, ChunkColor, ChunkMessage, LocalScheduler, SchedulerConfig, Tick};

    fn actor_with_system(coord: ChunkCoord, kind: crate::SimKind) -> ChunkActor {
        let mut actor = ChunkActor::new(coord, ChunkData::new(coord));
        actor.activate_system(kind);
        actor
    }

    #[test]
    fn scheduler_tracks_config_and_actor_count() {
        let config = SchedulerConfig {
            cpu_budget_ms: 6.0,
            low_activity_divisor: 3,
        };
        let mut scheduler = LocalScheduler::new(config);
        scheduler.insert(actor_with_system(
            ChunkCoord { x: 0, y: 0, z: 0 },
            crate::SimKind::Thermal,
        ));
        assert_eq!(scheduler.config(), config);
        assert_eq!(scheduler.actor_count(), 1);
    }

    #[test]
    fn checkerboard_batches_group_non_adjacent_colors() {
        let mut scheduler = LocalScheduler::new(SchedulerConfig::default());
        scheduler.insert(actor_with_system(
            ChunkCoord { x: 0, y: 0, z: 0 },
            crate::SimKind::Thermal,
        ));
        scheduler.insert(actor_with_system(
            ChunkCoord { x: 1, y: 0, z: 0 },
            crate::SimKind::Fluid,
        ));
        let batches = scheduler.plan_tick(Tick(1));
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].color, ChunkColor::Even);
        assert_eq!(batches[1].color, ChunkColor::Odd);
    }

    #[test]
    fn begin_tick_drains_mailboxes_and_stamps_last_tick() {
        let coord = ChunkCoord { x: 2, y: 0, z: 0 };
        let mut scheduler = LocalScheduler::new(SchedulerConfig::default());
        let actor = ChunkActor::new(coord, ChunkData::new(coord));
        actor
            .mailbox()
            .push(ChunkMessage::FluidFlow)
            .expect("queue message");
        scheduler.insert(actor);

        let report = scheduler.begin_tick(Tick(9));
        assert_eq!(report.executed_tasks, 1);
        assert_eq!(report.drained_messages, 1);
        let actor = scheduler.actor(coord).expect("actor present");
        assert_eq!(actor.last_tick(), Some(Tick(9)));
        assert!(actor.active_systems().contains(&crate::SimKind::Fluid));
    }

    #[test]
    fn low_priority_tasks_defer_under_budget_pressure() {
        let mut scheduler = LocalScheduler::new(SchedulerConfig {
            cpu_budget_ms: 1.0,
            low_activity_divisor: 4,
        });
        let hot = actor_with_system(ChunkCoord { x: 0, y: 0, z: 0 }, crate::SimKind::Thermal);
        let mut cold = actor_with_system(ChunkCoord { x: 2, y: 0, z: 0 }, crate::SimKind::Fluid);
        cold.mark_tick(Tick(9));
        scheduler.insert(hot);
        scheduler.insert(cold);

        let report = scheduler.begin_tick(Tick(10));
        assert_eq!(report.executed_tasks, 1);
        assert_eq!(report.deferred_tasks, 1);
        assert_eq!(
            scheduler
                .actor(ChunkCoord { x: 2, y: 0, z: 0 })
                .expect("cold actor")
                .last_tick(),
            Some(Tick(9))
        );
    }

    #[test]
    fn mailbox_queries_keep_shared_chunk_data_authoritative() {
        let coord = ChunkCoord { x: 4, y: 0, z: 0 };
        let mut actor = ChunkActor::new(coord, ChunkData::new(coord));
        let local = LocalPos::new(0, 0, 0);
        let _ = actor.data_mut().set(
            local,
            cosmos_core::voxel::Voxel {
                material: 12,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        actor
            .queue_message(ChunkMessage::QueryVoxel {
                local_pos: local,
                respond_to: tx,
            })
            .expect("queue query");
        let mut scheduler = LocalScheduler::new(SchedulerConfig::default());
        scheduler.insert(actor);
        let report = scheduler.begin_tick(Tick(2));
        assert_eq!(report.drained_messages, 1);
        assert_eq!(rx.try_recv().expect("query reply"), 12);
    }
}
