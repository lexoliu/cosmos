//! Dedicated single-thread 20 Hz authoritative game runtime (`EngineRuntime`) and
//! non-blocking handle (`EngineHandle`) communicating strictly over bounded channels.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::Voxel;
use cosmos_industry::MachineState;
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::checksum::WorldDigest;
use crate::config::{EngineConfig, TickPacing};
use crate::error::EngineError;
use crate::protocol::{
    AudioSnapshot, BodyTransformSnapshot, ClientBroadcast, EngineCommand, EngineEvent, EngineStats,
    PersistenceBatch, PowerGridSnapshot, PowerNetworkSnapshot, RenderSnapshot, TickSummary,
};
use crate::world_state::{EngineWorld, TickOutputs};

/// Bounded consumer receivers produced when spawning an [`EngineRuntime`].
///
/// Each consumer (render thread, audio worker, network IO bridge, event monitor, and async
/// persistence worker) takes ownership of its respective bounded receiver.
#[derive(Debug)]
pub struct EngineConsumers {
    /// Bounded latest-wins copy-on-write [`RenderSnapshot`] channel for the render thread.
    pub render_rx: flume::Receiver<RenderSnapshot>,
    /// Bounded latest-wins [`AudioSnapshot`] channel for the audio worker.
    pub audio_rx: flume::Receiver<AudioSnapshot>,
    /// Bounded spatially filtered [`ClientBroadcast`] channel for network IO workers.
    pub net_rx: flume::Receiver<ClientBroadcast>,
    /// Bounded lifecycle [`EngineEvent`] channel.
    pub event_rx: flume::Receiver<EngineEvent>,
    /// Bounded async [`PersistenceBatch`] channel for the `tokio` storage worker.
    pub persistence_rx: mpsc::Receiver<PersistenceBatch>,
}

/// Non-blocking handle to the running authoritative `cosmos-engine` game thread.
///
/// `EngineHandle` holds **no** locks over `VoxelWorld` or simulation memory — every interaction
/// crosses bounded channels to the single authoritative game thread.
#[derive(Debug, Clone)]
pub struct EngineHandle {
    inner: Arc<EngineHandleInner>,
}

#[derive(Debug)]
struct EngineHandleInner {
    command_tx: flume::Sender<EngineCommand>,
    event_tx: flume::Sender<EngineEvent>,
    current_tick: AtomicU64,
    dropped_net_broadcasts: AtomicU64,
    dropped_persistence_batches: AtomicU64,
    running: AtomicBool,
    /// Used exclusively to join the game OS thread during explicit shutdown (never touched on
    /// hot paths or world queries).
    thread_handle: Mutex<Option<JoinHandle<()>>>,
}

impl EngineHandle {
    /// Returns a clone of the bounded inbound [`EngineCommand`] sender.
    #[must_use]
    pub fn command_sender(&self) -> flume::Sender<EngineCommand> {
        self.inner.command_tx.clone()
    }

    /// Returns the most recently completed authoritative tick number (lock-free atomic read).
    #[must_use]
    pub fn current_tick(&self) -> u64 {
        self.inner.current_tick.load(Ordering::Acquire)
    }

    /// Returns `true` while the dedicated authoritative game thread is running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.inner.running.load(Ordering::Acquire)
    }

    /// Returns the number of outbound `ClientBroadcast` batches dropped due to network backpressure.
    #[must_use]
    pub fn dropped_net_broadcasts(&self) -> u64 {
        self.inner.dropped_net_broadcasts.load(Ordering::Relaxed)
    }

    /// Returns the number of `PersistenceBatch` payloads dropped due to storage backpressure.
    #[must_use]
    pub fn dropped_persistence_batches(&self) -> u64 {
        self.inner
            .dropped_persistence_batches
            .load(Ordering::Relaxed)
    }

    /// Submits an [`EngineCommand`] without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::CommandQueueFull`] if the bounded channel is saturated or
    /// [`EngineError::ChannelClosed`] if the game thread has exited.
    pub fn try_send(&self, command: EngineCommand) -> Result<(), EngineError> {
        self.inner
            .command_tx
            .try_send(command)
            .map_err(|err| match err {
                flume::TrySendError::Full(_) => EngineError::CommandQueueFull,
                flume::TrySendError::Disconnected(_) => EngineError::ChannelClosed,
            })
    }

    /// Submits an [`EngineCommand`], waiting if the bounded command queue is momentarily full.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] if the game thread has exited.
    pub fn send(&self, command: EngineCommand) -> Result<(), EngineError> {
        self.inner
            .command_tx
            .send(command)
            .map_err(|_| EngineError::ChannelClosed)
    }

    /// Emits a lifecycle [`EngineEvent`] (such as `HostAttached` / `HostDetached`) without blocking.
    pub(crate) fn emit_lifecycle_event(&self, event: EngineEvent) {
        let _ = self.inner.event_tx.try_send(event);
    }

    /// Steps the authoritative game thread by exactly one 20 Hz tick and returns its [`TickSummary`].
    ///
    /// Primary driver when spawned with [`TickPacing::Manual`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread exits before completing the tick.
    pub fn step_once(&self) -> Result<TickSummary, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::StepOnce {
            reply: Some(reply_tx),
        })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries the deterministic `blake3` digest of the live authoritative world state.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_checksum(&self) -> Result<WorldDigest, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryChecksum { reply: reply_tx })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries lightweight runtime telemetry from the authoritative game thread.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_stats(&self) -> Result<EngineStats, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryStats { reply: reply_tx })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries a single voxel at `pos` from the authoritative game thread.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_voxel(&self, pos: WorldPos) -> Result<Voxel, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryVoxel {
            pos,
            reply: reply_tx,
        })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries a dynamic rigid body transform by id from the authoritative game thread.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_body(&self, body_id: u64) -> Result<Option<BodyTransformSnapshot>, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryBody {
            body_id,
            reply: reply_tx,
        })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries the latest immutable [`PowerGridSnapshot`] from the authoritative game thread.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_power_grid(&self) -> Result<PowerGridSnapshot, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryPowerGrid { reply: reply_tx })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries the connected [`PowerNetworkSnapshot`] containing `pos`, if any.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_power_network_at(
        &self,
        pos: WorldPos,
    ) -> Result<Option<PowerNetworkSnapshot>, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryPowerNetworkAt {
            pos,
            reply: reply_tx,
        })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Queries a clone of the authoritative [`MachineState`] at `pos`, if registered.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ChannelClosed`] or [`EngineError::QueryCancelled`] if the game
    /// thread is not running.
    pub fn query_machine(&self, pos: WorldPos) -> Result<Option<MachineState>, EngineError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.send(EngineCommand::QueryMachine {
            pos,
            reply: reply_tx,
        })?;
        reply_rx.recv().map_err(|_| EngineError::QueryCancelled)
    }

    /// Requests a clean persistence flush and joins the dedicated authoritative game thread.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ShutdownFailed`] if the game thread panicked.
    pub fn shutdown(&self) -> Result<(), EngineError> {
        let _ = self.inner.command_tx.send(EngineCommand::Shutdown);
        let handle = self
            .inner
            .thread_handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(join_handle) = handle {
            join_handle
                .join()
                .map_err(|_| EngineError::ShutdownFailed)?;
        }
        Ok(())
    }
}

/// Entry point for spawning `cosmos-engine`'s dedicated authoritative 20 Hz game thread.
#[derive(Debug)]
pub struct EngineRuntime;

impl EngineRuntime {
    /// Validates `config`, initializes [`EngineWorld`] on the newly spawned authoritative game
    /// thread, and returns `(EngineHandle, EngineConsumers)`.
    ///
    /// `VoxelWorld` is constructed and owned exclusively inside the spawned game thread — no
    /// shared locks over world state exist anywhere.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if configuration validation, world initialization, or thread
    /// spawning fails.
    pub fn spawn(config: EngineConfig) -> Result<(EngineHandle, EngineConsumers), EngineError> {
        config.validate()?;
        let capacities = config.channels;
        let pacing = config.pacing;

        let (command_tx, command_rx) = flume::bounded::<EngineCommand>(capacities.commands);
        let (render_tx, render_rx) = flume::bounded::<RenderSnapshot>(capacities.render_snapshots);
        let (audio_tx, audio_rx) = flume::bounded::<AudioSnapshot>(capacities.audio_snapshots);
        let (net_tx, net_rx) = flume::bounded::<ClientBroadcast>(capacities.net_broadcasts);
        let (event_tx, event_rx) = flume::bounded::<EngineEvent>(capacities.events);
        let (persistence_tx, persistence_rx) =
            // Reserve one slot for the final checkpoint. Normal ticks coalesce
            // into the world's dirty set while the writer catches up.
            mpsc::channel::<PersistenceBatch>(capacities.persistence_batches + 1);

        let render_drop_rx = render_rx.clone();
        let audio_drop_rx = audio_rx.clone();

        let inner = Arc::new(EngineHandleInner {
            command_tx,
            event_tx: event_tx.clone(),
            current_tick: AtomicU64::new(0),
            dropped_net_broadcasts: AtomicU64::new(0),
            dropped_persistence_batches: AtomicU64::new(0),
            running: AtomicBool::new(true),
            thread_handle: Mutex::new(None),
        });

        let (init_tx, init_rx) = flume::bounded::<Result<(), EngineError>>(1);
        let thread_inner = Arc::clone(&inner);

        let join_handle = thread::Builder::new()
            .name("cosmos-engine-game".to_owned())
            .spawn(move || {
                let mut world = match EngineWorld::new(config) {
                    Ok(world) => {
                        thread_inner
                            .current_tick
                            .store(world.tick(), Ordering::Release);
                        let _ = init_tx.send(Ok(()));
                        world
                    }
                    Err(err) => {
                        thread_inner.running.store(false, Ordering::Release);
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                let sinks = RuntimeSinks {
                    render_tx,
                    render_drop_rx,
                    audio_tx,
                    audio_drop_rx,
                    net_tx,
                    event_tx,
                    persistence_tx,
                    inner: Arc::clone(&thread_inner),
                };

                run_game_loop(&mut world, pacing, &command_rx, &sinks);
                thread_inner.running.store(false, Ordering::Release);
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                let _ = join_handle.join();
                return Err(err);
            }
            Err(_) => {
                let _ = join_handle.join();
                return Err(EngineError::ShutdownFailed);
            }
        }

        *inner
            .thread_handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(join_handle);

        let handle = EngineHandle { inner };
        let consumers = EngineConsumers {
            render_rx,
            audio_rx,
            net_rx,
            event_rx,
            persistence_rx,
        };
        Ok((handle, consumers))
    }
}

struct RuntimeSinks {
    render_tx: flume::Sender<RenderSnapshot>,
    render_drop_rx: flume::Receiver<RenderSnapshot>,
    audio_tx: flume::Sender<AudioSnapshot>,
    audio_drop_rx: flume::Receiver<AudioSnapshot>,
    net_tx: flume::Sender<ClientBroadcast>,
    event_tx: flume::Sender<EngineEvent>,
    persistence_tx: mpsc::Sender<PersistenceBatch>,
    inner: Arc<EngineHandleInner>,
}

impl RuntimeSinks {
    fn publish(&self, outputs: TickOutputs) {
        self.inner
            .current_tick
            .store(outputs.summary.tick, Ordering::Release);

        send_latest(
            &self.render_tx,
            &self.render_drop_rx,
            outputs.render_snapshot,
        );
        send_latest(&self.audio_tx, &self.audio_drop_rx, outputs.audio_snapshot);

        for broadcast in outputs.client_broadcasts {
            if self.net_tx.try_send(broadcast).is_err() {
                self.inner
                    .dropped_net_broadcasts
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        for event in outputs.events {
            let _ = self.event_tx.try_send(event);
        }

        if let Some(batch) = outputs.persistence_batch
            && self.persistence_tx.try_send(batch).is_err()
        {
            self.inner
                .dropped_persistence_batches
                .fetch_add(1, Ordering::Relaxed);
            warn!(
                tick = outputs.summary.tick,
                "persistence channel saturated or closed; dropped batch without blocking game thread"
            );
        }

        // Notify synchronous StepOnce callers only after all snapshots and persistence batches
        // have been published so callers observe a strictly linearized happens-before boundary.
        for reply in outputs.step_replies {
            let _ = reply.send(outputs.summary);
        }
    }
}

fn run_game_loop(
    world: &mut EngineWorld,
    pacing: TickPacing,
    command_rx: &flume::Receiver<EngineCommand>,
    sinks: &RuntimeSinks,
) {
    match pacing {
        TickPacing::Manual => run_manual_loop(world, command_rx, sinks),
        TickPacing::FixedRate { interval } => {
            run_fixed_rate_loop(world, interval, command_rx, sinks);
        }
    }
}

fn run_manual_loop(
    world: &mut EngineWorld,
    command_rx: &flume::Receiver<EngineCommand>,
    sinks: &RuntimeSinks,
) {
    let mut queued = Vec::new();
    while let Ok(cmd) = command_rx.recv() {
        match cmd {
            EngineCommand::QueryChecksum { .. }
            | EngineCommand::QueryStats { .. }
            | EngineCommand::QueryVoxel { .. }
            | EngineCommand::QueryBody { .. }
            | EngineCommand::QueryPowerGrid { .. }
            | EngineCommand::QueryPowerNetworkAt { .. }
            | EngineCommand::QueryMachine { .. } => {
                world.answer_query(cmd);
            }
            EngineCommand::StepOnce { .. } => {
                queued.push(cmd);
                let batch = std::mem::take(&mut queued);
                let outputs = world.step_with_capacity(batch, sinks.persistence_tx.capacity() > 1);
                let shutdown = outputs.shutdown_requested;
                sinks.publish(outputs);
                if shutdown {
                    break;
                }
            }
            EngineCommand::Shutdown => {
                queued.push(cmd);
                let batch = std::mem::take(&mut queued);
                let outputs = world.step_with_capacity(batch, sinks.persistence_tx.capacity() > 1);
                sinks.publish(outputs);
                break;
            }
            other => {
                queued.push(other);
            }
        }
    }
}

fn run_fixed_rate_loop(
    world: &mut EngineWorld,
    interval: std::time::Duration,
    command_rx: &flume::Receiver<EngineCommand>,
    sinks: &RuntimeSinks,
) {
    let mut next_deadline = Instant::now() + interval;
    let mut queued = Vec::new();

    loop {
        // Wait until next monotonic 50 ms deadline while immediately answering read-only
        // queries and honoring urgent Shutdown commands.
        let mut shutdown_now = false;
        loop {
            let now = Instant::now();
            if now >= next_deadline {
                break;
            }
            let remaining = next_deadline - now;
            match command_rx.recv_timeout(remaining) {
                Ok(cmd) => match cmd {
                    EngineCommand::QueryChecksum { .. }
                    | EngineCommand::QueryStats { .. }
                    | EngineCommand::QueryVoxel { .. }
                    | EngineCommand::QueryBody { .. }
                    | EngineCommand::QueryPowerGrid { .. }
                    | EngineCommand::QueryPowerNetworkAt { .. }
                    | EngineCommand::QueryMachine { .. } => {
                        world.answer_query(cmd);
                    }
                    EngineCommand::Shutdown => {
                        queued.push(cmd);
                        shutdown_now = true;
                        break;
                    }
                    other => queued.push(other),
                },
                Err(flume::RecvTimeoutError::Timeout) => break,
                Err(flume::RecvTimeoutError::Disconnected) => {
                    debug!("engine command channel disconnected; exiting fixed-rate loop");
                    return;
                }
            }
        }

        // Drain any remaining commands that arrived before the tick begins.
        while let Ok(cmd) = command_rx.try_recv() {
            if matches!(cmd, EngineCommand::Shutdown) {
                shutdown_now = true;
            }
            queued.push(cmd);
        }

        let batch = std::mem::take(&mut queued);
        let outputs = world.step_with_capacity(batch, sinks.persistence_tx.capacity() > 1);
        let shutdown = shutdown_now || outputs.shutdown_requested;
        sinks.publish(outputs);
        if shutdown {
            break;
        }

        // Advance monotonic deadline cleanly without spiral-of-death accumulation.
        let now = Instant::now();
        next_deadline += interval;
        if next_deadline < now {
            next_deadline = now + interval;
        }
    }
}

fn send_latest<T>(tx: &flume::Sender<T>, drop_rx: &flume::Receiver<T>, value: T) {
    if let Err(flume::TrySendError::Full(value)) = tx.try_send(value) {
        let _ = drop_rx.try_recv();
        let _ = tx.try_send(value);
    }
}
