//! 1 Hz authoritative `TimeSync` emission and client clock-drift reconciliation.
//!
//! At the 20 Hz server tick rate, the server emits [`TimeSync`] once every 20 ticks (1 Hz)
//! on Stream 0. Clients maintain a smoothed EWMA offset between their local predicted server
//! tick and the authoritative server tick; when drift exceeds ±2 ticks, prediction history is
//! rewound and replayed.

use crate::protocol::{Tick, TimeSync};

/// Authoritative server simulation frequency in Hz.
pub const SERVER_TICK_HZ: u64 = 20;

/// Server tick interval between 1 Hz `TimeSync` broadcasts (`20` ticks = 1.0 s).
pub const TIME_SYNC_INTERVAL_TICKS: u64 = SERVER_TICK_HZ;

/// Maximum allowable smoothed tick offset before triggering prediction history rewind (ticks).
pub const MAX_CLOCK_DRIFT_TICKS: f64 = 2.0;

/// Server-side 1 Hz `TimeSync` emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TimeSyncScheduler {
    last_emitted_tick: Option<u64>,
}

impl TimeSyncScheduler {
    /// Creates a new scheduler that will emit on the first tick (`0`) and every 20 ticks thereafter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_emitted_tick: None,
        }
    }

    /// Returns `Some(TimeSync)` when `server_tick` crosses a 1 Hz (`20`-tick) boundary.
    pub const fn poll(&mut self, server_tick: Tick, server_unix_ms: u64) -> Option<TimeSync> {
        let should_emit = match self.last_emitted_tick {
            None => true,
            Some(prev) => server_tick.0.saturating_sub(prev) >= TIME_SYNC_INTERVAL_TICKS,
        };
        if should_emit {
            self.last_emitted_tick = Some(server_tick.0);
            Some(TimeSync {
                server_tick: server_tick.0,
                server_unix_ms,
            })
        } else {
            None
        }
    }
}

/// Output of ingesting a 1 Hz [`TimeSync`] packet on a remote client.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeSyncAdjustment {
    /// Estimated authoritative server tick accounting for half-RTT propagation delay.
    pub estimated_server_tick: f64,
    /// EWMA-smoothed offset (`client_predicted_tick - estimated_server_tick`) in server ticks.
    pub smoothed_offset_ticks: f64,
    /// `true` when `|smoothed_offset_ticks| > MAX_CLOCK_DRIFT_TICKS`, requiring rewind+replay.
    pub needs_rewind: bool,
    /// Target server tick to snap/rewind toward when `needs_rewind` is `true`.
    pub target_server_tick: u64,
}

/// Client-side EWMA clock drift tracker driven by 1 Hz [`TimeSync`] packets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClientClockSync {
    smoothing_alpha: f64,
    drift_threshold_ticks: f64,
    smoothed_offset_ticks: f64,
    samples: u64,
    last_server_tick: u64,
    last_server_unix_ms: u64,
}

impl Default for ClientClockSync {
    fn default() -> Self {
        Self::new(0.25, MAX_CLOCK_DRIFT_TICKS)
    }
}

impl ClientClockSync {
    /// Constructs a [`ClientClockSync`] with custom EWMA smoothing factor (`0.0..=1.0`) and
    /// rewind threshold in server ticks.
    #[must_use]
    pub const fn new(smoothing_alpha: f64, drift_threshold_ticks: f64) -> Self {
        Self {
            smoothing_alpha: smoothing_alpha.clamp(0.01, 1.0),
            drift_threshold_ticks: drift_threshold_ticks.abs(),
            smoothed_offset_ticks: 0.0,
            samples: 0,
            last_server_tick: 0,
            last_server_unix_ms: 0,
        }
    }

    /// Returns the current EWMA-smoothed tick offset (`client - server`).
    #[must_use]
    pub const fn smoothed_offset_ticks(&self) -> f64 {
        self.smoothed_offset_ticks
    }

    /// Returns the most recently observed authoritative server tick.
    #[must_use]
    pub const fn last_server_tick(&self) -> u64 {
        self.last_server_tick
    }

    /// Returns the most recently observed authoritative server Unix timestamp (ms).
    #[must_use]
    pub const fn last_server_unix_ms(&self) -> u64 {
        self.last_server_unix_ms
    }

    /// Records a received [`TimeSync`] packet alongside the client's predicted server tick and
    /// measured RTT in milliseconds, returning whether the client must rewind and replay.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn record_sync(
        &mut self,
        sync: TimeSync,
        client_predicted_server_tick: u64,
        rtt_ms: f64,
    ) -> TimeSyncAdjustment {
        let half_rtt_ticks = (rtt_ms.max(0.0) * 0.5 / 1_000.0) * (SERVER_TICK_HZ as f64);
        let estimated_server_tick = (sync.server_tick as f64) + half_rtt_ticks;
        let instant_offset = (client_predicted_server_tick as f64) - estimated_server_tick;

        if self.samples == 0 {
            self.smoothed_offset_ticks = instant_offset;
        } else {
            self.smoothed_offset_ticks = self.smoothing_alpha.mul_add(
                instant_offset,
                (1.0 - self.smoothing_alpha) * self.smoothed_offset_ticks,
            );
        }
        self.samples = self.samples.saturating_add(1);
        self.last_server_tick = sync.server_tick;
        self.last_server_unix_ms = sync.server_unix_ms;

        let needs_rewind = self.smoothed_offset_ticks.abs() > self.drift_threshold_ticks;
        let target_server_tick = estimated_server_tick.round().max(0.0) as u64;
        if needs_rewind {
            // Reset accumulated error once caller rewinds to target_server_tick.
            self.smoothed_offset_ticks = 0.0;
        }

        TimeSyncAdjustment {
            estimated_server_tick,
            smoothed_offset_ticks: if needs_rewind {
                instant_offset
            } else {
                self.smoothed_offset_ticks
            },
            needs_rewind,
            target_server_tick,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ClientClockSync, TimeSyncScheduler};
    use crate::protocol::{Tick, TimeSync};

    #[test]
    fn scheduler_emits_at_one_hertz_for_20hz_server() {
        let mut scheduler = TimeSyncScheduler::new();
        let mut emitted = Vec::new();
        for tick in 0..=60 {
            if let Some(sync) = scheduler.poll(Tick(tick), 1_700_000_000_000 + tick * 50) {
                emitted.push(sync.server_tick);
            }
        }
        assert_eq!(emitted, vec![0, 20, 40, 60]);
    }

    #[test]
    fn client_clock_sync_triggers_rewind_beyond_two_ticks() {
        let mut clock = ClientClockSync::default();

        // Within +/-2 ticks under 100 ms RTT (half-RTT = 1 server tick):
        // server_tick = 100 -> estimated = 101; client at 102 -> offset = +1.0 (no rewind).
        let adj_ok = clock.record_sync(
            TimeSync {
                server_tick: 100,
                server_unix_ms: 5_000,
            },
            102,
            100.0,
        );
        assert!(!adj_ok.needs_rewind);
        assert!((adj_ok.smoothed_offset_ticks - 1.0).abs() < 1e-6);

        // Sudden 10-tick drift triggers rewind.
        let mut drifted = ClientClockSync::default();
        let adj_drift = drifted.record_sync(
            TimeSync {
                server_tick: 200,
                server_unix_ms: 10_000,
            },
            210,
            100.0,
        );
        assert!(adj_drift.needs_rewind);
        assert_eq!(adj_drift.target_server_tick, 201);
    }
}
