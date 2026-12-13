//! Server-side anti-cheat validation for reach, movement speed, inventory ownership,
//! installed compute chips, rate limits, and anomaly strike tracking.
//!
//! Anti-cheat is purely authoritative on the server: every client block mutation, script
//! deployment, and movement transition is checked against SI physical bounds and server
//! inventory/chip state before mutating world state.

use cosmos_core::coord::WorldPos;
use cosmos_core::script::{ComputeChip, ScriptProgram};
use cosmos_core::voxel::MaterialId;
use glam::DVec3;

use crate::interest::world_pos_center;
use crate::protocol::Tick;
use crate::time_sync::SERVER_TICK_HZ;

/// Default maximum player reach distance in SI metres for block edits and processor interaction.
pub const DEFAULT_MAX_REACH_M: f64 = 6.0;

/// Default maximum horizontal (tangent-plane) player movement speed in SI m/s (sprint + margin).
pub const DEFAULT_MAX_HORIZONTAL_SPEED_MPS: f64 = 9.0;

/// Default maximum radial (vertical / freefall / jump) speed tolerance in SI m/s.
pub const DEFAULT_MAX_VERTICAL_SPEED_MPS: f64 = 60.0;

/// Default maximum single-tick displacement before flagging teleportation in SI metres.
pub const DEFAULT_MAX_STEP_DISPLACEMENT_M: f64 = 4.0;

/// Default maximum voxel mutations accepted per client per 1-second window.
pub const DEFAULT_MAX_VOXEL_OPS_PER_SEC: u32 = 20;

/// Default maximum script save/run/stop commands accepted per client per 1-second window.
pub const DEFAULT_MAX_SCRIPT_OPS_PER_SEC: u32 = 4;

/// Default maximum total script payload bytes (editor buffer + executable program) per save.
pub const DEFAULT_MAX_SCRIPT_PAYLOAD_BYTES: usize = 256 * 1024;

/// Default accumulated anomaly strikes before the server recommends disconnecting the peer.
pub const DEFAULT_ANOMALY_KICK_THRESHOLD: u32 = 10;

/// Authoritative server anti-cheat thresholds (strictly in SI units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntiCheatConfig {
    /// Maximum Euclidean interaction reach from player eye position to target voxel center (m).
    pub max_reach_m: f64,
    /// Maximum allowed tangent-plane movement speed (m/s).
    pub max_horizontal_speed_mps: f64,
    /// Maximum allowed radial speed (jump / terminal fall velocity) (m/s).
    pub max_vertical_speed_mps: f64,
    /// Hard per-tick displacement cap to catch instant teleports (m).
    pub max_step_displacement_m: f64,
    /// Maximum voxel place/remove requests per 1-second (20-tick) window.
    pub max_voxel_ops_per_second: u32,
    /// Maximum script save/run/stop requests per 1-second (20-tick) window.
    pub max_script_ops_per_second: u32,
    /// Hard wire cap on combined script editor + executable bytes.
    pub max_script_payload_bytes: usize,
    /// Number of anomaly strikes after which the peer should be disconnected.
    pub anomaly_kick_threshold: u32,
}

impl Default for AntiCheatConfig {
    fn default() -> Self {
        Self {
            max_reach_m: DEFAULT_MAX_REACH_M,
            max_horizontal_speed_mps: DEFAULT_MAX_HORIZONTAL_SPEED_MPS,
            max_vertical_speed_mps: DEFAULT_MAX_VERTICAL_SPEED_MPS,
            max_step_displacement_m: DEFAULT_MAX_STEP_DISPLACEMENT_M,
            max_voxel_ops_per_second: DEFAULT_MAX_VOXEL_OPS_PER_SEC,
            max_script_ops_per_second: DEFAULT_MAX_SCRIPT_OPS_PER_SEC,
            max_script_payload_bytes: DEFAULT_MAX_SCRIPT_PAYLOAD_BYTES,
            anomaly_kick_threshold: DEFAULT_ANOMALY_KICK_THRESHOLD,
        }
    }
}

/// Action category subject to per-second rate limiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RateLimitedAction {
    /// Voxel place or remove command.
    VoxelMutation,
    /// Processor script save, run, or stop command.
    ScriptMutation,
}

/// Typed authoritative rejection returned when a client command violates physical or gameplay rules.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AntiCheatViolation {
    /// Coordinate, velocity, or time delta was `NaN`, infinite, or non-positive.
    #[error("non-finite or invalid physical quantity in client action")]
    NonFiniteQuantity,
    /// Target block lies outside the player's maximum reach radius.
    #[error("target {target:?} is {distance_m:.2} m away, exceeding max reach {max_reach_m:.2} m")]
    ReachExceeded {
        /// Actual Euclidean distance in metres.
        distance_m: f64,
        /// Configured maximum reach in metres.
        max_reach_m: f64,
        /// Target voxel coordinate.
        target: WorldPos,
    },
    /// Player displacement exceeded tangent or radial speed limits.
    #[error(
        "movement speed {speed_mps:.2} m/s exceeds limit {max_speed_mps:.2} m/s over {dt_seconds:.4} s"
    )]
    SpeedExceeded {
        /// Observed speed in m/s.
        speed_mps: f64,
        /// Maximum permitted speed in m/s.
        max_speed_mps: f64,
        /// Elapsed step duration in seconds.
        dt_seconds: f64,
    },
    /// Single-step displacement exceeded the hard teleport cap.
    #[error(
        "single-step displacement {displacement_m:.2} m exceeds teleport cap {max_step_m:.2} m"
    )]
    TeleportDetected {
        /// Observed displacement in metres.
        displacement_m: f64,
        /// Configured single-step cap in metres.
        max_step_m: f64,
    },
    /// Client attempted to place a vacuum/air or invalid material.
    #[error("cannot place non-solid/vacuum material id {material}")]
    InvalidPlacementMaterial {
        /// Rejected material ID.
        material: MaterialId,
    },
    /// Client attempted to place a block without sufficient inventory ownership.
    #[error(
        "insufficient inventory for material {material}: required {required}, available {available}"
    )]
    MissingInventoryMaterial {
        /// Requested material ID.
        material: MaterialId,
        /// Required unit count.
        required: u32,
        /// Authoritative inventory count held by the player.
        available: u32,
    },
    /// Client attempted to save, run, or stop a script at a block without an installed compute chip.
    #[error("no installed compute chip at processor position {pos:?}")]
    MissingInstalledChip {
        /// Target processor block coordinate.
        pos: WorldPos,
    },
    /// Script payload exceeded the server's hard byte cap.
    #[error("script payload {bytes} bytes exceeds server limit {max_bytes} bytes")]
    ScriptPayloadTooLarge {
        /// Combined editor + program byte count.
        bytes: usize,
        /// Server limit in bytes.
        max_bytes: usize,
    },
    /// Executable program exceeded the installed [`ComputeChip`]'s memory quota.
    #[error(
        "script executable ({payload_bytes} bytes) exceeds installed {chip:?} memory quota ({max_bytes} bytes)"
    )]
    ScriptExceedsChipQuota {
        /// Installed compute chip tier.
        chip: ComputeChip,
        /// Executable program byte length.
        payload_bytes: usize,
        /// Installed chip's maximum memory quota.
        max_bytes: usize,
    },
    /// Client exceeded the per-second command frequency cap.
    #[error("rate limit exceeded for {action:?}: {count} ops in 1 s window (limit {limit})")]
    RateLimitExceeded {
        /// Rate-limited command family.
        action: RateLimitedAction,
        /// Attempted count in current 1-second window.
        count: u32,
        /// Configured limit per second.
        limit: u32,
    },
}

/// Accumulated per-player anomaly statistics tracked by the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AnomalyStats {
    /// Count of out-of-reach block or processor interaction attempts.
    pub reach_violations: u32,
    /// Count of speed-hack or teleport displacement rejections.
    pub speed_violations: u32,
    /// Count of missing-inventory placement rejections.
    pub inventory_violations: u32,
    /// Count of missing-chip or over-quota script rejections.
    pub chip_violations: u32,
    /// Count of command rate-limit rejections.
    pub rate_limit_violations: u32,
    /// Total accumulated anti-cheat anomaly strikes.
    pub total_strikes: u32,
}

impl AnomalyStats {
    /// Records one violation into the matching counter and increments `total_strikes`.
    pub const fn record(&mut self, violation: &AntiCheatViolation) {
        match violation {
            AntiCheatViolation::ReachExceeded { .. } => {
                self.reach_violations = self.reach_violations.saturating_add(1);
            }
            AntiCheatViolation::SpeedExceeded { .. }
            | AntiCheatViolation::TeleportDetected { .. }
            | AntiCheatViolation::NonFiniteQuantity => {
                self.speed_violations = self.speed_violations.saturating_add(1);
            }
            AntiCheatViolation::MissingInventoryMaterial { .. }
            | AntiCheatViolation::InvalidPlacementMaterial { .. } => {
                self.inventory_violations = self.inventory_violations.saturating_add(1);
            }
            AntiCheatViolation::MissingInstalledChip { .. }
            | AntiCheatViolation::ScriptPayloadTooLarge { .. }
            | AntiCheatViolation::ScriptExceedsChipQuota { .. } => {
                self.chip_violations = self.chip_violations.saturating_add(1);
            }
            AntiCheatViolation::RateLimitExceeded { .. } => {
                self.rate_limit_violations = self.rate_limit_violations.saturating_add(1);
            }
        }
        self.total_strikes = self.total_strikes.saturating_add(1);
    }

    /// Returns `true` once total strikes reach or exceed `config.anomaly_kick_threshold`.
    #[must_use]
    pub const fn should_disconnect(&self, config: &AntiCheatConfig) -> bool {
        self.total_strikes >= config.anomaly_kick_threshold
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TickWindowCounter {
    window_start_tick: u64,
    count: u32,
}

impl TickWindowCounter {
    const fn record(&mut self, now_tick: Tick, limit: u32) -> Result<(), u32> {
        if now_tick.0.saturating_sub(self.window_start_tick) >= SERVER_TICK_HZ {
            self.window_start_tick = now_tick.0;
            self.count = 0;
        }
        let next = self.count.saturating_add(1);
        if next > limit {
            return Err(next);
        }
        self.count = next;
        Ok(())
    }
}

/// Stateful per-player server-side anti-cheat validator and anomaly tracker.
#[derive(Debug, Clone)]
pub struct PlayerAntiCheatValidator {
    config: AntiCheatConfig,
    stats: AnomalyStats,
    voxel_ops_window: TickWindowCounter,
    script_ops_window: TickWindowCounter,
}

impl PlayerAntiCheatValidator {
    /// Creates a new per-player validator with the given [`AntiCheatConfig`].
    #[must_use]
    pub fn new(config: AntiCheatConfig) -> Self {
        Self {
            config,
            stats: AnomalyStats::default(),
            voxel_ops_window: TickWindowCounter::default(),
            script_ops_window: TickWindowCounter::default(),
        }
    }

    /// Returns the active [`AntiCheatConfig`].
    #[must_use]
    pub const fn config(&self) -> &AntiCheatConfig {
        &self.config
    }

    /// Returns accumulated anomaly statistics for this player.
    #[must_use]
    pub const fn stats(&self) -> AnomalyStats {
        self.stats
    }

    /// Returns `true` if accumulated anomaly strikes reached the kick threshold.
    #[must_use]
    pub const fn should_disconnect(&self) -> bool {
        self.stats.should_disconnect(&self.config)
    }

    /// Validates that `target` lies within `max_reach_m` of `player_eye_pos`.
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation::NonFiniteQuantity`] or [`AntiCheatViolation::ReachExceeded`].
    pub fn validate_reach(
        &mut self,
        player_eye_pos: DVec3,
        target: WorldPos,
    ) -> Result<(), AntiCheatViolation> {
        let result = check_reach(player_eye_pos, target, self.config.max_reach_m);
        if let Err(ref violation) = result {
            self.stats.record(violation);
        }
        result
    }

    /// Validates a player movement step between `prev_pos` and `next_pos` over `dt_seconds`,
    /// decomposing velocity into tangent-plane and radial components relative to `radial_up`.
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation`] when speed, teleport, or finite bounds are violated.
    pub fn validate_movement(
        &mut self,
        prev_pos: DVec3,
        next_pos: DVec3,
        dt_seconds: f64,
        radial_up: DVec3,
    ) -> Result<(), AntiCheatViolation> {
        let result = check_movement(prev_pos, next_pos, dt_seconds, radial_up, &self.config);
        if let Err(ref violation) = result {
            self.stats.record(violation);
        }
        result
    }

    /// Validates a `PlaceVoxel` request: rate limit, reach distance, valid solid material, and
    /// server-authoritative inventory ownership (`available_inventory >= 1`).
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation`] when rate-limited, out of reach, non-solid, or lacking inventory.
    pub fn validate_place_voxel(
        &mut self,
        player_eye_pos: DVec3,
        target: WorldPos,
        material: MaterialId,
        available_inventory: u32,
        now_tick: Tick,
    ) -> Result<(), AntiCheatViolation> {
        if let Err(count) = self
            .voxel_ops_window
            .record(now_tick, self.config.max_voxel_ops_per_second)
        {
            let violation = AntiCheatViolation::RateLimitExceeded {
                action: RateLimitedAction::VoxelMutation,
                count,
                limit: self.config.max_voxel_ops_per_second,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        self.validate_reach(player_eye_pos, target)?;

        if material <= 1 {
            let violation = AntiCheatViolation::InvalidPlacementMaterial { material };
            self.stats.record(&violation);
            return Err(violation);
        }

        if available_inventory < 1 {
            let violation = AntiCheatViolation::MissingInventoryMaterial {
                material,
                required: 1,
                available: available_inventory,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        Ok(())
    }

    /// Validates a `RemoveVoxel` request: rate limit and reach distance.
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation`] when rate-limited or out of reach.
    pub fn validate_remove_voxel(
        &mut self,
        player_eye_pos: DVec3,
        target: WorldPos,
        now_tick: Tick,
    ) -> Result<(), AntiCheatViolation> {
        if let Err(count) = self
            .voxel_ops_window
            .record(now_tick, self.config.max_voxel_ops_per_second)
        {
            let violation = AntiCheatViolation::RateLimitExceeded {
                action: RateLimitedAction::VoxelMutation,
                count,
                limit: self.config.max_voxel_ops_per_second,
            };
            self.stats.record(&violation);
            return Err(violation);
        }
        self.validate_reach(player_eye_pos, target)
    }

    /// Validates a `ScriptSave` request: rate limit, reach distance, installed compute chip
    /// presence, server payload size limit, and installed chip memory quota.
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation`] when rate-limited, out of reach, missing a chip, or oversized.
    pub fn validate_script_save(
        &mut self,
        player_eye_pos: DVec3,
        processor_pos: WorldPos,
        installed_chip: Option<ComputeChip>,
        editor_buffer: &str,
        program: &ScriptProgram,
        now_tick: Tick,
    ) -> Result<ComputeChip, AntiCheatViolation> {
        if let Err(count) = self
            .script_ops_window
            .record(now_tick, self.config.max_script_ops_per_second)
        {
            let violation = AntiCheatViolation::RateLimitExceeded {
                action: RateLimitedAction::ScriptMutation,
                count,
                limit: self.config.max_script_ops_per_second,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        self.validate_reach(player_eye_pos, processor_pos)?;

        let Some(chip) = installed_chip else {
            let violation = AntiCheatViolation::MissingInstalledChip { pos: processor_pos };
            self.stats.record(&violation);
            return Err(violation);
        };

        let program_bytes = match program {
            ScriptProgram::Python(py) => py.source_text.len(),
            ScriptProgram::Wasm(wasm) => wasm.component_bytes.len(),
        };
        let total_bytes = editor_buffer.len().saturating_add(program_bytes);
        if total_bytes > self.config.max_script_payload_bytes {
            let violation = AntiCheatViolation::ScriptPayloadTooLarge {
                bytes: total_bytes,
                max_bytes: self.config.max_script_payload_bytes,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        let chip_max_bytes = chip.quota().max_memory_bytes;
        if program_bytes > chip_max_bytes {
            let violation = AntiCheatViolation::ScriptExceedsChipQuota {
                chip,
                payload_bytes: program_bytes,
                max_bytes: chip_max_bytes,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        Ok(chip)
    }

    /// Validates `ScriptRun` or `ScriptStop`: rate limit, reach distance, and installed compute chip.
    ///
    /// # Errors
    /// Returns [`AntiCheatViolation`] when rate-limited, out of reach, or missing an installed chip.
    pub fn validate_script_control(
        &mut self,
        player_eye_pos: DVec3,
        processor_pos: WorldPos,
        installed_chip: Option<ComputeChip>,
        now_tick: Tick,
    ) -> Result<ComputeChip, AntiCheatViolation> {
        if let Err(count) = self
            .script_ops_window
            .record(now_tick, self.config.max_script_ops_per_second)
        {
            let violation = AntiCheatViolation::RateLimitExceeded {
                action: RateLimitedAction::ScriptMutation,
                count,
                limit: self.config.max_script_ops_per_second,
            };
            self.stats.record(&violation);
            return Err(violation);
        }

        self.validate_reach(player_eye_pos, processor_pos)?;

        let Some(chip) = installed_chip else {
            let violation = AntiCheatViolation::MissingInstalledChip { pos: processor_pos };
            self.stats.record(&violation);
            return Err(violation);
        };

        Ok(chip)
    }
}

/// Stateless reach distance check in SI metres.
///
/// # Errors
/// Returns [`AntiCheatViolation::NonFiniteQuantity`] or [`AntiCheatViolation::ReachExceeded`].
pub fn check_reach(
    player_eye_pos: DVec3,
    target: WorldPos,
    max_reach_m: f64,
) -> Result<(), AntiCheatViolation> {
    if !player_eye_pos.is_finite() || !max_reach_m.is_finite() || max_reach_m < 0.0 {
        return Err(AntiCheatViolation::NonFiniteQuantity);
    }
    let target_center = world_pos_center(target);
    let distance_m = player_eye_pos.distance(target_center);
    if !distance_m.is_finite() {
        return Err(AntiCheatViolation::NonFiniteQuantity);
    }
    if distance_m > max_reach_m {
        return Err(AntiCheatViolation::ReachExceeded {
            distance_m,
            max_reach_m,
            target,
        });
    }
    Ok(())
}

/// Stateless radial/tangent movement speed and teleport check in SI units.
///
/// # Errors
/// Returns [`AntiCheatViolation`] when displacement or velocity exceeds configured physical bounds.
pub fn check_movement(
    prev_pos: DVec3,
    next_pos: DVec3,
    dt_seconds: f64,
    radial_up: DVec3,
    config: &AntiCheatConfig,
) -> Result<(), AntiCheatViolation> {
    if !prev_pos.is_finite()
        || !next_pos.is_finite()
        || !dt_seconds.is_finite()
        || dt_seconds <= 0.0
        || !radial_up.is_finite()
    {
        return Err(AntiCheatViolation::NonFiniteQuantity);
    }

    let delta = next_pos - prev_pos;
    let displacement_m = delta.length();
    if !displacement_m.is_finite() {
        return Err(AntiCheatViolation::NonFiniteQuantity);
    }
    if displacement_m > config.max_step_displacement_m {
        return Err(AntiCheatViolation::TeleportDetected {
            displacement_m,
            max_step_m: config.max_step_displacement_m,
        });
    }

    let up = if radial_up.length_squared() > 1e-12 {
        radial_up.normalize()
    } else {
        DVec3::Y
    };
    let radial_disp = delta.dot(up).abs();
    let tangent_disp = (delta - up * delta.dot(up)).length();

    let horizontal_speed = tangent_disp / dt_seconds;
    if horizontal_speed > config.max_horizontal_speed_mps {
        return Err(AntiCheatViolation::SpeedExceeded {
            speed_mps: horizontal_speed,
            max_speed_mps: config.max_horizontal_speed_mps,
            dt_seconds,
        });
    }

    let vertical_speed = radial_disp / dt_seconds;
    if vertical_speed > config.max_vertical_speed_mps {
        return Err(AntiCheatViolation::SpeedExceeded {
            speed_mps: vertical_speed,
            max_speed_mps: config.max_vertical_speed_mps,
            dt_seconds,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram};
    use glam::DVec3;

    use super::{AntiCheatConfig, AntiCheatViolation, PlayerAntiCheatValidator};
    use crate::protocol::Tick;

    #[test]
    fn rejects_out_of_reach_missing_inventory_speed_hack_and_missing_chip() {
        let mut validator = PlayerAntiCheatValidator::new(AntiCheatConfig::default());
        let eye = DVec3::new(0.0, 1.6, 0.0);

        // 1. Out-of-reach block placement rejected.
        let reach_err = validator
            .validate_place_voxel(eye, WorldPos { x: 25, y: 1, z: 0 }, 2, 10, Tick(1))
            .expect_err("25 m placement must fail reach check");
        assert!(matches!(
            reach_err,
            AntiCheatViolation::ReachExceeded { .. }
        ));

        // 2. Missing inventory rejected even within reach.
        let inv_err = validator
            .validate_place_voxel(eye, WorldPos { x: 2, y: 1, z: 0 }, 2, 0, Tick(2))
            .expect_err("0 inventory count must be rejected");
        assert!(matches!(
            inv_err,
            AntiCheatViolation::MissingInventoryMaterial {
                material: 2,
                required: 1,
                available: 0
            }
        ));

        // 3. Valid placement within reach and inventory succeeds.
        validator
            .validate_place_voxel(eye, WorldPos { x: 2, y: 1, z: 0 }, 2, 5, Tick(3))
            .expect("valid placement allowed");

        // 4. Horizontal speed hack rejected (2 m in 0.05 s = 40 m/s > 9 m/s).
        let speed_err = validator
            .validate_movement(DVec3::ZERO, DVec3::new(2.0, 0.0, 0.0), 0.05, DVec3::Y)
            .expect_err("40 m/s sprint hack must be rejected");
        assert!(matches!(
            speed_err,
            AntiCheatViolation::SpeedExceeded { .. }
        ));

        // 5. Teleport rejected.
        let tp_err = validator
            .validate_movement(DVec3::ZERO, DVec3::new(100.0, 0.0, 0.0), 0.05, DVec3::Y)
            .expect_err("100 m teleport must be rejected");
        assert!(matches!(
            tp_err,
            AntiCheatViolation::TeleportDetected { .. }
        ));

        // 6. Script save without installed compute chip rejected.
        let program = ScriptProgram::Python(PythonSource {
            source_text: "print('hi')".to_owned(),
        });
        let chip_err = validator
            .validate_script_save(
                eye,
                WorldPos { x: 1, y: 1, z: 0 },
                None,
                "print('hi')",
                &program,
                Tick(4),
            )
            .expect_err("missing installed chip must be rejected");
        assert!(matches!(
            chip_err,
            AntiCheatViolation::MissingInstalledChip { .. }
        ));

        // 7. Script save with installed chip within reach succeeds.
        let installed = validator
            .validate_script_save(
                eye,
                WorldPos { x: 1, y: 1, z: 0 },
                Some(ComputeChip::SiliconControl),
                "print('hi')",
                &program,
                Tick(5),
            )
            .expect("valid script save allowed");
        assert_eq!(installed, ComputeChip::SiliconControl);

        // Verify anomaly tracking recorded all 5 violations.
        let stats = validator.stats();
        assert_eq!(stats.reach_violations, 1);
        assert_eq!(stats.inventory_violations, 1);
        assert_eq!(stats.speed_violations, 2);
        assert_eq!(stats.chip_violations, 1);
        assert_eq!(stats.total_strikes, 5);
    }
}
