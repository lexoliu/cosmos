use bitcode::{Decode, Encode};
use cosmos_core::voxel::MaterialId;

/// Relative voxel offset from a processor block, encoded in `i16` to match `assets/wit/processor.wit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct CellOffset {
    /// Relative X offset in voxels (metres).
    pub dx: i16,
    /// Relative Y offset in voxels (metres).
    pub dy: i16,
    /// Relative Z offset in voxels (metres).
    pub dz: i16,
}

impl CellOffset {
    /// Creates a new relative voxel offset.
    #[must_use]
    pub const fn new(dx: i16, dy: i16, dz: i16) -> Self {
        Self { dx, dy, dz }
    }
}

/// 3D SI vector (`m` or `m/s`) matching `cosmos:processor/types.vec3`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Encode, Decode)]
pub struct ScriptVec3 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
}

impl ScriptVec3 {
    /// Creates a new 3D vector.
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

/// Orbital elements in SI units matching `cosmos:processor/types.orbit-elements`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitElements {
    /// Semi-major axis in metres.
    pub semi_major_axis_m: f64,
    /// Dimensionless orbital eccentricity.
    pub eccentricity: f64,
    /// Orbital inclination in radians.
    pub inclination_rad: f64,
    /// Periapsis altitude/radius in metres.
    pub periapsis_m: f64,
    /// Apoapsis altitude/radius in metres.
    pub apoapsis_m: f64,
}

/// Hohmann transfer burn plan in SI units matching `cosmos:processor/types.hohmann-plan`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HohmannPlan {
    /// First burn delta-v in `m/s`.
    pub burn1_dv: f64,
    /// Second burn delta-v in `m/s`.
    pub burn2_dv: f64,
    /// Transfer time in seconds.
    pub transfer_time_s: f64,
}

/// Radar contact sample matching `cosmos:processor/types.radar-contact`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarContact {
    /// Entity/body identifier.
    pub id: u64,
    /// Relative or world position in metres (`f32`).
    pub pos: ScriptVec3,
    /// Velocity in `m/s`.
    pub velocity: ScriptVec3,
}

/// Creature information matching `cosmos:processor/types.creature-info`.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatureInfo {
    /// Creature identifier.
    pub id: u64,
    /// Species identifier key.
    pub species: String,
    /// Position in metres (`f32`).
    pub pos: ScriptVec3,
    /// Health value (`0..100` or SI health scalar).
    pub health: f32,
}

/// Machine status matching `cosmos:processor/types.machine-status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum MachineStatus {
    /// Machine has no active work.
    Idle,
    /// Machine is actively processing its recipe.
    Working,
    /// Machine output buffer is full (backpressure).
    Blocked,
    /// Machine lacks sufficient electrical power.
    Unpowered,
}

impl MachineStatus {
    /// Returns the canonical lowercase string name used in Python bindings.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Working => "working",
            Self::Blocked => "blocked",
            Self::Unpowered => "unpowered",
        }
    }
}

/// Log severity matching `cosmos:processor/types.log-level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub enum ScriptLogLevel {
    /// Verbose trace diagnostics.
    Trace,
    /// Debug diagnostics.
    Debug,
    /// Informational message.
    Info,
    /// Warning condition.
    Warn,
    /// Error condition.
    Error,
}

impl ScriptLogLevel {
    /// Parses a lowercase canonical WIT log level name.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "trace" => Some(Self::Trace),
            "debug" => Some(Self::Debug),
            "info" => Some(Self::Info),
            "warn" => Some(Self::Warn),
            "error" => Some(Self::Error),
            _ => None,
        }
    }

    /// Returns the canonical lowercase WIT log level name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

/// Agriculture sensor query kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum AgricultureSensorKind {
    /// Volumetric soil moisture (`0..1`).
    SoilMoisture,
    /// Soil nutrient fraction (`0..1`).
    SoilNutrient,
    /// Current discrete crop growth stage.
    CropStage,
    /// Whether crop is ready for harvest.
    CropHarvestable,
}

/// Agriculture sensor request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct AgricultureSensorRequest {
    /// Kind of query.
    pub kind: AgricultureSensorKind,
    /// Target offset relative to the processor.
    pub offset: CellOffset,
}

/// Agriculture actuator command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum AgricultureActuator {
    /// Harvest mature crop.
    Harvest {
        /// Target offset.
        offset: CellOffset,
    },
    /// Plant seed material on soil.
    Plant {
        /// Target offset.
        offset: CellOffset,
        /// Seed material ID.
        seed_material: MaterialId,
    },
    /// Apply fertilizer to soil.
    Fertilize {
        /// Target offset.
        offset: CellOffset,
    },
}

/// Signal I/O request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum SignalIoRequest {
    /// Read a signal channel strength (`0..=15`).
    Read {
        /// Target offset.
        offset: CellOffset,
        /// Signal channel (`0..=15`).
        channel: u8,
    },
    /// Write a signal channel strength (`0..=15`).
    Write {
        /// Target offset.
        offset: CellOffset,
        /// Signal channel (`0..=15`).
        channel: u8,
        /// Signal strength (`0..=15`).
        value: u8,
    },
}

/// Container logistics request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum ContainerRequest {
    /// List container contents.
    List {
        /// Target offset.
        offset: CellOffset,
    },
    /// Insert items into a container.
    Insert {
        /// Target offset.
        offset: CellOffset,
        /// Material ID.
        material: MaterialId,
        /// Stack count.
        count: u16,
    },
    /// Extract items from a container.
    Extract {
        /// Target offset.
        offset: CellOffset,
        /// Material ID.
        material: MaterialId,
        /// Stack count.
        count: u16,
    },
}

/// Belt logistics request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum BeltRequest {
    /// Query belt linear speed in `m/s`.
    Speed {
        /// Target offset.
        offset: CellOffset,
    },
}

/// Sorter logistics request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum SorterRequest {
    /// Configure sorter filter material ID.
    SetFilter {
        /// Target offset.
        offset: CellOffset,
        /// Filter material ID.
        material: MaterialId,
    },
}

/// Machine I/O request.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum MachineRequest {
    /// Read machine status enum.
    Status {
        /// Target offset.
        offset: CellOffset,
    },
    /// Read machine progress (`0..1`).
    Progress {
        /// Target offset.
        offset: CellOffset,
    },
    /// Configure active machine recipe by name.
    SetRecipe {
        /// Target offset.
        offset: CellOffset,
        /// Recipe key.
        recipe_name: String,
    },
}

/// Power network I/O request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum PowerRequest {
    /// Query supply in watts.
    Supply {
        /// Target offset.
        offset: CellOffset,
    },
    /// Query demand in watts.
    Demand {
        /// Target offset.
        offset: CellOffset,
    },
    /// Query satisfaction ratio (`0..1`).
    Satisfaction {
        /// Target offset.
        offset: CellOffset,
    },
}

/// Unified typed script API request descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum ScriptApiRequest {
    /// Agriculture sensor query.
    AgricultureSensor(AgricultureSensorRequest),
    /// Agriculture actuator command.
    AgricultureActuator(AgricultureActuator),
    /// Signal I/O operation.
    Signal(SignalIoRequest),
    /// Container operation.
    Container(ContainerRequest),
    /// Belt operation.
    Belt(BeltRequest),
    /// Sorter operation.
    Sorter(SorterRequest),
    /// Machine operation.
    Machine(MachineRequest),
    /// Power grid query.
    Power(PowerRequest),
}

#[cfg(test)]
mod tests {
    use super::{
        AgricultureActuator, AgricultureSensorKind, AgricultureSensorRequest, CellOffset,
        MachineRequest, ScriptApiRequest, ScriptLogLevel,
    };

    #[test]
    fn agriculture_requests_preserve_offsets_and_payloads() {
        let sensor = ScriptApiRequest::AgricultureSensor(AgricultureSensorRequest {
            kind: AgricultureSensorKind::CropHarvestable,
            offset: CellOffset::new(1, 0, -1),
        });
        assert!(matches!(
            sensor,
            ScriptApiRequest::AgricultureSensor(AgricultureSensorRequest {
                kind: AgricultureSensorKind::CropHarvestable,
                offset: CellOffset {
                    dx: 1,
                    dy: 0,
                    dz: -1
                },
            })
        ));

        let actuator = ScriptApiRequest::AgricultureActuator(AgricultureActuator::Plant {
            offset: CellOffset::new(0, 1, 0),
            seed_material: 7,
        });
        assert!(matches!(
            actuator,
            ScriptApiRequest::AgricultureActuator(AgricultureActuator::Plant {
                seed_material: 7,
                ..
            })
        ));
    }

    #[test]
    fn machine_requests_and_log_levels_round_trip() {
        let request = ScriptApiRequest::Machine(MachineRequest::SetRecipe {
            offset: CellOffset::new(1, 0, 0),
            recipe_name: "iron_ingot".to_owned(),
        });
        assert!(matches!(
            request,
            ScriptApiRequest::Machine(MachineRequest::SetRecipe {
                offset: CellOffset {
                    dx: 1,
                    dy: 0,
                    dz: 0
                },
                recipe_name
            }) if recipe_name == "iron_ingot"
        ));
        for level in [
            ScriptLogLevel::Trace,
            ScriptLogLevel::Debug,
            ScriptLogLevel::Info,
            ScriptLogLevel::Warn,
            ScriptLogLevel::Error,
        ] {
            assert_eq!(ScriptLogLevel::parse(level.as_str()), Some(level));
        }
        assert_eq!(ScriptLogLevel::parse("fatal"), None);
    }
}
