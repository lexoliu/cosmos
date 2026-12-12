use bitcode::{Decode, Encode};
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Encode, Decode)]
pub struct CellOffset {
    pub dx: i16,
    pub dy: i16,
    pub dz: i16,
}

impl CellOffset {
    #[must_use]
    pub const fn new(dx: i16, dy: i16, dz: i16) -> Self {
        Self { dx, dy, dz }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum AgricultureSensorKind {
    SoilMoisture,
    SoilNutrient,
    CropStage,
    CropHarvestable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct AgricultureSensorRequest {
    pub kind: AgricultureSensorKind,
    pub offset: CellOffset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum AgricultureActuator {
    Harvest {
        offset: CellOffset,
    },
    Plant {
        offset: CellOffset,
        seed_material: MaterialId,
    },
    Fertilize {
        offset: CellOffset,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum SignalIoRequest {
    Read {
        offset: CellOffset,
        channel: u8,
    },
    Write {
        offset: CellOffset,
        value: u8,
        channel: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum ContainerRequest {
    List {
        offset: CellOffset,
    },
    Insert {
        offset: CellOffset,
        material: MaterialId,
        count: u16,
    },
    Extract {
        offset: CellOffset,
        material: MaterialId,
        count: u16,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum BeltRequest {
    Speed { offset: CellOffset },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum SorterRequest {
    SetFilter {
        offset: CellOffset,
        material: MaterialId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum MachineRequest {
    Status {
        offset: CellOffset,
    },
    Recipe {
        offset: CellOffset,
    },
    Progress {
        offset: CellOffset,
    },
    SetRecipe {
        offset: CellOffset,
        recipe_name: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub enum PowerRequest {
    Supply { offset: CellOffset },
    Demand { offset: CellOffset },
    Satisfaction { offset: CellOffset },
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum ScriptApiRequest {
    AgricultureSensor(AgricultureSensorRequest),
    AgricultureActuator(AgricultureActuator),
    Signal(SignalIoRequest),
    Container(ContainerRequest),
    Belt(BeltRequest),
    Sorter(SorterRequest),
    Machine(MachineRequest),
    Power(PowerRequest),
}

#[cfg(test)]
mod tests {
    use super::{
        AgricultureActuator, AgricultureSensorKind, AgricultureSensorRequest, CellOffset,
        MachineRequest, ScriptApiRequest,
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
    fn machine_requests_preserve_recipe_name_payload() {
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
    }
}
