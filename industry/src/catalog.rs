use serde::{Deserialize, Serialize};

use cosmos_core::text::GameStr;
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineDef {
    pub name: GameStr,
    pub material: MaterialId,
    pub max_input_slots: u8,
    pub max_output_slots: u8,
    pub base_power_watts: f32,
}

#[derive(Debug, Default, Clone)]
pub struct MachineRegistry {
    machines: Vec<MachineDef>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticMachineDef {
    pub name: &'static str,
    pub material: MaterialId,
    pub max_input_slots: u8,
    pub max_output_slots: u8,
    pub base_power_watts: f32,
}

impl MachineRegistry {
    #[must_use]
    pub fn from_static_machines(machines: &'static [StaticMachineDef]) -> Self {
        Self::new(
            machines
                .iter()
                .map(|machine| MachineDef {
                    name: GameStr::Borrowed(machine.name),
                    material: machine.material,
                    max_input_slots: machine.max_input_slots,
                    max_output_slots: machine.max_output_slots,
                    base_power_watts: machine.base_power_watts,
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn new(machines: Vec<MachineDef>) -> Self {
        for machine in &machines {
            assert!(!machine.name.is_empty(), "machine names must not be empty");
            assert!(
                machine.max_input_slots > 0,
                "machine {} must have input slots",
                machine.name
            );
            assert!(
                machine.max_output_slots > 0,
                "machine {} must have output slots",
                machine.name
            );
        }
        Self { machines }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct MachineTable {
            machine: Vec<MachineDef>,
        }

        let parsed: MachineTable = toml::from_str(input)?;
        Ok(Self::new(parsed.machine))
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<&MachineDef> {
        self.machines.get(index)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.machines.len()
    }

    /// Whether the registry is empty. An empty registry means nothing was
    /// loaded, which callers check for rather than meeting it later as a
    /// lookup failure.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.machines.is_empty()
    }

    #[must_use]
    pub fn get_by_material(&self, material: MaterialId) -> Option<&MachineDef> {
        self.machines
            .iter()
            .find(|machine| machine.material == material)
    }

    pub fn iter(&self) -> impl Iterator<Item = &MachineDef> {
        self.machines.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::MachineRegistry;

    #[test]
    fn loads_machine_registry_from_assets() {
        let machines = MachineRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/machines.toml"
        )))
        .expect("parse machines.toml");
        assert_eq!(machines.len(), 3);
        assert_eq!(
            machines.get(0).expect("first machine").name.as_ref(),
            "furnace"
        );
    }
}
