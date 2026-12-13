use std::collections::BTreeSet;

use anyhow::{Context, anyhow, bail};
use wit_component::{ComponentEncoder, StringEncoding, embed_component_metadata};
use wit_parser::{Resolve, WorldId, WorldItem};

const PROCESSOR_WORLD_NAME: &str = "processor";
const PROCESSOR_WIT_PATH: &str = "assets/wit/processor.wit";

/// Canonical `assets/wit/processor.wit` source embedded as the single source of truth.
pub const PROCESSOR_WIT_SOURCE: &str = include_str!("../../assets/wit/processor.wit");

/// Canonical WIT capability identifier paired with its 1:1 Python module and function name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapabilitySpec {
    /// Interface name in `assets/wit/processor.wit` (kebab-case).
    pub wit_interface: &'static str,
    /// Function name in `assets/wit/processor.wit` (kebab-case).
    pub wit_function: &'static str,
    /// Mirrored Python module name (`snake_case`).
    pub python_module: &'static str,
    /// Mirrored Python function name (`snake_case`).
    pub python_function: &'static str,
}

/// Ordered list of all 13 canonical Python host modules mirrored from `assets/wit/processor.wit`.
pub const PYTHON_CAPABILITY_MODULES: &[&str] = &[
    "sensor",
    "actuator",
    "radio",
    "disk",
    "system",
    "display",
    "agri",
    "signal_io",
    "logistics_io",
    "machine_io",
    "power_io",
    "orbit",
    "random",
];

/// Single declarative capability table mirrored 1:1 from `assets/wit/processor.wit`.
///
/// Both the `RustPython` module registration and parity tests are driven from this table,
/// and [`verify_wit_capability_table`] asserts an exact bijection with the parsed WIT world.
pub const WIT_CAPABILITIES: &[CapabilitySpec] = &[
    // sensor
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "distance",
        python_module: "sensor",
        python_function: "distance",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "gps",
        python_module: "sensor",
        python_function: "gps",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "velocity",
        python_module: "sensor",
        python_function: "velocity",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "temperature",
        python_module: "sensor",
        python_function: "temperature",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "pressure",
        python_module: "sensor",
        python_function: "pressure",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "voxel",
        python_module: "sensor",
        python_function: "voxel",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "radar",
        python_module: "sensor",
        python_function: "radar",
    },
    CapabilitySpec {
        wit_interface: "sensor",
        wit_function: "creatures",
        python_module: "sensor",
        python_function: "creatures",
    },
    // actuator
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "motor-set-angular-velocity",
        python_module: "actuator",
        python_function: "motor_set_angular_velocity",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "piston-set-target",
        python_module: "actuator",
        python_function: "piston_set_target",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "hinge-set-angle",
        python_module: "actuator",
        python_function: "hinge_set_angle",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "thruster-set-power",
        python_module: "actuator",
        python_function: "thruster_set_power",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "weapon-fire",
        python_module: "actuator",
        python_function: "weapon_fire",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "weapon-target-nearest-creature",
        python_module: "actuator",
        python_function: "weapon_target_nearest_creature",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "weapon-target-creature",
        python_module: "actuator",
        python_function: "weapon_target_creature",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "builder-place",
        python_module: "actuator",
        python_function: "builder_place",
    },
    CapabilitySpec {
        wit_interface: "actuator",
        wit_function: "builder-remove",
        python_module: "actuator",
        python_function: "builder_remove",
    },
    // radio
    CapabilitySpec {
        wit_interface: "radio",
        wit_function: "send",
        python_module: "radio",
        python_function: "send",
    },
    CapabilitySpec {
        wit_interface: "radio",
        wit_function: "recv",
        python_module: "radio",
        python_function: "recv",
    },
    // disk
    CapabilitySpec {
        wit_interface: "disk",
        wit_function: "read",
        python_module: "disk",
        python_function: "read",
    },
    CapabilitySpec {
        wit_interface: "disk",
        wit_function: "write",
        python_module: "disk",
        python_function: "write",
    },
    // system
    CapabilitySpec {
        wit_interface: "system",
        wit_function: "tick",
        python_module: "system",
        python_function: "tick",
    },
    CapabilitySpec {
        wit_interface: "system",
        wit_function: "self-id",
        python_module: "system",
        python_function: "self_id",
    },
    CapabilitySpec {
        wit_interface: "system",
        wit_function: "log",
        python_module: "system",
        python_function: "log",
    },
    // display
    CapabilitySpec {
        wit_interface: "display",
        wit_function: "print",
        python_module: "display",
        python_function: "print",
    },
    CapabilitySpec {
        wit_interface: "display",
        wit_function: "clear",
        python_module: "display",
        python_function: "clear",
    },
    CapabilitySpec {
        wit_interface: "display",
        wit_function: "pixel",
        python_module: "display",
        python_function: "pixel",
    },
    // agri
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "soil-moisture",
        python_module: "agri",
        python_function: "soil_moisture",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "soil-nutrient",
        python_module: "agri",
        python_function: "soil_nutrient",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "crop-stage",
        python_module: "agri",
        python_function: "crop_stage",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "crop-harvestable",
        python_module: "agri",
        python_function: "crop_harvestable",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "harvest",
        python_module: "agri",
        python_function: "harvest",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "plant",
        python_module: "agri",
        python_function: "plant",
    },
    CapabilitySpec {
        wit_interface: "agri",
        wit_function: "fertilize",
        python_module: "agri",
        python_function: "fertilize",
    },
    // signal-io
    CapabilitySpec {
        wit_interface: "signal-io",
        wit_function: "read",
        python_module: "signal_io",
        python_function: "read",
    },
    CapabilitySpec {
        wit_interface: "signal-io",
        wit_function: "write",
        python_module: "signal_io",
        python_function: "write",
    },
    // logistics-io
    CapabilitySpec {
        wit_interface: "logistics-io",
        wit_function: "container-list",
        python_module: "logistics_io",
        python_function: "container_list",
    },
    CapabilitySpec {
        wit_interface: "logistics-io",
        wit_function: "container-insert",
        python_module: "logistics_io",
        python_function: "container_insert",
    },
    CapabilitySpec {
        wit_interface: "logistics-io",
        wit_function: "container-extract",
        python_module: "logistics_io",
        python_function: "container_extract",
    },
    CapabilitySpec {
        wit_interface: "logistics-io",
        wit_function: "belt-speed",
        python_module: "logistics_io",
        python_function: "belt_speed",
    },
    CapabilitySpec {
        wit_interface: "logistics-io",
        wit_function: "sorter-set-filter",
        python_module: "logistics_io",
        python_function: "sorter_set_filter",
    },
    // machine-io
    CapabilitySpec {
        wit_interface: "machine-io",
        wit_function: "status",
        python_module: "machine_io",
        python_function: "status",
    },
    CapabilitySpec {
        wit_interface: "machine-io",
        wit_function: "progress",
        python_module: "machine_io",
        python_function: "progress",
    },
    CapabilitySpec {
        wit_interface: "machine-io",
        wit_function: "set-recipe",
        python_module: "machine_io",
        python_function: "set_recipe",
    },
    // power-io
    CapabilitySpec {
        wit_interface: "power-io",
        wit_function: "supply",
        python_module: "power_io",
        python_function: "supply",
    },
    CapabilitySpec {
        wit_interface: "power-io",
        wit_function: "demand",
        python_module: "power_io",
        python_function: "demand",
    },
    CapabilitySpec {
        wit_interface: "power-io",
        wit_function: "satisfaction",
        python_module: "power_io",
        python_function: "satisfaction",
    },
    // orbit
    CapabilitySpec {
        wit_interface: "orbit",
        wit_function: "current",
        python_module: "orbit",
        python_function: "current",
    },
    CapabilitySpec {
        wit_interface: "orbit",
        wit_function: "hohmann",
        python_module: "orbit",
        python_function: "hohmann",
    },
    CapabilitySpec {
        wit_interface: "orbit",
        wit_function: "circularize",
        python_module: "orbit",
        python_function: "circularize",
    },
    // random
    CapabilitySpec {
        wit_interface: "random",
        wit_function: "next-u64",
        python_module: "random",
        python_function: "next_u64",
    },
    CapabilitySpec {
        wit_interface: "random",
        wit_function: "next-f32",
        python_module: "random",
        python_function: "next_f32",
    },
];

/// Compiles WebAssembly Text (`wat`) targeting `assets/wit/processor.wit` into a validated
/// WebAssembly Component binary.
///
/// # Errors
/// Returns an error if WAT parsing, WIT metadata embedding, or component encoding fails.
pub fn compile_wasm_component(source: &str) -> anyhow::Result<Vec<u8>> {
    let mut core_module =
        wat::parse_str(source).map_err(|error| anyhow!("compile wasm text module: {error}"))?;
    let (resolve, world) = processor_world()?;
    embed_component_metadata(&mut core_module, &resolve, world, StringEncoding::UTF8)
        .context("embed processor WIT metadata into core wasm")?;
    ComponentEncoder::default()
        .module(&core_module)
        .context("load WIT-annotated core wasm for component encoding")?
        .validate(true)
        .encode()
        .context("encode processor component")
}

/// Parses `assets/wit/processor.wit` and resolves the `processor` world.
///
/// # Errors
/// Returns an error if the embedded canonical WIT file fails to parse or lacks the `processor` world.
pub fn processor_world() -> anyhow::Result<(Resolve, WorldId)> {
    let mut resolve = Resolve::default();
    let package = resolve
        .push_str(PROCESSOR_WIT_PATH, PROCESSOR_WIT_SOURCE)
        .context("parse canonical processor WIT package")?;
    let world = resolve
        .select_world(&[package], Some(PROCESSOR_WORLD_NAME))
        .context("select processor WIT world")?;
    Ok((resolve, world))
}

/// Verifies that [`WIT_CAPABILITIES`] is an exact 1:1 bijection with `assets/wit/processor.wit`.
///
/// Also verifies that every Python module and function identifier matches the `snake_case`
/// conversion of its WIT kebab-case name.
///
/// # Errors
/// Returns an error if any WIT import is missing, duplicated, or mismatched in [`WIT_CAPABILITIES`].
pub fn verify_wit_capability_table() -> anyhow::Result<()> {
    let (resolve, world_id) = processor_world()?;
    let world = &resolve.worlds[world_id];

    let mut wit_pairs = BTreeSet::new();
    for (_key, item) in &world.imports {
        let WorldItem::Interface { id, .. } = item else {
            continue;
        };
        let iface = &resolve.interfaces[*id];
        let iface_name = iface
            .name
            .as_deref()
            .ok_or_else(|| anyhow!("anonymous imported WIT interface"))?;
        for func_name in iface.functions.keys() {
            wit_pairs.insert((iface_name.to_owned(), func_name.clone()));
        }
    }

    let mut table_pairs = BTreeSet::new();
    let mut table_modules = BTreeSet::new();
    for cap in WIT_CAPABILITIES {
        let expected_py_mod = cap.wit_interface.replace('-', "_");
        let expected_py_fn = cap.wit_function.replace('-', "_");
        if cap.python_module != expected_py_mod {
            bail!(
                "capability python_module '{}' does not match snake_case of '{}'",
                cap.python_module,
                cap.wit_interface
            );
        }
        if cap.python_function != expected_py_fn {
            bail!(
                "capability python_function '{}' does not match snake_case of '{}'",
                cap.python_function,
                cap.wit_function
            );
        }
        table_modules.insert(cap.python_module);
        if !table_pairs.insert((cap.wit_interface.to_owned(), cap.wit_function.to_owned())) {
            bail!(
                "duplicate capability entry {}.{}",
                cap.wit_interface,
                cap.wit_function
            );
        }
    }

    if wit_pairs != table_pairs {
        let missing: Vec<_> = wit_pairs.difference(&table_pairs).collect();
        let extra: Vec<_> = table_pairs.difference(&wit_pairs).collect();
        bail!(
            "WIT capability table diverges from assets/wit/processor.wit: missing={missing:?}, extra={extra:?}"
        );
    }

    let expected_modules: BTreeSet<&str> = PYTHON_CAPABILITY_MODULES.iter().copied().collect();
    if table_modules != expected_modules {
        bail!(
            "PYTHON_CAPABILITY_MODULES mismatch: expected={expected_modules:?}, actual={table_modules:?}"
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{WIT_CAPABILITIES, verify_wit_capability_table};

    #[test]
    fn capability_table_matches_canonical_processor_wit() {
        verify_wit_capability_table().expect("capability table must match processor.wit 1:1");
        assert_eq!(WIT_CAPABILITIES.len(), 52);
    }
}
