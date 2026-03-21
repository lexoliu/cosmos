use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Solid,
    Liquid,
    Gas,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct OpticalProps {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub emission: f32,
    pub ior: f32,
    pub opacity: f32,
    pub absorption: [f32; 3],
    pub subsurface: f32,
    pub subsurface_color: [f32; 3],
    pub _padding: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalBehavior {
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialDef {
    pub density: f32,
    pub phase_at_293k: Phase,
    pub melting_point: f32,
    pub boiling_point: f32,
    pub ignition_point: Option<f32>,
    pub thermal_conductivity: f32,
    pub specific_heat: f32,
    pub latent_heat_fusion: f32,
    pub latent_heat_vaporization: f32,
    pub viscosity: f32,
    pub hardness: f32,
    pub tensile_strength: f32,
    pub compressive_strength: f32,
    pub slide_angle: f32,
    pub sound_absorption: [f32; 3],
    pub sound_speed: f32,
    pub optical: OpticalProps,
    pub granular: bool,
    pub signal: SignalBehavior,
    pub is_soil: bool,
    pub is_farmland: bool,
}

#[derive(Debug, Default, Clone)]
pub struct MaterialRegistry {
    materials: Vec<MaterialDef>,
    by_name: FxHashMap<String, MaterialId>,
}

impl MaterialRegistry {
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct MaterialTable {
            materials: FxHashMap<String, MaterialDef>,
        }

        let parsed: MaterialTable = toml::from_str(input)?;
        let mut ordered = parsed.materials.into_iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));

        let mut materials = Vec::with_capacity(ordered.len() + 1);
        let mut by_name = FxHashMap::default();

        materials.push(MaterialDef::vacuum());
        by_name.insert("vacuum".to_owned(), 0);

        for (index, (name, def)) in ordered.into_iter().enumerate() {
            let material_id = u16::try_from(index + 1).expect("material registry exceeded u16 capacity");
            by_name.insert(name, material_id);
            materials.push(def);
        }

        Ok(Self { materials, by_name })
    }

    #[must_use]
    pub fn get(&self, id: MaterialId) -> Option<&MaterialDef> {
        self.materials.get(usize::from(id))
    }

    #[must_use]
    pub fn id_of(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }
}

impl std::ops::Index<MaterialId> for MaterialRegistry {
    type Output = MaterialDef;

    fn index(&self, index: MaterialId) -> &Self::Output {
        self.get(index).expect("material id missing from registry")
    }
}

impl MaterialDef {
    #[must_use]
    pub fn vacuum() -> Self {
        Self {
            density: 0.0,
            phase_at_293k: Phase::Gas,
            melting_point: 0.0,
            boiling_point: 0.0,
            ignition_point: None,
            thermal_conductivity: 0.0,
            specific_heat: 0.0,
            latent_heat_fusion: 0.0,
            latent_heat_vaporization: 0.0,
            viscosity: 0.0,
            hardness: 0.0,
            tensile_strength: 0.0,
            compressive_strength: 0.0,
            slide_angle: 0.0,
            sound_absorption: [1.0, 1.0, 1.0],
            sound_speed: 0.0,
            optical: OpticalProps {
                albedo: [0.0, 0.0, 0.0],
                roughness: 1.0,
                metallic: 0.0,
                emission: 0.0,
                ior: 1.0,
                opacity: 0.0,
                absorption: [0.0, 0.0, 0.0],
                subsurface: 0.0,
                subsurface_color: [0.0, 0.0, 0.0],
                _padding: 0.0,
            },
            granular: false,
            signal: SignalBehavior::None,
            is_soil: false,
            is_farmland: false,
        }
    }
}
