use bytemuck::{Pod, Zeroable};
use encase::ShaderType;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::signal::SignalBehavior;
use crate::text::GameStr;
use crate::voxel::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Solid,
    Liquid,
    Gas,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable, ShaderType)]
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
    names: Vec<GameStr>,
    by_name: FxHashMap<String, MaterialId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticMaterialEntry {
    pub name: &'static str,
    pub id: MaterialId,
    pub def: MaterialDef,
}

impl MaterialRegistry {
    #[must_use]
    pub fn from_static_entries(entries: &'static [StaticMaterialEntry]) -> Self {
        let mut ordered = entries.to_vec();
        ordered.sort_by(|a, b| a.id.cmp(&b.id));

        let max_id = ordered.last().map(|entry| entry.id).unwrap_or(0);
        let expected_count = usize::from(max_id);
        assert_eq!(
            ordered.len(),
            expected_count,
            "material ids must be contiguous from 1..={max_id}"
        );

        let mut materials: Vec<Option<MaterialDef>> = vec![None; expected_count + 1];
        let mut names: Vec<Option<GameStr>> = vec![None; expected_count + 1];
        let mut by_name = FxHashMap::default();

        materials[0] = Some(MaterialDef::vacuum());
        names[0] = Some(GameStr::Borrowed("vacuum"));
        by_name.insert("vacuum".to_owned(), 0);

        for entry in ordered {
            assert!(entry.id != 0, "material id 0 is reserved for vacuum");
            let index = usize::from(entry.id);
            let slot = materials
                .get_mut(index)
                .unwrap_or_else(|| panic!("material id out of bounds: {}", entry.id));
            assert!(slot.is_none(), "duplicate material id: {}", entry.id);
            names[index] = Some(GameStr::Borrowed(entry.name));
            by_name.insert(entry.name.to_owned(), entry.id);
            *slot = Some(entry.def);
        }

        let materials = materials
            .into_iter()
            .enumerate()
            .map(|(id, def)| {
                def.unwrap_or_else(|| panic!("missing material definition for id {id}"))
            })
            .collect();

        let names = names
            .into_iter()
            .enumerate()
            .map(|(id, name)| name.unwrap_or_else(|| panic!("missing material name for id {id}")))
            .collect();

        Self {
            materials,
            names,
            by_name,
        }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct MaterialTable {
            materials: FxHashMap<String, MaterialEntry>,
        }

        #[derive(Debug, Clone, Deserialize)]
        struct MaterialEntry {
            id: MaterialId,
            #[serde(flatten)]
            def: MaterialDef,
        }

        let parsed: MaterialTable = toml::from_str(input)?;
        let mut ordered = parsed.materials.into_iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| a.1.id.cmp(&b.1.id));

        let max_id = ordered.last().map(|(_, entry)| entry.id).unwrap_or(0);
        let expected_count = usize::from(max_id);
        assert_eq!(
            ordered.len(),
            expected_count,
            "material ids must be contiguous from 1..={max_id}"
        );

        let mut materials: Vec<Option<MaterialDef>> = vec![None; expected_count + 1];
        let mut names: Vec<Option<GameStr>> = vec![None; expected_count + 1];
        let mut by_name = FxHashMap::default();

        materials[0] = Some(MaterialDef::vacuum());
        names[0] = Some(GameStr::Borrowed("vacuum"));
        by_name.insert("vacuum".to_owned(), 0);

        for (name, entry) in ordered {
            assert!(entry.id != 0, "material id 0 is reserved for vacuum");
            let index = usize::from(entry.id);
            let slot = materials
                .get_mut(index)
                .unwrap_or_else(|| panic!("material id out of bounds: {}", entry.id));
            assert!(slot.is_none(), "duplicate material id: {}", entry.id);
            names[index] = Some(GameStr::Owned(name.clone()));
            by_name.insert(name, entry.id);
            *slot = Some(entry.def);
        }

        let materials = materials
            .into_iter()
            .enumerate()
            .map(|(id, def)| {
                def.unwrap_or_else(|| panic!("missing material definition for id {id}"))
            })
            .collect();

        let names = names
            .into_iter()
            .enumerate()
            .map(|(id, name)| name.unwrap_or_else(|| panic!("missing material name for id {id}")))
            .collect();

        Ok(Self {
            materials,
            names,
            by_name,
        })
    }

    /// Number of material slots, i.e. one past the highest valid id.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Always false for a parsed registry: id 0 (vacuum) is always present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    #[must_use]
    pub fn get(&self, id: MaterialId) -> Option<&MaterialDef> {
        self.materials.get(usize::from(id))
    }

    #[must_use]
    pub fn id_of(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }

    #[must_use]
    pub fn name_of(&self, id: MaterialId) -> Option<&str> {
        self.names.get(usize::from(id)).map(GameStr::as_ref)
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

#[cfg(test)]
mod tests {
    use super::MaterialRegistry;

    #[test]
    fn materials_asset_loads_with_stable_ids() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");

        assert_eq!(materials.id_of("vacuum"), Some(0));
        assert_eq!(materials.id_of("stone"), Some(1));
        assert_eq!(materials.id_of("dirt"), Some(2));
        assert_eq!(materials.id_of("iron"), Some(3));
        assert_eq!(materials.id_of("water"), Some(4));
        assert_eq!(materials.id_of("wood"), Some(5));
        assert_eq!(materials.name_of(5), Some("wood"));
        assert!(materials[1].density > 0.0);
        assert!(materials[4].density > 0.0);
        assert!(materials[5].density > 0.0);
    }
}
