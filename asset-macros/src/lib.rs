//! Proc-macro expansion for embedded Cosmos TOML asset registries.

use std::fs;
use std::path::PathBuf;

use cosmos_core::achievement::{AchievementCriteria, AchievementRegistry};
use cosmos_core::behavior::{BehaviorNode, BehaviorTreeRegistry};
use cosmos_core::biome::{BiomeDef, BiomeOreWeight, BiomeRegistry};
use cosmos_core::creature::{CreatureDef, CreatureRegistry};
use cosmos_core::crop::CropRegistry;
use cosmos_core::item::{ConsumableEffect, EquipSlot, ItemKind, ItemRegistry, ToolType};
use cosmos_core::material::{MaterialDef, MaterialRegistry, OpticalProps, Phase};
use cosmos_core::poi::{AnomalyEffect, PoiRegistry, PoiStructure};
use cosmos_core::reaction::ReactionRegistry;
use cosmos_core::recipe::{RecipeRegistry, RecipeSlot};
use cosmos_core::signal::SignalBehavior;
use cosmos_core::vegetation::{CanopyAlgorithm, TreeGrowthStage};
use cosmos_industry::MachineRegistry;
use cosmos_planet::{CaveParams, NoiseParams, PlanetKind, PlanetRegistry, VegetationRegistry};
use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;

/// Embeds and validates a Cosmos TOML asset registry at compile time.
#[proc_macro]
pub fn cosmos_asset(input: TokenStream) -> TokenStream {
    let spec = match syn::parse2::<AssetSpec>(input.into()) {
        Ok(spec) => spec,
        Err(error) => return error.into_compile_error().into(),
    };
    match expand_asset(&spec) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

struct AssetSpec {
    kind: syn::LitStr,
    path: syn::LitStr,
}

impl syn::parse::Parse for AssetSpec {
    fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        let kind: syn::LitStr = input.parse()?;
        let _comma: syn::Token![,] = input.parse()?;
        let path: syn::LitStr = input.parse()?;
        if input.peek(syn::Token![,]) {
            let _trailing: syn::Token![,] = input.parse()?;
        }
        if !input.is_empty() {
            return Err(input.error("expected `cosmos_asset!(\"kind\", \"path\")`"));
        }
        Ok(Self { kind, path })
    }
}

fn expand_asset(spec: &AssetSpec) -> Result<proc_macro2::TokenStream, syn::Error> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .map_err(|error| syn::Error::new(Span::call_site(), error.to_string()))?;
    let asset_path = manifest_dir.join(spec.path.value());
    let source = fs::read_to_string(&asset_path)
        .map_err(|error| syn::Error::new(spec.path.span(), error.to_string()))?;
    let kind = spec.kind.value();
    let mut dependencies = Vec::new();
    let mut sibling = |name: &str| -> Result<String, syn::Error> {
        let path = PathBuf::from(spec.path.value()).with_file_name(name);
        let raw = fs::read_to_string(manifest_dir.join(&path))
            .map_err(|error| syn::Error::new(spec.path.span(), format!("{name}: {error}")))?;
        dependencies.push(syn::LitStr::new(&path.to_string_lossy(), spec.path.span()));
        Ok(raw)
    };
    let parse_error = |error: toml::de::Error| syn::Error::new(spec.path.span(), error.to_string());
    let materials = |raw: &str| {
        MaterialRegistry::from_toml_str(raw)
            .map_err(|error| syn::Error::new(spec.path.span(), error.to_string()))
    };
    let expanded = match kind.as_str() {
        "materials" => expand_materials(&source),
        "items" => expand_items(&source, &materials(&sibling("materials.toml")?)?),
        "machines" => expand_machines(&source),
        "recipes" => expand_recipes(&source),
        "crops" => expand_crops(&source),
        "achievements" => expand_achievements(&source),
        "biomes" => expand_biomes(&source, &materials(&sibling("materials.toml")?)?),
        "planets" => {
            let biomes =
                BiomeRegistry::from_toml_str(&sibling("biomes.toml")?).map_err(parse_error)?;
            expand_planets(&source, &biomes, &materials(&sibling("materials.toml")?)?)
        }
        "vegetation" => expand_vegetation(&source),
        "pois" => expand_pois(&source),
        "creatures" => expand_creatures(&source),
        "behavior_trees" => expand_behavior_trees(&source),
        "reactions" => expand_reactions(&source),
        "locale" => expand_locale(&source),
        other => {
            return Err(syn::Error::new(
                spec.kind.span(),
                format!("unsupported cosmos_asset kind: {other}"),
            ));
        }
    };
    let expanded = expanded.map_err(|error| syn::Error::new(spec.path.span(), error))?;
    let rel_path = &spec.path;
    Ok(quote! {{
        #(const _: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/", #dependencies));)*
        const _: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/", #rel_path));
        #expanded
    }})
}

fn expand_materials(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = MaterialRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for id in 1..registry_len_materials(&registry) {
        let material_id = u16::try_from(id).map_err(|error| error.to_string())?;
        let name = registry
            .name_of(material_id)
            .ok_or_else(|| format!("missing material name for id {material_id}"))?;
        let def = registry[material_id].clone();
        let name_lit = syn::LitStr::new(name, Span::call_site());
        let def_tokens = expand_material_def(&def);
        entries.push(quote! {
            cosmos_core::material::StaticMaterialEntry {
                name: #name_lit,
                id: #material_id,
                def: #def_tokens,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn registry_len_materials(registry: &MaterialRegistry) -> usize {
    let mut len = 1usize;
    while registry
        .get(u16::try_from(len).expect("material registry length overflowed u16"))
        .is_some()
    {
        len += 1;
    }
    len
}

fn expand_material_def(def: &MaterialDef) -> proc_macro2::TokenStream {
    let display_name_key = syn::LitStr::new(def.display_name_key.as_ref(), Span::call_site());
    let phase = expand_phase(def.phase_at_293k);
    let ignition_point = option_f32(def.ignition_point);
    let signal = expand_signal(def.signal);
    let optical = expand_optical(def.optical);
    let density = f32_const(def.density);
    let melting_point = f32_const(def.melting_point);
    let boiling_point = f32_const(def.boiling_point);
    let molar_mass = f32_const(def.molar_mass);
    let thermal_conductivity = f32_const(def.thermal_conductivity);
    let specific_heat = f32_const(def.specific_heat);
    let latent_heat_fusion = f32_const(def.latent_heat_fusion);
    let latent_heat_vaporization = f32_const(def.latent_heat_vaporization);
    let viscosity = f32_const(def.viscosity);
    let emissivity = f32_const(def.emissivity);
    let hardness = f32_const(def.hardness);
    let tensile_strength = f32_const(def.tensile_strength);
    let compressive_strength = f32_const(def.compressive_strength);
    let slide_angle = f32_const(def.slide_angle);
    let sound_absorption = f32_array(def.sound_absorption);
    let sound_speed = f32_const(def.sound_speed);
    let granular = def.granular;
    let is_soil = def.is_soil;
    let is_farmland = def.is_farmland;
    quote! {
        cosmos_core::material::MaterialDef {
            display_name_key: cosmos_core::text::static_str(#display_name_key),
            density: #density,
            phase_at_293k: #phase,
            melting_point: #melting_point,
            boiling_point: #boiling_point,
            ignition_point: #ignition_point,
            molar_mass: #molar_mass,
            thermal_conductivity: #thermal_conductivity,
            specific_heat: #specific_heat,
            latent_heat_fusion: #latent_heat_fusion,
            latent_heat_vaporization: #latent_heat_vaporization,
            viscosity: #viscosity,
            emissivity: #emissivity,
            hardness: #hardness,
            tensile_strength: #tensile_strength,
            compressive_strength: #compressive_strength,
            slide_angle: #slide_angle,
            sound_absorption: #sound_absorption,
            sound_speed: #sound_speed,
            optical: #optical,
            granular: #granular,
            signal: #signal,
            is_soil: #is_soil,
            is_farmland: #is_farmland,
        }
    }
}

fn expand_items(
    source: &str,
    materials: &MaterialRegistry,
) -> Result<proc_macro2::TokenStream, String> {
    let registry = ItemRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    let mut index = 0usize;
    while let Some(item) = registry.get(u16::try_from(index).map_err(|error| error.to_string())?) {
        let name = syn::LitStr::new(item.name.as_ref(), Span::call_site());
        let kind = expand_item_kind(&item.kind);
        let max_stack = item.max_stack;
        let material = option_u16(item.material);
        for &id in item.material.iter().chain(item.harvest_from.iter()) {
            if materials.get(id).is_none() {
                return Err(format!(
                    "item {} references unknown material {id}",
                    item.name
                ));
            }
        }
        let harvest_from = item.harvest_from.iter();
        entries.push(quote! {
            cosmos_core::item::StaticItemDef {
                name: #name,
                kind: #kind,
                max_stack: #max_stack,
                material: #material,
                harvest_from: &[#(#harvest_from),*],
            }
        });
        index += 1;
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_machines(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = MachineRegistry::from_toml_str(source)
        .map_err(|error: toml::de::Error| error.to_string())?;
    let mut entries = Vec::new();
    for machine in registry.iter() {
        let name = syn::LitStr::new(machine.name.as_ref(), Span::call_site());
        let material = machine.material;
        let max_input_slots = machine.max_input_slots;
        let max_output_slots = machine.max_output_slots;
        let base_power_watts = machine.base_power_watts;
        entries.push(quote! {
            cosmos_industry::StaticMachineDef {
                name: #name,
                material: #material,
                max_input_slots: #max_input_slots,
                max_output_slots: #max_output_slots,
                base_power_watts: #base_power_watts,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_recipes(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = RecipeRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for recipe in registry.iter() {
        let name = syn::LitStr::new(recipe.name.as_ref(), Span::call_site());
        let machine_material = recipe.machine_material;
        let inputs = expand_recipe_slots(&recipe.inputs);
        let outputs = expand_recipe_slots(&recipe.outputs);
        let duration_ticks = recipe.duration_ticks;
        let energy_per_tick = recipe.energy_per_tick;
        let min_temperature = option_u16(recipe.min_temperature);
        entries.push(quote! {
            cosmos_core::recipe::StaticRecipeDef {
                name: #name,
                machine_material: #machine_material,
                inputs: #inputs,
                outputs: #outputs,
                duration_ticks: #duration_ticks,
                energy_per_tick: #energy_per_tick,
                min_temperature: #min_temperature,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_crops(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = CropRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for (_, crop) in registry.iter() {
        let name = syn::LitStr::new(&crop.name, Span::call_site());
        let stages = crop.stages.iter().map(|stage| {
            let duration_ticks = stage.duration_ticks;
            let model_material = stage.model_material;
            let min_light = stage.min_light;
            let min_temperature = stage.min_temperature;
            let max_temperature = stage.max_temperature;
            let water_per_tick = stage.water_per_tick;
            let nutrient_per_tick = stage.nutrient_per_tick;
            quote! {
                cosmos_core::crop::StaticCropStageDef {
                    duration_ticks: #duration_ticks,
                    model_material: #model_material,
                    min_light: #min_light,
                    min_temperature: #min_temperature,
                    max_temperature: #max_temperature,
                    water_per_tick: #water_per_tick,
                    nutrient_per_tick: #nutrient_per_tick,
                }
            }
        });
        let yield_material = crop.yield_material;
        let yield_count = crop.yield_count;
        let seed_material = crop.seed_material;
        let can_ratoon = crop.can_ratoon;
        entries.push(quote! {
            cosmos_core::crop::StaticCropDef {
                name: #name,
                stages: &[#(#stages),*],
                yield_material: #yield_material,
                yield_count: #yield_count,
                seed_material: #seed_material,
                can_ratoon: #can_ratoon,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_achievements(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = AchievementRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for achievement in registry.iter() {
        let id = syn::LitStr::new(achievement.id.as_str(), Span::call_site());
        let name = syn::LitStr::new(&achievement.name, Span::call_site());
        let description = syn::LitStr::new(&achievement.description, Span::call_site());
        let parent = option_lit_str(
            achievement
                .parent
                .as_ref()
                .map(cosmos_core::achievement::AchievementId::as_str),
        );
        let hidden = achievement.hidden;
        let criteria = expand_achievement_criteria(&achievement.criteria);
        entries.push(quote! {
            cosmos_core::achievement::StaticAchievementDef {
                id: #id,
                name: #name,
                description: #description,
                parent: #parent,
                hidden: #hidden,
                criteria: #criteria,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_biomes(
    source: &str,
    materials: &MaterialRegistry,
) -> Result<proc_macro2::TokenStream, String> {
    let registry = BiomeRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for (_, biome) in registry.iter() {
        for id in [
            biome.surface_material,
            biome.subsurface_material,
            biome.shore_material,
            biome.seabed_material,
        ]
        .into_iter()
        .chain(biome.ore_weights.iter().map(|w| w.material))
        {
            if !materials
                .get(id)
                .is_some_and(|mat| mat.phase_at_293k == Phase::Solid)
            {
                return Err(format!(
                    "biome {} requires solid terrain, invalid material {id}",
                    biome.name
                ));
            }
        }
        entries.push(expand_static_biome(biome));
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_planets(
    source: &str,
    biomes: &BiomeRegistry,
    materials: &MaterialRegistry,
) -> Result<proc_macro2::TokenStream, String> {
    let registry =
        PlanetRegistry::from_toml_str(source, materials).map_err(|error| error.to_string())?;
    registry
        .validate_references(biomes, materials)
        .map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for planet in registry.iter() {
        entries.push(expand_static_planet(planet));
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_vegetation(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = VegetationRegistry::from_toml_str(source)
        .map_err(|error: toml::de::Error| error.to_string())?;
    let mut entries = Vec::new();
    for species in registry.iter() {
        entries.push(expand_static_species(species));
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_pois(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = PoiRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for poi in registry.iter() {
        entries.push(expand_static_poi(poi));
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_creatures(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = CreatureRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for creature in registry.iter() {
        entries.push(expand_static_creature(creature));
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_behavior_trees(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry =
        BehaviorTreeRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for tree in registry.iter() {
        entries.push(expand_static_behavior_tree(tree)?);
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_reactions(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let registry = ReactionRegistry::from_toml_str(source).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for reaction in registry.iter() {
        let reactant_a = reaction.reactant_a;
        let reactant_b = reaction.reactant_b;
        let min_temp_k = f32_const(reaction.min_temp_k);
        let product_a = reaction.product_a;
        let product_b = reaction.product_b;
        let enthalpy_per_voxel_j = f32_const(reaction.enthalpy_per_voxel_j);
        entries.push(quote! {
            cosmos_core::reaction::StaticReactionDef {
                reactant_a: #reactant_a,
                reactant_b: #reactant_b,
                min_temp_k: #min_temp_k,
                product_a: #product_a,
                product_b: #product_b,
                enthalpy_per_voxel_j: #enthalpy_per_voxel_j,
            }
        });
    }
    Ok(quote! { const { &[#(#entries),*] } })
}

fn expand_locale(source: &str) -> Result<proc_macro2::TokenStream, String> {
    let parsed: toml::Value = toml::from_str(source).map_err(|error| error.to_string())?;
    let mut pairs = Vec::new();
    flatten_locale_value("", &parsed, &mut pairs)?;
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let entries = pairs.into_iter().map(|(key, value)| {
        let key_lit = syn::LitStr::new(&key, Span::call_site());
        let val_lit = syn::LitStr::new(&value, Span::call_site());
        quote! { (#key_lit, #val_lit) }
    });
    Ok(quote! { const { &[#(#entries),*] } })
}

fn flatten_locale_value(
    prefix: &str,
    value: &toml::Value,
    out: &mut Vec<(String, String)>,
) -> Result<(), String> {
    match value {
        toml::Value::Table(table) => {
            for (key, child) in table {
                let next = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten_locale_value(&next, child, out)?;
            }
            Ok(())
        }
        toml::Value::String(text) => {
            out.push((prefix.to_owned(), text.clone()));
            Ok(())
        }
        _ => Err(format!(
            "localization key `{prefix}` must map to a string value"
        )),
    }
}

fn expand_static_biome(biome: &BiomeDef) -> proc_macro2::TokenStream {
    let name = syn::LitStr::new(&biome.name, Span::call_site());
    let surface_material = biome.surface_material;
    let subsurface_material = biome.subsurface_material;
    let shore_material = biome.shore_material;
    let seabed_material = biome.seabed_material;
    let vegetation_density = biome.vegetation_density;
    let tree_species = expand_str_slice(&biome.tree_species);
    let creature_species = expand_str_slice(&biome.creature_species);
    let ore_weights = expand_biome_ore_weights(&biome.ore_weights);
    let base_temperature = biome.base_temperature;
    let precipitation = biome.precipitation;
    quote! {
        cosmos_core::biome::StaticBiomeDef {
            name: #name,
            surface_material: #surface_material,
            subsurface_material: #subsurface_material,
            shore_material: #shore_material,
            seabed_material: #seabed_material,
            vegetation_density: #vegetation_density,
            tree_species: #tree_species,
            creature_species: #creature_species,
            ore_weights: #ore_weights,
            base_temperature: #base_temperature,
            precipitation: #precipitation,
        }
    }
}

fn expand_static_planet(planet: &cosmos_planet::PlanetDef) -> proc_macro2::TokenStream {
    let name = syn::LitStr::new(&planet.name, Span::call_site());
    let planet_kind = expand_planet_kind(planet.planet_kind);
    let center = expand_world_pos(planet.center);
    let radius = planet.radius;
    let mass_kg = f64_const(planet.mass_kg);
    let seed = planet.seed;
    let surface_material = planet.surface_material;
    let subsurface_material = planet.subsurface_material;
    let core_material = planet.core_material;
    let has_atmosphere = planet.has_atmosphere;
    let atmosphere_height = planet.atmosphere_height;
    let scale_height_m = f32_const(planet.scale_height_m);
    let atmosphere_gas = planet.atmosphere_gas;
    let surface_pressure_pa = f32_const(planet.surface_pressure_pa);
    let surface_temperature_k = f32_const(planet.surface_temperature_k);
    let sea_level = option_i64(planet.sea_level);
    let sea_material = planet.sea_material;
    let sea_ice = planet.sea_ice.map_or_else(
        || quote! { None },
        |ice| {
            let material = ice.material;
            let coefficient = f32_const(ice.depth_squared_per_kelvin);
            quote! { Some(cosmos_planet::SeaIce {
                material: #material,
                depth_squared_per_kelvin: #coefficient,
            }) }
        },
    );
    let axial_tilt_rad = f32_const(planet.axial_tilt_rad);
    let rotation_period_seconds = f32_const(planet.rotation_period_seconds);
    let noise_params = expand_noise_params(planet.noise_params);
    let biome_table = expand_str_slice(&planet.biome_table);
    let cave_params = expand_cave_params(planet.cave_params);
    let spawn_column = option_spawn_column(planet.spawn_column);
    let satellites = expand_static_satellites(&planet.satellites);
    quote! {
        cosmos_planet::StaticPlanetDef {
            name: #name,
            planet_kind: #planet_kind,
            center: #center,
            radius: #radius,
            mass_kg: #mass_kg,
            seed: #seed,
            surface_material: #surface_material,
            subsurface_material: #subsurface_material,
            core_material: #core_material,
            has_atmosphere: #has_atmosphere,
            atmosphere_height: #atmosphere_height,
            scale_height_m: #scale_height_m,
            atmosphere_gas: #atmosphere_gas,
            surface_pressure_pa: #surface_pressure_pa,
            surface_temperature_k: #surface_temperature_k,
            sea_level: #sea_level,
            sea_material: #sea_material,
            sea_ice: #sea_ice,
            axial_tilt_rad: #axial_tilt_rad,
            rotation_period_seconds: #rotation_period_seconds,
            noise_params: #noise_params,
            biome_table: #biome_table,
            cave_params: #cave_params,
            spawn_column: #spawn_column,
            satellites: #satellites,
        }
    }
}

fn expand_static_satellites(
    satellites: &[cosmos_planet::SatelliteDef],
) -> proc_macro2::TokenStream {
    let entries = satellites.iter().map(|sat| {
        let name = syn::LitStr::new(&sat.name, Span::call_site());
        let orbit_radius_m = f64_const(sat.orbit_radius_m);
        let orbital_period_seconds = f32_const(sat.orbital_period_seconds);
        let radius_m = sat.radius_m;
        let mass_kg = f64_const(sat.mass_kg);
        let inclination_rad = f32_const(sat.inclination_rad);
        let initial_phase_rad = f32_const(sat.initial_phase_rad);
        let surface_material = sat.surface_material;
        quote! {
            cosmos_planet::StaticSatelliteDef {
                name: #name,
                orbit_radius_m: #orbit_radius_m,
                orbital_period_seconds: #orbital_period_seconds,
                radius_m: #radius_m,
                mass_kg: #mass_kg,
                inclination_rad: #inclination_rad,
                initial_phase_rad: #initial_phase_rad,
                surface_material: #surface_material,
            }
        }
    });
    quote! { &[#(#entries),*] }
}

fn expand_static_species(
    species: &cosmos_core::vegetation::VegetationSpeciesDef,
) -> proc_macro2::TokenStream {
    let name = syn::LitStr::new(&species.name, Span::call_site());
    let trunk_material = species.trunk_material;
    let leaf_material = species.leaf_material;
    let lsystem = expand_lsystem_def(&species.lsystem);
    let canopy_algorithm = expand_canopy_algorithm(&species.canopy_algorithm);
    let growth_stages = expand_growth_stages(&species.growth_stages);
    let biomes = expand_str_slice(&species.biomes);
    let min_spacing = species.min_spacing;
    quote! {
        cosmos_planet::StaticVegetationSpeciesDef {
            name: #name,
            trunk_material: #trunk_material,
            leaf_material: #leaf_material,
            lsystem: #lsystem,
            canopy_algorithm: #canopy_algorithm,
            growth_stages: #growth_stages,
            biomes: #biomes,
            min_spacing: #min_spacing,
        }
    }
}

fn expand_static_poi(poi: &cosmos_core::poi::PoiDef) -> proc_macro2::TokenStream {
    let name = syn::LitStr::new(&poi.name, Span::call_site());
    let structure = expand_poi_structure(&poi.structure);
    let loot_table = expand_poi_loot_entries(&poi.loot_table);
    let creature_spawns = expand_poi_creature_spawns(&poi.creature_spawns);
    let min_spacing = poi.min_spacing;
    quote! {
        cosmos_core::poi::StaticPoiDef {
            name: #name,
            structure: #structure,
            loot_table: #loot_table,
            creature_spawns: #creature_spawns,
            min_spacing: #min_spacing,
        }
    }
}

fn expand_static_creature(creature: &CreatureDef) -> proc_macro2::TokenStream {
    let name = syn::LitStr::new(&creature.name, Span::call_site());
    let body_plan = expand_static_body_plan(&creature.body_plan);
    let locomotion = expand_locomotion(creature.locomotion);
    let senses = expand_creature_senses(creature.senses);
    let behavior = syn::LitStr::new(&creature.behavior, Span::call_site());
    let stats = expand_creature_stats(creature.stats);
    let spawn_conditions = expand_static_spawn_conditions(&creature.spawn_conditions);
    let drops = expand_creature_drops(&creature.drops);
    let sounds = expand_static_creature_sounds(&creature.sounds);
    quote! {
        cosmos_core::creature::StaticCreatureDef {
            name: #name,
            body_plan: #body_plan,
            locomotion: #locomotion,
            senses: #senses,
            behavior: #behavior,
            stats: #stats,
            spawn_conditions: #spawn_conditions,
            drops: #drops,
            sounds: #sounds,
        }
    }
}

fn expand_static_body_plan(plan: &cosmos_core::creature::BodyPlan) -> proc_macro2::TokenStream {
    let size = plan.size;
    let template = syn::LitStr::new(&plan.template, Span::call_site());
    let parts = expand_static_body_parts(&plan.parts);
    let variation = expand_body_variation(plan.variation);
    quote! {
        cosmos_core::creature::StaticBodyPlan {
            size: [#(#size),*],
            template: #template,
            parts: #parts,
            variation: #variation,
        }
    }
}

fn expand_static_body_parts(
    parts: &[cosmos_core::creature::BodyPartDef],
) -> proc_macro2::TokenStream {
    let tokens = parts.iter().map(|part| {
        let name = syn::LitStr::new(&part.name, Span::call_site());
        let min = part.region.min;
        let max = part.region.max;
        let function = expand_part_function(part.function);
        quote! {
            cosmos_core::creature::StaticBodyPartDef {
                name: #name,
                region: cosmos_core::creature::AabbRegion {
                    min: [#(#min),*],
                    max: [#(#max),*],
                },
                function: #function,
            }
        }
    });
    quote! { &[#(#tokens),*] }
}

fn expand_part_function(function: cosmos_core::creature::PartFunction) -> proc_macro2::TokenStream {
    match function {
        cosmos_core::creature::PartFunction::Perception { range_factor } => {
            quote!(cosmos_core::creature::PartFunction::Perception { range_factor: #range_factor })
        }
        cosmos_core::creature::PartFunction::Core => {
            quote!(cosmos_core::creature::PartFunction::Core)
        }
        cosmos_core::creature::PartFunction::Locomotion { speed_factor } => {
            quote!(cosmos_core::creature::PartFunction::Locomotion { speed_factor: #speed_factor })
        }
        cosmos_core::creature::PartFunction::Attack { damage_factor } => {
            quote!(cosmos_core::creature::PartFunction::Attack { damage_factor: #damage_factor })
        }
    }
}

fn expand_body_variation(
    variation: cosmos_core::creature::BodyVariation,
) -> proc_macro2::TokenStream {
    let color_jitter = variation.color_jitter;
    let size_scale = variation.size_scale;
    quote! {
        cosmos_core::creature::BodyVariation {
            color_jitter: #color_jitter,
            size_scale: [#(#size_scale),*],
        }
    }
}

fn expand_locomotion(
    locomotion: cosmos_core::creature::LocomotionType,
) -> proc_macro2::TokenStream {
    match locomotion {
        cosmos_core::creature::LocomotionType::Walking {
            jump_height,
            can_swim,
        } => quote! {
            cosmos_core::creature::LocomotionType::Walking {
                jump_height: #jump_height,
                can_swim: #can_swim,
            }
        },
        cosmos_core::creature::LocomotionType::Flying { max_altitude } => quote! {
            cosmos_core::creature::LocomotionType::Flying { max_altitude: #max_altitude }
        },
        cosmos_core::creature::LocomotionType::Burrowing { max_hardness } => quote! {
            cosmos_core::creature::LocomotionType::Burrowing { max_hardness: #max_hardness }
        },
        cosmos_core::creature::LocomotionType::Climbing { max_angle } => quote! {
            cosmos_core::creature::LocomotionType::Climbing { max_angle: #max_angle }
        },
        cosmos_core::creature::LocomotionType::Aquatic { surface_ok } => quote! {
            cosmos_core::creature::LocomotionType::Aquatic { surface_ok: #surface_ok }
        },
    }
}

fn expand_creature_senses(
    senses: cosmos_core::creature::CreatureSenses,
) -> proc_macro2::TokenStream {
    let eye_height_m = senses.eye_height_m;
    let sight_range = senses.sight_range;
    let sight_fov = senses.sight_fov;
    let hearing_range = senses.hearing_range;
    let smell_range = senses.smell_range;
    let light_sensitivity = senses.light_sensitivity;
    let temperature_preference = senses.temperature_preference;
    quote! {
        cosmos_core::creature::CreatureSenses {
            eye_height_m: #eye_height_m,
            sight_range: #sight_range,
            sight_fov: #sight_fov,
            hearing_range: #hearing_range,
            smell_range: #smell_range,
            light_sensitivity: #light_sensitivity,
            temperature_preference: [#(#temperature_preference),*],
        }
    }
}

fn expand_creature_stats(stats: cosmos_core::creature::CreatureStats) -> proc_macro2::TokenStream {
    let max_health = stats.max_health;
    let damage = stats.damage;
    let speed = stats.speed;
    let armor = stats.armor;
    quote! {
        cosmos_core::creature::CreatureStats {
            max_health: #max_health,
            damage: #damage,
            speed: #speed,
            armor: #armor,
        }
    }
}

fn expand_static_spawn_conditions(
    conditions: &cosmos_core::creature::SpawnConditions,
) -> proc_macro2::TokenStream {
    let planet_types = expand_str_slice(&conditions.planet_types);
    let light_range = conditions.light_range;
    let altitude_range = conditions.altitude_range;
    let temperature_range = conditions.temperature_range;
    let max_per_chunk = conditions.max_per_chunk;
    let group_size = conditions.group_size;
    let spawn_interval_ticks = conditions.spawn_interval_ticks;
    quote! {
        cosmos_core::creature::StaticSpawnConditions {
            planet_types: #planet_types,
            light_range: [#(#light_range),*],
            altitude_range: [#(#altitude_range),*],
            temperature_range: [#(#temperature_range),*],
            max_per_chunk: #max_per_chunk,
            group_size: [#(#group_size),*],
            spawn_interval_ticks: #spawn_interval_ticks,
        }
    }
}

fn expand_creature_drops(drops: &[cosmos_core::creature::DropEntry]) -> proc_macro2::TokenStream {
    let tokens = drops.iter().map(|drop| {
        let material = drop.material;
        let count = drop.count;
        let chance = drop.chance;
        quote! {
            cosmos_core::creature::DropEntry {
                material: #material,
                count: #count,
                chance: #chance,
            }
        }
    });
    quote! { &[#(#tokens),*] }
}

fn expand_static_creature_sounds(
    sounds: &cosmos_core::creature::CreatureSoundSet,
) -> proc_macro2::TokenStream {
    let sound_idle = syn::LitStr::new(&sounds.sound_idle, Span::call_site());
    let sound_alert = syn::LitStr::new(&sounds.sound_alert, Span::call_site());
    let sound_attack = syn::LitStr::new(&sounds.sound_attack, Span::call_site());
    let sound_hurt = syn::LitStr::new(&sounds.sound_hurt, Span::call_site());
    let sound_death = syn::LitStr::new(&sounds.sound_death, Span::call_site());
    let sound_footstep = syn::LitStr::new(&sounds.sound_footstep, Span::call_site());
    quote! {
        cosmos_core::creature::StaticCreatureSoundSet {
            sound_idle: #sound_idle,
            sound_alert: #sound_alert,
            sound_attack: #sound_attack,
            sound_hurt: #sound_hurt,
            sound_death: #sound_death,
            sound_footstep: #sound_footstep,
        }
    }
}

fn expand_static_behavior_tree(
    tree: &cosmos_core::behavior::BehaviorTreeDef,
) -> Result<proc_macro2::TokenStream, String> {
    let name = syn::LitStr::new(&tree.name, Span::call_site());
    let root = expand_static_behavior_node(&tree.root)?;
    Ok(quote! {
        cosmos_core::behavior::StaticBehaviorTreeDef {
            name: #name,
            root: #root,
        }
    })
}

fn expand_static_behavior_node(node: &BehaviorNode) -> Result<proc_macro2::TokenStream, String> {
    Ok(match node {
        BehaviorNode::CanSeeTarget => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::CanSeeTarget)
        }
        BehaviorNode::CanHearTarget => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::CanHearTarget)
        }
        BehaviorNode::CanSmellTrail => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::CanSmellTrail)
        }
        BehaviorNode::HealthBelow(value) => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::HealthBelow(#value))
        }
        BehaviorNode::HungerAbove(value) => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::HungerAbove(#value))
        }
        BehaviorNode::IsNighttime => quote!(cosmos_core::behavior::StaticBehaviorNode::IsNighttime),
        BehaviorNode::LightLevelBelow(value) => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::LightLevelBelow(#value))
        }
        BehaviorNode::TemperatureInRange => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::TemperatureInRange)
        }
        BehaviorNode::NearNest => quote!(cosmos_core::behavior::StaticBehaviorNode::NearNest),
        BehaviorNode::AlliesNearby(count) => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::AlliesNearby(#count))
        }
        BehaviorNode::Wander { radius } => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::Wander { radius: #radius })
        }
        BehaviorNode::Patrol { waypoints } => {
            let waypoints = expand_world_pos_slice(waypoints);
            quote!(cosmos_core::behavior::StaticBehaviorNode::Patrol { waypoints: #waypoints })
        }
        BehaviorNode::ChaseTarget => quote!(cosmos_core::behavior::StaticBehaviorNode::ChaseTarget),
        BehaviorNode::FleeFromTarget => {
            quote!(cosmos_core::behavior::StaticBehaviorNode::FleeFromTarget)
        }
        BehaviorNode::AttackMelee { damage, range } => quote! {
            cosmos_core::behavior::StaticBehaviorNode::AttackMelee { damage: #damage, range: #range }
        },
        BehaviorNode::AttackRanged { projectile, range } => quote! {
            cosmos_core::behavior::StaticBehaviorNode::AttackRanged { projectile: #projectile, range: #range }
        },
        BehaviorNode::ReturnToNest { pos } => {
            let pos = expand_world_pos(*pos);
            quote!(cosmos_core::behavior::StaticBehaviorNode::ReturnToNest { pos: #pos })
        }
        BehaviorNode::Eat { target_material } => quote! {
            cosmos_core::behavior::StaticBehaviorNode::Eat { target_material: #target_material }
        },
        BehaviorNode::Drink => quote!(cosmos_core::behavior::StaticBehaviorNode::Drink),
        BehaviorNode::Dig { direction } => {
            let direction = expand_direction(*direction);
            quote!(cosmos_core::behavior::StaticBehaviorNode::Dig { direction: #direction })
        }
        BehaviorNode::Sleep => quote!(cosmos_core::behavior::StaticBehaviorNode::Sleep),
        BehaviorNode::CallAllies { radius } => quote! {
            cosmos_core::behavior::StaticBehaviorNode::CallAllies { radius: #radius }
        },
        BehaviorNode::Hide => quote!(cosmos_core::behavior::StaticBehaviorNode::Hide),
        BehaviorNode::Sequence(children) => {
            let children = expand_behavior_children(children)?;
            quote!(cosmos_core::behavior::StaticBehaviorNode::Sequence(#children))
        }
        BehaviorNode::Selector(children) => {
            let children = expand_behavior_children(children)?;
            quote!(cosmos_core::behavior::StaticBehaviorNode::Selector(#children))
        }
        BehaviorNode::Parallel(children) => {
            let children = expand_behavior_children(children)?;
            quote!(cosmos_core::behavior::StaticBehaviorNode::Parallel(#children))
        }
        BehaviorNode::RepeatUntilFail(child) => {
            let child = expand_static_behavior_node(child)?;
            quote!(cosmos_core::behavior::StaticBehaviorNode::RepeatUntilFail(&(#child)))
        }
        BehaviorNode::Inverter(child) => {
            let child = expand_static_behavior_node(child)?;
            quote!(cosmos_core::behavior::StaticBehaviorNode::Inverter(&(#child)))
        }
    })
}

fn expand_behavior_children(children: &[BehaviorNode]) -> Result<proc_macro2::TokenStream, String> {
    let mut tokens = Vec::with_capacity(children.len());
    for child in children {
        tokens.push(expand_static_behavior_node(child)?);
    }
    Ok(quote! { &[#(#tokens),*] })
}

fn expand_world_pos_slice(positions: &[cosmos_core::coord::WorldPos]) -> proc_macro2::TokenStream {
    let tokens = positions.iter().copied().map(expand_world_pos);
    quote! { &[#(#tokens),*] }
}

fn expand_item_kind(kind: &ItemKind) -> proc_macro2::TokenStream {
    match kind {
        ItemKind::Block { material } => {
            quote!(cosmos_core::item::ItemKind::Block { material: #material })
        }
        ItemKind::Tool {
            tool_type,
            tier,
            durability,
            efficiency,
        } => {
            let tool_type = expand_tool_type(*tool_type);
            quote! {
                cosmos_core::item::ItemKind::Tool {
                    tool_type: #tool_type,
                    tier: #tier,
                    durability: #durability,
                    efficiency: #efficiency,
                }
            }
        }
        ItemKind::Equipment { slot, stats } => {
            let slot = expand_equip_slot(*slot);
            let armor = stats.armor;
            let radiation_resistance = stats.radiation_resistance;
            let oxygen_bonus = stats.oxygen_bonus;
            let inventory_bonus_slots = stats.inventory_bonus_slots;
            quote! {
                cosmos_core::item::ItemKind::Equipment {
                    slot: #slot,
                    stats: cosmos_core::item::EquipStats {
                        armor: #armor,
                        radiation_resistance: #radiation_resistance,
                        oxygen_bonus: #oxygen_bonus,
                        inventory_bonus_slots: #inventory_bonus_slots,
                    },
                }
            }
        }
        ItemKind::Consumable { effect } => {
            let effect = expand_consumable_effect(*effect);
            quote!(cosmos_core::item::ItemKind::Consumable { effect: #effect })
        }
        ItemKind::Component => quote!(cosmos_core::item::ItemKind::Component),
        ItemKind::Fuel { energy_per_unit } => {
            quote!(cosmos_core::item::ItemKind::Fuel { energy_per_unit: #energy_per_unit })
        }
    }
}

fn expand_recipe_slots(slots: &[RecipeSlot]) -> proc_macro2::TokenStream {
    let entries = slots.iter().map(|slot| {
        let material = slot.material;
        let item = slot.item.as_deref().map_or_else(
            || quote!(None),
            |name| {
                let lit = syn::LitStr::new(name, Span::call_site());
                quote!(Some(#lit))
            },
        );
        let count = slot.count;
        quote! {
            cosmos_core::recipe::StaticRecipeSlot {
                material: #material,
                item: #item,
                count: #count,
            }
        }
    });
    quote! { &[#(#entries),*] }
}

fn expand_achievement_criteria(criteria: &AchievementCriteria) -> proc_macro2::TokenStream {
    let event = syn::LitStr::new(&criteria.event, Span::call_site());
    let target = criteria.target;
    quote! {
        cosmos_core::achievement::StaticAchievementCriteria {
            event: #event,
            target: #target,
        }
    }
}

fn expand_biome_ore_weights(weights: &[BiomeOreWeight]) -> proc_macro2::TokenStream {
    let entries = weights.iter().map(|weight| {
        let material = weight.material;
        let value = weight.weight;
        quote! { cosmos_core::biome::BiomeOreWeight { material: #material, weight: #value } }
    });
    quote! { &[#(#entries),*] }
}

fn expand_planet_kind(kind: PlanetKind) -> proc_macro2::TokenStream {
    match kind {
        PlanetKind::Starter => quote!(cosmos_planet::PlanetKind::Starter),
        PlanetKind::Desert => quote!(cosmos_planet::PlanetKind::Desert),
        PlanetKind::Frozen => quote!(cosmos_planet::PlanetKind::Frozen),
        PlanetKind::Volcanic => quote!(cosmos_planet::PlanetKind::Volcanic),
        PlanetKind::GasGiant => quote!(cosmos_planet::PlanetKind::GasGiant),
        PlanetKind::AsteroidBelt => quote!(cosmos_planet::PlanetKind::AsteroidBelt),
        PlanetKind::Radiation => quote!(cosmos_planet::PlanetKind::Radiation),
    }
}

fn expand_world_pos(pos: cosmos_core::coord::WorldPos) -> proc_macro2::TokenStream {
    let x = pos.x;
    let y = pos.y;
    let z = pos.z;
    quote! { cosmos_core::coord::WorldPos { x: #x, y: #y, z: #z } }
}

fn option_spawn_column(column: Option<cosmos_planet::SpawnColumn>) -> proc_macro2::TokenStream {
    column.map_or_else(
        || quote!(None),
        |column| {
            let x = column.x;
            let z = column.z;
            quote!(Some(cosmos_planet::SpawnColumn { x: #x, z: #z }))
        },
    )
}

fn expand_noise_params(params: NoiseParams) -> proc_macro2::TokenStream {
    let frequency = params.frequency;
    let amplitude = params.amplitude;
    let octaves = params.octaves;
    let lacunarity = params.lacunarity;
    let gain = params.gain;
    quote! {
        cosmos_planet::NoiseParams {
            frequency: #frequency,
            amplitude: #amplitude,
            octaves: #octaves,
            lacunarity: #lacunarity,
            gain: #gain,
        }
    }
}

fn expand_cave_params(params: CaveParams) -> proc_macro2::TokenStream {
    let frequency = params.frequency;
    let threshold = params.threshold;
    let warp_amplitude = params.warp_amplitude;
    let min_depth = params.min_depth;
    let max_depth = params.max_depth;
    let lake_chance = params.lake_chance;
    let crystal_chance = params.crystal_chance;
    let mushroom_chance = params.mushroom_chance;
    quote! {
        cosmos_planet::CaveParams {
            frequency: #frequency,
            threshold: #threshold,
            warp_amplitude: #warp_amplitude,
            min_depth: #min_depth,
            max_depth: #max_depth,
            lake_chance: #lake_chance,
            crystal_chance: #crystal_chance,
            mushroom_chance: #mushroom_chance,
        }
    }
}

fn expand_lsystem_def(def: &cosmos_core::vegetation::LSystemDef) -> proc_macro2::TokenStream {
    let axiom = syn::LitStr::new(&def.axiom, Span::call_site());
    let rules = def.rules.iter().map(|rule| {
        let symbol = rule.symbol;
        let expansion = syn::LitStr::new(&rule.expansion, Span::call_site());
        quote! {
            cosmos_planet::StaticLSystemRule {
                symbol: #symbol,
                expansion: #expansion,
            }
        }
    });
    let iterations = def.iterations;
    let segment_length = def.segment_length;
    let branch_angle = def.branch_angle;
    let trunk_radius = def.trunk_radius;
    let randomness = def.randomness;
    quote! {
        cosmos_planet::StaticLSystemDef {
            axiom: #axiom,
            rules: &[#(#rules),*],
            iterations: #iterations,
            segment_length: #segment_length,
            branch_angle: #branch_angle,
            trunk_radius: #trunk_radius,
            randomness: #randomness,
        }
    }
}

fn expand_canopy_algorithm(algorithm: &CanopyAlgorithm) -> proc_macro2::TokenStream {
    let attraction_points = algorithm.attraction_points;
    let influence_radius = algorithm.influence_radius;
    let kill_distance = algorithm.kill_distance;
    let leaf_radius = algorithm.leaf_radius;
    quote! {
        cosmos_core::vegetation::CanopyAlgorithm {
            attraction_points: #attraction_points,
            influence_radius: #influence_radius,
            kill_distance: #kill_distance,
            leaf_radius: #leaf_radius,
        }
    }
}

fn expand_growth_stages(stages: &[TreeGrowthStage]) -> proc_macro2::TokenStream {
    let entries = stages.iter().map(|stage| {
        let duration_ticks = stage.duration_ticks;
        let trunk_height = stage.trunk_height;
        let canopy_radius = stage.canopy_radius;
        let lsystem_iterations = stage.lsystem_iterations;
        let min_light = stage.min_light;
        let min_temperature = stage.min_temperature;
        let water_per_tick = stage.water_per_tick;
        quote! {
            cosmos_core::vegetation::TreeGrowthStage {
                duration_ticks: #duration_ticks,
                trunk_height: #trunk_height,
                canopy_radius: #canopy_radius,
                lsystem_iterations: #lsystem_iterations,
                min_light: #min_light,
                min_temperature: #min_temperature,
                water_per_tick: #water_per_tick,
            }
        }
    });
    quote! { &[#(#entries),*] }
}

fn expand_poi_structure(structure: &PoiStructure) -> proc_macro2::TokenStream {
    match structure {
        PoiStructure::Ruin {
            footprint,
            height,
            material,
            decay,
        } => quote! {
            cosmos_core::poi::PoiStructure::Ruin {
                footprint: [#(#footprint),*],
                height: #height,
                material: #material,
                decay: #decay,
            }
        },
        PoiStructure::Cave {
            room_count,
            corridor_width,
        } => quote! {
            cosmos_core::poi::PoiStructure::Cave {
                room_count: #room_count,
                corridor_width: #corridor_width,
            }
        },
        PoiStructure::Wreck {
            footprint,
            height,
            material,
        } => quote! {
            cosmos_core::poi::PoiStructure::Wreck {
                footprint: [#(#footprint),*],
                height: #height,
                material: #material,
            }
        },
        PoiStructure::Anomaly { effect, material } => {
            let effect = expand_anomaly_effect(*effect);
            quote! {
                cosmos_core::poi::PoiStructure::Anomaly {
                    effect: #effect,
                    material: #material,
                }
            }
        }
    }
}

fn expand_anomaly_effect(effect: AnomalyEffect) -> proc_macro2::TokenStream {
    match effect {
        AnomalyEffect::AntiGravity { radius } => {
            quote!(cosmos_core::poi::AnomalyEffect::AntiGravity { radius: #radius })
        }
        AnomalyEffect::Radiation { intensity } => {
            quote!(cosmos_core::poi::AnomalyEffect::Radiation { intensity: #intensity })
        }
        AnomalyEffect::TemperatureExtreme { temperature } => {
            quote!(cosmos_core::poi::AnomalyEffect::TemperatureExtreme { temperature: #temperature })
        }
    }
}

fn expand_poi_loot_entries(entries: &[cosmos_core::poi::PoiLootEntry]) -> proc_macro2::TokenStream {
    let tokens = entries.iter().map(|entry| {
        let item = entry.item;
        let max_count = entry.max_count;
        let probability = entry.probability;
        quote! {
            cosmos_core::poi::PoiLootEntry {
                item: #item,
                max_count: #max_count,
                probability: #probability,
            }
        }
    });
    quote! { &[#(#tokens),*] }
}

fn expand_poi_creature_spawns(
    entries: &[cosmos_core::poi::PoiCreatureSpawn],
) -> proc_macro2::TokenStream {
    let tokens = entries.iter().map(|entry| {
        let species = syn::LitStr::new(&entry.species, Span::call_site());
        let count = entry.count;
        quote! {
            cosmos_core::poi::StaticPoiCreatureSpawn {
                species: #species,
                count: #count,
            }
        }
    });
    quote! { &[#(#tokens),*] }
}

fn expand_phase(phase: Phase) -> proc_macro2::TokenStream {
    match phase {
        Phase::Solid => quote!(cosmos_core::material::Phase::Solid),
        Phase::Liquid => quote!(cosmos_core::material::Phase::Liquid),
        Phase::Gas => quote!(cosmos_core::material::Phase::Gas),
        Phase::Plasma => quote!(cosmos_core::material::Phase::Plasma),
    }
}

fn expand_signal(signal: SignalBehavior) -> proc_macro2::TokenStream {
    match signal {
        SignalBehavior::None => quote!(cosmos_core::signal::SignalBehavior::None),
        SignalBehavior::Wire { max_channels } => {
            quote!(cosmos_core::signal::SignalBehavior::Wire { max_channels: #max_channels })
        }
        SignalBehavior::Source { strength } => {
            quote!(cosmos_core::signal::SignalBehavior::Source { strength: #strength })
        }
        SignalBehavior::Gate(kind) => {
            let kind = match kind {
                cosmos_core::signal::GateKind::And => quote!(cosmos_core::signal::GateKind::And),
                cosmos_core::signal::GateKind::Or => quote!(cosmos_core::signal::GateKind::Or),
                cosmos_core::signal::GateKind::Not => quote!(cosmos_core::signal::GateKind::Not),
                cosmos_core::signal::GateKind::Xor => quote!(cosmos_core::signal::GateKind::Xor),
                cosmos_core::signal::GateKind::Latch => {
                    quote!(cosmos_core::signal::GateKind::Latch)
                }
                cosmos_core::signal::GateKind::Comparator => {
                    quote!(cosmos_core::signal::GateKind::Comparator)
                }
            };
            quote!(cosmos_core::signal::SignalBehavior::Gate(#kind))
        }
        SignalBehavior::Sensor(kind) => {
            let kind = match kind {
                cosmos_core::signal::SensorKind::Temperature => {
                    quote!(cosmos_core::signal::SensorKind::Temperature)
                }
                cosmos_core::signal::SensorKind::Light => {
                    quote!(cosmos_core::signal::SensorKind::Light)
                }
                cosmos_core::signal::SensorKind::Pressure => {
                    quote!(cosmos_core::signal::SensorKind::Pressure)
                }
                cosmos_core::signal::SensorKind::EntityDetect => {
                    quote!(cosmos_core::signal::SensorKind::EntityDetect)
                }
                cosmos_core::signal::SensorKind::ItemDetect => {
                    quote!(cosmos_core::signal::SensorKind::ItemDetect)
                }
            };
            quote!(cosmos_core::signal::SignalBehavior::Sensor(#kind))
        }
        SignalBehavior::Actuator(kind) => {
            let kind = match kind {
                cosmos_core::signal::ActuatorKind::Piston => {
                    quote!(cosmos_core::signal::ActuatorKind::Piston)
                }
                cosmos_core::signal::ActuatorKind::Motor => {
                    quote!(cosmos_core::signal::ActuatorKind::Motor)
                }
                cosmos_core::signal::ActuatorKind::Valve => {
                    quote!(cosmos_core::signal::ActuatorKind::Valve)
                }
                cosmos_core::signal::ActuatorKind::Lamp => {
                    quote!(cosmos_core::signal::ActuatorKind::Lamp)
                }
                cosmos_core::signal::ActuatorKind::Dispenser => {
                    quote!(cosmos_core::signal::ActuatorKind::Dispenser)
                }
            };
            quote!(cosmos_core::signal::SignalBehavior::Actuator(#kind))
        }
        SignalBehavior::Timer { period_ticks } => {
            quote!(cosmos_core::signal::SignalBehavior::Timer { period_ticks: #period_ticks })
        }
    }
}

fn expand_optical(optical: OpticalProps) -> proc_macro2::TokenStream {
    let albedo = f32_array(optical.albedo);
    let roughness = f32_const(optical.roughness);
    let metallic = f32_const(optical.metallic);
    let emission = f32_const(optical.emission);
    let ior = f32_const(optical.ior);
    let opacity = f32_const(optical.opacity);
    let absorption = f32_array(optical.absorption);
    let subsurface = f32_const(optical.subsurface);
    let subsurface_color = f32_array(optical.subsurface_color);
    let padding = f32_const(optical._padding);
    quote! {
        cosmos_core::material::OpticalProps {
            albedo: #albedo,
            roughness: #roughness,
            metallic: #metallic,
            emission: #emission,
            ior: #ior,
            opacity: #opacity,
            absorption: #absorption,
            subsurface: #subsurface,
            subsurface_color: #subsurface_color,
            _padding: #padding,
        }
    }
}

fn expand_tool_type(tool_type: ToolType) -> proc_macro2::TokenStream {
    match tool_type {
        ToolType::Pickaxe => quote!(cosmos_core::item::ToolType::Pickaxe),
        ToolType::Axe => quote!(cosmos_core::item::ToolType::Axe),
        ToolType::Shovel => quote!(cosmos_core::item::ToolType::Shovel),
        ToolType::Sword => quote!(cosmos_core::item::ToolType::Sword),
        ToolType::Hammer => quote!(cosmos_core::item::ToolType::Hammer),
        ToolType::Wrench => quote!(cosmos_core::item::ToolType::Wrench),
    }
}

fn expand_equip_slot(slot: EquipSlot) -> proc_macro2::TokenStream {
    match slot {
        EquipSlot::Head => quote!(cosmos_core::item::EquipSlot::Head),
        EquipSlot::Chest => quote!(cosmos_core::item::EquipSlot::Chest),
        EquipSlot::Legs => quote!(cosmos_core::item::EquipSlot::Legs),
        EquipSlot::Feet => quote!(cosmos_core::item::EquipSlot::Feet),
        EquipSlot::Backpack => quote!(cosmos_core::item::EquipSlot::Backpack),
    }
}

fn expand_consumable_effect(effect: ConsumableEffect) -> proc_macro2::TokenStream {
    match effect {
        ConsumableEffect::RestoreHealth(amount) => {
            quote!(cosmos_core::item::ConsumableEffect::RestoreHealth(#amount))
        }
        ConsumableEffect::RestoreHunger(amount) => {
            quote!(cosmos_core::item::ConsumableEffect::RestoreHunger(#amount))
        }
        ConsumableEffect::RestoreOxygen(amount) => {
            quote!(cosmos_core::item::ConsumableEffect::RestoreOxygen(#amount))
        }
    }
}

fn expand_direction(direction: cosmos_core::direction::Direction) -> proc_macro2::TokenStream {
    match direction {
        cosmos_core::direction::Direction::PosX => quote!(cosmos_core::direction::Direction::PosX),
        cosmos_core::direction::Direction::NegX => quote!(cosmos_core::direction::Direction::NegX),
        cosmos_core::direction::Direction::PosY => quote!(cosmos_core::direction::Direction::PosY),
        cosmos_core::direction::Direction::NegY => quote!(cosmos_core::direction::Direction::NegY),
        cosmos_core::direction::Direction::PosZ => quote!(cosmos_core::direction::Direction::PosZ),
        cosmos_core::direction::Direction::NegZ => quote!(cosmos_core::direction::Direction::NegZ),
    }
}

fn expand_str_slice(values: &[String]) -> proc_macro2::TokenStream {
    let values = values
        .iter()
        .map(|value| syn::LitStr::new(value, Span::call_site()));
    quote! { &[#(#values),*] }
}

fn f32_const(value: f32) -> proc_macro2::TokenStream {
    let bits = value.to_bits();
    quote!(f32::from_bits(#bits))
}

fn f64_const(value: f64) -> proc_macro2::TokenStream {
    let bits = value.to_bits();
    quote!(f64::from_bits(#bits))
}

fn f32_array<const N: usize>(values: [f32; N]) -> proc_macro2::TokenStream {
    let items = values.into_iter().map(f32_const);
    quote!([#(#items),*])
}

fn option_f32(value: Option<f32>) -> proc_macro2::TokenStream {
    value.map_or_else(
        || quote!(None),
        |value| {
            let value = f32_const(value);
            quote!(Some(#value))
        },
    )
}

fn option_u16(value: Option<u16>) -> proc_macro2::TokenStream {
    value.map_or_else(|| quote!(None), |value| quote!(Some(#value)))
}

fn option_i64(value: Option<i64>) -> proc_macro2::TokenStream {
    value.map_or_else(|| quote!(None), |value| quote!(Some(#value)))
}

fn option_lit_str(value: Option<&str>) -> proc_macro2::TokenStream {
    value.map_or_else(
        || quote!(None),
        |value| {
            let value = syn::LitStr::new(value, Span::call_site());
            quote!(Some(#value))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::AssetSpec;

    #[test]
    fn parses_asset_spec_with_and_without_trailing_comma() {
        let parsed: AssetSpec = syn::parse2(quote::quote!("materials", "../assets/materials.toml"))
            .expect("basic spec should parse");
        assert_eq!(parsed.kind.value(), "materials");
        assert_eq!(parsed.path.value(), "../assets/materials.toml");

        let with_comma: AssetSpec =
            syn::parse2(quote::quote!("creatures", "assets/creatures.toml",))
                .expect("trailing comma spec should parse");
        assert_eq!(with_comma.kind.value(), "creatures");
        assert_eq!(with_comma.path.value(), "assets/creatures.toml");
    }

    #[test]
    fn rejects_malformed_asset_spec() {
        assert!(
            syn::parse2::<AssetSpec>(quote::quote!(materials, "assets/materials.toml")).is_err()
        );
        assert!(syn::parse2::<AssetSpec>(quote::quote!("materials")).is_err());
        assert!(syn::parse2::<AssetSpec>(quote::quote!("materials", "a.toml", "extra")).is_err());
    }
}
