use std::f32::consts::{PI, TAU};

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_SIZE_I64, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::vegetation::{
    CanopyAlgorithm, LSystemDef, LSystemRule, TreeGrowthStage, VegetationSpeciesDef,
};
use cosmos_core::voxel::MaterialId;
use rustc_hash::FxHashSet;
use serde::Deserialize;
use thiserror::Error;

/// Maximum radial or tangential extent of any generated tree from its surface
/// anchor in metres.
///
/// Strictly smaller than [`CHUNK_SIZE`] (`32 m`) so inspecting a chunk and its
/// 26 immediate neighbours (`±1` chunk halo) captures every tree whose trunk,
/// branches, or canopy can intersect it.
pub const MAX_TREE_EXTENT_M: f32 = 28.0;

const MAX_LSYSTEM_LEN: usize = 1024;
const MAX_COLONIZATION_ATTRACTORS: usize = 192;
const MAX_COLONIZATION_NODES: usize = 220;
const MAX_COLONIZATION_ITERS: usize = 10;
const GOLDEN_ANGLE_RAD: f32 = 2.399_963_2;

const SALT_LSYSTEM_RNG: u64 = 0x1575_7E30_5EED_0001;
const SALT_CANOPY_RNG: u64 = 0xCA40_9710_5EED_0002;

/// Compile-time static representation of a [`VegetationSpeciesDef`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticVegetationSpeciesDef {
    /// Unique species name.
    pub name: &'static str,
    /// Material ID used for trunk and branch voxels.
    pub trunk_material: u16,
    /// Material ID used for leaf canopy voxels (`0` if leafless).
    pub leaf_material: u16,
    /// L-system grammar and turtle geometry parameters.
    pub lsystem: StaticLSystemDef,
    /// Space-colonization canopy parameters.
    pub canopy_algorithm: CanopyAlgorithm,
    /// Ordered growth stage definitions from sapling to mature tree.
    pub growth_stages: &'static [TreeGrowthStage],
    /// Biome names where this species can spawn.
    pub biomes: &'static [&'static str],
    /// Minimum Poisson-disk spacing between trees of this species in metres.
    pub min_spacing: u8,
}

/// Compile-time static representation of an [`LSystemDef`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticLSystemDef {
    /// Initial axiom string before expansion.
    pub axiom: &'static str,
    /// Production rules applied during each iteration.
    pub rules: &'static [StaticLSystemRule],
    /// Maximum number of L-system expansion iterations.
    pub iterations: u8,
    /// Nominal step length per `'F'` command in metres.
    pub segment_length: u8,
    /// Base branching turn angle in radians.
    pub branch_angle: f32,
    /// Nominal trunk radius parameter in metres.
    pub trunk_radius: u8,
    /// Stochastic angular and length jitter factor (`0.0..=1.0`).
    pub randomness: f32,
}

/// Compile-time static representation of an [`LSystemRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticLSystemRule {
    /// Grammar symbol matched by this rule.
    pub symbol: char,
    /// Replacement string substituted for `symbol`.
    pub expansion: &'static str,
}

/// Fail-fast validation or TOML parsing error when loading [`VegetationRegistry`].
#[derive(Debug, Error)]
pub enum VegetationLoadError {
    /// TOML deserialization failure.
    #[error("failed to parse vegetation TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// Two species definitions shared the same name.
    #[error("duplicate vegetation species '{name}'")]
    DuplicateSpecies {
        /// Duplicated species name.
        name: String,
    },
    /// A species field violated physical or algorithmic bounds.
    #[error("vegetation species '{species}' has invalid field '{field}': {reason}")]
    InvalidField {
        /// Name of the invalid species.
        species: String,
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of the violated invariant.
        reason: String,
    },
    /// A species referenced a biome absent from [`BiomeRegistry`].
    #[error("vegetation species '{species}' references unknown biome '{biome}'")]
    UnknownBiome {
        /// Referencing species name.
        species: String,
        /// Missing biome name.
        biome: String,
    },
    /// A biome referenced a vegetation species absent from [`VegetationRegistry`].
    #[error("biome '{biome}' references unknown vegetation species '{species}'")]
    UnknownSpeciesInBiome {
        /// Referencing biome name.
        biome: String,
        /// Missing species name.
        species: String,
    },
    /// A biome and vegetation species did not list each other symmetrically.
    #[error("biome '{biome}' and vegetation species '{species}' do not reference each other")]
    BiomeSpeciesMismatch {
        /// Biome name in the mismatched pair.
        biome: String,
        /// Species name in the mismatched pair.
        species: String,
    },
    /// A species referenced a material ID absent from [`MaterialRegistry`].
    #[error(
        "vegetation species '{species}' field '{field}' references unknown material {material}"
    )]
    UnknownMaterial {
        /// Referencing species name.
        species: String,
        /// Field containing the unknown material ID.
        field: &'static str,
        /// Unrecognized material ID.
        material: MaterialId,
    },
    /// A biome referenced a material ID absent from [`MaterialRegistry`].
    #[error("biome '{biome}' field '{field}' references unknown material {material}")]
    UnknownBiomeMaterial {
        /// Referencing biome name.
        biome: String,
        /// Field containing the unknown material ID.
        field: &'static str,
        /// Unrecognized material ID.
        material: MaterialId,
    },
}

fn invalid_field(
    species: &str,
    field: &'static str,
    reason: impl Into<String>,
) -> VegetationLoadError {
    VegetationLoadError::InvalidField {
        species: species.to_owned(),
        field,
        reason: reason.into(),
    }
}

/// Validate a single [`VegetationSpeciesDef`] for SI bounds and structural invariants.
///
/// # Errors
///
/// Returns [`VegetationLoadError::InvalidField`] if any field violates physical
/// or algorithmic bounds.
pub fn validate_species_def(entry: &VegetationSpeciesDef) -> Result<(), VegetationLoadError> {
    if entry.name.trim().is_empty() {
        return Err(invalid_field(&entry.name, "name", "must not be empty"));
    }
    if entry.min_spacing == 0 {
        return Err(invalid_field(
            &entry.name,
            "min_spacing",
            "must be strictly positive (>= 1 m)",
        ));
    }
    validate_growth_stages_and_biomes(entry)?;
    validate_lsystem_and_canopy(entry)?;
    Ok(())
}

fn validate_growth_stages_and_biomes(
    entry: &VegetationSpeciesDef,
) -> Result<(), VegetationLoadError> {
    if entry.growth_stages.is_empty() {
        return Err(invalid_field(
            &entry.name,
            "growth_stages",
            "must define at least one growth stage",
        ));
    }
    for stage in &entry.growth_stages {
        if stage.duration_ticks == 0 {
            return Err(invalid_field(
                &entry.name,
                "growth_stages.duration_ticks",
                "must be strictly positive",
            ));
        }
        if !stage.min_light.is_finite() || !(0.0..=1.0).contains(&stage.min_light) {
            return Err(invalid_field(
                &entry.name,
                "growth_stages.min_light",
                format!("must be within 0..=1, got {}", stage.min_light),
            ));
        }
        if !stage.water_per_tick.is_finite() || stage.water_per_tick < 0.0 {
            return Err(invalid_field(
                &entry.name,
                "growth_stages.water_per_tick",
                format!(
                    "must be finite and non-negative, got {}",
                    stage.water_per_tick
                ),
            ));
        }
    }
    if entry.biomes.is_empty() {
        return Err(invalid_field(
            &entry.name,
            "biomes",
            "must reference at least one biome",
        ));
    }
    let mut seen_biomes = FxHashSet::default();
    for biome in &entry.biomes {
        if biome.trim().is_empty() {
            return Err(invalid_field(
                &entry.name,
                "biomes",
                "biome name must not be empty",
            ));
        }
        if !seen_biomes.insert(biome.as_str()) {
            return Err(invalid_field(
                &entry.name,
                "biomes",
                format!("duplicate biome reference '{biome}'"),
            ));
        }
    }
    Ok(())
}

fn validate_lsystem_and_canopy(entry: &VegetationSpeciesDef) -> Result<(), VegetationLoadError> {
    if entry.lsystem.axiom.is_empty() {
        return Err(invalid_field(
            &entry.name,
            "lsystem.axiom",
            "must not be empty",
        ));
    }
    if entry.lsystem.segment_length == 0 {
        return Err(invalid_field(
            &entry.name,
            "lsystem.segment_length",
            "must be strictly positive (>= 1 m)",
        ));
    }
    if entry.lsystem.trunk_radius == 0 {
        return Err(invalid_field(
            &entry.name,
            "lsystem.trunk_radius",
            "must be strictly positive (>= 1 m)",
        ));
    }
    if !entry.lsystem.branch_angle.is_finite()
        || entry.lsystem.branch_angle <= 0.0
        || entry.lsystem.branch_angle > PI
    {
        return Err(invalid_field(
            &entry.name,
            "lsystem.branch_angle",
            format!(
                "must be an SI angle in radians within (0, pi], got {}",
                entry.lsystem.branch_angle
            ),
        ));
    }
    if !entry.lsystem.randomness.is_finite() || !(0.0..=1.0).contains(&entry.lsystem.randomness) {
        return Err(invalid_field(
            &entry.name,
            "lsystem.randomness",
            format!("must be within 0..=1, got {}", entry.lsystem.randomness),
        ));
    }
    let canopy = &entry.canopy_algorithm;
    if !canopy.influence_radius.is_finite() || canopy.influence_radius <= 0.0 {
        return Err(invalid_field(
            &entry.name,
            "canopy_algorithm.influence_radius",
            format!(
                "must be finite and positive, got {}",
                canopy.influence_radius
            ),
        ));
    }
    if !canopy.kill_distance.is_finite()
        || canopy.kill_distance <= 0.0
        || canopy.kill_distance > canopy.influence_radius
    {
        return Err(invalid_field(
            &entry.name,
            "canopy_algorithm.kill_distance",
            format!(
                "must be within (0, influence_radius={}], got {}",
                canopy.influence_radius, canopy.kill_distance
            ),
        ));
    }
    Ok(())
}

/// Registry of validated procedural vegetation species definitions.
#[derive(Debug, Default, Clone)]
pub struct VegetationRegistry {
    species: Vec<VegetationSpeciesDef>,
}

impl VegetationRegistry {
    /// Construct a [`VegetationRegistry`] from compile-time static species
    /// definitions.
    ///
    /// # Panics
    ///
    /// Panics if any static species fails validation or has a duplicate name.
    #[must_use]
    pub fn from_static_species(species: &'static [StaticVegetationSpeciesDef]) -> Self {
        Self::new(
            species
                .iter()
                .map(|entry| VegetationSpeciesDef {
                    name: entry.name.to_owned(),
                    trunk_material: entry.trunk_material,
                    leaf_material: entry.leaf_material,
                    lsystem: LSystemDef {
                        axiom: entry.lsystem.axiom.to_owned(),
                        rules: entry
                            .lsystem
                            .rules
                            .iter()
                            .map(|rule| LSystemRule {
                                symbol: rule.symbol,
                                expansion: rule.expansion.to_owned(),
                            })
                            .collect(),
                        iterations: entry.lsystem.iterations,
                        segment_length: entry.lsystem.segment_length,
                        branch_angle: entry.lsystem.branch_angle,
                        trunk_radius: entry.lsystem.trunk_radius,
                        randomness: entry.lsystem.randomness,
                    },
                    canopy_algorithm: entry.canopy_algorithm.clone(),
                    growth_stages: entry.growth_stages.to_vec(),
                    biomes: entry
                        .biomes
                        .iter()
                        .map(|biome| (*biome).to_owned())
                        .collect(),
                    min_spacing: entry.min_spacing,
                })
                .collect(),
        )
    }

    /// Construct a [`VegetationRegistry`] from validated species definitions.
    ///
    /// # Panics
    ///
    /// Panics if validation fails or duplicate species names are present.
    #[must_use]
    pub fn new(species: Vec<VegetationSpeciesDef>) -> Self {
        Self::try_new(species).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Construct a [`VegetationRegistry`] with fail-fast field validation.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationLoadError`] on duplicate species names or invalid SI
    /// parameters.
    pub fn try_new(species: Vec<VegetationSpeciesDef>) -> Result<Self, VegetationLoadError> {
        let mut names = FxHashSet::default();
        for entry in &species {
            validate_species_def(entry)?;
            if !names.insert(entry.name.as_str()) {
                return Err(VegetationLoadError::DuplicateSpecies {
                    name: entry.name.clone(),
                });
            }
        }
        Ok(Self { species })
    }

    /// Parse a vegetation registry from a TOML string and validate species
    /// fields.
    ///
    /// # Errors
    ///
    /// Returns [`toml::de::Error`] if TOML parsing fails.
    ///
    /// # Panics
    ///
    /// Panics if any parsed species violates [`validate_species_def`] or has a
    /// duplicate name.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct VegetationTable {
            species: Vec<VegetationSpeciesDef>,
        }

        let parsed: VegetationTable = toml::from_str(input)?;
        Ok(Self::new(parsed.species))
    }

    /// Parse `assets/vegetation.toml` and fail-fast validate all biome and
    /// material cross-references.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationLoadError`] if parsing fails, any SI/algorithmic
    /// bound is violated, or any biome/material cross-reference is missing or
    /// mismatched.
    pub fn from_toml_str_validated(
        input: &str,
        biomes: &BiomeRegistry,
        materials: &MaterialRegistry,
    ) -> Result<Self, VegetationLoadError> {
        #[derive(Deserialize)]
        struct VegetationTable {
            species: Vec<VegetationSpeciesDef>,
        }

        let parsed: VegetationTable = toml::from_str(input)?;
        let registry = Self::try_new(parsed.species)?;
        registry.validate_against_registries(biomes, materials)?;
        Ok(registry)
    }

    /// Validate bidirectional cross-references between `self` and `biomes`.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationLoadError`] if any species references an unknown
    /// biome, any biome references an unknown species, or a biome–species
    /// mapping is asymmetric.
    pub fn validate_biomes(&self, biomes: &BiomeRegistry) -> Result<(), VegetationLoadError> {
        for species in &self.species {
            validate_species_def(species)?;
            for biome_name in &species.biomes {
                let Some(biome) = biomes.get_by_name(biome_name) else {
                    return Err(VegetationLoadError::UnknownBiome {
                        species: species.name.clone(),
                        biome: biome_name.clone(),
                    });
                };
                if !biome.tree_species.iter().any(|name| name == &species.name) {
                    return Err(VegetationLoadError::BiomeSpeciesMismatch {
                        biome: biome.name.clone(),
                        species: species.name.clone(),
                    });
                }
            }
        }
        for (_, biome) in biomes.iter() {
            for species_name in &biome.tree_species {
                let Some(species) = self.get_by_name(species_name) else {
                    return Err(VegetationLoadError::UnknownSpeciesInBiome {
                        biome: biome.name.clone(),
                        species: species_name.clone(),
                    });
                };
                if !species.biomes.iter().any(|name| name == &biome.name) {
                    return Err(VegetationLoadError::BiomeSpeciesMismatch {
                        biome: biome.name.clone(),
                        species: species.name.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validate all cross-references across `VegetationRegistry`,
    /// `BiomeRegistry`, and `MaterialRegistry`.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationLoadError`] on any missing biome, species, or
    /// material reference.
    pub fn validate_against_registries(
        &self,
        biomes: &BiomeRegistry,
        materials: &MaterialRegistry,
    ) -> Result<(), VegetationLoadError> {
        self.validate_biomes(biomes)?;

        let check_material =
            |material: MaterialId| material != 0 && materials.get(material).is_some();

        for species in &self.species {
            if !check_material(species.trunk_material) {
                return Err(VegetationLoadError::UnknownMaterial {
                    species: species.name.clone(),
                    field: "trunk_material",
                    material: species.trunk_material,
                });
            }
            if species.canopy_algorithm.leaf_radius > 0 && !check_material(species.leaf_material) {
                return Err(VegetationLoadError::UnknownMaterial {
                    species: species.name.clone(),
                    field: "leaf_material",
                    material: species.leaf_material,
                });
            }
            if species.leaf_material != 0 && materials.get(species.leaf_material).is_none() {
                return Err(VegetationLoadError::UnknownMaterial {
                    species: species.name.clone(),
                    field: "leaf_material",
                    material: species.leaf_material,
                });
            }
        }

        for (_, biome) in biomes.iter() {
            if !check_material(biome.surface_material) {
                return Err(VegetationLoadError::UnknownBiomeMaterial {
                    biome: biome.name.clone(),
                    field: "surface_material",
                    material: biome.surface_material,
                });
            }
            if !check_material(biome.subsurface_material) {
                return Err(VegetationLoadError::UnknownBiomeMaterial {
                    biome: biome.name.clone(),
                    field: "subsurface_material",
                    material: biome.subsurface_material,
                });
            }
            for ore in &biome.ore_weights {
                if !check_material(ore.material) {
                    return Err(VegetationLoadError::UnknownBiomeMaterial {
                        biome: biome.name.clone(),
                        field: "ore_weights.material",
                        material: ore.material,
                    });
                }
            }
        }

        Ok(())
    }

    /// Look up a vegetation species definition by unique name.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&VegetationSpeciesDef> {
        self.species.iter().find(|entry| entry.name == name)
    }

    /// Number of registered vegetation species.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.species.len()
    }

    /// Whether this holds nothing at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    /// Iterate over all registered vegetation species definitions.
    pub fn iter(&self) -> impl Iterator<Item = &VegetationSpeciesDef> {
        self.species.iter()
    }

    /// Maximum `min_spacing` across all registered species (metres).
    #[must_use]
    pub fn max_min_spacing(&self) -> u8 {
        self.species
            .iter()
            .map(|entry| entry.min_spacing)
            .max()
            .unwrap_or(4)
    }

    /// Minimum `min_spacing` across all registered species (metres).
    #[must_use]
    pub fn min_min_spacing(&self) -> u8 {
        self.species
            .iter()
            .map(|entry| entry.min_spacing)
            .min()
            .unwrap_or(4)
    }
}

/// A single cylindrical branch segment in the tree's local tangent frame
/// (`+Y` aligned to planetary radial `r_hat`, origin at surface anchor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchSegment {
    /// Segment start position in local tangent metres.
    pub start: [f32; 3],
    /// Segment end position in local tangent metres.
    pub end: [f32; 3],
    /// Cylinder radius in metres.
    pub radius_m: f32,
}

/// A spherical leaf cluster in the tree's local tangent frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafCluster {
    /// Cluster sphere center in local tangent metres.
    pub center: [f32; 3],
    /// Cluster sphere radius in metres.
    pub radius_m: f32,
}

/// Deterministic 3D L-system + space-colonization tree skeleton in local
/// tangent space (`+Y = r_hat`).
#[derive(Debug, Clone, PartialEq)]
pub struct TreeSkeleton {
    /// Trunk and branch cylindrical segments.
    pub segments: Vec<BranchSegment>,
    /// Terminal leaf canopy spheres.
    pub leaves: Vec<LeafCluster>,
    /// Conservative spherical bounding radius around the local origin in metres.
    pub bounding_radius_m: f32,
}

/// Deterministic surface tree anchor selected by spherical Poisson-disk sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeAnchor<'a> {
    /// World voxel coordinate of the surface anchor.
    pub world_pos: WorldPos,
    /// Outward planetary unit normal at `world_pos`.
    pub r_hat: [f64; 3],
    /// Local terrain surface radius from the planet center in metres.
    pub surface_radius: f64,
    /// Selected vegetation species definition.
    pub species: &'a VegetationSpeciesDef,
}

#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn from_anchor(seed: u64, anchor: WorldPos, species_name: &str, salt: u64) -> Self {
        let mut h = seed
            ^ salt
            ^ anchor.x.cast_unsigned().wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ anchor.y.cast_unsigned().wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ anchor.z.cast_unsigned().wrapping_mul(0x94D0_49BB_1331_11EB);
        for byte in species_name.as_bytes() {
            h = h.wrapping_mul(0x1000_0000_01B3) ^ u64::from(*byte);
        }
        Self { state: mix64(h) }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    fn next_f32(&mut self) -> f32 {
        // 24-bit uniform mantissa in [0, 1).
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit shifted mantissa fits exactly in f32"
        )]
        let mantissa = (self.next_u64() >> 40) as f32;
        mantissa * (1.0 / 16_777_216.0_f32)
    }

    fn next_signed(&mut self) -> f32 {
        self.next_f32().mul_add(2.0, -1.0)
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministically expand a species L-system grammar for `iterations` steps.
#[must_use]
pub fn expand_lsystem(species: &VegetationSpeciesDef, iterations: u8) -> String {
    let mut current = species.lsystem.axiom.clone();
    for _ in 0..iterations {
        let mut next = String::with_capacity((current.len() * 2).min(MAX_LSYSTEM_LEN));
        for symbol in current.chars() {
            if next.len() >= MAX_LSYSTEM_LEN {
                break;
            }
            if let Some(rule) = species
                .lsystem
                .rules
                .iter()
                .find(|rule| rule.symbol == symbol)
            {
                let remaining = MAX_LSYSTEM_LEN - next.len();
                if rule.expansion.len() <= remaining {
                    next.push_str(&rule.expansion);
                } else {
                    next.push_str(&rule.expansion[..remaining]);
                    break;
                }
            } else {
                next.push(symbol);
            }
        }
        current = next;
    }
    current
}

#[derive(Debug, Clone, Copy)]
struct TurtleState {
    pos: [f32; 3],
    heading: [f32; 3],
    right: [f32; 3],
    forward: [f32; 3],
    depth: u8,
    moved: bool,
}

fn growth_stage(species: &VegetationSpeciesDef, roll: u64) -> &TreeGrowthStage {
    // Sample a stand with continuous recruitment. The final stage persists
    // for a full growth cycle after reaching maturity.
    let cycle: u64 = species
        .growth_stages
        .iter()
        .map(|stage| u64::from(stage.duration_ticks))
        .sum();
    let mut age = roll % (2 * cycle);
    species
        .growth_stages
        .iter()
        .find(|stage| {
            let duration = u64::from(stage.duration_ticks);
            if age < duration {
                return true;
            }
            age -= duration;
            false
        })
        .unwrap_or_else(|| {
            species
                .growth_stages
                .last()
                .expect("tree needs growth stages")
        })
}

fn taper_whorls(
    segments: &mut [BranchSegment],
    colonized_tips: &mut Vec<[f32; 3]>,
    base_trunk_h: f32,
    radius: f32,
) {
    // Whorl length is proportional to the age of that tier. Apply
    // the cone to *every* joint, including the original L-system
    // branches, so no branch separates from its terminal needles.
    let leader = segments
        .iter()
        .map(|seg| seg.end[1])
        .fold(base_trunk_h, f32::max);
    let taper = |joint: &mut [f32; 3]| {
        let remaining = (leader - joint[1]) / (leader - base_trunk_h).max(1.0);
        let width = radius * remaining;
        let reach = joint[0].hypot(joint[2]);
        if reach > width {
            joint[0] *= width / reach;
            joint[2] *= width / reach;
        }
    };
    for branch in &mut *segments {
        taper(&mut branch.start);
        taper(&mut branch.end);
    }
    colonized_tips.iter_mut().for_each(taper);
    // Evergreen shoots retain needles from earlier growth flushes.
    // Include successive lateral joints, leaving the bare leader alone.
    colonized_tips.extend(
        segments
            .iter()
            .map(|seg| seg.end)
            .filter(|[x, _, z]| *x != 0.0 || *z != 0.0),
    );
}

fn terminal_foliage(
    mut colonized_tips: Vec<[f32; 3]>,
    effective_leaf_r: f32,
    conifer: bool,
    canopy_rng: &mut DeterministicRng,
) -> Vec<LeafCluster> {
    // A one-metre exclusion distance can erase every lateral tuft on
    // a sapling. Thin clusters in proportion to their own radius and
    // let the highest shoot retain its terminal foliage first.
    let min_cluster_dist_sq = (effective_leaf_r * 0.55).powi(2);
    if let Some((leader, _)) = colonized_tips
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a[1].total_cmp(&b[1]))
    {
        colonized_tips.swap(0, leader);
    }

    let mut leaves = Vec::with_capacity(colonized_tips.len());
    // Reach a lateral voxel centre one metre from the leader even
    // if the bud sits halfway between two voxel layers.
    let min_radius = 1.0_f32.hypot(0.5);
    for mut tip in colonized_tips {
        // A terminal bud projects half a voxel beyond its woody shoot.
        // Without that offset, a small leaf tuft can rasterise entirely
        // inside the wood at the end of the branch.
        if !conifer || effective_leaf_r <= 1.0 {
            tip[1] += 0.5;
        }
        if leaves
            .iter()
            .any(|existing: &LeafCluster| vec3_dist_sq(existing.center, tip) < min_cluster_dist_sq)
        {
            continue;
        }
        leaves.push(LeafCluster {
            center: tip,
            radius_m: (effective_leaf_r * canopy_rng.next_f32().mul_add(0.35, 0.65))
                .max(min_radius),
        });
    }
    leaves
}

/// Evaluate a deterministic L-system + space-colonization tree skeleton in the
/// local tangent frame (`+Y = r_hat`, origin `[0, 0, 0]` at `anchor`).
///
/// # Panics
///
/// Panics if `species.growth_stages` is empty.
#[must_use]
pub fn generate_tree_skeleton(
    species: &VegetationSpeciesDef,
    seed: u64,
    anchor: WorldPos,
) -> TreeSkeleton {
    let mut age_rng = DeterministicRng::from_anchor(
        seed,
        anchor,
        &species.name,
        SALT_CANOPY_RNG ^ SALT_LSYSTEM_RNG,
    );
    let stage = growth_stage(species, age_rng.next_u64());
    let mut rng = DeterministicRng::from_anchor(seed, anchor, &species.name, SALT_LSYSTEM_RNG);

    let leaf_radius = f32::from(species.canopy_algorithm.leaf_radius);
    let has_canopy =
        species.canopy_algorithm.leaf_radius > 0 && species.canopy_algorithm.attraction_points > 0;
    let max_skeleton_reach = (MAX_TREE_EXTENT_M - leaf_radius - 1.5).max(4.0);

    let iterations = species.lsystem.iterations.min(stage.lsystem_iterations);
    let expanded = expand_lsystem(species, iterations);

    // Compute the longest continuous 'F' chain so step lengths scale cleanly to
    // the species' mature height while guaranteeing all voxels stay strictly
    // inside `MAX_TREE_EXTENT_M` (preventing cross-chunk horizon clipping).
    #[expect(
        clippy::cast_precision_loss,
        reason = "forward chain length <= MAX_LSYSTEM_LEN (1024), exact in f32"
    )]
    let max_f_chain = max_lsystem_forward_chain(&expanded).max(1) as f32;
    // Individual variation stays within the species growth envelope.
    let target_trunk_h = (f32::from(stage.trunk_height) * age_rng.next_signed().mul_add(0.12, 1.0))
        .clamp(2.0, max_skeleton_reach);
    // The bare bole and leader share the stage height. Short segments still
    // contribute to a long chain and must not each round up to a whole voxel.
    let base_trunk_h = (target_trunk_h * 0.40).max(1.0);
    let step_len = ((target_trunk_h - base_trunk_h) / max_f_chain)
        .min(f32::from(species.lsystem.segment_length));
    // A sapling supports less foliage than an adult. Limit its stem to
    // the current crown radius in the same units as the grammar's trunk
    // parameter before converting to the radius of the voxel cylinder.
    let mut thickness = species.lsystem.trunk_radius;
    if has_canopy {
        thickness = thickness.min(stage.canopy_radius);
    }
    let base_radius = (f32::from(thickness) * 0.45).clamp(0.45, 1.35);

    let mut segments = Vec::new();
    let trunk_top = [0.0_f32, base_trunk_h, 0.0_f32];
    segments.push(BranchSegment {
        start: [0.0, 0.0, 0.0],
        end: trunk_top,
        radius_m: base_radius,
    });

    let tips = interpret_lsystem_turtle(
        &expanded,
        trunk_top,
        step_len,
        base_radius,
        species.lsystem.branch_angle,
        species.lsystem.randomness,
        max_skeleton_reach,
        f32::from(stage.canopy_radius),
        &mut rng,
        &mut segments,
    );

    // Stage 3: Runions space colonization refines canopy branch tips toward
    // attraction points inside the crown envelope.
    let leaves = if has_canopy {
        let mut canopy_rng =
            DeterministicRng::from_anchor(seed, anchor, &species.name, SALT_CANOPY_RNG);
        let mut colonized_tips = run_space_colonization(
            species,
            stage,
            &mut segments,
            &tips,
            base_trunk_h,
            max_skeleton_reach,
            &mut canopy_rng,
        );

        let conifer = has_whorls(species);
        if conifer {
            taper_whorls(
                &mut segments,
                &mut colonized_tips,
                base_trunk_h,
                f32::from(stage.canopy_radius),
            );
        }

        // The radius in the registry describes a terminal mass, not the
        // entire crown. Leave light wells between neighbouring branches.
        // A whorl spreads out to its full needle radius. Broad leaves
        // occupy the terminal two thirds of the growth envelope.
        let shoot_radius = if conifer {
            leaf_radius
        } else {
            leaf_radius * 0.65
        };
        let effective_leaf_r = shoot_radius.min(f32::from(stage.canopy_radius)).max(1.0);
        terminal_foliage(colonized_tips, effective_leaf_r, conifer, &mut canopy_rng)
    } else {
        Vec::new()
    };

    let mut bounding_radius_m = 0.0_f32;
    for seg in &segments {
        bounding_radius_m = bounding_radius_m
            .max(vec3_len(seg.start) + seg.radius_m)
            .max(vec3_len(seg.end) + seg.radius_m);
    }
    for leaf in &leaves {
        bounding_radius_m = bounding_radius_m.max(vec3_len(leaf.center) + leaf.radius_m);
    }
    bounding_radius_m = bounding_radius_m.min(MAX_TREE_EXTENT_M);

    TreeSkeleton {
        segments,
        leaves,
        bounding_radius_m,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal L-system turtle pass carries precomputed skeleton bounds"
)]
fn interpret_lsystem_turtle(
    expanded: &str,
    trunk_top: [f32; 3],
    step_len: f32,
    base_radius: f32,
    base_angle: f32,
    randomness: f32,
    max_skeleton_reach: f32,
    canopy_radius: f32,
    rng: &mut DeterministicRng,
    segments: &mut Vec<BranchSegment>,
) -> Vec<[f32; 3]> {
    let mut tips = Vec::new();
    let init_yaw = rng.next_f32() * TAU;
    let mut turtle = TurtleState {
        pos: trunk_top,
        heading: [0.0, 1.0, 0.0],
        right: [init_yaw.cos(), 0.0, init_yaw.sin()],
        forward: [-init_yaw.sin(), 0.0, init_yaw.cos()],
        depth: 0,
        moved: false,
    };
    let mut stack: Vec<TurtleState> = Vec::new();

    for symbol in expanded.chars() {
        match symbol {
            // Stilt roots fan around the bare bole and enter the ground
            // one voxel below the anchor instead of becoming leafy tips.
            'R' => {
                let spread = canopy_radius.min(trunk_top[1]) * rng.next_f32().mul_add(0.25, 0.75);
                let foot = [turtle.right[0] * spread, -1.0, turtle.right[2] * spread];
                let knee = [foot[0] * 0.8, trunk_top[1] * 0.45, foot[2] * 0.8];
                for (start, end) in [(trunk_top, knee), (knee, foot)] {
                    segments.push(BranchSegment {
                        start,
                        end,
                        radius_m: base_radius * 0.8,
                    });
                }
                rotate_turtle_roll(&mut turtle, GOLDEN_ANGLE_RAD);
            }
            'F' => {
                let jitter = (rng.next_signed() * randomness).mul_add(0.25, 1.0);
                let len = step_len * jitter;
                let mut next_pos = [
                    turtle.heading[0].mul_add(len, turtle.pos[0]),
                    turtle.heading[1].mul_add(len, turtle.pos[1]).max(1.0),
                    turtle.heading[2].mul_add(len, turtle.pos[2]),
                ];
                let spread = next_pos[0].hypot(next_pos[2]);
                if canopy_radius > 0.0 && spread > canopy_radius {
                    next_pos[0] *= canopy_radius / spread;
                    next_pos[2] *= canopy_radius / spread;
                }
                let reach = vec3_len(next_pos);
                if reach > max_skeleton_reach {
                    let s = max_skeleton_reach / reach;
                    next_pos = [next_pos[0] * s, next_pos[1] * s, next_pos[2] * s];
                }
                let radius = (base_radius * 0.76_f32.powi(i32::from(turtle.depth))).max(0.45);
                segments.push(BranchSegment {
                    start: turtle.pos,
                    end: next_pos,
                    radius_m: radius,
                });
                turtle.pos = next_pos;
                turtle.moved = true;
            }
            '+' => {
                let angle = base_angle * (rng.next_signed() * randomness).mul_add(0.3, 1.0);
                rotate_turtle_pitch(&mut turtle, angle);
                rotate_turtle_roll(&mut turtle, GOLDEN_ANGLE_RAD);
            }
            '-' => {
                let angle = base_angle * (rng.next_signed() * randomness).mul_add(0.3, 1.0);
                rotate_turtle_pitch(&mut turtle, -angle);
                rotate_turtle_roll(&mut turtle, -GOLDEN_ANGLE_RAD);
            }
            '&' => {
                let angle = base_angle * (rng.next_signed() * randomness).mul_add(0.3, 1.0);
                rotate_turtle_yaw(&mut turtle, angle);
            }
            '^' => {
                let angle = base_angle * (rng.next_signed() * randomness).mul_add(0.3, 1.0);
                rotate_turtle_yaw(&mut turtle, -angle);
            }
            '\\' => rotate_turtle_roll(&mut turtle, base_angle),
            '/' => rotate_turtle_roll(&mut turtle, -base_angle),
            '[' => {
                stack.push(turtle);
                turtle.depth = turtle.depth.saturating_add(1);
                turtle.moved = false;
                // Spread side branches evenly in 3D azimuth.
                rotate_turtle_roll(&mut turtle, GOLDEN_ANGLE_RAD);
            }
            ']' => {
                if turtle.moved {
                    tips.push(turtle.pos);
                }
                if let Some(saved) = stack.pop() {
                    turtle = saved;
                }
            }
            _ => {}
        }
    }
    if turtle.moved || tips.is_empty() {
        tips.push(turtle.pos);
    }
    tips
}

fn has_whorls(species: &VegetationSpeciesDef) -> bool {
    species.name == "frost_pine"
}

fn run_space_colonization(
    species: &VegetationSpeciesDef,
    stage: &TreeGrowthStage,
    segments: &mut Vec<BranchSegment>,
    initial_tips: &[[f32; 3]],
    base_trunk_h: f32,
    max_skeleton_reach: f32,
    rng: &mut DeterministicRng,
) -> Vec<[f32; 3]> {
    let algo = &species.canopy_algorithm;
    let influence_r = algo.influence_radius;
    let influence_sq = influence_r * influence_r;
    let kill_r = algo.kill_distance;
    let kill_sq = kill_r * kill_r;
    let step_m = kill_r.clamp(0.75, 2.25);

    let mut attractors = sample_crown_attractors(
        species,
        f32::from(stage.canopy_radius.max(1)),
        initial_tips,
        base_trunk_h,
        max_skeleton_reach,
        rng,
    );

    let mut nodes: Vec<[f32; 3]> = initial_tips.to_vec();
    let mut has_children = vec![false; nodes.len()];
    if !has_whorls(species) {
        // Axillary buds on the leader can reach the lower crown without
        // bending the highest branches back down the trunk. These are
        // existing joints, so only new shoots can become terminal foliage.
        for branch in &*segments {
            let [x, height, z] = branch.end;
            if x == 0.0
                && z == 0.0
                && height > base_trunk_h
                && nodes
                    .iter()
                    .all(|&bud| vec3_dist_sq(bud, branch.end) >= kill_sq)
            {
                nodes.push(branch.end);
                has_children.push(true);
            }
        }
    }

    for _ in 0..MAX_COLONIZATION_ITERS {
        if attractors.is_empty() || nodes.len() >= MAX_COLONIZATION_NODES {
            break;
        }
        let added = step_space_colonization(
            &mut attractors,
            &mut nodes,
            &mut has_children,
            segments,
            influence_sq,
            kill_sq,
            step_m,
            max_skeleton_reach,
        );
        if added == 0 {
            break;
        }
    }

    // Return terminal nodes (and outer colonized branch tips) as leaf centers.
    let mut result: Vec<[f32; 3]> = nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, &pos)| (!has_children[idx]).then_some(pos))
        .collect();
    if result.is_empty() {
        result.extend_from_slice(initial_tips);
    }
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal space-colonization step mutates shared branch state"
)]
fn step_space_colonization(
    attractors: &mut Vec<[f32; 3]>,
    nodes: &mut Vec<[f32; 3]>,
    has_children: &mut Vec<bool>,
    segments: &mut Vec<BranchSegment>,
    influence_sq: f32,
    kill_sq: f32,
    step_m: f32,
    max_skeleton_reach: f32,
) -> usize {
    let mut acc_dir = vec![[0.0_f32; 3]; nodes.len()];
    let mut acc_count = vec![0u32; nodes.len()];
    let mut alive = vec![true; attractors.len()];

    for (a_idx, &attr) in attractors.iter().enumerate() {
        let mut nearest_idx = None;
        let mut nearest_d2 = influence_sq;
        for (n_idx, &node) in nodes.iter().enumerate() {
            let d2 = vec3_dist_sq(attr, node);
            if d2 < kill_sq {
                alive[a_idx] = false;
                nearest_idx = None;
                break;
            }
            if d2 < nearest_d2 {
                nearest_d2 = d2;
                nearest_idx = Some(n_idx);
            }
        }
        if let Some(n_idx) = nearest_idx {
            let node = nodes[n_idx];
            let d = nearest_d2.sqrt().max(1e-5);
            acc_dir[n_idx][0] += (attr[0] - node[0]) / d;
            acc_dir[n_idx][1] += (attr[1] - node[1]) / d;
            acc_dir[n_idx][2] += (attr[2] - node[2]) / d;
            acc_count[n_idx] += 1;
        }
    }

    let mut added = 0usize;
    let current_len = nodes.len();
    for n_idx in 0..current_len {
        if acc_count[n_idx] == 0 || nodes.len() >= MAX_COLONIZATION_NODES {
            continue;
        }
        let dir = vec3_normalize(acc_dir[n_idx]);
        let parent = nodes[n_idx];
        let mut child = [
            dir[0].mul_add(step_m, parent[0]),
            dir[1].mul_add(step_m, parent[1]).max(1.0),
            dir[2].mul_add(step_m, parent[2]),
        ];
        let reach = vec3_len(child);
        if reach > max_skeleton_reach {
            let s = max_skeleton_reach / reach;
            child = [child[0] * s, child[1] * s, child[2] * s];
        }
        // Avoid stalling if a duplicate point already exists nearby.
        if nodes
            .iter()
            .any(|&existing| vec3_dist_sq(existing, child) < 0.25)
        {
            continue;
        }
        has_children[n_idx] = true;
        segments.push(BranchSegment {
            start: parent,
            end: child,
            radius_m: 0.45,
        });
        nodes.push(child);
        has_children.push(false);
        added += 1;
    }

    let mut write = 0usize;
    for read in 0..attractors.len() {
        if alive[read] {
            attractors[write] = attractors[read];
            write += 1;
        }
    }
    attractors.truncate(write);
    added
}

fn sample_crown_attractors(
    species: &VegetationSpeciesDef,
    canopy_radius: f32,
    initial_tips: &[[f32; 3]],
    base_trunk_h: f32,
    max_skeleton_reach: f32,
    rng: &mut DeterministicRng,
) -> Vec<[f32; 3]> {
    let top = initial_tips
        .iter()
        .map(|tip| tip[1])
        .fold(base_trunk_h, f32::max);
    let depth = (top - base_trunk_h).max(1.0);
    let whorls = has_whorls(species);
    let attractor_count =
        usize::from(species.canopy_algorithm.attraction_points).min(MAX_COLONIZATION_ATTRACTORS);
    let mut attractors: Vec<[f32; 3]> = Vec::with_capacity(attractor_count);
    for i in 0..attractor_count {
        let azimuth = rng.next_f32() * TAU;
        let z = rng.next_signed();
        // Uniform volume in a unit sphere, then scale to the crown envelope.
        let radial = rng.next_f32().cbrt();
        let horizontal = radial * z.mul_add(-z, 1.0).max(0.0).sqrt();
        let (center, width, half_height) = if whorls {
            // Older pine whorls reach farther than the leading shoot.
            let tip = initial_tips[i % initial_tips.len()];
            let headroom = top - tip[1];
            let spread = tip[0].hypot(tip[2]);
            (
                tip,
                (canopy_radius - spread).max(0.0).min(headroom),
                depth.min(canopy_radius).min(headroom * 0.5),
            )
        } else {
            // Broadleaf shoots compete for the same light. Stage height
            // and spread yield a tall birch or a wider oak and mangrove.
            (
                [0.0, depth.mul_add(-0.5, top), 0.0],
                canopy_radius,
                depth * 0.5,
            )
        };
        let mut p = [
            (horizontal * azimuth.cos()).mul_add(width, center[0]),
            (radial * z)
                .mul_add(half_height, center[1])
                .clamp(base_trunk_h, top + 1.0),
            (horizontal * azimuth.sin()).mul_add(width, center[2]),
        ];
        let len = vec3_len(p);
        if len > max_skeleton_reach {
            let s = max_skeleton_reach / len;
            p = [p[0] * s, p[1] * s, p[2] * s];
        }
        attractors.push(p);
    }
    attractors
}

/// Fast AABB overlap test between a tree's conservative spherical bound
/// (`anchor ± extent_m`) and a target chunk `coord`.
#[must_use]
pub fn tree_may_intersect_chunk(anchor: WorldPos, extent_m: f32, coord: ChunkCoord) -> bool {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "tree extent is bounded by MAX_TREE_EXTENT_M (28 m)"
    )]
    let r = extent_m.ceil() as i64;
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    anchor.x + r >= min_x
        && anchor.x - r <= max_x
        && anchor.y + r >= min_y
        && anchor.y - r <= max_y
        && anchor.z + r >= min_z
        && anchor.z - r <= max_z
}

#[inline]
fn local_pos_in_chunk(wx: i64, wy: i64, wz: i64, min_x: i64, min_y: i64, min_z: i64) -> LocalPos {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "coordinates are clamped within 0..CHUNK_SIZE"
    )]
    let (lx, ly, lz) = ((wx - min_x) as u8, (wy - min_y) as u8, (wz - min_z) as u8);
    debug_assert!(usize::from(lx) < CHUNK_SIZE);
    LocalPos::new(lx, ly, lz)
}

/// Rasterise a [`TreeSkeleton`] oriented along the local orthonormal tangent
/// frame `(u, r_hat, v)` around `anchor`, invoking `stamp(local, world, material, is_trunk)`
/// only for voxels that land inside `coord`.
pub fn rasterise_tree_in_chunk<F>(
    skeleton: &TreeSkeleton,
    anchor: WorldPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    trunk_material: MaterialId,
    leaf_material: MaterialId,
    coord: ChunkCoord,
    mut stamp: F,
) where
    F: FnMut(LocalPos, WorldPos, MaterialId, bool),
{
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;
    let bounds = [(min_x, max_x), (min_y, max_y), (min_z, max_z)];

    rasterise_tree(
        skeleton,
        anchor,
        frame,
        trunk_material,
        leaf_material,
        bounds,
        |p, material, trunk| {
            let local = local_pos_in_chunk(p.x, p.y, p.z, min_x, min_y, min_z);
            stamp(local, p, material, trunk);
        },
    );
}

// The terrain map projects the entire tree in one traversal. Voxel chunks
// use the same traversal clipped to their own world-space bounds.
pub(crate) fn rasterise_tree(
    skeleton: &TreeSkeleton,
    anchor: WorldPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    trunk_material: MaterialId,
    leaf_material: MaterialId,
    bounds: [(i64, i64); 3],
    mut stamp: impl FnMut(WorldPos, MaterialId, bool),
) {
    rasterise_branch_segments(
        &skeleton.segments,
        anchor,
        frame,
        trunk_material,
        bounds,
        &mut stamp,
    );
    if leaf_material != 0 {
        rasterise_leaf_clusters(
            &skeleton.leaves,
            anchor,
            frame,
            leaf_material,
            bounds,
            &mut stamp,
        );
    }
}

// Walk the nearest voxel centres along a branch, crossing one face at a
// time. Traverse in a canonical direction so that a corner tie resolves
// identically from either end and in every chunk intersecting the branch.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "voxel centres in i32-addressed chunks are exact integers in f64"
)]
fn branch_spine(a: [f64; 3], b: [f64; 3], mut visit: impl FnMut([i64; 3])) {
    let (start, end) = if a <= b { (a, b) } else { (b, a) };
    let nearest = |p: f64| (p + 0.5).floor() as i64;
    let mut cell = start.map(nearest);
    let last = end.map(nearest);
    visit(cell);
    while cell != last {
        let mut crossing = f64::INFINITY;
        let mut axis = 0;
        for i in 0..3 {
            if cell[i] == last[i] {
                continue;
            }
            let boundary = cell[i] as f64 + if last[i] > cell[i] { 0.5 } else { -0.5 };
            let t = (boundary - start[i]) / (end[i] - start[i]);
            if t < crossing {
                crossing = t;
                axis = i;
            }
        }
        cell[axis] += (last[axis] - cell[axis]).signum();
        visit(cell);
    }
}

fn rasterise_branch_segments<F>(
    segments: &[BranchSegment],
    anchor: WorldPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    trunk_material: MaterialId,
    [(min_x, max_x), (min_y, max_y), (min_z, max_z)]: [(i64, i64); 3],
    stamp: &mut F,
) where
    F: FnMut(WorldPos, MaterialId, bool),
{
    for seg in segments {
        let p0 = local_to_world_f64(anchor, frame, seg.start);
        let p1 = local_to_world_f64(anchor, frame, seg.end);
        let r = f64::from(seg.radius_m);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "world tree coordinates fit in i64"
        )]
        let (bx0, bx1, by0, by1, bz0, bz1) = (
            (p0[0].min(p1[0]) - r).floor() as i64,
            (p0[0].max(p1[0]) + r).ceil() as i64,
            (p0[1].min(p1[1]) - r).floor() as i64,
            (p0[1].max(p1[1]) + r).ceil() as i64,
            (p0[2].min(p1[2]) - r).floor() as i64,
            (p0[2].max(p1[2]) + r).ceil() as i64,
        );

        let cx0 = bx0.max(min_x);
        let cx1 = bx1.min(max_x);
        let cy0 = by0.max(min_y);
        let cy1 = by1.min(max_y);
        let cz0 = bz0.max(min_z);
        let cz1 = bz1.min(max_z);
        if cx0 > cx1 || cy0 > cy1 || cz0 > cz1 {
            continue;
        }

        let mut wood = |[x, y, z]: [i64; 3]| {
            stamp(WorldPos { x, y, z }, trunk_material, true);
        };
        let r_sq = r * r;
        // An inscribed half-metre sphere cannot reach outside its cell.
        // Above half the space diagonal, the cylinder already contains
        // every centre on the spine. Between them take the union once.
        let inside = |cell: [i64; 3]| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "voxel centres in i32-addressed chunks are exact integers in f64"
            )]
            let pt = cell.map(|v| v as f64);
            point_to_segment_dist_sq(pt, p0, p1) <= r_sq
        };
        if r_sq < 0.75 {
            branch_spine(p0, p1, |cell @ [x, y, z]| {
                if (cx0..=cx1).contains(&x)
                    && (cy0..=cy1).contains(&y)
                    && (cz0..=cz1).contains(&z)
                    && (r < 0.5 || !inside(cell))
                {
                    wood(cell);
                }
            });
        }
        if r >= 0.5 {
            for z in cz0..=cz1 {
                for y in cy0..=cy1 {
                    for x in cx0..=cx1 {
                        if inside([x, y, z]) {
                            wood([x, y, z]);
                        }
                    }
                }
            }
        }
    }
}

fn rasterise_leaf_clusters<F>(
    leaves: &[LeafCluster],
    anchor: WorldPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    leaf_material: MaterialId,
    [(min_x, max_x), (min_y, max_y), (min_z, max_z)]: [(i64, i64); 3],
    stamp: &mut F,
) where
    F: FnMut(WorldPos, MaterialId, bool),
{
    for leaf in leaves {
        let c = local_to_world_f64(anchor, frame, leaf.center);
        let r = f64::from(leaf.radius_m);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "world tree coordinates fit in i64"
        )]
        let (cx0, cx1, cy0, cy1, cz0, cz1) = (
            ((c[0] - r).floor() as i64).max(min_x),
            ((c[0] + r).ceil() as i64).min(max_x),
            ((c[1] - r).floor() as i64).max(min_y),
            ((c[1] + r).ceil() as i64).min(max_y),
            ((c[2] - r).floor() as i64).max(min_z),
            ((c[2] + r).ceil() as i64).min(max_z),
        );
        if cx0 > cx1 || cy0 > cy1 || cz0 > cz1 {
            continue;
        }
        let r_sq = r * r;
        for wz in cz0..=cz1 {
            for wy in cy0..=cy1 {
                for wx in cx0..=cx1 {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "voxel coordinates near planet surface fit in f64 52-bit mantissa"
                    )]
                    let (dx, dy, dz) = (wx as f64 - c[0], wy as f64 - c[1], wz as f64 - c[2]);
                    if dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= r_sq {
                        stamp(
                            WorldPos {
                                x: wx,
                                y: wy,
                                z: wz,
                            },
                            leaf_material,
                            false,
                        );
                    }
                }
            }
        }
    }
}

fn local_to_world_f64(
    anchor: WorldPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    local: [f32; 3],
) -> [f64; 3] {
    let (u, up, v) = frame;
    let lx = f64::from(local[0]);
    let ly = f64::from(local[1]);
    let lz = f64::from(local[2]);
    #[expect(
        clippy::cast_precision_loss,
        reason = "tree anchor coordinates fit in f64 52-bit mantissa"
    )]
    let (ax, ay, az) = (anchor.x as f64, anchor.y as f64, anchor.z as f64);
    [
        v[0].mul_add(lz, up[0].mul_add(ly, u[0].mul_add(lx, ax))),
        v[1].mul_add(lz, up[1].mul_add(ly, u[1].mul_add(lx, ay))),
        v[2].mul_add(lz, up[2].mul_add(ly, u[2].mul_add(lx, az))),
    ]
}

fn point_to_segment_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab_len_sq = ab[0].mul_add(ab[0], ab[1].mul_add(ab[1], ab[2] * ab[2]));
    let t = if ab_len_sq > 1e-9 {
        (ap[0].mul_add(ab[0], ap[1].mul_add(ab[1], ap[2] * ab[2])) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - ab[0].mul_add(t, a[0]);
    let dy = p[1] - ab[1].mul_add(t, a[1]);
    let dz = p[2] - ab[2].mul_add(t, a[2]);
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

fn max_lsystem_forward_chain(expanded: &str) -> u32 {
    let mut stack = Vec::new();
    let mut current = 0u32;
    let mut best = 0u32;
    for ch in expanded.chars() {
        match ch {
            'F' => {
                current += 1;
                best = best.max(current);
            }
            '[' => stack.push(current),
            ']' => current = stack.pop().unwrap_or(0),
            _ => {}
        }
    }
    best
}

fn rotate_turtle_pitch(turtle: &mut TurtleState, angle: f32) {
    let (s, c) = angle.sin_cos();
    let h = turtle.heading;
    let r = turtle.right;
    turtle.heading = vec3_normalize([
        h[0].mul_add(c, r[0] * s),
        h[1].mul_add(c, r[1] * s),
        h[2].mul_add(c, r[2] * s),
    ]);
    turtle.right = vec3_normalize([
        r[0].mul_add(c, -(h[0] * s)),
        r[1].mul_add(c, -(h[1] * s)),
        r[2].mul_add(c, -(h[2] * s)),
    ]);
}

fn rotate_turtle_yaw(turtle: &mut TurtleState, angle: f32) {
    let (s, c) = angle.sin_cos();
    let h = turtle.heading;
    let f = turtle.forward;
    turtle.heading = vec3_normalize([
        h[0].mul_add(c, f[0] * s),
        h[1].mul_add(c, f[1] * s),
        h[2].mul_add(c, f[2] * s),
    ]);
    turtle.forward = vec3_normalize([
        f[0].mul_add(c, -(h[0] * s)),
        f[1].mul_add(c, -(h[1] * s)),
        f[2].mul_add(c, -(h[2] * s)),
    ]);
}

fn rotate_turtle_roll(turtle: &mut TurtleState, angle: f32) {
    let (s, c) = angle.sin_cos();
    let r = turtle.right;
    let f = turtle.forward;
    turtle.right = vec3_normalize([
        r[0].mul_add(c, f[0] * s),
        r[1].mul_add(c, f[1] * s),
        r[2].mul_add(c, f[2] * s),
    ]);
    turtle.forward = vec3_normalize([
        f[0].mul_add(c, -(r[0] * s)),
        f[1].mul_add(c, -(r[1] * s)),
        f[2].mul_add(c, -(r[2] * s)),
    ]);
}

#[inline]
fn vec3_len(v: [f32; 3]) -> f32 {
    v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2])).sqrt()
}

#[inline]
fn vec3_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

#[inline]
fn vec3_normalize(v: [f32; 3]) -> [f32; 3] {
    let len = vec3_len(v);
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::coord::WorldPos;
    use cosmos_core::material::MaterialRegistry;

    use super::{
        MAX_TREE_EXTENT_M, VegetationLoadError, VegetationRegistry, generate_tree_skeleton,
    };

    fn biomes() -> BiomeRegistry {
        BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes.toml")
    }

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml")
    }

    #[test]
    fn vegetation_asset_loads_and_cross_references_validate() {
        let biomes = biomes();
        let materials = materials();
        let registry = VegetationRegistry::from_toml_str_validated(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/vegetation.toml"
            )),
            &biomes,
            &materials,
        )
        .expect("validate vegetation.toml against biomes.toml and materials.toml");
        assert!(registry.len() >= 5);
        assert!(registry.get_by_name("oak").is_some());
        assert!(registry.get_by_name("frost_pine").is_some());
    }

    #[test]
    fn validation_rejects_nonexistent_biome_reference_fail_fast() {
        let biomes = biomes();
        let materials = materials();
        let broken = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        ))
        .replace(
            r#"biomes = ["boreal_forest", "snow_forest", "taiga"]"#,
            r#"biomes = ["frozen_forest"]"#,
        );
        let err = VegetationRegistry::from_toml_str_validated(&broken, &biomes, &materials)
            .expect_err("nonexistent frozen_forest must fail fast");
        assert!(
            matches!(
                err,
                VegetationLoadError::UnknownBiome { ref species, ref biome }
                if species == "frost_pine" && biome == "frozen_forest"
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn validation_rejects_unknown_material_and_invalid_si_angle_fail_fast() {
        let biomes = biomes();
        let materials = materials();

        let bad_mat = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        ))
        .replacen("trunk_material = 6", "trunk_material = 999", 1);
        let err = VegetationRegistry::from_toml_str_validated(&bad_mat, &biomes, &materials)
            .expect_err("unknown trunk_material must fail fast");
        assert!(matches!(
            err,
            VegetationLoadError::UnknownMaterial {
                field: "trunk_material",
                material: 999,
                ..
            }
        ));

        let degree_angle = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        ))
        .replacen("branch_angle = 0.41888", "branch_angle = 24.0", 1);
        let err = VegetationRegistry::from_toml_str_validated(&degree_angle, &biomes, &materials)
            .expect_err("non-SI degree branch_angle > pi must fail fast");
        assert!(matches!(
            err,
            VegetationLoadError::InvalidField {
                field: "lsystem.branch_angle",
                ..
            }
        ));

        let bad_kill = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        ))
        .replacen("kill_distance = 1.4", "kill_distance = 9.0", 1);
        let err = VegetationRegistry::from_toml_str_validated(&bad_kill, &biomes, &materials)
            .expect_err("kill_distance > influence_radius must fail fast");
        assert!(matches!(
            err,
            VegetationLoadError::InvalidField {
                field: "canopy_algorithm.kill_distance",
                ..
            }
        ));

        let mismatch = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        ))
        .replace(
            r#"biomes = ["savanna", "tropical_forest", "temperate_forest"]"#,
            r#"biomes = ["temperate_forest"]"#,
        );
        let err = VegetationRegistry::from_toml_str_validated(&mismatch, &biomes, &materials)
            .expect_err("asymmetric biome<->species reference must fail fast");
        assert!(matches!(
            err,
            VegetationLoadError::BiomeSpeciesMismatch { .. }
        ));
    }

    #[test]
    fn growth_forms_follow_maturity_and_species() {
        let registry =
            VegetationRegistry::from_toml_str(include_str!("../../assets/vegetation.toml"))
                .unwrap();
        let anchor = WorldPos {
            x: 11,
            y: 5000,
            z: -3,
        };
        let specimen = |name: &str, mature: bool| {
            let mut species = registry.get_by_name(name).unwrap().clone();
            let stage = if mature {
                species.growth_stages.last().unwrap()
            } else {
                &species.growth_stages[0]
            };
            species.growth_stages = vec![stage.clone()];
            generate_tree_skeleton(&species, 42, anchor)
        };
        for name in ["oak", "birch", "frost_pine", "mangrove", "cactus"] {
            let young = specimen(name, false);
            let adult = specimen(name, true);
            assert!(
                adult.bounding_radius_m > young.bounding_radius_m,
                "{name} did not grow"
            );
            for cluster in &adult.leaves {
                assert!(
                    super::vec3_len(cluster.center) + cluster.radius_m <= adult.bounding_radius_m
                );
            }
            let roots = adult.segments.iter().filter(|seg| seg.end[1] < 0.0).count();
            if name == "mangrove" {
                assert!(roots >= 3);
            } else {
                assert_eq!(roots, 0);
            }
        }
        let cactus = specimen("cactus", true);
        assert!(
            cactus
                .segments
                .iter()
                .all(|seg| seg.end[0].hypot(seg.end[2]) < f32::EPSILON)
        );
        let mut conifer = registry.get_by_name("frost_pine").unwrap().clone();
        conifer.growth_stages = vec![conifer.growth_stages.last().unwrap().clone()];
        for seed in 0..64 {
            let pine = generate_tree_skeleton(&conifer, seed, anchor);
            let top = pine
                .segments
                .iter()
                .map(|seg| seg.end[1])
                .fold(0.0, f32::max);
            // Every lateral shoot beyond the bole carries needles, even
            // when a newer shoot has grown past that joint.
            for branch in &pine.segments {
                let tip = branch.end;
                if tip[0].hypot(tip[2]) > f32::from(conifer.lsystem.trunk_radius) {
                    assert!(
                        pine.leaves.iter().any(|needles| {
                            super::vec3_dist_sq(tip, needles.center) <= needles.radius_m.powi(2)
                        }),
                        "bare outer shoot {tip:?} on pine {seed}"
                    );
                }
            }
            let spread = |upper| {
                pine.leaves
                    .iter()
                    .filter(|cluster| (cluster.center[1] > top * 0.8) == upper)
                    .map(|cluster| cluster.center[0].hypot(cluster.center[2]) + cluster.radius_m)
                    .fold(0.0, f32::max)
            };
            assert!(
                spread(true) > 0.0 && spread(true) < spread(false),
                "pine must taper to a leader: {} / {}",
                spread(true),
                spread(false)
            );
        }
    }

    #[test]
    fn diagonal_spine_crosses_each_face_once_in_both_directions() {
        let trace = |a, b| {
            let mut path = Vec::new();
            super::branch_spine(a, b, |cell| path.push(cell));
            path
        };
        let a = [-3.0, 33.0, -35.0];
        let b = [3.0, 27.0, -29.0];
        let line = trace(a, b);
        assert_eq!(line, trace(b, a));
        assert_eq!(line.len(), 1 + 6 * 3);
        for pair in line.windows(2) {
            assert_eq!(
                (0..3).map(|i| pair[0][i].abs_diff(pair[1][i])).sum::<u64>(),
                1
            );
        }
    }

    const TREE_CORNER: WorldPos = WorldPos {
        x: 0,
        y: 32,
        z: -32,
    };
    type Cells = super::FxHashSet<[i64; 3]>;

    fn inclined_frame() -> ([f64; 3], [f64; 3], [f64; 3]) {
        use std::f64::consts::FRAC_1_SQRT_2;
        let u = FRAC_1_SQRT_2;
        let v = 1.0 / 6.0_f64.sqrt();
        ([u, -u, 0.0], [1.0 / 3.0_f64.sqrt(); 3], [-v, -v, 2.0 * v])
    }

    // A tree straddling the common corner of eight chunks. Wood takes
    // precedence over foliage, as it does during terrain generation.
    fn tree_cells(
        tree: &super::TreeSkeleton,
        species: &super::VegetationSpeciesDef,
        frame: ([f64; 3], [f64; 3], [f64; 3]),
    ) -> (Cells, Cells) {
        let mut wood = Cells::default();
        let mut leaves = Cells::default();
        for x in -1..=0 {
            for y in 0..=1 {
                for z in -2..=-1 {
                    let chunk = super::ChunkCoord { x, y, z };
                    super::rasterise_tree_in_chunk(
                        tree,
                        TREE_CORNER,
                        frame,
                        species.trunk_material,
                        species.leaf_material,
                        chunk,
                        |local, world, _, trunk| {
                            assert_eq!(chunk.to_world_pos(local), world);
                            let p = [world.x, world.y, world.z];
                            if trunk {
                                wood.insert(p);
                            } else if !wood.contains(&p) {
                                leaves.insert(p);
                            }
                        },
                    );
                }
            }
        }
        (wood, leaves)
    }

    #[test]
    fn living_crowns_survive_voxelisation_at_every_stage() {
        let registry =
            VegetationRegistry::from_toml_str(include_str!("../../assets/vegetation.toml"))
                .unwrap();
        let upright = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        for species in registry.iter().filter(|s| s.leaf_material != 0) {
            let mut specimen = species.clone();
            let mut mature_span = [0; 3];
            for stage in &species.growth_stages {
                specimen.growth_stages = vec![stage.clone()];
                for seed in 0..32 {
                    let tree = generate_tree_skeleton(&specimen, seed, TREE_CORNER);
                    for frame in [upright, inclined_frame()] {
                        let (_, leaves) = tree_cells(&tree, species, frame);
                        assert!(
                            leaves.len() > 1,
                            "{} seed {seed} has only {leaves:?}",
                            species.name
                        );
                        if Some(stage) == species.growth_stages.last() && frame == upright {
                            for (axis, span) in mature_span.iter_mut().enumerate() {
                                let coords = leaves.iter().map(|p| p[axis]);
                                *span += coords.clone().max().unwrap() - coords.min().unwrap() + 1;
                            }
                        }
                    }
                }
            }
            // Compare populations rather than demanding identical proportions
            // on each seed. The pine's taper is measured separately.
            let [width, height, depth] = mature_span;
            match species.name.as_str() {
                "oak" | "mangrove" => assert!(width.min(depth) > height, "{mature_span:?}"),
                "birch" => assert!(height > width.max(depth), "{mature_span:?}"),
                _ => {}
            }
        }
    }

    fn assert_connected(mut cells: Cells) {
        let root = [TREE_CORNER.x, TREE_CORNER.y, TREE_CORNER.z];
        assert!(cells.remove(&root));
        let mut stack = vec![root];
        while let Some(point) = stack.pop() {
            for axis in 0..3 {
                for step in [-1, 1] {
                    let mut next = point;
                    next[axis] += step;
                    if cells.remove(&next) {
                        stack.push(next);
                    }
                }
            }
        }
        assert!(cells.is_empty(), "detached cells: {cells:?}");
    }

    #[test]
    fn full_trees_stay_face_connected_across_eight_chunks() {
        let registry =
            VegetationRegistry::from_toml_str(include_str!("../../assets/vegetation.toml"))
                .unwrap();
        for species in registry.iter() {
            for seed in 0..8 {
                let skeleton = generate_tree_skeleton(species, seed, TREE_CORNER);
                let (wood, leaves) = tree_cells(&skeleton, species, inclined_frame());
                assert_connected(wood.clone());
                assert_connected(wood.into_iter().chain(leaves).collect());
            }
        }
    }

    #[test]
    fn space_colonization_parameters_shape_canopy_and_cactus_has_no_leaves() {
        let registry = VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("parse vegetation.toml");
        let anchor = WorldPos {
            x: 120,
            y: 5000,
            z: -84,
        };

        let oak = registry.get_by_name("oak").expect("oak");
        let skel_a = generate_tree_skeleton(oak, 42, anchor);
        let skel_b = generate_tree_skeleton(oak, 42, anchor);
        assert_eq!(skel_a, skel_b, "skeleton generation must be deterministic");
        assert!(
            !skel_a.segments.is_empty(),
            "oak must generate trunk segments"
        );
        assert!(!skel_a.leaves.is_empty(), "oak must generate leaf clusters");
        assert!(
            skel_a.bounding_radius_m <= MAX_TREE_EXTENT_M + 1e-3,
            "tree extent {} exceeded MAX_TREE_EXTENT_M {}",
            skel_a.bounding_radius_m,
            MAX_TREE_EXTENT_M
        );

        // Increasing attraction_points and influence_radius alters the colonized canopy.
        let mut dense_oak = oak.clone();
        dense_oak.canopy_algorithm.attraction_points = 180;
        dense_oak.canopy_algorithm.influence_radius = 9.0;
        dense_oak.canopy_algorithm.kill_distance = 1.0;
        let skel_dense = generate_tree_skeleton(&dense_oak, 42, anchor);
        assert_ne!(
            skel_a.leaves, skel_dense.leaves,
            "space-colonization parameters must directly govern canopy geometry"
        );

        let cactus = registry.get_by_name("cactus").expect("cactus");
        let skel_cactus = generate_tree_skeleton(cactus, 42, anchor);
        assert!(
            !skel_cactus.segments.is_empty(),
            "cactus must generate stem segments"
        );
        assert!(
            skel_cactus.leaves.is_empty(),
            "columnar cactus with leaf_radius = 0 must generate zero leaf clusters"
        );
    }
}
