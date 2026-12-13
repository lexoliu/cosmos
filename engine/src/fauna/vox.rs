//! Binary `MagicaVoxel` `.vox` parser/serializer and deterministic procedural creature
//! template builder (`specs/04b-vegetation-fauna-and-player-body.md`).
//!
//! Supports the `MagicaVoxel` `.vox` specification chunks:
//! - Header: `VOX ` magic + little-endian version (`150`)
//! - `MAIN` container chunk
//! - `PACK` optional model count chunk
//! - `SIZE` model dimensions (`x`, `y`, `z`)
//! - `XYZI` sparse voxel list (`x`, `y`, `z`, `color_index`)
//! - `RGBA` 256-entry colour palette (falls back to the standard `MagicaVoxel` default palette)
//! - `nTRN`, `nGRP`, `nSHP` scene graph chunks with `DICT` attributes
//! - Forward-compatible skipping of unknown chunks (e.g. `MATL`, `LAYR`, `rOBJ`, `IMAP`)

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use cosmos_core::creature::{AabbRegion, BodyPartDef, BodyPlan, BodyVariation, PartFunction};
use rustc_hash::FxHashMap;
use thiserror::Error;

/// Four-byte ASCII magic header for `MagicaVoxel` `.vox` files.
pub const VOX_MAGIC: [u8; 4] = *b"VOX ";

/// Default `MagicaVoxel` `.vox` format version emitted by [`VoxFile::to_bytes`].
pub const VOX_DEFAULT_VERSION: u32 = 150;

/// Errors produced when parsing or validating a `MagicaVoxel` `.vox` binary stream.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VoxError {
    /// Input stream ended before a required field or chunk payload completed.
    #[error("unexpected end of .vox stream while reading {context}")]
    UnexpectedEof {
        /// Human-readable field or chunk being decoded.
        context: &'static str,
    },
    /// First four bytes were not `VOX `.
    #[error("invalid .vox magic header: {0:?}")]
    InvalidMagic([u8; 4]),
    /// Top-level container chunk was not `MAIN`.
    #[error("expected MAIN root chunk, found {0:?}")]
    MissingMainChunk([u8; 4]),
    /// Chunk declared more bytes than remained in its enclosing container.
    #[error("chunk {chunk_id:?} length overflow ({declared} bytes > {remaining} remaining)")]
    ChunkLengthOverflow {
        /// Chunk `FourCC` identifier.
        chunk_id: [u8; 4],
        /// Declared payload + children byte length.
        declared: usize,
        /// Remaining bytes available in the parent buffer.
        remaining: usize,
    },
    /// An `XYZI` chunk appeared without a preceding `SIZE` chunk.
    #[error("encountered XYZI chunk without a preceding SIZE chunk")]
    XyziWithoutSize,
    /// A `SIZE` chunk had a zero or non-u8-representable axis dimension.
    #[error("invalid model SIZE dimensions: {0:?}")]
    InvalidSize([u32; 3]),
    /// A voxel inside `XYZI` fell outside its model's `SIZE` bounds or used empty color index 0.
    #[error("voxel ({x}, {y}, {z}) with color {color_index} invalid for model size {size:?}")]
    VoxelOutOfBounds {
        /// Voxel X coordinate.
        x: u8,
        /// Voxel Y coordinate.
        y: u8,
        /// Voxel Z coordinate.
        z: u8,
        /// Palette index.
        color_index: u8,
        /// Enclosing model dimensions.
        size: [u32; 3],
    },
    /// A `DICT` key or value contained invalid UTF-8 bytes.
    #[error("invalid UTF-8 string in .vox DICT")]
    InvalidUtf8,
    /// `RGBA` chunk size was not the required 1024 bytes.
    #[error("invalid RGBA chunk size: expected 1024 bytes, got {0}")]
    InvalidPaletteSize(usize),
    /// Model had no voxel grids after parsing `MAIN`.
    #[error(".vox file contains no voxel models")]
    EmptyFile,
    /// Underlying filesystem error when loading from disk.
    #[error("failed to read .vox file: {0}")]
    Io(String),
}

/// RGBA colour entry (`0..=255` per channel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoxColor {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
    /// Alpha channel.
    pub a: u8,
}

impl VoxColor {
    /// Constructs a new RGBA colour.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Encodes as `[r, g, b, a]` bytes.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

/// Single voxel entry inside a [`VoxModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoxVoxel {
    /// Model-local X coordinate (`0..size[0]`).
    pub x: u8,
    /// Model-local Y coordinate (`0..size[1]`).
    pub y: u8,
    /// Model-local Z coordinate (`0..size[2]`).
    pub z: u8,
    /// 1-based `MagicaVoxel` palette index (`1..=255`).
    pub color_index: u8,
}

/// Single `SIZE` + `XYZI` voxel model inside a `.vox` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxModel {
    /// Model bounding box `[x, y, z]`.
    pub size: [u32; 3],
    /// Occupied voxels.
    pub voxels: Vec<VoxVoxel>,
}

/// Deterministic key-value dictionary used by `nTRN`, `nGRP`, and `nSHP` chunks.
pub type VoxDict = BTreeMap<String, String>;

/// Transform scene-graph node (`nTRN`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxTransformNode {
    /// Unique scene-graph node identifier.
    pub node_id: u32,
    /// Node attributes (`_name`, `_hidden`, etc.).
    pub attributes: VoxDict,
    /// Child node identifier (`nGRP` or `nSHP`).
    pub child_node_id: u32,
    /// Reserved field (spec requires `-1`).
    pub reserved_id: i32,
    /// Layer index.
    pub layer_id: i32,
    /// Per-frame transform dictionaries (`_t` translation, `_r` rotation).
    pub frames: Vec<VoxDict>,
}

/// Group scene-graph node (`nGRP`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxGroupNode {
    /// Unique scene-graph node identifier.
    pub node_id: u32,
    /// Node attributes.
    pub attributes: VoxDict,
    /// Ordered child node identifiers.
    pub child_node_ids: Vec<u32>,
}

/// Shape model reference entry inside an `nSHP` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxShapeModel {
    /// Index into [`VoxFile::models`].
    pub model_id: u32,
    /// Per-model attributes.
    pub attributes: VoxDict,
}

/// Shape scene-graph node (`nSHP`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxShapeNode {
    /// Unique scene-graph node identifier.
    pub node_id: u32,
    /// Node attributes.
    pub attributes: VoxDict,
    /// Models attached to this shape node.
    pub models: Vec<VoxShapeModel>,
}

/// Scene graph node enum covering `nTRN`, `nGRP`, and `nSHP`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoxSceneNode {
    /// Transform node (`nTRN`).
    Transform(VoxTransformNode),
    /// Group node (`nGRP`).
    Group(VoxGroupNode),
    /// Shape node (`nSHP`).
    Shape(VoxShapeNode),
}

/// Parsed `MagicaVoxel` `.vox` binary document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxFile {
    /// Format version (typically `150`).
    pub version: u32,
    /// Voxel models (`SIZE` + `XYZI` pairs).
    pub models: Vec<VoxModel>,
    /// 256-entry palette where palette index `i` (`1..=255`) maps to `palette[i - 1]`.
    pub palette: [VoxColor; 256],
    /// Parsed `nTRN`, `nGRP`, and `nSHP` scene graph nodes in file order.
    pub scene_nodes: Vec<VoxSceneNode>,
}

impl VoxFile {
    /// Parses a binary `.vox` file from a byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`VoxError`] if the header, chunk framing, model dimensions, voxel coordinates,
    /// palette, or scene-graph dictionaries are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VoxError> {
        let mut cursor = ByteCursor::new(bytes);
        let magic = cursor.read_fourcc("header magic")?;
        if magic != VOX_MAGIC {
            return Err(VoxError::InvalidMagic(magic));
        }
        let version = cursor.read_u32("version")?;

        let root_id = cursor.read_fourcc("MAIN chunk id")?;
        if root_id != *b"MAIN" {
            return Err(VoxError::MissingMainChunk(root_id));
        }
        let root_content_len = cursor.read_u32("MAIN content size")? as usize;
        let root_children_len = cursor.read_u32("MAIN children size")? as usize;
        let total_root = root_content_len.saturating_add(root_children_len);
        if total_root > cursor.remaining() {
            return Err(VoxError::ChunkLengthOverflow {
                chunk_id: root_id,
                declared: total_root,
                remaining: cursor.remaining(),
            });
        }
        cursor.skip(root_content_len, "MAIN content")?;
        let children_bytes = cursor.read_slice(root_children_len, "MAIN children")?;

        let mut child_cursor = ByteCursor::new(children_bytes);
        let mut models = Vec::new();
        let mut pending_size: Option<[u32; 3]> = None;
        let mut palette = default_vox_palette();
        let mut scene_nodes = Vec::new();

        while child_cursor.remaining() > 0 {
            let chunk_id = child_cursor.read_fourcc("chunk id")?;
            let content_len = child_cursor.read_u32("chunk content size")? as usize;
            let children_len = child_cursor.read_u32("chunk children size")? as usize;
            let total_len = content_len.saturating_add(children_len);
            if total_len > child_cursor.remaining() {
                return Err(VoxError::ChunkLengthOverflow {
                    chunk_id,
                    declared: total_len,
                    remaining: child_cursor.remaining(),
                });
            }
            let content = child_cursor.read_slice(content_len, "chunk content")?;
            child_cursor.skip(children_len, "nested chunk children")?;

            match &chunk_id {
                b"PACK" => {
                    let mut c = ByteCursor::new(content);
                    let _model_count = c.read_u32("PACK num_models")?;
                }
                b"SIZE" => {
                    pending_size = Some(parse_size_chunk(content)?);
                }
                b"XYZI" => {
                    let size = pending_size.take().ok_or(VoxError::XyziWithoutSize)?;
                    models.push(parse_xyzi_chunk(content, size)?);
                }
                b"RGBA" => {
                    parse_rgba_chunk(content, &mut palette)?;
                }
                b"nTRN" => scene_nodes.push(VoxSceneNode::Transform(parse_ntrn(content)?)),
                b"nGRP" => scene_nodes.push(VoxSceneNode::Group(parse_ngrp(content)?)),
                b"nSHP" => scene_nodes.push(VoxSceneNode::Shape(parse_nshp(content)?)),
                _ => {}
            }
        }

        if models.is_empty() {
            return Err(VoxError::EmptyFile);
        }

        Ok(Self {
            version,
            models,
            palette,
            scene_nodes,
        })
    }

    /// Loads and parses a `.vox` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`VoxError::Io`] on read failure or any [`VoxError`] from [`Self::from_bytes`].
    pub fn from_file(path: &Path) -> Result<Self, VoxError> {
        let mut file = std::fs::File::open(path).map_err(|err| VoxError::Io(err.to_string()))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|err| VoxError::Io(err.to_string()))?;
        Self::from_bytes(&bytes)
    }

    /// Serializes this [`VoxFile`] into a spec-compliant `MagicaVoxel` binary `.vox` byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut children = Vec::new();

        if self.models.len() > 1 {
            let mut pack = Vec::with_capacity(4);
            let count = u32::try_from(self.models.len()).unwrap_or(u32::MAX);
            pack.extend_from_slice(&count.to_le_bytes());
            write_chunk(&mut children, *b"PACK", &pack, &[]);
        }

        for model in &self.models {
            let mut size_buf = Vec::with_capacity(12);
            size_buf.extend_from_slice(&model.size[0].to_le_bytes());
            size_buf.extend_from_slice(&model.size[1].to_le_bytes());
            size_buf.extend_from_slice(&model.size[2].to_le_bytes());
            write_chunk(&mut children, *b"SIZE", &size_buf, &[]);

            let mut xyzi_buf = Vec::with_capacity(4 + model.voxels.len() * 4);
            let count = u32::try_from(model.voxels.len()).unwrap_or(u32::MAX);
            xyzi_buf.extend_from_slice(&count.to_le_bytes());
            for v in &model.voxels {
                xyzi_buf.push(v.x);
                xyzi_buf.push(v.y);
                xyzi_buf.push(v.z);
                xyzi_buf.push(v.color_index);
            }
            write_chunk(&mut children, *b"XYZI", &xyzi_buf, &[]);
        }

        for node in &self.scene_nodes {
            match node {
                VoxSceneNode::Transform(trn) => {
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&trn.node_id.to_le_bytes());
                    write_dict(&mut buf, &trn.attributes);
                    buf.extend_from_slice(&trn.child_node_id.to_le_bytes());
                    buf.extend_from_slice(&trn.reserved_id.to_le_bytes());
                    buf.extend_from_slice(&trn.layer_id.to_le_bytes());
                    let frame_count = u32::try_from(trn.frames.len()).unwrap_or(u32::MAX);
                    buf.extend_from_slice(&frame_count.to_le_bytes());
                    for frame in &trn.frames {
                        write_dict(&mut buf, frame);
                    }
                    write_chunk(&mut children, *b"nTRN", &buf, &[]);
                }
                VoxSceneNode::Group(grp) => {
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&grp.node_id.to_le_bytes());
                    write_dict(&mut buf, &grp.attributes);
                    let child_count = u32::try_from(grp.child_node_ids.len()).unwrap_or(u32::MAX);
                    buf.extend_from_slice(&child_count.to_le_bytes());
                    for &child_id in &grp.child_node_ids {
                        buf.extend_from_slice(&child_id.to_le_bytes());
                    }
                    write_chunk(&mut children, *b"nGRP", &buf, &[]);
                }
                VoxSceneNode::Shape(shp) => {
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&shp.node_id.to_le_bytes());
                    write_dict(&mut buf, &shp.attributes);
                    let model_count = u32::try_from(shp.models.len()).unwrap_or(u32::MAX);
                    buf.extend_from_slice(&model_count.to_le_bytes());
                    for entry in &shp.models {
                        buf.extend_from_slice(&entry.model_id.to_le_bytes());
                        write_dict(&mut buf, &entry.attributes);
                    }
                    write_chunk(&mut children, *b"nSHP", &buf, &[]);
                }
            }
        }

        let mut rgba_buf = Vec::with_capacity(1024);
        for color in &self.palette {
            rgba_buf.extend_from_slice(&color.to_bytes());
        }
        write_chunk(&mut children, *b"RGBA", &rgba_buf, &[]);

        let mut out = Vec::with_capacity(20 + children.len());
        out.extend_from_slice(&VOX_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        write_chunk(&mut out, *b"MAIN", &[], &children);
        out
    }

    /// Looks up the colour for a 1-based voxel palette index (`1..=255`).
    #[must_use]
    pub const fn color_for_index(&self, color_index: u8) -> Option<VoxColor> {
        if color_index == 0 {
            return None;
        }
        Some(self.palette[(color_index - 1) as usize])
    }
}

/// Returns a deterministic 256-entry default palette (creature flesh/fur/chitin/bone/scale/glow
/// entries in indices 1..=32 followed by a full RGB ramp).
#[must_use]
pub fn default_vox_palette() -> [VoxColor; 256] {
    let mut palette = [VoxColor::new(180, 180, 180, 255); 256];
    let preset = [
        VoxColor::new(124, 114, 102, 255), // 1: wolf fur / neutral hide
        VoxColor::new(92, 72, 54, 255),    // 2: dark hide / boar bristle
        VoxColor::new(212, 186, 138, 255), // 3: sand chitin / bone
        VoxColor::new(224, 236, 246, 255), // 4: arctic fur / ice scale
        VoxColor::new(214, 78, 42, 255),   // 5: magma / volcanic scale
        VoxColor::new(98, 224, 114, 255),  // 6: bioluminescent / radiation glow
        VoxColor::new(62, 132, 186, 255),  // 7: aquatic scale / fin
        VoxColor::new(184, 58, 58, 255),   // 8: flesh / jaws / claws
        VoxColor::new(236, 228, 212, 255), // 9: ivory / tusks / teeth
        VoxColor::new(42, 46, 52, 255),    // 10: dark chitin / eyes
        VoxColor::new(164, 118, 82, 255),  // 11: deer / terrestrial coat
        VoxColor::new(178, 124, 218, 255), // 12: orbital gas membrane
    ];
    for (i, &c) in preset.iter().enumerate() {
        palette[i] = c;
    }
    for (idx, slot) in palette.iter_mut().enumerate().skip(preset.len()) {
        let i = u8::try_from(idx).unwrap_or(255);
        let r = i.wrapping_mul(37).wrapping_add(40);
        let g = i.wrapping_mul(73).wrapping_add(60);
        let b = i.wrapping_mul(113).wrapping_add(80);
        *slot = VoxColor::new(r, g, b, 255);
    }
    palette
}

/// Planet-specific fauna archetype catalog covering all planet types in `specs/04b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaunaArchetype {
    /// Temperate pack hunter (`assets/creatures.toml`).
    Wolf,
    /// Temperate aggressive herbivore (`assets/creatures.toml`).
    Boar,
    /// Temperate passive herbivore.
    Deer,
    /// Temperate flying scout.
    Bird,
    /// Temperate swarming insects.
    Insect,
    /// Underground ambush predator.
    CaveSpider,
    /// Underground flying scout.
    Bat,
    /// Temperate aquatic creature.
    Fish,
    /// Temperate amphibious crustacean.
    Crab,
    /// Desert ambush burrower (`assets/creatures.toml`).
    SandWorm,
    /// Desert ambush predator.
    Scorpion,
    /// Desert flying scavenger.
    Vulture,
    /// Desert underground beetle.
    RockBeetle,
    /// Frozen territorial guardian (`assets/creatures.toml`).
    IceBear,
    /// Frozen ambush spider.
    FrostSpider,
    /// Frozen passive herbivore.
    Penguin,
    /// Frozen underground burrower.
    IceWorm,
    /// Frozen under-ice aquatic creature.
    AbyssalFish,
    /// Volcanic surface predator.
    FireSalamander,
    /// Volcanic armoured beetle.
    MagmaBeetle,
    /// Volcanic underground burrower.
    LavaWorm,
    /// Radiation surface mutant.
    MutantStalker,
    /// Radiation underground spider.
    CrystalSpider,
    /// Radiation aquatic jellyfish.
    RadioactiveJellyfish,
    /// Orbital gas giant atmospheric jellyfish.
    GasJellyfish,
}

impl FaunaArchetype {
    /// Returns every planet-specific fauna archetype defined in `specs/04b`.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Wolf,
            Self::Boar,
            Self::Deer,
            Self::Bird,
            Self::Insect,
            Self::CaveSpider,
            Self::Bat,
            Self::Fish,
            Self::Crab,
            Self::SandWorm,
            Self::Scorpion,
            Self::Vulture,
            Self::RockBeetle,
            Self::IceBear,
            Self::FrostSpider,
            Self::Penguin,
            Self::IceWorm,
            Self::AbyssalFish,
            Self::FireSalamander,
            Self::MagmaBeetle,
            Self::LavaWorm,
            Self::MutantStalker,
            Self::CrystalSpider,
            Self::RadioactiveJellyfish,
            Self::GasJellyfish,
        ]
    }

    /// Canonical species identifier (matches `assets/creatures.toml` and `assets/creatures/<name>.vox`).
    #[must_use]
    pub const fn species_name(self) -> &'static str {
        match self {
            Self::Wolf => "wolf",
            Self::Boar => "boar",
            Self::Deer => "deer",
            Self::Bird => "bird",
            Self::Insect => "insect",
            Self::CaveSpider => "cave_spider",
            Self::Bat => "bat",
            Self::Fish => "fish",
            Self::Crab => "crab",
            Self::SandWorm => "sand_worm",
            Self::Scorpion => "scorpion",
            Self::Vulture => "vulture",
            Self::RockBeetle => "rock_beetle",
            Self::IceBear => "ice_bear",
            Self::FrostSpider => "frost_spider",
            Self::Penguin => "penguin",
            Self::IceWorm => "ice_worm",
            Self::AbyssalFish => "abyssal_fish",
            Self::FireSalamander => "fire_salamander",
            Self::MagmaBeetle => "magma_beetle",
            Self::LavaWorm => "lava_worm",
            Self::MutantStalker => "mutant_stalker",
            Self::CrystalSpider => "crystal_spider",
            Self::RadioactiveJellyfish => "radioactive_jellyfish",
            Self::GasJellyfish => "gas_jellyfish",
        }
    }

    /// Planet type tag for this archetype.
    #[must_use]
    pub const fn planet_type(self) -> &'static str {
        match self {
            Self::Wolf
            | Self::Boar
            | Self::Deer
            | Self::Bird
            | Self::Insect
            | Self::CaveSpider
            | Self::Bat
            | Self::Fish
            | Self::Crab => "starter",
            Self::SandWorm | Self::Scorpion | Self::Vulture | Self::RockBeetle => "desert",
            Self::IceBear
            | Self::FrostSpider
            | Self::Penguin
            | Self::IceWorm
            | Self::AbyssalFish => "frozen",
            Self::FireSalamander | Self::MagmaBeetle | Self::LavaWorm => "volcanic",
            Self::MutantStalker | Self::CrystalSpider | Self::RadioactiveJellyfish => "radiation",
            Self::GasJellyfish => "gas_giant",
        }
    }

    /// Parses a species name or template path (e.g. `"assets/creatures/wolf.vox"`) into an archetype.
    #[must_use]
    pub fn from_name_or_template(name_or_path: &str) -> Option<Self> {
        let stem = Path::new(name_or_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name_or_path);
        Self::all()
            .iter()
            .copied()
            .find(|arch| arch.species_name() == stem)
    }

    /// Builds a default [`BodyPlan`] for this archetype (useful for species not yet in
    /// `assets/creatures.toml` or for deterministic template synthesis).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn default_body_plan(self) -> BodyPlan {
        let template = format!("assets/creatures/{}.vox", self.species_name());
        match self {
            Self::Wolf => BodyPlan {
                size: [10, 8, 18],
                template,
                variation: BodyVariation {
                    color_jitter: 0.08,
                    size_scale: [0.9, 1.1],
                },
                parts: vec![
                    part(
                        "head",
                        [6, 4, 12],
                        [9, 7, 17],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [2, 2, 4], [8, 6, 13], PartFunction::Core),
                    part(
                        "front_legs",
                        [1, 0, 9],
                        [4, 3, 12],
                        PartFunction::Locomotion { speed_factor: 0.5 },
                    ),
                    part(
                        "jaws",
                        [7, 3, 14],
                        [9, 5, 17],
                        PartFunction::Attack { damage_factor: 0.5 },
                    ),
                ],
            },
            Self::Boar => BodyPlan {
                size: [14, 8, 20],
                template,
                variation: BodyVariation {
                    color_jitter: 0.05,
                    size_scale: [0.95, 1.15],
                },
                parts: vec![
                    part(
                        "head",
                        [8, 3, 13],
                        [12, 7, 19],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [3, 2, 5], [11, 6, 15], PartFunction::Core),
                    part(
                        "legs",
                        [2, 0, 5],
                        [12, 3, 14],
                        PartFunction::Locomotion { speed_factor: 0.7 },
                    ),
                    part(
                        "tusks",
                        [10, 2, 16],
                        [13, 5, 19],
                        PartFunction::Attack { damage_factor: 0.6 },
                    ),
                ],
            },
            Self::SandWorm | Self::IceWorm | Self::LavaWorm => BodyPlan {
                size: [12, 12, 24],
                template,
                variation: BodyVariation {
                    color_jitter: 0.03,
                    size_scale: [0.9, 1.2],
                },
                parts: vec![
                    part(
                        "head",
                        [3, 3, 16],
                        [8, 8, 23],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("body", [2, 2, 2], [9, 9, 18], PartFunction::Core),
                    part(
                        "maw",
                        [4, 2, 18],
                        [8, 7, 23],
                        PartFunction::Attack { damage_factor: 0.7 },
                    ),
                ],
            },
            Self::IceBear => BodyPlan {
                size: [16, 14, 22],
                template,
                variation: BodyVariation {
                    color_jitter: 0.04,
                    size_scale: [0.95, 1.1],
                },
                parts: vec![
                    part(
                        "head",
                        [8, 7, 14],
                        [13, 12, 21],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [4, 4, 5], [12, 11, 16], PartFunction::Core),
                    part(
                        "legs",
                        [3, 0, 5],
                        [13, 5, 16],
                        PartFunction::Locomotion { speed_factor: 0.7 },
                    ),
                    part(
                        "claws",
                        [10, 1, 15],
                        [14, 5, 20],
                        PartFunction::Attack { damage_factor: 0.6 },
                    ),
                ],
            },
            Self::Bird | Self::Bat | Self::Vulture => BodyPlan {
                size: [16, 8, 12],
                template,
                variation: BodyVariation {
                    color_jitter: 0.07,
                    size_scale: [0.85, 1.15],
                },
                parts: vec![
                    part(
                        "head",
                        [6, 4, 8],
                        [9, 7, 11],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [6, 3, 3], [9, 6, 8], PartFunction::Core),
                    part(
                        "left_wing",
                        [1, 4, 4],
                        [6, 6, 8],
                        PartFunction::Locomotion { speed_factor: 0.5 },
                    ),
                    part(
                        "right_wing",
                        [9, 4, 4],
                        [14, 6, 8],
                        PartFunction::Locomotion { speed_factor: 0.5 },
                    ),
                    part(
                        "talons",
                        [6, 1, 5],
                        [9, 3, 8],
                        PartFunction::Attack { damage_factor: 0.7 },
                    ),
                ],
            },
            Self::Fish | Self::AbyssalFish | Self::RadioactiveJellyfish | Self::GasJellyfish => {
                BodyPlan {
                    size: [8, 8, 14],
                    template,
                    variation: BodyVariation {
                        color_jitter: 0.1,
                        size_scale: [0.8, 1.2],
                    },
                    parts: vec![
                        part(
                            "head",
                            [2, 2, 9],
                            [5, 5, 13],
                            PartFunction::Perception { range_factor: 1.0 },
                        ),
                        part("torso", [2, 2, 4], [5, 5, 9], PartFunction::Core),
                        part(
                            "tail_fin",
                            [2, 1, 0],
                            [5, 6, 4],
                            PartFunction::Locomotion { speed_factor: 0.8 },
                        ),
                        part(
                            "spines",
                            [1, 3, 6],
                            [6, 5, 10],
                            PartFunction::Attack { damage_factor: 0.5 },
                        ),
                    ],
                }
            }
            Self::CaveSpider
            | Self::Scorpion
            | Self::FrostSpider
            | Self::CrystalSpider
            | Self::Insect
            | Self::Crab
            | Self::RockBeetle
            | Self::MagmaBeetle => BodyPlan {
                size: [12, 6, 14],
                template,
                variation: BodyVariation {
                    color_jitter: 0.06,
                    size_scale: [0.85, 1.15],
                },
                parts: vec![
                    part(
                        "head",
                        [4, 2, 9],
                        [7, 5, 13],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [3, 2, 3], [8, 5, 9], PartFunction::Core),
                    part(
                        "legs",
                        [1, 0, 3],
                        [10, 2, 9],
                        PartFunction::Locomotion { speed_factor: 0.8 },
                    ),
                    part(
                        "mandibles",
                        [4, 1, 11],
                        [7, 3, 13],
                        PartFunction::Attack { damage_factor: 0.7 },
                    ),
                ],
            },
            Self::Deer | Self::Penguin | Self::FireSalamander | Self::MutantStalker => BodyPlan {
                size: [10, 10, 16],
                template,
                variation: BodyVariation {
                    color_jitter: 0.06,
                    size_scale: [0.9, 1.15],
                },
                parts: vec![
                    part(
                        "head",
                        [3, 6, 10],
                        [6, 9, 15],
                        PartFunction::Perception { range_factor: 1.0 },
                    ),
                    part("torso", [3, 3, 3], [6, 7, 11], PartFunction::Core),
                    part(
                        "legs",
                        [2, 0, 3],
                        [7, 3, 11],
                        PartFunction::Locomotion { speed_factor: 0.75 },
                    ),
                    part(
                        "claws",
                        [3, 2, 11],
                        [6, 5, 14],
                        PartFunction::Attack { damage_factor: 0.5 },
                    ),
                ],
            },
        }
    }

    const fn palette_indices(self) -> (u8, u8, u8, u8) {
        // (core, perception/head, locomotion/limbs, attack/jaws)
        match self {
            Self::Wolf => (1, 2, 1, 9),
            Self::Boar => (2, 2, 10, 9),
            Self::Deer | Self::Bird | Self::Vulture => (11, 2, 11, 9),
            Self::Insect | Self::CaveSpider | Self::Bat | Self::Scorpion => (10, 8, 10, 8),
            Self::Fish | Self::Crab | Self::AbyssalFish => (7, 10, 7, 9),
            Self::SandWorm | Self::RockBeetle => (3, 2, 3, 9),
            Self::IceBear | Self::Penguin | Self::IceWorm | Self::FrostSpider => (4, 10, 4, 9),
            Self::FireSalamander | Self::MagmaBeetle | Self::LavaWorm => (5, 10, 5, 8),
            Self::MutantStalker | Self::CrystalSpider | Self::RadioactiveJellyfish => (6, 6, 7, 8),
            Self::GasJellyfish => (12, 6, 12, 6),
        }
    }
}

fn part(name: &str, min: [u8; 3], max: [u8; 3], function: PartFunction) -> BodyPartDef {
    BodyPartDef {
        name: name.to_owned(),
        region: AabbRegion { min, max },
        function,
    }
}

/// Generates a deterministic, connected `MagicaVoxel` `.vox` model matching a [`BodyPlan`] so
/// every defined [`BodyPartDef`] region contains structurally connected voxels anchored to the
/// creature's core.
#[must_use]
pub fn build_procedural_vox_for_body_plan(
    body_plan: &BodyPlan,
    archetype: Option<FaunaArchetype>,
) -> VoxFile {
    let (core_color, head_color, loco_color, attack_color) =
        archetype.map_or((1, 2, 3, 8), FaunaArchetype::palette_indices);

    let sx = u32::from(body_plan.size[0].max(1));
    let sy = u32::from(body_plan.size[1].max(1));
    let sz = u32::from(body_plan.size[2].max(1));

    // Deterministic map from coordinate -> palette color index.
    let mut grid: BTreeMap<(u8, u8, u8), u8> = BTreeMap::new();

    // First carve a connected core region so limbs can bridge cleanly into it.
    let mut core_anchor: Option<[u8; 3]> = None;
    for part_def in &body_plan.parts {
        if matches!(part_def.function, PartFunction::Core) {
            let center =
                fill_region_ellipsoid(&mut grid, part_def.region, body_plan.size, core_color);
            if core_anchor.is_none() {
                core_anchor = Some(center);
            }
        }
    }

    // Fill every remaining part region and connect its center to the core anchor via a
    // thin 1-voxel neck/joint bridge so the initial model is a single 6-connected structure,
    // while removing bridge voxels allows genuine limb fracture!
    let anchor = core_anchor.unwrap_or([
        body_plan.size[0] / 2,
        body_plan.size[1] / 2,
        body_plan.size[2] / 2,
    ]);
    for part_def in &body_plan.parts {
        if matches!(part_def.function, PartFunction::Core) {
            continue;
        }
        let color = match part_def.function {
            PartFunction::Perception { .. } => head_color,
            PartFunction::Locomotion { .. } => loco_color,
            PartFunction::Attack { .. } => attack_color,
            PartFunction::Core => core_color,
        };
        let center = fill_region_ellipsoid(&mut grid, part_def.region, body_plan.size, color);
        carve_bridge(&mut grid, center, anchor, core_color, body_plan.size);
    }

    let voxels: Vec<VoxVoxel> = grid
        .into_iter()
        .map(|((x, y, z), color_index)| VoxVoxel {
            x,
            y,
            z,
            color_index,
        })
        .collect();

    let mut root_attrs = VoxDict::new();
    root_attrs.insert("_name".to_owned(), "root".to_owned());
    let mut frame0 = VoxDict::new();
    frame0.insert("_t".to_owned(), "0 0 0".to_owned());

    let mut shp_attrs = VoxDict::new();
    shp_attrs.insert("_name".to_owned(), body_plan.template.clone());

    let scene_nodes = vec![
        VoxSceneNode::Transform(VoxTransformNode {
            node_id: 0,
            attributes: root_attrs,
            child_node_id: 1,
            reserved_id: -1,
            layer_id: 0,
            frames: vec![frame0],
        }),
        VoxSceneNode::Group(VoxGroupNode {
            node_id: 1,
            attributes: VoxDict::new(),
            child_node_ids: vec![2],
        }),
        VoxSceneNode::Shape(VoxShapeNode {
            node_id: 2,
            attributes: shp_attrs,
            models: vec![VoxShapeModel {
                model_id: 0,
                attributes: VoxDict::new(),
            }],
        }),
    ];

    VoxFile {
        version: VOX_DEFAULT_VERSION,
        models: vec![VoxModel {
            size: [sx, sy, sz],
            voxels,
        }],
        palette: default_vox_palette(),
        scene_nodes,
    }
}

/// Builds a deterministic `.vox` file for a named planet-specific [`FaunaArchetype`].
#[must_use]
pub fn build_archetype_vox(archetype: FaunaArchetype) -> VoxFile {
    let plan = archetype.default_body_plan();
    build_procedural_vox_for_body_plan(&plan, Some(archetype))
}

/// Cache of parsed and procedurally generated `.vox` creature templates.
#[derive(Debug, Default, Clone)]
pub struct VoxTemplateCache {
    templates: FxHashMap<String, VoxFile>,
}

impl VoxTemplateCache {
    /// Creates an empty template cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a cache pre-populated with every planet-specific [`FaunaArchetype`] template.
    #[must_use]
    pub fn with_all_planet_archetypes() -> Self {
        let mut cache = Self::new();
        for &arch in FaunaArchetype::all() {
            let plan = arch.default_body_plan();
            let vox = build_procedural_vox_for_body_plan(&plan, Some(arch));
            cache.templates.insert(plan.template, vox);
        }
        cache
    }

    /// Inserts a parsed `.vox` file under `template_key`.
    pub fn insert(&mut self, template_key: impl Into<String>, vox: VoxFile) {
        self.templates.insert(template_key.into(), vox);
    }

    /// Parses raw `.vox` bytes and registers them under `template_key`.
    ///
    /// # Errors
    ///
    /// Returns [`VoxError`] if `bytes` is not a valid `.vox` binary document.
    pub fn load_bytes(
        &mut self,
        template_key: impl Into<String>,
        bytes: &[u8],
    ) -> Result<&VoxFile, VoxError> {
        let key = template_key.into();
        let vox = VoxFile::from_bytes(bytes)?;
        self.templates.insert(key.clone(), vox);
        Ok(&self.templates[&key])
    }

    /// Retrieves a cached `.vox` template, loading from disk if present or synthesizing
    /// deterministically from `body_plan`.
    pub fn get_or_build(&mut self, body_plan: &BodyPlan) -> &VoxFile {
        if !self.templates.contains_key(&body_plan.template) {
            let path = Path::new(&body_plan.template);
            let vox = if path.is_file() {
                VoxFile::from_file(path).unwrap_or_else(|_| {
                    let arch = FaunaArchetype::from_name_or_template(&body_plan.template);
                    build_procedural_vox_for_body_plan(body_plan, arch)
                })
            } else {
                let arch = FaunaArchetype::from_name_or_template(&body_plan.template);
                build_procedural_vox_for_body_plan(body_plan, arch)
            };
            self.templates.insert(body_plan.template.clone(), vox);
        }
        &self.templates[&body_plan.template]
    }

    /// Returns a previously loaded template by key.
    #[must_use]
    pub fn get(&self, template_key: &str) -> Option<&VoxFile> {
        self.templates.get(template_key)
    }

    /// Returns the number of cached templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Returns `true` when no templates are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }
}

fn fill_region_ellipsoid(
    grid: &mut BTreeMap<(u8, u8, u8), u8>,
    region: AabbRegion,
    size: [u8; 3],
    color_index: u8,
) -> [u8; 3] {
    let min_x = region.min[0].min(size[0].saturating_sub(1));
    let min_y = region.min[1].min(size[1].saturating_sub(1));
    let min_z = region.min[2].min(size[2].saturating_sub(1));
    let max_x = region.max[0].min(size[0].saturating_sub(1)).max(min_x);
    let max_y = region.max[1].min(size[1].saturating_sub(1)).max(min_y);
    let max_z = region.max[2].min(size[2].saturating_sub(1)).max(min_z);

    let cx = f32::from(max_x - min_x).mul_add(0.5, f32::from(min_x));
    let cy = f32::from(max_y - min_y).mul_add(0.5, f32::from(min_y));
    let cz = f32::from(max_z - min_z).mul_add(0.5, f32::from(min_z));
    let rx = (f32::from(max_x - min_x) * 0.5).max(0.5) + 0.35;
    let ry = (f32::from(max_y - min_y) * 0.5).max(0.5) + 0.35;
    let rz = (f32::from(max_z - min_z) * 0.5).max(0.5) + 0.35;

    let mut placed_any = false;
    for z in min_z..=max_z {
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = (f32::from(x) - cx) / rx;
                let dy = (f32::from(y) - cy) / ry;
                let dz = (f32::from(z) - cz) / rz;
                if dz.mul_add(dz, dy.mul_add(dy, dx * dx)) <= 1.15 {
                    grid.insert((x, y, z), color_index);
                    placed_any = true;
                }
            }
        }
    }

    let center = [
        min_x + (max_x - min_x) / 2,
        min_y + (max_y - min_y) / 2,
        min_z + (max_z - min_z) / 2,
    ];
    if !placed_any {
        grid.insert(center.into(), color_index);
    }
    center
}

fn carve_bridge(
    grid: &mut BTreeMap<(u8, u8, u8), u8>,
    from: [u8; 3],
    to: [u8; 3],
    color_index: u8,
    size: [u8; 3],
) {
    let mut cur = from;
    for axis in 0..3 {
        while cur[axis] != to[axis] {
            if cur[axis] < to[axis] {
                cur[axis] += 1;
            } else {
                cur[axis] -= 1;
            }
            let x = cur[0].min(size[0].saturating_sub(1));
            let y = cur[1].min(size[1].saturating_sub(1));
            let z = cur[2].min(size[2].saturating_sub(1));
            grid.entry((x, y, z)).or_insert(color_index);
        }
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize, context: &'static str) -> Result<&'a [u8], VoxError> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.data.len())
            .ok_or(VoxError::UnexpectedEof { context })?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, len: usize, context: &'static str) -> Result<(), VoxError> {
        let _ = self.read_slice(len, context)?;
        Ok(())
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, VoxError> {
        Ok(self.read_slice(1, context)?[0])
    }

    fn read_fourcc(&mut self, context: &'static str) -> Result<[u8; 4], VoxError> {
        let bytes = self.read_slice(4, context)?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, VoxError> {
        let bytes = self.read_slice(4, context)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_i32(&mut self, context: &'static str) -> Result<i32, VoxError> {
        let bytes = self.read_slice(4, context)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_string(&mut self, context: &'static str) -> Result<String, VoxError> {
        let len = self.read_u32(context)? as usize;
        let bytes = self.read_slice(len, context)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| VoxError::InvalidUtf8)
    }

    fn read_dict(&mut self, context: &'static str) -> Result<VoxDict, VoxError> {
        let pairs = self.read_u32(context)? as usize;
        let mut map = BTreeMap::new();
        for _ in 0..pairs {
            let key = self.read_string("DICT key")?;
            let value = self.read_string("DICT value")?;
            map.insert(key, value);
        }
        Ok(map)
    }
}

fn parse_size_chunk(content: &[u8]) -> Result<[u32; 3], VoxError> {
    let mut c = ByteCursor::new(content);
    let sx = c.read_u32("SIZE x")?;
    let sy = c.read_u32("SIZE y")?;
    let sz = c.read_u32("SIZE z")?;
    if sx == 0 || sy == 0 || sz == 0 || sx > 256 || sy > 256 || sz > 256 {
        return Err(VoxError::InvalidSize([sx, sy, sz]));
    }
    Ok([sx, sy, sz])
}

fn parse_xyzi_chunk(content: &[u8], size: [u32; 3]) -> Result<VoxModel, VoxError> {
    let mut c = ByteCursor::new(content);
    let count = c.read_u32("XYZI num_voxels")? as usize;
    let mut voxels = Vec::with_capacity(count.min(65_536));
    for _ in 0..count {
        let x = c.read_u8("XYZI x")?;
        let y = c.read_u8("XYZI y")?;
        let z = c.read_u8("XYZI z")?;
        let color_index = c.read_u8("XYZI color_index")?;
        if u32::from(x) >= size[0]
            || u32::from(y) >= size[1]
            || u32::from(z) >= size[2]
            || color_index == 0
        {
            return Err(VoxError::VoxelOutOfBounds {
                x,
                y,
                z,
                color_index,
                size,
            });
        }
        voxels.push(VoxVoxel {
            x,
            y,
            z,
            color_index,
        });
    }
    Ok(VoxModel { size, voxels })
}

fn parse_rgba_chunk(content: &[u8], palette: &mut [VoxColor; 256]) -> Result<(), VoxError> {
    if content.len() != 1024 {
        return Err(VoxError::InvalidPaletteSize(content.len()));
    }
    let (chunks, _) = content.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        palette[idx] = VoxColor::new(chunk[0], chunk[1], chunk[2], chunk[3]);
    }
    Ok(())
}

fn parse_ntrn(content: &[u8]) -> Result<VoxTransformNode, VoxError> {
    let mut c = ByteCursor::new(content);
    let node_id = c.read_u32("nTRN node_id")?;
    let attributes = c.read_dict("nTRN attributes")?;
    let child_node_id = c.read_u32("nTRN child_node_id")?;
    let reserved_id = c.read_i32("nTRN reserved_id")?;
    let layer_id = c.read_i32("nTRN layer_id")?;
    let num_frames = c.read_u32("nTRN num_frames")? as usize;
    let mut frames = Vec::with_capacity(num_frames.min(1024));
    for _ in 0..num_frames {
        frames.push(c.read_dict("nTRN frame dict")?);
    }
    Ok(VoxTransformNode {
        node_id,
        attributes,
        child_node_id,
        reserved_id,
        layer_id,
        frames,
    })
}

fn parse_ngrp(content: &[u8]) -> Result<VoxGroupNode, VoxError> {
    let mut c = ByteCursor::new(content);
    let node_id = c.read_u32("nGRP node_id")?;
    let attributes = c.read_dict("nGRP attributes")?;
    let num_children = c.read_u32("nGRP num_children")? as usize;
    let mut child_node_ids = Vec::with_capacity(num_children.min(1024));
    for _ in 0..num_children {
        child_node_ids.push(c.read_u32("nGRP child_node_id")?);
    }
    Ok(VoxGroupNode {
        node_id,
        attributes,
        child_node_ids,
    })
}

fn parse_nshp(content: &[u8]) -> Result<VoxShapeNode, VoxError> {
    let mut c = ByteCursor::new(content);
    let node_id = c.read_u32("nSHP node_id")?;
    let attributes = c.read_dict("nSHP attributes")?;
    let num_models = c.read_u32("nSHP num_models")? as usize;
    let mut models = Vec::with_capacity(num_models.min(1024));
    for _ in 0..num_models {
        let model_id = c.read_u32("nSHP model_id")?;
        let model_attrs = c.read_dict("nSHP model_attrs")?;
        models.push(VoxShapeModel {
            model_id,
            attributes: model_attrs,
        });
    }
    Ok(VoxShapeNode {
        node_id,
        attributes,
        models,
    })
}

fn write_chunk(out: &mut Vec<u8>, id: [u8; 4], content: &[u8], children: &[u8]) {
    let content_len = u32::try_from(content.len()).unwrap_or(u32::MAX);
    let children_len = u32::try_from(children.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&id);
    out.extend_from_slice(&content_len.to_le_bytes());
    out.extend_from_slice(&children_len.to_le_bytes());
    out.extend_from_slice(content);
    out.extend_from_slice(children);
}

fn write_dict(out: &mut Vec<u8>, dict: &VoxDict) {
    let count = u32::try_from(dict.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&count.to_le_bytes());
    for (k, v) in dict {
        write_vox_str(out, k);
        write_vox_str(out, v);
    }
}

fn write_vox_str(out: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
