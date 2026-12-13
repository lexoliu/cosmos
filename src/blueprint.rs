use std::io::Read;
use std::path::{Path, PathBuf};

use bitcode::{Decode, Encode};
use cosmos_core::coord::LocalPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use qrcode::{Color as QrColor, QrCode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Magic prefix at the start of every `.cosmosbp` binary file.
pub const COSMOSBP_MAGIC: &[u8; 5] = b"COSBP";

/// Magic prefix for zstd-compressed QR blueprint payloads when raw `.cosmosbp`
/// exceeds [`MAX_QR_PAYLOAD_BYTES`].
pub const COSMOSBP_ZSTD_MAGIC: &[u8; 6] = b"COSBPZ";

/// Current `.cosmosbp` schema version, matching storage `META_TABLE`.
pub const BLUEPRINT_SCHEMA_VERSION: u32 = 3;

/// Maximum compressed `.cosmosbp` payload size eligible for QR sharing.
pub const MAX_QR_PAYLOAD_BYTES: usize = 2048;

/// File extension for binary Cosmos blueprints.
pub const BLUEPRINT_EXTENSION: &str = "cosmosbp";

/// Maximum bounding-box extent per axis (`LocalPos` fits `0..32` for single-chunk
/// block entities, while blueprints support up to `256` per axis safely).
const MAX_BLUEPRINT_VOLUME: usize = 16 * 1024 * 1024;
const MAX_QR_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

/// Progression tier required to stamp a blueprint.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    Encode,
    Decode,
    Default,
)]
pub enum TechAge {
    /// Early stone tools and shelter.
    #[default]
    Stone,
    /// Smelted copper/bronze tools.
    Bronze,
    /// Iron tools and furnaces.
    Iron,
    /// Steam engines and basic automation.
    Steam,
    /// Electric power grids and machines.
    Electric,
    /// Programmable processors and robotics.
    Computing,
    /// Orbital craft and interplanetary travel.
    Space,
    /// Late-game plasma/quantum tech.
    Quantum,
}

impl TechAge {
    /// Returns the localization key for this tech age.
    #[must_use]
    pub const fn label_key(self) -> &'static str {
        match self {
            Self::Stone => "tech_age.stone",
            Self::Bronze => "tech_age.bronze",
            Self::Iron => "tech_age.iron",
            Self::Steam => "tech_age.steam",
            Self::Electric => "tech_age.electric",
            Self::Computing => "tech_age.computing",
            Self::Space => "tech_age.space",
            Self::Quantum => "tech_age.quantum",
        }
    }
}

/// Portable block-entity payload embedded inside a blueprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct BlueprintBlockEntity {
    /// Machine, container, processor, sign, or custom identifier.
    pub kind: String,
    /// Opaque serialized block-entity state bytes.
    pub payload: Vec<u8>,
}

/// Descriptive metadata carried alongside a portable blueprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode, Default)]
pub struct BlueprintMetadata {
    /// Human-readable description of the structure.
    pub description: String,
    /// Search/filter tags.
    pub tags: Vec<String>,
    /// Minimum tech age required to stamp this blueprint.
    pub minimum_age: TechAge,
    /// Estimated non-vacuum material counts required to build the structure.
    pub estimated_materials: Vec<(MaterialId, u32)>,
}

/// Portable structure capturing a bounded voxel region and its block entities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableBlueprint {
    /// Blueprint format schema version.
    pub schema_version: u32,
    /// Human-readable blueprint name.
    pub name: String,
    /// Ed25519 public key of the author.
    pub author_pubkey: [u8; 32],
    /// Unix creation timestamp in seconds.
    pub created_unix: u64,
    /// Bounding box extent `(x, y, z)` in voxels.
    pub size: (u16, u16, u16),
    /// Local palette index -> world `MaterialId`.
    pub palette: Vec<MaterialId>,
    /// RLE-compressed indices into `palette` (`size.0 * size.1 * size.2` voxels).
    pub voxels: Vec<u8>,
    /// Block entities anchored within the bounding box.
    pub block_entities: Vec<(LocalPos, BlueprintBlockEntity)>,
    /// Descriptive metadata and material requirements.
    pub metadata: BlueprintMetadata,
}

/// Decoded QR code matrix ready for UI rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrMatrix {
    /// Width and height of the square QR code in modules.
    pub width: usize,
    /// Row-major `width * width` dark (`true`) / light (`false`) modules.
    pub modules: Vec<bool>,
    /// Exact encoded payload size in bytes (`<= 2048`).
    pub payload_bytes: usize,
}

/// Typed errors returned by `.cosmosbp` encoding, decoding, and QR export.
#[derive(Debug, Error)]
pub enum BlueprintLoadError {
    /// File or buffer does not start with `b"COSBP"`.
    #[error("invalid blueprint magic header")]
    InvalidMagic,
    /// Blueprint schema version is unsupported or newer than this client.
    #[error("unsupported blueprint schema version {version} (supported 1..={max_supported})")]
    UnsupportedSchemaVersion {
        /// Version encoded in the blueprint header.
        version: u32,
        /// Highest schema version supported by this client.
        max_supported: u32,
    },
    /// A named material in the blueprint palette does not exist in the local registry.
    #[error("unknown blueprint material `{name}`")]
    UnknownMaterial {
        /// Missing material name from the blueprint palette.
        name: String,
    },
    /// A local `MaterialId` could not be resolved against the registry while encoding.
    #[error("unknown material id {id} during blueprint encode")]
    UnknownMaterialId {
        /// Missing numeric material ID.
        id: MaterialId,
    },
    /// Blueprint bounding box has a zero axis or exceeds safe volume bounds.
    #[error("invalid blueprint dimensions {size:?}")]
    InvalidDimensions {
        /// Invalid `(x, y, z)` dimensions.
        size: (u16, u16, u16),
    },
    /// Bitcode serialization failed.
    #[error("failed to encode blueprint payload: {0}")]
    BitcodeEncode(String),
    /// Bitcode deserialization failed.
    #[error("failed to decode blueprint payload: {0}")]
    BitcodeDecode(String),
    /// Compressed RLE stream is malformed or truncated.
    #[error("corrupt blueprint RLE voxel stream: {0}")]
    RleCorrupt(String),
    /// A decoded RLE index exceeded `palette.len()`.
    #[error("blueprint palette index {index} out of bounds for palette length {palette_len}")]
    PaletteIndexOutOfBounds {
        /// Decoded palette index.
        index: u16,
        /// Length of the resolved palette.
        palette_len: usize,
    },
    /// Decoded voxel count did not match `size.0 * size.1 * size.2`.
    #[error("blueprint voxel count mismatch: expected {expected}, got {actual}")]
    VoxelCountMismatch {
        /// Expected volume from bounding box dimensions.
        expected: usize,
        /// Actual voxel count decoded from RLE stream.
        actual: usize,
    },
    /// A block entity coordinate falls outside the blueprint bounding box.
    #[error("blueprint block entity at {pos:?} outside bounds {size:?}")]
    BlockEntityOutOfBounds {
        /// Out-of-bounds block entity position.
        pos: LocalPos,
        /// Blueprint bounding box dimensions.
        size: (u16, u16, u16),
    },
    /// Compressed `.cosmosbp` payload exceeds the 2 KB QR limit.
    #[error("blueprint payload ({bytes} bytes) exceeds {max}-byte QR limit")]
    QrPayloadTooLarge {
        /// Encoded payload byte count.
        bytes: usize,
        /// Maximum QR payload byte limit.
        max: usize,
    },
    /// QR matrix generation failed.
    #[error("failed to generate QR code: {0}")]
    QrEncodeFailed(String),
    /// Filesystem or compression I/O error.
    #[error("blueprint I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct WireBlueprintMetadata {
    description: String,
    tags: Vec<String>,
    minimum_age: TechAge,
    estimated_materials: Vec<(String, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
struct WireBlueprint {
    name: String,
    author_pubkey: [u8; 32],
    created_unix: u64,
    size: (u16, u16, u16),
    palette_names: Vec<String>,
    voxels: Vec<u8>,
    block_entities: Vec<(LocalPos, BlueprintBlockEntity)>,
    metadata: WireBlueprintMetadata,
}

impl PortableBlueprint {
    /// Builds a [`PortableBlueprint`] from flat row-major (`x + size_x * (y + size_y * z)`)
    /// world `MaterialId` voxels, constructing a compact local palette and RLE stream.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if `size` is invalid, `grid.len()` mismatches
    /// the bounding volume, any block entity is out of bounds, or the palette
    /// exceeds `u16` capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn from_material_grid(
        name: impl Into<String>,
        author_pubkey: [u8; 32],
        created_unix: u64,
        size: (u16, u16, u16),
        grid: &[MaterialId],
        block_entities: Vec<(LocalPos, BlueprintBlockEntity)>,
        description: impl Into<String>,
        tags: Vec<String>,
        minimum_age: TechAge,
    ) -> Result<Self, BlueprintLoadError> {
        let expected_len = validate_dimensions(size)?;
        if grid.len() != expected_len {
            return Err(BlueprintLoadError::VoxelCountMismatch {
                expected: expected_len,
                actual: grid.len(),
            });
        }
        for (pos, _) in &block_entities {
            validate_block_entity_bounds(*pos, size)?;
        }

        let mut palette = Vec::new();
        let mut palette_lookup: FxHashMap<MaterialId, u16> = FxHashMap::default();
        let mut material_counts: FxHashMap<MaterialId, u32> = FxHashMap::default();
        let mut indices = Vec::with_capacity(grid.len());

        for &material in grid {
            let local_idx = if let Some(&idx) = palette_lookup.get(&material) {
                idx
            } else {
                let idx = u16::try_from(palette.len()).map_err(|_| {
                    BlueprintLoadError::RleCorrupt("palette exceeds u16 capacity".to_owned())
                })?;
                palette.push(material);
                palette_lookup.insert(material, idx);
                idx
            };
            indices.push(local_idx);
            if material != 0 {
                *material_counts.entry(material).or_insert(0) += 1;
            }
        }

        let mut estimated_materials = material_counts.into_iter().collect::<Vec<_>>();
        estimated_materials.sort_by_key(|(material, _)| *material);

        let voxels = encode_rle_indices(&indices);
        Ok(Self {
            schema_version: BLUEPRINT_SCHEMA_VERSION,
            name: name.into(),
            author_pubkey,
            created_unix,
            size,
            palette,
            voxels,
            block_entities,
            metadata: BlueprintMetadata {
                description: description.into(),
                tags,
                minimum_age,
                estimated_materials,
            },
        })
    }

    /// Decodes the RLE voxel stream back into a flat row-major grid of `MaterialId`s.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if the blueprint dimensions or RLE voxel stream
    /// are invalid.
    pub fn decode_material_grid(&self) -> Result<Vec<MaterialId>, BlueprintLoadError> {
        let expected_len = validate_dimensions(self.size)?;
        let indices = decode_rle_indices(&self.voxels, expected_len, self.palette.len())?;
        Ok(indices
            .into_iter()
            .map(|idx| self.palette[usize::from(idx)])
            .collect())
    }

    /// Serializes this blueprint into `.cosmosbp` bytes (`b"COSBP" + schema_version + bitcode`)
    /// using named material palette indirection resolved against `registry`.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if dimensions, schema version, RLE data,
    /// block entity bounds, or registry material IDs are invalid.
    pub fn encode_cosmosbp(
        &self,
        registry: &MaterialRegistry,
    ) -> Result<Vec<u8>, BlueprintLoadError> {
        let expected_len = validate_dimensions(self.size)?;
        if self.schema_version == 0 || self.schema_version > BLUEPRINT_SCHEMA_VERSION {
            return Err(BlueprintLoadError::UnsupportedSchemaVersion {
                version: self.schema_version,
                max_supported: BLUEPRINT_SCHEMA_VERSION,
            });
        }
        let _ = decode_rle_indices(&self.voxels, expected_len, self.palette.len())?;
        for (pos, _) in &self.block_entities {
            validate_block_entity_bounds(*pos, self.size)?;
        }

        let palette_names = self
            .palette
            .iter()
            .map(|&id| {
                registry
                    .name_of(id)
                    .map(str::to_owned)
                    .ok_or(BlueprintLoadError::UnknownMaterialId { id })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let estimated_materials = self
            .metadata
            .estimated_materials
            .iter()
            .map(|&(id, count)| {
                registry
                    .name_of(id)
                    .map(|name| (name.to_owned(), count))
                    .ok_or(BlueprintLoadError::UnknownMaterialId { id })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let wire = WireBlueprint {
            name: self.name.clone(),
            author_pubkey: self.author_pubkey,
            created_unix: self.created_unix,
            size: self.size,
            palette_names,
            voxels: self.voxels.clone(),
            block_entities: self.block_entities.clone(),
            metadata: WireBlueprintMetadata {
                description: self.metadata.description.clone(),
                tags: self.metadata.tags.clone(),
                minimum_age: self.metadata.minimum_age,
                estimated_materials,
            },
        };

        let payload = bitcode::encode(&wire);
        let mut out = Vec::with_capacity(COSMOSBP_MAGIC.len() + 4 + payload.len());
        out.extend_from_slice(COSMOSBP_MAGIC);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodes a `.cosmosbp` binary payload and resolves every palette material
    /// name against the receiver's `registry`, failing fast with
    /// [`BlueprintLoadError::UnknownMaterial`] if any material is absent.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if the header magic or schema version is
    /// invalid, bitcode decoding fails, RLE/bounds validation fails, or any
    /// material name is missing from `registry`.
    pub fn decode_cosmosbp(
        bytes: &[u8],
        registry: &MaterialRegistry,
    ) -> Result<Self, BlueprintLoadError> {
        let header_len = COSMOSBP_MAGIC.len() + 4;
        if bytes.len() < header_len || &bytes[..COSMOSBP_MAGIC.len()] != COSMOSBP_MAGIC {
            return Err(BlueprintLoadError::InvalidMagic);
        }
        let version_bytes: [u8; 4] = bytes[COSMOSBP_MAGIC.len()..header_len]
            .try_into()
            .map_err(|_| BlueprintLoadError::InvalidMagic)?;
        let schema_version = u32::from_le_bytes(version_bytes);
        if schema_version == 0 || schema_version > BLUEPRINT_SCHEMA_VERSION {
            return Err(BlueprintLoadError::UnsupportedSchemaVersion {
                version: schema_version,
                max_supported: BLUEPRINT_SCHEMA_VERSION,
            });
        }

        let wire: WireBlueprint = bitcode::decode(&bytes[header_len..])
            .map_err(|error| BlueprintLoadError::BitcodeDecode(error.to_string()))?;

        let expected_len = validate_dimensions(wire.size)?;
        let palette = wire
            .palette_names
            .iter()
            .map(|name| {
                registry
                    .id_of(name)
                    .ok_or_else(|| BlueprintLoadError::UnknownMaterial { name: name.clone() })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let _ = decode_rle_indices(&wire.voxels, expected_len, palette.len())?;
        for (pos, _) in &wire.block_entities {
            validate_block_entity_bounds(*pos, wire.size)?;
        }

        let estimated_materials = wire
            .metadata
            .estimated_materials
            .into_iter()
            .map(|(name, count)| {
                registry
                    .id_of(&name)
                    .map(|id| (id, count))
                    .ok_or(BlueprintLoadError::UnknownMaterial { name })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            schema_version,
            name: wire.name,
            author_pubkey: wire.author_pubkey,
            created_unix: wire.created_unix,
            size: wire.size,
            palette,
            voxels: wire.voxels,
            block_entities: wire.block_entities,
            metadata: BlueprintMetadata {
                description: wire.metadata.description,
                tags: wire.metadata.tags,
                minimum_age: wire.metadata.minimum_age,
                estimated_materials,
            },
        })
    }

    /// Encodes a compact QR-shareable payload (`<= 2048` bytes), applying
    /// `zstd` compression automatically if the raw `.cosmosbp` exceeds 2 KB.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if encoding or compression fails, or if
    /// the compressed payload still exceeds [`MAX_QR_PAYLOAD_BYTES`].
    pub fn encode_qr_payload(
        &self,
        registry: &MaterialRegistry,
    ) -> Result<Vec<u8>, BlueprintLoadError> {
        let raw = self.encode_cosmosbp(registry)?;
        if raw.len() <= MAX_QR_PAYLOAD_BYTES {
            return Ok(raw);
        }
        let compressed = zstd::bulk::compress(&raw, 9)?;
        let mut wrapped = Vec::with_capacity(COSMOSBP_ZSTD_MAGIC.len() + compressed.len());
        wrapped.extend_from_slice(COSMOSBP_ZSTD_MAGIC);
        wrapped.extend_from_slice(&compressed);
        if wrapped.len() > MAX_QR_PAYLOAD_BYTES {
            return Err(BlueprintLoadError::QrPayloadTooLarge {
                bytes: wrapped.len(),
                max: MAX_QR_PAYLOAD_BYTES,
            });
        }
        Ok(wrapped)
    }

    /// Decodes either a raw `.cosmosbp` payload or a `COSBPZ` QR-compressed payload.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if decompression exceeds the safety limit
    /// or decoding/validation fails.
    pub fn decode_qr_payload(
        bytes: &[u8],
        registry: &MaterialRegistry,
    ) -> Result<Self, BlueprintLoadError> {
        if bytes.starts_with(COSMOSBP_ZSTD_MAGIC) {
            let compressed = &bytes[COSMOSBP_ZSTD_MAGIC.len()..];
            let decoder = zstd::stream::read::Decoder::new(compressed)?;
            let mut limited = decoder.take((MAX_QR_DECOMPRESSED_BYTES + 1) as u64);
            let mut decompressed = Vec::new();
            limited.read_to_end(&mut decompressed)?;
            if decompressed.len() > MAX_QR_DECOMPRESSED_BYTES {
                return Err(BlueprintLoadError::RleCorrupt(
                    "decompressed QR blueprint exceeds 4 MiB safety limit".to_owned(),
                ));
            }
            return Self::decode_cosmosbp(&decompressed, registry);
        }
        Self::decode_cosmosbp(bytes, registry)
    }

    /// Generates a QR code matrix for this blueprint when its payload fits in `<= 2048` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if QR payload encoding or QR matrix generation fails.
    pub fn generate_qr_matrix(
        &self,
        registry: &MaterialRegistry,
    ) -> Result<QrMatrix, BlueprintLoadError> {
        let payload = self.encode_qr_payload(registry)?;
        let qr = QrCode::new(&payload)
            .map_err(|error| BlueprintLoadError::QrEncodeFailed(error.to_string()))?;
        let width = qr.width();
        let modules = qr
            .to_colors()
            .into_iter()
            .map(|color| matches!(color, QrColor::Dark))
            .collect();
        Ok(QrMatrix {
            width,
            modules,
            payload_bytes: payload.len(),
        })
    }

    /// Converts an in-memory sparse [`crate::interaction::Blueprint`] into a [`PortableBlueprint`].
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if dimensions are invalid or any voxel coordinate
    /// exceeds the bounding box.
    pub fn from_sparse_blueprint(
        name: impl Into<String>,
        author_pubkey: [u8; 32],
        created_unix: u64,
        sparse: &crate::interaction::Blueprint,
    ) -> Result<Self, BlueprintLoadError> {
        let sx = u16::from(sparse.size[0]);
        let sy = u16::from(sparse.size[1]);
        let sz = u16::from(sparse.size[2]);
        let volume = validate_dimensions((sx, sy, sz))?;
        let mut grid = vec![0 as MaterialId; volume];
        for voxel in &sparse.voxels {
            let x = u16::from(voxel.local.x);
            let y = u16::from(voxel.local.y);
            let z = u16::from(voxel.local.z);
            if x >= sx || y >= sy || z >= sz {
                return Err(BlueprintLoadError::BlockEntityOutOfBounds {
                    pos: voxel.local,
                    size: (sx, sy, sz),
                });
            }
            let idx = usize::from(x)
                + usize::from(sx) * (usize::from(y) + usize::from(sy) * usize::from(z));
            grid[idx] = voxel.material;
        }
        Self::from_material_grid(
            name,
            author_pubkey,
            created_unix,
            (sx, sy, sz),
            &grid,
            Vec::new(),
            "",
            Vec::new(),
            TechAge::Stone,
        )
    }

    /// Converts this portable blueprint back into a sparse [`crate::interaction::Blueprint`]
    /// when its extents fit inside `[u8; 3]` (`<= 32` per `LocalPos` constraint).
    ///
    /// # Errors
    ///
    /// Returns [`BlueprintLoadError`] if dimensions exceed `32` per axis or RLE
    /// decoding fails.
    pub fn to_sparse_blueprint(&self) -> Result<crate::interaction::Blueprint, BlueprintLoadError> {
        let (sx, sy, sz) = self.size;
        let width = u8::try_from(sx)
            .map_err(|_| BlueprintLoadError::InvalidDimensions { size: self.size })?;
        let height = u8::try_from(sy)
            .map_err(|_| BlueprintLoadError::InvalidDimensions { size: self.size })?;
        let depth = u8::try_from(sz)
            .map_err(|_| BlueprintLoadError::InvalidDimensions { size: self.size })?;
        if width > 32 || height > 32 || depth > 32 {
            return Err(BlueprintLoadError::InvalidDimensions { size: self.size });
        }

        let grid = self.decode_material_grid()?;
        let mut voxels = Vec::new();
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let idx = usize::from(x)
                        + usize::from(width)
                            * (usize::from(y) + usize::from(height) * usize::from(z));
                    let material = grid[idx];
                    if material != 0 {
                        voxels.push(crate::interaction::BlueprintVoxel {
                            local: LocalPos::new(x, y, z),
                            material,
                        });
                    }
                }
            }
        }
        Ok(crate::interaction::Blueprint::new(
            [width, height, depth],
            voxels,
        ))
    }
}

/// Returns the default blueprint directory under `dirs::data_dir()/cosmos/blueprints/`.
///
/// # Panics
///
/// Panics if the local data directory is unavailable.
#[must_use]
pub fn default_blueprints_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("local data directory is unavailable"))
        .join("cosmos")
        .join("blueprints")
}

/// Ensures `path` carries the `.cosmosbp` extension.
#[must_use]
pub fn normalize_cosmosbp_path(mut path: PathBuf) -> PathBuf {
    if path.extension().and_then(std::ffi::OsStr::to_str) != Some(BLUEPRINT_EXTENSION) {
        path.set_extension(BLUEPRINT_EXTENSION);
    }
    path
}

/// Saves a [`PortableBlueprint`] as `.cosmosbp` inside `dir`.
///
/// # Errors
///
/// Returns [`BlueprintLoadError`] if creating `dir`, encoding the blueprint,
/// or writing the file fails.
pub fn save_cosmosbp_in(
    dir: &Path,
    blueprint: &PortableBlueprint,
    registry: &MaterialRegistry,
) -> Result<PathBuf, BlueprintLoadError> {
    std::fs::create_dir_all(dir)?;
    let sanitized = sanitize_file_stem(&blueprint.name);
    let path = dir.join(format!("{sanitized}.{BLUEPRINT_EXTENSION}"));
    let bytes = blueprint.encode_cosmosbp(registry)?;
    std::fs::write(&path, bytes)?;
    Ok(path)
}

/// Exports a [`PortableBlueprint`] as `.cosmosbp` to an explicit filesystem path.
///
/// # Errors
///
/// Returns [`BlueprintLoadError`] if creating parent directories, encoding the
/// blueprint, or writing the file fails.
pub fn export_cosmosbp(
    path: &Path,
    blueprint: &PortableBlueprint,
    registry: &MaterialRegistry,
) -> Result<PathBuf, BlueprintLoadError> {
    let path = normalize_cosmosbp_path(path.to_path_buf());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = blueprint.encode_cosmosbp(registry)?;
    std::fs::write(&path, bytes)?;
    Ok(path)
}

/// Imports and resolves a `.cosmosbp` blueprint file against `registry`.
///
/// # Errors
///
/// Returns [`BlueprintLoadError`] if reading or decoding the file fails.
pub fn import_cosmosbp(
    path: &Path,
    registry: &MaterialRegistry,
) -> Result<PortableBlueprint, BlueprintLoadError> {
    let bytes = std::fs::read(path)?;
    PortableBlueprint::decode_cosmosbp(&bytes, registry)
}

fn sanitize_file_stem(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_owned();
    if trimmed.is_empty() {
        "blueprint".to_owned()
    } else {
        trimmed
    }
}

fn validate_dimensions(size: (u16, u16, u16)) -> Result<usize, BlueprintLoadError> {
    if size.0 == 0 || size.1 == 0 || size.2 == 0 {
        return Err(BlueprintLoadError::InvalidDimensions { size });
    }
    let volume = usize::from(size.0)
        .checked_mul(usize::from(size.1))
        .and_then(|v| v.checked_mul(usize::from(size.2)))
        .ok_or(BlueprintLoadError::InvalidDimensions { size })?;
    if volume > MAX_BLUEPRINT_VOLUME {
        return Err(BlueprintLoadError::InvalidDimensions { size });
    }
    Ok(volume)
}

fn validate_block_entity_bounds(
    pos: LocalPos,
    size: (u16, u16, u16),
) -> Result<(), BlueprintLoadError> {
    if u16::from(pos.x) >= size.0 || u16::from(pos.y) >= size.1 || u16::from(pos.z) >= size.2 {
        return Err(BlueprintLoadError::BlockEntityOutOfBounds { pos, size });
    }
    Ok(())
}

/// Encodes palette indices into compact varint `(run_len, palette_idx)` RLE bytes.
#[must_use]
pub fn encode_rle_indices(indices: &[u16]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut iter = indices.iter().copied();
    let Some(mut current) = iter.next() else {
        return out;
    };
    let mut run_len: usize = 1;
    for next in iter {
        if next == current {
            run_len += 1;
        } else {
            write_varint(run_len, &mut out);
            write_varint(usize::from(current), &mut out);
            current = next;
            run_len = 1;
        }
    }
    write_varint(run_len, &mut out);
    write_varint(usize::from(current), &mut out);
    out
}

/// Decodes varint `(run_len, palette_idx)` RLE bytes with strict bounds checking.
///
/// # Errors
///
/// Returns [`BlueprintLoadError`] if the RLE stream is malformed, contains
/// out-of-range palette indices, or decodes to a voxel count other than
/// `expected_count`.
pub fn decode_rle_indices(
    rle: &[u8],
    expected_count: usize,
    palette_len: usize,
) -> Result<Vec<u16>, BlueprintLoadError> {
    let mut out = Vec::with_capacity(expected_count.min(4096));
    let mut cursor = 0usize;
    while cursor < rle.len() {
        let (run_len, next_cursor) = read_varint(rle, cursor)?;
        if run_len == 0 {
            return Err(BlueprintLoadError::RleCorrupt(
                "zero-length RLE run".to_owned(),
            ));
        }
        let (raw_idx, after_idx) = read_varint(rle, next_cursor)?;
        let palette_idx =
            u16::try_from(raw_idx).map_err(|_| BlueprintLoadError::PaletteIndexOutOfBounds {
                index: u16::MAX,
                palette_len,
            })?;
        if usize::from(palette_idx) >= palette_len {
            return Err(BlueprintLoadError::PaletteIndexOutOfBounds {
                index: palette_idx,
                palette_len,
            });
        }
        if out.len().saturating_add(run_len) > expected_count {
            return Err(BlueprintLoadError::VoxelCountMismatch {
                expected: expected_count,
                actual: out.len().saturating_add(run_len),
            });
        }
        out.resize(out.len() + run_len, palette_idx);
        cursor = after_idx;
    }
    if out.len() != expected_count {
        return Err(BlueprintLoadError::VoxelCountMismatch {
            expected: expected_count,
            actual: out.len(),
        });
    }
    Ok(out)
}

fn write_varint(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let byte = value.to_le_bytes()[0] & 0x7f;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn read_varint(bytes: &[u8], mut cursor: usize) -> Result<(usize, usize), BlueprintLoadError> {
    let mut value = 0usize;
    let mut shift = 0u32;
    loop {
        let byte = *bytes
            .get(cursor)
            .ok_or_else(|| BlueprintLoadError::RleCorrupt("truncated varint".to_owned()))?;
        cursor += 1;
        let low = usize::from(byte & 0x7f);
        let shifted = low
            .checked_shl(shift)
            .ok_or_else(|| BlueprintLoadError::RleCorrupt("varint overflow".to_owned()))?;
        value |= shifted;
        if (byte & 0x80) == 0 {
            return Ok((value, cursor));
        }
        shift += 7;
        if shift >= usize::BITS {
            return Err(BlueprintLoadError::RleCorrupt("varint too long".to_owned()));
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::LocalPos;
    use cosmos_core::material::{MaterialRegistry, StaticMaterialEntry};
    use cosmos_core::voxel::MaterialId;

    use super::{
        BLUEPRINT_SCHEMA_VERSION, BlueprintBlockEntity, BlueprintLoadError, COSMOSBP_MAGIC,
        MAX_QR_PAYLOAD_BYTES, PortableBlueprint, TechAge, export_cosmosbp, import_cosmosbp,
    };

    fn registry_from_names(entries: &'static [(MaterialId, &'static str)]) -> MaterialRegistry {
        let base = cosmos_compiled_assets::materials();
        let air_template = base.get(1).expect("material id 1 (air) exists").clone();
        let solid_template = base.get(2).expect("material id 2 (stone) exists").clone();
        let mut all = Vec::with_capacity(entries.len() + 1);
        if entries.iter().all(|&(id, _)| id != 1) {
            all.push(StaticMaterialEntry {
                name: "air",
                id: 1,
                def: air_template,
            });
        }
        all.extend(entries.iter().map(|&(id, name)| StaticMaterialEntry {
            name,
            id,
            def: solid_template.clone(),
        }));
        let leaked: &'static [StaticMaterialEntry] = Box::leak(all.into_boxed_slice());
        MaterialRegistry::from_static_entries(leaked)
    }

    #[test]
    fn cosmosbp_round_trips_across_reordered_material_registries() {
        let sender_registry = registry_from_names(&[(2, "stone"), (3, "iron"), (4, "glass")]);
        let receiver_registry =
            registry_from_names(&[(2, "glass"), (3, "copper"), (4, "stone"), (5, "iron")]);

        let stone_a = sender_registry.id_of("stone").unwrap();
        let iron_a = sender_registry.id_of("iron").unwrap();
        let glass_a = sender_registry.id_of("glass").unwrap();

        let grid = vec![0, stone_a, stone_a, iron_a, 0, glass_a, stone_a, iron_a];
        let blueprint = PortableBlueprint::from_material_grid(
            "Orbital Airlock",
            [7; 32],
            1_700_000_000,
            (2, 2, 2),
            &grid,
            vec![(
                LocalPos::new(1, 0, 1),
                BlueprintBlockEntity {
                    kind: "machine".into(),
                    payload: vec![1, 2, 3],
                },
            )],
            "Compact airlock module",
            vec!["orbital".into(), "airlock".into()],
            TechAge::Space,
        )
        .expect("build blueprint");

        let encoded = blueprint
            .encode_cosmosbp(&sender_registry)
            .expect("encode .cosmosbp");
        assert_eq!(&encoded[..5], COSMOSBP_MAGIC);
        assert_eq!(
            u32::from_le_bytes(encoded[5..9].try_into().unwrap()),
            BLUEPRINT_SCHEMA_VERSION
        );

        let decoded = PortableBlueprint::decode_cosmosbp(&encoded, &receiver_registry)
            .expect("decode with reordered registry");
        let decoded_grid = decoded.decode_material_grid().expect("decode grid");

        let stone_b = receiver_registry.id_of("stone").unwrap();
        let iron_b = receiver_registry.id_of("iron").unwrap();
        let glass_b = receiver_registry.id_of("glass").unwrap();
        assert_eq!(
            decoded_grid,
            vec![0, stone_b, stone_b, iron_b, 0, glass_b, stone_b, iron_b]
        );
        assert_eq!(decoded.name, "Orbital Airlock");
        assert_eq!(decoded.author_pubkey, [7; 32]);
        assert_eq!(decoded.metadata.minimum_age, TechAge::Space);
        assert_eq!(decoded.block_entities.len(), 1);
    }

    #[test]
    fn cosmosbp_rejects_unknown_material_fail_fast() {
        let sender_registry = registry_from_names(&[(2, "stone"), (3, "unobtainium_alloy")]);
        let receiver_registry = registry_from_names(&[(2, "stone")]);

        let alloy = sender_registry.id_of("unobtainium_alloy").unwrap();
        let blueprint = PortableBlueprint::from_material_grid(
            "Exotic Core",
            [1; 32],
            100,
            (1, 1, 1),
            &[alloy],
            Vec::new(),
            "",
            Vec::new(),
            TechAge::Quantum,
        )
        .unwrap();

        let bytes = blueprint.encode_cosmosbp(&sender_registry).unwrap();
        let err = PortableBlueprint::decode_cosmosbp(&bytes, &receiver_registry)
            .expect_err("missing material must fail fast");

        assert!(matches!(
            err,
            BlueprintLoadError::UnknownMaterial { ref name } if name == "unobtainium_alloy"
        ));
    }

    #[test]
    fn compact_blueprint_generates_qr_within_2kb_and_round_trips() {
        let registry = registry_from_names(&[(2, "stone"), (3, "iron")]);
        let grid = vec![2; 16 * 16 * 16];
        let blueprint = PortableBlueprint::from_material_grid(
            "Bunker Slab",
            [9; 32],
            555,
            (16, 16, 16),
            &grid,
            Vec::new(),
            "Solid slab",
            vec!["shelter".into()],
            TechAge::Stone,
        )
        .unwrap();

        let qr_payload = blueprint.encode_qr_payload(&registry).unwrap();
        assert!(qr_payload.len() <= MAX_QR_PAYLOAD_BYTES);

        let qr_matrix = blueprint.generate_qr_matrix(&registry).unwrap();
        assert!(qr_matrix.width > 0);
        assert_eq!(qr_matrix.modules.len(), qr_matrix.width * qr_matrix.width);
        assert_eq!(qr_matrix.payload_bytes, qr_payload.len());

        let restored = PortableBlueprint::decode_qr_payload(&qr_payload, &registry).unwrap();
        assert_eq!(restored.decode_material_grid().unwrap(), grid);
    }

    #[test]
    fn oversized_blueprint_reports_qr_payload_too_large() {
        let registry = registry_from_names(&[(2, "stone"), (3, "iron"), (4, "glass")]);
        let mut state: u32 = 0x1234_5678;
        let grid = (0..(32 * 32 * 16))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                MaterialId::try_from((state % 3) + 2).unwrap()
            })
            .collect::<Vec<_>>();
        let blueprint = PortableBlueprint::from_material_grid(
            "Noisy Lattice",
            [3; 32],
            999,
            (32, 32, 16),
            &grid,
            Vec::new(),
            "High entropy lattice",
            Vec::new(),
            TechAge::Computing,
        )
        .unwrap();

        let err = blueprint
            .encode_qr_payload(&registry)
            .expect_err("high-entropy 8K voxel grid must exceed 2KB QR cap");
        assert!(matches!(
            err,
            BlueprintLoadError::QrPayloadTooLarge {
                max: MAX_QR_PAYLOAD_BYTES,
                ..
            }
        ));
    }

    #[test]
    fn cosmosbp_file_export_and_import_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let registry = registry_from_names(&[(2, "stone"), (3, "wood")]);
        let blueprint = PortableBlueprint::from_material_grid(
            "Cabin Frame",
            [4; 32],
            1234,
            (2, 1, 2),
            &[2, 3, 3, 2],
            Vec::new(),
            "Starter cabin",
            vec!["wood".into()],
            TechAge::Stone,
        )
        .unwrap();

        let exported = export_cosmosbp(&dir.path().join("cabin"), &blueprint, &registry).unwrap();
        assert_eq!(
            exported.extension().and_then(|e| e.to_str()),
            Some("cosmosbp")
        );

        let imported = import_cosmosbp(&exported, &registry).unwrap();
        assert_eq!(imported.name, "Cabin Frame");
        assert_eq!(imported.decode_material_grid().unwrap(), vec![2, 3, 3, 2]);
    }
}
