use thiserror::Error;

/// Typed errors for database schema versioning and migration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SchemaError {
    /// The database schema version is newer than this binary supports.
    #[error("database schema version {found} is newer than supported version {supported}")]
    SchemaTooNew {
        /// Version found in `META_TABLE`.
        found: u32,
        /// Highest schema version supported by this build.
        supported: u32,
    },

    /// An existing non-empty database is missing `META_TABLE` or `"schema_version"`.
    #[error("database is missing schema version metadata")]
    SchemaMissing,

    /// The stored schema version is zero or has no registered migration path.
    #[error("unsupported database schema version {found} (current {supported})")]
    UnsupportedVersion {
        /// Unrecognized version found in `META_TABLE`.
        found: u32,
        /// Current supported version.
        supported: u32,
    },

    /// A metadata entry in `META_TABLE` has an unexpected byte representation.
    #[error("corrupt metadata entry for key '{key}': {reason}")]
    CorruptMeta {
        /// Metadata key name.
        key: String,
        /// Reason decoding failed.
        reason: String,
    },

    /// A schema migration step failed.
    #[error("schema migration v{from} -> v{to} failed: {reason}")]
    MigrationFailed {
        /// Source schema version.
        from: u32,
        /// Target schema version.
        to: u32,
        /// Underlying failure details.
        reason: String,
    },
}

/// Typed errors for chunk RLE + zstd encoding and decoding.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodecError {
    /// An RLE stream was truncated, malformed, or exceeded expected element bounds.
    #[error("invalid RLE stream: {0}")]
    InvalidRle(String),

    /// Zstd compression or decompression failed.
    #[error("zstd codec error: {0}")]
    Zstd(String),

    /// Decompressed chunk payload exceeded the safety cap.
    #[error("decompressed chunk payload exceeded {limit} bytes")]
    DecompressedTooLarge {
        /// Maximum allowed decompressed byte length.
        limit: usize,
    },

    /// Bitcode payload decoding failed.
    #[error("bitcode payload decode failed: {0}")]
    BitcodeDecode(String),

    /// Decoded array length did not match `CHUNK_VOLUME`.
    #[error("chunk field '{field}' length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Field name.
        field: &'static str,
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements decoded.
        actual: usize,
    },
}

/// Top-level error returned by `cosmos-storage` operations.
#[derive(Debug, Error)]
pub enum StorageError {
    /// Schema validation or migration failed.
    #[error(transparent)]
    Schema(#[from] SchemaError),

    /// Chunk compression or decompression failed.
    #[error(transparent)]
    Codec(#[from] CodecError),

    /// Underlying `redb` storage error.
    #[error("redb error: {0}")]
    Redb(String),

    /// Underlying IO or background task error.
    #[error("storage IO error: {0}")]
    Io(String),

    /// Bitcode record encoding/decoding error.
    #[error("record serialization error: {0}")]
    Serialization(String),
}

impl StorageError {
    /// Returns the underlying [`SchemaError`] if this error was a schema failure.
    #[must_use]
    pub const fn as_schema(&self) -> Option<&SchemaError> {
        match self {
            Self::Schema(err) => Some(err),
            _ => None,
        }
    }
}

impl From<redb::Error> for StorageError {
    fn from(err: redb::Error) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<redb::DatabaseError> for StorageError {
    fn from(err: redb::DatabaseError) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<redb::TransactionError> for StorageError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<redb::TableError> for StorageError {
    fn from(err: redb::TableError) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<redb::StorageError> for StorageError {
    fn from(err: redb::StorageError) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<redb::CommitError> for StorageError {
    fn from(err: redb::CommitError) -> Self {
        Self::Redb(err.to_string())
    }
}

impl From<bitcode::Error> for StorageError {
    fn from(err: bitcode::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}

impl From<std::io::Error> for StorageError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}
