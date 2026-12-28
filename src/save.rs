use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use cosmos_storage::{
    ChatRecord, ChunkRecord, CreatureRecord, DirtyChunk, MachineRecord, PlayerPubkey, ScriptRecord,
    StorageDatabase, decode_chunk_bundle, encode_chunk_bundle, encode_packed_chunk,
};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;
use zip::ZipWriter;
use zip::write::FileOptions;

use crate::game_mode::GameMode;
use crate::ingame::InGameSession;
use crate::interaction::Blueprint;
/// Placeholder player public key used for local singleplayer saves.
pub const LOCAL_PLAYER_PUBKEY: PlayerPubkey = *b"COSMOS_LOCAL_SINGLEPLAYER_KEY_V1";
/// Maximum number of chat history records persisted in a singleplayer save.
pub const CHAT_HISTORY_LIMIT: usize = 100_000;
/// Default slot name used for the primary singleplayer save directory.
pub const DEFAULT_SAVE_NAME: &str = "singleplayer";
const WORLD_DATABASE_FILE_NAME: &str = "world.redb";
const SAVE_META_FILE_NAME: &str = "meta.toml";
const SAVE_THUMBNAIL_FILE_NAME: &str = "thumbnail.jpg";
const BLUEPRINT_EXTENSION: &str = "toml";

/// Persisted metadata stored alongside a singleplayer world save (`meta.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveMeta {
    /// Human-readable display name of the save slot.
    pub name: String,
    /// Unix timestamp (seconds) when the save was first created.
    pub created: u64,
    /// Unix timestamp (seconds) when the save was last played.
    pub last_played: u64,
    /// Cumulative active play time in seconds.
    pub play_time_seconds: u64,
    /// Deterministic world generation seed.
    pub world_seed: u64,
    /// Active game mode for this save.
    pub game_mode: GameMode,
}

/// Summary information for an existing save slot directory on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveSlotSummary {
    /// Filesystem path to the save slot directory.
    pub save_dir: PathBuf,
    /// Terminal directory name under the save root.
    pub directory_name: String,
    /// Parsed metadata for the save slot.
    pub meta: SaveMeta,
}

/// Blueprint loaded from an exported blueprint file along with its stored name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedBlueprint {
    /// Display name recorded inside the blueprint file.
    pub name: String,
    /// Deserialized voxel blueprint data.
    pub blueprint: Blueprint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredBlueprint {
    pub name: String,
    pub blueprint: Blueprint,
}

/// Complete snapshot of persisted singleplayer state used to resume a session.
#[derive(Debug, Clone)]
pub struct ResumeSnapshot {
    /// World clock saved with the terrain and its moving fragments.
    pub world_tick: u64,
    /// Detached grains and crowns at this tick.
    pub falling: cosmos_core::terrain::FallingTerrain,
    /// Saved player state record.
    pub player: cosmos_storage::PlayerRecord,
    /// Saved chunk records.
    pub chunks: Vec<ChunkRecord>,
    /// World positions of player-placed voxels (for adventure mode break rules).
    pub placed_voxels: Vec<cosmos_core::coord::WorldPos>,
    /// Saved creature state records.
    pub creatures: Vec<CreatureRecord>,
    /// Saved machine state records.
    pub machines: Vec<MachineRecord>,
    /// Saved programmable processor script records.
    pub scripts: Vec<ScriptRecord>,
    /// Saved chat history records.
    pub chat: Vec<ChatRecord>,
}

/// Returns the root directory where Cosmos singleplayer saves are stored.
///
/// # Panics
///
/// Panics if the platform local data directory cannot be resolved.
#[must_use]
pub fn save_root_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("local data directory is unavailable"))
        .join("cosmos")
        .join("saves")
}

/// Returns the directory path for the default singleplayer save slot.
#[must_use]
pub fn default_singleplayer_save_dir() -> PathBuf {
    save_root_dir().join(DEFAULT_SAVE_NAME)
}

/// Returns the root directory where local user blueprints are stored.
///
/// # Panics
///
/// Panics if the platform local data directory cannot be resolved.
#[must_use]
pub fn blueprint_root_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("local data directory is unavailable"))
        .join("cosmos")
        .join("blueprints")
}

/// Returns the sanitized TOML filename for a blueprint named `name`.
#[must_use]
pub fn blueprint_file_name(name: &str) -> String {
    format!(
        "{}.{BLUEPRINT_EXTENSION}",
        sanitize_storage_name(name, "blueprint")
    )
}

/// Returns the full path in the blueprint library for a blueprint named `name`.
#[must_use]
pub fn blueprint_path(name: &str) -> PathBuf {
    blueprint_root_dir().join(blueprint_file_name(name))
}

/// Ensures `path` carries the `.toml` blueprint extension.
#[must_use]
pub fn normalize_blueprint_path(mut path: PathBuf) -> PathBuf {
    if path.extension().and_then(std::ffi::OsStr::to_str) != Some(BLUEPRINT_EXTENSION) {
        path.set_extension(BLUEPRINT_EXTENSION);
    }
    path
}

/// Saves `blueprint` under `name` in the user's blueprint library directory.
///
/// # Errors
///
/// Returns an error if the directory cannot be created, serialization fails, or writing fails.
pub fn save_blueprint(name: &str, blueprint: &Blueprint) -> anyhow::Result<PathBuf> {
    let root = blueprint_root_dir();
    save_blueprint_in(&root, name, blueprint)
}

fn save_blueprint_in(root: &Path, name: &str, blueprint: &Blueprint) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(root)
        .with_context(|| format!("create blueprint root directory {}", root.display()))?;
    let path = root.join(blueprint_file_name(name));
    let source = toml::to_string_pretty(&StoredBlueprint {
        name: name.trim().to_owned(),
        blueprint: blueprint.clone(),
    })
    .context("serialize blueprint")?;
    std::fs::write(&path, source).with_context(|| format!("write blueprint {}", path.display()))?;
    Ok(path)
}

/// Loads a saved blueprint by `name` from the user's blueprint library.
///
/// # Errors
///
/// Returns an error if reading or parsing the blueprint file fails.
pub fn load_blueprint(name: &str) -> anyhow::Result<Blueprint> {
    let path = blueprint_path(name);
    load_blueprint_from_path(&path)
}

/// Exports `blueprint` with display `name` to an arbitrary target `path`.
///
/// # Errors
///
/// Returns an error if creating parent directories, serializing, or writing the file fails.
pub fn export_blueprint(path: &Path, name: &str, blueprint: &Blueprint) -> anyhow::Result<PathBuf> {
    let path = normalize_blueprint_path(path.to_path_buf());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create blueprint export directory {}", parent.display()))?;
    }
    let source = toml::to_string_pretty(&StoredBlueprint {
        name: name.trim().to_owned(),
        blueprint: blueprint.clone(),
    })
    .context("serialize blueprint")?;
    std::fs::write(&path, source)
        .with_context(|| format!("write exported blueprint {}", path.display()))?;
    Ok(path)
}

/// Imports a blueprint file from `path`, returning both its stored name and voxel data.
///
/// # Errors
///
/// Returns an error if reading or parsing the blueprint file fails.
pub fn import_blueprint(path: &Path) -> anyhow::Result<ImportedBlueprint> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("read blueprint import {}", path.display()))?;
    let stored: StoredBlueprint = toml::from_str(&source)
        .with_context(|| format!("parse blueprint import {}", path.display()))?;
    Ok(ImportedBlueprint {
        name: stored.name,
        blueprint: stored.blueprint,
    })
}

fn load_blueprint_from_path(path: &Path) -> anyhow::Result<Blueprint> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("read blueprint {}", path.display()))?;
    let stored: StoredBlueprint =
        toml::from_str(&source).with_context(|| format!("parse blueprint {}", path.display()))?;
    Ok(stored.blueprint)
}

/// Returns the `world.redb` database path inside `save_dir`.
#[must_use]
pub fn world_database_path(save_dir: &Path) -> PathBuf {
    save_dir.join(WORLD_DATABASE_FILE_NAME)
}

/// Returns the `meta.toml` path inside `save_dir`.
#[must_use]
pub fn save_meta_path(save_dir: &Path) -> PathBuf {
    save_dir.join(SAVE_META_FILE_NAME)
}

/// Returns the `thumbnail.jpg` path inside `save_dir`.
#[must_use]
pub fn save_thumbnail_path(save_dir: &Path) -> PathBuf {
    save_dir.join(SAVE_THUMBNAIL_FILE_NAME)
}

/// Returns `true` if `save_dir` contains a singleplayer world database.
#[must_use]
pub fn has_singleplayer_save(save_dir: &Path) -> bool {
    world_database_path(save_dir).exists()
}

/// Lists all valid singleplayer save slots sorted by most recently played first.
///
/// # Errors
///
/// Returns an error if the save root directory cannot be read or a save slot is missing metadata.
pub fn list_save_slots() -> anyhow::Result<Vec<SaveSlotSummary>> {
    let root = save_root_dir();
    list_save_slots_in(&root)
}

fn list_save_slots_in(root: &Path) -> anyhow::Result<Vec<SaveSlotSummary>> {
    std::fs::create_dir_all(root)
        .with_context(|| format!("create save root directory {}", root.display()))?;
    let mut saves = std::fs::read_dir(root)
        .with_context(|| format!("read save root directory {}", root.display()))?
        .map(|entry| {
            let entry = entry.with_context(|| format!("read entry under {}", root.display()))?;
            let file_type = entry
                .file_type()
                .with_context(|| format!("read type for {}", entry.path().display()))?;
            if !file_type.is_dir() {
                return Ok(None);
            }
            let save_dir = entry.path();
            if !world_database_path(&save_dir).exists() {
                return Ok(None);
            }
            let Some(meta) = load_save_meta(&save_dir)? else {
                anyhow::bail!("save slot {} is missing metadata", save_dir.display());
            };
            Ok(Some(SaveSlotSummary {
                directory_name: entry.file_name().to_string_lossy().into_owned(),
                save_dir,
                meta,
            }))
        })
        .collect::<anyhow::Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    saves.sort_by_key(|save| std::cmp::Reverse(save.meta.last_played));
    Ok(saves)
}

/// Allocates a new save slot directory and writes its initial metadata.
///
/// # Errors
///
/// Returns an error if creating the save directory or writing metadata fails.
pub fn create_save_slot(
    requested_name: &str,
    world_seed: u64,
    game_mode: GameMode,
) -> anyhow::Result<PathBuf> {
    let root = save_root_dir();
    create_save_slot_in(&root, requested_name, world_seed, game_mode)
}

fn create_save_slot_in(
    root: &Path,
    requested_name: &str,
    world_seed: u64,
    game_mode: GameMode,
) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(root)
        .with_context(|| format!("create save root directory {}", root.display()))?;
    let directory_name = allocate_directory_name(root, requested_name);
    let save_dir = root.join(&directory_name);
    let meta = SaveMeta::updated(None, requested_name, world_seed, game_mode, Duration::ZERO);
    save_save_meta(&save_dir, &meta)?;
    Ok(save_dir)
}

/// Renames an existing save slot directory and updates its stored display name.
///
/// # Errors
///
/// Returns an error if renaming the directory, reading metadata, or writing metadata fails.
pub fn rename_save_slot(save_dir: &Path, requested_name: &str) -> anyhow::Result<PathBuf> {
    let root = save_root_dir();
    rename_save_slot_in(&root, save_dir, requested_name)
}

fn rename_save_slot_in(
    root: &Path,
    save_dir: &Path,
    requested_name: &str,
) -> anyhow::Result<PathBuf> {
    let current = save_dir
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_else(|| panic!("save path {} has no terminal name", save_dir.display()));
    let next = allocate_directory_name_excluding(root, requested_name, current);
    let renamed_dir = root.join(&next);
    if renamed_dir != save_dir {
        std::fs::rename(save_dir, &renamed_dir).with_context(|| {
            format!(
                "rename save slot {} to {}",
                save_dir.display(),
                renamed_dir.display()
            )
        })?;
    }
    let mut meta = load_save_meta(&renamed_dir)?
        .unwrap_or_else(|| panic!("save slot {} is missing metadata", renamed_dir.display()));
    requested_name.trim().clone_into(&mut meta.name);
    save_save_meta(&renamed_dir, &meta)?;
    Ok(renamed_dir)
}

/// Permanently deletes the save slot directory at `save_dir`.
///
/// # Errors
///
/// Returns an error if removing the directory tree fails.
pub fn delete_save_slot(save_dir: &Path) -> anyhow::Result<()> {
    delete_save_slot_in(save_dir)
}

fn delete_save_slot_in(save_dir: &Path) -> anyhow::Result<()> {
    std::fs::remove_dir_all(save_dir)
        .with_context(|| format!("delete save slot {}", save_dir.display()))
}

/// Picks the next unused default save name (`"Save 1"`, `"Save 2"`, ...).
///
/// # Panics
///
/// Panics if more than `u32::MAX` existing saves occupy consecutive default names.
#[must_use]
pub fn next_default_save_name(existing: &[SaveSlotSummary]) -> String {
    let mut index = 1u32;
    loop {
        let candidate = format!("Save {index}");
        if existing.iter().all(|save| save.meta.name != candidate) {
            return candidate;
        }
        index = index
            .checked_add(1)
            .expect("save name index overflowed u32");
    }
}

/// Formats a Unix timestamp (seconds) as a localized date/time string.
#[must_use]
pub fn format_last_played(timestamp: u64) -> String {
    crate::i18n::format_local_timestamp(timestamp)
}

/// Formats an elapsed duration in seconds into a compact human-readable string.
#[must_use]
pub fn format_play_time(seconds: u64) -> String {
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let remaining_seconds = seconds % 60;
    if hours > 0 {
        format!("{hours}h {minutes}m")
    } else if minutes > 0 {
        format!("{minutes}m {remaining_seconds}s")
    } else {
        format!("{remaining_seconds}s")
    }
}

/// Returns the sanitized `.zip` archive filename for a save named `name`.
#[must_use]
pub fn archive_file_name(name: &str) -> String {
    format!("{}.zip", sanitize_storage_name(name, "save"))
}

/// Ensures `path` carries the `.zip` archive extension.
#[must_use]
pub fn normalize_archive_path(mut path: PathBuf) -> PathBuf {
    if path.extension().and_then(std::ffi::OsStr::to_str) != Some("zip") {
        path.set_extension("zip");
    }
    path
}

/// Exports `save_dir` (metadata, world database, and optional thumbnail) to a zip archive.
///
/// # Errors
///
/// Returns an error if reading save files, creating the archive, or writing zip entries fails.
///
/// # Panics
///
/// Panics if the world database file inside `save_dir` does not exist.
pub fn export_save_slot(save_dir: &Path, archive_path: &Path) -> anyhow::Result<()> {
    let Some(_meta) = load_save_meta(save_dir)? else {
        anyhow::bail!("save slot {} is missing metadata", save_dir.display());
    };
    let world_path = world_database_path(save_dir);
    assert!(
        world_path.exists(),
        "save slot {} is missing world database",
        save_dir.display()
    );
    if let Some(parent) = archive_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create archive parent directory {}", parent.display()))?;
    }
    let file = File::create(archive_path)
        .with_context(|| format!("create save archive {}", archive_path.display()))?;
    let mut archive = ZipWriter::new(file);
    let options = FileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    write_archive_entry(
        &mut archive,
        SAVE_META_FILE_NAME,
        &std::fs::read(save_meta_path(save_dir))
            .with_context(|| format!("read save metadata {}", save_dir.display()))?,
        options,
    )?;
    write_archive_entry(
        &mut archive,
        WORLD_DATABASE_FILE_NAME,
        &std::fs::read(&world_path)
            .with_context(|| format!("read save database {}", world_path.display()))?,
        options,
    )?;
    let thumbnail_path = save_thumbnail_path(save_dir);
    if thumbnail_path.exists() {
        write_archive_entry(
            &mut archive,
            SAVE_THUMBNAIL_FILE_NAME,
            &std::fs::read(&thumbnail_path)
                .with_context(|| format!("read save thumbnail {}", thumbnail_path.display()))?,
            options,
        )?;
    }
    archive.finish().context("finish save archive")?;
    Ok(())
}

/// Imports a save archive into a newly allocated save slot under [`save_root_dir`].
///
/// # Errors
///
/// Returns an error if reading the archive, parsing metadata, or writing slot files fails.
pub fn import_save_slot(archive_path: &Path) -> anyhow::Result<PathBuf> {
    let root = save_root_dir();
    std::fs::create_dir_all(&root)
        .with_context(|| format!("create save root directory {}", root.display()))?;
    import_save_slot_into(&root, archive_path)
}

/// Persists the current singleplayer `session` and accumulated `elapsed` play time to `save_dir`.
///
/// # Errors
///
/// Returns an error if opening the save database, writing records, or updating metadata fails.
pub fn save_singleplayer_session(
    save_dir: &Path,
    session: &InGameSession,
    elapsed: Duration,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("create save directory {}", save_dir.display()))?;
    let database_path = world_database_path(save_dir);
    let storage = StorageDatabase::open(&database_path)
        .with_context(|| format!("open save database {}", database_path.display()))?;
    let world = session.world();
    let resident = world
        .voxels()
        .iter_chunks()
        .map(|(_, chunk)| encode_chunk_bundle(chunk, None));
    let unloaded = world
        .unloaded_chunks()
        .iter()
        .filter(|(coord, _)| world.voxels().get_chunk(**coord).is_none())
        .map(|(&coord, chunk)| encode_packed_chunk(coord, std::sync::Arc::clone(chunk), None));
    let chunks = resident
        .chain(unloaded)
        .map(|record| record.map(|record| DirtyChunk { record }))
        .collect::<Result<Vec<_>, _>>()
        .context("encode saved terrain")?;
    storage.write_terrain(
        session.world_tick(),
        &chunks,
        &session.snapshot_placed_voxels(),
        session.simulation().terrain.motion(),
        0,
    )?;
    storage.write_player(LOCAL_PLAYER_PUBKEY, &session.snapshot_player_record())?;
    storage.replace_creatures(&session.snapshot_creature_records())?;
    storage.replace_machines(&session.snapshot_machine_records())?;
    storage.replace_scripts(&session.snapshot_script_records())?;
    storage.replace_chat_history(&snapshot_chat_records(session))?;
    let prior = load_save_meta(save_dir)?;
    let save_name = prior.as_ref().map_or_else(
        || {
            save_dir
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or(DEFAULT_SAVE_NAME)
                .to_owned()
        },
        |meta| meta.name.clone(),
    );
    let meta = SaveMeta::updated(
        prior.as_ref(),
        &save_name,
        session.active_planet().seed,
        session.game_mode(),
        elapsed,
    );
    save_save_meta(save_dir, &meta)?;
    Ok(())
}

/// Loads a [`ResumeSnapshot`] from `save_dir`, returning `None` if no save exists yet.
///
/// # Errors
///
/// Returns an error if opening or querying the save database fails.
pub fn load_singleplayer_snapshot(save_dir: &Path) -> anyhow::Result<Option<ResumeSnapshot>> {
    if !has_singleplayer_save(save_dir) {
        return Ok(None);
    }
    let database_path = world_database_path(save_dir);
    let storage = StorageDatabase::open(&database_path)
        .with_context(|| format!("open save database {}", database_path.display()))?;
    let Some(player) = storage.load_player(LOCAL_PLAYER_PUBKEY)? else {
        return Ok(None);
    };
    Ok(Some(ResumeSnapshot {
        world_tick: storage.world_tick()?,
        falling: storage.load_falling_terrain()?,
        player,
        chunks: storage.load_chunks()?,
        placed_voxels: storage.load_placed_voxels()?,
        creatures: storage.load_creatures()?,
        machines: storage.load_machines()?,
        scripts: storage
            .load_scripts()?
            .into_iter()
            .map(|(_, record)| record)
            .collect(),
        chat: storage.load_chat_history(CHAT_HISTORY_LIMIT)?,
    }))
}

impl ResumeSnapshot {
    /// Decodes and inserts all saved chunks into `world`.
    ///
    /// # Errors
    ///
    /// Returns an error if any saved chunk bundle fails to decode.
    pub fn restore_world(&self, world: &mut cosmos_planet::GameWorld) -> anyhow::Result<()> {
        for record in &self.chunks {
            let bundle = decode_chunk_bundle(record).context("decode saved chunk")?;
            world.insert_saved_chunk(bundle.chunk);
        }
        Ok(())
    }

    /// Restores player, placed voxels, chat, creatures, machines, and scripts into `session`.
    pub fn restore_session(&self, session: &mut InGameSession) {
        session.set_world_tick(self.world_tick);
        session
            .simulation_mut()
            .terrain
            .restore(self.falling.clone());
        session.restore_player_record(self.player.clone());
        session.restore_placed_voxels(&self.placed_voxels);
        session.restore_chat_records(&self.chat);
        session.restore_creature_records(&self.creatures);
        session.restore_machine_records(&self.machines);
        session.restore_script_records(&self.scripts);
    }
}

impl SaveMeta {
    /// Builds updated metadata from an optional prior record and current session parameters.
    #[must_use]
    pub fn updated(
        previous: Option<&Self>,
        name: &str,
        world_seed: u64,
        game_mode: GameMode,
        elapsed: Duration,
    ) -> Self {
        let now = unix_timestamp_now();
        let elapsed_seconds = elapsed.as_secs();
        let created = previous.map_or(now, |meta| meta.created);
        let play_time_seconds = previous.map_or(elapsed_seconds, |meta| {
            meta.play_time_seconds.saturating_add(elapsed_seconds)
        });
        Self {
            name: name.to_owned(),
            created,
            last_played: now,
            play_time_seconds,
            world_seed,
            game_mode,
        }
    }
}

/// Loads `meta.toml` from `save_dir`, returning `None` if the file does not exist.
///
/// # Errors
///
/// Returns an error if reading or parsing `meta.toml` fails.
pub fn load_save_meta(save_dir: &Path) -> anyhow::Result<Option<SaveMeta>> {
    let path = save_meta_path(save_dir);
    if !path.exists() {
        return Ok(None);
    }
    let source = std::fs::read_to_string(&path)
        .with_context(|| format!("read save metadata {}", path.display()))?;
    let meta = toml::from_str(&source)
        .with_context(|| format!("parse save metadata {}", path.display()))?;
    Ok(Some(meta))
}

/// Writes `meta` to `meta.toml` inside `save_dir`.
///
/// # Errors
///
/// Returns an error if creating the directory, serializing metadata, or writing the file fails.
pub fn save_save_meta(save_dir: &Path, meta: &SaveMeta) -> anyhow::Result<()> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("create save directory {}", save_dir.display()))?;
    let path = save_meta_path(save_dir);
    let source = toml::to_string_pretty(meta).context("serialize save metadata")?;
    std::fs::write(&path, source).with_context(|| format!("write save metadata {}", path.display()))
}

/// Writes raw `jpeg_bytes` to `thumbnail.jpg` inside `save_dir`.
///
/// # Errors
///
/// Returns an error if creating the directory or writing the thumbnail file fails.
pub fn save_thumbnail_jpeg(save_dir: &Path, jpeg_bytes: &[u8]) -> anyhow::Result<()> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("create save directory {}", save_dir.display()))?;
    let path = save_thumbnail_path(save_dir);
    std::fs::write(&path, jpeg_bytes)
        .with_context(|| format!("write save thumbnail {}", path.display()))
}

fn write_archive_entry(
    archive: &mut ZipWriter<File>,
    file_name: &str,
    bytes: &[u8],
    options: FileOptions,
) -> anyhow::Result<()> {
    archive
        .start_file(file_name, options)
        .with_context(|| format!("start archive entry {file_name}"))?;
    archive
        .write_all(bytes)
        .with_context(|| format!("write archive entry {file_name}"))
}

fn import_save_slot_into(root: &Path, archive_path: &Path) -> anyhow::Result<PathBuf> {
    let file = File::open(archive_path)
        .with_context(|| format!("open save archive {}", archive_path.display()))?;
    let mut archive =
        ZipArchive::new(file).with_context(|| format!("parse {}", archive_path.display()))?;
    let mut world_bytes = None;
    let mut meta: Option<SaveMeta> = None;
    let mut thumbnail_bytes = None;
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .with_context(|| format!("read archive entry {index}"))?;
        assert!(
            !entry.is_dir(),
            "save archive {} contains directory entry {}",
            archive_path.display(),
            entry.name()
        );
        let mut bytes = Vec::new();
        entry
            .read_to_end(&mut bytes)
            .with_context(|| format!("read archive entry {}", entry.name()))?;
        match entry.name() {
            SAVE_META_FILE_NAME => {
                assert!(meta.is_none(), "save archive contains duplicate metadata");
                meta = Some(
                    toml::from_str(
                        std::str::from_utf8(&bytes)
                            .with_context(|| format!("decode archive metadata {}", entry.name()))?,
                    )
                    .with_context(|| format!("parse archive metadata {}", entry.name()))?,
                );
            }
            WORLD_DATABASE_FILE_NAME => {
                assert!(
                    world_bytes.is_none(),
                    "save archive contains duplicate world database"
                );
                world_bytes = Some(bytes);
            }
            SAVE_THUMBNAIL_FILE_NAME => {
                assert!(
                    thumbnail_bytes.is_none(),
                    "save archive contains duplicate thumbnail"
                );
                thumbnail_bytes = Some(bytes);
            }
            name => panic!("save archive contains unsupported entry {name}"),
        }
    }
    let meta = meta.unwrap_or_else(|| panic!("save archive is missing metadata"));
    let world_bytes = world_bytes.unwrap_or_else(|| panic!("save archive is missing world data"));
    let directory_name = allocate_directory_name(root, &meta.name);
    let save_dir = root.join(directory_name);
    std::fs::create_dir_all(&save_dir)
        .with_context(|| format!("create imported save directory {}", save_dir.display()))?;
    save_save_meta(&save_dir, &meta)?;
    std::fs::write(world_database_path(&save_dir), world_bytes)
        .with_context(|| format!("write imported save database {}", save_dir.display()))?;
    if let Some(thumbnail_bytes) = thumbnail_bytes {
        std::fs::write(save_thumbnail_path(&save_dir), thumbnail_bytes)
            .with_context(|| format!("write imported save thumbnail {}", save_dir.display()))?;
    }
    Ok(save_dir)
}

fn snapshot_chat_records(session: &InGameSession) -> Vec<ChatRecord> {
    session
        .chat()
        .history()
        .iter()
        .enumerate()
        .map(|(index, entry)| ChatRecord {
            unix_ms: u64::try_from(index).expect("chat history length overflowed u64"),
            sender_pubkey: LOCAL_PLAYER_PUBKEY,
            sender_name: entry.sender.clone(),
            content: entry.content.clone(),
        })
        .collect()
}

fn unix_timestamp_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time is before unix epoch")
        .as_secs()
}

fn allocate_directory_name(root: &Path, requested_name: &str) -> String {
    allocate_directory_name_excluding(root, requested_name, "")
}

fn allocate_directory_name_excluding(root: &Path, requested_name: &str, current: &str) -> String {
    let base = sanitize_storage_name(requested_name, "save");
    for suffix in 0u32.. {
        let candidate = if suffix == 0 {
            base.clone()
        } else {
            format!("{base}-{suffix}")
        };
        if candidate == current || !root.join(&candidate).exists() {
            return candidate;
        }
    }
    panic!("exhausted save slot directory names for {requested_name}");
}

fn sanitize_storage_name(requested_name: &str, kind: &str) -> String {
    let trimmed = requested_name.trim();
    assert!(!trimmed.is_empty(), "{kind} name must not be empty");
    let mut slug = String::new();
    let mut previous_dash = false;
    for character in trimmed.chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
            previous_dash = false;
        } else if !previous_dash {
            slug.push('-');
            previous_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_owned();
    assert!(
        !slug.is_empty(),
        "{kind} name {requested_name:?} has no valid path characters"
    );
    slug
}

#[cfg(test)]
mod tests {
    use cosmos_script::compile_wasm_component;
    use std::fs::File;
    use std::io::Write;
    use tempfile::tempdir;
    use zip::ZipWriter;
    use zip::write::FileOptions;

    use super::{
        DEFAULT_SAVE_NAME, create_save_slot_in, delete_save_slot_in, export_save_slot,
        import_save_slot_into, list_save_slots_in, load_save_meta, load_singleplayer_snapshot,
        rename_save_slot_in, save_meta_path, save_save_meta, save_singleplayer_session,
        save_thumbnail_jpeg, save_thumbnail_path, world_database_path,
    };
    use crate::game_mode::GameMode;
    use crate::ingame::InGameSession;
    use crate::interaction::{Blueprint, BlueprintVoxel};
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::coord::LocalPos;
    use cosmos_core::direction::Direction;
    use cosmos_planet::{GameWorld, SpawnArea};

    #[test]
    fn singleplayer_save_round_trips_world_player_chat_and_creatures() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let moved = session.move_player(Direction::PosX) || session.move_player(Direction::NegX);
        assert!(moved, "player should be able to move before saving");
        session.open_chat();
        session.chat_mut().draft_mut().push_str("persistent hello");
        assert!(session.submit_chat("player-local"));
        let _ = session.tick_world();
        assert!(session.creature_count() > 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        let meta = load_save_meta(&save_dir)
            .expect("load save meta")
            .expect("saved metadata");

        assert_eq!(snapshot.player.position, session.player_position());
        assert_eq!(snapshot.player.inventory, *session.inventory());
        assert_eq!(
            snapshot.player.body.head.health.to_bits(),
            f32::from(session.player_body_parts().head.health).to_bits()
        );
        assert_eq!(snapshot.player.achievements.unlocked.len(), 0);
        assert_ne!(snapshot.chunks.len(), 0);
        assert_eq!(snapshot.chat.len(), 1);
        assert_eq!(snapshot.creatures.len(), session.creature_count());
        assert_eq!(meta.name, DEFAULT_SAVE_NAME);
        assert_eq!(meta.world_seed, active_planet.seed);
        assert_eq!(meta.game_mode, GameMode::Survival);
        assert_eq!(meta.play_time_seconds, 5);
        assert!(world_database_path(&save_dir).exists());
        assert!(save_meta_path(&save_dir).exists());

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        snapshot.restore_session(&mut restored);

        assert_eq!(restored.player_position(), session.player_position());
        assert_eq!(restored.inventory(), session.inventory());
        assert_eq!(restored.player_body_parts(), session.player_body_parts());
        assert_eq!(restored.progress(), session.progress());
        assert_eq!(restored.chat().history(), session.chat().history());
        assert_eq!(restored.creature_count(), session.creature_count());
    }

    #[test]
    fn singleplayer_save_round_trips_adventure_placed_voxels() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Adventure,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let support_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 1,
            z: session.player_position().z,
        };
        let placed_pos = cosmos_core::coord::WorldPos {
            x: support_pos.x + 1,
            y: support_pos.y,
            z: support_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            support_pos,
            cosmos_core::voxel::Voxel::solid(active_planet.surface_material),
        );
        let _ = session
            .world_mut()
            .set_voxel_lazy(placed_pos, cosmos_core::voxel::Voxel::VACUUM);
        session.apply_probe(crate::ingame::InteractionProbeResult {
            hit: Some(crate::ingame::InteractionTarget {
                hit: support_pos,
                place: placed_pos,
                face: Direction::PosX,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());
        let _ = session.tick_world();

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(1))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.placed_voxels, vec![placed_pos]);

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Adventure,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        snapshot.restore_session(&mut restored);
        restored.apply_probe(crate::ingame::InteractionProbeResult {
            hit: Some(crate::ingame::InteractionTarget {
                hit: placed_pos,
                place: cosmos_core::coord::WorldPos {
                    x: placed_pos.x + 1,
                    y: placed_pos.y,
                    z: placed_pos.z,
                },
                face: Direction::PosX,
                material: restored.world().voxels().get_voxel(placed_pos).material,
            }),
        });

        assert!(restored.break_target());
        assert_eq!(restored.world().voxels().get_voxel(placed_pos).material, 0);
    }

    fn new_test_session(game_mode: GameMode) -> InGameSession {
        let planets = compiled_assets::planets();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets,
            compiled_assets::biomes(),
            compiled_assets::vegetation(),
            compiled_assets::pois(),
            compiled_assets::creatures(),
            compiled_assets::behaviors(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        InGameSession::new(
            world,
            active_planet,
            game_mode,
            compiled_assets::items(),
            compiled_assets::materials(),
            compiled_assets::machines(),
            compiled_assets::recipes(),
            compiled_assets::achievements(),
        )
    }

    fn restore_test_session(
        snapshot: &super::ResumeSnapshot,
        game_mode: GameMode,
    ) -> InGameSession {
        let planets = compiled_assets::planets();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut restored_world = GameWorld::new(
            planets,
            compiled_assets::biomes(),
            compiled_assets::vegetation(),
            compiled_assets::pois(),
            compiled_assets::creatures(),
            compiled_assets::behaviors(),
        );
        restored_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        InGameSession::new(
            restored_world,
            active_planet,
            game_mode,
            compiled_assets::items(),
            compiled_assets::materials(),
            compiled_assets::machines(),
            compiled_assets::recipes(),
            compiled_assets::achievements(),
        )
    }

    #[test]
    fn singleplayer_save_round_trips_running_python_script_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let materials = compiled_assets::materials();
        let mut session = new_test_session(GameMode::Survival);
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let target_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let source = "def tick():\n    actuator.builder_place(1, 0, 0, 4)\n    display.print('save-restore-ok')\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 1,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            disk_pages: Vec::new(),
            running: true,
        }]);
        assert_eq!(session.world().voxels().get_voxel(target_pos).material, 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(
            snapshot.scripts[0],
            cosmos_storage::ScriptRecord {
                id: 1,
                pos: processor_pos,
                chip: cosmos_core::script::ComputeChip::SiliconControl,
                editor_buffer: source.as_bytes().to_vec(),
                program: cosmos_core::script::ScriptProgram::Python(
                    cosmos_core::script::PythonSource {
                        source_text: source.into(),
                    },
                ),
                disk_pages: Vec::new(),
                running: true,
            }
        );

        let mut restored = restore_test_session(&snapshot, GameMode::Survival);
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "save-restore-ok"
            )
        }));
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target_pos && *material == 4
            )
        }));
        assert_eq!(restored.world().voxels().get_voxel(target_pos).material, 4);
    }

    #[test]
    fn singleplayer_save_round_trips_python_script_disk_pages() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let source = "def tick():\n    disk.write(9, b'ore')\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 4,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            disk_pages: Vec::new(),
            running: true,
        }]);

        let _ = session.tick_world();
        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(
            snapshot.scripts[0].disk_pages,
            vec![cosmos_storage::ScriptDiskPageRecord {
                addr: 9,
                data: b"ore".to_vec(),
            }]
        );

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
    }

    #[test]
    fn singleplayer_save_round_trips_running_wasm_script_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let materials = compiled_assets::materials();
        let mut session = new_test_session(GameMode::Survival);
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let target_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let editor_buffer = r#"(module
            (import "cosmos:processor/actuator@0.1.0" "builder-place" (func $builder_place (param i32 i32 i32 i32)))
            (import "cosmos:processor/display@0.1.0" "print" (func $display_print (param i32 i32)))
            (memory (export "memory") 1)
            (data (i32.const 0) "wasm-save-restore-ok")
            (func (export "tick")
                i32.const 1
                i32.const 0
                i32.const 0
                i32.const 5
                call $builder_place
                i32.const 0
                i32.const 20
                call $display_print)
        )"#;
        let component_bytes =
            compile_wasm_component(editor_buffer).expect("compile test wasm component");
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 2,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::CryoCompute,
            editor_buffer: editor_buffer.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Wasm(cosmos_core::script::WasmComponent {
                component_bytes: component_bytes.clone(),
            }),
            disk_pages: Vec::new(),
            running: true,
        }]);
        assert_eq!(session.world().voxels().get_voxel(target_pos).material, 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(snapshot.scripts[0].id, 2);
        assert_eq!(snapshot.scripts[0].pos, processor_pos);
        assert_eq!(
            snapshot.scripts[0].chip,
            cosmos_core::script::ComputeChip::CryoCompute
        );
        assert_eq!(
            snapshot.scripts[0].editor_buffer,
            editor_buffer.as_bytes().to_vec()
        );
        assert_eq!(
            snapshot.scripts[0].program,
            cosmos_core::script::ScriptProgram::Wasm(cosmos_core::script::WasmComponent {
                component_bytes,
            })
        );
        assert!(snapshot.scripts[0].running);

        let mut restored = restore_test_session(&snapshot, GameMode::Survival);
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "wasm-save-restore-ok"
            )
        }));
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target_pos && *material == 5
            )
        }));
        let poured = restored.world().voxels().get_voxel(target_pos);
        assert_eq!(poured.material, 0);
        assert_eq!(poured.fluid_type, materials.id_of("water").unwrap());
        assert_eq!(poured.fluid_level, u8::MAX);
    }

    #[test]
    fn singleplayer_save_round_trips_machine_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let mut session = new_test_session(GameMode::Survival);
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let furnace_material = materials.id_of("furnace").expect("furnace material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let machine_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel::solid(processor_material),
        );
        let _ = session.world_mut().set_voxel_lazy(
            machine_pos,
            cosmos_core::voxel::Voxel::solid(furnace_material).with_temperature_kelvin(950.0),
        );
        session.restore_machine_records(&[cosmos_storage::MachineRecord {
            pos: machine_pos,
            material: furnace_material,
            recipe: Some(0),
            progress: 77,
            input_buffer: vec![cosmos_core::item::ItemStack {
                item: items
                    .item_for_material(materials.id_of("iron_ore").expect("iron_ore material"))
                    .expect("iron ore item"),
                count: 1,
                durability: None,
            }],
            output_buffer: Vec::new(),
            powered: true,
            temperature: 950,
        }]);
        let source = "def tick():\n    display.print(machine_io.status(1, 0, 0))\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 3,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            disk_pages: Vec::new(),
            running: true,
        }]);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.machines.len(), 2);
        assert!(snapshot.machines.iter().any(|machine| {
            machine.pos == machine_pos
                && machine.recipe == Some(0)
                && machine.progress == 77
                && machine.temperature == 950
        }));

        let mut restored = restore_test_session(&snapshot, GameMode::Survival);
        restored.restore_machine_records(&snapshot.machines);
        restored.restore_script_records(&snapshot.scripts);

        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "working"
            )
        }));
    }

    #[test]
    fn save_slot_export_import_round_trips_world_meta_and_thumbnail() {
        let dir = tempdir().expect("tempdir");
        let export_root = dir.path().join("export-root");
        let import_root = dir.path().join("import-root");
        let save_dir = export_root.join("alpha-save");
        std::fs::create_dir_all(&save_dir).expect("create save dir");
        let meta = super::SaveMeta {
            name: "Alpha Save".into(),
            created: 11,
            last_played: 22,
            play_time_seconds: 33,
            world_seed: 44,
            game_mode: GameMode::Adventure,
        };
        save_save_meta(&save_dir, &meta).expect("write meta");
        std::fs::write(world_database_path(&save_dir), b"world-bytes").expect("write world");
        std::fs::write(save_thumbnail_path(&save_dir), b"thumbnail-bytes")
            .expect("write thumbnail");

        let archive_path = dir.path().join("alpha-save.zip");
        export_save_slot(&save_dir, &archive_path).expect("export save");
        let imported_dir = import_save_slot_into(&import_root, &archive_path).expect("import save");

        let imported_meta = load_save_meta(&imported_dir)
            .expect("load imported meta")
            .expect("imported meta exists");
        assert_eq!(imported_meta, meta);
        assert_eq!(
            std::fs::read(world_database_path(&imported_dir)).expect("read imported world"),
            b"world-bytes"
        );
        assert_eq!(
            std::fs::read(save_thumbnail_path(&imported_dir)).expect("read imported thumbnail"),
            b"thumbnail-bytes"
        );
    }

    #[test]
    fn import_save_slot_rejects_unknown_archive_entries() {
        let dir = tempdir().expect("tempdir");
        let archive_path = dir.path().join("bad-save.zip");
        let file = File::create(&archive_path).expect("create archive");
        let mut archive = ZipWriter::new(file);
        archive
            .start_file("rogue.bin", FileOptions::default())
            .expect("start rogue entry");
        archive.write_all(b"rogue").expect("write rogue entry");
        archive.finish().expect("finish archive");

        let result = std::panic::catch_unwind(|| {
            import_save_slot_into(dir.path(), &archive_path).expect("archive should fail");
        });
        assert!(result.is_err());
    }

    #[test]
    fn create_rename_delete_save_slot_round_trips_metadata() {
        let dir = tempdir().expect("tempdir");
        let save_dir = create_save_slot_in(dir.path(), "Alpha Save", 17, GameMode::Creative)
            .expect("create save slot");
        assert_eq!(
            save_dir.file_name().and_then(std::ffi::OsStr::to_str),
            Some("alpha-save")
        );

        let meta = load_save_meta(&save_dir)
            .expect("load created meta")
            .expect("created meta exists");
        assert_eq!(meta.name, "Alpha Save");
        assert_eq!(meta.world_seed, 17);
        assert_eq!(meta.game_mode, GameMode::Creative);

        std::fs::write(world_database_path(&save_dir), b"world").expect("write world");
        save_thumbnail_jpeg(&save_dir, b"jpeg").expect("write thumbnail");
        let renamed_dir =
            rename_save_slot_in(dir.path(), &save_dir, "Beta Save").expect("rename save slot");
        assert_eq!(
            renamed_dir.file_name().and_then(std::ffi::OsStr::to_str),
            Some("beta-save")
        );
        assert_eq!(
            load_save_meta(&renamed_dir)
                .expect("load renamed meta")
                .expect("renamed meta exists")
                .name,
            "Beta Save"
        );
        assert_eq!(
            std::fs::read(world_database_path(&renamed_dir)).expect("read renamed world"),
            b"world"
        );
        assert_eq!(
            std::fs::read(save_thumbnail_path(&renamed_dir)).expect("read renamed thumbnail"),
            b"jpeg"
        );

        delete_save_slot_in(&renamed_dir).expect("delete save slot");
        assert!(!renamed_dir.exists());
    }

    #[test]
    fn list_save_slots_sorts_last_played_and_ignores_non_save_dirs() {
        let dir = tempdir().expect("tempdir");
        let older_dir =
            create_save_slot_in(dir.path(), "Older Save", 1, GameMode::Survival).expect("older");
        let newer_dir =
            create_save_slot_in(dir.path(), "Newer Save", 2, GameMode::Adventure).expect("newer");
        std::fs::write(world_database_path(&older_dir), b"older").expect("write older world");
        std::fs::write(world_database_path(&newer_dir), b"newer").expect("write newer world");
        std::fs::create_dir_all(dir.path().join("notes")).expect("create noise dir");
        save_save_meta(
            &older_dir,
            &super::SaveMeta {
                name: "Older Save".into(),
                created: 1,
                last_played: 10,
                play_time_seconds: 5,
                world_seed: 1,
                game_mode: GameMode::Survival,
            },
        )
        .expect("rewrite older meta");
        save_save_meta(
            &newer_dir,
            &super::SaveMeta {
                name: "Newer Save".into(),
                created: 2,
                last_played: 20,
                play_time_seconds: 6,
                world_seed: 2,
                game_mode: GameMode::Adventure,
            },
        )
        .expect("rewrite newer meta");

        let saves = list_save_slots_in(dir.path()).expect("list save slots");
        assert_eq!(saves.len(), 2);
        assert_eq!(saves[0].meta.name, "Newer Save");
        assert_eq!(saves[1].meta.name, "Older Save");
    }

    #[test]
    fn blueprints_round_trip_inside_custom_root() {
        let dir = tempdir().expect("tempdir");
        let blueprint = Blueprint::new(
            [2, 1, 1],
            vec![BlueprintVoxel {
                local: LocalPos::new(1, 0, 0),
                material: 7,
            }],
        );

        let path =
            super::save_blueprint_in(dir.path(), "Assembler Wing", &blueprint).expect("save");
        assert_eq!(
            path.file_name().and_then(std::ffi::OsStr::to_str),
            Some("assembler-wing.toml")
        );

        let loaded = super::load_blueprint_from_path(&path).expect("load blueprint");
        assert_eq!(loaded, blueprint);

        let exported =
            super::export_blueprint(&dir.path().join("shared"), "Assembler Wing", &blueprint)
                .expect("export blueprint");
        assert_eq!(
            exported.file_name().and_then(std::ffi::OsStr::to_str),
            Some("shared.toml")
        );
        let imported = super::import_blueprint(&exported).expect("import blueprint");
        assert_eq!(imported.name, "Assembler Wing");
        assert_eq!(imported.blueprint, blueprint);
    }
}
