//! Core domain types, SI physical units, deterministic RNG, and content
//! schemas shared across Cosmos crates.

/// Achievement definitions and registry.
pub mod achievement;
/// Actor identifiers, positions, velocities, and network snapshots.
pub mod actor;
/// Voxel behavioral properties (fluid, granular, combustion, thermal, structural).
pub mod behavior;
/// Biome definitions and selection registry.
pub mod biome;
/// World, chunk, and local voxel coordinate types and conversions.
pub mod coord;
/// Creature morphology, genetics, ecology, and AI definitions.
pub mod creature;
/// Crop growth stages, environmental bounds, and registry.
pub mod crop;
/// Six-way cardinal voxel face directions.
pub mod direction;
/// Ed25519 player keypair, identity tokens, and signature verification.
pub mod identity;
/// Item, tool, weapon, armor, fluid container, and storage definitions.
pub mod item;
/// Voxel material physical, optical, thermal, and mechanical definitions.
pub mod material;
/// Point-of-interest structure, ruin, and loot definitions.
pub mod poi;
/// Chemical reaction rules and lookup registry.
pub mod reaction;
/// Crafting recipe definitions and registry.
pub mod recipe;
/// Processor script metadata and capability definitions.
pub mod script;
/// Logic signal types and block signal behaviors.
pub mod signal;
/// Deterministic `blake3`-seeded `Pcg64` simulation RNG utilities.
pub mod sim;
/// Static string and slice leaking helpers for compiled asset data.
pub mod static_data;
/// Detached voxel geometry, motion and terrain edits.
pub mod terrain;
/// Borrowed static text and slice aliases (`GameStr`, `GameSlice`).
pub mod text;
/// Vegetation species, L-system, canopy, and tree growth definitions.
pub mod vegetation;
/// Packed voxel state, fixed-point physical fields, and unit conversions.
pub mod voxel;
