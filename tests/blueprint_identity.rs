//! Integration tests for portable `.cosmosbp` blueprints, identity codes, and BIP-39 recovery.

use cosmos::blueprint::{
    BLUEPRINT_SCHEMA_VERSION, BlueprintBlockEntity, BlueprintLoadError, COSMOSBP_MAGIC,
    MAX_QR_PAYLOAD_BYTES, PortableBlueprint, TechAge, export_cosmosbp, import_cosmosbp,
};
use cosmos::identity::{
    LocalIdentity, MNEMONIC_WORD_COUNT, SHORT_CODE_BASE32_LEN, SHORT_CODE_PREFIX,
    format_short_code, parse_short_code,
};
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::LocalPos;
use cosmos_core::material::{MaterialRegistry, StaticMaterialEntry};
use cosmos_core::voxel::MaterialId;
use tempfile::tempdir;

fn registry_from_names(entries: &'static [(MaterialId, &'static str)]) -> MaterialRegistry {
    let base = compiled_assets::materials();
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
fn cosmosbp_round_trips_across_reordered_material_registries_and_qr() {
    let world_a = registry_from_names(&[(2, "stone"), (3, "iron"), (4, "glass")]);
    let world_b = registry_from_names(&[(2, "glass"), (3, "copper"), (4, "stone"), (5, "iron")]);

    let stone_a = world_a.id_of("stone").unwrap();
    let iron_a = world_a.id_of("iron").unwrap();
    let glass_a = world_a.id_of("glass").unwrap();
    let grid = vec![0, stone_a, iron_a, glass_a, stone_a, stone_a, 0, iron_a];

    let bp = PortableBlueprint::from_material_grid(
        "Reactor Bay",
        [0xab; 32],
        1_700_000_000,
        (2, 2, 2),
        &grid,
        vec![(
            LocalPos::new(0, 1, 0),
            BlueprintBlockEntity {
                kind: "processor".into(),
                payload: vec![10, 20, 30],
            },
        )],
        "Compact bay",
        vec!["power".into()],
        TechAge::Computing,
    )
    .expect("construct blueprint");

    let encoded = bp.encode_cosmosbp(&world_a).expect("encode .cosmosbp");
    assert_eq!(&encoded[..5], COSMOSBP_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[5..9].try_into().unwrap()),
        BLUEPRINT_SCHEMA_VERSION
    );

    let dir = tempdir().unwrap();
    let file_path = export_cosmosbp(&dir.path().join("reactor_bay"), &bp, &world_a).unwrap();
    let imported = import_cosmosbp(&file_path, &world_b).expect("import across reordered registry");
    let decoded_grid = imported.decode_material_grid().unwrap();

    let stone_b = world_b.id_of("stone").unwrap();
    let iron_b = world_b.id_of("iron").unwrap();
    let glass_b = world_b.id_of("glass").unwrap();
    assert_eq!(
        decoded_grid,
        vec![0, stone_b, iron_b, glass_b, stone_b, stone_b, 0, iron_b]
    );
    assert_eq!(imported.metadata.minimum_age, TechAge::Computing);
    assert_eq!(imported.block_entities.len(), 1);

    let qr = imported.generate_qr_matrix(&world_b).expect("generate QR");
    assert!(qr.payload_bytes <= MAX_QR_PAYLOAD_BYTES);
    assert_eq!(qr.modules.len(), qr.width * qr.width);
}

#[test]
fn cosmosbp_rejects_unknown_material_fail_fast() {
    let world_a = registry_from_names(&[(2, "stone"), (3, "exotic_crystal")]);
    let world_b = registry_from_names(&[(2, "stone")]);

    let crystal = world_a.id_of("exotic_crystal").unwrap();
    let bp = PortableBlueprint::from_material_grid(
        "Anomaly Shrine",
        [2; 32],
        42,
        (1, 1, 1),
        &[crystal],
        Vec::new(),
        "",
        Vec::new(),
        TechAge::Quantum,
    )
    .unwrap();

    let bytes = bp.encode_cosmosbp(&world_a).unwrap();
    let err = PortableBlueprint::decode_cosmosbp(&bytes, &world_b)
        .expect_err("unknown material must fail fast");

    assert!(matches!(
        err,
        BlueprintLoadError::UnknownMaterial { ref name } if name == "exotic_crystal"
    ));
}

#[test]
fn short_codes_and_bip39_recovery_with_bak_backup_round_trip() {
    let dir = tempdir().unwrap();
    let identity_path = dir.path().join("identity.key");
    let external_path = dir.path().join("recovered.key");

    let original = LocalIdentity::from_secret_bytes([0x3c; 32]);
    original.export_keyfile(&identity_path).unwrap();

    let short = original.short_code();
    let payload = short.strip_prefix(SHORT_CODE_PREFIX).unwrap();
    assert_eq!(payload.len(), SHORT_CODE_BASE32_LEN);
    assert!(!payload.contains('-'));
    assert_eq!(format_short_code(parse_short_code(&short).unwrap()), short);

    let mnemonic = original.export_mnemonic();
    assert_eq!(mnemonic.split_whitespace().count(), MNEMONIC_WORD_COUNT);
    let recovered = LocalIdentity::from_mnemonic(&mnemonic).unwrap();
    assert_eq!(recovered.secret_bytes(), original.secret_bytes());
    assert_eq!(recovered.public_key(), original.public_key());
    assert_eq!(recovered.short_code(), short);

    let replacement = LocalIdentity::from_secret_bytes([0x7f; 32]);
    replacement.export_keyfile(&external_path).unwrap();
    let (imported, backup) =
        LocalIdentity::import_keyfile_with_backup(&external_path, &identity_path).unwrap();
    let backup_path = backup.expect("previous keyfile must be backed up");
    assert!(
        backup_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("identity.key.bak.")
    );
    assert_eq!(imported.secret_bytes(), replacement.secret_bytes());
    assert_eq!(
        LocalIdentity::load(&backup_path).unwrap().secret_bytes(),
        original.secret_bytes()
    );
}
