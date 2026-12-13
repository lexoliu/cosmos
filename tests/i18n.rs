//! Integration tests for localization bundles, fallback resolution, and local timestamps.

use cosmos::i18n::{Language, Localizer, format_local_timestamp, format_timestamp_with_offset};
use cosmos::settings::AppSettings;
use tempfile::tempdir;

#[test]
fn language_bundles_load_via_fxhashmap() {
    let en = Localizer::load(Language::English);
    let ja = Localizer::load(Language::Japanese);
    let zh = Localizer::load(Language::SimplifiedChinese);
    let ko = Localizer::load(Language::Korean);

    assert_eq!(en.current_locale(), "en");
    assert_eq!(ja.current_locale(), "ja");
    assert_eq!(zh.current_locale(), "zh-CN");
    assert_eq!(ko.current_locale(), "ko");

    assert_eq!(en.get("menu.title"), "Cosmos");
    assert_eq!(ja.get("menu.title"), "Cosmos");
    assert_eq!(zh.get("menu.title"), "Cosmos");
    assert_eq!(ko.get("menu.title"), "Cosmos");
    assert_eq!(en.get("menu.new_game"), "New Game");
    assert_eq!(en.get("menu.saves_title"), "Saves");
    assert_eq!(ja.get("menu.new_game"), "新しいゲーム");
    assert_eq!(zh.get("menu.new_game"), "新游戏");
    assert_eq!(ko.get("menu.new_game"), "새 게임");
    assert_eq!(zh.get("menu.rename_save"), "重命名");
    assert_eq!(en.get("menu.import_save"), "Import");
    assert_eq!(en.get("menu.invitation_code"), "Invitation Code");
    assert_eq!(en.get("game_mode.survival"), "Survival");
    assert_eq!(ja.get("hud.body_temperature"), "体温");
    assert_eq!(en.get("hud.compass"), "Compass");
    assert_eq!(ja.get("hud.north"), "北");
    assert_eq!(zh.get("hud.spawn"), "出生点");
    assert_eq!(en.get("hud.debug"), "Debug");
    assert_eq!(ko.get("hud.entities"), "엔티티");
    assert_eq!(en.get("hud.warning_low_health"), "Low Health");
    assert_eq!(ja.get("hud.warning_freezing"), "低体温");
    assert_eq!(zh.get("hud.warning_low_oxygen"), "氧气不足");
    assert_eq!(ko.get("hud.warning_radiation"), "방사선 경보");
    assert_eq!(en.get("hud.head"), "Head");
    assert_eq!(ja.get("hud.torso"), "胴体");
    assert_eq!(zh.get("hud.left_arm"), "左臂");
    assert_eq!(ko.get("hud.right_leg"), "오른다리");
    assert_eq!(en.get("hud.machine_recipe"), "Recipe");
    assert_eq!(ja.get("hud.machine_status_working"), "稼働中");
    assert_eq!(zh.get("hud.machine_insert_selected"), "放入当前选中物品");
    assert_eq!(ko.get("hud.machine_extract_output"), "출력 회수");
    assert_eq!(en.get("hud.probe_title"), "Signal Probe");
    assert_eq!(ja.get("hud.probe_direction"), "方向");
    assert_eq!(zh.get("hud.probe_container"), "容器");
    assert_eq!(ko.get("hud.probe_powered"), "전원");
    assert_eq!(en.get("hud.chat_action_whisper"), "Whisper");
    assert_eq!(ja.get("hud.chat_action_mute"), "ミュート");
    assert_eq!(zh.get("hud.chat_action_unmute"), "取消静音");
    assert_eq!(en.get("hud.players"), "Players");
    assert_eq!(ja.get("hud.player_badge_you"), "自分");
    assert_eq!(zh.get("hud.player_badge_friend"), "好友");
    assert_eq!(ko.get("hud.players"), "플레이어");
    assert_eq!(zh.get("settings.simplified_chinese"), "简体中文");
    assert_eq!(ko.get("settings.korean"), "한국어");
    assert_eq!(en.get("loading.title"), "Launching Cosmos");
    assert_eq!(ja.get("loading.generate_world"), "ワールドを生成中");
    assert_eq!(en.get("loading.open_host"), "Opening host server");
    assert_eq!(ja.get("loading.connect_server"), "サーバーに接続中");
    assert_eq!(zh.get("loading.sync_world"), "正在同步世界");
    assert_eq!(ko.get("loading.sync_world"), "월드를 동기화하는 중");
    assert_eq!(en.get("script_editor.title"), "Processor");
    assert_eq!(ja.get("script_editor.save"), "保存");
    assert_eq!(zh.get("script_editor.terminal"), "终端");
    assert_eq!(ko.get("script_editor.power"), "전력");
    assert_eq!(en.get("system.blueprint_saved"), "Saved blueprint");
    assert_eq!(
        ja.get("system.blueprint_import_failed"),
        "ブループリントのインポートに失敗"
    );
    assert_eq!(zh.get("system.blueprint_stamped"), "已放置当前蓝图");
    assert_eq!(
        ko.get("system.blueprint_stamp_failed"),
        "청사진 배치에는 유효한 대상과 재료가 필요합니다"
    );
    assert_eq!(en.get("pause_menu.settings"), "Settings");
    assert_eq!(
        ja.get("pause_menu.reference_screenshot"),
        "リファレンス撮影"
    );
}

#[test]
fn content_toml_keys_and_server_messages_translate_across_all_locales() {
    let en = Localizer::load(Language::English);
    let ja = Localizer::load(Language::Japanese);
    let zh = Localizer::load(Language::SimplifiedChinese);
    let ko = Localizer::load(Language::Korean);

    assert_eq!(en.get("material.stone"), "Stone");
    assert_eq!(ja.get("material.stone"), "石");
    assert_eq!(zh.get("material.stone"), "岩石");
    assert_eq!(ko.get("material.stone"), "돌");

    assert_eq!(en.get("biome.temperate_forest"), "Temperate Forest");
    assert_eq!(zh.get("planet.start"), "泰拉");
    assert_eq!(ja.get("creature.wolf"), "オオカミ");
    assert_eq!(ko.get("achievement.lumberjack.name"), "벌목꾼");
    assert_eq!(en.get("machine.printer_3d"), "3D Printer");
    assert_eq!(zh.get("recipe.print_robot_chassis"), "打印机器人底盘");
    assert_eq!(ja.get("crop.luminous_fungus"), "発光菌");
    assert_eq!(ko.get("machine.stone_mill"), "돌맷돌");

    let params = vec![
        ("player".to_owned(), "Astra".to_owned()),
        ("count".to_owned(), "3".to_owned()),
        ("item".to_owned(), zh.get("item.iron_block").to_owned()),
    ];
    let rendered = zh.format_server_message("server.player_given", &params);
    assert_eq!(rendered, "已给予 Astra 3x 铁块");
}

#[test]
fn fallback_chain_and_persisted_language_switching_work() {
    let partial_ko = "[menu]\ntitle = \"Cosmos\"\n";
    let fallback_en = "[menu]\ntitle = \"Cosmos\"\nhost_game = \"Host Game\"\n";
    let custom = Localizer::from_toml_sources(Language::Korean, partial_ko, fallback_en).unwrap();
    assert_eq!(custom.get("menu.host_game"), "Host Game");
    assert_eq!(custom.get("material.nonexistent"), "material.nonexistent");

    let dir = tempdir().expect("tempdir");
    let settings_path = dir.path().join("settings.toml");
    let settings = AppSettings {
        language: Language::SimplifiedChinese,
        ..AppSettings::default()
    };
    settings.save(&settings_path).expect("save settings");

    let reloaded = AppSettings::load_or_default(&settings_path).expect("reload settings");
    assert_eq!(reloaded.language, Language::SimplifiedChinese);
    let active_localizer = Localizer::load(reloaded.language);
    assert_eq!(active_localizer.get("menu.new_game"), "新游戏");
}

#[test]
fn local_timestamp_never_emits_utc_suffix() {
    let local = format_local_timestamp(1_700_000_000);
    assert!(!local.contains("UTC"));
    assert_eq!(cosmos::save::format_last_played(1_700_000_000), local);
    assert_eq!(
        format_timestamp_with_offset(1_700_000_000, -5 * 3600),
        "2023-11-14 17:13"
    );
}

#[test]
fn language_cycle_round_trips() {
    assert_eq!(Language::English.next(), Language::Japanese);
    assert_eq!(Language::Japanese.next(), Language::SimplifiedChinese);
    assert_eq!(Language::SimplifiedChinese.next(), Language::Korean);
    assert_eq!(Language::Korean.next(), Language::English);
}

#[test]
fn localizer_exposes_language_labels() {
    let zh = Localizer::load(Language::SimplifiedChinese);

    assert_eq!(zh.language_label(Language::English), "English");
    assert_eq!(zh.language_label(Language::Japanese), "日本語");
    assert_eq!(zh.language_label(Language::SimplifiedChinese), "简体中文");
    assert_eq!(zh.language_label(Language::Korean), "한국어");
}
