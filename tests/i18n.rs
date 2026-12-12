use cosmos::i18n::{Language, Localizer};

#[test]
fn language_bundles_load() {
    let en = Localizer::load(Language::English);
    let ja = Localizer::load(Language::Japanese);
    let zh = Localizer::load(Language::SimplifiedChinese);
    let ko = Localizer::load(Language::Korean);

    assert_eq!(en.strings().menu.title, "Cosmos");
    assert_eq!(ja.strings().menu.title, "Cosmos");
    assert_eq!(zh.strings().menu.title, "Cosmos");
    assert_eq!(ko.strings().menu.title, "Cosmos");
    assert_eq!(en.strings().menu.new_game, "New Game");
    assert_eq!(en.strings().menu.saves_title, "Saves");
    assert_eq!(ja.strings().menu.new_game, "新しいゲーム");
    assert_eq!(zh.strings().menu.new_game, "新游戏");
    assert_eq!(ko.strings().menu.new_game, "새 게임");
    assert_eq!(zh.strings().menu.rename_save, "重命名");
    assert_eq!(en.strings().menu.import_save, "Import");
    assert_eq!(en.strings().game_mode.survival, "Survival");
    assert_eq!(ja.strings().hud.body_temperature, "体温");
    assert_eq!(en.strings().hud.compass, "Compass");
    assert_eq!(ja.strings().hud.north, "北");
    assert_eq!(zh.strings().hud.spawn, "出生点");
    assert_eq!(en.strings().hud.debug, "Debug");
    assert_eq!(ko.strings().hud.entities, "엔티티");
    assert_eq!(en.strings().hud.warning_low_health, "Low Health");
    assert_eq!(ja.strings().hud.warning_freezing, "低体温");
    assert_eq!(zh.strings().hud.warning_low_oxygen, "氧气不足");
    assert_eq!(ko.strings().hud.warning_radiation, "방사선 경보");
    assert_eq!(en.strings().hud.head, "Head");
    assert_eq!(ja.strings().hud.torso, "胴体");
    assert_eq!(zh.strings().hud.left_arm, "左臂");
    assert_eq!(ko.strings().hud.right_leg, "오른다리");
    assert_eq!(en.strings().hud.machine_recipe, "Recipe");
    assert_eq!(ja.strings().hud.machine_status_working, "稼働中");
    assert_eq!(zh.strings().hud.machine_insert_selected, "放入当前选中物品");
    assert_eq!(ko.strings().hud.machine_extract_output, "출력 회수");
    assert_eq!(en.strings().hud.probe_title, "Signal Probe");
    assert_eq!(ja.strings().hud.probe_direction, "方向");
    assert_eq!(zh.strings().hud.probe_container, "容器");
    assert_eq!(ko.strings().hud.probe_powered, "전원");
    assert_eq!(en.strings().hud.chat_action_whisper, "Whisper");
    assert_eq!(ja.strings().hud.chat_action_mute, "ミュート");
    assert_eq!(zh.strings().hud.chat_action_unmute, "取消静音");
    assert_eq!(en.strings().hud.players, "Players");
    assert_eq!(ja.strings().hud.player_badge_you, "自分");
    assert_eq!(zh.strings().hud.player_badge_friend, "好友");
    assert_eq!(ko.strings().hud.players, "플레이어");
    assert_eq!(zh.strings().settings.simplified_chinese, "简体中文");
    assert_eq!(ko.strings().settings.korean, "한국어");
    assert_eq!(en.strings().loading.title, "Launching Cosmos");
    assert_eq!(ja.strings().loading.generate_world, "ワールドを生成中");
    assert_eq!(en.strings().loading.open_host, "Opening host server");
    assert_eq!(ja.strings().loading.connect_server, "サーバーに接続中");
    assert_eq!(zh.strings().loading.sync_world, "正在同步世界");
    assert_eq!(ko.strings().loading.sync_world, "월드를 동기화하는 중");
    assert_eq!(en.strings().menu.host_game, "Host Game");
    assert_eq!(ja.strings().menu.join_server, "サーバー参加");
    assert_eq!(zh.strings().menu.player_name, "玩家名称");
    assert_eq!(ko.strings().menu.server_address, "서버 주소");
    assert_eq!(en.strings().settings.language, "Language");
    assert_eq!(en.strings().settings.identity, "Identity");
    assert_eq!(en.strings().settings.identity_code, "Identity Code");
    assert_eq!(en.strings().settings.friends, "Friends");
    assert_eq!(en.strings().settings.friend_code, "Friend Code");
    assert_eq!(en.strings().settings.friend_count, "Friend Count");
    assert_eq!(en.strings().settings.add_friend, "Add Friend");
    assert_eq!(en.strings().settings.remove_friend, "Remove Friend");
    assert_eq!(en.strings().settings.quality_standard, "Standard");
    assert_eq!(en.strings().settings.render_scale, "Render Scale");
    assert_eq!(en.strings().settings.vsync, "VSync");
    assert_eq!(en.strings().settings.fps_cap, "FPS Cap");
    assert_eq!(en.strings().settings.uncapped, "Uncapped");
    assert_eq!(zh.strings().settings.master_volume, "主音量");
    assert_eq!(en.strings().settings.camera_fov, "Field of View");
    assert_eq!(
        ja.strings().settings.toggle_script_editor,
        "スクリプトエディタ切替"
    );
    assert_eq!(en.strings().settings.hints_enabled, "Show task hints");
    assert_eq!(zh.strings().settings.coordinates_visible, "显示坐标");
    assert_eq!(zh.strings().settings.accessibility, "辅助功能");
    assert_eq!(ja.strings().settings.back, "戻る");
    assert_eq!(en.strings().settings.friend_added, "Friend added");
    assert_eq!(
        ja.strings().settings.friend_removed,
        "フレンドを削除しました"
    );
    assert_eq!(zh.strings().settings.friend_already_added, "该好友已存在");
    assert_eq!(
        ko.strings().settings.friend_invalid,
        "친구 코드가 올바르지 않습니다"
    );
    assert_eq!(en.strings().script_editor.title, "Processor");
    assert_eq!(ja.strings().script_editor.save, "保存");
    assert_eq!(zh.strings().script_editor.terminal, "终端");
    assert_eq!(ko.strings().script_editor.power, "전력");
    assert_eq!(en.strings().system.blueprint_saved, "Saved blueprint");
    assert_eq!(
        ja.strings().system.blueprint_import_failed,
        "ブループリントのインポートに失敗"
    );
    assert_eq!(zh.strings().system.blueprint_stamped, "已放置当前蓝图");
    assert_eq!(
        ko.strings().system.blueprint_stamp_failed,
        "청사진 배치에는 유효한 대상과 재료가 필요합니다"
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
