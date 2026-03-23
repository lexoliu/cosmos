use cosmos::i18n::{Language, Localizer};

#[test]
fn english_and_japanese_bundles_load() {
    let en = Localizer::load(Language::English);
    let ja = Localizer::load(Language::Japanese);

    assert_eq!(en.strings().menu.title, "Cosmos");
    assert_eq!(ja.strings().menu.title, "Cosmos");
    assert_eq!(en.strings().menu.new_game, "New Game");
    assert_eq!(ja.strings().menu.new_game, "新しいゲーム");
    assert_eq!(en.strings().game_mode.survival, "Survival");
    assert_eq!(ja.strings().hud.body_temperature, "体温");
    assert_eq!(en.strings().loading.title, "Launching Cosmos");
    assert_eq!(ja.strings().loading.generate_world, "ワールドを生成中");
    assert_eq!(en.strings().settings.language, "Language");
    assert_eq!(ja.strings().settings.back, "戻る");
}

#[test]
fn language_cycle_round_trips() {
    assert_eq!(Language::English.next(), Language::Japanese);
    assert_eq!(Language::Japanese.next(), Language::English);
}
