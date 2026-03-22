use cosmos::i18n::{Language, Localizer};

#[test]
fn english_and_japanese_bundles_load() {
    let en = Localizer::load(Language::English);
    let ja = Localizer::load(Language::Japanese);

    assert_eq!(en.strings().menu.title, "Cosmos");
    assert_eq!(ja.strings().menu.title, "Cosmos");
    assert_eq!(en.strings().menu.single_player, "Single Player");
    assert_eq!(ja.strings().menu.single_player, "シングルプレイ");
}

#[test]
fn language_cycle_round_trips() {
    assert_eq!(Language::English.next(), Language::Japanese);
    assert_eq!(Language::Japanese.next(), Language::English);
}
