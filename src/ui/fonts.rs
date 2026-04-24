pub fn load_japanese_font() -> Option<Vec<u8>> {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    let face_id = db.query(&fontdb::Query {
        families: &[fontdb::Family::Name("Hiragino Sans GB")],
        weight: fontdb::Weight::NORMAL,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    })?;
    db.with_face_data(face_id, |data: &[u8], _| data.to_vec())
}
