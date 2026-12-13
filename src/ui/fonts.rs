use std::sync::Arc;

use egui::{FontData, FontDefinitions, FontFamily};

/// Candidate proportional CJK font family names across Linux, macOS, and Windows.
pub const PROPORTIONAL_CJK_FAMILIES: &[&str] = &[
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Noto Sans SC",
    "Noto Sans JP",
    "Noto Sans KR",
    "Source Han Sans SC",
    "Source Han Sans JP",
    "Source Han Sans KR",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Droid Sans Fallback",
    "PingFang SC",
    "PingFang TC",
    "Hiragino Sans",
    "Hiragino Sans GB",
    "Yu Gothic UI",
    "Yu Gothic",
    "Meiryo",
    "Microsoft YaHei",
    "Malgun Gothic",
    "Apple SD Gothic Neo",
];

/// Candidate monospace CJK font family names across Linux, macOS, and Windows.
pub const MONOSPACE_CJK_FAMILIES: &[&str] = &[
    "Noto Sans Mono CJK SC",
    "Noto Sans Mono CJK JP",
    "Noto Sans Mono CJK KR",
    "Sarasa Mono SC",
    "Sarasa Mono J",
    "Sarasa Mono K",
    "WenQuanYi Zen Hei Mono",
    "MS Gothic",
    "NSimSun",
    "GulimChe",
];

/// A discovered font face loaded from the system font database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedFontFace {
    /// Registered `egui` font identifier.
    pub id: String,
    /// Matched system font family name.
    pub family: String,
    /// TrueType / OpenType font bytes.
    pub data: Vec<u8>,
}

/// Discovered proportional and monospace CJK fallback fonts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CjkFontFallback {
    /// Proportional CJK fallback faces, ordered by discovery priority.
    pub proportional: Vec<LoadedFontFace>,
    /// Monospace CJK fallback faces, ordered by discovery priority.
    pub monospace: Vec<LoadedFontFace>,
}

impl CjkFontFallback {
    /// Returns `true` when no CJK fallback font faces were discovered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.proportional.is_empty() && self.monospace.is_empty()
    }
}

/// Loads system fonts via `fontdb` and selects cross-platform CJK proportional
/// and monospace fallback faces.
#[must_use]
pub fn load_system_cjk_fallback_fonts() -> CjkFontFallback {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    discover_cjk_fallback_fonts(&db)
}

/// Queries `db` for cross-platform proportional and monospace CJK fonts without
/// hardcoding a single OS-specific font family.
#[must_use]
pub fn discover_cjk_fallback_fonts(db: &fontdb::Database) -> CjkFontFallback {
    let proportional = query_matching_faces(db, PROPORTIONAL_CJK_FAMILIES, "cjk-prop");
    let monospace = query_matching_faces(db, MONOSPACE_CJK_FAMILIES, "cjk-mono");
    CjkFontFallback {
        proportional,
        monospace,
    }
}

fn query_matching_faces(
    db: &fontdb::Database,
    candidates: &[&str],
    prefix: &str,
) -> Vec<LoadedFontFace> {
    let mut loaded = Vec::new();
    let mut seen_face_ids = Vec::new();
    for &family in candidates {
        let Some(face_id) = db.query(&fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight: fontdb::Weight::NORMAL,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        }) else {
            continue;
        };
        if seen_face_ids.contains(&face_id) {
            continue;
        }
        let Some(data) = db.with_face_data(face_id, |bytes, _| bytes.to_vec()) else {
            continue;
        };
        seen_face_ids.push(face_id);
        loaded.push(LoadedFontFace {
            id: format!("{prefix}-{}", loaded.len()),
            family: family.to_owned(),
            data,
        });
    }
    loaded
}

/// Appends discovered CJK fallback fonts to `fonts` while preserving `egui`'s
/// primary proportional and true monospace font families at index 0.
pub fn apply_cjk_font_fallback(fonts: &mut FontDefinitions, fallback: &CjkFontFallback) {
    for face in &fallback.proportional {
        fonts.font_data.insert(
            face.id.clone(),
            Arc::new(FontData::from_owned(face.data.clone())),
        );
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .push(face.id.clone());
    }

    if fallback.monospace.is_empty() {
        // Append proportional CJK only after the built-in monospace face so
        // Latin/ASCII code stays true monospace while CJK glyphs still render.
        for face in &fallback.proportional {
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push(face.id.clone());
        }
    } else {
        for face in &fallback.monospace {
            fonts.font_data.insert(
                face.id.clone(),
                Arc::new(FontData::from_owned(face.data.clone())),
            );
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push(face.id.clone());
        }
    }
}

/// Configures `ctx` with cross-platform CJK proportional and monospace fallback
/// fonts discovered from the host font database.
pub fn configure_egui_fonts(ctx: &egui::Context) {
    let fallback = load_system_cjk_fallback_fonts();
    if fallback.is_empty() {
        return;
    }
    let mut fonts = FontDefinitions::default();
    apply_cjk_font_fallback(&mut fonts, &fallback);
    ctx.set_fonts(fonts);
}

#[cfg(test)]
mod tests {
    use egui::{FontDefinitions, FontFamily};

    use super::{
        CjkFontFallback, LoadedFontFace, apply_cjk_font_fallback, discover_cjk_fallback_fonts,
    };

    #[test]
    fn cjk_fallback_never_overrides_primary_monospace_or_proportional_font() {
        let mut fonts = FontDefinitions::default();
        let original_prop_first = fonts.families[&FontFamily::Proportional][0].clone();
        let original_mono_first = fonts.families[&FontFamily::Monospace][0].clone();

        let fallback = CjkFontFallback {
            proportional: vec![LoadedFontFace {
                id: "cjk-prop-0".into(),
                family: "Noto Sans CJK SC".into(),
                data: vec![0, 1, 2, 3],
            }],
            monospace: vec![LoadedFontFace {
                id: "cjk-mono-0".into(),
                family: "Noto Sans Mono CJK JP".into(),
                data: vec![4, 5, 6, 7],
            }],
        };

        apply_cjk_font_fallback(&mut fonts, &fallback);

        assert_eq!(
            fonts.families[&FontFamily::Proportional][0],
            original_prop_first
        );
        assert_eq!(
            fonts.families[&FontFamily::Monospace][0],
            original_mono_first
        );
        assert!(
            fonts.families[&FontFamily::Proportional]
                .iter()
                .any(|id| id == "cjk-prop-0")
        );
        assert!(
            fonts.families[&FontFamily::Monospace]
                .iter()
                .any(|id| id == "cjk-mono-0")
        );
    }

    #[test]
    fn monospace_falls_back_to_proportional_cjk_only_after_primary_mono() {
        let mut fonts = FontDefinitions::default();
        let original_mono_first = fonts.families[&FontFamily::Monospace][0].clone();
        let fallback = CjkFontFallback {
            proportional: vec![LoadedFontFace {
                id: "cjk-prop-0".into(),
                family: "WenQuanYi Zen Hei".into(),
                data: vec![1, 2, 3],
            }],
            monospace: Vec::new(),
        };

        apply_cjk_font_fallback(&mut fonts, &fallback);

        assert_eq!(
            fonts.families[&FontFamily::Monospace][0],
            original_mono_first
        );
        assert_eq!(
            fonts.families[&FontFamily::Monospace]
                .last()
                .map(String::as_str),
            Some("cjk-prop-0")
        );
    }

    #[test]
    fn empty_fontdb_returns_empty_fallback_without_panicking() {
        let db = fontdb::Database::new();
        let fallback = discover_cjk_fallback_fonts(&db);
        assert!(fallback.is_empty());
    }
}
