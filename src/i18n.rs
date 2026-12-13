use std::sync::Arc;

use chrono::{DateTime, FixedOffset, Local};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

const EN_TOML: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/en.toml"));
const JA_TOML: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/ja.toml"));
const ZH_CN_TOML: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/i18n/zh-CN.toml"
));
const KO_TOML: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/i18n/ko.toml"));

/// Supported client display languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Language {
    /// English (`en`).
    English,
    /// Japanese (`ja`).
    Japanese,
    /// Simplified Chinese (`zh-CN`).
    SimplifiedChinese,
    /// Korean (`ko`).
    Korean,
}

impl Language {
    /// Returns every supported language in menu display order.
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [
            Self::English,
            Self::Japanese,
            Self::SimplifiedChinese,
            Self::Korean,
        ]
    }

    /// Cycles to the next supported language.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::English => Self::Japanese,
            Self::Japanese => Self::SimplifiedChinese,
            Self::SimplifiedChinese => Self::Korean,
            Self::Korean => Self::English,
        }
    }

    /// Returns the BCP-47 locale tag matching the file name under `assets/i18n/`.
    #[must_use]
    pub const fn locale_code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Japanese => "ja",
            Self::SimplifiedChinese => "zh-CN",
            Self::Korean => "ko",
        }
    }

    /// Parses a locale tag into a supported [`Language`].
    #[must_use]
    pub fn from_locale_code(code: &str) -> Option<Self> {
        match code.trim() {
            "en" => Some(Self::English),
            "ja" => Some(Self::Japanese),
            "zh-CN" | "zh_CN" | "zh" => Some(Self::SimplifiedChinese),
            "ko" => Some(Self::Korean),
            _ => None,
        }
    }
}

/// Errors produced when loading or flattening a localization TOML bundle.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum LocalizationLoadError {
    /// The localization TOML could not be parsed.
    #[error("failed to parse localization TOML: {0}")]
    Toml(String),
    /// A leaf entry in a localization TOML was not a string or table.
    #[error("localization key `{key}` must map to a string value")]
    NonStringValue {
        /// Dotted key whose value was not a string.
        key: String,
    },
}

/// Runtime key-driven localizer backed by `FxHashMap<String, String>` with
/// `selected -> en -> key` fallback and single-pass `{param}` interpolation.
#[derive(Debug, Clone)]
pub struct Localizer {
    language: Language,
    current_locale: String,
    strings: Arc<FxHashMap<String, String>>,
    fallback_strings: Arc<FxHashMap<String, String>>,
}

impl Localizer {
    /// Loads the built-in locale bundle for `language` with English fallback.
    ///
    /// # Panics
    ///
    /// Panics if the built-in localization TOML files fail to parse.
    #[must_use]
    pub fn load(language: Language) -> Self {
        let source = match language {
            Language::English => EN_TOML,
            Language::Japanese => JA_TOML,
            Language::SimplifiedChinese => ZH_CN_TOML,
            Language::Korean => KO_TOML,
        };
        Self::from_toml_sources(language, source, EN_TOML)
            .expect("built-in localization files must parse cleanly")
    }

    /// Parses `selected_toml` and `fallback_en_toml` into flattened key maps.
    ///
    /// # Errors
    ///
    /// Returns [`LocalizationLoadError`] if either TOML source cannot be parsed
    /// or contains non-string leaves.
    pub fn from_toml_sources(
        language: Language,
        selected_toml: &str,
        fallback_en_toml: &str,
    ) -> Result<Self, LocalizationLoadError> {
        let fallback = Arc::new(parse_locale_map(fallback_en_toml)?);
        let strings = if language == Language::English && selected_toml == fallback_en_toml {
            Arc::clone(&fallback)
        } else {
            Arc::new(parse_locale_map(selected_toml)?)
        };
        Ok(Self {
            language,
            current_locale: language.locale_code().to_owned(),
            strings,
            fallback_strings: fallback,
        })
    }

    /// Returns the active [`Language`] enum variant.
    #[must_use]
    pub const fn language(&self) -> Language {
        self.language
    }

    /// Returns the active locale tag (for example `"en"` or `"zh-CN"`).
    #[must_use]
    pub fn current_locale(&self) -> &str {
        &self.current_locale
    }

    /// Resolves `key` through `selected -> en -> key` fallback.
    #[must_use]
    pub fn get<'a>(&'a self, key: &'a str) -> &'a str {
        self.strings
            .get(key)
            .or_else(|| self.fallback_strings.get(key))
            .map_or(key, String::as_str)
    }

    /// Returns `Some(&str)` if `key` exists in either the active or fallback table.
    #[must_use]
    pub fn get_optional(&self, key: &str) -> Option<&str> {
        self.strings
            .get(key)
            .or_else(|| self.fallback_strings.get(key))
            .map(String::as_str)
    }

    /// Returns the underlying active locale string table.
    #[must_use]
    pub fn strings(&self) -> &FxHashMap<String, String> {
        &self.strings
    }

    /// Iterates every key defined in the English fallback bundle.
    pub fn fallback_keys(&self) -> impl Iterator<Item = &str> {
        self.fallback_strings.keys().map(String::as_str)
    }

    /// Resolves `key` and substitutes `{name}` placeholders in a single pass.
    #[must_use]
    pub fn format(&self, key: &str, params: &[(&str, &str)]) -> String {
        let template = self.get(key);
        interpolate_template(template, params)
    }

    /// Formats a server-originated `(locale_key, params)` notification in the
    /// client's active language.
    #[must_use]
    pub fn format_server_message(&self, locale_key: &str, params: &[(String, String)]) -> String {
        let borrowed = params
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect::<Vec<_>>();
        self.format(locale_key, &borrowed)
    }

    /// Returns the native display label for `language`.
    #[must_use]
    pub fn language_label(&self, language: Language) -> &str {
        let key = match language {
            Language::English => "settings.english",
            Language::Japanese => "settings.japanese",
            Language::SimplifiedChinese => "settings.simplified_chinese",
            Language::Korean => "settings.korean",
        };
        self.get(key)
    }
}

/// Parses a localization TOML document and flattens nested tables into dotted keys.
///
/// # Errors
///
/// Returns [`LocalizationLoadError`] if `source` is invalid TOML or contains
/// non-string leaves.
pub fn parse_locale_map(source: &str) -> Result<FxHashMap<String, String>, LocalizationLoadError> {
    let parsed: toml::Value =
        toml::from_str(source).map_err(|error| LocalizationLoadError::Toml(error.to_string()))?;
    let mut map = FxHashMap::default();
    flatten_toml_value("", &parsed, &mut map)?;
    Ok(map)
}

fn flatten_toml_value(
    prefix: &str,
    value: &toml::Value,
    out: &mut FxHashMap<String, String>,
) -> Result<(), LocalizationLoadError> {
    match value {
        toml::Value::Table(table) => {
            for (key, child) in table {
                let next_prefix = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten_toml_value(&next_prefix, child, out)?;
            }
            Ok(())
        }
        toml::Value::String(text) => {
            out.insert(prefix.to_owned(), text.clone());
            Ok(())
        }
        _ => Err(LocalizationLoadError::NonStringValue {
            key: prefix.to_owned(),
        }),
    }
}

fn interpolate_template(template: &str, params: &[(&str, &str)]) -> String {
    if params.is_empty() || !template.contains('{') {
        return template.to_owned();
    }
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open_idx) = rest.find('{') {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 1..];
        let Some(close_idx) = after_open.find('}') else {
            out.push('{');
            out.push_str(after_open);
            return out;
        };
        let placeholder = &after_open[..close_idx];
        if let Some((_, value)) = params.iter().find(|(key, _)| *key == placeholder) {
            out.push_str(value);
        } else {
            out.push('{');
            out.push_str(placeholder);
            out.push('}');
        }
        rest = &after_open[close_idx + 1..];
    }
    out.push_str(rest);
    out
}

/// Formats a Unix timestamp in the player's local wall-clock time without a
/// `"UTC"` suffix.
///
/// # Panics
///
/// Panics if `timestamp` overflows `i64` or falls outside the representable
/// `DateTime` range.
#[must_use]
pub fn format_local_timestamp(timestamp: u64) -> String {
    let secs = i64::try_from(timestamp).expect("timestamp overflowed i64");
    let utc = DateTime::from_timestamp(secs, 0).expect("invalid unix timestamp");
    utc.with_timezone(&Local)
        .format("%Y-%m-%d %H:%M")
        .to_string()
}

/// Formats a Unix timestamp with an explicit fixed UTC offset in seconds (for
/// deterministic tests across host time zones) without a `"UTC"` suffix.
///
/// # Panics
///
/// Panics if `timestamp` overflows `i64`, falls outside the representable
/// `DateTime` range, or `offset_seconds` is an invalid fixed offset.
#[must_use]
pub fn format_timestamp_with_offset(timestamp: u64, offset_seconds: i32) -> String {
    let secs = i64::try_from(timestamp).expect("timestamp overflowed i64");
    let utc = DateTime::from_timestamp(secs, 0).expect("invalid unix timestamp");
    let offset = FixedOffset::east_opt(offset_seconds).expect("invalid fixed timezone offset");
    utc.with_timezone(&offset)
        .format("%Y-%m-%d %H:%M")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::{
        Language, Localizer, format_local_timestamp, format_timestamp_with_offset, parse_locale_map,
    };

    #[test]
    fn missing_key_falls_back_through_english_to_raw_key() {
        let partial_ja = r#"
[menu]
title = "Cosmos"
"#;
        let fallback_en = r#"
[menu]
title = "Cosmos"
new_game = "New Game"
"#;
        let localizer =
            Localizer::from_toml_sources(Language::Japanese, partial_ja, fallback_en).unwrap();
        assert_eq!(localizer.get("menu.title"), "Cosmos");
        assert_eq!(localizer.get("menu.new_game"), "New Game");
        assert_eq!(
            localizer.get("material.unobtainium"),
            "material.unobtainium"
        );
    }

    #[test]
    fn single_pass_interpolation_replaces_placeholders_safely() {
        let localizer = Localizer::load(Language::English);
        let msg = localizer.format(
            "server.player_given",
            &[
                ("player", "{item}"),
                ("count", "4"),
                ("item", "Stone Block"),
            ],
        );
        assert_eq!(msg, "Gave 4x Stone Block to {item}");
    }

    #[test]
    fn all_four_locale_files_have_identical_key_coverage() {
        let en = Localizer::load(Language::English);
        for lang in Language::all() {
            let loc = Localizer::load(lang);
            for key in en.fallback_keys() {
                assert!(
                    loc.strings().contains_key(key),
                    "locale {} is missing key `{key}`",
                    lang.locale_code()
                );
            }
            for key in loc.strings().keys() {
                assert!(
                    en.strings().contains_key(key),
                    "locale {} has extra key `{key}` absent from en.toml",
                    lang.locale_code()
                );
            }
        }
    }

    #[test]
    fn non_string_toml_value_fails_fast() {
        let err = parse_locale_map("[menu]\ncount = 42\n").expect_err("non-string must fail");
        assert!(err.to_string().contains("menu.count"));
    }

    #[test]
    fn local_wall_time_formatter_omits_utc_suffix() {
        let formatted = format_local_timestamp(1_700_000_000);
        assert!(!formatted.contains("UTC"));
        assert_eq!(formatted.len(), 16);

        let tokyo = format_timestamp_with_offset(1_700_000_000, 9 * 3600);
        assert_eq!(tokyo, "2023-11-15 07:13");
    }
}
