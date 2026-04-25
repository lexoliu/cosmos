use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId};

use cosmos_core::script::ScriptLanguage;

use crate::i18n::Localizer;
use crate::scripting::ScriptMessageKind;

/// One-frame highlight cache stashed in `egui::Memory`. egui's layouter runs
/// on every paint with the full source; re-tokenising each time is the single
/// biggest allocator in the HUD while the editor is open. We hash the source
/// plus language and reuse the stored `LayoutJob` whenever neither has
/// changed.
#[derive(Default, Clone)]
struct HighlightCache {
    source_hash: u64,
    language: Option<ScriptLanguage>,
    job: Option<Arc<LayoutJob>>,
}

impl HighlightCache {
    fn layout(&mut self, language: ScriptLanguage, source: &str) -> Arc<LayoutJob> {
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        let source_hash = hasher.finish();
        if self.language == Some(language)
            && self.source_hash == source_hash
            && let Some(job) = &self.job
        {
            return Arc::clone(job);
        }
        let job = Arc::new(highlight_script_source(language, source));
        self.language = Some(language);
        self.source_hash = source_hash;
        self.job = Some(Arc::clone(&job));
        job
    }
}

fn highlight_cache_id() -> egui::Id {
    egui::Id::new("cosmos_script_editor_highlight_cache")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptHighlightKind {
    Plain,
    Keyword,
    String,
    Comment,
    Number,
    Symbol,
}

pub fn script_editor_text_format(kind: ScriptHighlightKind) -> TextFormat {
    TextFormat {
        font_id: FontId::monospace(14.0),
        color: match kind {
            ScriptHighlightKind::Plain => Color32::from_rgb(224, 228, 232),
            ScriptHighlightKind::Keyword => Color32::from_rgb(255, 210, 92),
            ScriptHighlightKind::String => Color32::from_rgb(255, 166, 87),
            ScriptHighlightKind::Comment => Color32::from_rgb(120, 196, 124),
            ScriptHighlightKind::Number => Color32::from_rgb(109, 218, 255),
            ScriptHighlightKind::Symbol => Color32::from_rgb(198, 138, 255),
        },
        ..Default::default()
    }
}

pub fn highlight_script_source(language: ScriptLanguage, source: &str) -> LayoutJob {
    let mut job = LayoutJob::default();
    let mut cursor = 0;
    while cursor < source.len() {
        if let Some(comment_end) = script_comment_end(language, source, cursor) {
            append_script_span(
                &mut job,
                &source[cursor..comment_end],
                ScriptHighlightKind::Comment,
            );
            cursor = comment_end;
            continue;
        }
        let current = source[cursor..]
            .chars()
            .next()
            .expect("highlight loop must stay on a character boundary");
        if current == '"' || current == '\'' {
            let end = scan_script_string(source, cursor, current);
            append_script_span(&mut job, &source[cursor..end], ScriptHighlightKind::String);
            cursor = end;
            continue;
        }
        if language == ScriptLanguage::Wasm && current == '$' {
            let end = scan_wasm_symbol(source, cursor);
            append_script_span(&mut job, &source[cursor..end], ScriptHighlightKind::Symbol);
            cursor = end;
            continue;
        }
        if current.is_ascii_digit() {
            let end = scan_script_number(source, cursor);
            append_script_span(&mut job, &source[cursor..end], ScriptHighlightKind::Number);
            cursor = end;
            continue;
        }
        if is_script_identifier_start(current) {
            let end = scan_script_identifier(source, cursor);
            let span = &source[cursor..end];
            let kind = if script_keywords(language).contains(&span) {
                ScriptHighlightKind::Keyword
            } else {
                ScriptHighlightKind::Plain
            };
            append_script_span(&mut job, span, kind);
            cursor = end;
            continue;
        }
        let next = cursor + current.len_utf8();
        append_script_span(
            &mut job,
            &source[cursor..next],
            ScriptHighlightKind::Plain,
        );
        cursor = next;
    }
    job
}

fn append_script_span(job: &mut LayoutJob, text: &str, kind: ScriptHighlightKind) {
    job.append(text, 0.0, script_editor_text_format(kind));
}

fn script_comment_end(language: ScriptLanguage, source: &str, start: usize) -> Option<usize> {
    let remainder = &source[start..];
    let is_comment = match language {
        ScriptLanguage::Python => remainder.starts_with('#'),
        ScriptLanguage::Wasm => remainder.starts_with(";;"),
    };
    is_comment.then(|| scan_line_end(source, start))
}

fn scan_line_end(source: &str, start: usize) -> usize {
    for (offset, ch) in source[start..].char_indices() {
        if ch == '\n' {
            return start + offset;
        }
    }
    source.len()
}

fn scan_script_string(source: &str, start: usize, quote: char) -> usize {
    let mut escaped = false;
    let mut cursor = start + quote.len_utf8();
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("string scanner must stay on a character boundary");
        cursor += ch.len_utf8();
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote || ch == '\n' {
            break;
        }
    }
    cursor
}

fn scan_wasm_symbol(source: &str, start: usize) -> usize {
    let mut cursor = start + '$'.len_utf8();
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("symbol scanner must stay on a character boundary");
        if ch.is_whitespace() || matches!(ch, '(' | ')' | '"' | '\'' | ';') {
            break;
        }
        cursor += ch.len_utf8();
    }
    cursor
}

fn scan_script_number(source: &str, start: usize) -> usize {
    let mut cursor = start;
    let mut seen_decimal = false;
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("number scanner must stay on a character boundary");
        if ch.is_ascii_digit() || ch == '_' {
            cursor += ch.len_utf8();
            continue;
        }
        if ch == '.' && !seen_decimal {
            seen_decimal = true;
            cursor += ch.len_utf8();
            continue;
        }
        break;
    }
    cursor
}

fn scan_script_identifier(source: &str, start: usize) -> usize {
    let mut cursor = start;
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("identifier scanner must stay on a character boundary");
        if !is_script_identifier_continue(ch) {
            break;
        }
        cursor += ch.len_utf8();
    }
    cursor
}

fn is_script_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_ascii_alphabetic()
}

fn is_script_identifier_continue(ch: char) -> bool {
    is_script_identifier_start(ch) || ch.is_ascii_digit()
}

fn script_keywords(language: ScriptLanguage) -> &'static [&'static str] {
    match language {
        ScriptLanguage::Python => &[
            "False", "None", "True", "and", "as", "break", "class", "continue", "def", "elif",
            "else", "for", "from", "if", "import", "in", "is", "lambda", "not", "or", "pass",
            "return", "while", "yield",
        ],
        ScriptLanguage::Wasm => &[
            "call",
            "component",
            "core",
            "data",
            "export",
            "func",
            "i32.const",
            "i64.const",
            "import",
            "instance",
            "memory",
            "module",
            "param",
            "result",
            "type",
        ],
    }
}

pub fn draw_script_editor(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
) {
    let Some(editor) = session.script_editor().cloned() else {
        return;
    };
    let mut selected_language = editor.language;
    let script_strings = &localizer.strings().script_editor;
    egui::Window::new(format!("{} {:?}", script_strings.title, editor.pos))
        .default_width(520.0)
        .default_height(420.0)
        .resizable(true)
        .collapsible(false)
        .frame(crate::ui::visuals::game_panel_frame())
        .show(ctx, |ui| {
            let powered = session
                .script_editor_powered()
                .expect("processor editor window requires live power state");
            ui.label(format!(
                "{}: {} | {}: {} | {}: {} | {}: {} | {}: {} | {}: {} KB",
                script_strings.runtime,
                editor.language.as_str(),
                script_strings.chip,
                editor.chip.as_str(),
                script_strings.power,
                if powered {
                    &script_strings.on
                } else {
                    &script_strings.off
                },
                script_strings.running,
                editor.running,
                script_strings.fuel_per_tick,
                editor.chip.quota().fuel_per_tick,
                script_strings.memory,
                editor.chip.quota().max_memory_bytes / 1024,
            ));
            ui.horizontal(|ui| {
                ui.label(&script_strings.target);
                ui.radio_value(
                    &mut selected_language,
                    ScriptLanguage::Python,
                    &script_strings.python,
                );
                ui.radio_value(
                    &mut selected_language,
                    ScriptLanguage::Wasm,
                    &script_strings.wasm,
                );
            });
            match selected_language {
                ScriptLanguage::Python => {
                    ui.small(&script_strings.python_help);
                }
                ScriptLanguage::Wasm => {
                    ui.small(&script_strings.wasm_help);
                }
            }
            ui.horizontal(|ui| {
                if ui.button(&script_strings.save).clicked() {
                    let _ = session.save_script_editor();
                }
                if ui.button(&script_strings.run).clicked() {
                    let _ = session.start_script_editor();
                }
                if ui.button(&script_strings.stop).clicked() {
                    let _ = session.stop_script_editor();
                }
                if ui.button(&script_strings.reset).clicked() {
                    let _ = session.reset_script_editor();
                }
                if ui.button(&script_strings.close).clicked() {
                    session.close_script_editor();
                }
            });
            ui.separator();
            if let Some(active) = session.script_editor_mut() {
                let cache_id = highlight_cache_id();
                let mut cache: HighlightCache = ui
                    .ctx()
                    .memory(|mem| mem.data.get_temp(cache_id).unwrap_or_default());
                let mut layouter =
                    |ui: &egui::Ui, text: &dyn egui::TextBuffer, wrap_width: f32| {
                        let cached = cache.layout(selected_language, text.as_str());
                        let mut job = (*cached).clone();
                        job.wrap.max_width = wrap_width;
                        ui.fonts_mut(|fonts| fonts.layout_job(job))
                    };
                ui.add(
                    egui::TextEdit::multiline(&mut active.editor_buffer)
                        .font(egui::TextStyle::Monospace)
                        .layouter(&mut layouter)
                        .desired_rows(14)
                        .desired_width(f32::INFINITY),
                );
                drop(layouter);
                ui.ctx()
                    .memory_mut(|mem| mem.data.insert_temp(cache_id, cache));
                ui.separator();
                ui.label(&script_strings.terminal);
                egui::ScrollArea::vertical()
                    .max_height(160.0)
                    .show(ui, |ui| {
                        for entry in &active.terminal {
                            let color = match entry.kind {
                                ScriptMessageKind::Info => Color32::LIGHT_GREEN,
                                ScriptMessageKind::CompileError => Color32::LIGHT_RED,
                                ScriptMessageKind::ValidationError => Color32::YELLOW,
                                ScriptMessageKind::RuntimeError => Color32::RED,
                            };
                            ui.colored_label(color, &entry.text);
                        }
                    });
            }
        });
    if selected_language != editor.language {
        session.set_script_editor_language(selected_language);
    }
}

#[cfg(test)]
mod tests {
    use super::{ScriptHighlightKind, highlight_script_source, script_editor_text_format};
    use cosmos_core::script::ScriptLanguage;
    use egui::Color32;

    #[test]
    fn python_editor_highlighting_marks_keywords_strings_and_comments() {
        let job = highlight_script_source(
            ScriptLanguage::Python,
            "def tick():\n    return \"chip\" 42 # powered\n",
        );

        assert_eq!(
            section_color(&job, "def"),
            Some(script_editor_text_format(ScriptHighlightKind::Keyword).color)
        );
        assert_eq!(
            section_color(&job, "\"chip\""),
            Some(script_editor_text_format(ScriptHighlightKind::String).color)
        );
        assert_eq!(
            section_color(&job, "42"),
            Some(script_editor_text_format(ScriptHighlightKind::Number).color)
        );
        assert_eq!(
            section_color(&job, "# powered"),
            Some(script_editor_text_format(ScriptHighlightKind::Comment).color)
        );
    }

    #[test]
    fn wasm_editor_highlighting_marks_keywords_and_symbols() {
        let job = highlight_script_source(
            ScriptLanguage::Wasm,
            "(component (func $tick (result i32) i32.const 7) ;; diagnostics\n)",
        );

        assert_eq!(
            section_color(&job, "component"),
            Some(script_editor_text_format(ScriptHighlightKind::Keyword).color)
        );
        assert_eq!(
            section_color(&job, "$tick"),
            Some(script_editor_text_format(ScriptHighlightKind::Symbol).color)
        );
        assert_eq!(
            section_color(&job, "7"),
            Some(script_editor_text_format(ScriptHighlightKind::Number).color)
        );
        assert_eq!(
            section_color(&job, ";; diagnostics"),
            Some(script_editor_text_format(ScriptHighlightKind::Comment).color)
        );
    }

    fn section_color(job: &egui::text::LayoutJob, text: &str) -> Option<Color32> {
        job.sections.iter().find_map(|section| {
            let span = &job.text[section.byte_range.clone()];
            (span == text).then_some(section.format.color)
        })
    }
}
