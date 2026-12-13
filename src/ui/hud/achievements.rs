use crate::ui::visuals::translucent;
use egui::{Align2, Color32, RichText};

use crate::interaction::{AchievementMenuViewModel, AchievementTreeEntryViewModel};
use crate::ui::visuals::{accent_color, game_panel_frame};

const COLOR_UNLOCKED: Color32 = Color32::from_rgb(120, 220, 160);
const COLOR_IN_PROGRESS: Color32 = Color32::from_rgb(232, 200, 120);
const COLOR_LOCKED: Color32 = translucent(190, 200, 210, 200);
const COLOR_HIDDEN: Color32 = translucent(140, 148, 160, 180);

pub fn draw_achievements(
    ctx: &egui::Context,
    title: &str,
    achievements: &AchievementMenuViewModel,
    roster_visible: bool,
) {
    let vertical_offset = if roster_visible { 348.0 } else { 96.0 };
    egui::Window::new("achievements_panel")
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .default_width(340.0)
        .default_height(440.0)
        .max_height(440.0)
        .anchor(Align2::RIGHT_TOP, [-16.0, vertical_offset])
        .frame(game_panel_frame())
        .show(ctx, |ui| {
            ui.label(RichText::new(title).heading().color(accent_color()));
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for entry in &achievements.entries {
                    draw_entry(ui, entry);
                }
            });
        });
}

fn draw_entry(ui: &mut egui::Ui, entry: &AchievementTreeEntryViewModel) {
    let indent = f32::from(u16::try_from(entry.depth).unwrap_or(u16::MAX)) * 14.0;
    let kind = entry_kind(entry);
    let color = kind.color();

    ui.horizontal(|ui| {
        ui.add_space(indent);
        ui.colored_label(color, kind.bullet());
        ui.colored_label(color, RichText::new(&entry.name).strong());
        if matches!(kind, EntryKind::InProgress) && entry.target > 0 {
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("{}/{}", entry.progress, entry.target))
                    .small()
                    .color(accent_color()),
            );
        }
    });
    if matches!(kind, EntryKind::InProgress) && entry.target > 1 {
        ui.horizontal(|ui| {
            ui.add_space(indent + 16.0);
            #[allow(clippy::cast_precision_loss)]
            let fraction = (entry.progress as f32 / entry.target as f32).clamp(0.0, 1.0);
            ui.add(egui::ProgressBar::new(fraction).desired_width(180.0));
        });
    }
    if entry.revealed && !entry.description.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(indent + 16.0);
            ui.label(
                RichText::new(&entry.description)
                    .small()
                    .color(translucent(220, 226, 232, 180)),
            );
        });
    }
    ui.add_space(4.0);
}

#[derive(Debug, Clone, Copy)]
enum EntryKind {
    Unlocked,
    InProgress,
    Locked,
    Hidden,
}

impl EntryKind {
    const fn color(self) -> Color32 {
        match self {
            Self::Unlocked => COLOR_UNLOCKED,
            Self::InProgress => COLOR_IN_PROGRESS,
            Self::Locked => COLOR_LOCKED,
            Self::Hidden => COLOR_HIDDEN,
        }
    }

    const fn bullet(self) -> &'static str {
        match self {
            Self::Unlocked => "✓",
            Self::InProgress => "◐",
            Self::Locked => "○",
            Self::Hidden => "?",
        }
    }
}

const fn entry_kind(entry: &AchievementTreeEntryViewModel) -> EntryKind {
    if entry.unlocked {
        EntryKind::Unlocked
    } else if !entry.revealed {
        EntryKind::Hidden
    } else if entry.progress > 0 {
        EntryKind::InProgress
    } else {
        EntryKind::Locked
    }
}
