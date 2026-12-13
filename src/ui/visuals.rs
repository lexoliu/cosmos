use egui::{Color32, CornerRadius, FontId, Margin, Shadow, Stroke, Vec2, style::Selection};

/// A colour at an alpha, premultiplied at compile time.
///
/// `Color32::from_rgba_unmultiplied` is the correct constructor but is not
/// `const`, and `from_rgba_premultiplied` — which is — treats a colour whose
/// channels exceed its alpha as *additive*. So the obvious spelling of "white
/// at 7 percent", `from_rgba_premultiplied(255, 255, 255, 18)`, painted solid
/// white; that is how the HUD came to be ruled by blown-out full-width lines
/// and why its panels washed out whatever they sat over. Doing the multiply
/// here lets the palette below say what it means.
pub const fn translucent(red: u8, green: u8, blue: u8, alpha: u8) -> Color32 {
    #[allow(clippy::cast_possible_truncation)]
    Color32::from_rgba_premultiplied(
        ((red as u16 * alpha as u16) / 255) as u8,
        ((green as u16 * alpha as u16) / 255) as u8,
        ((blue as u16 * alpha as u16) / 255) as u8,
        alpha,
    )
}

const COLOR_BG_DEEP: Color32 = translucent(10, 13, 18, 224);
const COLOR_BG_PANEL: Color32 = translucent(18, 23, 30, 180);
const COLOR_BG_TRANSPARENT: Color32 = translucent(0, 0, 0, 0);
const COLOR_WIDGET_INACTIVE: Color32 = translucent(26, 32, 42, 200);
const COLOR_WIDGET_HOVERED: Color32 = translucent(44, 58, 78, 230);
const COLOR_WIDGET_ACTIVE: Color32 = translucent(70, 110, 160, 240);
const COLOR_ACCENT: Color32 = Color32::from_rgb(96, 165, 215);
const COLOR_ACCENT_DIM: Color32 = translucent(96, 165, 215, 96);
const COLOR_TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 234, 240);
const COLOR_TEXT_WEAK: Color32 = translucent(230, 234, 240, 160);
const COLOR_TEXT_WARN: Color32 = Color32::from_rgb(255, 196, 96);
const COLOR_TEXT_ERROR: Color32 = Color32::from_rgb(255, 120, 120);
const COLOR_BORDER_SOFT: Color32 = translucent(255, 255, 255, 28);
const COLOR_BORDER_EDGE: Color32 = translucent(255, 255, 255, 14);

const WINDOW_SHADOW: Shadow = Shadow {
    offset: [0, 4],
    blur: 18,
    spread: 0,
    color: translucent(0, 0, 0, 120),
};

pub fn apply_game_theme(ctx: &egui::Context) {
    // Pin the theme rather than following the desktop.
    //
    // egui's default preference is "follow the system", and `style_mut` only
    // touches whichever style is active when it is called. On a light-mode
    // desktop egui therefore switched to its stock *light* style on the first
    // frame — one this function had never touched — and drew light widgets over
    // the game's own dark panels. The visible result was white buttons carrying
    // white labels: the main menu was, quite literally, unreadable.
    //
    // The game draws its own dark surfaces, so the widgets on top of them have
    // to be dark whatever the desktop is set to. Both styles are themed anyway,
    // so nothing depends on which one egui happens to pick.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.all_styles_mut(|style| {
        let visuals = &mut style.visuals;
        visuals.dark_mode = true;
        visuals.override_text_color = Some(COLOR_TEXT_PRIMARY);
        visuals.panel_fill = COLOR_BG_TRANSPARENT;
        visuals.window_fill = COLOR_BG_DEEP;
        visuals.window_stroke = Stroke::new(1.0_f32, COLOR_BORDER_SOFT);
        visuals.window_corner_radius = CornerRadius::same(8);
        visuals.window_shadow = WINDOW_SHADOW;
        visuals.menu_corner_radius = CornerRadius::same(6);
        visuals.popup_shadow = WINDOW_SHADOW;
        visuals.faint_bg_color = translucent(255, 255, 255, 12);
        visuals.extreme_bg_color = translucent(6, 8, 12, 240);
        visuals.warn_fg_color = COLOR_TEXT_WARN;
        visuals.error_fg_color = COLOR_TEXT_ERROR;
        visuals.hyperlink_color = COLOR_ACCENT;
        visuals.selection = Selection {
            bg_fill: COLOR_ACCENT_DIM,
            stroke: Stroke::new(1.0_f32, COLOR_ACCENT),
        };

        let widgets = &mut visuals.widgets;
        widgets.noninteractive.bg_fill = COLOR_BG_PANEL;
        widgets.noninteractive.weak_bg_fill = COLOR_BG_PANEL;
        widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, COLOR_BORDER_EDGE);
        widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, COLOR_TEXT_PRIMARY);
        widgets.noninteractive.corner_radius = CornerRadius::same(4);

        widgets.inactive.bg_fill = COLOR_WIDGET_INACTIVE;
        widgets.inactive.weak_bg_fill = translucent(26, 32, 42, 120);
        widgets.inactive.bg_stroke = Stroke::new(1.0_f32, COLOR_BORDER_SOFT);
        widgets.inactive.fg_stroke = Stroke::new(1.0_f32, COLOR_TEXT_PRIMARY);
        widgets.inactive.corner_radius = CornerRadius::same(5);
        widgets.inactive.expansion = 0.0;

        widgets.hovered.bg_fill = COLOR_WIDGET_HOVERED;
        widgets.hovered.weak_bg_fill = translucent(44, 58, 78, 128);
        widgets.hovered.bg_stroke = Stroke::new(1.5_f32, COLOR_ACCENT);
        widgets.hovered.fg_stroke = Stroke::new(1.0_f32, COLOR_TEXT_PRIMARY);
        widgets.hovered.corner_radius = CornerRadius::same(5);
        widgets.hovered.expansion = 1.0;

        widgets.active.bg_fill = COLOR_WIDGET_ACTIVE;
        widgets.active.weak_bg_fill = COLOR_WIDGET_ACTIVE;
        widgets.active.bg_stroke = Stroke::new(1.5_f32, COLOR_ACCENT);
        widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
        widgets.active.corner_radius = CornerRadius::same(5);
        widgets.active.expansion = 1.0;

        widgets.open.bg_fill = COLOR_WIDGET_INACTIVE;
        widgets.open.weak_bg_fill = COLOR_WIDGET_INACTIVE;
        widgets.open.bg_stroke = Stroke::new(1.0_f32, COLOR_ACCENT);
        widgets.open.fg_stroke = Stroke::new(1.0_f32, COLOR_TEXT_PRIMARY);
        widgets.open.corner_radius = CornerRadius::same(5);

        let spacing = &mut style.spacing;
        spacing.item_spacing = Vec2::new(8.0, 5.0);
        spacing.button_padding = Vec2::new(10.0, 5.0);
        spacing.window_margin = Margin::same(12);
        spacing.menu_margin = Margin::same(8);
        spacing.indent = 14.0;
        spacing.scroll.bar_width = 6.0;
        spacing.icon_width = 14.0;
        spacing.icon_spacing = 6.0;

        style.text_styles.insert(
            egui::TextStyle::Heading,
            FontId::new(22.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Body,
            FontId::new(14.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            FontId::new(14.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            FontId::new(12.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Monospace,
            FontId::new(13.0, egui::FontFamily::Monospace),
        );
    });
}

/// Dark translucent frame for in-game HUD surfaces. Use when we want a panel
/// to feel embedded in the scene rather than floating like a dev tool.
pub fn game_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: COLOR_BG_DEEP,
        stroke: Stroke::new(1.0_f32, COLOR_BORDER_SOFT),
        corner_radius: CornerRadius::same(8),
        inner_margin: Margin::same(10),
        outer_margin: Margin::ZERO,
        shadow: WINDOW_SHADOW,
    }
}

/// Full-screen backdrop frame used by menu / loading / settings `CentralPanel`s
/// so text stays readable over whatever the compute presenter paints behind.
pub const fn menu_backdrop_frame() -> egui::Frame {
    egui::Frame {
        fill: translucent(6, 9, 14, 210),
        stroke: Stroke::NONE,
        corner_radius: CornerRadius::ZERO,
        inner_margin: Margin::ZERO,
        outer_margin: Margin::ZERO,
        shadow: Shadow::NONE,
    }
}

#[must_use]
pub const fn accent_color() -> Color32 {
    COLOR_ACCENT
}

#[must_use]
#[allow(dead_code)]
pub const fn weak_text_color() -> Color32 {
    COLOR_TEXT_WEAK
}

#[cfg(test)]
mod tests {
    use super::{
        COLOR_ACCENT_DIM, COLOR_BG_DEEP, COLOR_BG_PANEL, COLOR_BG_TRANSPARENT, COLOR_BORDER_EDGE,
        COLOR_BORDER_SOFT, COLOR_TEXT_PRIMARY, COLOR_TEXT_WEAK, COLOR_WIDGET_ACTIVE,
        COLOR_WIDGET_HOVERED, COLOR_WIDGET_INACTIVE, apply_game_theme,
    };

    #[test]
    fn theme_overrides_core_visuals() {
        let ctx = egui::Context::default();
        apply_game_theme(&ctx);
        let style = ctx.style();
        assert!(style.visuals.dark_mode);
        assert_eq!(style.visuals.panel_fill, COLOR_BG_TRANSPARENT);
        assert_eq!(style.visuals.window_fill, COLOR_BG_DEEP);
        assert!(style.visuals.override_text_color.is_some());
    }

    /// The regression that made the menus unreadable: only the active style was
    /// themed, so a light-mode desktop got egui's stock light widgets.
    #[test]
    fn both_light_and_dark_styles_are_themed() {
        let ctx = egui::Context::default();
        apply_game_theme(&ctx);
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            let style = ctx.style_of(theme);
            assert_eq!(
                style.visuals.window_fill, COLOR_BG_DEEP,
                "{theme:?} style was left at egui's defaults"
            );
            assert_eq!(style.visuals.override_text_color, Some(COLOR_TEXT_PRIMARY));
        }
    }

    /// egui stores colours premultiplied, and treats one whose channels exceed
    /// its alpha as *additive*. `from_rgba_premultiplied(255, 255, 255, 18)` —
    /// the obvious-looking spelling of "white at 7%" — therefore painted solid
    /// white, which is how the HUD ended up ruled by blown-out full-width
    /// lines. Every colour the theme defines must be a real translucent one.
    #[test]
    fn theme_colours_are_translucent_rather_than_additive() {
        let palette = [
            ("bg_deep", COLOR_BG_DEEP),
            ("bg_panel", COLOR_BG_PANEL),
            ("widget_inactive", COLOR_WIDGET_INACTIVE),
            ("widget_hovered", COLOR_WIDGET_HOVERED),
            ("widget_active", COLOR_WIDGET_ACTIVE),
            ("accent_dim", COLOR_ACCENT_DIM),
            ("text_weak", COLOR_TEXT_WEAK),
            ("border_soft", COLOR_BORDER_SOFT),
            ("border_edge", COLOR_BORDER_EDGE),
        ];
        for (name, colour) in palette {
            let brightest = colour.r().max(colour.g()).max(colour.b());
            assert!(
                brightest <= colour.a(),
                "{name} is additive: channels up to {brightest} over alpha {}",
                colour.a()
            );
        }
    }

    /// And the theme must not follow the desktop, or a light-mode machine
    /// would still get light widgets over the game's dark surfaces.
    #[test]
    fn the_theme_does_not_follow_the_desktop() {
        let ctx = egui::Context::default();
        apply_game_theme(&ctx);
        assert_eq!(
            ctx.options(|options| options.theme_preference),
            egui::ThemePreference::Dark
        );
    }
}
