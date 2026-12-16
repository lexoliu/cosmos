//! Minimalist aerospace Pilot Flight HUD overlay rendered when seated in a ship control seat.

use cosmos_physics::{FlightRegime, InputFocus, PilotHudViewModel};
use egui::{Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use crate::ui::frames::{compact_panel_frame, draw_hud_chip};
use crate::ui::visuals::translucent;

/// Bottom-center flight keybind legend text.
#[allow(dead_code)]
pub const PILOT_CONTROL_LEGEND: &str =
    "W/S Pitch · A/D Yaw · Q/E Roll · Shift/Ctrl Throttle · Space Up · F Exit Seat";

/// Optional world navigation context supplied by the client alongside [`PilotHudViewModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(dead_code)]
pub struct PilotNavContext<'a> {
    /// Active dominant planet / SOI body name (e.g. `"Start"` or `"Deep Space"`).
    pub planet_name: Option<&'a str>,
    /// Target planet name and distance in kilometres (`km`), if selected.
    pub target_planet: Option<(&'a str, f64)>,
    /// Radial vertical climb/descent speed in `m/s` (derived from `velocity · radial_up`).
    pub vertical_speed_m_s: Option<f64>,
    /// Ratio of orbital speed to circular orbital speed (`1.0` = circular orbit).
    pub orbital_velocity_ratio: Option<f64>,
}

/// Renders the clean aerospace Pilot Flight HUD when `focus == InputFocus::FlightControl`
/// and `vm.visible` is `true`, leaving the center viewport unobstructed.
#[allow(dead_code)]
pub fn draw_pilot_hud(
    ctx: &egui::Context,
    vm: &PilotHudViewModel,
    nav: PilotNavContext<'_>,
    focus: InputFocus,
) {
    if focus != InputFocus::FlightControl || !vm.visible {
        return;
    }

    draw_top_telemetry_strip(ctx, vm, nav);
    draw_left_propulsion_gauge(ctx, vm);
    draw_right_kinematics_panel(ctx, vm, nav);
    draw_bottom_control_legend(ctx);
}

fn draw_top_telemetry_strip(ctx: &egui::Context, vm: &PilotHudViewModel, nav: PilotNavContext<'_>) {
    let planet_label = nav.planet_name.map_or_else(
        || {
            vm.telemetry
                .active_soi_body_id
                .map_or_else(|| "Deep Space".to_owned(), |id| format!("SOI #{id}"))
        },
        ToOwned::to_owned,
    );
    let agl_text = format_altitude_agl(vm.telemetry.terrain_altitude_m);
    let (regime_text, regime_fill, regime_stroke, regime_fg) = classify_regime_badge(vm);

    egui::Area::new("pilot_hud_top_telemetry".into())
        .anchor(Align2::CENTER_TOP, [0.0, 14.0])
        .order(egui::Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(Margin::symmetric(14, 6))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(10.0, 2.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(planet_label)
                                .font(FontId::proportional(13.0))
                                .strong()
                                .color(Color32::from_rgb(234, 244, 255)),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(format!("AGL {agl_text}"))
                                .font(FontId::monospace(12.5))
                                .strong()
                                .color(Color32::from_rgb(196, 226, 250)),
                        );
                        ui.separator();
                        egui::Frame {
                            fill: regime_fill,
                            stroke: Stroke::new(1.0_f32, regime_stroke),
                            corner_radius: CornerRadius::same(4),
                            inner_margin: Margin::symmetric(7, 2),
                            ..Default::default()
                        }
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(regime_text)
                                    .font(FontId::monospace(11.0))
                                    .strong()
                                    .color(regime_fg),
                            );
                        });
                        if let Some((target_name, dist_km)) = nav.target_planet {
                            ui.separator();
                            let dist_str = format_distance_km(dist_km);
                            ui.label(
                                RichText::new(format!("TGT {target_name} · {dist_str}"))
                                    .font(FontId::monospace(11.5))
                                    .color(Color32::from_rgb(148, 214, 255)),
                            );
                        }
                    });
                });
        });
}

fn draw_left_propulsion_gauge(ctx: &egui::Context, vm: &PilotHudViewModel) {
    let throttle = vm.throttle_bar_fraction.clamp(0.0, 1.0);
    #[expect(clippy::cast_possible_truncation)]
    let fuel_fraction = (vm.telemetry.fuel_percent as f32 / 100.0).clamp(0.0, 1.0);

    egui::Area::new("pilot_hud_left_propulsion".into())
        .anchor(Align2::LEFT_CENTER, [18.0, 0.0])
        .order(egui::Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(Margin::symmetric(10, 10))
                .show(ui, |ui| {
                    ui.set_width(96.0);
                    ui.set_max_width(104.0);
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                    ui.horizontal(|ui| {
                        // Compact vertical throttle bar (0-100%).
                        ui.allocate_ui_with_layout(
                            Vec2::new(44.0, 144.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new("THR")
                                            .font(FontId::monospace(10.0))
                                            .color(Color32::from_rgb(168, 194, 220)),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                let throttle_color = if throttle > 0.90 {
                                    Color32::from_rgb(255, 146, 82)
                                } else if throttle > 0.65 {
                                    Color32::from_rgb(250, 206, 98)
                                } else {
                                    Color32::from_rgb(96, 196, 248)
                                };
                                draw_vertical_gauge(
                                    ui,
                                    Vec2::new(12.0, 104.0),
                                    throttle,
                                    throttle_color,
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&vm.throttle_text)
                                            .font(FontId::monospace(11.0))
                                            .strong()
                                            .color(Color32::from_rgb(232, 242, 252)),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            },
                        );

                        // Compact vertical fuel bar (%).
                        ui.allocate_ui_with_layout(
                            Vec2::new(44.0, 144.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new("FUEL")
                                            .font(FontId::monospace(10.0))
                                            .color(Color32::from_rgb(168, 194, 220)),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                let fuel_color = if fuel_fraction < 0.15 {
                                    Color32::from_rgb(248, 104, 104)
                                } else if fuel_fraction < 0.35 {
                                    Color32::from_rgb(250, 196, 86)
                                } else {
                                    Color32::from_rgb(104, 226, 152)
                                };
                                draw_vertical_gauge(
                                    ui,
                                    Vec2::new(12.0, 104.0),
                                    fuel_fraction,
                                    fuel_color,
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&vm.fuel_text)
                                            .font(FontId::monospace(11.0))
                                            .strong()
                                            .color(fuel_color),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            },
                        );
                    });

                    ui.add_space(2.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(96.0, 22.0),
                        egui::Layout::top_down(egui::Align::Center),
                        |ui| {
                            draw_hud_chip(ui, &vm.sas_label, vm.telemetry.sas_enabled);
                        },
                    );
                });
        });
}

fn draw_right_kinematics_panel(
    ctx: &egui::Context,
    vm: &PilotHudViewModel,
    nav: PilotNavContext<'_>,
) {
    let vertical_speed = nav
        .vertical_speed_m_s
        .unwrap_or_else(|| vm.telemetry.horizon.pitch_rad.sin() * vm.telemetry.surface_speed_m_s);
    let vspd_color = if vertical_speed >= 0.5 {
        Color32::from_rgb(124, 232, 166)
    } else if vertical_speed <= -15.0 {
        Color32::from_rgb(250, 128, 120)
    } else if vertical_speed <= -3.0 {
        Color32::from_rgb(250, 198, 98)
    } else {
        Color32::from_rgb(212, 226, 240)
    };

    egui::Area::new("pilot_hud_right_kinematics".into())
        .anchor(Align2::RIGHT_CENTER, [-18.0, 0.0])
        .order(egui::Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width(142.0);
                    ui.set_max_width(152.0);
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);

                    draw_telemetry_row(ui, "SPD", &vm.speed_text, Color32::from_rgb(236, 244, 252));
                    draw_telemetry_row(ui, "V/S", &format!("{vertical_speed:+.1} m/s"), vspd_color);

                    if let Some(ratio) = nav.orbital_velocity_ratio {
                        let ratio_pct = (ratio.max(0.0) * 100.0).round();
                        let ratio_color = if (0.95..=1.10).contains(&ratio) {
                            Color32::from_rgb(116, 234, 164)
                        } else {
                            Color32::from_rgb(164, 214, 252)
                        };
                        draw_telemetry_row(ui, "ORB", &format!("{ratio_pct:.0}%"), ratio_color);
                    } else if let Some(orb) = &vm.orbital_readout {
                        draw_telemetry_row(
                            ui,
                            "AP",
                            &orb.apoapsis_text,
                            Color32::from_rgb(164, 214, 252),
                        );
                        draw_telemetry_row(
                            ui,
                            "PE",
                            &orb.periapsis_text,
                            Color32::from_rgb(164, 214, 252),
                        );
                    } else {
                        draw_telemetry_row(ui, "ORB", "SUB", Color32::from_rgb(164, 186, 208));
                    }
                });
        });
}

fn draw_bottom_control_legend(ctx: &egui::Context) {
    egui::Area::new("pilot_hud_control_legend".into())
        .anchor(Align2::CENTER_BOTTOM, [0.0, -14.0])
        .order(egui::Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(Margin::symmetric(12, 5))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(PILOT_CONTROL_LEGEND)
                            .font(FontId::monospace(10.5))
                            .color(Color32::from_rgb(176, 198, 220)),
                    );
                });
        });
}

fn draw_telemetry_row(ui: &mut egui::Ui, label: &str, value: &str, value_color: Color32) {
    ui.allocate_ui_with_layout(
        Vec2::new(142.0, 18.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(label)
                        .font(FontId::monospace(10.5))
                        .color(Color32::from_rgb(156, 182, 208)),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(value)
                            .font(FontId::monospace(12.0))
                            .strong()
                            .color(value_color),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );
            });
        },
    );
}

fn draw_vertical_gauge(ui: &mut egui::Ui, size: Vec2, fraction: f32, fill_color: Color32) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, translucent(18, 24, 34, 210));
    painter.rect_stroke(
        rect,
        3.0,
        Stroke::new(1.0_f32, translucent(180, 214, 240, 48)),
        egui::StrokeKind::Inside,
    );

    let clamped = fraction.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let inner = rect.shrink(1.5);
        let fill_h = inner.height() * clamped;
        let fill_rect = Rect::from_min_max(
            Pos2::new(inner.min.x, inner.max.y - fill_h),
            Pos2::new(inner.max.x, inner.max.y),
        );
        painter.rect_filled(fill_rect, 2.0, fill_color);
    }
}

fn classify_regime_badge(vm: &PilotHudViewModel) -> (&'static str, Color32, Color32, Color32) {
    match vm.telemetry.flight_regime {
        FlightRegime::Atmospheric => (
            "ATMO",
            translucent(34, 96, 148, 150),
            translucent(118, 198, 255, 130),
            Color32::from_rgb(154, 220, 255),
        ),
        FlightRegime::Transition => (
            "TRANSIT",
            translucent(118, 86, 28, 155),
            translucent(245, 194, 88, 135),
            Color32::from_rgb(255, 212, 118),
        ),
        FlightRegime::Space => {
            let in_bound_orbit = vm
                .telemetry
                .orbital
                .is_some_and(|orb| orb.eccentricity < 1.0 && orb.periapsis_m > 0.0);
            if in_bound_orbit {
                (
                    "ORBIT",
                    translucent(30, 102, 66, 155),
                    translucent(104, 226, 154, 135),
                    Color32::from_rgb(148, 244, 186),
                )
            } else {
                (
                    "SPACE",
                    translucent(54, 62, 124, 155),
                    translucent(154, 168, 255, 130),
                    Color32::from_rgb(196, 206, 255),
                )
            }
        }
    }
}

#[allow(dead_code)]
fn format_altitude_agl(altitude_m: f64) -> String {
    if !altitude_m.is_finite() {
        return "0 m".to_owned();
    }
    if altitude_m.abs() >= 10_000.0 {
        format!("{:.1} km", altitude_m / 1000.0)
    } else {
        format!("{altitude_m:.0} m")
    }
}

fn format_distance_km(distance_km: f64) -> String {
    if !distance_km.is_finite() || distance_km < 0.0 {
        return "0 km".to_owned();
    }
    if distance_km >= 100.0 {
        format!("{distance_km:.0} km")
    } else {
        format!("{distance_km:.1} km")
    }
}

#[cfg(test)]
mod tests {
    use cosmos_physics::{
        ArtificialHorizon, FlightRegime, InputFocus, PilotHudTelemetry, PilotHudViewModel,
        PilotOrbitalElements,
    };

    use super::{PilotNavContext, classify_regime_badge, draw_pilot_hud, format_altitude_agl};

    fn sample_vm(visible: bool, regime: FlightRegime, bound_orbit: bool) -> PilotHudViewModel {
        let orbital = bound_orbit.then_some(PilotOrbitalElements {
            active_soi_body_id: 1,
            apoapsis_m: Some(28_000.0),
            periapsis_m: 12_000.0,
            apoapsis_radius_m: Some(68_000.0),
            periapsis_radius_m: 52_000.0,
            semi_major_axis_m: 60_000.0,
            eccentricity: 0.13,
            inclination_rad: 0.05,
            orbital_period_s: Some(360.0),
            time_to_apoapsis_s: Some(90.0),
            time_to_periapsis_s: Some(270.0),
        });
        PilotHudViewModel {
            visible,
            telemetry: PilotHudTelemetry {
                surface_speed_m_s: 185.0,
                orbital_speed_m_s: 340.0,
                vertical_speed_m_s: 14.2,
                terrain_altitude_m: 14_250.0,
                sea_level_altitude_m: 14_300.0,
                fuel_remaining_kg: 780.0,
                fuel_capacity_kg: 1000.0,
                fuel_fraction: 0.78,
                fuel_percent: 78.0,
                horizon: ArtificialHorizon::default(),
                throttle_fraction: 0.80,
                throttle_percent: 80.0,
                total_thrust_n: 24_000.0,
                sas_enabled: true,
                rcs_enabled: true,
                gear_deployed: false,
                hover_enabled: false,
                flight_regime: regime,
                atmosphere_density_kg_m3: 0.0,
                active_soi_body_id: Some(1),
                orbital,
                target_planet_distance_m: Some(42_500.0),
            },
            speed_text: "340 m/s".to_owned(),
            vertical_speed_text: "+14 m/s".to_owned(),
            altitude_text: "14250 m".to_owned(),
            fuel_text: "78%".to_owned(),
            throttle_bar_fraction: 0.80,
            throttle_text: "80%".to_owned(),
            thrust_text: "24000 N".to_owned(),
            sas_label: "SAS: ON".to_owned(),
            rcs_label: "RCS: ON".to_owned(),
            gear_label: "Gear: UP".to_owned(),
            hover_label: "Hover: OFF".to_owned(),
            orbital_readout: None,
            target_distance_text: Some("42.5 km".to_owned()),
        }
    }

    #[test]
    fn formats_altitude_and_regime_badges_cleanly() {
        assert_eq!(format_altitude_agl(450.0), "450 m");
        assert_eq!(format_altitude_agl(14_250.0), "14.2 km");

        let atmo = sample_vm(true, FlightRegime::Atmospheric, false);
        assert_eq!(classify_regime_badge(&atmo).0, "ATMO");

        let space = sample_vm(true, FlightRegime::Space, false);
        assert_eq!(classify_regime_badge(&space).0, "SPACE");

        let orbit = sample_vm(true, FlightRegime::Space, true);
        assert_eq!(classify_regime_badge(&orbit).0, "ORBIT");
    }

    #[test]
    fn renders_pilot_hud_only_when_flight_control_active() {
        let vm = sample_vm(true, FlightRegime::Space, true);
        let nav = PilotNavContext {
            planet_name: Some("Start"),
            target_planet: Some(("Luna", 42.5)),
            vertical_speed_m_s: Some(14.2),
            orbital_velocity_ratio: Some(0.98),
        };
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            draw_pilot_hud(ctx, &vm, nav, InputFocus::PlayerMovement);
            draw_pilot_hud(ctx, &vm, nav, InputFocus::FlightControl);
        });
    }

    #[test]
    fn pilot_hud_panels_stay_compact_and_non_overlapping_in_1280x720() {
        let vm = sample_vm(true, FlightRegime::Atmospheric, false);
        let nav = PilotNavContext {
            planet_name: Some("Terra"),
            target_planet: Some(("Desert", 52.4)),
            vertical_speed_m_s: Some(12.5),
            orbital_velocity_ratio: None,
        };
        let ctx = egui::Context::default();
        let input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };
        for _ in 0..3 {
            let _ = ctx.run(input(), |ctx| {
                draw_pilot_hud(ctx, &vm, nav, InputFocus::FlightControl);
            });
        }
        let top = ctx
            .memory(|m| m.area_rect(egui::Id::new("pilot_hud_top_telemetry")))
            .expect("top telemetry strip laid out");
        let left = ctx
            .memory(|m| m.area_rect(egui::Id::new("pilot_hud_left_propulsion")))
            .expect("left propulsion panel laid out");
        let right = ctx
            .memory(|m| m.area_rect(egui::Id::new("pilot_hud_right_kinematics")))
            .expect("right kinematics panel laid out");
        let bottom = ctx
            .memory(|m| m.area_rect(egui::Id::new("pilot_hud_control_legend")))
            .expect("bottom control legend laid out");

        for (name, rect) in [
            ("top", top),
            ("left", left),
            ("right", right),
            ("bottom", bottom),
        ] {
            assert!(
                rect.min.x >= 0.0
                    && rect.min.y >= 0.0
                    && rect.max.x <= 1280.0
                    && rect.max.y <= 720.0,
                "{name} pilot HUD area must stay inside 1280x720, got {rect:?}"
            );
        }
        assert!(
            left.width() <= 140.0 && left.height() <= 240.0,
            "left propulsion card must remain compact at left edge, got {left:?}"
        );
        assert!(
            right.width() <= 200.0 && right.height() <= 180.0,
            "right kinematics card must remain compact at right edge, got {right:?}"
        );
        assert!(
            !left.intersects(right)
                && !left.intersects(top)
                && !left.intersects(bottom)
                && !right.intersects(top)
                && !right.intersects(bottom)
                && !top.intersects(bottom),
            "pilot HUD areas must not overlap: top={top:?} left={left:?} right={right:?} bottom={bottom:?}"
        );
    }
}
