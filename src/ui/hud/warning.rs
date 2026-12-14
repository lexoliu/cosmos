use std::f32::consts::{FRAC_PI_3, TAU};
use std::time::Duration;

use egui::epaint::{Mesh, Vertex};
use egui::{Align2, Color32, CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};

use crate::interaction::{
    WarningOverlayEntryViewModel, WarningOverlayKind, WarningOverlayViewModel,
};
use crate::ui::frames::compact_panel_frame;
use crate::ui::visuals::translucent;

/// Angular perimeter resolution for the seamless multi-ring screen-edge vignette mesh.
const VIGNETTE_SEGMENTS: usize = 96;
/// Radial gradient bands from the transparent inner contour (`0.0`) to the viewport border (`1.0`).
const VIGNETTE_RINGS: usize = 5;
/// Number of deterministic frost crystal clusters anchored around the viewport perimeter.
const FROST_CLUSTER_COUNT: usize = 44;

/// Renders smooth screen-edge hazard overlays (including organic crystalline frost for
/// hypothermia) on the background layer and sleek status pills below the top compass/hint bar.
pub fn draw_warning_overlay(
    ctx: &egui::Context,
    warning_overlay: &WarningOverlayViewModel,
    frame_index: u32,
    has_active_hint: bool,
) {
    if warning_overlay.entries.is_empty() {
        return;
    }

    let time_s = animation_time_seconds(ctx, frame_index);
    let screen_rect = ctx.content_rect();
    if screen_rect.width() <= 1.0 || screen_rect.height() <= 1.0 {
        return;
    }

    // Paint viewport-edge hazard effects behind crisp HUD chrome so the compass, hotbar,
    // hearts, and pause menu stay legible instead of being washed over by translucent bars.
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("warning_vignette"),
    ));

    for entry in &warning_overlay.entries {
        let severity = (f32::from(entry.strength_percent) / 100.0).clamp(0.0, 1.0);
        match entry.kind {
            WarningOverlayKind::Freezing => {
                paint_freezing_overlay(&painter, screen_rect, severity, time_s);
            }
            kind => {
                paint_smooth_hazard_vignette(&painter, screen_rect, kind, severity, time_s);
            }
        }
    }

    let banner_entries: Vec<&WarningOverlayEntryViewModel> = warning_overlay
        .entries
        .iter()
        .filter(|entry| entry.show_banner)
        .collect();
    if !banner_entries.is_empty() {
        let top_offset = if has_active_hint { 92.0 } else { 56.0 };
        egui::Area::new("warning_overlay_text".into())
            .order(egui::Order::Middle)
            .anchor(Align2::CENTER_TOP, [0.0, top_offset])
            .interactable(false)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                    for entry in &banner_entries {
                        draw_warning_pill(ui, entry, time_s);
                    }
                });
            });
    }

    // Keep the frost shimmer / pulse gliding smoothly even when the camera is stationary.
    ctx.request_repaint_after(Duration::from_millis(33));
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn animation_time_seconds(ctx: &egui::Context, frame_index: u32) -> f32 {
    let input_time = ctx.input(|input| input.time);
    if input_time > 0.0 && input_time.is_finite() {
        input_time as f32
    } else {
        (frame_index as f32) / 60.0
    }
}

/// Renders the layered glacial hypothermia effect:
/// 1. Seamless multi-ring frosted mist mesh with organic angular contour and corner bias.
/// 2. Translucent crystalline ice wedges growing inward from the corners and perimeter.
/// 3. Branched 60-degree dendritic frost ferns with subtle specular ice shimmer.
fn paint_freezing_overlay(
    painter: &egui::Painter,
    screen_rect: egui::Rect,
    severity: f32,
    time_s: f32,
) {
    // Calm glacial breathing modulation (~0.30 Hz) — never a rapid frame strobe.
    let breathe = (time_s * 1.9).sin().mul_add(0.055, 0.945);
    let mist_depth = severity.sqrt().mul_add(0.24, 0.05);
    let mist_mesh = build_vignette_mesh(
        screen_rect,
        mist_depth,
        VignetteStyle {
            outer_rgb: (88, 168, 236),
            mid_rgb: (206, 236, 255),
            peak_alpha: (severity.powf(0.82) * 142.0 * breathe).clamp(10.0, 155.0),
            corner_boost: 1.35,
            organic_amp: 0.24,
            phase: time_s * 0.14,
            falloff_power: 2.15,
        },
    );
    painter.add(egui::Shape::mesh(mist_mesh));

    // Crisp outer frost rim highlight right along the viewport perimeter.
    let rim_mesh = build_vignette_mesh(
        screen_rect,
        mist_depth * 0.42,
        VignetteStyle {
            outer_rgb: (224, 246, 255),
            mid_rgb: (172, 224, 255),
            peak_alpha: (severity.powf(0.9) * 86.0 * breathe).clamp(0.0, 96.0),
            corner_boost: 1.55,
            organic_amp: 0.34,
            phase: time_s.mul_add(0.14, 1.7),
            falloff_power: 2.8,
        },
    );
    painter.add(egui::Shape::mesh(rim_mesh));

    paint_frost_crystals(painter, screen_rect, severity, time_s);
}

#[derive(Clone, Copy)]
struct VignetteStyle {
    outer_rgb: (u8, u8, u8),
    mid_rgb: (u8, u8, u8),
    peak_alpha: f32,
    corner_boost: f32,
    organic_amp: f32,
    phase: f32,
    falloff_power: f32,
}

/// Builds a seamless closed triangulated vignette mesh around `screen_rect` with exact coverage
/// of all four viewport corners on any aspect ratio, zero overlap seams, and smooth per-vertex
/// alpha falloff from `0` inside to `peak_alpha` at the edge.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn build_vignette_mesh(screen_rect: egui::Rect, base_depth: f32, style: VignetteStyle) -> Mesh {
    let center = screen_rect.center();
    let ring_stride = VIGNETTE_RINGS + 1;

    let mut mesh = Mesh::default();
    mesh.vertices.reserve(VIGNETTE_SEGMENTS * ring_stride);
    mesh.indices.reserve(VIGNETTE_SEGMENTS * VIGNETTE_RINGS * 6);

    for seg in 0..VIGNETTE_SEGMENTS {
        let (outer, corner_factor) = rect_perimeter_sample(screen_rect, seg, VIGNETTE_SEGMENTS);
        let theta = (outer.y - center.y).atan2(outer.x - center.x);

        // Multi-harmonic organic wave breaks up geometric monotony along the inner frost boundary.
        let wave = theta.mul_add(13.0, 2.3).sin().mul_add(
            0.20,
            style
                .phase
                .mul_add(-0.7, theta.mul_add(7.0, -1.15))
                .sin()
                .mul_add(0.35, (theta.mul_add(3.0, 0.4) + style.phase).sin() * 0.45),
        );
        let local_depth = (base_depth
            * corner_factor.mul_add(style.corner_boost, 1.0)
            * wave.mul_add(style.organic_amp, 1.0))
        .clamp(0.02, 0.62);

        let inward = center - outer;
        for ring in 0..=VIGNETTE_RINGS {
            let t = ring as f32 / VIGNETTE_RINGS as f32; // 0.0 = inner transparent edge, 1.0 = border
            let pos = outer + inward * (local_depth * (1.0 - t));
            let shaped = t.powf(style.falloff_power);
            let corner_alpha_scale = corner_factor.mul_add(0.28, 0.82);
            let alpha = (style.peak_alpha * shaped * corner_alpha_scale)
                .round()
                .clamp(0.0, 255.0) as u8;
            let color_blend = t.powf(1.35);
            let r = lerp_u8(style.mid_rgb.0, style.outer_rgb.0, color_blend);
            let g = lerp_u8(style.mid_rgb.1, style.outer_rgb.1, color_blend);
            let b = lerp_u8(style.mid_rgb.2, style.outer_rgb.2, color_blend);

            mesh.vertices.push(Vertex {
                pos,
                uv: egui::epaint::WHITE_UV,
                color: translucent(r, g, b, alpha),
            });
        }
    }

    for seg in 0..VIGNETTE_SEGMENTS {
        let next_seg = (seg + 1) % VIGNETTE_SEGMENTS;
        let base_a = (seg * ring_stride) as u32;
        let base_b = (next_seg * ring_stride) as u32;
        for ring in 0..VIGNETTE_RINGS {
            let r = ring as u32;
            let i00 = base_a + r;
            let i01 = base_a + r + 1;
            let i10 = base_b + r;
            let i11 = base_b + r + 1;
            mesh.indices
                .extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }

    mesh
}

/// Samples point `seg` of `total` clockwise along the four sides of `rect`, landing directly on
/// all four exact corners when `total` is a multiple of 4.
#[expect(clippy::cast_precision_loss)]
fn rect_perimeter_sample(rect: egui::Rect, seg: usize, total: usize) -> (Pos2, f32) {
    let per_side = (total / 4).max(1);
    let side = (seg / per_side).min(3);
    let frac = (seg % per_side) as f32 / per_side as f32;
    let point = match side {
        0 => Pos2::new(frac.mul_add(rect.width(), rect.min.x), rect.min.y),
        1 => Pos2::new(rect.max.x, frac.mul_add(rect.height(), rect.min.y)),
        2 => Pos2::new(frac.mul_add(-rect.width(), rect.max.x), rect.max.y),
        _ => Pos2::new(rect.min.x, frac.mul_add(-rect.height(), rect.max.y)),
    };
    let center = rect.center();
    let nx = ((point.x - center.x) / (rect.width() * 0.5).max(1.0))
        .abs()
        .min(1.0);
    let ny = ((point.y - center.y) / (rect.height() * 0.5).max(1.0))
        .abs()
        .min(1.0);
    (point, (nx * ny).powf(1.2))
}

/// Intersects a ray from `center` at angle `theta` with the rectangle `[center ± (half_w, half_h)]`
/// and returns `(perimeter_point, corner_proximity)` where `corner_proximity ∈ [0, 1]` peaks at
/// the four screen corners.
fn rect_perimeter_point(center: Pos2, half_w: f32, half_h: f32, theta: f32) -> (Pos2, f32) {
    let (sin_t, cos_t) = theta.sin_cos();
    let tx = if cos_t.abs() > 1e-5 {
        half_w / cos_t.abs()
    } else {
        f32::INFINITY
    };
    let ty = if sin_t.abs() > 1e-5 {
        half_h / sin_t.abs()
    } else {
        f32::INFINITY
    };
    let dist = tx.min(ty);
    let point = Pos2::new(
        f32::mul_add(cos_t, dist, center.x),
        f32::mul_add(sin_t, dist, center.y),
    );
    let nx = ((point.x - center.x) / half_w.max(1.0)).abs().min(1.0);
    let ny = ((point.y - center.y) / half_h.max(1.0)).abs().min(1.0);
    let corner_proximity = (nx * ny).powf(1.2);
    (point, corner_proximity)
}

/// Draws deterministic ice crystal wedges and branching 60-degree dendritic frost ferns creeping
/// inward from the corners and perimeter edges as hypothermia severity increases.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn paint_frost_crystals(
    painter: &egui::Painter,
    screen_rect: egui::Rect,
    severity: f32,
    time_s: f32,
) {
    let center = screen_rect.center();
    let half_w = screen_rect.width() * 0.5;
    let half_h = screen_rect.height() * 0.5;
    let min_dim = screen_rect.width().min(screen_rect.height());

    let corner_angle = half_h.atan2(half_w);
    let corner_angles = [
        corner_angle,
        std::f32::consts::PI - corner_angle,
        std::f32::consts::PI + corner_angle,
        TAU - corner_angle,
    ];

    let mut shard_mesh = Mesh::default();
    shard_mesh.vertices.reserve(FROST_CLUSTER_COUNT * 12);
    shard_mesh.indices.reserve(FROST_CLUSTER_COUNT * 12);
    let mut dendrites: Vec<(Pos2, Vec2, f32, f32, u8)> = Vec::with_capacity(FROST_CLUSTER_COUNT);

    for idx in 0..FROST_CLUSTER_COUNT {
        let seed = idx as u32;
        let h0 = hash_unit(seed.wrapping_mul(73) ^ 0x9E37_79B9);
        let h1 = hash_unit(seed.wrapping_mul(151) ^ 0x85EB_CA6B);
        let h2 = hash_unit(seed.wrapping_mul(283) ^ 0xC2B2_AE35);

        // Concentrate clusters near the true aspect-aware viewport corners while sprinkling
        // smaller frost ferns along the top, bottom, and side borders.
        let theta = if idx < 24 {
            let corner_base = corner_angles[idx % 4];
            (h0 - 0.5).mul_add(0.46, corner_base)
        } else {
            (h0 - 0.5).mul_add(
                0.22,
                ((idx - 24) as f32 / (FROST_CLUSTER_COUNT - 24) as f32) * TAU,
            )
        };

        let (anchor, corner_factor) = rect_perimeter_point(center, half_w, half_h, theta);
        // Corner crystals appear earliest; edge crystals join as hypothermia intensifies.
        let appear_threshold = (1.0 - corner_factor).mul_add(0.42, h1 * 0.24);
        if severity <= appear_threshold {
            continue;
        }
        let growth = ((severity - appear_threshold) / 0.38).clamp(0.0, 1.0);
        let growth_smooth = growth * growth * 2.0f32.mul_add(-growth, 3.0);

        let to_center = (center - anchor).normalized();
        let angle_jitter = (h2 - 0.5) * 0.52;
        let dir = rotate_vec(to_center, angle_jitter);

        let length =
            min_dim * corner_factor.mul_add(0.095, 0.048) * h1.mul_add(0.45, 0.72) * growth_smooth;
        if length < 4.0 {
            continue;
        }

        let shimmer = h0.mul_add(TAU, time_s * 1.15).sin().mul_add(0.14, 0.86);
        let shard_alpha = (growth_smooth * severity.sqrt() * 88.0 * shimmer)
            .round()
            .clamp(0.0, 115.0) as u8;
        let base_half_width = length * h2.mul_add(0.08, 0.14);
        append_frost_wedge(
            &mut shard_mesh,
            anchor,
            dir,
            length,
            base_half_width,
            shard_alpha,
        );

        let line_alpha = (growth_smooth * severity.sqrt() * 112.0 * shimmer)
            .round()
            .clamp(0.0, 140.0) as u8;
        dendrites.push((anchor, dir, length, growth_smooth, line_alpha));
    }

    // Draw translucent ice wedges first, then crisp specular frost dendrites on top.
    if !shard_mesh.vertices.is_empty() {
        painter.add(egui::Shape::mesh(shard_mesh));
    }
    for (anchor, dir, length, growth_smooth, line_alpha) in dendrites {
        paint_frost_dendrite(painter, anchor, dir, length, growth_smooth, line_alpha);
    }
}

/// Appends a two-facet translucent ice wedge fading smoothly to zero alpha at its tip.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn append_frost_wedge(
    mesh: &mut Mesh,
    anchor: Pos2,
    dir: Vec2,
    length: f32,
    base_half_width: f32,
    alpha: u8,
) {
    let perp = Vec2::new(-dir.y, dir.x);
    let tip = anchor + dir * length;
    let left_base = anchor - perp * base_half_width;
    let right_base = anchor + perp * base_half_width;
    let mid_ridge = anchor + dir * (length * 0.48);

    let v_base = mesh.vertices.len() as u32;
    let c_root = translucent(190, 234, 255, alpha);
    let c_mid = translucent(236, 250, 255, (f32::from(alpha) * 0.75) as u8);
    let c_edge = translucent(135, 205, 252, (f32::from(alpha) * 0.45) as u8);
    let c_tip = translucent(236, 250, 255, 0);
    mesh.vertices.extend_from_slice(&[
        Vertex {
            pos: anchor,
            uv: egui::epaint::WHITE_UV,
            color: c_root,
        },
        Vertex {
            pos: left_base,
            uv: egui::epaint::WHITE_UV,
            color: c_edge,
        },
        Vertex {
            pos: right_base,
            uv: egui::epaint::WHITE_UV,
            color: c_edge,
        },
        Vertex {
            pos: mid_ridge,
            uv: egui::epaint::WHITE_UV,
            color: c_mid,
        },
        Vertex {
            pos: tip,
            uv: egui::epaint::WHITE_UV,
            color: c_tip,
        },
    ]);
    mesh.indices.extend_from_slice(&[
        v_base,
        v_base + 1,
        v_base + 3,
        v_base + 1,
        v_base + 4,
        v_base + 3,
        v_base,
        v_base + 3,
        v_base + 2,
        v_base + 2,
        v_base + 3,
        v_base + 4,
    ]);
}

/// Paints a 60-degree branching frost dendrite spine and side needles.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn paint_frost_dendrite(
    painter: &egui::Painter,
    anchor: Pos2,
    dir: Vec2,
    length: f32,
    growth_smooth: f32,
    line_alpha: u8,
) {
    let tip = anchor + dir * length;
    let spine_color = translucent(228, 248, 255, line_alpha);
    let branch_color = translucent(196, 236, 255, (f32::from(line_alpha) * 0.72) as u8);

    painter.line_segment([anchor, tip], Stroke::new(1.15_f32, spine_color));

    let branch_count: u8 = if growth_smooth > 0.65 { 3 } else { 2 };
    let left_dir = rotate_vec(dir, FRAC_PI_3);
    let right_dir = rotate_vec(dir, -FRAC_PI_3);
    for b in 0..branch_count {
        let frac = f32::from(b).mul_add(0.22, 0.28);
        let origin = anchor + dir * (length * frac);
        let branch_len = length * f32::from(b).mul_add(-0.09, 0.42) * growth_smooth;
        painter.line_segment(
            [origin, origin + left_dir * branch_len],
            Stroke::new(0.85_f32, branch_color),
        );
        painter.line_segment(
            [origin, origin + right_dir * branch_len],
            Stroke::new(0.85_f32, branch_color),
        );
    }
}

/// Renders smooth zero-seam screen-edge vignettes for non-freezing survival hazards.
fn paint_smooth_hazard_vignette(
    painter: &egui::Painter,
    screen_rect: egui::Rect,
    kind: WarningOverlayKind,
    severity: f32,
    time_s: f32,
) {
    let (outer_rgb, mid_rgb, pulse, depth, peak_scale) = match kind {
        WarningOverlayKind::LowHealth => {
            // Natural physiological heartbeat cadence (~1.0 Hz).
            let beat = (time_s * TAU).sin().max(0.0).powi(3).mul_add(0.24, 0.76);
            ((220, 38, 42), (165, 24, 30), beat, 0.16, 138.0)
        }
        WarningOverlayKind::Overheating => {
            let shimmer = (time_s * 2.8).sin().mul_add(0.08, 0.92);
            ((248, 128, 46), (255, 192, 92), shimmer, 0.16, 118.0)
        }
        WarningOverlayKind::LowOxygen => {
            let throb = (time_s * 2.4).sin().mul_add(0.09, 0.91);
            ((10, 14, 24), (24, 34, 52), throb, 0.24, 175.0)
        }
        WarningOverlayKind::Radiation => {
            let flicker = (time_s * 5.7).sin().mul_add(0.05, 0.95);
            ((118, 224, 92), (168, 240, 116), flicker, 0.14, 96.0)
        }
        WarningOverlayKind::Freezing => return,
    };

    let mesh = build_vignette_mesh(
        screen_rect,
        severity.sqrt().mul_add(depth, 0.04),
        VignetteStyle {
            outer_rgb,
            mid_rgb,
            peak_alpha: (severity.powf(0.85) * peak_scale * pulse).clamp(8.0, 185.0),
            corner_boost: 1.15,
            organic_amp: 0.08,
            phase: time_s * 0.2,
            falloff_power: 2.2,
        },
    );
    painter.add(egui::Shape::mesh(mesh));
}

fn draw_warning_pill(ui: &mut egui::Ui, entry: &WarningOverlayEntryViewModel, time_s: f32) {
    let accent = warning_accent_color(entry.kind);
    let breathe = (time_s * 2.2).sin().mul_add(0.15, 0.85);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let border_alpha = (115.0 * breathe).round().clamp(40.0, 180.0) as u8;

    let frame = egui::Frame {
        fill: compact_panel_frame().fill,
        stroke: Stroke::new(
            1.0_f32,
            translucent(accent.r(), accent.g(), accent.b(), border_alpha),
        ),
        corner_radius: CornerRadius::same(12),
        inner_margin: Margin::symmetric(10, 4),
        shadow: compact_panel_frame().shadow,
        ..Default::default()
    };

    frame.show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), egui::Sense::hover());
            draw_warning_icon(&ui.painter_at(icon_rect), icon_rect, entry.kind, accent);
            ui.label(
                RichText::new(&entry.label)
                    .small()
                    .strong()
                    .color(Color32::from_rgb(236, 245, 255)),
            );
            if let Some(detail) = &entry.detail {
                ui.label(RichText::new(detail).small().monospace().color(accent));
            }
        });
    });
}

fn draw_warning_icon(
    painter: &egui::Painter,
    rect: egui::Rect,
    kind: WarningOverlayKind,
    color: Color32,
) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.44;
    match kind {
        WarningOverlayKind::Freezing => {
            // Crisp 6-pointed snowflake icon.
            for arm in 0u8..3 {
                let angle = f32::from(arm) * FRAC_PI_3;
                let dir = Vec2::new(angle.cos(), angle.sin()) * r;
                painter.line_segment([c - dir, c + dir], Stroke::new(1.25_f32, color));
            }
            painter.circle_filled(c, 1.3, Color32::from_rgb(236, 250, 255));
        }
        WarningOverlayKind::Overheating => {
            painter.circle_filled(c, r * 0.55, color);
            for ray in 0u8..6 {
                let angle = f32::from(ray) * FRAC_PI_3;
                let dir = Vec2::new(angle.cos(), angle.sin());
                painter.line_segment(
                    [c + dir * (r * 0.72), c + dir * r],
                    Stroke::new(1.1_f32, color),
                );
            }
        }
        WarningOverlayKind::LowHealth => {
            painter.line_segment(
                [
                    Pos2::new(r.mul_add(-0.75, c.x), c.y),
                    Pos2::new(r.mul_add(0.75, c.x), c.y),
                ],
                Stroke::new(1.8_f32, color),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x, r.mul_add(-0.75, c.y)),
                    Pos2::new(c.x, r.mul_add(0.75, c.y)),
                ],
                Stroke::new(1.8_f32, color),
            );
        }
        WarningOverlayKind::LowOxygen => {
            painter.circle_stroke(c, r * 0.78, Stroke::new(1.3_f32, color));
            painter.circle_filled(
                Pos2::new(r.mul_add(-0.25, c.x), r.mul_add(-0.25, c.y)),
                1.2,
                Color32::from_rgb(225, 240, 255),
            );
        }
        WarningOverlayKind::Radiation => {
            painter.circle_filled(c, 1.6, color);
            for spoke in 0u8..3 {
                let angle = f32::from(spoke).mul_add(TAU / 3.0, -std::f32::consts::FRAC_PI_2);
                let dir = Vec2::new(angle.cos(), angle.sin());
                painter.line_segment(
                    [c + dir * (r * 0.42), c + dir * r],
                    Stroke::new(2.0_f32, color),
                );
            }
        }
    }
}

const fn warning_accent_color(kind: WarningOverlayKind) -> Color32 {
    match kind {
        WarningOverlayKind::LowHealth => Color32::from_rgb(255, 102, 102),
        WarningOverlayKind::Freezing => Color32::from_rgb(138, 212, 255),
        WarningOverlayKind::Overheating => Color32::from_rgb(255, 168, 86),
        WarningOverlayKind::LowOxygen => Color32::from_rgb(154, 198, 240),
        WarningOverlayKind::Radiation => Color32::from_rgb(156, 242, 128),
    }
}

fn rotate_vec(v: Vec2, angle_rad: f32) -> Vec2 {
    let (s, c) = angle_rad.sin_cos();
    Vec2::new(v.y.mul_add(-s, v.x * c), v.y.mul_add(c, v.x * s))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    f32::from(a).mul_add(1.0 - t, f32::from(b) * t).round() as u8
}

/// Deterministic integer hash mapped to `[0.0, 1.0]` for crystal placement and shimmer phases.
#[expect(clippy::cast_precision_loss)]
fn hash_unit(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::{VIGNETTE_RINGS, VIGNETTE_SEGMENTS, VignetteStyle, build_vignette_mesh};
    use egui::{Pos2, Rect};

    #[test]
    fn vignette_mesh_is_seamless_and_transparent_on_inner_boundary() {
        let rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1280.0, 720.0));
        let mesh = build_vignette_mesh(
            rect,
            0.22,
            VignetteStyle {
                outer_rgb: (88, 168, 236),
                mid_rgb: (206, 236, 255),
                peak_alpha: 120.0,
                corner_boost: 1.35,
                organic_amp: 0.24,
                phase: 0.0,
                falloff_power: 2.15,
            },
        );
        let ring_stride = VIGNETTE_RINGS + 1;
        assert_eq!(mesh.vertices.len(), VIGNETTE_SEGMENTS * ring_stride);
        assert_eq!(mesh.indices.len(), VIGNETTE_SEGMENTS * VIGNETTE_RINGS * 6);
        for seg in 0..VIGNETTE_SEGMENTS {
            let inner = mesh.vertices[seg * ring_stride];
            let outer = mesh.vertices[seg * ring_stride + VIGNETTE_RINGS];
            assert_eq!(
                inner.color.a(),
                0,
                "inner vignette boundary must fade cleanly to zero alpha"
            );
            assert!(
                outer.color.a() > 0,
                "outer vignette boundary must carry visible alpha"
            );
        }
        // Every exact viewport corner must be present on the outer ring with zero corner clipping.
        for corner in [
            rect.left_top(),
            rect.right_top(),
            rect.right_bottom(),
            rect.left_bottom(),
        ] {
            assert!(
                mesh.vertices
                    .iter()
                    .any(|v| (v.pos.x - corner.x).abs() < 1e-3 && (v.pos.y - corner.y).abs() < 1e-3),
                "vignette mesh must include exact corner {corner:?}"
            );
        }
    }
}
