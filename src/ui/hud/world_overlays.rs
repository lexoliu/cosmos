use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use glam::Vec3;

use crate::camera::CameraState;
use crate::interaction::{
    LogisticsOverlayEntry, PowerOverlayEntry, SignalOverlayEntry, TargetWireframeViewModel,
    WorldOverlaysViewModel,
};

/// Projects a world-space point into `screen_rect` using `camera` and vertical
/// `fov_degrees`. Returns `None` if the point lies behind the camera near plane.
#[must_use]
pub fn project_world_point(
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    world_point: Vec3,
) -> Option<Pos2> {
    if screen_rect.width() <= 0.0 || screen_rect.height() <= 0.0 {
        return None;
    }
    let cam_origin = world_pos_to_vec3(camera.position) + Vec3::from_array(camera.eye_offset);
    let rel = world_point - cam_origin;

    // Camera basis matching `render/src/present.rs` / `CameraState::direction`:
    // yaw = 0 faces -Z, +90° faces +X.
    let (sy, cy) = camera.yaw_radians.sin_cos();
    let (sp, cp) = camera.pitch_radians.sin_cos();
    let forward = Vec3::new(sy * cp, sp, -cy * cp).normalize();
    let world_up = Vec3::Y;
    let right = forward.cross(world_up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();

    let cam_z = rel.dot(forward);
    if cam_z <= 0.05 {
        return None;
    }
    let cam_x = rel.dot(right);
    let cam_y = rel.dot(up);

    let half_tan_y = (fov_degrees.to_radians() * 0.5).tan().max(0.01);
    let aspect = screen_rect.width() / screen_rect.height();
    let ndc_x = cam_x / (cam_z * half_tan_y * aspect);
    let ndc_y = cam_y / (cam_z * half_tan_y);

    if ndc_x.abs() > 2.5 || ndc_y.abs() > 2.5 {
        return None;
    }

    let screen_x = ndc_x.mul_add(screen_rect.width() * 0.5, screen_rect.center().x);
    let screen_y = ndc_y.mul_add(-(screen_rect.height() * 0.5), screen_rect.center().y);
    Some(Pos2::new(screen_x, screen_y))
}

/// Draws the targeted voxel wireframe box and active signal/power/logistics
/// world-space diagnostic overlays.
pub fn draw_world_overlays(
    ctx: &egui::Context,
    camera: Option<CameraState>,
    fov_degrees: f32,
    overlays: &WorldOverlaysViewModel,
) {
    let Some(camera) = camera else {
        return;
    };
    let screen_rect = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("world_diagnostic_overlays"),
    ));

    if let Some(target) = &overlays.target_wireframe {
        draw_voxel_wireframe(&painter, camera, fov_degrees, screen_rect, target);
    }

    if !overlays.show_overlays {
        return;
    }

    for signal in &overlays.signal_nodes {
        draw_signal_badge(&painter, camera, fov_degrees, screen_rect, signal);
    }
    for power in &overlays.power_nodes {
        draw_power_badge(&painter, camera, fov_degrees, screen_rect, power);
    }
    for logistics in &overlays.logistics_nodes {
        draw_logistics_arrow(&painter, camera, fov_degrees, screen_rect, logistics);
    }
}

fn draw_voxel_wireframe(
    painter: &egui::Painter,
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    target: &TargetWireframeViewModel,
) {
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    let min = world_pos_to_vec3(target.voxel) - Vec3::splat(0.01);
    let max = min + Vec3::splat(1.02);
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    let projected = corners
        .iter()
        .map(|&corner| project_world_point(camera, fov_degrees, screen_rect, corner))
        .collect::<Vec<_>>();

    let edge_stroke = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(235, 245, 255, 210));
    for (a, b) in EDGES {
        if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
            painter.line_segment([pa, pb], edge_stroke);
        }
    }

    // Highlight targeted placement face.
    let face_indices: [usize; 4] = match target.face {
        Direction::NegZ => [0, 1, 2, 3],
        Direction::PosZ => [4, 5, 6, 7],
        Direction::NegX => [0, 3, 7, 4],
        Direction::PosX => [1, 2, 6, 5],
        Direction::NegY => [0, 1, 5, 4],
        Direction::PosY => [3, 2, 6, 7],
    };
    let face_stroke = Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(96, 195, 255, 235));
    for i in 0..4 {
        let a = face_indices[i];
        let b = face_indices[(i + 1) % 4];
        if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
            painter.line_segment([pa, pb], face_stroke);
        }
    }
}

#[expect(clippy::cast_precision_loss)]
const fn world_pos_to_vec3(pos: WorldPos) -> Vec3 {
    Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32)
}

fn voxel_center(pos: WorldPos) -> Vec3 {
    world_pos_to_vec3(pos) + Vec3::splat(0.5)
}

fn draw_signal_badge(
    painter: &egui::Painter,
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    entry: &SignalOverlayEntry,
) {
    let Some(pos) = project_world_point(camera, fov_degrees, screen_rect, voxel_center(entry.pos))
    else {
        return;
    };
    let badge_rect = Rect::from_center_size(pos - Vec2::new(0.0, 22.0), Vec2::new(56.0, 18.0));
    painter.rect_filled(
        badge_rect,
        4.0,
        Color32::from_rgba_unmultiplied(24, 34, 48, 210),
    );
    painter.rect_stroke(
        badge_rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(255, 190, 80)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        format!("C{}:{}", entry.channel, entry.strength),
        egui::FontId::monospace(11.0),
        Color32::from_rgb(255, 220, 140),
    );
}

fn draw_power_badge(
    painter: &egui::Painter,
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    entry: &PowerOverlayEntry,
) {
    let Some(pos) = project_world_point(camera, fov_degrees, screen_rect, voxel_center(entry.pos))
    else {
        return;
    };
    let color = if entry.powered {
        Color32::from_rgb(108, 224, 150)
    } else {
        Color32::from_rgb(235, 96, 96)
    };
    let badge_rect = Rect::from_center_size(pos + Vec2::new(0.0, 20.0), Vec2::new(76.0, 18.0));
    painter.rect_filled(
        badge_rect,
        4.0,
        Color32::from_rgba_unmultiplied(18, 26, 36, 210),
    );
    painter.rect_stroke(
        badge_rect,
        4.0,
        Stroke::new(1.0_f32, color),
        egui::StrokeKind::Inside,
    );
    painter.text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        format!("{}/{}mW", entry.supply_mw, entry.demand_mw),
        egui::FontId::monospace(10.0),
        color,
    );
}

fn draw_logistics_arrow(
    painter: &egui::Painter,
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    entry: &LogisticsOverlayEntry,
) {
    let center = voxel_center(entry.pos);
    let Some(start) = project_world_point(camera, fov_degrees, screen_rect, center) else {
        return;
    };
    if let Some(dir) = entry.direction {
        let (dx, dy, dz) = dir.offset();
        #[expect(clippy::cast_precision_loss)]
        let dir_vec = Vec3::new(dx as f32, dy as f32, dz as f32);
        let tip_world = center + dir_vec * 0.65;
        if let Some(tip) = project_world_point(camera, fov_degrees, screen_rect, tip_world) {
            let color = Color32::from_rgb(96, 195, 255);
            painter.line_segment([start, tip], Stroke::new(2.0_f32, color));
            painter.circle_filled(tip, 3.5, color);
        }
    }
    painter.text(
        start - Vec2::new(0.0, 12.0),
        egui::Align2::CENTER_BOTTOM,
        &entry.kind_label,
        egui::FontId::proportional(11.0),
        Color32::from_rgb(180, 225, 255),
    );
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use egui::{Pos2, Rect};
    use glam::Vec3;

    use super::project_world_point;
    use crate::camera::CameraState;

    #[test]
    fn world_point_ahead_of_camera_projects_into_viewport() {
        let mut camera = CameraState::from_spawn(WorldPos { x: 0, y: 10, z: 0 });
        camera.yaw_radians = 0.0;
        camera.pitch_radians = 0.0;
        let rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1280.0, 720.0));

        // Facing -Z: point directly ahead at (0.5, 11.62, -5.0) projects near center.
        let center_hit =
            project_world_point(camera, 70.0, rect, Vec3::new(0.5, 11.62, -5.0)).unwrap();
        assert!((center_hit.x - 640.0).abs() < 4.0);
        assert!((center_hit.y - 360.0).abs() < 4.0);

        // Point behind the camera (+Z) is culled.
        assert!(project_world_point(camera, 70.0, rect, Vec3::new(0.5, 11.62, 5.0)).is_none());
    }
}
