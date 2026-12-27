use cosmos_core::coord::WorldPos;
use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use glam::Vec3;

use crate::camera::CameraState;
use crate::interaction::{
    LogisticsOverlayEntry, PowerOverlayEntry, SignalOverlayEntry, WorldOverlaysViewModel,
};

/// Projects a world-space point into `screen_rect` using `camera` and vertical
/// `fov_degrees`. Returns `None` if the point lies behind the camera near plane.
#[must_use]
pub fn project_world_point(
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    position: WorldPos,
    offset: Vec3,
) -> Option<Pos2> {
    if screen_rect.width() <= 0.0 || screen_rect.height() <= 0.0 {
        return None;
    }
    let rel = camera.relative_to_eye(position, offset);
    let (right, up, forward) = camera.view_axes();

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

/// Draws active signal/power/logistics world-space diagnostic overlays.
pub fn draw_world_overlays(
    ctx: &egui::Context,
    camera: Option<CameraState>,
    fov_degrees: f32,
    overlays: &WorldOverlaysViewModel,
) {
    if !overlays.show_overlays {
        return;
    }
    let Some(camera) = camera else {
        return;
    };
    let screen_rect = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("world_diagnostic_overlays"),
    ));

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

fn draw_signal_badge(
    painter: &egui::Painter,
    camera: CameraState,
    fov_degrees: f32,
    screen_rect: Rect,
    entry: &SignalOverlayEntry,
) {
    let Some(pos) = project_world_point(
        camera,
        fov_degrees,
        screen_rect,
        entry.pos,
        Vec3::splat(0.5),
    ) else {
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
    let Some(pos) = project_world_point(
        camera,
        fov_degrees,
        screen_rect,
        entry.pos,
        Vec3::splat(0.5),
    ) else {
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
    let center = Vec3::splat(0.5);
    let Some(start) = project_world_point(camera, fov_degrees, screen_rect, entry.pos, center)
    else {
        return;
    };
    if let Some(dir) = entry.direction {
        let (dx, dy, dz) = dir.offset();
        #[expect(clippy::cast_precision_loss)]
        let dir_vec = Vec3::new(dx as f32, dy as f32, dz as f32);
        let tip_offset = center + dir_vec * 0.65;
        if let Some(tip) =
            project_world_point(camera, fov_degrees, screen_rect, entry.pos, tip_offset)
        {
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
    fn projected_markers_keep_their_position_across_a_distant_voxel_seam() {
        let rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(2560.0, 1440.0));
        let base = WorldPos {
            x: 1 << 36,
            y: -1 << 36,
            z: 1 << 35,
        };
        let mut camera = CameraState::from_spawn(base);
        // World +X is local up and +Y is the look direction.
        camera.frame = glam::Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        camera.pitch_radians = 0.0;
        camera.yaw_radians = -std::f32::consts::FRAC_PI_2;
        let marker = WorldPos {
            x: base.x + 1,
            y: base.y + 5,
            z: base.z + 1,
        };
        camera.set_eye_offset(1.5, 0.5, 1.5);
        let project =
            |camera| project_world_point(camera, 70.0, rect, marker, Vec3::splat(0.5)).unwrap();
        let before = project(camera);
        assert!(before.distance(rect.center()) < 0.001);
        camera.position.z += 1;
        camera.eye_offset[2] -= 1.0;
        assert!(before.distance(project(camera)) < 0.001);
        camera.eye_offset[2] += 0.01;
        assert!(project(camera).x > before.x + 1.0);
    }

    #[test]
    fn world_point_ahead_of_camera_projects_into_viewport() {
        let mut camera = CameraState::from_spawn(WorldPos { x: 0, y: 10, z: 0 });
        camera.yaw_radians = 0.0;
        camera.pitch_radians = 0.0;
        let rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1280.0, 720.0));

        // Facing -Z: point directly ahead at (0.5, 11.62, -5.0) projects near center.
        let center_hit = project_world_point(
            camera,
            70.0,
            rect,
            camera.position,
            Vec3::new(0.5, 1.62, -5.0),
        )
        .unwrap();
        assert!((center_hit.x - 640.0).abs() < 4.0);
        assert!((center_hit.y - 360.0).abs() < 4.0);

        // Point behind the camera (+Z) is culled.
        assert!(
            project_world_point(
                camera,
                70.0,
                rect,
                camera.position,
                Vec3::new(0.5, 1.62, 5.0)
            )
            .is_none()
        );
    }
}
