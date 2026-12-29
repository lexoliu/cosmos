//! Shared renderer fixtures.

use cosmos_render::{ComputePresenter, DynamicResolutionController, RenderScale};

/// Hold the requested viewport at the portable 2× reconstruction limit.
/// Five overload steps interleave rows. Ten reach the sampling floor.
pub fn reduce_sampling(
    presenter: &mut ComputePresenter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    steps: u32,
) {
    let output = (2 * width, 2 * height);
    if presenter.output_dimensions() == output {
        presenter.reset_temporal_history();
    } else {
        presenter.resize(device, output.0, output.1);
    }
    presenter.set_temporal_upscaling_enabled(false);
    let mut drs = DynamicResolutionController::new(1000.0 / 60.0, RenderScale::new(0.5));
    for _ in 0..steps {
        drs.update_from_frame_time(50.0);
    }
    let control = presenter.update_drs(device, queue, &mut drs, 50.0);
    if steps == 10 {
        assert_eq!(control.sampling_budget_scale, 0.5);
    } else {
        assert!(control.sampling_budget_scale > 0.5 && control.sampling_budget_scale <= 0.75);
    }
    presenter.set_temporal_upscaling_enabled(true);
    assert_eq!(presenter.render_extent(), (width, height));
}
