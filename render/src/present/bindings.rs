//! Bind groups live as long as the fixed-resolution texture pool. Changing
//! viewport extents or writing new bytes into a buffer leaves them valid.

use super::{ComputePresenter, MAX_BLOOM_MIPS, MAX_DENOISE_PASSES};

#[derive(Default, Debug)]
pub(super) struct GraphBindings {
    resources: Option<SceneResources>,
    pub(super) scene: [Option<SceneBindings>; 2],
    // History slot, then final HDR source (atmosphere or particles).
    pub(super) post: [[Option<PostBindings>; 2]; 2],
}

// These buffers, weather and scattering textures can be replaced outside the
// texture pool. Compare wgpu handles, never buffer sizes or scene contents.
#[derive(Debug)]
struct SceneResources {
    buffers: [wgpu::Buffer; 8],
    views: [wgpu::TextureView; 3],
}

#[derive(Debug)]
pub(super) struct SceneBindings {
    pub(super) raymarch: wgpu::BindGroup,
    pub(super) shadow: wgpu::BindGroup,
    pub(super) restir_di_temporal: wgpu::BindGroup,
    pub(super) restir_di_spatial: wgpu::BindGroup,
    pub(super) gi_temporal_res: wgpu::BindGroup,
    pub(super) gi_spatial_res: wgpu::BindGroup,
    pub(super) gi_temporal: wgpu::BindGroup,
    pub(super) gi_spatial: Vec<wgpu::BindGroup>,
    pub(super) reflect: wgpu::BindGroup,
    pub(super) reflect_temporal: wgpu::BindGroup,
    pub(super) reflect_spatial: wgpu::BindGroup,
    pub(super) sss: wgpu::BindGroup,
    pub(super) shade: [wgpu::BindGroup; 2],
    pub(super) water: wgpu::BindGroup,
    pub(super) atmosphere: [wgpu::BindGroup; 2],
    pub(super) clouds: wgpu::BindGroup,
    pub(super) cloud_light: wgpu::BindGroup,
    pub(super) volumetric: wgpu::BindGroup,
}

#[derive(Debug)]
pub(super) struct PostBindings {
    pub(super) exposure_hist: wgpu::BindGroup,
    pub(super) exposure: wgpu::BindGroup,
    pub(super) bloom_extract: wgpu::BindGroup,
    pub(super) down: Vec<wgpu::BindGroup>,
    pub(super) up: Vec<wgpu::BindGroup>,
    pub(super) composite: wgpu::BindGroup,
}

pub(super) fn bind<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: [(u32, wgpu::BindingResource<'_>); N],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &resources.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
    })
}

// The two G-buffer phases alternate at a fixed allocation size. Compare
// handles, not the active viewport or the bytes written into a buffer.
// Callers of TemporalUpscaler can replace inputs without resizing.
#[derive(Debug)]
pub struct HistoryBindings<const N: usize> {
    label: &'static str,
    layout: wgpu::BindGroupLayout,
    slots: [Option<BoundFrame<N>>; 2],
}

#[derive(Debug)]
struct BoundFrame<const N: usize> {
    views: [wgpu::TextureView; N],
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl<const N: usize> HistoryBindings<N> {
    pub(crate) const fn new(label: &'static str, layout: wgpu::BindGroupLayout) -> Self {
        Self {
            label,
            layout,
            slots: [None, None],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.slots = [None, None];
    }

    pub(crate) fn get<'a, const M: usize>(
        &mut self,
        device: &wgpu::Device,
        views: [&'a wgpu::TextureView; N],
        buffer: &'a wgpu::Buffer,
        entries: impl FnOnce(
            [wgpu::BindingResource<'a>; N],
            wgpu::BindingResource<'a>,
        ) -> [(u32, wgpu::BindingResource<'a>); M],
    ) -> &wgpu::BindGroup {
        let index = self
            .slots
            .iter()
            .position(|slot| {
                slot.as_ref()
                    .is_some_and(|s| s.views.each_ref() == views && &s.buffer == buffer)
            })
            .unwrap_or_else(|| {
                // Recycle the older set only when the inputs change.
                self.slots.swap(0, 1);
                self.slots[0] = None;
                0
            });
        &self.slots[index]
            .get_or_insert_with(|| BoundFrame {
                views: views.map(Clone::clone),
                buffer: buffer.clone(),
                group: bind(
                    device,
                    self.label,
                    &self.layout,
                    entries(
                        views.map(wgpu::BindingResource::TextureView),
                        buffer.as_entire_binding(),
                    ),
                ),
            })
            .group
    }
}

impl ComputePresenter {
    pub(super) fn prepare_scene_bindings(&mut self, device: &wgpu::Device) {
        let buffers = [
            self.active_scene_buffer(),
            self.dynamic_bodies.bodies_buffer(),
            self.dynamic_bodies.bvh_buffer(),
            self.dynamic_bodies.s64_buffer(),
            self.light_table.buffer(),
            &self.material_palette,
            &self.body_motions,
            &self.planet_impostors,
        ];
        let views = [
            self.atmosphere.weather_view(),
            self.kulla_conty.e_view(),
            self.kulla_conty.e_avg_view(),
        ];
        if !self
            .graph_textures
            .bindings
            .resources
            .as_ref()
            .is_some_and(|r| r.buffers.each_ref() == buffers && r.views.each_ref() == views)
        {
            self.graph_textures.bindings.resources = Some(SceneResources {
                buffers: buffers.map(Clone::clone),
                views: views.map(Clone::clone),
            });
            self.graph_textures.bindings.scene = [None, None];
        }
        if self.graph_textures.bindings.scene[self.history_index].is_none() {
            self.graph_textures.bindings.scene[self.history_index] =
                Some(self.create_scene_bindings(device));
        }
    }

    pub(super) fn prepare_post_bindings(&mut self, device: &wgpu::Device, particles: bool) {
        let mips = (self.quality.bloom_mips as usize).clamp(2, MAX_BLOOM_MIPS);
        let source = usize::from(particles);
        if self.graph_textures.bindings.post[self.history_index][source]
            .as_ref()
            .is_none_or(|post| post.down.len() + 1 != mips)
        {
            self.graph_textures.bindings.post[self.history_index][source] =
                Some(self.create_post_bindings(device, particles, mips));
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit resource bindings for the scene graph"
    )]
    fn create_scene_bindings(&self, device: &wgpu::Device) -> SceneBindings {
        let curr_hist = self.history_index;
        let prev_hist = 1 - curr_hist;
        let curr_pd_view = &self.graph_textures.pos_depth_views[curr_hist];
        let prev_pd_view = &self.graph_textures.pos_depth_views[prev_hist];
        let curr_nm_view = &self.graph_textures.normal_material_views[curr_hist];
        let prev_nm_view = &self.graph_textures.normal_material_views[prev_hist];
        let curr_gi_hist = &self.graph_textures.gi_history_views[curr_hist];
        let prev_gi_hist = &self.graph_textures.gi_history_views[prev_hist];
        let curr_refl_hist = &self.graph_textures.reflect_history_views[curr_hist];
        let prev_refl_hist = &self.graph_textures.reflect_history_views[prev_hist];

        let scene_buffer = self.active_scene_buffer();
        let dyn_bodies_buf = self.dynamic_bodies.bodies_buffer();
        let dyn_bvh_buf = self.dynamic_bodies.bvh_buffer();
        let dyn_s64_buf = self.dynamic_bodies.s64_buffer();
        let raymarch_bg = bind(
            device,
            "graph raymarch bg",
            &self.graph_pipelines.raymarch_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, self.probe.as_entire_binding()),
                (3, wgpu::BindingResource::TextureView(curr_pd_view)),
                (4, wgpu::BindingResource::TextureView(curr_nm_view)),
                (5, self.graph_textures.motion_pack.as_entire_binding()),
                (6, self.body_motions.as_entire_binding()),
                (15, self.material_palette.as_entire_binding()),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );

        let shadow_bg = bind(
            device,
            "graph shadow bg",
            &self.graph_pipelines.shadow_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.shadow_mask_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scene_view),
                ),
                (6, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    8,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (15, self.material_palette.as_entire_binding()),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );
        let restir_di_temporal_bg = bind(
            device,
            "graph restir_di temporal bg",
            &self.graph_pipelines.restir_di_temporal_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.shadow_mask_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                ),
                (6, wgpu::BindingResource::TextureView(prev_pd_view)),
                (7, wgpu::BindingResource::TextureView(prev_nm_view)),
                (8, self.restir_di_params[0].as_entire_binding()),
                (
                    9,
                    self.graph_textures.di_reservoirs[prev_hist].as_entire_binding(),
                ),
                (
                    10,
                    self.graph_textures.di_reservoirs[curr_hist].as_entire_binding(),
                ),
                (
                    12,
                    wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[curr_hist],
                    ),
                ),
                (13, self.light_table.buffer().as_entire_binding()),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (15, self.material_palette.as_entire_binding()),
                (
                    22,
                    wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                ),
                (
                    23,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
                (
                    20,
                    wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[prev_hist],
                    ),
                ),
            ],
        );
        let restir_di_spatial_bg = bind(
            device,
            "graph restir_di spatial bg",
            &self.graph_pipelines.restir_di_spatial_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.shadow_mask_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                ),
                (6, wgpu::BindingResource::TextureView(prev_pd_view)),
                (7, wgpu::BindingResource::TextureView(prev_nm_view)),
                (8, self.restir_di_params[1].as_entire_binding()),
                (
                    9,
                    self.graph_textures.di_reservoirs[curr_hist].as_entire_binding(),
                ),
                (
                    11,
                    wgpu::BindingResource::TextureView(&self.graph_textures.di_out_view),
                ),
                (13, self.light_table.buffer().as_entire_binding()),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (15, self.material_palette.as_entire_binding()),
                (
                    22,
                    wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                ),
                (
                    23,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
                (
                    19,
                    wgpu::BindingResource::TextureView(&self.graph_textures.surface_cache_view),
                ),
                (
                    20,
                    wgpu::BindingResource::TextureView(
                        &self.graph_textures.di_active_tiles_views[curr_hist],
                    ),
                ),
            ],
        );

        let curr_half_nd = &self.graph_textures.half_nd_views[curr_hist];
        let prev_half_nd = &self.graph_textures.half_nd_views[prev_hist];

        let gi_temporal_res_bg = bind(
            device,
            "graph gi temporal bg",
            &self.graph_pipelines.gi_temporal_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                ),
                (6, wgpu::BindingResource::TextureView(prev_pd_view)),
                (7, wgpu::BindingResource::TextureView(prev_nm_view)),
                (8, self.restir_gi_params[0].as_entire_binding()),
                (
                    9,
                    self.graph_textures.gi_reservoirs[prev_hist].as_entire_binding(),
                ),
                (
                    10,
                    self.graph_textures.gi_reservoirs[curr_hist].as_entire_binding(),
                ),
                (11, wgpu::BindingResource::TextureView(curr_half_nd)),
                (12, wgpu::BindingResource::TextureView(prev_half_nd)),
                (13, self.light_table.buffer().as_entire_binding()),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (19, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    20,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (15, self.material_palette.as_entire_binding()),
                (
                    22,
                    wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                ),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );
        let gi_spatial_res_bg = bind(
            device,
            "graph gi spatial bg",
            &self.graph_pipelines.gi_spatial_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.gi_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                ),
                (6, wgpu::BindingResource::TextureView(prev_pd_view)),
                (7, wgpu::BindingResource::TextureView(prev_nm_view)),
                (8, self.restir_gi_params[1].as_entire_binding()),
                (
                    9,
                    self.graph_textures.gi_reservoirs[curr_hist].as_entire_binding(),
                ),
                (12, wgpu::BindingResource::TextureView(curr_half_nd)),
                (13, self.light_table.buffer().as_entire_binding()),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (19, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    20,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (15, self.material_palette.as_entire_binding()),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );

        let make_denoise_bg = |label: &str,
                               signal_in: &wgpu::TextureView,
                               signal_out: &wgpu::TextureView,
                               history_in: &wgpu::TextureView,
                               denoise_params: &wgpu::Buffer| {
            bind(
                device,
                label,
                &self.graph_pipelines.denoise_layout,
                [
                    (0, self.overlay_params.as_entire_binding()),
                    (1, wgpu::BindingResource::TextureView(signal_in)),
                    (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                    (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                    (4, wgpu::BindingResource::TextureView(signal_out)),
                    (5, denoise_params.as_entire_binding()),
                    (6, wgpu::BindingResource::TextureView(history_in)),
                    (
                        7,
                        wgpu::BindingResource::TextureView(&self.graph_textures.motion_view),
                    ),
                    (8, wgpu::BindingResource::TextureView(prev_pd_view)),
                    (9, wgpu::BindingResource::TextureView(prev_nm_view)),
                    (10, wgpu::BindingResource::TextureView(curr_half_nd)),
                    (11, wgpu::BindingResource::TextureView(prev_half_nd)),
                ],
            )
        };

        let gi_temporal_bg = make_denoise_bg(
            "graph denoise gi temporal bg",
            &self.graph_textures.gi_view,
            curr_gi_hist,
            prev_gi_hist,
            &self.denoise_temporal_params,
        );

        let denoise_passes = MAX_DENOISE_PASSES;
        let gi_spatial_bgs = (0..denoise_passes)
            .map(|pass| {
                let (source, destination) = if pass == 0 {
                    (curr_gi_hist, &self.graph_textures.gi_denoised_view)
                } else if pass.is_multiple_of(2) {
                    (
                        &self.graph_textures.gi_view,
                        &self.graph_textures.gi_denoised_view,
                    )
                } else {
                    (
                        &self.graph_textures.gi_denoised_view,
                        &self.graph_textures.gi_view,
                    )
                };
                make_denoise_bg(
                    "graph denoise gi spatial bg",
                    source,
                    destination,
                    prev_gi_hist,
                    &self.denoise_strides[pass as usize],
                )
            })
            .collect::<Vec<_>>();

        let reflect_bg = bind(
            device,
            "graph reflect bg",
            &self.graph_pipelines.reflect_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.reflect_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.surface_cache_view),
                ),
                (6, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    8,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (15, self.material_palette.as_entire_binding()),
                (
                    22,
                    wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                ),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
                (
                    19,
                    wgpu::BindingResource::TextureView(self.kulla_conty.e_view()),
                ),
                (
                    20,
                    wgpu::BindingResource::TextureView(self.kulla_conty.e_avg_view()),
                ),
            ],
        );

        let reflect_temporal_bg = make_denoise_bg(
            "graph denoise reflect temporal bg",
            &self.graph_textures.reflect_view,
            curr_refl_hist,
            prev_refl_hist,
            &self.denoise_temporal_params,
        );
        let reflect_spatial_bg = make_denoise_bg(
            "graph denoise reflect spatial bg",
            curr_refl_hist,
            &self.graph_textures.reflect_denoised_view,
            prev_refl_hist,
            &self.denoise_strides[0],
        );

        let sss_bg = bind(
            device,
            "graph sss bg",
            &self.graph_pipelines.sss_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    4,
                    wgpu::BindingResource::TextureView(&self.graph_textures.sss_view),
                ),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.shadow_mask_view),
                ),
                (19, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    20,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (15, self.material_palette.as_entire_binding()),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );

        // Spatial GI alternates between these textures. Select the last
        // writer directly when the sampling budget changes pass count.
        let shade_bg = [
            &self.graph_textures.gi_view,
            &self.graph_textures.gi_denoised_view,
        ]
        .map(|gi| {
            bind(
                device,
                "graph shade bg",
                &self.graph_pipelines.shade_layout,
                [
                    (0, self.overlay_params.as_entire_binding()),
                    (1, scene_buffer.as_entire_binding()),
                    (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                    (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                    (
                        4,
                        wgpu::BindingResource::TextureView(&self.graph_textures.di_out_view),
                    ),
                    (5, wgpu::BindingResource::TextureView(gi)),
                    (
                        6,
                        wgpu::BindingResource::TextureView(
                            &self.graph_textures.reflect_denoised_view,
                        ),
                    ),
                    (
                        7,
                        wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scene_view),
                    ),
                    (
                        8,
                        wgpu::BindingResource::TextureView(&self.graph_textures.sss_view),
                    ),
                    (9, wgpu::BindingResource::TextureView(curr_half_nd)),
                    (
                        10,
                        wgpu::BindingResource::TextureView(&self.graph_textures.surface_cache_view),
                    ),
                    (
                        11,
                        wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scratch_view),
                    ),
                    (15, self.material_palette.as_entire_binding()),
                    (16, dyn_bodies_buf.as_entire_binding()),
                    (17, dyn_bvh_buf.as_entire_binding()),
                    (18, dyn_s64_buf.as_entire_binding()),
                ],
            )
        });

        let water_bg = bind(
            device,
            "graph water bg",
            &self.graph_pipelines.water_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (3, wgpu::BindingResource::TextureView(curr_nm_view)),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scratch_view),
                ),
                (6, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    7,
                    wgpu::BindingResource::TextureView(self.atmosphere.transmittance_view()),
                ),
                (
                    8,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    9,
                    wgpu::BindingResource::TextureView(&self.graph_textures.surface_cache_view),
                ),
                (10, self.graph_textures.underwater_light.as_entire_binding()),
                (
                    11,
                    wgpu::BindingResource::TextureView(&self.graph_textures.shadow_mask_view),
                ),
                (
                    12,
                    wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scene_view),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (15, self.material_palette.as_entire_binding()),
                (
                    22,
                    wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                ),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );

        let atmosphere_bg = self.atmosphere.froxel_views().each_ref().map(|froxel| {
            bind(
                device,
                "graph atmosphere bg",
                &self.graph_pipelines.atmosphere_layout,
                [
                    (0, self.overlay_params.as_entire_binding()),
                    (1, wgpu::BindingResource::TextureView(curr_pd_view)),
                    (
                        2,
                        wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scene_view),
                    ),
                    (
                        3,
                        wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scratch_view),
                    ),
                    (4, self.planet_impostors.as_entire_binding()),
                    (5, self.atmosphere.params_buffer().as_entire_binding()),
                    (
                        6,
                        wgpu::BindingResource::TextureView(self.atmosphere.transmittance_view()),
                    ),
                    (
                        7,
                        wgpu::BindingResource::TextureView(self.atmosphere.multiscatter_view()),
                    ),
                    (8, wgpu::BindingResource::TextureView(froxel)),
                    (
                        9,
                        wgpu::BindingResource::TextureView(self.atmosphere.starfield_view()),
                    ),
                    (
                        10,
                        wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                    ),
                    (
                        11,
                        wgpu::BindingResource::TextureView(self.atmosphere.surface_view()),
                    ),
                    (
                        12,
                        wgpu::BindingResource::TextureView(self.atmosphere.transmission_view()),
                    ),
                    (15, self.material_palette.as_entire_binding()),
                    (
                        22,
                        wgpu::BindingResource::TextureView(&self.atmosphere.climate_view),
                    ),
                    (
                        19,
                        wgpu::BindingResource::TextureView(self.atmosphere.region_view()),
                    ),
                    (
                        21,
                        wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                    ),
                ],
            )
        });

        let cloud_binding = |target| {
            bind(
                device,
                "graph clouds bg",
                &self.graph_pipelines.clouds_layout,
                [
                    (0, self.overlay_params.as_entire_binding()),
                    (1, wgpu::BindingResource::TextureView(curr_pd_view)),
                    (
                        2,
                        wgpu::BindingResource::TextureView(&self.graph_textures.hdr_scratch_view),
                    ),
                    (3, wgpu::BindingResource::TextureView(target)),
                    (4, self.atmosphere.params_buffer().as_entire_binding()),
                    (
                        5,
                        wgpu::BindingResource::TextureView(self.atmosphere.transmittance_view()),
                    ),
                    (
                        6,
                        wgpu::BindingResource::TextureView(self.atmosphere.weather_view()),
                    ),
                    (
                        7,
                        wgpu::BindingResource::TextureView(self.atmosphere.cloud_base_view()),
                    ),
                    (
                        8,
                        wgpu::BindingResource::TextureView(self.atmosphere.cloud_detail_view()),
                    ),
                    (
                        9,
                        wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                    ),
                    (
                        10,
                        wgpu::BindingResource::Sampler(self.atmosphere.linear_repeat_sampler()),
                    ),
                    (
                        11,
                        wgpu::BindingResource::TextureView(self.atmosphere.multiscatter_view()),
                    ),
                    (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                ],
            )
        };

        let volumetric_bg = bind(
            device,
            "graph volumetric bg",
            &self.graph_pipelines.volumetric_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, scene_buffer.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(curr_pd_view)),
                (
                    3,
                    wgpu::BindingResource::TextureView(&self.graph_textures.vol_view),
                ),
                (4, self.atmosphere.params_buffer().as_entire_binding()),
                (
                    5,
                    wgpu::BindingResource::TextureView(self.atmosphere.transmittance_view()),
                ),
                (
                    6,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
                (
                    21,
                    wgpu::BindingResource::TextureView(self.atmosphere.cloud_light_view()),
                ),
                (14, wgpu::BindingResource::TextureView(self.stbn.view())),
                (15, self.material_palette.as_entire_binding()),
                (16, dyn_bodies_buf.as_entire_binding()),
                (17, dyn_bvh_buf.as_entire_binding()),
                (18, dyn_s64_buf.as_entire_binding()),
            ],
        );

        SceneBindings {
            raymarch: raymarch_bg,
            shadow: shadow_bg,
            restir_di_temporal: restir_di_temporal_bg,
            restir_di_spatial: restir_di_spatial_bg,
            gi_temporal_res: gi_temporal_res_bg,
            gi_spatial_res: gi_spatial_res_bg,
            gi_temporal: gi_temporal_bg,
            gi_spatial: gi_spatial_bgs,
            reflect: reflect_bg,
            reflect_temporal: reflect_temporal_bg,
            reflect_spatial: reflect_spatial_bg,
            sss: sss_bg,
            shade: shade_bg,
            water: water_bg,
            atmosphere: atmosphere_bg,
            clouds: cloud_binding(&self.graph_textures.hdr_scene_view),
            cloud_light: cloud_binding(self.atmosphere.cloud_light_view()),
            volumetric: volumetric_bg,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "explicit resource bindings for the post-processing graph"
    )]
    fn create_post_bindings(
        &self,
        device: &wgpu::Device,
        particles_rendered: bool,
        bloom_mips: usize,
    ) -> PostBindings {
        let curr_hist = self.history_index;
        let final_hdr_view = if particles_rendered {
            &self.graph_textures.hdr_scratch_view
        } else {
            &self.graph_textures.hdr_scene_view
        };
        let exposure_hist_bg = bind(
            device,
            "graph exposure histogram bg",
            &self.graph_pipelines.exposure_histogram_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(final_hdr_view)),
                (3, self.exposure_histogram.as_entire_binding()),
                (
                    4,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
            ],
        );
        let exposure_bg = bind(
            device,
            "graph exposure bg",
            &self.graph_pipelines.exposure_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (2, self.exposure_state.as_entire_binding()),
                (3, self.exposure_histogram.as_entire_binding()),
            ],
        );
        let bloom_extract_bg = bind(
            device,
            "graph bloom_extract bg",
            &self.graph_pipelines.bloom_extract_layout,
            [
                (0, self.bloom_params[0].as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(final_hdr_view)),
                (
                    2,
                    wgpu::BindingResource::TextureView(&self.graph_textures.bloom_down_views[0]),
                ),
                (3, self.exposure_state.as_entire_binding()),
                (
                    4,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
            ],
        );
        let down_bg = (0..(bloom_mips - 1))
            .map(|level| {
                bind(
                    device,
                    "graph bloom_downsample bg",
                    &self.graph_pipelines.bloom_downsample_layout,
                    [
                        (
                            0,
                            wgpu::BindingResource::TextureView(
                                &self.graph_textures.bloom_down_views[level],
                            ),
                        ),
                        (
                            1,
                            wgpu::BindingResource::TextureView(
                                &self.graph_textures.bloom_down_views[level + 1],
                            ),
                        ),
                        (2, self.bloom_params[level + 1].as_entire_binding()),
                        (
                            3,
                            wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                        ),
                    ],
                )
            })
            .collect::<Vec<_>>();
        let up_bg = (0..(bloom_mips - 1))
            .map(|level| {
                let small_view = if level == bloom_mips - 2 {
                    &self.graph_textures.bloom_down_views[level + 1]
                } else {
                    &self.graph_textures.bloom_up_views[level + 1]
                };
                bind(
                    device,
                    "graph bloom_upsample bg",
                    &self.graph_pipelines.bloom_upsample_layout,
                    [
                        (0, wgpu::BindingResource::TextureView(small_view)),
                        (
                            1,
                            wgpu::BindingResource::TextureView(
                                &self.graph_textures.bloom_down_views[level],
                            ),
                        ),
                        (
                            2,
                            wgpu::BindingResource::TextureView(
                                &self.graph_textures.bloom_up_views[level],
                            ),
                        ),
                        (3, self.bloom_params[level + 1].as_entire_binding()),
                        (
                            4,
                            wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                        ),
                    ],
                )
            })
            .collect::<Vec<_>>();
        let composite_bg = bind(
            device,
            "graph composite bg",
            &self.graph_pipelines.composite_layout,
            [
                (0, self.overlay_params.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(final_hdr_view)),
                (
                    2,
                    wgpu::BindingResource::TextureView(&self.graph_textures.bloom_up_views[0]),
                ),
                (
                    3,
                    wgpu::BindingResource::TextureView(&self.graph_textures.vol_view),
                ),
                (4, self.exposure_state.as_entire_binding()),
                (
                    5,
                    wgpu::BindingResource::TextureView(&self.render_target_view),
                ),
                (
                    6,
                    wgpu::BindingResource::TextureView(
                        &self.graph_textures.pos_depth_views[curr_hist],
                    ),
                ),
                (
                    7,
                    wgpu::BindingResource::TextureView(
                        &self.graph_textures.normal_material_views[curr_hist],
                    ),
                ),
                (
                    8,
                    wgpu::BindingResource::Sampler(self.atmosphere.linear_clamp_sampler()),
                ),
            ],
        );
        PostBindings {
            exposure_hist: exposure_hist_bg,
            exposure: exposure_bg,
            bloom_extract: bloom_extract_bg,
            down: down_bg,
            up: up_bg,
            composite: composite_bg,
        }
    }
}
