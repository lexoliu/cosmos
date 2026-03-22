use cosmos_render::{shader, ALL_COMPUTE_PIPELINES};

#[test]
fn all_registered_compute_shaders_compile() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let gpu = rt
        .block_on(cosmos_test_harness::headless_gpu::HeadlessGpu::new())
        .expect("headless gpu");

    for pipeline in ALL_COMPUTE_PIPELINES {
        let source = shader::source_for(pipeline.kind);
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(pipeline.label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let info = rt.block_on(module.get_compilation_info());
        assert!(
            info.messages
                .iter()
                .all(|message| message.message_type != wgpu::CompilationMessageType::Error),
            "shader {} failed compilation: {:?}",
            pipeline.label,
            info.messages
        );
    }
}
