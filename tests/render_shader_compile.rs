//! Integration test verifying that every compute shader compiles on a headless GPU.

use cosmos_render::ComputeShaderKind;

#[test]
fn all_registered_compute_shaders_compile() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let gpu = rt
        .block_on(cosmos_test_harness::headless_gpu::HeadlessGpu::new())
        .expect("headless gpu");

    for kind in ComputeShaderKind::ALL {
        let source = cosmos_render::shader::resolved_source_for(*kind);
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kind.label()),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let info = rt.block_on(module.get_compilation_info());
        assert!(
            info.messages
                .iter()
                .all(|message| message.message_type != wgpu::CompilationMessageType::Error),
            "shader {} failed compilation: {:?}",
            kind.label(),
            info.messages
        );
    }
}
