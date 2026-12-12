#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferUploadPath {
    StagingWriteBuffer,
    SharedMappablePrimary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayTracingBackend {
    S64Compute,
    WgpuRayQuery,
    MetalIntersector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerBackend {
    ComputeTAAU,
    MetalFx,
    Dlss,
    DirectSr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenoiserBackend {
    Compute,
    MetalFx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameInterpolationBackend {
    None,
    MetalFx,
    Dlss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceBackend {
    OrtCpu,
    WgpuCompute,
    CoreMl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformCapabilities {
    pub mappable_primary_buffers: bool,
    pub shader_f16: bool,
    pub timestamp_query: bool,
    pub apple_family: bool,
    pub upload_path: BufferUploadPath,
    pub ray_tracing: RayTracingBackend,
    pub upscaler: UpscalerBackend,
    pub denoiser: DenoiserBackend,
    pub frame_interpolation: FrameInterpolationBackend,
    pub inference: InferenceBackend,
}

impl PlatformCapabilities {
    #[must_use]
    pub fn detect(adapter: &wgpu::Adapter, features: wgpu::Features) -> Self {
        let info = adapter.get_info();
        let apple_family = matches!(info.backend, wgpu::Backend::Metal);
        let mappable_primary_buffers = features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let shader_f16 = features.contains(wgpu::Features::SHADER_F16);
        let timestamp_query = features.contains(wgpu::Features::TIMESTAMP_QUERY);

        Self {
            mappable_primary_buffers,
            shader_f16,
            timestamp_query,
            apple_family,
            upload_path: if mappable_primary_buffers {
                BufferUploadPath::SharedMappablePrimary
            } else {
                BufferUploadPath::StagingWriteBuffer
            },
            ray_tracing: if apple_family {
                RayTracingBackend::MetalIntersector
            } else {
                RayTracingBackend::S64Compute
            },
            upscaler: if apple_family {
                UpscalerBackend::MetalFx
            } else {
                UpscalerBackend::ComputeTAAU
            },
            denoiser: if apple_family {
                DenoiserBackend::MetalFx
            } else {
                DenoiserBackend::Compute
            },
            frame_interpolation: if apple_family {
                FrameInterpolationBackend::MetalFx
            } else {
                FrameInterpolationBackend::None
            },
            inference: if apple_family {
                InferenceBackend::CoreMl
            } else {
                InferenceBackend::OrtCpu
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BufferUploadPath, PlatformCapabilities, RayTracingBackend};

    #[test]
    fn capability_enums_are_comparable() {
        assert_eq!(
            BufferUploadPath::StagingWriteBuffer,
            BufferUploadPath::StagingWriteBuffer
        );
        assert_eq!(RayTracingBackend::S64Compute, RayTracingBackend::S64Compute);
    }

    #[test]
    fn struct_layout_is_plain_and_stable() {
        let caps = PlatformCapabilities {
            mappable_primary_buffers: true,
            shader_f16: true,
            timestamp_query: true,
            apple_family: true,
            upload_path: BufferUploadPath::SharedMappablePrimary,
            ray_tracing: RayTracingBackend::MetalIntersector,
            upscaler: super::UpscalerBackend::MetalFx,
            denoiser: super::DenoiserBackend::MetalFx,
            frame_interpolation: super::FrameInterpolationBackend::MetalFx,
            inference: super::InferenceBackend::CoreMl,
        };
        assert!(caps.apple_family);
        assert!(caps.mappable_primary_buffers);
    }
}
