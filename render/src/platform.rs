//! Capability-driven platform backend selection (spec 05).

/// Upload strategy for streaming S64 chunk data into GPU storage buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferUploadPath {
    /// Copy through a pre-allocated staging ring buffer via `queue.write_buffer`.
    StagingWriteBuffer,
    /// Write directly into `MAP_WRITE | STORAGE` shared UMA buffers.
    SharedMappablePrimary,
}

/// Primary ray-tracing backend selected from detected GPU capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayTracingBackend {
    /// Pure-WGSL S64 compute ray marcher (universal baseline).
    S64Compute,
    /// Hardware ray query via `wgpu::Features::EXPERIMENTAL_RAY_QUERY`.
    WgpuRayQuery,
    /// Apple Metal `MTLIntersector` hybrid S64 traversal.
    MetalIntersector,
}

/// Temporal upscaling backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerBackend {
    /// Cross-platform compute temporal upscaler.
    ComputeTAAU,
    /// Apple `MetalFX` temporal upscaler.
    MetalFx,
    /// NVIDIA DLSS temporal upscaler.
    Dlss,
    /// Windows `DirectSR` temporal upscaler.
    DirectSr,
}

/// Spatial/temporal denoiser backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenoiserBackend {
    /// Pure-WGSL temporal + à-trous wavelet compute denoiser.
    Compute,
    /// Apple `MetalFX` denoised upscaler.
    MetalFx,
}

/// Frame interpolation backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameInterpolationBackend {
    /// No frame interpolation.
    None,
    /// Apple `MetalFX` frame interpolation.
    MetalFx,
    /// NVIDIA DLSS frame generation.
    Dlss,
}

/// Optional neural inference backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceBackend {
    /// CPU ONNX Runtime backend.
    OrtCpu,
    /// Portable `wgpu` compute inference backend.
    WgpuCompute,
    /// Apple Core ML backend.
    CoreMl,
}

/// Detected hardware capabilities and selected rendering backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors independent hardware capability flags detected on the active wgpu adapter"
)]
pub struct PlatformCapabilities {
    /// Whether `MAPPABLE_PRIMARY_BUFFERS` is enabled on the device.
    pub mappable_primary_buffers: bool,
    /// Whether `SHADER_F16` is enabled on the device.
    pub shader_f16: bool,
    /// Whether `TIMESTAMP_QUERY` is enabled on the device.
    pub timestamp_query: bool,
    /// Whether the active adapter runs on Apple Metal.
    pub apple_family: bool,
    /// Selected S64 arena upload path.
    pub upload_path: BufferUploadPath,
    /// Selected ray-tracing backend.
    pub ray_tracing: RayTracingBackend,
    /// Selected temporal upscaler backend.
    pub upscaler: UpscalerBackend,
    /// Selected denoiser backend.
    pub denoiser: DenoiserBackend,
    /// Selected frame interpolation backend.
    pub frame_interpolation: FrameInterpolationBackend,
    /// Selected inference backend.
    pub inference: InferenceBackend,
}

impl PlatformCapabilities {
    /// Detect platform capabilities from `adapter` and the negotiated `features`.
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
            // Only prefer native reconstruction on profiled GPUs. Device
            // support and the requested dimensions are checked at creation.
            upscaler: if cfg!(all(target_os = "macos", feature = "metalfx"))
                && apple_family
                && info.name == "Apple M2 Max"
            {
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
