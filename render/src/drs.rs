//! Dynamic Resolution Scaling (DRS) GPU timestamp telemetry, Halton sub-pixel
//! camera jitter, and dynamic-body motion descriptors.
//!
//! When the GPU adapter exposes `wgpu::Features::TIMESTAMP_QUERY`, frames are
//! timed on the GPU timeline using a non-blocking 3-slot query ring (never
//! stalling the CPU). When timestamps are unavailable, callers fall back
//! cleanly to CPU frame durations.

use bytemuck::{Pod, Zeroable};

use crate::quality::RenderScale;

/// Number of in-flight GPU timestamp slots. Three covers the frames a driver
/// keeps in flight so slots complete without stalling.
const TIMESTAMP_SLOTS: usize = 3;
/// Two timestamps per frame: beginning of first compute pass, end of last pass.
const QUERIES_PER_SLOT: u32 = 2;
const TOTAL_QUERIES: u32 = 6; // TIMESTAMP_SLOTS * QUERIES_PER_SLOT
/// Resolve buffer stride per slot, matching WebGPU's 256-byte resolve alignment.
const RESOLVE_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
/// Size of two `u64` GPU timestamp ticks.
const TIMESTAMP_PAIR_BYTES: u64 = 16;

/// Which clock supplied the frame duration fed into DRS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingSource {
    /// Hardware timestamp duration on the GPU timeline.
    GpuTimestamp,
    /// Smoothed CPU frame-interval fallback when timestamps are unsupported.
    CpuFallback,
}

/// Unified per-frame outputs produced by the DRS controller (spec 05).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrsFrameControl {
    /// Active internal render scale bounded by the active upscaler.
    pub render_scale: RenderScale,
    /// Sub-pixel camera jitter in internal render pixels (`[-0.5, 0.5)`).
    pub jitter_offset: [f32; 2],
    /// Contrast-adaptive sharpening weight fed to the temporal upscaler.
    pub sharpen_strength: f32,
    /// Requests a temporal history flush (e.g., on discontinuous scale jump).
    pub reset_history: bool,
    /// Sampling budget multiplier (`0.5..=1.0`): remains `1.0` until DRS hits
    /// the backend floor while still over budget.
    pub sampling_budget_scale: f32,
    /// Whether the duration came from hardware GPU timestamps or CPU fallback.
    pub timing_source: TimingSource,
}

/// Dynamic `VoxelBody` motion volume uploaded to `raymarch.wgsl` so hits inside
/// moving rigid bodies emit body-relative `rg16float` motion vectors in addition
/// to camera-relative motion.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BodyMotionRegion {
    /// World-space AABB minimum `(x, y, z)` in metres; `w` carries `body_id`.
    pub min_world_and_id: [f32; 4],
    /// World-space AABB maximum `(x, y, z)` in metres; `w > 0.5` marks active.
    pub max_world_and_active: [f32; 4],
    /// World-space linear displacement `(curr - prev)` in metres over the last
    /// frame; `w` is reserved.
    pub displacement_m: [f32; 4],
}

impl BodyMotionRegion {
    /// Inactive sentinel entry so the storage buffer always has at least one
    /// valid element when no dynamic bodies are moving.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min_world_and_id: [0.0; 4],
            max_world_and_active: [0.0; 4],
            displacement_m: [0.0; 4],
        }
    }

    /// Construct an active dynamic body motion region.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "body IDs fit well within f32's 24-bit exact integer mantissa"
    )]
    pub const fn active(
        body_id: u32,
        min_world_m: [f32; 3],
        max_world_m: [f32; 3],
        displacement_m: [f32; 3],
    ) -> Self {
        Self {
            min_world_and_id: [
                min_world_m[0],
                min_world_m[1],
                min_world_m[2],
                body_id as f32,
            ],
            max_world_and_active: [max_world_m[0], max_world_m[1], max_world_m[2], 1.0],
            displacement_m: [displacement_m[0], displacement_m[1], displacement_m[2], 0.0],
        }
    }
}

/// Radical inverse in `base` for 1-based `index`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Halton bases (2, 3) and remainder digits are small integers exact in f32"
)]
pub fn halton_base(mut index: u32, base: u32) -> f32 {
    debug_assert!(base >= 2);
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let base_f = base as f32;
    while index > 0 {
        f /= base_f;
        r = f.mul_add((index % base) as f32, r);
        index /= base;
    }
    r
}

/// Recommended Halton phase count for `render_scale`.
///
/// 8 phases at native `1.0x`, scaling inversely with pixel area up to 72 phases
/// at one third scale so sub-pixel coverage converges cleanly.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "result is clamped to 8.0..=72.0 before casting to u32"
)]
pub fn jitter_phase_count(render_scale: RenderScale) -> u32 {
    let scale = render_scale.get().clamp(RenderScale::ADAPTIVE_MIN, 1.0);
    (8.0 / (scale * scale)).round().clamp(8.0, 72.0) as u32
}

/// Deterministic Halton(2, 3) sub-pixel camera jitter in internal render pixels
/// (`[-0.5, 0.5)`).
///
/// Frame `0` returns `[0.0, 0.0]` so the initial unaccumulated frame is exact
/// and centered; frames `>= 1` walk the low-discrepancy Halton(2, 3) sequence.
#[must_use]
pub fn halton_jitter(frame_index: u32, render_scale: RenderScale) -> [f32; 2] {
    if frame_index == 0 {
        return [0.0, 0.0];
    }
    let phases = jitter_phase_count(render_scale);
    let phase = ((frame_index - 1) % phases) + 1;
    [halton_base(phase, 2) - 0.5, halton_base(phase, 3) - 0.5]
}

/// Compute upscaler sharpening strength for the active DRS scale: mild at
/// native resolution and progressively stronger as internal resolution drops.
#[must_use]
pub fn sharpen_for_scale(render_scale: RenderScale) -> f32 {
    let scale = render_scale.get().clamp(RenderScale::MIN, 1.0);
    let t = (1.0 - scale) / (1.0 - RenderScale::MIN);
    0.30f32.mul_add(t, 0.10)
}

struct TimestampSlot {
    readback: wgpu::Buffer,
    // A native duration is final. A wgpu query still needs a resolve.
    completion: Option<flume::Receiver<Option<f32>>>,
    pending: Option<flume::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    sequence: u64,
}

impl TimestampSlot {
    fn new(device: &wgpu::Device, index: usize) -> Self {
        Self {
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("gpu frame timer readback {index}")),
                size: TIMESTAMP_PAIR_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            completion: None,
            pending: None,
            sequence: 0,
        }
    }

    const fn is_free(&self) -> bool {
        self.pending.is_none() && self.completion.is_none()
    }
}

/// Active timestamp indices allocated for the currently encoded command buffer.
#[derive(Debug, Clone, Copy)]
pub struct FrameTimestampSpan {
    /// Ring slot index in `0..3`.
    pub slot: usize,
    /// Query index written at the beginning of the first compute pass.
    pub begin_index: u32,
    /// Query index written at the end of the last compute pass.
    pub end_index: u32,
}

impl FrameTimestampSpan {
    fn for_slot(slot: usize) -> Self {
        let begin_index = u32::try_from(slot).expect("ring slot") * QUERIES_PER_SLOT;
        Self {
            slot,
            begin_index,
            end_index: begin_index + 1,
        }
    }
}

// A diagnostic read keeps the most recent result. DRS consumes it once,
// and only if the query belongs to the current rendering workload.
#[derive(Default)]
struct FrameTimings {
    latest: Option<(u64, f32)>,
    first_drs_sequence: u64,
}

impl FrameTimings {
    fn record(&mut self, sequence: u64, ms: f32) {
        if ms.is_finite() && ms > 0.0 && self.latest.is_none_or(|(last, _)| sequence > last) {
            self.latest = Some((sequence, ms));
        }
    }

    fn take_drs_sample(&mut self) -> Option<f32> {
        let (sequence, ms) = self.latest?;
        if sequence < self.first_drs_sequence {
            return None;
        }
        self.first_drs_sequence = sequence + 1;
        Some(ms)
    }
}

/// Non-blocking `wgpu::QueryType::Timestamp` frame timer with clean fallback
/// when the adapter/device lacks `wgpu::Features::TIMESTAMP_QUERY`.
pub struct GpuFrameTimer {
    query_set: Option<wgpu::QuerySet>,
    resolve_buffer: Option<wgpu::Buffer>,
    slots: Option<[TimestampSlot; TIMESTAMP_SLOTS]>,
    recorded: Option<FrameTimestampSpan>,
    next_slot: usize,
    next_sequence: u64,
    timings: FrameTimings,
}

impl std::fmt::Debug for GpuFrameTimer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuFrameTimer")
            .field("supported", &self.is_supported())
            .field("latest_gpu_ms", &self.latest_gpu_ms())
            .finish_non_exhaustive()
    }
}

impl GpuFrameTimer {
    /// Build a GPU frame timer. If `device` does not have
    /// `wgpu::Features::TIMESTAMP_QUERY`, this allocates zero GPU resources and
    /// acts as a clean no-op so DRS falls back to CPU frame time.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Self {
                query_set: None,
                resolve_buffer: None,
                slots: None,
                recorded: None,
                next_slot: 0,
                next_sequence: 1,
                timings: FrameTimings::default(),
            };
        }

        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu frame timer queries"),
            ty: wgpu::QueryType::Timestamp,
            count: TOTAL_QUERIES,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu frame timer resolve"),
            size: RESOLVE_STRIDE * (TIMESTAMP_SLOTS as u64),
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = std::array::from_fn(|index| TimestampSlot::new(device, index));

        Self {
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            slots: Some(slots),
            recorded: None,
            next_slot: 0,
            next_sequence: 1,
            timings: FrameTimings::default(),
        }
    }

    /// True when the active device exposes `wgpu::Features::TIMESTAMP_QUERY`.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        self.query_set.is_some()
    }

    /// Most recently resolved GPU frame duration in milliseconds, if any.
    #[must_use]
    pub const fn latest_gpu_ms(&self) -> Option<f32> {
        match self.timings.latest {
            Some((_, ms)) => Some(ms),
            None => None,
        }
    }

    /// Borrow the underlying timestamp query set, if enabled.
    #[must_use]
    pub const fn query_set(&self) -> Option<&wgpu::QuerySet> {
        self.query_set.as_ref()
    }

    /// Reserve a free timestamp slot for the frame about to be encoded.
    /// Returns `None` if timestamps are unsupported or all slots are currently
    /// in flight.
    ///
    /// # Panics
    ///
    /// Never panics in practice (`TIMESTAMP_SLOTS == 3` fits in `u32`).
    pub fn begin_frame(&mut self) -> Option<FrameTimestampSpan> {
        // If a previous encode_compute_only was never submitted via
        // start_mapping (for instance a custom caller encoder), drop its
        // unfinished reservation so we never assert or leak a slot.
        self.recorded = None;

        let slots = self.slots.as_mut()?;
        let mut chosen = None;
        for offset in 0..TIMESTAMP_SLOTS {
            let index = (self.next_slot + offset) % TIMESTAMP_SLOTS;
            if slots[index].is_free() {
                self.next_slot = (index + 1) % TIMESTAMP_SLOTS;
                chosen = Some(index);
                break;
            }
        }
        let slot = chosen?;
        slots[slot].sequence = self.next_sequence;
        self.next_sequence += 1;
        self.recorded = Some(FrameTimestampSpan::for_slot(slot));
        self.recorded
    }

    pub(crate) fn end_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        Some(wgpu::ComputePassTimestampWrites {
            query_set: self.query_set()?,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(self.recorded?.end_index),
        })
    }

    /// Resolve the active timestamp pair and copy it into the slot's `MAP_READ`
    /// buffer. Must be called after the last timestamped compute pass of the
    /// frame and before `encoder.finish()`.
    pub fn resolve_and_copy(&self, encoder: &mut wgpu::CommandEncoder, span: FrameTimestampSpan) {
        let (Some(query_set), Some(resolve_buffer), Some(slots)) = (
            self.query_set.as_ref(),
            self.resolve_buffer.as_ref(),
            self.slots.as_ref(),
        ) else {
            return;
        };
        let resolve_offset = (span.slot as u64) * RESOLVE_STRIDE;
        encoder.resolve_query_set(
            query_set,
            span.begin_index..(span.end_index + 1),
            resolve_buffer,
            resolve_offset,
        );
        encoder.copy_buffer_to_buffer(
            resolve_buffer,
            resolve_offset,
            &slots[span.slot].readback,
            0,
            TIMESTAMP_PAIR_BYTES,
        );
    }

    fn completion_sender(&mut self) -> Option<flume::Sender<Option<f32>>> {
        let index = self.recorded.take()?.slot;
        let (tx, rx) = flume::bounded(1);
        self.slots.as_mut().expect("reserved timestamp slot")[index].completion = Some(rx);
        Some(tx)
    }

    /// The scaler finishes the presentation on Metal. Report the GPU
    /// duration on command buffer completion in the same sequence as queries.
    #[cfg(all(target_os = "macos", feature = "metalfx"))]
    pub(crate) fn native_completion(&mut self) -> Option<impl FnOnce(f32) + Send + use<>> {
        let tx = self.completion_sender()?;
        Some(move |elapsed| {
            let _ = tx.try_send(Some(elapsed));
        })
    }

    /// Metal end-of-pass samples can still be stale when the final blit
    /// resolves them. Defer resolution until the sampling submission completes.
    pub(crate) fn submitted(&mut self, queue: &wgpu::Queue) {
        if !cfg!(target_os = "macos") {
            self.start_mapping();
            return;
        }
        if let Some(tx) = self.completion_sender() {
            queue.on_submitted_work_done(move || {
                let _ = tx.try_send(None);
            });
        }
    }

    fn resolve_completed(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let mut encoder = None;
        let mut ready = [false; TIMESTAMP_SLOTS];
        for (index, resolve) in ready.iter_mut().enumerate() {
            let slot = &mut self.slots.as_mut().expect("timer enabled")[index];
            let Some(rx) = &slot.completion else { continue };
            let Ok(duration) = rx.try_recv() else {
                continue;
            };
            slot.completion = None;
            if let Some(ms) = duration {
                self.timings.record(slot.sequence, ms);
            } else {
                self.resolve_and_copy(
                    encoder.get_or_insert_with(|| {
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
                    }),
                    FrameTimestampSpan::for_slot(index),
                );
                *resolve = true;
            }
        }
        let Some(encoder) = encoder else {
            return false;
        };
        queue.submit([encoder.finish()]);
        for (index, slot) in self.slots.iter_mut().flatten().enumerate() {
            if ready[index] {
                Self::map_slot(slot);
            }
        }
        true
    }

    /// Queue async mapping for the slot recorded in the submission that just
    /// went to `queue.submit(...)`.
    pub fn start_mapping(&mut self) {
        let Some(span) = self.recorded.take() else {
            return;
        };
        let Some(slots) = self.slots.as_mut() else {
            return;
        };
        Self::map_slot(&mut slots[span.slot]);
    }

    fn map_slot(slot: &mut TimestampSlot) {
        let (sender, receiver) = flume::bounded(1);
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        slot.pending = Some(receiver);
    }

    /// Poll completed GPU timestamp slots without blocking and return the
    /// freshest GPU frame duration in milliseconds, if any has landed.
    pub fn poll_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.collect(device, queue, false)
    }

    /// Wait for any in-flight GPU timestamp slots to finish and return the
    /// freshest GPU frame duration in milliseconds.
    pub fn wait_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.collect(device, queue, true)
    }

    /// Keep older submissions available to diagnostics only. The first new
    /// submission may occupy any ring slot and complete out of order.
    pub(crate) const fn require_fresh_drs_sample(&mut self) {
        self.timings.first_drs_sequence = self.next_sequence;
    }

    pub(crate) fn take_drs_sample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<f32> {
        self.poll_gpu_frame_ms(device, queue);
        self.timings.take_drs_sample()
    }

    fn collect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blocking: bool,
    ) -> Option<f32> {
        self.slots.as_ref()?;
        let poll_mode = if blocking {
            wgpu::PollType::wait_indefinitely()
        } else {
            wgpu::PollType::Poll
        };
        device
            .poll(poll_mode)
            .expect("polling device for GPU timestamp readback failed");

        if cfg!(target_os = "macos") && self.resolve_completed(device, queue) && blocking {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("timestamp resolve");
        }
        let slots = self.slots.as_mut()?;
        let period_ns = f64::from(queue.get_timestamp_period());
        for slot in slots.iter_mut() {
            let Some(receiver) = &slot.pending else {
                continue;
            };
            let mapped = if blocking {
                receiver
                    .recv()
                    .expect("GPU timestamp map callback was dropped without reporting")
            } else {
                match receiver.try_recv() {
                    Ok(result) => result,
                    Err(flume::TryRecvError::Empty) => continue,
                    Err(flume::TryRecvError::Disconnected) => {
                        panic!("GPU timestamp map callback was dropped without reporting")
                    }
                }
            };
            mapped.expect("GPU timestamp readback failed");
            {
                let view = slot.readback.slice(..).get_mapped_range();
                let ticks: &[u64] = bytemuck::cast_slice(&view);
                let delta_ticks = ticks[1].saturating_sub(ticks[0]);
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "single-frame GPU tick deltas are far below 2^52 and milliseconds fit f32"
                )]
                let elapsed_ms = ((delta_ticks as f64 * period_ns) / 1_000_000.0) as f32;
                self.timings.record(slot.sequence, elapsed_ms);
            }
            slot.readback.unmap();
            slot.pending = None;
        }

        self.latest_gpu_ms()
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameTimings, halton_base, halton_jitter, jitter_phase_count, sharpen_for_scale};
    use crate::quality::RenderScale;

    #[test]
    fn late_queries_cannot_charge_a_smaller_frame_for_the_same_overrun() {
        let mut timings = FrameTimings::default();
        timings.record(1, 19.0);
        assert_eq!(timings.take_drs_sample(), Some(19.0));
        // Two more queries at the old size were already in flight.
        timings.first_drs_sequence = 4;
        timings.record(3, 22.0);
        timings.record(2, 25.0);
        assert_eq!(timings.latest, Some((3, 22.0)));
        assert_eq!(timings.take_drs_sample(), None);
        timings.record(5, 12.0);
        timings.record(4, 13.0);
        assert_eq!(timings.take_drs_sample(), Some(12.0));
        assert_eq!(timings.take_drs_sample(), None);
        assert_eq!(timings.latest, Some((5, 12.0)));
    }

    #[test]
    fn halton_sequence_is_low_discrepancy_and_centered_at_frame_zero() {
        assert_eq!(halton_jitter(0, RenderScale::full()), [0.0, 0.0]);
        assert!((halton_base(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton_base(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton_base(1, 3) - (1.0 / 3.0)).abs() < 1e-6);

        let phases = jitter_phase_count(RenderScale::full());
        assert_eq!(phases, 8);
        assert_eq!(jitter_phase_count(RenderScale::new(0.5)), 32);

        let mut mean_x = 0.0f32;
        let mut mean_y = 0.0f32;
        for f in 1..=phases {
            let [jx, jy] = halton_jitter(f, RenderScale::full());
            assert!((-0.5..0.5).contains(&jx), "jx out of range: {jx}");
            assert!((-0.5..0.5).contains(&jy), "jy out of range: {jy}");
            mean_x += jx;
            mean_y += jy;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "phase count is bounded to 8..=32"
        )]
        {
            mean_x /= phases as f32;
            mean_y /= phases as f32;
        }
        assert!(mean_x.abs() < 0.15, "jitter mean x biased: {mean_x}");
        assert!(mean_y.abs() < 0.15, "jitter mean y biased: {mean_y}");
    }

    #[test]
    fn sharpen_strength_increases_as_scale_drops() {
        let full = sharpen_for_scale(RenderScale::full());
        let mid = sharpen_for_scale(RenderScale::new(0.75));
        let half = sharpen_for_scale(RenderScale::new(0.5));
        assert!(full < mid && mid < half);
    }
}
