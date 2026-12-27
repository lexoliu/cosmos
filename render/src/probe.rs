//! Pipelined read-back of the interaction probe.
//!
//! The probe records which voxel the view ray hit, so the client can target a
//! block without re-tracing the world on the CPU.
//!
//! Reading it used to mean `map_async` followed by a blocking
//! `device.poll(wait_indefinitely())`, once per frame, *between* submitting the
//! frame's work and presenting it. That is a full CPU/GPU sync point: the CPU
//! stalled until the GPU had drained every pass in the graph, so the two never
//! overlapped and the frame rate collapsed to `cpu_time + gpu_time` instead of
//! `max(cpu_time, gpu_time)`.
//!
//! Here the copy is recorded into one slot of a small ring, mapping starts
//! after submission, and the result is collected on a later frame without ever
//! blocking. The crosshair target is at most a couple of frames stale, which is
//! imperceptible at interactive rates and is what the stall was buying.

use bytemuck::{Pod, Zeroable};

/// What the view ray hit, as written by `raymarch.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct InteractionProbe {
    /// World-space X coordinate of the hit voxel.
    pub hit_x: i32,
    /// World-space Y coordinate of the hit voxel.
    pub hit_y: i32,
    /// World-space Z coordinate of the hit voxel.
    pub hit_z: i32,
    /// World-space X coordinate of the adjacent placement voxel.
    pub place_x: i32,
    /// World-space Y coordinate of the adjacent placement voxel.
    pub place_y: i32,
    /// World-space Z coordinate of the adjacent placement voxel.
    pub place_z: i32,
    /// Encoded hit face index (`0..=5`).
    pub face: u32,
    /// Material ID of the hit voxel.
    pub material: u32,
    /// Centre ray result. Zero for a miss, one for terrain, two for a moving body.
    pub has_hit: u32,
    /// Fractional contact point in the hit voxel, for visibility checks.
    pub hit_offset: [f32; 3],
    /// Low and high words of the stable instance ID, independent of BVH ordering.
    pub body_words: [u32; 2],
}

impl InteractionProbe {
    /// A probe that hit nothing. Written to the GPU buffer for presets that do
    /// not run the trace, so a stale hit cannot survive a screen change.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            hit_x: 0,
            hit_y: 0,
            hit_z: 0,
            place_x: 0,
            place_y: 0,
            place_z: 0,
            face: 0,
            material: 0,
            has_hit: 0,
            hit_offset: [0.0; 3],
            body_words: [0; 2],
        }
    }

    /// The dynamic body under the crosshair, if any. Body zero is a valid ID.
    #[must_use]
    pub fn dynamic_body_id(self) -> Option<u64> {
        (self.has_hit == 2)
            .then(|| u64::from(self.body_words[0]) | (u64::from(self.body_words[1]) << 32))
    }

    pub(crate) const SIZE: u64 = std::mem::size_of::<Self>() as u64;
}

/// Slots in the read-back ring. Three covers the frames a driver keeps in
/// flight, so a slot has normally been collected long before it is reused.
const SLOT_COUNT: usize = 3;

/// One read-back buffer plus the channel its `map_async` callback reports on.
///
/// A channel rather than a shared lock: the callback fires on whichever thread
/// wgpu drives it from, and it only ever needs to hand one value back.
struct Slot {
    buffer: wgpu::Buffer,
    pending: Option<flume::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// Frame ordinal of the copy currently in this slot. Slots do not complete
    /// in the order they were filled, so this is what decides which of several
    /// results collected in one poll is the freshest.
    sequence: u64,
}

impl Slot {
    fn new(device: &wgpu::Device, index: usize) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("interaction probe readback {index}")),
                size: InteractionProbe::SIZE,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            pending: None,
            sequence: 0,
        }
    }

    const fn is_free(&self) -> bool {
        self.pending.is_none()
    }
}

/// A ring of read-back buffers that never makes the CPU wait on the GPU.
pub struct ProbeReadback {
    slots: [Slot; SLOT_COUNT],
    /// Slot that `encode` wrote into and `start_mapping` must map next.
    recorded: Option<usize>,
    next_slot: usize,
    next_sequence: u64,
    latest: InteractionProbe,
    latest_sequence: u64,
}

impl std::fmt::Debug for ProbeReadback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbeReadback")
            .field(
                "in_flight",
                &self.slots.iter().filter(|s| !s.is_free()).count(),
            )
            .field("latest", &self.latest)
            .finish_non_exhaustive()
    }
}

impl ProbeReadback {
    /// Allocate the ring of non-blocking readback staging buffers.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            slots: std::array::from_fn(|index| Slot::new(device, index)),
            recorded: None,
            next_slot: 0,
            next_sequence: 1,
            latest: InteractionProbe::empty(),
            latest_sequence: 0,
        }
    }

    /// Record this frame's copy from the GPU-side probe into a free slot.
    ///
    /// When every slot is still in flight the copy is skipped: the ring is the
    /// back-pressure, and the caller keeps last frame's target for one more
    /// frame rather than stalling to make room.
    ///
    /// # Panics
    ///
    /// Panics if called twice in a row without an intervening [`Self::start_mapping`].
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer) {
        assert!(
            self.recorded.is_none(),
            "ProbeReadback::encode called twice without an intervening start_mapping"
        );
        let Some(index) = self.free_slot() else {
            return;
        };
        encoder.copy_buffer_to_buffer(
            source,
            0,
            &self.slots[index].buffer,
            0,
            InteractionProbe::SIZE,
        );
        self.slots[index].sequence = self.next_sequence;
        self.next_sequence += 1;
        self.recorded = Some(index);
    }

    fn free_slot(&mut self) -> Option<usize> {
        for offset in 0..SLOT_COUNT {
            let index = (self.next_slot + offset) % SLOT_COUNT;
            if self.slots[index].is_free() {
                self.next_slot = (index + 1) % SLOT_COUNT;
                return Some(index);
            }
        }
        None
    }

    /// Begin mapping the slot `encode` filled. Must be called after the encoder
    /// holding that copy has been submitted, so the map queues behind it.
    pub fn start_mapping(&mut self) {
        let Some(index) = self.recorded.take() else {
            return;
        };
        let (sender, receiver) = flume::bounded(1);
        self.slots[index]
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                // The receiver is dropped only when the whole presenter goes
                // away mid-flight, which is not an error worth panicking over.
                let _ = sender.send(result);
            });
        self.slots[index].pending = Some(receiver);
    }

    /// Collect whatever has landed, without blocking, and return the freshest
    /// probe seen so far.
    ///
    /// # Panics
    ///
    /// Panics if polling the device or mapping the probe buffer fails.
    pub fn poll(&mut self, device: &wgpu::Device) -> InteractionProbe {
        // Drives wgpu's callbacks for a single tick. Unlike `PollType::Wait`
        // this returns immediately whether or not anything completed.
        device
            .poll(wgpu::PollType::Poll)
            .expect("polling the device for probe read-back failed");

        for index in 0..SLOT_COUNT {
            let Some(receiver) = &self.slots[index].pending else {
                continue;
            };
            let mapped = match receiver.try_recv() {
                Ok(result) => result,
                // Still in flight: leave it for a later frame.
                Err(flume::TryRecvError::Empty) => continue,
                Err(flume::TryRecvError::Disconnected) => {
                    panic!("interaction probe map callback was dropped without reporting")
                }
            };
            mapped.expect("interaction probe read-back failed");

            let slot = &mut self.slots[index];
            {
                let view = slot.buffer.slice(..).get_mapped_range();
                // Several slots can land in one poll, and not in the order they
                // were filled, so only a newer frame may replace the result.
                if slot.sequence > self.latest_sequence {
                    self.latest = *bytemuck::from_bytes::<InteractionProbe>(&view);
                    self.latest_sequence = slot.sequence;
                }
            }
            slot.buffer.unmap();
            slot.pending = None;
        }

        self.latest
    }

    /// Forget any collected result, so a screen change cannot carry a stale
    /// target into the next session. Slots already in flight stay in flight.
    pub const fn reset_latest(&mut self) {
        self.latest = InteractionProbe::empty();
        self.latest_sequence = self.next_sequence;
    }
}
