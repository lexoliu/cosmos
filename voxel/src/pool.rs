//! Recycling memory pool for 64 KB chunk backing arrays and extension slabs.
//!
//! View-distance edge chunks are allocated and evicted continuously as players
//! move. `ChunkPool` retains zeroed `Box<[MaterialId; CHUNK_VOLUME]>` arrays
//! (and optional `Box<ChunkExtData>` slabs) sized for the active view sphere so
//! streaming recycles buffers instead of churning the global allocator.

use std::f64::consts::PI;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord};
use cosmos_core::voxel::MaterialId;

use crate::chunk::{ChunkData, ChunkExtData};

/// Default view sphere radius in chunks (`8 * 32 m = 256 m`).
pub const DEFAULT_VIEW_RADIUS_CHUNKS: u32 = 8;

/// Default target pool capacity for [`DEFAULT_VIEW_RADIUS_CHUNKS`]
/// (`(4/3) * pi * 8^3 ≈ 2145`, rounded up to `2200`).
pub const DEFAULT_CHUNK_POOL_CAPACITY: usize = 2_200;

/// Default number of consecutive low-usage samples before shrinking excess buffers.
pub const DEFAULT_SHRINK_DELAY_SAMPLES: u32 = 64;

/// Computes the recommended chunk pool capacity for a spherical view radius.
///
/// Matches `(4/3) * pi * r^3` rounded up to the next multiple of 100
/// (e.g., radius 8 -> `2 200`). Returns `0` for radius `0`.
#[must_use]
pub fn sphere_chunk_capacity(view_radius_chunks: u32) -> usize {
    if view_radius_chunks == 0 {
        return 0;
    }
    let r = f64::from(view_radius_chunks);
    let volume = (4.0 / 3.0) * PI * r * r * r;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ceil = volume.ceil() as usize;
    ceil.div_ceil(100) * 100
}

/// Allocates a zeroed 64 KB chunk material array directly on the heap without
/// placing a 64 KB temporary on the call stack.
#[must_use]
pub fn alloc_zeroed_material_buffer() -> Box<[MaterialId; CHUNK_VOLUME]> {
    vec![0; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("allocated exact CHUNK_VOLUME elements"))
}

/// Allocation and recycling counters for a [`ChunkPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPoolStats {
    /// Recycled 64 KB material arrays currently available in the free list.
    pub available: usize,
    /// Recycled extension slabs currently available in the free list.
    pub ext_available: usize,
    /// Material arrays currently checked out by active chunks.
    pub in_use: usize,
    /// Extension slabs currently checked out by active chunks.
    pub ext_in_use: usize,
    /// Total fresh material array allocations made on the heap.
    pub heap_allocations: u64,
    /// Total material array acquisitions satisfied from the recycled free list.
    pub recycled_allocations: u64,
    /// Total fresh extension slab allocations made on the heap.
    pub ext_heap_allocations: u64,
    /// Total extension slab acquisitions satisfied from the recycled free list.
    pub ext_recycled_allocations: u64,
    /// Total material arrays returned to the free list.
    pub returned: u64,
    /// Total material arrays dropped because the pool was full or shrank.
    pub dropped: u64,
    /// Configured target capacity (view sphere baseline).
    pub target_capacity: usize,
    /// Hard upper bound on retained idle material arrays.
    pub max_retained: usize,
}

/// Recycling pool for chunk material arrays (`Box<[MaterialId; CHUNK_VOLUME]>`)
/// and optional [`ChunkExtData`] slabs.
#[derive(Debug)]
pub struct ChunkPool {
    free_material: Vec<Box<[MaterialId; CHUNK_VOLUME]>>,
    free_ext: Vec<Box<ChunkExtData>>,
    target_capacity: usize,
    min_retained: usize,
    max_retained: usize,
    max_ext_retained: usize,
    shrink_delay_samples: u32,
    low_usage_streak: u32,
    in_use: usize,
    ext_in_use: usize,
    heap_allocations: u64,
    recycled_allocations: u64,
    ext_heap_allocations: u64,
    ext_recycled_allocations: u64,
    returned: u64,
    dropped: u64,
}

impl Default for ChunkPool {
    fn default() -> Self {
        Self::lazy(DEFAULT_CHUNK_POOL_CAPACITY)
    }
}

impl ChunkPool {
    /// Creates a pool pre-allocated for a spherical view radius in chunks.
    #[must_use]
    pub fn for_view_radius(view_radius_chunks: u32) -> Self {
        let capacity = sphere_chunk_capacity(view_radius_chunks);
        Self::with_preallocated(capacity, capacity)
    }

    /// Creates a pool with `initial_capacity` pre-allocated zeroed 64 KB
    /// material buffers and a maximum free-list retention of `max_retained`.
    #[must_use]
    pub fn with_preallocated(initial_capacity: usize, max_retained: usize) -> Self {
        let max_retained = max_retained.max(initial_capacity);
        let mut pool = Self {
            free_material: Vec::with_capacity(initial_capacity),
            free_ext: Vec::new(),
            target_capacity: initial_capacity,
            min_retained: initial_capacity / 4,
            max_retained,
            max_ext_retained: max_retained / 2,
            shrink_delay_samples: DEFAULT_SHRINK_DELAY_SAMPLES,
            low_usage_streak: 0,
            in_use: 0,
            ext_in_use: 0,
            heap_allocations: 0,
            recycled_allocations: 0,
            ext_heap_allocations: 0,
            ext_recycled_allocations: 0,
            returned: 0,
            dropped: 0,
        };
        pool.preallocate(initial_capacity);
        pool
    }

    /// Creates a lazily populated pool that starts with zero upfront heap
    /// allocations, grows on demand, recycles up to `target_capacity` buffers,
    /// and shrinks on sustained low usage.
    #[must_use]
    pub const fn lazy(target_capacity: usize) -> Self {
        Self {
            free_material: Vec::new(),
            free_ext: Vec::new(),
            target_capacity,
            min_retained: 0,
            max_retained: target_capacity,
            max_ext_retained: target_capacity / 2,
            shrink_delay_samples: DEFAULT_SHRINK_DELAY_SAMPLES,
            low_usage_streak: 0,
            in_use: 0,
            ext_in_use: 0,
            heap_allocations: 0,
            recycled_allocations: 0,
            ext_heap_allocations: 0,
            ext_recycled_allocations: 0,
            returned: 0,
            dropped: 0,
        }
    }

    /// Sets how many consecutive low-usage samples must elapse before shrinking.
    pub fn set_shrink_delay_samples(&mut self, samples: u32) {
        self.shrink_delay_samples = samples.max(1);
    }

    /// Pre-allocates up to `count` additional zeroed 64 KB material buffers
    /// (capped by `max_retained`).
    pub fn preallocate(&mut self, count: usize) {
        let remaining_room = self.max_retained.saturating_sub(self.free_material.len());
        let to_alloc = count.min(remaining_room);
        self.free_material.reserve(to_alloc);
        for _ in 0..to_alloc {
            self.free_material.push(alloc_zeroed_material_buffer());
            self.heap_allocations += 1;
        }
    }

    /// Acquires a zeroed 64 KB material array from the pool, allocating on the
    /// heap only if the free list is empty.
    #[must_use]
    pub fn acquire_material(&mut self) -> Box<[MaterialId; CHUNK_VOLUME]> {
        self.in_use += 1;
        if let Some(buf) = self.free_material.pop() {
            self.recycled_allocations += 1;
            self.low_usage_streak = 0;
            buf
        } else {
            self.heap_allocations += 1;
            self.low_usage_streak = 0;
            alloc_zeroed_material_buffer()
        }
    }

    /// Returns a material array to the pool, zeroing it before reuse, or drops
    /// it if the pool has reached `max_retained`.
    pub fn release_material(&mut self, mut buf: Box<[MaterialId; CHUNK_VOLUME]>) {
        self.in_use = self.in_use.saturating_sub(1);
        if self.free_material.len() < self.max_retained {
            buf.fill(0);
            self.free_material.push(buf);
            self.returned += 1;
        } else {
            self.dropped += 1;
        }
    }

    /// Acquires a default-initialized [`ChunkExtData`] slab from the pool.
    #[must_use]
    pub fn acquire_ext(&mut self) -> Box<ChunkExtData> {
        self.ext_in_use += 1;
        if let Some(ext) = self.free_ext.pop() {
            self.ext_recycled_allocations += 1;
            ext
        } else {
            self.ext_heap_allocations += 1;
            ChunkExtData::new_default_boxed()
        }
    }

    /// Returns a [`ChunkExtData`] slab to the pool, resetting it to SI defaults.
    pub fn release_ext(&mut self, mut ext: Box<ChunkExtData>) {
        self.ext_in_use = self.ext_in_use.saturating_sub(1);
        if self.free_ext.len() < self.max_ext_retained {
            ext.reset_to_default();
            self.free_ext.push(ext);
        }
    }

    /// Acquires a fresh zeroed [`ChunkData`] backed by a pooled material array.
    #[must_use]
    pub fn acquire_chunk(&mut self, coord: ChunkCoord) -> ChunkData {
        let material = self.acquire_material();
        ChunkData::from_parts(coord, material, None)
    }

    /// Recycles a dropped [`ChunkData`]'s backing material array (and optional
    /// extension slab) back into the pool.
    pub fn release_chunk(&mut self, chunk: ChunkData) {
        let (material, ext) = chunk.into_buffers();
        self.release_material(material);
        if let Some(ext) = ext {
            self.release_ext(ext);
        }
    }

    /// Records a periodic usage sample and shrinks excess idle buffers after
    /// sustained low usage.
    pub fn record_usage_sample(&mut self) {
        let desired_idle = self.min_retained.max(self.in_use);
        if self.free_material.len() > desired_idle.saturating_mul(2)
            && !self.free_material.is_empty()
        {
            self.low_usage_streak = self.low_usage_streak.saturating_add(1);
            if self.low_usage_streak >= self.shrink_delay_samples {
                let midpoint = desired_idle + (self.free_material.len() - desired_idle) / 2;
                self.shrink_to(midpoint);
                self.low_usage_streak = 0;
            }
        } else {
            self.low_usage_streak = 0;
        }
    }

    /// Explicitly trims idle material buffers down to at most `target_free`
    /// (and trims extension slabs proportionally).
    pub fn shrink_to(&mut self, target_free: usize) {
        if self.free_material.len() > target_free {
            let removed = self.free_material.len() - target_free;
            self.free_material.truncate(target_free);
            self.free_material.shrink_to_fit();
            self.dropped += removed as u64;
        }
        let target_ext = target_free / 2;
        if self.free_ext.len() > target_ext {
            self.free_ext.truncate(target_ext);
            self.free_ext.shrink_to_fit();
        }
    }

    /// Returns current pool statistics.
    #[must_use]
    pub const fn stats(&self) -> ChunkPoolStats {
        ChunkPoolStats {
            available: self.free_material.len(),
            ext_available: self.free_ext.len(),
            in_use: self.in_use,
            ext_in_use: self.ext_in_use,
            heap_allocations: self.heap_allocations,
            recycled_allocations: self.recycled_allocations,
            ext_heap_allocations: self.ext_heap_allocations,
            ext_recycled_allocations: self.ext_recycled_allocations,
            returned: self.returned,
            dropped: self.dropped,
            target_capacity: self.target_capacity,
            max_retained: self.max_retained,
        }
    }

    /// Number of recycled material buffers immediately available in the free list.
    #[must_use]
    pub const fn available(&self) -> usize {
        self.free_material.len()
    }

    /// Number of material buffers currently checked out.
    #[must_use]
    pub const fn in_use(&self) -> usize {
        self.in_use
    }

    /// Configured view-sphere target capacity.
    #[must_use]
    pub const fn target_capacity(&self) -> usize {
        self.target_capacity
    }

    /// Hard upper bound on retained idle material buffers.
    #[must_use]
    pub const fn max_retained(&self) -> usize {
        self.max_retained
    }
}
