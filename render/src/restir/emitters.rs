//! Maintain the power ranking across chunk edits. A source below the GPU
//! cutoff can return to the sampled set when a brighter chunk leaves.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::{
    ChunkCoord, EmissiveLightGpu, FxHashMap, MAX_GPU_EMISSIVE_LIGHTS, MaterialGpu, MaterialId,
    RawEmissiveVoxel, emitted_radiance, luminance,
};

// The complete table follows chunk Z/Y/X order, then S64 traversal order.
type ChunkKey = [i32; 3];

const fn chunk_key(coord: ChunkCoord) -> ChunkKey {
    [coord.z, coord.y, coord.x]
}

#[derive(Debug, Clone, Copy)]
struct RankedLight {
    raw: RawEmissiveVoxel,
    power: f32,
    chunk: ChunkKey,
    ordinal: u16,
}

impl Ord for RankedLight {
    fn cmp(&self, other: &Self) -> Ordering {
        let [x, y, z] = self.raw.world_center;
        let [ox, oy, oz] = other.raw.world_center;
        other
            .power
            .total_cmp(&self.power)
            .then_with(|| x.total_cmp(&ox))
            .then_with(|| y.total_cmp(&oy))
            .then_with(|| z.total_cmp(&oz))
            // Distant voxel centres can round to the same f32.
            .then_with(|| self.chunk.cmp(&other.chunk))
            .then_with(|| self.ordinal.cmp(&other.ordinal))
    }
}

impl PartialOrd for RankedLight {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedLight {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RankedLight {}

fn spectrum(palette: &[MaterialGpu], id: MaterialId) -> [f32; 3] {
    palette
        .get(usize::from(id))
        .map_or([0.0; 3], emitted_radiance)
}

#[expect(clippy::cast_precision_loss, reason = "a voxel has at most six faces")]
fn power(raw: &RawEmissiveVoxel, rgb: [f32; 3]) -> Option<f32> {
    let flux = luminance(rgb) * raw.area_scale * raw.face_mask.count_ones().max(1) as f32;
    (flux > 1e-6).then_some(flux)
}

const fn packed(raw: &RawEmissiveVoxel, rgb: [f32; 3], flux: f32) -> EmissiveLightGpu {
    let [x, y, z] = raw.world_center;
    let [red, green, blue] = rgb;
    EmissiveLightGpu {
        pos_power: [x, y, z, flux],
        radiance_half_extent: [red, green, blue, raw.half_extent],
        face_mask: raw.face_mask,
        area_scale: raw.area_scale,
        ..EmissiveLightGpu::empty()
    }
}

#[derive(Debug, Default)]
struct Ranking {
    lights: BTreeSet<RankedLight>,
    spectra: FxHashMap<MaterialId, [f32; 3]>,
    // Last light of the previously sampled prefix, if the table overflowed.
    cutoff: Option<RankedLight>,
    dirty: bool,
}

impl Ranking {
    fn source(
        &mut self,
        chunk: ChunkKey,
        index: usize,
        raw: RawEmissiveVoxel,
        rgb: [f32; 3],
    ) -> Option<RankedLight> {
        let light = RankedLight {
            power: power(&raw, rgb)?,
            raw,
            chunk,
            ordinal: u16::try_from(index).expect("a chunk holds at most 32³ voxels"),
        };
        if self.cutoff.is_none_or(|last| light <= last) {
            self.dirty = true;
        }
        Some(light)
    }

    fn insert(&mut self, chunk: ChunkKey, sources: &[RawEmissiveVoxel], palette: &[MaterialGpu]) {
        for (i, &raw) in sources.iter().enumerate() {
            let rgb = *self
                .spectra
                .entry(raw.material_id)
                .or_insert_with(|| spectrum(palette, raw.material_id));
            if let Some(light) = self.source(chunk, i, raw, rgb) {
                self.lights.insert(light);
            }
        }
    }

    fn remove(&mut self, chunk: ChunkKey, sources: &[RawEmissiveVoxel]) {
        for (i, &raw) in sources.iter().enumerate() {
            if let Some(light) = self.source(chunk, i, raw, self.spectra[&raw.material_id]) {
                self.lights.remove(&light);
            }
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Emitters {
    chunks: BTreeMap<ChunkKey, Vec<RawEmissiveVoxel>>,
    ranking: Ranking,
}

impl Emitters {
    pub(super) fn replace_chunk(
        &mut self,
        coord: ChunkCoord,
        sources: Vec<RawEmissiveVoxel>,
        palette: &[MaterialGpu],
    ) {
        if sources.is_empty() {
            self.remove_chunk(coord);
            return;
        }
        let key = chunk_key(coord);
        if self.chunks.get(&key) == Some(&sources) {
            return;
        }
        self.remove_chunk(coord);
        self.ranking.insert(key, &sources, palette);
        self.chunks.insert(key, sources);
    }

    pub(super) fn remove_chunk(&mut self, coord: ChunkCoord) {
        let key = chunk_key(coord);
        if let Some(sources) = self.chunks.remove(&key) {
            self.ranking.remove(key, &sources);
        }
    }

    pub(super) fn replace_scene(
        &mut self,
        chunks: FxHashMap<ChunkCoord, Vec<RawEmissiveVoxel>>,
        palette: &[MaterialGpu],
    ) {
        let next = chunks.into_iter().map(|(c, v)| (chunk_key(c), v)).collect();
        if self.chunks != next {
            self.chunks = next;
            self.relight(palette);
        }
    }

    fn relight(&mut self, palette: &[MaterialGpu]) {
        self.ranking.spectra.clear();
        self.ranking.lights.clear();
        self.ranking.dirty = true;
        for (&key, sources) in &self.chunks {
            self.ranking.insert(key, sources, palette);
        }
    }

    pub(super) const fn truncated(&self) -> bool {
        self.ranking.lights.len() > MAX_GPU_EMISSIVE_LIGHTS
    }

    /// A new palette can change power without changing geometry or material IDs.
    #[expect(
        clippy::float_cmp,
        reason = "reuse requires exactly the same GPU inputs"
    )]
    pub(super) fn update(
        &mut self,
        palette: &[MaterialGpu],
        current: &mut Vec<EmissiveLightGpu>,
    ) -> bool {
        if self
            .ranking
            .spectra
            .iter()
            .any(|(&id, &rgb)| spectrum(palette, id) != rgb)
        {
            self.relight(palette);
        }
        let truncated = self.truncated();
        let index = &mut self.ranking;
        // Losing the last overflow light switches the table to traversal order,
        // even if the removed light was outside the sampled prefix.
        if !std::mem::take(&mut index.dirty) && truncated == index.cutoff.is_some() {
            return false;
        }
        if truncated {
            let mut last = None;
            let lights = index
                .lights
                .iter()
                .take(MAX_GPU_EMISSIVE_LIGHTS)
                .map(|light| {
                    last = Some(light);
                    packed(
                        &light.raw,
                        spectrum(palette, light.raw.material_id),
                        light.power,
                    )
                });
            let changed = replace_lights(current, lights);
            index.cutoff = last.copied();
            changed
        } else {
            index.cutoff = None;
            let lights = self.chunks.values().flatten().filter_map(|raw| {
                let rgb = spectrum(palette, raw.material_id);
                Some(packed(raw, rgb, power(raw, rgb)?))
            });
            replace_lights(current, lights)
        }
    }
}

// Alias entries are derived from the ordered inputs. Leave them intact if all
// indices still identify the same lights, including edits below the cutoff.
fn replace_lights(
    current: &mut Vec<EmissiveLightGpu>,
    lights: impl Iterator<Item = EmissiveLightGpu>,
) -> bool {
    let mut changed = false;
    let mut count = 0;
    for light in lights {
        if let Some(existing) = current.get_mut(count) {
            let entry = EmissiveLightGpu {
                alias_prob: existing.alias_prob,
                alias_index: existing.alias_index,
                ..light
            };
            if *existing != entry {
                *existing = entry;
                changed = true;
            }
        } else {
            current.push(light);
            changed = true;
        }
        count += 1;
    }
    changed |= current.len() != count;
    current.truncate(count);
    changed
}
