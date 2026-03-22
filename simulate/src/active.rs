use cosmos_core::coord::ChunkCoord;
use rustc_hash::FxHashSet;

#[derive(Debug, Default, Clone)]
pub struct ActiveChunks {
    thermal: FxHashSet<ChunkCoord>,
    fluid: FxHashSet<ChunkCoord>,
    granular: FxHashSet<ChunkCoord>,
    burning: FxHashSet<ChunkCoord>,
    signal: FxHashSet<ChunkCoord>,
    agriculture: FxHashSet<ChunkCoord>,
    logistics: FxHashSet<ChunkCoord>,
    weather: FxHashSet<ChunkCoord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimKind {
    Thermal,
    Fluid,
    Granular,
    Burning,
    Signal,
    Agriculture,
    Logistics,
    Weather,
}

impl ActiveChunks {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn activate(&mut self, kind: SimKind, coord: ChunkCoord) {
        self.set_mut(kind).insert(coord);
    }

    pub fn deactivate(&mut self, kind: SimKind, coord: ChunkCoord) {
        self.set_mut(kind).remove(&coord);
    }

    #[must_use]
    pub fn is_active(&self, kind: SimKind, coord: ChunkCoord) -> bool {
        self.set(kind).contains(&coord)
    }

    pub fn activate_neighbors_6(&mut self, kind: SimKind, coord: ChunkCoord) {
        for (dx, dy, dz) in [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            self.activate(
                kind,
                ChunkCoord {
                    x: coord.x + dx,
                    y: coord.y + dy,
                    z: coord.z + dz,
                },
            );
        }
    }

    #[must_use]
    pub fn iter(&self, kind: SimKind) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.set(kind).iter().copied()
    }

    #[must_use]
    pub fn len(&self, kind: SimKind) -> usize {
        self.set(kind).len()
    }

    fn set(&self, kind: SimKind) -> &FxHashSet<ChunkCoord> {
        match kind {
            SimKind::Thermal => &self.thermal,
            SimKind::Fluid => &self.fluid,
            SimKind::Granular => &self.granular,
            SimKind::Burning => &self.burning,
            SimKind::Signal => &self.signal,
            SimKind::Agriculture => &self.agriculture,
            SimKind::Logistics => &self.logistics,
            SimKind::Weather => &self.weather,
        }
    }

    fn set_mut(&mut self, kind: SimKind) -> &mut FxHashSet<ChunkCoord> {
        match kind {
            SimKind::Thermal => &mut self.thermal,
            SimKind::Fluid => &mut self.fluid,
            SimKind::Granular => &mut self.granular,
            SimKind::Burning => &mut self.burning,
            SimKind::Signal => &mut self.signal,
            SimKind::Agriculture => &mut self.agriculture,
            SimKind::Logistics => &mut self.logistics,
            SimKind::Weather => &mut self.weather,
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use super::{ActiveChunks, SimKind};

    #[test]
    fn activate_and_deactivate_chunks() {
        let mut active = ActiveChunks::new();
        let coord = ChunkCoord { x: 1, y: 2, z: 3 };
        active.activate(SimKind::Thermal, coord);
        assert!(active.is_active(SimKind::Thermal, coord));
        assert_eq!(active.len(SimKind::Thermal), 1);
        active.deactivate(SimKind::Thermal, coord);
        assert!(!active.is_active(SimKind::Thermal, coord));
    }

    #[test]
    fn neighbor_activation_marks_six_faces() {
        let mut active = ActiveChunks::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        active.activate_neighbors_6(SimKind::Fluid, coord);
        assert_eq!(active.len(SimKind::Fluid), 6);
        assert!(active.is_active(SimKind::Fluid, ChunkCoord { x: 1, y: 0, z: 0 }));
        assert!(active.is_active(SimKind::Fluid, ChunkCoord { x: -1, y: 0, z: 0 }));
    }
}
