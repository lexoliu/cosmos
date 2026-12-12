use rustc_hash::FxHashMap;

use crate::VoxelBody;

#[derive(Debug, Default)]
pub struct BodyRegistry {
    bodies: FxHashMap<u64, VoxelBody>,
}

impl BodyRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, body: VoxelBody) -> Option<VoxelBody> {
        self.bodies.insert(body.id, body)
    }

    #[must_use]
    pub fn contains(&self, id: u64) -> bool {
        self.bodies.contains_key(&id)
    }

    #[must_use]
    pub fn get(&self, id: u64) -> Option<&VoxelBody> {
        self.bodies.get(&id)
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut VoxelBody> {
        self.bodies.get_mut(&id)
    }

    pub fn remove(&mut self, id: u64) -> Option<VoxelBody> {
        self.bodies.remove(&id)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// Whether the registry is empty. An empty registry means nothing was
    /// loaded, which callers check for rather than meeting it later as a
    /// lookup failure.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&u64, &VoxelBody)> {
        self.bodies.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::BodyRegistry;
    use crate::VoxelBody;

    #[test]
    fn insert_and_get_body() {
        let mut registry = BodyRegistry::new();
        registry.insert(VoxelBody::new(7));
        assert!(registry.contains(7));
        assert!(registry.get(7).is_some());
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.iter().count(), 1);
        assert!(registry.remove(7).is_some());
        assert!(!registry.contains(7));
    }
}
