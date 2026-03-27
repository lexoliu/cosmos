use smallvec::SmallVec;

use cosmos_core::coord::WorldPos;

#[derive(Debug, Clone, PartialEq)]
pub struct PowerNetwork {
    pub id: u64,
    pub generators: SmallVec<[WorldPos; 8]>,
    pub consumers: SmallVec<[WorldPos; 32]>,
    pub total_supply: f32,
    pub total_demand: f32,
    pub satisfaction: f32,
}

impl PowerNetwork {
    pub fn rebalance(&mut self, supply: f32, demand: f32) {
        self.total_supply = supply.max(0.0);
        self.total_demand = demand.max(0.0);
        self.satisfaction = if self.total_demand == 0.0 {
            1.0
        } else {
            (self.total_supply / self.total_demand).clamp(0.0, 1.0)
        };
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use smallvec::smallvec;

    use cosmos_core::coord::WorldPos;

    use super::PowerNetwork;

    #[test]
    fn power_network_rebalances_to_brownout_ratio() {
        let mut network = PowerNetwork {
            id: 1,
            generators: smallvec![WorldPos { x: 0, y: 0, z: 0 }],
            consumers: smallvec![WorldPos { x: 1, y: 0, z: 0 }],
            total_supply: 0.0,
            total_demand: 0.0,
            satisfaction: 0.0,
        };
        network.rebalance(20.0, 40.0);
        assert_eq!(network.satisfaction, 0.5);
    }

    proptest! {
        #[test]
        fn power_network_satisfaction_stays_in_valid_range(
            supply in -1000.0f32..1000.0,
            demand in -1000.0f32..1000.0,
        ) {
            let mut network = PowerNetwork {
                id: 7,
                generators: smallvec![],
                consumers: smallvec![],
                total_supply: 0.0,
                total_demand: 0.0,
                satisfaction: 0.0,
            };

            network.rebalance(supply, demand);

            prop_assert!(network.total_supply >= 0.0);
            prop_assert!(network.total_demand >= 0.0);
            prop_assert!((0.0..=1.0).contains(&network.satisfaction));
            if network.total_demand == 0.0 {
                prop_assert_eq!(network.satisfaction, 1.0);
            }
        }
    }
}
