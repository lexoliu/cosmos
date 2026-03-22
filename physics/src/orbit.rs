#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerOrbit {
    pub semi_major_axis: f64,
    pub eccentricity: f64,
    pub inclination: f64,
    pub longitude_ascending: f64,
    pub argument_periapsis: f64,
    pub mean_anomaly_epoch: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HohmannTransfer {
    pub burn1_dv: f64,
    pub burn2_dv: f64,
    pub transfer_time_seconds: f64,
}

impl KeplerOrbit {
    #[must_use]
    pub fn circular(radius: f64) -> Self {
        Self {
            semi_major_axis: radius,
            eccentricity: 0.0,
            inclination: 0.0,
            longitude_ascending: 0.0,
            argument_periapsis: 0.0,
            mean_anomaly_epoch: 0.0,
        }
    }

    #[must_use]
    pub fn circularize_delta_v(&self, mu: f64, current_radius: f64) -> f64 {
        let circular_velocity = (mu / current_radius).sqrt();
        let apoapsis = self.semi_major_axis * (1.0 + self.eccentricity);
        let periapsis = self.semi_major_axis * (1.0 - self.eccentricity);
        let a = self.semi_major_axis;
        let current_velocity =
            if (current_radius - apoapsis).abs() < (current_radius - periapsis).abs() {
                (mu * (2.0 / current_radius - 1.0 / a)).sqrt()
            } else {
                (mu * (2.0 / current_radius - 1.0 / a)).sqrt()
            };
        (circular_velocity - current_velocity).abs()
    }

    #[must_use]
    pub fn hohmann_to_radius(&self, mu: f64, target_radius: f64) -> HohmannTransfer {
        let r1 = self.semi_major_axis;
        let r2 = target_radius;
        let transfer_a = (r1 + r2) * 0.5;

        let v1 = (mu / r1).sqrt();
        let v2 = (mu / r2).sqrt();
        let transfer_v1 = (mu * (2.0 / r1 - 1.0 / transfer_a)).sqrt();
        let transfer_v2 = (mu * (2.0 / r2 - 1.0 / transfer_a)).sqrt();

        HohmannTransfer {
            burn1_dv: (transfer_v1 - v1).abs(),
            burn2_dv: (v2 - transfer_v2).abs(),
            transfer_time_seconds: std::f64::consts::PI * (transfer_a.powi(3) / mu).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KeplerOrbit;

    #[test]
    fn circular_orbit_has_zero_circularize_delta_v() {
        let orbit = KeplerOrbit::circular(7000.0);
        let dv = orbit.circularize_delta_v(398600.4418, 7000.0);
        assert!(dv < 1e-6);
    }

    #[test]
    fn hohmann_transfer_is_positive() {
        let orbit = KeplerOrbit::circular(7000.0);
        let transfer = orbit.hohmann_to_radius(398600.4418, 12000.0);
        assert!(transfer.burn1_dv > 0.0);
        assert!(transfer.burn2_dv > 0.0);
        assert!(transfer.transfer_time_seconds > 0.0);
    }
}
