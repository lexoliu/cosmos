#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerOrbit {
    pub semi_major_axis: f64,
    pub eccentricity: f64,
    pub inclination: f64,
    pub longitude_ascending: f64,
    pub argument_periapsis: f64,
    pub mean_anomaly_epoch: f64,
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
}
