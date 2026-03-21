pub mod sources {
    pub mod common {
        #[must_use]
        pub fn types_wgsl() -> &'static str {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/shaders/common/types.wgsl"))
        }

        #[must_use]
        pub fn math_wgsl() -> &'static str {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/shaders/common/math.wgsl"))
        }

        #[must_use]
        pub fn color_wgsl() -> &'static str {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/shaders/common/color.wgsl"))
        }
    }

    #[must_use]
    pub fn triangle_wgsl() -> &'static str {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/shaders/triangle.wgsl"))
    }

    #[must_use]
    pub fn compute_stub_wgsl() -> &'static str {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/shaders/compute_stub.wgsl"))
    }
}
