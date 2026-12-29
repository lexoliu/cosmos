//! Species geometry in local voxel coordinates, facing +Z. Each articulated piece
//! occupies its own tight S64 bounds but shares the rest pose and material palette.

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, LocalPos};
use cosmos_core::creature::{BodyPlan, CreatureRegistry};
use cosmos_core::voxel::MaterialId;
use cosmos_render::S64Builder;
use glam::Vec3;

use super::{BodyPart, CreaturePalette, Joint, Leg, SpeciesVoxelModel, head, ring, tail, torso};

struct Sculpt {
    cells: Box<[MaterialId; CHUNK_VOLUME]>,
    builder: S64Builder,
    parts: Vec<BodyPart>,
    legs: Vec<Leg>,
}

impl Sculpt {
    fn new() -> Self {
        Self {
            cells: vec![0; CHUNK_VOLUME]
                .into_boxed_slice()
                .try_into()
                .expect("chunk volume"),
            builder: S64Builder::new(),
            parts: Vec::new(),
            legs: Vec::new(),
        }
    }

    fn oval(&mut self, centre: [f32; 3], radius: [f32; 3], material: MaterialId) {
        self.taper(centre, centre, radius, 1.0, material);
    }

    /// Swept ellipsoid with linear taper. Overlapping caps keep the joints closed.
    fn taper(
        &mut self,
        from: [f32; 3],
        to: [f32; 3],
        radius: [f32; 3],
        end_scale: f32,
        material: MaterialId,
    ) {
        let (start, end, radii) = (
            Vec3::from_array(from),
            Vec3::from_array(to),
            Vec3::from_array(radius),
        );
        let axis = (end - start) / radii;
        let inv_length = if axis == Vec3::ZERO {
            0.0
        } else {
            axis.length_squared().recip()
        };
        let bound = radii * end_scale.max(1.0);
        let min = (start.min(end) - bound).floor().max(Vec3::ZERO).as_ivec3();
        let max = (start.max(end) + bound)
            .ceil()
            .as_ivec3()
            .min(glam::IVec3::splat(
                i32::try_from(CHUNK_SIZE).expect("chunk fits i32"),
            ));
        for z in min.z..max.z {
            for y in min.y..max.y {
                for x in min.x..max.x {
                    let local = glam::IVec3::new(x, y, z);
                    let relative = (local.as_vec3() + 0.5 - start) / radii;
                    let t = (relative.dot(axis) * inv_length).clamp(0.0, 1.0);
                    if (relative - axis * t).length_squared()
                        <= (end_scale - 1.0).mul_add(t, 1.0).powi(2)
                    {
                        let [x, y, z] = local
                            .to_array()
                            .map(|v| u8::try_from(v).expect("bounded voxel index"));
                        self.cells[LocalPos::new(x, y, z).to_index()] = material;
                    }
                }
            }
        }
    }

    fn geometry(&mut self) -> cosmos_render::S64 {
        let s64 = self.builder.build_for_chunk_material(&self.cells);
        self.cells.fill(0);
        s64
    }

    fn finish(&mut self, pivot: [f32; 3], phase_offset: f32, joint: Joint) {
        let s64 = self.geometry();
        self.parts.push(BodyPart {
            s64,
            pivot: Vec3::from_array(pivot),
            phase_offset,
            joint,
        });
    }

    fn sole(&self) -> Vec<(f32, f32)> {
        let mut bottom = [u8::MAX; CHUNK_SIZE];
        for (index, &mat) in self.cells.iter().enumerate() {
            if mat != 0 {
                let pos = LocalPos::from_index(index);
                let min = &mut bottom[usize::from(pos.z)];
                *min = (*min).min(pos.y);
            }
        }
        (0_u8..)
            .zip(bottom)
            .filter(|&(_, y)| y != u8::MAX)
            .map(|(z, y)| (f32::from(z), f32::from(y)))
            .collect()
    }

    fn legs(&mut self, shape: &Limbs) {
        for rear in [true, false] {
            for side in [-1.0, 1.0] {
                let x = f32::mul_add(side, shape.width, 16.0);
                let z = if rear { shape.hind } else { shape.fore };
                let hip = [x, shape.hip, z];
                let knee = [x, shape.hip * 0.60, z + if rear { 1.15 } else { -0.75 }];
                let hock = [x, shape.hip * 0.24, z + if rear { -1.2 } else { 0.12 }];
                let ankle = [x, 1.25, z + if rear { -0.55 } else { 0.25 }];
                let r = shape.radius;
                self.taper(hip, knee, [r * 1.43, r * 1.9, r * 1.74], 0.77, shape.upper);
                let upper = self.geometry();
                self.taper(knee, hock, [r, r * 1.15, r * 1.15], 0.78, shape.lower);
                self.taper(hock, ankle, [r * 0.8, r, r * 0.87], 0.95, shape.lower);
                let pad = ankle[2] + 0.48;
                self.oval([x, 0.92, pad], [1.16 * r, 1.07, 1.42 * r], shape.foot);
                let sole = self.sole();
                let lower = self.geometry();
                self.legs.push(Leg {
                    upper,
                    lower,
                    hip: Vec3::from_array(hip),
                    knee: Vec3::from_array(knee),
                    paw: Vec3::new(x, 0.0, pad),
                    right: side > 0.0,
                    rear,
                    sole,
                });
            }
        }
    }
}

struct Limbs {
    width: f32,
    hip: f32,
    hind: f32,
    fore: f32,
    radius: f32,
    upper: MaterialId,
    lower: MaterialId,
    foot: MaterialId,
}

pub(super) fn build_species_model(
    species_name: &str,
    creatures: &CreatureRegistry,
    pal: CreaturePalette,
) -> SpeciesVoxelModel {
    let def = creatures
        .get_by_name(species_name)
        .expect("rendered species must be registered");
    let mut model = Sculpt::new();
    // Match the registered eye (or sensory ring) height. Stride is in model voxels, resting
    // respiratory rate in Hz, and lateral tail excursion in radians.
    let (eye_y, stride, breath_hz, tail_swing) = match species_name {
        "wolf" => {
            wolf(&mut model, pal);
            (15.67, 22.0, 0.38, 0.38)
        }
        "boar" => {
            boar(&mut model, pal);
            (10.5, 15.0, 0.32, 0.24)
        }
        "ice_bear" => {
            bear(&mut model, pal);
            (14.5, 22.0, 0.21, 0.13)
        }
        "sand_worm" => {
            worm(&mut model, pal);
            (super::burrow::HEAD_RADIUS, 28.0, 0.18, 0.0)
        }
        _ => {
            from_plan(&mut model, &def.body_plan, pal);
            (def.senses.eye_height_m / 0.1, 18.0, 0.3, 0.0)
        }
    };
    // Centre the stance over the support cell. The nose and tail make
    // the middle of the sculpture a poor estimate of the paw midpoint.
    let centre = match model.legs.as_slice() {
        [hind, .., fore] => (hind.paw + fore.paw) * 0.5,
        _ => Vec3::new(16.0, 0.0, 15.5),
    };
    SpeciesVoxelModel {
        parts: model.parts,
        legs: model.legs,
        voxel_scale: def.senses.eye_height_m / eye_y,
        speed_m_s: def.stats.speed,
        leap_clearance_m: cosmos_engine::fauna::habitat::leap_clearance_m(def),
        can_swim: matches!(
            def.locomotion,
            cosmos_core::creature::LocomotionType::Walking { can_swim: true, .. }
        ),
        centre,
        stride,
        breath_hz,
        tail_swing,
        variation: def.body_plan.variation,
    }
}

fn wolf(m: &mut Sculpt, p: CreaturePalette) {
    // Tucked flank, deeper ribs, pale throat and dark saddle.
    m.taper(
        [16.0, 11.3, 10.0],
        [16.0, 11.6, 19.0],
        [3.55, 3.85, 4.7],
        1.07,
        p.gray,
    );
    m.oval([16.0, 10.6, 19.0], [3.6, 4.6, 4.2], p.gray);
    m.oval([16.0, 9.1, 18.7], [3.15, 3.2, 4.2], p.cream);
    m.taper(
        [16.0, 14.0, 9.5],
        [16.0, 14.35, 20.0],
        [2.6, 1.55, 3.45],
        1.1,
        p.umber,
    );
    m.oval([16.0, 12.6, 20.2], [3.9, 4.0, 3.3], p.gray);
    m.finish([16.0, 11.5, 15.0], 0.0, torso);

    m.taper(
        [16.0, 12.0, 20.0],
        [16.0, 15.0, 24.5],
        [3.7, 3.8, 3.8],
        0.85,
        p.gray,
    );
    m.taper(
        [16.0, 9.8, 21.4],
        [16.0, 13.3, 25.8],
        [2.9, 2.7, 2.9],
        0.80,
        p.cream,
    );
    m.oval([16.0, 15.6, 24.9], [3.5, 3.25, 3.52], p.gray);
    m.taper(
        [16.0, 14.0, 26.1],
        [16.0, 14.0, 29.7],
        [2.35, 1.76, 2.4],
        0.67,
        p.cream,
    );
    m.oval([16.0, 14.8, 28.4], [1.9, 1.25, 1.99], p.gray);
    m.oval([16.0, 14.5, 30.2], [1.46, 0.95, 1.12], p.nose);
    for side in [-1.0, 1.0] {
        let x = f32::mul_add(side, 2.16, 16.0);
        m.taper(
            [x, 17.3, 24.1],
            [f32::mul_add(side, 2.6, 16.0), 21.35, 24.1],
            [1.5, 1.95, 1.52],
            0.25,
            p.umber,
        );
        m.oval([x, 18.5, 25.1], [0.89, 1.42, 0.68], p.russet);
        m.oval([x, 14.35, 26.65], [1.3, 1.6, 1.5], p.cream);
        m.oval([x, 16.5, 27.0], [1.2, 0.77, 0.9], p.cream);
        m.oval([x, 15.67, 27.5], [0.98, 0.66, 0.97], p.eye);
    }
    m.finish([16.0, 12.4, 20.2], 0.0, head);

    m.taper(
        [16.0, 12.3, 7.2],
        [16.0, 8.5, 3.8],
        [1.6, 1.9, 1.8],
        1.24,
        p.gray,
    );
    m.taper(
        [16.0, 8.5, 3.8],
        [16.0, 5.9, 1.15],
        [2.0, 2.0, 2.0],
        0.58,
        p.cream,
    );
    m.finish([16.0, 12.3, 7.2], 0.0, tail);
    m.legs(&Limbs {
        width: 2.15,
        hip: 10.4,
        hind: 9.2,
        fore: 19.8,
        radius: 1.16,
        upper: p.gray,
        lower: p.cream,
        foot: p.umber,
    });
}

fn boar(m: &mut Sculpt, p: CreaturePalette) {
    // Barrel ribs and a raised ridge of dark bristles over the shoulders.
    m.taper(
        [16.0, 9.0, 9.8],
        [16.0, 10.0, 18.5],
        [4.55, 5.15, 5.4],
        1.12,
        p.umber,
    );
    m.oval([16.0, 10.2, 18.1], [5.5, 6.12, 6.4], p.russet);
    m.taper(
        [16.0, 13.1, 9.0],
        [16.0, 15.4, 18.6],
        [2.65, 1.45, 3.2],
        1.08,
        p.umber,
    );
    m.finish([16.0, 9.55, 14.8], 0.0, torso);
    m.taper(
        [16.0, 10.0, 20.7],
        [16.0, 7.0, 27.8],
        [4.7, 5.4, 4.6],
        0.48,
        p.umber,
    );
    m.oval([16.0, 6.8, 28.9], [2.9, 2.1, 1.63], p.snout);
    for side in [-1.0, 1.0] {
        let x = f32::mul_add(side, 3.1, 16.0);
        m.taper(
            [x, 12.4, 21.7],
            [f32::mul_add(side, 4.8, 16.0), 15.6, 22.1],
            [1.63, 2.3, 1.7],
            0.35,
            p.umber,
        );
        m.oval([x, 10.5, 25.2], [0.95, 0.81, 1.03], p.eye);
        m.oval(
            [f32::mul_add(side, 1.35, 16.0), 6.9, 30.3],
            [0.6, 0.96, 0.82],
            p.nose,
        );
        m.taper(
            [f32::mul_add(side, 2.2, 16.0), 5.9, 26.5],
            [f32::mul_add(side, 3.8, 16.0), 6.3, 28.1],
            [0.99, 1.0, 1.1],
            0.85,
            p.bone,
        );
        m.taper(
            [f32::mul_add(side, 3.8, 16.0), 6.3, 28.1],
            [f32::mul_add(side, 4.3, 16.0), 8.44, 28.0],
            [0.89, 1.25, 1.0],
            0.42,
            p.bone,
        );
    }
    m.finish([16.0, 9.8, 20.9], 0.0, head);
    m.taper(
        [16.0, 10.0, 5.8],
        [16.5, 11.1, 2.85],
        [1.1, 1.0, 0.9],
        0.72,
        p.umber,
    );
    m.taper(
        [16.5, 11.1, 2.85],
        [16.5, 8.25, 2.1],
        [0.94, 1.25, 1.2],
        0.7,
        p.umber,
    );
    m.finish([16.0, 10.0, 5.8], 0.0, tail);
    m.legs(&Limbs {
        width: 3.3,
        hip: 7.8,
        hind: 9.0,
        fore: 19.6,
        radius: 1.48,
        upper: p.russet,
        lower: p.umber,
        foot: p.horn,
    });
}

fn bear(m: &mut Sculpt, p: CreaturePalette) {
    // A heavy rump and a long tapering neck distinguish the bear from the canids.
    m.taper(
        [16.0, 11.0, 9.0],
        [16.0, 11.4, 17.5],
        [5.4, 6.23, 6.48],
        0.99,
        p.white,
    );
    m.oval([16.0, 12.6, 18.2], [5.7, 6.18, 6.5], p.white);
    m.finish([16.0, 11.8, 14.4], 0.0, torso);
    m.taper(
        [16.0, 13.3, 19.8],
        [16.0, 13.4, 25.5],
        [4.82, 5.0, 5.25],
        0.72,
        p.white,
    );
    m.oval([16.0, 13.7, 25.8], [3.6, 3.9, 3.77], p.white);
    m.taper(
        [16.0, 12.2, 26.6],
        [16.0, 12.5, 30.1],
        [2.72, 2.28, 2.8],
        0.6,
        p.white,
    );
    for side in [-1.0, 1.0] {
        let x = f32::mul_add(side, 2.5, 16.0);
        m.oval([x, 16.7, 24.3], [1.48, 1.48, 1.3], p.white);
        m.oval([x, 16.7, 25.3], [0.89, 0.95, 0.7], p.cream);
        m.oval([x, 14.5, 28.4], [0.78, 0.69, 0.9], p.eye);
    }
    m.oval([16.0, 13.1, 30.77], [1.7, 1.2, 1.14], p.nose);
    m.finish([16.0, 13.3, 20.2], 0.0, head);
    m.oval([16.0, 10.0, 3.3], [1.8, 2.15, 2.3], p.white);
    m.finish([16.0, 10.5, 4.0], 0.0, tail);
    m.legs(&Limbs {
        width: 3.43,
        hip: 10.0,
        hind: 8.0,
        fore: 19.3,
        radius: 2.1,
        upper: p.white,
        lower: p.white,
        foot: p.white,
    });
}

fn worm(m: &mut Sculpt, p: CreaturePalette) {
    use super::burrow::{HEAD_RADIUS, RINGS, SPACING};
    for segment in 0_u8..RINGS {
        let z = f32::mul_add(f32::from(segment), SPACING, 4.5);
        let radius = f32::mul_add(f32::from(RINGS - 1 - segment), -0.39, HEAD_RADIUS);
        let centre = [16.0, radius, z];
        m.oval(centre, [radius, radius, 4.6], p.chitin);
        m.oval(
            [16.0, radius, z - 0.68],
            [radius + 0.57, radius, 2.33],
            p.scales,
        );
        if segment == RINGS - 1 {
            // Feeding disc, recessed mouth and an inward-facing radial row of teeth.
            m.oval([16.0, radius, z + 3.0], [4.6, 4.62, 1.75], p.flesh);
            m.oval([16.0, radius, z + 3.55], [3.5, 3.45, 1.3], p.horn);
            for k in 0_u8..10 {
                let (sin, cos) = (std::f32::consts::TAU * f32::from(k) / 10.0).sin_cos();
                m.taper(
                    [
                        f32::mul_add(sin, 4.1, 16.0),
                        f32::mul_add(cos, 4.1, radius),
                        z + 2.89,
                    ],
                    [
                        f32::mul_add(sin, 2.74, 16.0),
                        f32::mul_add(cos, 2.74, radius),
                        z + 4.76,
                    ],
                    [0.92, 0.92, 1.07],
                    0.43,
                    p.bone,
                );
            }
        }
        m.finish(
            centre,
            f32::from(RINGS - 1 - segment) / f32::from(RINGS - 1),
            ring,
        );
    }
}

fn from_plan(m: &mut Sculpt, plan: &BodyPlan, p: CreaturePalette) {
    let [width, _, length] = plan.size.map(f32::from);
    for part in &plan.parts {
        let a = Vec3::from_array(part.region.min.map(f32::from));
        let b = Vec3::from_array(part.region.max.map(f32::from)) + 1.0;
        let offset = Vec3::new(
            f32::mul_add(width, -0.5, 16.0),
            0.0,
            f32::mul_add(length, -0.5, 15.5),
        );
        let mat = match part.name.as_str() {
            "head" => p.russet,
            "legs" | "front_legs" => p.horn,
            "jaws" | "tusks" | "claws" | "maw" => p.bone,
            _ => p.umber,
        };
        m.oval(
            ((a + b) * 0.5 + offset).to_array(),
            ((b - a) * 0.5).to_array(),
            mat,
        );
    }
    m.finish([16.0, 0.0, 15.5], 0.0, torso);
}
