use std::collections::BTreeMap;

use kata_kernel::resample::{Stencil, resample};
use kata_model::{MM_PER_M, Mesh, element_id};

use crate::{Error, input};

use super::envelope::Surface;

struct Inset {
    stencil: Stencil,
    faces: Vec<[u32; 3]>,
    heights: Vec<f32>,
}

impl Inset {
    fn quad(&mut self, [a, b, c, d]: [u32; 4], parent: u32) {
        self.faces.extend([[a, b, c], [a, c, d]]);
        self.stencil.parents.extend([Some(parent), Some(parent + 1)]);
    }

    // Each spoke is shared by two adjacent sectors. Its origin never depends on
    // depth or hood, so sliding the lip does not reassign painted attributes.
    fn spoke(
        &mut self,
        mesh: &Mesh,
        [center, outer]: [u32; 2],
        scale: f32,
        rings: &[[f32; 3]],
        skin: &Surface<'_>,
    ) -> Vec<u32> {
        let a = mesh.positions[center as usize];
        let b = mesh.positions[outer as usize];
        let hood = skin.controls["abdomen.navel_hood"];
        let depth = skin.controls["abdomen.navel_depth"];
        let top = (b[1] - a[1]).max(0.0).atan2((b[0] - a[0]).abs()).sin();
        let mut rows = vec![outer];
        for &[radius, z, lip] in rings {
            let radius = radius * scale;
            let row = u32::try_from(self.stencil.rows.len()).expect("body fits u32");
            self.stencil.rows.push(vec![(center, 1.0 - radius), (outer, radius)]);
            self.heights.push((depth.mul_add(z, top * hood * lip)) / MM_PER_M);
            rows.push(row);
        }
        rows
    }
}

pub fn inset(mesh: &Mesh, center: u32, rings: &[[f32; 3]], skin: &Surface<'_>) -> Result<Mesh, Error> {
    let mut inset = Inset {
        stencil: Stencil {
            step: element_id(&[u64::from_le_bytes(*b"navel@01")]),
            rows: (0..).take(mesh.positions.len()).map(|i| vec![(i, 1.0)]).collect(),
            ..Stencil::default()
        },
        faces: Vec::new(),
        heights: Vec::new(),
    };
    let mut rays = BTreeMap::new();
    for (parent, faces) in (0..).step_by(2).zip(mesh.indices.as_chunks::<2>().0) {
        let [a, b, c] = faces[0];
        let mut quad = [a, b, c, faces[1][2]];
        let Some(k) = quad.iter().position(|&x| x == center) else {
            inset.quad(quad, parent);
            continue;
        };
        quad.rotate_left(k);
        let [_, a, b, c] = quad;
        for (outer, scale) in [(a, 1.0), (b, std::f32::consts::FRAC_1_SQRT_2), (c, 1.0)] {
            rays.entry(outer)
                .or_insert_with(|| inset.spoke(mesh, [center, outer], scale, rings, skin));
        }
        let (a, b, c) = (&rays[&a], &rays[&b], &rays[&c]);
        for i in 0..rings.len() {
            inset.quad([a[i + 1], a[i], b[i], b[i + 1]], parent);
            inset.quad([b[i + 1], b[i], c[i], c[i + 1]], parent);
        }
        let last = rings.len();
        inset.quad([center, a[last], b[last], c[last]], parent);
    }
    inset.stencil.polygon_sizes = Some(vec![4; inset.faces.len() / 2].into());
    inset.stencil.indices = inset.faces.into();
    let resampled = resample(mesh, &inset.stencil).map_err(input)?;
    if !resampled.dropped.is_empty() {
        return Err(input(format!(
            "Cannot carry {:?} across the navel inset",
            resampled.dropped
        )));
    }
    let mut out = resampled.mesh;
    let xyz = std::sync::Arc::make_mut(&mut out.positions);
    xyz[center as usize][2] -= skin.controls["abdomen.navel_depth"] / MM_PER_M;
    for (point, offset) in xyz[mesh.positions.len()..].iter_mut().zip(inset.heights) {
        point[2] += offset;
    }
    Ok(out)
}
