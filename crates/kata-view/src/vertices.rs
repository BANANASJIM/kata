//! Evaluated shading data. A weld is local to one part and never changes mesh topology.
use std::collections::HashMap;

use glam::Vec3;
use kata_model::{Column, HAIR_FLOW, HAIR_HIGHLIGHT, Mesh};

use crate::scene::Shown;

#[must_use]
pub fn smooth_normals(points: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    let key = |p: [f32; 3]| p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
    let mut sums = HashMap::new();
    for face in faces {
        let p = face.map(|i| Vec3::from(points[i as usize]));
        let Some(n) = (p[1] - p[0]).cross(p[2] - p[0]).try_normalize() else {
            continue;
        };
        for i in 0..3 {
            let a = p[(i + 1) % 3] - p[i];
            let b = p[(i + 2) % 3] - p[i];
            *sums.entry(key(p[i].to_array())).or_insert(Vec3::ZERO) += n * a.cross(b).length().atan2(a.dot(b));
        }
    }
    points
        .iter()
        .map(|&p| {
            sums.get(&key(p))
                .copied()
                .unwrap_or_default()
                .normalize_or_zero()
                .to_array()
        })
        .collect()
}

fn attr<const N: usize>(mesh: &Mesh, name: &str, i: usize) -> Option<[f32; N]> {
    let a = mesh.attributes.get(name).filter(|a| a.width == N)?;
    a.as_floats()?.get(i * N..i * N + N)?.try_into().ok()
}

pub type Vertex = [f32; 23];

pub fn append(out: &mut Vec<Vertex>, part: &Shown, hull: bool, structured: bool) {
    let mesh = part.mesh;
    let [
        shading_normal,
        outline_normal,
        outline_width,
        outline_z,
        hair_flow,
        hair_highlight,
        uv1,
    ] = if structured {
        [
            "shading_normal",
            "outline_normal",
            "outline_width",
            "outline_z",
            "hair_flow",
            "hair_highlight",
            "uv1",
        ]
    } else {
        [
            kata_model::SHADING_NORMAL,
            kata_model::OUTLINE_NORMAL,
            kata_model::OUTLINE_WIDTH,
            kata_model::OUTLINE_Z,
            HAIR_FLOW,
            HAIR_HIGHLIGHT,
            "TEXCOORD_1",
        ]
    };
    let smooth =
        (hull && !mesh.attributes.contains_key(outline_normal)).then(|| smooth_normals(part.points, &mesh.indices));
    for (i, (&p, &n)) in part.points.iter().zip(part.normals.iter()).enumerate() {
        let [x, y, z] = p;
        let [nx, ny, nz] = n;
        let [u0, v0] = mesh.uvs.as_ref().map_or([0.; 2], |uv| uv[i]);
        let [ax, ay, az] = attr(mesh, shading_normal, i).unwrap_or(n);
        let [dx, dy, dz] = attr(mesh, outline_normal, i).unwrap_or_else(|| smooth.as_ref().map_or(n, |s| s[i]));
        let [width] = attr(mesh, outline_width, i).unwrap_or([1.]);
        let [bias] = attr(mesh, outline_z, i).unwrap_or_default();
        let [fu, fv] = attr(mesh, hair_flow, i).unwrap_or_default();
        let [hx, hy, hz] = attr(mesh, hair_highlight, i).unwrap_or_default();
        let [u1, v1] = attr(mesh, uv1, i).unwrap_or([u0, v0]);
        out.push([
            x, y, z, nx, ny, nz, u0, v0, ax, ay, az, dx, dy, dz, width, bias, fu, fv, hx, hy, hz, u1, v1,
        ]);
    }
}
