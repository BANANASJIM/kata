//! Evaluated shading data. A weld is local to one part and never changes mesh topology.
use kata_model::{Mesh, smooth_normals};

use crate::scene::Shown;

fn attr<const N: usize>(mesh: &Mesh, name: &str, i: usize) -> Option<[f32; N]> {
    let a = mesh.attributes.get(name).filter(|a| a.width == N)?;
    a.as_floats()?.get(i * N..i * N + N)?.try_into().ok()
}

fn tangent_attr(mesh: &Mesh, i: usize) -> [f32; 4] {
    if let Some(t) = attr::<4>(mesh, "tangent", i) {
        return t;
    }
    if let Some([x, y, z]) = attr::<3>(mesh, "tangent", i) {
        return [x, y, z, 1.0];
    }
    [0.0; 4]
}

fn color_attr(mesh: &Mesh, i: usize) -> [f32; 4] {
    if let Some(c) = attr::<4>(mesh, "color", i) {
        return c;
    }
    if let Some([r, g, b]) = attr::<3>(mesh, "color", i) {
        return [r, g, b, 1.0];
    }
    [1.0; 4]
}

pub type Vertex = [f32; 28];

pub fn append(out: &mut Vec<Vertex>, part: &Shown, extrude: bool) {
    let mesh = part.mesh;
    let smooth = (extrude && !mesh.attributes.contains_key("outline_normal"))
        .then(|| smooth_normals(part.points, &mesh.indices));
    for (i, (&p, &n)) in part.points.iter().zip(part.normals.iter()).enumerate() {
        let [x, y, z] = p;
        let [nx, ny, nz] = n;
        let [u0, v0] = mesh.uvs.as_ref().map_or([0.; 2], |uv| uv[i]);
        let [ax, ay, az] = attr(mesh, "shading_normal", i).unwrap_or(n);
        let [dx, dy, dz] = attr(mesh, "outline_normal", i).unwrap_or_else(|| smooth.as_ref().map_or(n, |s| s[i]));
        let [width] = attr(mesh, "outline_width", i).unwrap_or([1.]);
        let [bias] = attr(mesh, "outline_z", i).unwrap_or_default();
        let [fu, fv] = attr(mesh, "flow", i).unwrap_or_default();
        let [tx, ty, tz, tw] = tangent_attr(mesh, i);
        let [u1, v1] = attr(mesh, "uv1", i).unwrap_or([u0, v0]);
        let [cr, cg, cb, ca] = color_attr(mesh, i);
        out.push([
            x, y, z, nx, ny, nz, u0, v0, ax, ay, az, dx, dy, dz, width, bias, fu, fv, tx, ty, tz, tw, u1, v1, cr, cg,
            cb, ca,
        ]);
    }
}
