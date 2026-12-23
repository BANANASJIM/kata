//! Evaluated shading data. A weld is local to one part and never changes mesh topology.
use glam::Vec3;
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

fn pack_vertex(
    mesh: &Mesh,
    pos: [f32; 3],
    norm: [f32; 3],
    idx: usize,
    smooth: Option<&[[f32; 3]]>,
    color_override: Option<[f32; 4]>,
) -> Vertex {
    let [x, y, z] = pos;
    let [nx, ny, nz] = norm;
    let [u0, v0] = mesh.uvs.as_ref().map_or([0.; 2], |uv| uv[idx]);
    let [ax, ay, az] = attr(mesh, "shading_normal", idx).unwrap_or(norm);
    let [dx, dy, dz] = attr(mesh, "outline_normal", idx).unwrap_or_else(|| smooth.map_or(norm, |s| s[idx]));
    let [width] = attr(mesh, "outline_width", idx).unwrap_or([1.]);
    let [bias] = attr(mesh, "outline_z", idx).unwrap_or_default();
    let [fu, fv] = attr(mesh, "flow", idx).unwrap_or_default();
    let [tx, ty, tz, tw] = tangent_attr(mesh, idx);
    let [u1, v1] = attr(mesh, "uv1", idx).unwrap_or([u0, v0]);
    let base_color = color_attr(mesh, idx);
    let [cr, cg, cb, ca] =
        color_override.map_or(base_color, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_color[3]]);
    [
        x, y, z, nx, ny, nz, u0, v0, ax, ay, az, dx, dy, dz, width, bias, fu, fv, tx, ty, tz, tw, u1, v1, cr, cg, cb,
        ca,
    ]
}

pub fn append(out: &mut Vec<Vertex>, part: &Shown, extrude: bool) {
    let mesh = part.mesh;
    let smooth = (extrude && !mesh.attributes.contains_key("outline_normal"))
        .then(|| smooth_normals(part.points, &mesh.indices));
    for (i, (&p, &n)) in part.points.iter().zip(part.normals.iter()).enumerate() {
        out.push(pack_vertex(mesh, p, n, i, smooth.as_deref(), None));
    }
}

/// Emit unshared triangle vertices with per-triangle diagnostic colors while preserving original vertex normals.
pub fn append_colored_triangles(out: &mut Vec<Vertex>, indices: &mut Vec<u32>, part: &Shown, extrude: bool) {
    let mesh = part.mesh;
    let smooth = (extrude && !mesh.attributes.contains_key("outline_normal"))
        .then(|| smooth_normals(part.points, &mesh.indices));
    let mut local = 0u32;
    let mut emit = |tri_idx: usize| {
        let color = part.triangle_colors[tri_idx];
        for v in mesh.indices[tri_idx] {
            let idx = v as usize;
            out.push(pack_vertex(
                mesh,
                part.points[idx],
                part.normals[idx],
                idx,
                smooth.as_deref(),
                Some(color),
            ));
            indices.push(local);
            local += 1;
        }
    };
    if part.triangles.is_empty() {
        for tri_idx in 0..mesh.indices.len() {
            emit(tri_idx);
        }
    } else {
        for &tri_idx in &part.triangles {
            emit(tri_idx);
        }
    }
}

/// Unit direction along a directed curve edge, falling back to +Y for degenerate zero-length edges.
#[must_use]
pub fn edge_direction(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    (Vec3::from(b) - Vec3::from(a))
        .try_normalize()
        .unwrap_or(Vec3::Y)
        .to_array()
}

/// Per-point smooth tangent for degree-(1,1) interior polyline joints so adjacent ribbon quads meet without gaps.
#[must_use]
pub fn ribbon_tangents(positions: &[[f32; 3]], edges: &[[u32; 2]]) -> Vec<Option<[f32; 3]>> {
    let n = positions.len();
    let mut in_count = vec![0u32; n];
    let mut out_count = vec![0u32; n];
    let mut in_dir = vec![Vec3::ZERO; n];
    let mut out_dir = vec![Vec3::ZERO; n];
    for &[u, v] in edges {
        let dir = Vec3::from(edge_direction(positions[u as usize], positions[v as usize]));
        out_count[u as usize] += 1;
        out_dir[u as usize] = dir;
        in_count[v as usize] += 1;
        in_dir[v as usize] = dir;
    }
    (0..n)
        .map(|i| {
            if in_count[i] == 1 && out_count[i] == 1 && in_dir[i].dot(out_dir[i]) > 0.0 {
                (in_dir[i] + out_dir[i]).try_normalize().map(|v| v.to_array())
            } else {
                None
            }
        })
        .collect()
}

/// Per-point curve widths from `point["curve_width"]`, falling back to `default_width` when absent.
#[must_use]
pub fn curve_widths(mesh: &Mesh, default_width: f32) -> Vec<f32> {
    if let Some(values) = mesh
        .attributes
        .get("curve_width")
        .filter(|a| a.width == 1)
        .and_then(|a| a.as_floats())
        .filter(|vals| vals.len() == mesh.positions.len())
    {
        return values.to_vec();
    }
    vec![default_width; mesh.positions.len()]
}

/// Emit GPU-expanded camera-facing ribbon quad vertices and indices for a faceless edge-curve part.
pub fn append_ribbon(out: &mut Vec<Vertex>, indices: &mut Vec<u32>, part: &Shown, default_width: f32) {
    let mesh = part.mesh;
    let smooth_t = ribbon_tangents(part.points, part.edges);
    let widths = curve_widths(mesh, default_width);
    for (edge_idx, &[u_raw, v_raw]) in part.edges.iter().enumerate() {
        let (u, v) = (u_raw as usize, v_raw as usize);
        let dir = edge_direction(part.points[u], part.points[v]);
        let t_u = smooth_t[u].unwrap_or(dir);
        let t_v = smooth_t[v].unwrap_or(dir);
        let hw_u = 0.5 * widths[u];
        let hw_v = 0.5 * widths[v];
        let art_u = attr::<3>(mesh, "curve_normal", u).unwrap_or([0.0; 3]);
        let art_v = attr::<3>(mesh, "curve_normal", v).unwrap_or([0.0; 3]);
        let v_u = attr::<1>(mesh, "curve_u", u).map_or(0.0, |[x]| x);
        let v_v = attr::<1>(mesh, "curve_u", v).map_or(1.0, |[x]| x);
        let edge_color = part.edge_colors.get(edge_idx).copied();
        let base_u = color_attr(mesh, u);
        let base_v = color_attr(mesh, v);
        let col_u = edge_color.map_or(base_u, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_u[3]]);
        let col_v = edge_color.map_or(base_v, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_v[3]]);
        let p_u = part.points[u];
        let p_v = part.points[v];
        let make = |p: [f32; 3], t: [f32; 3], uv: [f32; 2], art: [f32; 3], signed_hw: f32, c: [f32; 4]| -> Vertex {
            [
                p[0], p[1], p[2], t[0], t[1], t[2], uv[0], uv[1], art[0], art[1], art[2], 0.0, 0.0, 0.0, signed_hw,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, uv[0], uv[1], c[0], c[1], c[2], c[3],
            ]
        };
        let base = u32::try_from(edge_idx * 4).expect("ribbon vertices fit");
        out.push(make(p_u, t_u, [0.0, v_u], art_u, -hw_u, col_u));
        out.push(make(p_u, t_u, [1.0, v_u], art_u, hw_u, col_u));
        out.push(make(p_v, t_v, [1.0, v_v], art_v, hw_v, col_v));
        out.push(make(p_v, t_v, [0.0, v_v], art_v, -hw_v, col_v));
        indices.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
    }
}
