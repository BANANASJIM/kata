//! Evaluated shading data. A weld is local to one part and never changes mesh topology.
use glam::Vec3;
use kata_model::{Attribute, Column, Level, Mesh, smooth_normals};

use crate::scene::{Checker, Shown};

fn row<const N: usize>(column: Option<&Attribute>, i: usize) -> Option<[f32; N]> {
    let column = column.filter(|a| a.width == N)?;
    column.as_floats()?.get(i * N..i * N + N)?.try_into().ok()
}

fn opaque(column: Option<&Attribute>, i: usize) -> Option<[f32; 4]> {
    row::<4>(column, i).or_else(|| row(column, i).map(|[x, y, z]| [x, y, z, 1.0]))
}

pub type Vertex = [f32; 29];

/// The per-vertex columns that shading reads.
struct Columns<'a> {
    uvs: Option<&'a [[f32; 2]]>,
    uv1: Option<&'a Attribute>,
    /// Normals that stand in for the mesh's own when shading.
    given: Option<&'a Column<[f32; 3]>>,
    shading_normal: Option<&'a Attribute>,
    outline_normal: Option<&'a Attribute>,
    outline_width: Option<&'a Attribute>,
    outline_z: Option<&'a Attribute>,
    flow: Option<&'a Attribute>,
    tangent: Option<&'a Attribute>,
    color: Option<&'a Attribute>,
    ao: Option<&'a Attribute>,
    checker: Option<Checker<'a>>,
    /// Hull directions of a mesh without `outline_normal`.
    smooth: Option<Column<[f32; 3]>>,
}

impl<'a> Columns<'a> {
    fn new(part: &Shown<'a>, given: Option<&'a Column<[f32; 3]>>, extrude: bool) -> Self {
        let mesh = part.mesh;
        let outline_normal = mesh.vertex_column("outline_normal");
        Self {
            uvs: mesh.uvs.as_deref(),
            uv1: mesh.vertex_column("uv1"),
            given,
            shading_normal: mesh.vertex_column("shading_normal"),
            outline_normal,
            outline_width: mesh.vertex_column("outline_width"),
            outline_z: mesh.vertex_column("outline_z"),
            flow: mesh.vertex_column("flow"),
            tangent: mesh.vertex_column("tangent"),
            color: mesh.vertex_column("color"),
            ao: mesh.vertex_column("ao"),
            checker: part.checker,
            smooth: (extrude && outline_normal.is_none()).then(|| smooth_normals(part.points, &mesh.indices)),
        }
    }

    fn vertex(&self, pos: [f32; 3], norm: [f32; 3], idx: usize, color_override: Option<[f32; 4]>) -> Vertex {
        let [x, y, z] = pos;
        let [nx, ny, nz] = norm;
        let [u0, v0] = self.uvs.map_or([0.; 2], |uv| uv[idx]);
        let [ax, ay, az] = self
            .given
            .map_or_else(|| row(self.shading_normal, idx).unwrap_or(norm), |given| given[idx]);
        let [dx, dy, dz] =
            row(self.outline_normal, idx).unwrap_or_else(|| self.smooth.as_ref().map_or(norm, |s| s[idx]));
        let [width] = row(self.outline_width, idx).unwrap_or([1.]);
        let [bias] = row(self.outline_z, idx).unwrap_or_default();
        let [fu, fv] = row(self.flow, idx).unwrap_or_default();
        let [tx, ty, tz, tw] = opaque(self.tangent, idx).unwrap_or_default();
        let [u1, v1] = row(self.uv1, idx).unwrap_or([u0, v0]);
        let base_color = opaque(self.color, idx).unwrap_or([1.0; 4]);
        let rgba = color_override.map_or(base_color, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_color[3]]);
        let [cr, cg, cb, ca] = self.checker.map_or(rgba, |checker| checker.color(idx, rgba[3]));
        let ao = row(self.ao, idx).map_or(1.0, |[v]| if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 });
        [
            x, y, z, nx, ny, nz, u0, v0, ax, ay, az, dx, dy, dz, width, bias, fu, fv, tx, ty, tz, tw, u1, v1, cr, cg,
            cb, ca, ao,
        ]
    }
}

pub fn append(out: &mut Vec<Vertex>, part: &Shown, normals: Option<&Column<[f32; 3]>>, extrude: bool) {
    let columns = Columns::new(part, normals, extrude);
    for (i, (&p, &n)) in part.points.iter().zip(part.normals.iter()).enumerate() {
        out.push(columns.vertex(p, n, i, None));
    }
}

/// Emit unshared triangle vertices with per-triangle diagnostic colors while preserving original vertex normals.
pub fn append_colored_triangles(
    out: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    part: &Shown,
    normals: Option<&Column<[f32; 3]>>,
    extrude: bool,
) {
    let mesh = part.mesh;
    let columns = Columns::new(part, normals, extrude);
    let mut local = 0u32;
    let mut emit = |tri_idx: usize| {
        let color = part.triangle_colors[tri_idx];
        for v in mesh.indices[tri_idx] {
            let idx = v as usize;
            out.push(columns.vertex(part.points[idx], part.normals[idx], idx, Some(color)));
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
        .column(Level::Point, "curve_width")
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
    let [curve_normal, curve_u, color] = ["curve_normal", "curve_u", "color"].map(|name| mesh.vertex_column(name));
    for (edge_idx, &[u_raw, v_raw]) in part.edges.iter().enumerate() {
        let (u, v) = (u_raw as usize, v_raw as usize);
        let dir = edge_direction(part.points[u], part.points[v]);
        let t_u = smooth_t[u].unwrap_or(dir);
        let t_v = smooth_t[v].unwrap_or(dir);
        let hw_u = 0.5 * widths[u];
        let hw_v = 0.5 * widths[v];
        let art_u = row(curve_normal, u).unwrap_or([0.0; 3]);
        let art_v = row(curve_normal, v).unwrap_or([0.0; 3]);
        let v_u = row(curve_u, u).map_or(0.0, |[x]| x);
        let v_v = row(curve_u, v).map_or(1.0, |[x]| x);
        let edge_color = part.edge_colors.get(edge_idx).copied();
        let base_u = opaque(color, u).unwrap_or([1.0; 4]);
        let base_v = opaque(color, v).unwrap_or([1.0; 4]);
        let col_u = edge_color.map_or(base_u, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_u[3]]);
        let col_v = edge_color.map_or(base_v, |rgba| [rgba[0], rgba[1], rgba[2], rgba[3] * base_v[3]]);
        let p_u = part.points[u];
        let p_v = part.points[v];
        let make = |p: [f32; 3], t: [f32; 3], uv: [f32; 2], art: [f32; 3], signed_hw: f32, c: [f32; 4]| -> Vertex {
            let c = part.checker.map_or(c, |_| [0., 0., 0., c[3]]);
            [
                p[0], p[1], p[2], t[0], t[1], t[2], uv[0], uv[1], art[0], art[1], art[2], 0.0, 0.0, 0.0, signed_hw,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, uv[0], uv[1], c[0], c[1], c[2], c[3], 1.0,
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
