//! Samples of the guide curves: frames, dimensions, morphs and regions at vertices and at any `u`.

use glam::{DQuat, DVec3};
use kata_lib::curve::rmf::RmfFrame;
use kata_lib::curve::{CurveGraph, to_f32};

use crate::section::ProfileVertex;
use crate::sheet::ring::Carry;
use crate::sweep::SweepContext;

const MIN_LEN: f64 = 1e-9;

/// One guide evaluated at a normalized arc parameter, with its twisted frame and half dimensions.
pub struct SampledStation {
    /// The curve parameter there.
    pub u: f64,
    pub pos: DVec3,
    pub t: DVec3,
    pub r: DVec3,
    pub s: DVec3,
    pub hw: f64,
    pub hth: f64,
    pub morphs: Vec<[f32; 3]>,
    pub root_uv: [f32; 2],
}

impl SampledStation {
    /// `N`: position of one vertex of the guide's own section.
    pub fn section_point(&self, vertex: ProfileVertex) -> DVec3 {
        self.pos + self.s * (vertex.x * self.hw) + self.r * (vertex.height(self.u) * self.hth)
    }

    pub fn carry(&self) -> Carry {
        Carry {
            morphs: self.morphs.clone(),
            root_uv: self.root_uv,
        }
    }
}

pub fn rotated_frame(frame: RmfFrame, twist_deg: f32) -> (DVec3, DVec3, DVec3) {
    let angle = f64::from(twist_deg).to_radians();
    if angle.abs() <= 1e-12 {
        return (frame.tangent, frame.normal, frame.binormal);
    }
    let (sin_half, cos_half) = pxfm::f_sincos(0.5 * angle);
    let axis = frame.tangent * sin_half;
    let q = DQuat::from_xyzw(axis.x, axis.y, axis.z, cos_half);
    let r = (q * frame.normal).normalize();
    let s = r.cross(frame.tangent).normalize();
    (frame.tangent, r, s)
}

fn half_dims(ctx: &SweepContext<'_>, width: f64, thickness: f64, u: f64) -> (f64, f64) {
    let hw = (0.5 * width).max(1e-4);
    let raw_hth = 0.5 * thickness;
    // Root thickness floor tapers linearly from full floor at root (u = 0) to 0 at tip (u = 1) so roots keep
    // solid volume while tips taper cleanly without a blunt thickness shelf.
    let root_floor = hw * ctx.spec.root_thickness_floor * (1.0 - u.clamp(0.0, 1.0));
    let hth = if ctx.section.closed {
        raw_hth.max(root_floor).max(1e-4)
    } else {
        raw_hth.max(0.0)
    };
    (hw, hth)
}

/// Half width and half thickness at guide vertex `v`.
pub fn station_dims(ctx: &SweepContext<'_>, v: usize) -> (f64, f64) {
    half_dims(
        ctx,
        f64::from(ctx.graph.widths[v]),
        f64::from(ctx.graph.thicknesses[v]),
        ctx.u_norm[v],
    )
}

/// Evaluates segment `seg_idx` at the normalized arc parameter `u`.
pub fn sample_segment(ctx: &SweepContext<'_>, seg_idx: usize, u: f64) -> SampledStation {
    let graph = ctx.graph;
    let seg = &ctx.segments[seg_idx];
    let frames = &ctx.seg_frames[seg_idx];
    let last = seg.vertices.len() - 1;
    let mut lo = 0_usize;
    for i in 0..last {
        if ctx.u_norm[seg.vertices[i + 1]] >= u || i + 1 == last {
            lo = i;
            break;
        }
    }
    let hi = (lo + 1).min(last);
    let va = seg.vertices[lo];
    let vb = seg.vertices[hi];
    let ua = ctx.u_norm[va];
    let ub = ctx.u_norm[vb];
    let alpha = if (ub - ua).abs() > MIN_LEN {
        ((u - ua) / (ub - ua)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mix = |column: &[f32]| f64::from(column[vb] - column[va]).mul_add(alpha, f64::from(column[va]));

    let fa = frames[lo];
    let fb = frames[hi];
    let tangent = fa.tangent.lerp(fb.tangent, alpha).try_normalize().unwrap_or(fa.tangent);
    let r_raw = fa.normal.lerp(fb.normal, alpha);
    let r_proj = r_raw - tangent * r_raw.dot(tangent);
    let normal = r_proj.try_normalize().unwrap_or(fa.normal);
    let binormal = normal.cross(tangent).try_normalize().unwrap_or(fa.binormal);
    let frame = RmfFrame {
        tangent,
        normal,
        binormal,
    };
    let (t, r, s) = rotated_frame(frame, to_f32(mix(&graph.twists)));
    let (hw, hth) = half_dims(ctx, mix(&graph.widths), mix(&graph.thicknesses), u);

    SampledStation {
        u,
        pos: graph.positions[va].lerp(graph.positions[vb], alpha),
        t,
        r,
        s,
        hw,
        hth,
        morphs: morph_lerp(graph, va, vb, alpha),
        root_uv: root_uv_lerp(ctx.root_uvs.as_deref(), va, vb, alpha),
    }
}

pub fn morph_at_vertex(graph: &CurveGraph, v: usize) -> Vec<[f32; 3]> {
    graph.morphs.iter().map(|(_, m)| m.positions[v]).collect()
}

pub fn morph_lerp(graph: &CurveGraph, va: usize, vb: usize, alpha: f64) -> Vec<[f32; 3]> {
    let t = to_f32(alpha);
    graph
        .morphs
        .iter()
        .map(|(_, m)| {
            let a = m.positions[va];
            let b = m.positions[vb];
            [
                (b[0] - a[0]).mul_add(t, a[0]),
                (b[1] - a[1]).mul_add(t, a[1]),
                (b[2] - a[2]).mul_add(t, a[2]),
            ]
        })
        .collect()
}

pub fn root_uv_lerp(root_uvs: Option<&[[f32; 2]]>, va: usize, vb: usize, alpha: f64) -> [f32; 2] {
    let Some(uvs) = root_uvs else {
        return [0.0, 0.0];
    };
    let a = uvs[va];
    let b = uvs[vb];
    let t = to_f32(alpha);
    [(b[0] - a[0]).mul_add(t, a[0]), (b[1] - a[1]).mul_add(t, a[1])]
}

pub fn avg_morphs(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<[f32; 3]> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            [
                f32::midpoint(x[0], y[0]),
                f32::midpoint(x[1], y[1]),
                f32::midpoint(x[2], y[2]),
            ]
        })
        .collect()
}

/// Mean of two `curve_root_uv` values.
pub const fn avg_root_uv(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [f32::midpoint(a[0], b[0]), f32::midpoint(a[1], b[1])]
}

/// Region columns that hold guide edge `edge_idx`.
pub fn edge_regions(ctx: &SweepContext<'_>, edge_idx: usize) -> Vec<usize> {
    let mut active = Vec::new();
    for (name, mask) in &ctx.graph.edge_regions {
        if mask[edge_idx]
            && let Some(&idx) = ctx.region_idx.get(name)
        {
            active.push(idx);
        }
    }
    active
}

/// The guide edge of segment `seg_idx` that covers `u_mid`.
pub fn segment_edge_at_u(ctx: &SweepContext<'_>, seg_idx: usize, u_mid: f64) -> usize {
    let seg = &ctx.segments[seg_idx];
    for (k, &ei) in seg.edge_indices.iter().enumerate() {
        let ub = ctx.u_norm[seg.vertices[k + 1]];
        if u_mid <= ub + 1e-9 || k + 1 == seg.edge_indices.len() {
            return ei;
        }
    }
    seg.edge_indices[0]
}
