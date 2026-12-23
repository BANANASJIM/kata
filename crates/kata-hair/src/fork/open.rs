//! Split of an open ribbon.

use kata_lib::curve::to_f32;

use super::{ChildSplitInfo, ForkSite, resolve_saddle_uv_u, tighten_saddle_alpha};
use crate::builder::{CardBuilder, PolyCorner, map_v0};
use crate::report::Zone;
use crate::section::SectionProfile;

/// Clean manifold open-ribbon K-way V-split for `flat` (`m == 2`) and general open (`m >= 3`) cross-sections.
/// Returns the saddle points.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit(
    sec: &SectionProfile,
    builder: &mut CardBuilder,
    site: &ForkSite<'_>,
    children: &[ChildSplitInfo],
) -> Vec<u64> {
    let (t_p, s_p, p_hw) = (site.t, site.s, site.half_width);
    let (junc_pos, junc_u, parent_v) = (site.junc_pos, site.junc_u, site.parent_v);
    let (parent_ring, parent_state, regions) = (site.parent_ring, site.parent, site.regions);
    let m = sec.vertices.len();
    let k_count = children.len();
    let du0 = parent_state.u0_range[1] - parent_state.u0_range[0];
    let du1 = parent_state.uv1_outer_u[1] - parent_state.uv1_outer_u[0];
    let v0_range = parent_state.v0_range;
    let v1_range = parent_state.uv1_v_range;
    let sg = parent_state.strip_groups[0];
    let si = parent_state.strand_index;
    let v0_p = map_v0(v0_range, parent_v);
    let v1_p = map_v0(v1_range, parent_v);

    let child_corner = |child: &ChildSplitInfo, j: usize| -> PolyCorner {
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1 = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let cv0 = map_v0(v0_range, child.ring.v);
        let cv1 = map_v0(v1_range, child.ring.v);
        let us = sec.vertices[j].u_s;
        PolyCorner {
            point_id: child.ring.points[j],
            smooth_group: sg,
            uv0: [to_f32(c_du0.mul_add(us, child.u0_range[0])), cv0],
            uv1: [to_f32(c_du1.mul_add(us, child.uv1_outer_u[0])), cv1],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        }
    };

    let mut crotches: Vec<PolyCorner> = Vec::with_capacity(k_count - 1);
    for child in &children[..(k_count - 1)] {
        let uf = child.frac_end;
        let s_id = builder.alloc_point(
            junc_pos + s_p * (2.0_f64.mul_add(uf, -1.0) * p_hw),
            junc_u,
            &site.junc_morphs,
        );
        crotches.push(PolyCorner {
            point_id: s_id,
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(uf, parent_state.u0_range[0])), 0.0],
            uv1: [to_f32(du1.mul_add(uf, parent_state.uv1_outer_u[0])), 0.0],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        });
    }

    let mut top_chain: Vec<(PolyCorner, bool)> = Vec::with_capacity(k_count * (m - 1) + 1);
    if m == 2 {
        top_chain.push((child_corner(&children[0], 0), false));
        for &c in &crotches {
            top_chain.push((c, true));
        }
        top_chain.push((child_corner(&children[k_count - 1], 1), false));
    } else {
        for (ci, child) in children.iter().enumerate() {
            let start_j = usize::from(ci > 0);
            let end_j = if ci + 1 == k_count { m } else { m - 1 };
            for j in start_j..end_j {
                top_chain.push((child_corner(child, j), false));
            }
            if ci + 1 < k_count {
                top_chain.push((crotches[ci], true));
            }
        }
    }
    debug_assert_eq!(top_chain.len(), k_count * (m - 1) + 1);

    let mut alpha_limit = 1.0_f64;
    for j in 0..(m - 1) {
        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j + 1].u_s;
        let u0_pa = du0.mul_add(us0, parent_state.u0_range[0]);
        let u0_pb = du0.mul_add(us1, parent_state.u0_range[0]);
        let u1_pa = du1.mul_add(us0, parent_state.uv1_outer_u[0]);
        let u1_pb = du1.mul_add(us1, parent_state.uv1_outer_u[0]);
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            let (ca, sa) = top_chain[base + step];
            let (cb, sb) = top_chain[base + step + 1];
            tighten_saddle_alpha(
                &mut alpha_limit,
                u0_pa,
                f64::from(ca.uv0[0]),
                sa,
                f64::from(cb.uv0[0]),
                sb,
            );
            tighten_saddle_alpha(
                &mut alpha_limit,
                u1_pa,
                f64::from(ca.uv1[0]),
                sa,
                f64::from(cb.uv1[0]),
                sb,
            );
        }
        for step in mid..k_count {
            let (ca, sa) = top_chain[base + step];
            let (cb, sb) = top_chain[base + step + 1];
            tighten_saddle_alpha(
                &mut alpha_limit,
                u0_pb,
                f64::from(ca.uv0[0]),
                sa,
                f64::from(cb.uv0[0]),
                sb,
            );
            tighten_saddle_alpha(
                &mut alpha_limit,
                u1_pb,
                f64::from(ca.uv1[0]),
                sa,
                f64::from(cb.uv1[0]),
                sb,
            );
        }
    }
    let u_s_uv = resolve_saddle_uv_u(parent_v, junc_u, children[0].ring.v, alpha_limit);
    let v0_j = map_v0(v0_range, u_s_uv);
    let v1_j = map_v0(v1_range, u_s_uv);
    for c in &mut crotches {
        c.uv0[1] = v0_j;
        c.uv1[1] = v1_j;
    }
    for (c, is_s) in &mut top_chain {
        if *is_s {
            c.uv0[1] = v0_j;
            c.uv1[1] = v1_j;
        }
    }

    builder.set_zone(Zone::Release, Some(site.fork));
    builder.set_column(m - 1);
    for ci in 0..(k_count - 1) {
        let s_c = crotches[ci];
        let left = &children[ci];
        let right = &children[ci + 1];
        let l_du0 = left.u0_range[1] - left.u0_range[0];
        let r_du0 = right.u0_range[1] - right.u0_range[0];
        let crotch_hw0 = (du0 * 0.04).min(0.4 * l_du0).min(0.4 * r_du0);
        let u0_mid = f64::from(s_c.uv0[0]);
        let mut lc = child_corner(left, m - 1);
        let mut rc = child_corner(right, 0);
        lc.uv0[0] = to_f32((u0_mid - crotch_hw0).max(parent_state.u0_range[0]));
        rc.uv0[0] = to_f32((u0_mid + crotch_hw0).min(parent_state.u0_range[1]));
        builder.push_tri([s_c, lc, rc], regions, true, si);
        if m >= 3 {
            builder.push_tri(
                [s_c, child_corner(left, m - 2), child_corner(left, m - 1)],
                regions,
                true,
                si,
            );
            builder.push_tri([s_c, child_corner(right, 0), child_corner(right, 1)], regions, true, si);
        }
    }
    if m == 2 {
        builder.push_tri(
            [
                crotches[0],
                child_corner(&children[0], 0),
                child_corner(&children[0], 1),
            ],
            regions,
            true,
            si,
        );
        for ci in 1..(k_count - 1) {
            let s_l = crotches[ci - 1];
            let s_r = crotches[ci];
            let c0 = child_corner(&children[ci], 0);
            let c1 = child_corner(&children[ci], 1);
            builder.push_tri([s_l, c0, c1], regions, true, si);
            builder.push_tri([s_l, c1, s_r], regions, true, si);
        }
        builder.push_tri(
            [
                crotches[k_count - 2],
                child_corner(&children[k_count - 1], 0),
                child_corner(&children[k_count - 1], 1),
            ],
            regions,
            true,
            si,
        );
    }

    builder.set_zone(Zone::ForkStitch, Some(site.fork));
    for j in 0..(m - 1) {
        builder.set_column(j);
        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j + 1].u_s;
        let pa = PolyCorner {
            point_id: parent_ring[j],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us0, parent_state.u0_range[0])), v0_p],
            uv1: [to_f32(du1.mul_add(us0, parent_state.uv1_outer_u[0])), v1_p],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };
        let pb = PolyCorner {
            point_id: parent_ring[j + 1],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us1, parent_state.u0_range[0])), v0_p],
            uv1: [to_f32(du1.mul_add(us1, parent_state.uv1_outer_u[0])), v1_p],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            builder.push_tri(
                [pa, top_chain[base + step].0, top_chain[base + step + 1].0],
                regions,
                true,
                si,
            );
        }
        builder.push_tri([pa, top_chain[base + mid].0, pb], regions, true, si);
        for step in mid..k_count {
            builder.push_tri(
                [pb, top_chain[base + step].0, top_chain[base + step + 1].0],
                regions,
                true,
                si,
            );
        }
    }
    crotches.iter().map(|corner| corner.point_id).collect()
}
