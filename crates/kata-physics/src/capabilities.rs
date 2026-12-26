//! Solver capability flags and neutral problem capability derivation.
use crate::{AttachmentGroup, AttachmentKind, Body, Kind, Problem};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Solver-neutral feature capability flags used to route a [`Problem`] to compatible backends.
#[allow(clippy::struct_excessive_bools)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    /// Single body combining multiple constitutive layers (e.g. tets + membrane + segments).
    pub composite_body: bool,
    /// Per-tet active prestrain (`Body.shape` deviating from the rest-pose inverse edge matrix).
    pub active_prestrain: bool,
    /// Explicit per-triangle 2D rest metrics (`Body.tri_rest`).
    pub explicit_tri_rest: bool,
    /// Explicit dihedral hinges (`Body.hinges`, arbitrary rest angles / edge-over-height).
    pub explicit_rest_angle: bool,
    /// Per-point scaling of implicit shell hinges.
    pub spatial_bending: bool,
    /// Unilateral tension-only 1D segments or cross-links.
    pub tension_only: bool,
    /// Explicit body-pair contact enable matrix and per-pair friction (`pairs` / `pair_friction`).
    pub pair_contact_matrix: bool,
    /// Exact quasistatic equilibrium (e.g. massless deformable bodies under nonzero gravity).
    pub quasistatic: bool,
    /// Point-to-point, point-to-edge, or point-to-triangle attachments (`Problem.attachments`).
    pub attachments: bool,
    /// Signed normal distance with a moving surface anchor.
    pub surface_slide: bool,
    /// Soft-to-soft barycentric (`PointEdge`/`PointTriangle`) attachments with arbitrary rest/start gap, soft elastic
    /// compliance, self-attachment, or non-topological target simplices.
    pub arbitrary_barycentric_attachments: bool,
    /// Body-to-body springs or cables (`Problem.links`).
    pub cross_links: bool,
    /// 1D springs or cables on a body (`Body.segments`).
    pub segments: bool,
    /// Explicit external nodal force vectors (`Body.loads`).
    pub nodal_loads: bool,
    /// Soft/elastic pins, guide/proximal springs, or prescribed pin displacements (`target != start`).
    pub soft_pins: bool,
    /// Per-body contact face subsets (`Body.contact_triangles`).
    pub contact_subsets: bool,
    /// Selectively disable individual triangle pairs across two bodies.
    pub contact_pair_exclusions: bool,
    /// Selective disabling of triangle-point or edge-edge contact channels (`ContactParams`).
    pub contact_primitive_filter: bool,
}

impl Capabilities {
    /// Capabilities set with every feature enabled.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            composite_body: true,
            active_prestrain: true,
            explicit_tri_rest: true,
            explicit_rest_angle: true,
            spatial_bending: true,
            tension_only: true,
            pair_contact_matrix: true,
            quasistatic: true,
            attachments: true,
            surface_slide: true,
            arbitrary_barycentric_attachments: true,
            cross_links: true,
            segments: true,
            nodal_loads: true,
            soft_pins: true,
            contact_subsets: true,
            contact_pair_exclusions: true,
            contact_primitive_filter: true,
        }
    }

    /// Returns `true` when every capability requested in `required` is supported by `self`.
    #[must_use]
    pub const fn satisfies(&self, required: &Self) -> bool {
        (!required.composite_body || self.composite_body)
            && (!required.active_prestrain || self.active_prestrain)
            && (!required.explicit_tri_rest || self.explicit_tri_rest)
            && (!required.explicit_rest_angle || self.explicit_rest_angle)
            && (!required.spatial_bending || self.spatial_bending)
            && (!required.tension_only || self.tension_only)
            && (!required.pair_contact_matrix || self.pair_contact_matrix)
            && (!required.quasistatic || self.quasistatic)
            && (!required.surface_slide || self.surface_slide)
            && (!required.attachments || self.attachments)
            && (!required.arbitrary_barycentric_attachments || self.arbitrary_barycentric_attachments)
            && (!required.cross_links || self.cross_links)
            && (!required.segments || self.segments)
            && (!required.nodal_loads || self.nodal_loads)
            && (!required.soft_pins || self.soft_pins)
            && (!required.contact_subsets || self.contact_subsets)
            && (!required.contact_pair_exclusions || self.contact_pair_exclusions)
            && (!required.contact_primitive_filter || self.contact_primitive_filter)
    }

    /// Names every capability requested in `required` that `self` does not support.
    #[must_use]
    pub fn missing(&self, required: &Self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (name, req, have) in [
            ("composite_body", required.composite_body, self.composite_body),
            ("active_prestrain", required.active_prestrain, self.active_prestrain),
            ("explicit_tri_rest", required.explicit_tri_rest, self.explicit_tri_rest),
            (
                "explicit_rest_angle",
                required.explicit_rest_angle,
                self.explicit_rest_angle,
            ),
            ("spatial_bending", required.spatial_bending, self.spatial_bending),
            ("tension_only", required.tension_only, self.tension_only),
            (
                "pair_contact_matrix",
                required.pair_contact_matrix,
                self.pair_contact_matrix,
            ),
            ("quasistatic", required.quasistatic, self.quasistatic),
            ("surface_slide", required.surface_slide, self.surface_slide),
            ("attachments", required.attachments, self.attachments),
            (
                "arbitrary_barycentric_attachments",
                required.arbitrary_barycentric_attachments,
                self.arbitrary_barycentric_attachments,
            ),
            ("cross_links", required.cross_links, self.cross_links),
            ("segments", required.segments, self.segments),
            ("nodal_loads", required.nodal_loads, self.nodal_loads),
            ("soft_pins", required.soft_pins, self.soft_pins),
            ("contact_subsets", required.contact_subsets, self.contact_subsets),
            (
                "contact_pair_exclusions",
                required.contact_pair_exclusions,
                self.contact_pair_exclusions,
            ),
            (
                "contact_primitive_filter",
                required.contact_primitive_filter,
                self.contact_primitive_filter,
            ),
        ] {
            if req && !have {
                out.push(name);
            }
        }
        out
    }
}

fn points_differ(a: [f64; 3], b: [f64; 3]) -> bool {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()) > 1e-12
}

/// Checks whether any tet carries active prestrain (`edges(rest) * shape != I`).
fn has_active_prestrain(body: &Body) -> bool {
    const EPS: f64 = 1e-5;
    if body.shape.len() != body.tets.len() {
        return !body.shape.is_empty();
    }
    for (&tet, shape) in body.tets.iter().zip(&body.shape) {
        let [i0, i1, i2, i3] = tet.map(|idx| idx as usize);
        if i0 >= body.rest.len() || i1 >= body.rest.len() || i2 >= body.rest.len() || i3 >= body.rest.len() {
            return true;
        }
        let p0 = body.rest[i0];
        let e1 = [
            body.rest[i1][0] - p0[0],
            body.rest[i1][1] - p0[1],
            body.rest[i1][2] - p0[2],
        ];
        let e2 = [
            body.rest[i2][0] - p0[0],
            body.rest[i2][1] - p0[1],
            body.rest[i2][2] - p0[2],
        ];
        let e3 = [
            body.rest[i3][0] - p0[0],
            body.rest[i3][1] - p0[1],
            body.rest[i3][2] - p0[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                let prod = e3[r].mul_add(shape[6 + c], e2[r].mul_add(shape[3 + c], e1[r] * shape[c]));
                let expected = if r == c { 1.0 } else { 0.0 };
                if !prod.is_finite() || (prod - expected).abs() > EPS {
                    return true;
                }
            }
        }
    }
    false
}

fn body_needs_soft_pins(body: &Body) -> bool {
    if body.guide_n_m > 0.0 || body.proximal_n_m > 0.0 {
        return true;
    }
    if body.kind == Kind::Pinned && body.start.iter().zip(&body.target).any(|(&s, &t)| points_differ(s, t)) {
        return true;
    }
    body.pin_groups.iter().any(|group| {
        group.tolerance_m == 0.0
            || group.points.iter().enumerate().any(|(j, &p)| {
                let idx = p as usize;
                idx < body.start.len()
                    && idx < body.target.len()
                    && points_differ(
                        group.targets.get(j).copied().unwrap_or(body.target[idx]),
                        body.start[idx],
                    )
            })
    })
}

fn accumulate_body_capabilities(body: &Body, gravity_nonzero: bool, caps: &mut Capabilities) {
    let has_tets = !body.tets.is_empty();
    let has_membrane = body.membrane_moduli.iter().any(|&v| v > 0.0);
    let has_implicit_bending = body.hinges.is_empty() && body.bending_nm > 0.0;
    let has_shell = has_membrane || has_implicit_bending;
    let has_segments = !body.segments.is_empty();
    let has_hinges = !body.hinges.is_empty();

    let layers = u8::from(has_tets) + u8::from(has_shell) + u8::from(has_segments) + u8::from(has_hinges);
    caps.composite_body |=
        layers > 1 || (has_implicit_bending && !has_membrane) || (has_tets && body.surface_density > 0.0);
    caps.active_prestrain |= has_tets && has_active_prestrain(body);
    caps.explicit_tri_rest |= !body.tri_rest.is_empty();
    caps.explicit_rest_angle |= has_hinges;
    caps.spatial_bending |= has_implicit_bending && !body.bending_scale.is_empty();
    caps.segments |= has_segments;
    caps.tension_only |= body.segments.iter().any(|s| s.tension_only);
    caps.nodal_loads |= !body.loads.is_empty();
    caps.contact_subsets |= !body.contact_triangles.is_empty();
    caps.soft_pins |= body_needs_soft_pins(body);
    caps.quasistatic |= body.kind == Kind::Soft
        && gravity_nonzero
        && ((has_tets && body.volume_density == 0.0) || (has_shell && body.surface_density == 0.0));
}

fn body_edges(body: &Body) -> HashSet<[u32; 2]> {
    let mut edges = HashSet::new();
    let mut insert = |a: u32, b: u32| {
        edges.insert(if a <= b { [a, b] } else { [b, a] });
    };
    for &[a, b, c] in &body.triangles {
        insert(a, b);
        insert(b, c);
        insert(c, a);
    }
    for &[a, b, c, d] in &body.tets {
        insert(a, b);
        insert(a, c);
        insert(a, d);
        insert(b, c);
        insert(b, d);
        insert(c, d);
    }
    edges
}

fn body_triangles(body: &Body) -> HashSet<[u32; 3]> {
    let mut tris = HashSet::new();
    let mut insert = |mut tri: [u32; 3]| {
        tri.sort_unstable();
        tris.insert(tri);
    };
    for &tri in &body.triangles {
        insert(tri);
    }
    for &[a, b, c, d] in &body.tets {
        insert([a, b, c]);
        insert([a, b, d]);
        insert([a, c, d]);
        insert([b, c, d]);
    }
    tris
}

fn attachment_needs_arbitrary_barycentric(att: &AttachmentGroup, bodies: &[Body]) -> bool {
    const STITCH_COINCIDENCE_M: f64 = 1e-5;
    if matches!(att.kind, AttachmentKind::PointPoint | AttachmentKind::Slide { .. }) || att.points_a.is_empty() {
        return false;
    }
    let (Some(body_a), Some(body_b)) = (bodies.get(att.body_a as usize), bodies.get(att.body_b as usize)) else {
        return true;
    };
    if body_b.kind == Kind::Pinned {
        return false;
    }
    if att.body_a == att.body_b || body_a.kind == Kind::Pinned || !att.tolerance_m.is_finite() || att.tolerance_m <= 0.0
    {
        return true;
    }
    let arity = att.kind.target_arity();
    if att.targets_b.len() != arity * att.points_a.len() || att.bary_b.len() != arity * att.points_a.len() {
        return true;
    }
    let max_gap = att.tolerance_m.min(STITCH_COINCIDENCE_M);
    let max_gap_sq = max_gap * max_gap;
    let edges = (att.kind == AttachmentKind::PointEdge).then(|| body_edges(body_b));
    let tris = (att.kind == AttachmentKind::PointTriangle).then(|| body_triangles(body_b));
    for (i, &pa) in att.points_a.iter().enumerate() {
        let (Some(&rest_a), Some(&start_a)) = (body_a.rest.get(pa as usize), body_a.start.get(pa as usize)) else {
            return true;
        };
        let tgt = &att.targets_b[arity * i..arity * (i + 1)];
        let w = &att.bary_b[arity * i..arity * (i + 1)];
        if let Some(edge_set) = &edges {
            let key = if tgt[0] <= tgt[1] {
                [tgt[0], tgt[1]]
            } else {
                [tgt[1], tgt[0]]
            };
            if !edge_set.contains(&key) {
                return true;
            }
        }
        if let Some(tri_set) = &tris {
            let mut key = [tgt[0], tgt[1], tgt[2]];
            key.sort_unstable();
            if !tri_set.contains(&key) {
                return true;
            }
        }
        let mut rest_anchor = [0.0; 3];
        let mut start_anchor = [0.0; 3];
        for (&tb, &weight) in tgt.iter().zip(w) {
            let (Some(&rest_b), Some(&start_b)) = (body_b.rest.get(tb as usize), body_b.start.get(tb as usize)) else {
                return true;
            };
            for k in 0..3 {
                rest_anchor[k] = weight.mul_add(rest_b[k], rest_anchor[k]);
                start_anchor[k] = weight.mul_add(start_b[k], start_anchor[k]);
            }
        }
        let rest_d2 = (0..3).map(|k| (rest_a[k] - rest_anchor[k]).powi(2)).sum::<f64>();
        let start_d2 = (0..3).map(|k| (start_a[k] - start_anchor[k]).powi(2)).sum::<f64>();
        if !rest_d2.is_finite() || !start_d2.is_finite() || rest_d2 > max_gap_sq || start_d2 > max_gap_sq {
            return true;
        }
    }
    false
}

impl Problem {
    /// Derives the solver capabilities required to faithfully solve this problem without dropping features.
    #[must_use]
    pub fn required_capabilities(&self) -> Capabilities {
        let gravity_nonzero = self.gravity.iter().any(|&g| g != 0.0);
        let mut caps = Capabilities {
            pair_contact_matrix: !self.pairs.is_empty() || !self.pair_friction.is_empty(),
            attachments: !self.attachments.is_empty(),
            surface_slide: self
                .attachments
                .iter()
                .any(|a| matches!(a.kind, AttachmentKind::Slide { .. })),
            arbitrary_barycentric_attachments: self
                .attachments
                .iter()
                .any(|att| attachment_needs_arbitrary_barycentric(att, &self.bodies)),
            cross_links: !self.links.is_empty(),
            tension_only: self.links.iter().any(|link| link.tension_only),
            contact_pair_exclusions: !self.contact.exclusions.is_empty(),
            contact_primitive_filter: !self.contact.triangle_point_enabled || !self.contact.edge_edge_enabled,
            ..Capabilities::default()
        };
        for body in &self.bodies {
            accumulate_body_capabilities(body, gravity_nonzero, &mut caps);
        }
        caps
    }
}
