use glam::Vec3;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Edge, Plan, VertexFan, sides};
use super::strip::chain;
use super::symmetry::{self, MirrorRelation};
use super::{Cage, Stencil, inspect};

const MAX_SLIDE_FRAC: f32 = 0.95;
const OPPOSING_SLIDE_FRAC: f32 = 0.45;
const MIN_AREA_FRAC: f32 = 0.01;
const CLAMP_PASSES: usize = 8;
const EPS_SQ: f32 = 1e-10;
const EPS_LEN: f32 = 1e-12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlideSide {
    #[default]
    Auto,
    Left,
    Right,
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
pub struct EdgeSlideSpec {
    pub vertices: Vec<u32>,
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub distance_m: Option<f32>,
    #[serde(default)]
    pub side: SlideSide,
    #[serde(default)]
    pub even: bool,
    #[serde(default = "default_true")]
    pub clamp: bool,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolvedSide {
    Left,
    Right,
}

impl ResolvedSide {
    const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

struct SpokeTarget {
    /// Unit slide direction in 3D space.
    dir: Vec3,
    /// Effective spoke length along `dir`.
    length: f32,
    /// Single spoke neighbor (when the sector has a unique transverse spoke edge) for in-island UV/attribute lerp.
    single_neighbor: Option<u32>,
}

struct VertexSides {
    left: Option<SpokeTarget>,
    right: Option<SpokeTarget>,
}

fn edge_optional_faces(plan: &Plan<'_>, [u, v]: Edge) -> Result<(Option<usize>, Option<usize>), String> {
    let inc = plan.incident([u, v])?;
    let mut left = None;
    let mut right = None;
    for &f in inc {
        let has_uv = sides(&plan.faces[f].corners).any(|e| e == [u, v]);
        let has_vu = sides(&plan.faces[f].corners).any(|e| e == [v, u]);
        match (has_uv, has_vu) {
            (true, false) => {
                if left.replace(f).is_some() {
                    return Err(format!(
                        "inconsistent face orientation across edge {:?}",
                        plan.stable(&[u, v])
                    ));
                }
            }
            (false, true) => {
                if right.replace(f).is_some() {
                    return Err(format!(
                        "inconsistent face orientation across edge {:?}",
                        plan.stable(&[u, v])
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "inconsistent face orientation across edge {:?}",
                    plan.stable(&[u, v])
                ));
            }
        }
    }
    Ok((left, right))
}

fn slice_cyclic(faces: &[usize], start_face: usize, end_face: usize) -> Result<Vec<usize>, String> {
    let n = faces.len();
    let start = faces
        .iter()
        .position(|&f| f == start_face)
        .ok_or("chain face missing from vertex fan")?;
    let mut out = Vec::new();
    for step in 0..n {
        let f = faces[(start + step) % n];
        out.push(f);
        if f == end_face {
            return Ok(out);
        }
    }
    Err("chain faces do not enclose a valid fan sector".into())
}

fn spoke_from_neighbor(plan: &Plan<'_>, v: u32, nbr: u32) -> SpokeTarget {
    let vec = Vec3::from(plan.old.positions[nbr as usize]) - Vec3::from(plan.old.positions[v as usize]);
    let length = vec.length();
    let dir = if length > EPS_LEN { vec / length } else { Vec3::ZERO };
    SpokeTarget {
        dir,
        length,
        single_neighbor: Some(nbr),
    }
}

fn spoke_from_sector(plan: &Plan<'_>, v: u32, sector: &[usize]) -> SpokeTarget {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    if sector.len() == 2 {
        let (spoke, _) = plan.face_neighbors(sector[0], v);
        return spoke_from_neighbor(plan, v, spoke);
    }
    if sector.len() == 1 {
        let corners = &plan.faces[sector[0]].corners;
        let n = corners.len();
        let k = corners.iter().position(|&c| c == v).expect("vertex in face");
        let opp_verts: Vec<u32> = (2..n - 1).map(|off| corners[(k + off) % n]).collect();
        let target = if opp_verts.is_empty() {
            let prev = corners[(k + n - 1) % n];
            let next = corners[(k + 1) % n];
            (Vec3::from(plan.old.positions[prev as usize]) + Vec3::from(plan.old.positions[next as usize])) * 0.5
        } else {
            opp_verts
                .iter()
                .map(|&u| Vec3::from(plan.old.positions[u as usize]))
                .sum::<Vec3>()
                / opp_verts.len() as f32
        };
        let vec = target - pv;
        let length = vec.length();
        let dir = if length > EPS_LEN { vec / length } else { Vec3::ZERO };
        return SpokeTarget {
            dir,
            length,
            single_neighbor: (opp_verts.len() == 1).then(|| opp_verts[0]),
        };
    }
    let spokes: Vec<u32> = sector[..sector.len() - 1]
        .iter()
        .map(|&f| plan.face_neighbors(f, v).0)
        .collect();
    let mut min_len = f32::INFINITY;
    let mut dir_sum = Vec3::ZERO;
    for &w in &spokes {
        let vec = Vec3::from(plan.old.positions[w as usize]) - pv;
        let len = vec.length();
        min_len = min_len.min(len);
        if len > EPS_LEN {
            dir_sum += vec / len;
        }
    }
    let dir = if dir_sum.length_squared() > EPS_SQ {
        dir_sum.normalize()
    } else {
        Vec3::ZERO
    };
    SpokeTarget {
        dir,
        length: if min_len.is_finite() { min_len } else { 0.0 },
        single_neighbor: None,
    }
}

fn boundary_endpoint_sides(
    plan: &Plan<'_>,
    v: u32,
    fan: &VertexFan,
    l_f: Option<usize>,
    r_f: Option<usize>,
    is_start: bool,
) -> Result<VertexSides, String> {
    if !fan.closed {
        let left = if let Some(lf) = l_f {
            let pos_l = fan.faces.iter().position(|&f| f == lf).ok_or("missing left face")?;
            let sector = if is_start {
                &fan.faces[pos_l..]
            } else {
                &fan.faces[..=pos_l]
            };
            let nbr = if is_start {
                plan.face_neighbors(sector[sector.len() - 1], v).0
            } else {
                plan.face_neighbors(sector[0], v).1
            };
            Some(spoke_from_neighbor(plan, v, nbr))
        } else {
            None
        };
        let right = if let Some(rf) = r_f {
            let pos_r = fan.faces.iter().position(|&f| f == rf).ok_or("missing right face")?;
            let sector = if is_start {
                &fan.faces[..=pos_r]
            } else {
                &fan.faces[pos_r..]
            };
            let nbr = if is_start {
                plan.face_neighbors(sector[0], v).1
            } else {
                plan.face_neighbors(sector[sector.len() - 1], v).0
            };
            Some(spoke_from_neighbor(plan, v, nbr))
        } else {
            None
        };
        return Ok(VertexSides { left, right });
    }
    // Interior open-chain endpoint: slide along the single transverse edge of the incident left/right face.
    let left = l_f.map(|lf| {
        let (prev_u, next_u) = plan.face_neighbors(lf, v);
        let nbr = if is_start { prev_u } else { next_u };
        spoke_from_neighbor(plan, v, nbr)
    });
    let right = r_f.map(|rf| {
        let (prev_u, next_u) = plan.face_neighbors(rf, v);
        let nbr = if is_start { next_u } else { prev_u };
        spoke_from_neighbor(plan, v, nbr)
    });
    Ok(VertexSides { left, right })
}

fn collect_chain_sides(
    plan: &Plan<'_>,
    vertices: &[u32],
    side_faces: &[(Option<usize>, Option<usize>)],
    fans: &[VertexFan],
    closed: bool,
) -> Result<Vec<VertexSides>, String> {
    let n_verts = vertices.len();
    let n_edges = side_faces.len();
    let mut out = Vec::with_capacity(n_verts);
    for idx in 0..n_verts {
        let v = vertices[idx];
        let is_start = !closed && idx == 0;
        let is_end = !closed && idx == n_verts - 1;
        if is_start {
            let (lf, rf) = side_faces[0];
            out.push(boundary_endpoint_sides(plan, v, &fans[idx], lf, rf, true)?);
            continue;
        }
        if is_end {
            let (lf, rf) = side_faces[n_edges - 1];
            out.push(boundary_endpoint_sides(plan, v, &fans[idx], lf, rf, false)?);
            continue;
        }
        let prev_edge = if idx == 0 { n_edges - 1 } else { idx - 1 };
        let (l_in, r_in) = side_faces[prev_edge];
        let (l_out, r_out) = side_faces[idx];
        if fans[idx].closed {
            let (Some(li), Some(ri), Some(lo), Some(ro)) = (l_in, r_in, l_out, r_out) else {
                return Err(format!("incomplete interior fan at point {}", plan.ids[v as usize]));
            };
            let left_sector = slice_cyclic(&fans[idx].faces, lo, li)?;
            let right_sector = slice_cyclic(&fans[idx].faces, ri, ro)?;
            out.push(VertexSides {
                left: Some(spoke_from_sector(plan, v, &left_sector)),
                right: Some(spoke_from_sector(plan, v, &right_sector)),
            });
        } else {
            let left = match (l_in, l_out) {
                (Some(li), Some(lo)) => {
                    let p0 = fans[idx]
                        .faces
                        .iter()
                        .position(|&f| f == lo)
                        .ok_or("missing left out face")?;
                    let p1 = fans[idx]
                        .faces
                        .iter()
                        .position(|&f| f == li)
                        .ok_or("missing left in face")?;
                    let (lo_i, hi_i) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
                    Some(spoke_from_sector(plan, v, &fans[idx].faces[lo_i..=hi_i]))
                }
                _ => None,
            };
            let right = match (r_in, r_out) {
                (Some(ri), Some(ro)) => {
                    let p0 = fans[idx]
                        .faces
                        .iter()
                        .position(|&f| f == ri)
                        .ok_or("missing right in face")?;
                    let p1 = fans[idx]
                        .faces
                        .iter()
                        .position(|&f| f == ro)
                        .ok_or("missing right out face")?;
                    let (lo_i, hi_i) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
                    Some(spoke_from_sector(plan, v, &fans[idx].faces[lo_i..=hi_i]))
                }
                _ => None,
            };
            out.push(VertexSides { left, right });
        }
    }
    Ok(out)
}

fn positive_quad_root_below_one(c2: f32, c1: f32, c0: f32) -> Option<f32> {
    if c0 <= 0.0 {
        return Some(0.0);
    }
    let t = if c1 < 0.0 {
        let disc = c1.mul_add(c1, -4.0 * c2 * c0);
        if disc < 0.0 {
            return None;
        }
        2.0 * c0 / (-c1 + disc.sqrt())
    } else if c2 < 0.0 {
        let disc = c1.mul_add(c1, -4.0 * c2 * c0);
        (c1 + disc.sqrt()) / (-2.0 * c2)
    } else {
        return None;
    };
    (t.is_finite() && t > 0.0 && t < 1.0).then_some(t)
}

fn tri_safe_scale(p: [Vec3; 3], d: [Vec3; 3], n_f: Vec3) -> f32 {
    let e1 = p[1] - p[0];
    let e2 = p[2] - p[0];
    let c0 = e1.cross(e2).dot(n_f);
    if c0 <= EPS_SQ {
        return 1.0;
    }
    let de1 = d[1] - d[0];
    let de2 = d[2] - d[0];
    let c1 = (e1.cross(de2) + de1.cross(e2)).dot(n_f);
    let c2 = de1.cross(de2).dot(n_f);
    positive_quad_root_below_one(c2, c1, c0 * (1.0 - MIN_AREA_FRAC)).map_or(1.0, |t| (t * 0.99).clamp(0.0, 1.0))
}

struct PlannedVertex {
    vertex: u32,
    spoke: SpokeTarget,
    sign: f32,
}

fn resolve_primary_side(all_sides: &[VertexSides], side: SlideSide) -> Result<ResolvedSide, String> {
    let has_left = all_sides.iter().all(|s| s.left.is_some());
    let has_right = all_sides.iter().all(|s| s.right.is_some());
    if !has_left && !has_right {
        return Err("edge_slide chain has no consistent adjacent strip to slide along".into());
    }
    match side {
        SlideSide::Auto => Ok(if has_left {
            ResolvedSide::Left
        } else {
            ResolvedSide::Right
        }),
        SlideSide::Left => {
            if !has_left {
                return Err("edge_slide side='left' has no adjacent faces on the left side of the chain".into());
            }
            Ok(ResolvedSide::Left)
        }
        SlideSide::Right => {
            if !has_right {
                return Err("edge_slide side='right' has no adjacent faces on the right side of the chain".into());
            }
            Ok(ResolvedSide::Right)
        }
    }
}

fn build_chain_plan(
    plan: &Plan<'_>,
    vertices: &[u32],
    closed: bool,
    side: SlideSide,
    override_base: Option<ResolvedSide>,
    positive_mag: bool,
    vert_faces: &[Vec<usize>],
) -> Result<(Vec<PlannedVertex>, ResolvedSide), String> {
    let edges = chain(vertices, closed)?;
    let mut side_faces = Vec::with_capacity(edges.len());
    for &e in &edges {
        side_faces.push(edge_optional_faces(plan, e)?);
    }
    let mut fans = Vec::with_capacity(vertices.len());
    for &v in vertices {
        fans.push(plan.vertex_fan(v, vert_faces)?);
    }
    let all_sides = collect_chain_sides(plan, vertices, &side_faces, &fans, closed)?;
    let base_side = match override_base {
        Some(resolved) => {
            let has_side = match resolved {
                ResolvedSide::Left => all_sides.iter().all(|s| s.left.is_some()),
                ResolvedSide::Right => all_sides.iter().all(|s| s.right.is_some()),
            };
            if !has_side {
                return Err("mirror=true: mirrored edge_slide chain has no matching adjacent strip across X=0".into());
            }
            resolved
        }
        None => resolve_primary_side(&all_sides, side)?,
    };

    let target_side = if positive_mag { base_side } else { base_side.opposite() };

    let mut planned = Vec::with_capacity(vertices.len());
    for (&v, vs) in vertices.iter().zip(all_sides) {
        let (spoke, sign) = match target_side {
            ResolvedSide::Left => {
                if let Some(s) = vs.left {
                    (s, 1.0)
                } else if let Some(s) = vs.right {
                    (s, -1.0)
                } else {
                    return Err(format!("point {} has no transverse spoke", plan.ids[v as usize]));
                }
            }
            ResolvedSide::Right => {
                if let Some(s) = vs.right {
                    (s, 1.0)
                } else if let Some(s) = vs.left {
                    (s, -1.0)
                } else {
                    return Err(format!("point {} has no transverse spoke", plan.ids[v as usize]));
                }
            }
        };
        planned.push(PlannedVertex { vertex: v, spoke, sign });
    }
    Ok((planned, base_side))
}

fn validate_slide_spec(spec: &EdgeSlideSpec) -> Result<(f32, bool), String> {
    match (spec.factor, spec.distance_m) {
        (Some(f), None) => {
            if !f.is_finite() {
                return Err("edge_slide factor must be finite".into());
            }
            Ok((f, false))
        }
        (None, Some(d)) => {
            if !d.is_finite() {
                return Err("edge_slide distance_m must be finite".into());
            }
            Ok((d, true))
        }
        (Some(_), Some(_)) => Err("specify either factor or distance_m, not both".into()),
        (None, None) => Err("specify either factor or distance_m".into()),
    }
}

struct SlideChains {
    sym: Option<symmetry::SymmetryMap>,
    chains: Vec<(Vec<u32>, bool)>,
}

fn resolve_slide_chains(
    plan: &Plan<'_>,
    spec: &EdgeSlideSpec,
    edges: &[Edge],
    raw_amount: f32,
) -> Result<SlideChains, String> {
    if !spec.mirror {
        return Ok(SlideChains {
            sym: None,
            chains: vec![(spec.vertices.clone(), false)],
        });
    }
    let sym = symmetry::require_x_symmetry(plan)?;
    match sym.classify_edges(plan, edges) {
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: edge_slide selection partially overlaps its mirror across X=0; \
             select one side or the full symmetric chain"
                .into(),
        ),
        MirrorRelation::SelfSymmetric => {
            if spec.vertices.iter().all(|&v| sym.is_midline_vertex(v)) && raw_amount != 0.0 {
                return Err("mirror=true: cannot slide a midline chain off X=0".into());
            }
            Ok(SlideChains {
                sym: Some(sym),
                chains: vec![(spec.vertices.clone(), false)],
            })
        }
        MirrorRelation::Disjoint => {
            let m_verts = sym.mirror_vertices(&spec.vertices);
            if spec.vertices.iter().any(|v| m_verts.contains(v)) {
                return Err("mirror=true: edge_slide chain shares a vertex with its mirror across X=0".into());
            }
            Ok(SlideChains {
                sym: Some(sym),
                chains: vec![(spec.vertices.clone(), false), (m_verts, true)],
            })
        }
    }
}

fn clamp_slide_deltas(
    plan: &Plan<'_>,
    planned: &[PlannedVertex],
    vert_faces: &[Vec<usize>],
    fracs: &mut [f32],
    deltas: &mut BTreeMap<u32, Vec3>,
    clamped_verts: &mut BTreeSet<u32>,
) {
    let mut affected_faces: BTreeSet<usize> = BTreeSet::new();
    for p in planned {
        affected_faces.extend(vert_faces[p.vertex as usize].iter().copied());
    }
    for _ in 0..CLAMP_PASSES {
        let mut scales: BTreeMap<u32, f32> = planned.iter().map(|p| (p.vertex, 1.0_f32)).collect();
        for &f in &affected_faces {
            let corners = &plan.faces[f].corners;
            let n_f = plan.face_normal_area(f).normalize_or_zero();
            if n_f.length_squared() <= EPS_SQ {
                continue;
            }
            let mut face_scale = 1.0_f32;
            let check_tri = |[a, b, c]: [u32; 3]| {
                let pos = [a, b, c].map(|u| Vec3::from(plan.old.positions[u as usize]));
                let del = [a, b, c].map(|u| deltas.get(&u).copied().unwrap_or(Vec3::ZERO));
                tri_safe_scale(pos, del, n_f)
            };
            for tri in super::fan(corners) {
                face_scale = face_scale.min(check_tri(tri));
            }
            if corners.len() >= 4 {
                let n = corners.len();
                for k in 0..n {
                    face_scale = face_scale.min(check_tri([corners[k], corners[(k + 1) % n], corners[(k + 2) % n]]));
                }
            }
            if face_scale < 1.0 {
                for &u in corners {
                    if let Some(s) = scales.get_mut(&u) {
                        *s = s.min(face_scale);
                    }
                }
            }
        }
        let mut changed = false;
        for (p, t) in planned.iter().zip(fracs.iter_mut()) {
            let s = scales[&p.vertex];
            if s < 1.0 - 1e-6 {
                *t *= s;
                if let Some(d) = deltas.get_mut(&p.vertex) {
                    *d *= s;
                }
                clamped_verts.insert(p.vertex);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn compute_initial_fracs(
    planned: &[PlannedVertex],
    spec: &EdgeSlideSpec,
    abs_amount: f32,
    is_distance: bool,
) -> (Vec<f32>, BTreeSet<u32>) {
    let ref_len = if spec.even && !is_distance && !planned.is_empty() {
        planned.iter().map(|p| p.spoke.length).sum::<f32>() / planned.len() as f32
    } else {
        0.0
    };
    let slid_set: BTreeSet<u32> = planned.iter().map(|p| p.vertex).collect();
    let mut opposing_targets: BTreeSet<u32> = BTreeSet::new();
    for p in planned {
        if let Some(nbr) = p.spoke.single_neighbor
            && p.sign > 0.0
            && slid_set.contains(&nbr)
        {
            opposing_targets.insert(p.vertex);
            opposing_targets.insert(nbr);
        }
    }
    let mut fracs = Vec::with_capacity(planned.len());
    let mut clamped_verts = BTreeSet::new();
    for p in planned {
        let raw_t = if abs_amount == 0.0 || p.spoke.length <= EPS_LEN {
            0.0
        } else if is_distance {
            p.sign * (abs_amount / p.spoke.length)
        } else if spec.even {
            p.sign * ((abs_amount * ref_len) / p.spoke.length)
        } else {
            p.sign * abs_amount
        };
        let t = if spec.clamp {
            let max_t = if opposing_targets.contains(&p.vertex) {
                OPPOSING_SLIDE_FRAC
            } else {
                MAX_SLIDE_FRAC
            };
            let clamped = raw_t.clamp(0.0, max_t);
            if (clamped - raw_t).abs() > 1e-6 {
                clamped_verts.insert(p.vertex);
            }
            clamped
        } else {
            raw_t
        };
        fracs.push(t);
    }
    (fracs, clamped_verts)
}

pub fn apply(plan: &mut Plan<'_>, spec: &EdgeSlideSpec) -> Result<(), String> {
    let (raw_amount, is_distance) = validate_slide_spec(spec)?;
    let edges = chain(&spec.vertices, spec.closed)?;
    let vert_faces = plan.vertex_faces();
    let SlideChains {
        sym,
        chains: chains_to_slide,
    } = resolve_slide_chains(plan, spec, &edges, raw_amount)?;
    let positive_mag = raw_amount >= 0.0;
    let abs_amount = raw_amount.abs();

    let mut planned: Vec<PlannedVertex> = Vec::new();
    let mut primary_base_side: Option<ResolvedSide> = None;
    for (verts, is_mirror_side) in &chains_to_slide {
        let override_base = if *is_mirror_side {
            primary_base_side.map(ResolvedSide::opposite)
        } else {
            None
        };
        let (chain_planned, resolved_base) = build_chain_plan(
            plan,
            verts,
            spec.closed,
            spec.side,
            override_base,
            positive_mag,
            &vert_faces,
        )?;
        if !*is_mirror_side {
            primary_base_side = Some(resolved_base);
        }
        planned.extend(chain_planned);
    }

    let (mut fracs, mut clamped_verts) = compute_initial_fracs(&planned, spec, abs_amount, is_distance);
    let mut deltas: BTreeMap<u32, Vec3> = planned
        .iter()
        .zip(&fracs)
        .map(|(p, &t)| (p.vertex, p.spoke.dir * (p.spoke.length * t)))
        .collect();
    if spec.clamp && abs_amount > 0.0 {
        clamp_slide_deltas(plan, &planned, &vert_faces, &mut fracs, &mut deltas, &mut clamped_verts);
    }

    let mut moved_vertices: Vec<u64> = Vec::new();
    let mut max_disp: f32 = 0.0;
    for (p, &t) in planned.iter().zip(&fracs) {
        let delta = deltas[&p.vertex];
        let disp = delta.length();
        if disp > 0.0 {
            let old_p = Vec3::from(plan.old.positions[p.vertex as usize]);
            plan.positions[p.vertex as usize] = (old_p + delta).to_array();
            moved_vertices.push(plan.ids[p.vertex as usize]);
            max_disp = max_disp.max(disp);
            if let Some(nbr) = p.spoke.single_neighbor
                && t > 0.0
                && t < 1.0
            {
                plan.rows[p.vertex as usize] = vec![(p.vertex, 1.0 - t), (nbr, t)];
            }
            for &f in &vert_faces[p.vertex as usize] {
                for e in sides(&plan.faces[f].corners) {
                    if e[0] == p.vertex || e[1] == p.vertex {
                        let key = plan.key(e);
                        plan.edge_origins.entry(key).or_default().insert(key);
                    }
                }
            }
        }
    }
    if sym.is_some() {
        symmetry::snap_x_symmetry_f32(&mut plan.positions, &plan.faces)?;
    }
    plan.details = json!({
        "moved_vertices": moved_vertices,
        "max_displacement_m": max_disp,
        "clamped_vertices": clamped_verts.len(),
        "even": spec.even,
        "clamp": spec.clamp,
        "mirror": spec.mirror,
    });
    Ok(())
}

pub fn edge_slide(cage: &Cage, spec: &EdgeSlideSpec) -> Result<(Stencil, Value), String> {
    let faces = cage.validated()?;
    if cage.corner_groups.len() != cage.corner_points.len() {
        return Err("need one group per corner".into());
    }
    let mut plan = Plan::new(cage, faces, "edge_slide");
    plan.mirror_snap = spec.mirror;
    let before = inspect::metrics(&plan);
    apply(&mut plan, spec)?;
    let (stencil, mut report) = plan.finish()?;
    report["operation"] = json!("edge_slide");
    report["before"] = before;
    report["after"] = stencil.cage.metrics()?;
    Ok((stencil, report))
}
