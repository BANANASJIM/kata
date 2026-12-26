//! Local limit-surface bump, curvature-jump, and control-point attribution.
use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Cage, Row, Surface, Topology, apply, blend, double, float};
use crate::project::PreciseProjector;
use crate::topology::edge_key;

/// Default neighborhood radius as a multiple of the local cage edge length.
const DEFAULT_RADIUS_EDGES: f64 = 2.0;
/// Maximum number of driving cage controls reported per spot or peak.
const TOP_CONTROLS: usize = 8;
/// Minimum triangle area to contribute cotangent weights.
const MIN_AREA: f64 = 1e-18;
/// Clamp for cotangent weights on near-degenerate triangles.
const MAX_COT: f64 = 1e4;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeQuery {
    pub targets: Vec<QueryTarget>,
    pub radius_m: Option<f64>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum QueryTarget {
    Position { position: [f64; 3] },
    Point { vertex: usize },
    Face { face: usize },
}

struct LimitMesh<'a> {
    cage: &'a Cage,
    cage_topo: Topology,
    surface: Surface,
    origin: DVec3,
    positions: Vec<DVec3>,
    normals: Vec<DVec3>,
    face_normals: Vec<DVec3>,
    topology: Topology,
    edges_at: Vec<f64>,
}

struct Spot {
    query: Value,
    point: DVec3,
    normal: DVec3,
    off_m: f64,
    row: Row,
    sample: usize,
    face: usize,
    seeds: Vec<(usize, f64)>,
}

impl<'a> LimitMesh<'a> {
    fn new(cage: &'a Cage, level: u32) -> Result<Self, String> {
        let cage_topo = Topology::new(&cage.base(Vec::new(), false))?;
        let creases = cage.sharp.edges.keys().map(|&(a, b)| vec![a, b]).collect();
        let surface = cage.surface(level, creases, false)?;
        let topology = Topology::new(&surface)?;
        // Evaluate about a local origin. Roundoff in a large common offset would tilt a flat patch.
        let origin = cage.positions[0];
        let local: Vec<_> = cage.positions.iter().map(|&p| p - origin).collect();
        let positions = surface.positions(&local);
        let normals = surface.normals(&positions);
        if normals.iter().all(|&normal| normal == DVec3::ZERO) {
            return Err("cannot inspect a collapsed surface with no normals".into());
        }
        let face_normals = surface
            .faces
            .iter()
            .map(|f| {
                (positions[f[2]] - positions[f[0]])
                    .cross(positions[f[3]] - positions[f[1]])
                    .normalize_or_zero()
            })
            .collect();
        Ok(Self {
            cage,
            cage_topo,
            surface,
            topology,
            origin,
            positions,
            normals,
            face_normals,
            edges_at: cage.edges_at(),
        })
    }

    /// Quad-symmetric cotangent mean-curvature stencil at limit vertex `v`: returns `(H_per_m, alpha_stencil)`
    /// where `H_vec = sum_{(u, a)} a * p[u]` and `H_per_m = H_vec.dot(normals[v])` (`+` convex, `-` concave).
    fn curvature_stencil(&self, v: usize) -> (f64, Vec<(usize, f64)>) {
        let ring = &self.topology.rings[v];
        if !ring.boundary.is_empty() || ring.corners.is_empty() {
            return (0., Vec::new());
        }
        let mut weights = BTreeMap::<usize, f64>::new();
        let mut area = 0.;
        let p = &self.positions;
        let mut add_tri = |j: usize, k: usize| {
            let e1 = p[j] - p[v];
            let e2 = p[k] - p[v];
            let double_area = e1.cross(e2).length();
            if double_area <= 2. * MIN_AREA {
                return;
            }
            // Average the two quad triangulations with weight 0.5 each; barycentric dual area is A_t / 3.
            area += double_area / 12.;
            for (a, b) in [(j, k), (k, j)] {
                let cot = ((p[v] - p[b]).dot(p[a] - p[b]) / double_area).clamp(-MAX_COT, MAX_COT);
                *weights.entry(a).or_default() += cot / 4.;
            }
        };
        for &(fi, pos) in &ring.corners {
            let f = &self.surface.faces[fi];
            let e1 = f[(pos + 1) % 4];
            let opp = f[(pos + 2) % 4];
            let e2 = f[(pos + 3) % 4];
            // Triangulation 1 splits along (v, opp); triangulation 2 splits along (e1, e2).
            add_tri(e1, opp);
            add_tri(opp, e2);
            add_tri(e1, e2);
        }
        if area <= MIN_AREA {
            return (0., Vec::new());
        }
        let inv = 1. / (2. * area);
        let mut sum_w = 0.;
        let mut stencil = Vec::with_capacity(weights.len() + 1);
        for (u, w) in weights {
            if w != 0. {
                sum_w += w;
                stencil.push((u, -w * inv));
            }
        }
        stencil.push((v, sum_w * inv));
        let h_vec: DVec3 = stencil.iter().map(|&(u, a)| p[u] * a).sum();
        (h_vec.dot(self.normals[v]), stencil)
    }

    /// Geodesic walk over limit-mesh edges up to `radius` starting from `(vertex, initial_dist)` seeds.
    fn neighborhood(&self, seeds: &[(usize, f64)], radius: f64) -> BTreeMap<usize, f64> {
        let mut dist = BTreeMap::<usize, f64>::new();
        let mut open = BTreeSet::<(u64, usize)>::new();
        for &(v, d) in seeds {
            if d <= radius {
                open.insert((d.to_bits(), v));
            }
        }
        while let Some((bits, u)) = open.pop_first() {
            let d = f64::from_bits(bits);
            if dist.get(&u).is_some_and(|&old| d >= old) {
                continue;
            }
            dist.insert(u, d);
            for &w in &self.topology.rings[u].neighbors {
                let nd = d + self.positions[u].distance(self.positions[w]);
                if nd <= radius && dist.get(&w).is_none_or(|&old| nd < old) {
                    open.insert((nd.to_bits(), w));
                }
            }
        }
        dist
    }

    /// Signed bump height of limit vertex `v` above the centroid of its 1-ring along `normals[v]`.
    fn bump(&self, v: usize) -> f64 {
        let ring = &self.topology.rings[v].neighbors;
        if ring.is_empty() {
            return 0.;
        }
        let mean = ring.iter().map(|&u| self.positions[u]).sum::<DVec3>() / ring.len() as f64;
        (self.positions[v] - mean).dot(self.normals[v])
    }

    /// Control-point attribution at limit vertex `v` with optional interpolated position row `pos_row`.
    fn controls_at(&self, v: usize, pos_row: &Row, stencil: &[(usize, f64)]) -> Vec<Value> {
        let n = self.normals[v];
        let mut values = BTreeMap::<usize, [f64; 3]>::new();
        let mut add = |column: usize, row: &Row, scale: f64| {
            for &(c, w) in row {
                let entry = &mut values.entry(c).or_default()[column];
                *entry = scale.mul_add(w, *entry);
            }
        };
        add(0, pos_row, 1.);
        let neighbors = &self.topology.rings[v].neighbors;
        add(1, &self.surface.rows[v], 1.);
        for &u in neighbors {
            add(1, &self.surface.rows[u], -1. / neighbors.len() as f64);
        }
        for &(u, a) in stencil {
            add(2, &self.surface.rows[u], a);
        }
        let mut ranked: Vec<_> = values
            .into_iter()
            .filter(|(_, values)| values.iter().any(|&v| v != 0.))
            .map(|(c, [w, height, curvature])| (c, w, height, curvature))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then(b.2.abs().total_cmp(&a.2.abs()))
                .then(b.3.abs().total_cmp(&a.3.abs()))
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(TOP_CONTROLS);
        ranked
            .into_iter()
            .map(|(c, w, bs, cs)| {
                let ring = &self.cage_topo.rings[c];
                let sign = if cs != 0. {
                    cs.signum()
                } else if bs != 0. {
                    bs.signum()
                } else {
                    1.
                };
                json!({
                    "point_id": self.cage.point_ids[c],
                    "weight": w,
                    "valence": ring.neighbors.len(),
                    "boundary": !ring.boundary.is_empty(),
                    "position_m": float(self.cage.positions[c]),
                    "normal_sensitivity": bs,
                    "curvature_sensitivity_per_m2": cs,
                    "direction": float(n * sign),
                    "corner_sharpness": self.cage.sharp.point(c),
                })
            })
            .collect()
    }

    fn locate(&self, target: &QueryTarget, projector: Option<&PreciseProjector>) -> Result<Spot, String> {
        let vertex = |sample: usize, face, query| Spot {
            query,
            point: double(float(apply(&self.surface.rows[sample], &self.cage.positions))),
            normal: self.normals[sample],
            off_m: 0.,
            row: self.surface.rows[sample].clone(),
            sample,
            face,
            seeds: vec![(sample, 0.)],
        };
        match *target {
            QueryTarget::Point { vertex: index } => {
                let c = self.cage.controls(&[index])?[0];
                let id = self.cage.point_ids[c];
                let &(face, _) = self.cage_topo.rings[c]
                    .corners
                    .first()
                    .ok_or_else(|| format!("cage point {id} has no incident face"))?;
                Ok(vertex(c, face, json!({"point": id})))
            }
            QueryTarget::Face { face } => {
                let id = self
                    .cage
                    .face_ids
                    .get(face)
                    .ok_or_else(|| format!("no cage face {face}"))?;
                // The first refinement appends one centre per polygon behind the original controls.
                Ok(vertex(self.cage.first.len() + face, face, json!({"face": id})))
            }
            QueryTarget::Position { position } => {
                let q = DVec3::from(position) - self.origin;
                if !q.is_finite() {
                    return Err("query position must be finite in mesh coordinates".into());
                }
                let (point, tri, [a, b, c]) = projector.expect("position queries have a projector").closest(q)?;
                let face = tri as usize / 2;
                let quad = &self.surface.faces[face];
                // Use the very triangle that was hit, including on a non-planar quad.
                let weights = if tri.is_multiple_of(2) {
                    [a, b, c, 0.]
                } else {
                    [a, 0., b, c]
                };
                let row = blend(weights.into_iter().zip(quad.iter().map(|&i| &self.surface.rows[i])));
                let normal = quad
                    .iter()
                    .zip(weights)
                    .map(|(&i, w)| self.normals[i] * w)
                    .sum::<DVec3>()
                    .normalize_or_zero();
                let seeds: Vec<_> = quad.iter().map(|&i| (i, self.positions[i].distance(point))).collect();
                let sample = seeds
                    .iter()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("a quad has corners")
                    .0;
                Ok(Spot {
                    query: json!({"position": position}),
                    point: point + self.origin,
                    normal,
                    off_m: point.distance(q),
                    row,
                    sample,
                    face: self.surface.parents[face],
                    seeds,
                })
            }
        }
    }

    fn max_bend(&self, around: &BTreeMap<usize, f64>) -> f64 {
        let mut bend = 0_f64;
        for &u in around.keys() {
            for &v in &self.topology.rings[u].neighbors {
                if let &[a, b] = self.topology.edges[&edge_key(u, v)].as_slice() {
                    bend = bend.max(self.face_normals[a].angle_between(self.face_normals[b]).to_degrees());
                }
            }
        }
        bend
    }

    fn features(&self, around: &BTreeMap<usize, f64>) -> (Vec<Value>, Vec<Value>) {
        let mut poles: Vec<_> = around
            .iter()
            .filter(|&(&v, _)| v < self.cage.first.len())
            .filter_map(|(&c, &d)| {
                let ring = &self.cage_topo.rings[c];
                let valence = ring.neighbors.len();
                let is_boundary = !ring.boundary.is_empty();
                let irregular = (!is_boundary && valence != 4) || (is_boundary && valence != 3 && valence != 2);
                irregular.then_some((d, c, valence, is_boundary))
            })
            .collect();
        poles.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let poles_json: Vec<_> = poles
            .into_iter()
            .map(|(d, c, valence, is_boundary)| {
                json!({
                    "point_id": self.cage.point_ids[c],
                    "valence": valence,
                    "boundary": is_boundary,
                    "distance_m": d,
                    "corner_sharpness": self.cage.sharp.point(c),
                })
            })
            .collect();

        let mut creases: Vec<_> = self
            .cage
            .sharp
            .edges
            .iter()
            .zip(&self.surface.chains)
            .filter_map(|((&(a, b), &sharp), samples)| {
                let distance = samples
                    .iter()
                    .filter_map(|v| around.get(v))
                    .copied()
                    .min_by(f64::total_cmp)?;
                Some((distance, a, b, sharp))
            })
            .collect();
        creases.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let creases_json: Vec<_> = creases
            .into_iter()
            .map(|(d, a, b, sharp)| {
                json!({
                    "point_ids": [self.cage.point_ids[a], self.cage.point_ids[b]],
                    "sharpness": sharp,
                    "distance_m": d,
                })
            })
            .collect();

        (poles_json, creases_json)
    }

    fn inspect(&self, spot: Spot, radius_m: Option<f64>) -> Value {
        let Spot {
            query,
            point,
            normal,
            off_m,
            row,
            sample,
            face,
            seeds,
        } = spot;
        let radius = radius_m
            .unwrap_or_else(|| DEFAULT_RADIUS_EDGES * row.iter().map(|&(c, w)| w * self.edges_at[c]).sum::<f64>());
        let mut around = self.neighborhood(&seeds, radius);
        // A sub-sample radius still needs the nearest vertex and its stencil.
        around
            .entry(sample)
            .or_insert_with(|| (self.positions[sample] + self.origin).distance(point));
        let mut needed: BTreeSet<_> = around.keys().copied().collect();
        for &u in around.keys() {
            needed.extend(&self.topology.rings[u].neighbors);
        }
        let curvature: BTreeMap<_, _> = needed.into_iter().map(|u| (u, self.curvature_stencil(u).0)).collect();
        let interior = |u: usize| self.topology.rings[u].boundary.is_empty();
        let jump = |u: usize| {
            self.topology.rings[u]
                .neighbors
                .iter()
                .filter(|&&v| interior(v))
                .map(|v| (curvature[&u] - curvature[v]).abs())
                .fold(0., f64::max)
        };
        let mut range = [f64::INFINITY, f64::NEG_INFINITY];
        let mut peak = sample;
        let mut peak_jump = 0_f64;
        for &u in around.keys().filter(|&&v| interior(v)) {
            let h = curvature[&u];
            range = [range[0].min(h), range[1].max(h)];
            let change = jump(u);
            if change
                .total_cmp(&peak_jump)
                .then(h.abs().total_cmp(&curvature[&peak].abs()))
                .is_gt()
            {
                peak = u;
                peak_jump = change;
            }
        }
        if !range[0].is_finite() {
            range = [0., 0.];
        }
        let (poles, creases) = self.features(&around);
        json!({
            "query": query,
            "at_m": point.to_array(),
            "normal": float(normal),
            "off_surface_m": off_m,
            "face_id": self.cage.face_ids[face],
            "radius_m": radius,
            "mean_curvature_per_m": curvature[&sample],
            "curvature_jump_per_m": peak_jump,
            "curvature_range_per_m": range,
            "max_bend_deg": self.max_bend(&around),
            "bump_m": self.bump(sample),
            "controls": self.controls_at(sample, &row, &self.curvature_stencil(sample).1),
            "peak": {
                "at_m": float(self.positions[peak] + self.origin),
                "distance_m": around[&peak],
                "mean_curvature_per_m": curvature[&peak],
                "curvature_jump_per_m": peak_jump,
                "bump_m": self.bump(peak),
                "controls": self.controls_at(peak, &self.surface.rows[peak], &self.curvature_stencil(peak).1),
            },
            "poles": poles,
            "creases": creases,
        })
    }
}

pub(super) fn inspect_at(mesh: &Mesh, query: &ProbeQuery, level: u32) -> Result<Value, String> {
    if query.targets.is_empty() {
        return Err("at must contain at least one query point, cage point ID, or face ID".into());
    }
    if query.radius_m.is_some_and(|r| !r.is_finite() || r <= 0.) {
        return Err("radius_m must be finite and positive".into());
    }
    let cage = Cage::new(mesh)?;
    let lim = LimitMesh::new(&cage, level)?;
    let needs_proj = query.targets.iter().any(|t| matches!(t, QueryTarget::Position { .. }));
    let proj = needs_proj
        .then(|| PreciseProjector::new(&lim.positions, lim.surface.triangles()?))
        .transpose()?;
    let mut results = Vec::with_capacity(query.targets.len());
    for target in &query.targets {
        let spot = lim.locate(target, proj.as_ref())?;
        results.push(lim.inspect(spot, query.radius_m));
    }
    Ok(Value::Array(results))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subd::{cage, crease::set_crease};

    #[test]
    fn far_positions_project_in_double_precision_or_fail_explicitly() {
        let mesh = cage(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]], 2, false).expect("quad");
        let probe = |z| ProbeQuery {
            targets: vec![QueryTarget::Position {
                position: [0.5, 0.5, z],
            }],
            radius_m: None,
        };
        let report = inspect_at(&mesh, &probe(10_000.), 2).expect("distant projection");
        assert_eq!(report[0]["at_m"], json!([0.5, 0.5, 0.]));
        assert_eq!(report[0]["off_surface_m"], json!(10_000.));
        assert!(
            inspect_at(&mesh, &probe(2_f64.powi(66)), 2)
                .expect_err("beyond resolution")
                .contains("too far")
        );
    }

    #[test]
    fn bump_on_flat_grid_identifies_center_control_and_direction() {
        let mut pts = Vec::new();
        for y in 0..7 {
            for x in 0..7 {
                let z = if x == 3 && y == 3 { 0.004 } else { 0.0 };
                pts.push([x as f32 * 0.01, y as f32 * 0.01, z]);
            }
        }
        let mesh = cage(&pts, 7, false).expect("valid grid");
        let keys = mesh.point_keys();
        let query = ProbeQuery {
            targets: vec![QueryTarget::Point { vertex: 24 }],
            radius_m: None,
        };
        let out = inspect_at(&mesh, &query, 2).expect("inspect works");
        let entry = &out[0];
        assert!(entry["bump_m"].as_f64().expect("numeric measure") > 1e-4);
        assert!(entry["curvature_jump_per_m"].as_f64().expect("numeric measure") > 1.0);
        let top = &entry["controls"][0];
        assert_eq!(top["point_id"].as_u64(), Some(keys[24]));
        assert!(top["weight"].as_f64().expect("numeric measure") > 0.4);
        assert!(top["normal_sensitivity"].as_f64().expect("numeric measure") > 0.0);
        assert!(top["curvature_sensitivity_per_m2"].as_f64().expect("numeric measure") > 0.0);
    }

    #[test]
    fn crease_and_corner_sharpness_appear_in_local_attribution() {
        let mut pts = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                let z = if x == 2 && y == 2 { 0.002 } else { 0.0 };
                pts.push([x as f32 * 0.01, y as f32 * 0.01, z]);
            }
        }
        let base = cage(&pts, 5, false).expect("valid grid");
        let sharp = set_crease(&base, &[[12, 13]], &[12], 1.5).expect("crease applied");
        let keys = sharp.point_keys();
        let query = ProbeQuery {
            targets: vec![QueryTarget::Position {
                position: [0.02, 0.02, 0.002],
            }],
            radius_m: Some(0.015),
        };
        let out = inspect_at(&sharp, &query, 2).expect("inspect works");
        let entry = &out[0];
        assert_eq!(entry["controls"][0]["point_id"].as_u64(), Some(keys[12]));
        assert!(
            (entry["controls"][0]["corner_sharpness"]
                .as_f64()
                .expect("numeric measure")
                - 1.5)
                .abs()
                < 1e-6
        );
        let creases = entry["creases"].as_array().expect("crease list");
        assert_eq!(creases.len(), 1);
        let expected_pair = [keys[12].min(keys[13]), keys[12].max(keys[13])];
        let mut actual_pair = [
            creases[0]["point_ids"][0].as_u64().expect("point ID"),
            creases[0]["point_ids"][1].as_u64().expect("point ID"),
        ];
        actual_pair.sort_unstable();
        assert_eq!(actual_pair, expected_pair);
        assert!((creases[0]["sharpness"].as_f64().expect("numeric measure") - 1.5).abs() < 1e-6);
    }

    #[test]
    fn distant_probe_resolves_the_foot_inside_a_millimetre_patch() {
        let mesh = cage(
            &[[0., 0., 0.], [0.001, 0., 0.], [0., 0.001, 0.], [0.001, 0.001, 0.]],
            2,
            false,
        )
        .expect("quad");
        let cage = Cage::new(&mesh).expect("cage");
        let limit = LimitMesh::new(&cage, 2).expect("limit");
        let projector =
            PreciseProjector::new(&limit.positions, limit.surface.triangles().expect("triangles")).expect("projection");
        let foot = DVec3::new(0.0004, 0.0005, 0.);
        for z in [-10_000., 10_000.] {
            let (hit, _, _) = projector.closest(foot + z * DVec3::Z).expect("foot");
            assert!(hit.distance(foot) < 1e-12);
        }
    }
}
