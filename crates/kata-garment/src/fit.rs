//! Discrete, directed contact against frozen surfaces. Open boundaries have
//! no intrinsic inside. The caller can explicitly trust the local winding.

use glam::Vec3;
use kata_lib::intersect::{intersecting_faces, self_intersecting_faces, surface};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_lib::topology::Opposites;
use kata_model::{Mesh, SemanticPath};
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    #[default]
    Closed,
    Normal,
    Reverse,
    Unsigned,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contact {
    pub part: SemanticPath,
    pub region: Option<String>,
    #[serde(default)]
    pub side: Side,
    #[serde(default)]
    pub(crate) clearance: f32,
    pub(crate) reach: Option<f32>,
}

pub struct Collider<'a> {
    pub(crate) rule: &'a Contact,
    pub(crate) mesh: &'a Mesh,
    pub(crate) projector: Projector,
}

impl<'a> Collider<'a> {
    pub fn new(rule: &'a Contact, mesh: &'a Mesh) -> Result<Self, String> {
        let projector = Projector::new(mesh, rule.region.as_deref())?;
        if rule.reach.is_some_and(|r| r < 0.0) {
            return Err("give a nonnegative reach".into());
        }
        Ok(Self { rule, mesh, projector })
    }

    fn sample(&self, p: Vec3) -> Option<Sample> {
        let (hit, normal) = self.projector.oriented(p.to_array());
        if self.rule.reach.is_some_and(|r| hit.distance > r) {
            return None;
        }
        let delta = p - Vec3::from(hit.point);
        let directed = match self.rule.side {
            Side::Closed => hit
                .signed_distance
                .map(|d| (d, if d == 0.0 { normal } else { Some(delta / d) })),
            Side::Unsigned => Some((hit.distance, delta.try_normalize().or(normal))),
            Side::Normal | Side::Reverse => normal.map(|n| {
                let direction = if matches!(self.rule.side, Side::Reverse) { -n } else { n };
                (delta.dot(direction), Some(direction))
            }),
        };
        Some(Sample {
            face: hit.anchor.face,
            directed,
        })
    }

    pub(crate) fn shift(&self, p: Vec3) -> Vec3 {
        self.shift_to(p, self.rule.clearance)
    }

    pub(crate) fn shift_to(&self, p: Vec3, clearance: f32) -> Vec3 {
        if let Some((gap, Some(axis))) = self.sample(p).and_then(|s| s.directed) {
            axis * (clearance - gap).max(0.0)
        } else {
            Vec3::ZERO
        }
    }

    pub(crate) fn faces(&self) -> kata_model::Column<[u32; 3]> {
        let selection = self.rule.region.as_ref().map(|r| &self.mesh.regions[r]);
        selection.map_or_else(
            || self.mesh.indices.clone(),
            |ids| ids.iter().map(|&i| self.mesh.indices[i as usize]).collect(),
        )
    }

    fn inspect(&self, target: &kata_lib::intersect::Surface, mesh: &Mesh) -> Gap {
        let selection = self.rule.region.as_ref().map(|r| &self.mesh.regions[r]);
        let other = surface(&self.mesh.positions, &self.faces()).expect("projector has triangles");
        let hits = intersecting_faces(target, &other, 0.0).crossing;
        let mut report = Gap {
            part: self.rule.part.clone(),
            crossings: hits.len(),
            first: hits
                .first()
                .map(|&[a, b]| [a, selection.map_or(b, |ids| ids[b as usize])]),
            tested: 0,
            unknown: 0,
            excluded: 0,
            below: 0,
            worst: None,
        };
        let vertices = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| (Some(i), None, Vec3::from(p)));
        let centers = mesh.indices.iter().enumerate().map(|(i, &face)| {
            let [a, b, c] = face.map(|j| Vec3::from(mesh.positions[j as usize]));
            (None, Some(i), (a + b + c) / 3.0)
        });
        for (vertex, face, p) in vertices.chain(centers) {
            let Some(hit) = self.sample(p) else {
                report.excluded += 1;
                continue;
            };
            let Some((d, _)) = hit.directed else {
                report.unknown += 1;
                continue;
            };
            report.tested += 1;
            report.below += usize::from(d < self.rule.clearance);
            if report.worst.as_ref().is_none_or(|w| d < w.gap_m) {
                report.worst = Some(Location {
                    vertex,
                    face,
                    other_face: hit.face,
                    gap_m: d,
                    point: p.to_array(),
                });
            }
        }
        report
    }

    fn inspect_report(
        &self,
        target: &kata_lib::intersect::Surface,
        mesh: &Mesh,
        point_ids: &[u64],
        mesh_face_id: impl Fn(usize) -> u64,
    ) -> ContactReport {
        let selection = self.rule.region.as_ref().map(|r| &self.mesh.regions[r]);
        let other_face_ids = self.mesh.face_keys();
        let other_tri_to_poly = self.mesh.triangle_polygons();
        let other_face_id = |tri: usize| other_face_ids[other_tri_to_poly[tri] as usize];
        let other = surface(&self.mesh.positions, &self.faces()).expect("projector has triangles");
        let hits = intersecting_faces(target, &other, 0.0).crossing;
        let mut report = ContactReport {
            part: self.rule.part.clone(),
            crossings: hits.len(),
            first: hits.first().map(|&[a, b]| {
                let orig_b = selection.map_or(b, |ids| ids[b as usize]);
                [mesh_face_id(a as usize), other_face_id(orig_b as usize)]
            }),
            tested: 0,
            unknown: 0,
            excluded: 0,
            below: 0,
            worst: None,
        };
        let vertices = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| (Some(point_ids[i]), None, Vec3::from(p)));
        let centers = mesh.indices.iter().enumerate().map(|(i, &face)| {
            let [a, b, c] = face.map(|j| Vec3::from(mesh.positions[j as usize]));
            (None, Some(mesh_face_id(i)), (a + b + c) / 3.0)
        });
        for (point_id, face_id, p) in vertices.chain(centers) {
            let Some(hit) = self.sample(p) else {
                report.excluded += 1;
                continue;
            };
            let Some((d, _)) = hit.directed else {
                report.unknown += 1;
                continue;
            };
            report.tested += 1;
            report.below += usize::from(d < self.rule.clearance);
            if report.worst.as_ref().is_none_or(|w| d < w.gap_m) {
                report.worst = Some(ContactLocation {
                    point_id,
                    face_id,
                    other_face_id: other_face_id(hit.face as usize),
                    gap_m: d,
                    point: p.to_array(),
                });
            }
        }
        report
    }
}

struct Sample {
    face: u32,
    directed: Option<(f32, Option<Vec3>)>,
}

#[derive(Serialize)]
struct Location {
    vertex: Option<usize>,
    face: Option<usize>,
    other_face: u32,
    gap_m: f32,
    point: [f32; 3],
}

#[derive(Serialize)]
struct Gap {
    part: SemanticPath,
    tested: usize,
    unknown: usize,
    excluded: usize,
    below: usize,
    worst: Option<Location>,
    crossings: usize,
    first: Option<[u32; 2]>,
}

#[derive(Serialize, Default)]
pub(crate) struct Strain {
    p95: Option<f64>,
    max: Option<f64>,
    pub(crate) face: Option<usize>,
    degenerate: usize,
}

pub(crate) fn strain(rest: &[[f32; 3]], mesh: &Mesh, faces: impl Iterator<Item = usize>) -> Strain {
    let mut out = Strain::default();
    let mut values = Vec::new();
    for i in faces {
        let Some(stretches) = kata_lib::mesh::principal_stretches(mesh.indices[i], rest, &mesh.positions) else {
            out.degenerate += 1;
            continue;
        };
        for stretch in stretches {
            let error = (stretch - 1.).abs();
            values.push(error);
            if out.max.is_none_or(|v| error > v) {
                out.max = Some(error);
                out.face = Some(i);
            }
        }
    }
    values.sort_by(f64::total_cmp);
    out.p95 = values.get((values.len() * 95).div_ceil(100).saturating_sub(1)).copied();
    out
}

#[derive(Serialize)]
pub struct Review {
    strain: Strain,
    self_crossings: usize,
    first_self: Option<[u32; 2]>,
    contacts: Vec<Gap>,
}

impl Review {
    #[must_use]
    pub fn unresolved(&self) -> bool {
        self.strain.degenerate > 0
            || self.self_crossings > 0
            || self
                .contacts
                .iter()
                .any(|g| g.crossings + g.below + g.unknown > 0 || g.tested == 0)
    }
}

pub fn review(rest: &Mesh, mesh: &Mesh, colliders: &[Collider]) -> Result<Review, String> {
    let target = surface(&mesh.positions, &mesh.indices).ok_or("need a part with triangles")?;
    let hits = self_intersecting_faces(&target, 0.0).crossing;
    Ok(Review {
        strain: strain(&rest.positions, mesh, 0..rest.indices.len()),
        self_crossings: hits.len(),
        first_self: hits.first().copied(),
        contacts: colliders.iter().map(|c| c.inspect(&target, mesh)).collect(),
    })
}

#[derive(Serialize)]
pub struct ContactLocation {
    pub point_id: Option<u64>,
    pub face_id: Option<u64>,
    pub other_face_id: u64,
    pub gap_m: f32,
    pub point: [f32; 3],
}

#[derive(Serialize)]
pub struct ContactReport {
    pub part: SemanticPath,
    pub tested: usize,
    pub unknown: usize,
    pub excluded: usize,
    pub below: usize,
    pub worst: Option<ContactLocation>,
    pub crossings: usize,
    pub first: Option<[u64; 2]>,
}

#[derive(Serialize)]
pub struct StrainReport {
    pub p95: Option<f64>,
    pub max: Option<f64>,
    pub face_id: Option<u64>,
    pub degenerate: usize,
}

#[derive(Serialize)]
pub struct ReviewReport {
    pub strain: StrainReport,
    pub self_crossings: usize,
    pub first_self: Option<[u64; 2]>,
    pub contacts: Vec<ContactReport>,
    pub unresolved: bool,
}

pub fn review_report(rest: &Mesh, mesh: &Mesh, colliders: &[Collider]) -> Result<ReviewReport, String> {
    if rest.positions.len() != mesh.positions.len() || rest.indices != mesh.indices {
        return Err("rest and geometry must have matching topology".into());
    }
    let target = surface(&mesh.positions, &mesh.indices).ok_or("need a part with triangles")?;
    let point_ids = mesh.point_keys();
    let face_ids = mesh.face_keys();
    let tri_to_poly = mesh.triangle_polygons();
    let mesh_face_id = |tri: usize| face_ids[tri_to_poly[tri] as usize];
    let hits = self_intersecting_faces(&target, 0.0).crossing;
    let raw_strain = strain(&rest.positions, mesh, 0..rest.indices.len());
    let strain_report = StrainReport {
        p95: raw_strain.p95,
        max: raw_strain.max,
        face_id: raw_strain.face.map(mesh_face_id),
        degenerate: raw_strain.degenerate,
    };
    let contacts: Vec<_> = colliders
        .iter()
        .map(|c| c.inspect_report(&target, mesh, &point_ids, mesh_face_id))
        .collect();
    let unresolved = strain_report.degenerate > 0
        || !hits.is_empty()
        || contacts
            .iter()
            .any(|g| g.crossings + g.below + g.unknown > 0 || g.tested == 0);
    Ok(ReviewReport {
        strain: strain_report,
        self_crossings: hits.len(),
        first_self: hits
            .first()
            .map(|&[a, b]| [mesh_face_id(a as usize), mesh_face_id(b as usize)]),
        contacts,
        unresolved,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solve {
    pub contacts: Vec<Contact>,
    pub iterations: u32,
    initial: Option<Vec<[f32; 3]>>,
    #[serde(default)]
    centroids: bool,
    #[serde(default = "weld")]
    weld: bool,
    pub mobility: Option<Profile>,
    #[serde(default = "full")]
    stretch: f32,
    #[serde(default)]
    bend: f32,
    #[serde(default)]
    tether: f32,
}

const fn weld() -> bool {
    true
}

const fn full() -> f32 {
    1.0
}

struct Constraint {
    pair: [usize; 2],
    length: f32,
    stiffness: f32,
}

fn constraints(rest: &Mesh, twin: &[u32], solve: &Solve) -> Vec<Constraint> {
    let mut edges = Opposites::default();
    let mut constraints = Vec::new();
    let mut link = |i: usize, j: usize, stiffness| {
        let length = Vec3::from(rest.positions[i]).distance(rest.positions[j].into());
        constraints.push(Constraint {
            pair: [i, j],
            length,
            stiffness,
        });
    };
    for face in rest.indices.iter() {
        for ([u, v, opposite], shared) in edges.corners(face.map(|i| twin[i as usize] as usize)) {
            if let Some(other) = shared {
                if solve.bend > 0.0 {
                    link(other, opposite, solve.bend);
                }
            } else {
                link(u, v, solve.stretch);
            }
        }
    }
    constraints
}

/// Position based projection. Weld equal rest positions while solving so that
/// split UVs cannot open a seam. Use the least mobile copy at a junction.
pub fn settle(rest: &Mesh, mesh: &Mesh, colliders: &[Collider], solve: &Solve) -> Result<Mesh, String> {
    let twin = if solve.weld {
        position_remap(&rest.positions)
    } else {
        (0..).take(rest.positions.len()).collect()
    };
    let mut mass = solve
        .mobility
        .as_ref()
        .unwrap_or(&Profile::Constant(1.0))
        .values("mobility", twin.len())?;
    if mass
        .iter()
        .chain([&solve.stretch, &solve.bend, &solve.tether])
        .any(|v| !(0.0..=1.0).contains(v))
    {
        return Err("mobility, stretch, bend and tether are fractions in [0,1]".into());
    }
    for (i, &j) in twin.iter().enumerate() {
        mass[j as usize] = mass[i].min(mass[j as usize]);
    }
    let links = constraints(rest, &twin, solve);
    let start = solve.initial.as_deref().unwrap_or(&mesh.positions);
    if start.len() != twin.len() {
        return Err(format!("initial needs {} positions", twin.len()));
    }
    let mut points: Vec<_> = start.iter().copied().map(Vec3::from).collect();
    for (i, p) in points.iter_mut().enumerate() {
        if mass[twin[i] as usize] == 0.0 {
            let leader = twin[i] as usize;
            if Vec3::from(mesh.positions[i]) != Vec3::from(mesh.positions[leader]) {
                return Err(format!(
                    "pinned vertices {i} and {leader} separate in this pose, set weld to false or match their skin"
                ));
            }
            *p = mesh.positions[i].into();
        }
    }
    for _ in 0..solve.iterations {
        for link in &links {
            let [a, b] = link.pair;
            let delta = points[b] - points[a];
            let weight = mass[a] + mass[b];
            if weight > 0.0
                && let Some(axis) = delta.try_normalize()
            {
                let shift = (delta - axis * link.length) * (link.stiffness / weight);
                points[a] += mass[a] * shift;
                points[b] -= mass[b] * shift;
            }
        }
        if solve.centroids {
            for face in mesh.indices.iter() {
                let ids = face.map(|i| twin[i as usize] as usize);
                let weight = ids.map(|i| mass[i]).iter().sum::<f32>();
                if weight == 0.0 {
                    continue;
                }
                for c in colliders {
                    let center = ids.map(|i| points[i]).iter().sum::<Vec3>() / 3.0;
                    let shift = c.shift(center);
                    for i in ids {
                        points[i] += shift * (3.0 * mass[i] / weight);
                    }
                }
            }
        }
        for (i, p) in points.iter_mut().enumerate() {
            if mass[i] == 0.0 || twin[i] as usize != i {
                continue;
            }
            *p = p.lerp(mesh.positions[i].into(), solve.tether);
            for c in colliders {
                *p += c.shift(*p) * mass[i];
            }
        }
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err("non-finite solve, check initial positions and contact distances".into());
    }
    Ok(Mesh {
        positions: twin.iter().map(|&i| points[i as usize].to_array()).collect(),
        ..mesh.clone()
    })
}
