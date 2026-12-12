use std::collections::{BTreeMap, BTreeSet};

use kata_kernel::{Pose, carry, evaluate, world_matrices};
use kata_lib::intersect::{intersecting_faces, surface};
use kata_model::{Column, Mesh, PartTree, Relations, RigidAttachment, SemanticPath};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const POSES_SCHEMA: u32 = 1;
pub const REPORT_SCHEMA: u32 = 1;
pub const DEFAULT_POSES: &str = include_str!("../poses.json");

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseSet {
    pub schema: u32,
    pub poses: Vec<Pose>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("pose set schema is {0}; this Kata reads schema {POSES_SCHEMA}")]
    Schema(u32),
    #[error("pose {0} appears twice; pose names must be unique")]
    Duplicate(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub schema: u32,
    pub problems: usize,
    pub findings: Vec<Finding>,
    pub coverage: Coverage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<Delta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Intersection,
    Contact,
    Detached,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub pose: String,
    pub kind: Kind,
    pub a: Site,
    pub b: Site,
    pub count: usize,
    pub size: f32,
    pub at: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Site {
    pub path: SemanticPath,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub faces: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<SemanticPath>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Coverage {
    pub poses: Vec<String>,
    pub skipped_poses: Vec<Skip>,
    pub parts: Vec<SemanticPath>,
    pub skipped_parts: Vec<Skip>,
    pub part_pairs: usize,
    pub unturned_joints: Vec<SemanticPath>,
    pub relations: Relations,
    pub skipped_relations: Vec<Skip>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skip {
    pub what: String,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Delta {
    pub poses: Vec<String>,
    pub increased: usize,
    pub decreased: usize,
    pub changes: Vec<Change>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    pub pose: String,
    pub kind: Kind,
    pub a: SemanticPath,
    pub b: SemanticPath,
    pub before: usize,
    pub after: usize,
}

#[must_use]
pub fn default_poses() -> PoseSet {
    serde_json::from_str(DEFAULT_POSES).expect("the bundled pose set parses")
}

pub fn check(
    tree: &PartTree,
    poses: &PoseSet,
    relations: &Relations,
    baseline: Option<&Report>,
) -> Result<Report, Error> {
    if poses.schema != POSES_SCHEMA {
        return Err(Error::Schema(poses.schema));
    }
    let mut names = BTreeSet::new();
    if let Some(pose) = poses.poses.iter().find(|pose| !names.insert(&pose.name)) {
        return Err(Error::Duplicate(pose.name.clone()));
    }
    let joints = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
    let (parts, empty): (Vec<_>, Vec<_>) = tree.parts.iter().partition(|(_, mesh)| !mesh.indices.is_empty());
    let (attachments, unresolved): (Vec<_>, Vec<_>) = relations.rigid_attachments.iter().partition(|attachment| {
        tree.parts.get(&attachment.part).is_some_and(|mesh| {
            attachment
                .region
                .as_ref()
                .is_none_or(|region| mesh.regions.contains_key(region))
        }) && joints.contains(&attachment.joint)
    });
    let mut coverage = Coverage {
        parts: parts.iter().map(|(path, _)| (*path).clone()).collect(),
        skipped_parts: empty.iter().map(|(path, _)| skip(path, "has no faces")).collect(),
        part_pairs: parts.len() * parts.len().saturating_sub(1) / 2,
        relations: Relations {
            rigid_attachments: attachments.iter().map(|&attachment| attachment.clone()).collect(),
            ..relations.clone()
        },
        skipped_relations: unresolved
            .iter()
            .map(|attachment| {
                skip(
                    &format!("rigid attachment of {} to {}", attachment.part, attachment.joint),
                    "the character lacks this part, region or joint",
                )
            })
            .collect(),
        ..Coverage::default()
    };
    let rest = Evaluated::of(tree);
    let mut findings = Vec::new();
    for pose in &poses.poses {
        match kata_kernel::pose(tree, pose) {
            Err(unresolved) => coverage.skipped_poses.push(skip(&pose.name, &unresolved.to_string())),
            Ok(turned) => {
                let now = Evaluated::of(&turned);
                findings.extend(intersections(tree, &parts, &now, relations, &pose.name));
                findings.extend(
                    attachments
                        .iter()
                        .filter_map(|attachment| detached(tree, attachment, &rest, &now, &pose.name)),
                );
                coverage.poses.push(pose.name.clone());
            }
        }
    }
    let checked: Vec<_> = poses
        .poses
        .iter()
        .filter(|pose| coverage.poses.contains(&pose.name))
        .collect();
    coverage.unturned_joints = joints
        .iter()
        .filter(|joint| !checked.iter().any(|pose| pose.joints.contains_key(*joint)))
        .cloned()
        .collect();
    let delta = baseline.map(|baseline| delta(&findings, &coverage, baseline));
    Ok(Report {
        schema: REPORT_SCHEMA,
        problems: findings.iter().filter(|finding| finding.kind != Kind::Contact).count(),
        findings,
        coverage,
        delta,
    })
}

struct Evaluated {
    positions: BTreeMap<SemanticPath, Column<[f32; 3]>>,
    joints: Column<[[f32; 4]; 4]>,
}

impl Evaluated {
    fn of(tree: &PartTree) -> Self {
        Self {
            positions: evaluate(tree),
            joints: tree.skeleton.as_ref().map_or_default(world_matrices),
        }
    }
}

fn skip(what: &impl ToString, reason: &str) -> Skip {
    Skip {
        what: what.to_string(),
        reason: reason.into(),
    }
}

fn intersections(
    tree: &PartTree,
    parts: &[(&SemanticPath, &Mesh)],
    posed: &Evaluated,
    relations: &Relations,
    pose: &str,
) -> Vec<Finding> {
    let surfaces: Vec<_> = parts
        .par_iter()
        .map(|(path, mesh)| {
            let positions = &posed.positions[*path];
            (
                bounds(positions),
                surface(positions, &mesh.indices).expect("parts with faces"),
            )
        })
        .collect();
    let pairs: Vec<_> = (0..parts.len())
        .flat_map(|a| (a + 1..parts.len()).map(move |b| (a, b)))
        .filter(|&(a, b)| overlap(surfaces[a].0, surfaces[b].0))
        .collect();
    pairs
        .into_par_iter()
        .filter_map(|(a, b)| {
            let hits = intersecting_faces(&surfaces[a].1, &surfaces[b].1);
            if hits.is_empty() {
                return None;
            }
            let ((a_path, a_mesh), (b_path, b_mesh)) = (parts[a], parts[b]);
            let a_faces: BTreeSet<u32> = hits.iter().map(|hit| hit[0]).collect();
            let b_faces: BTreeSet<u32> = hits.iter().map(|hit| hit[1]).collect();
            let corners: Vec<[f32; 3]> = corners(&posed.positions[a_path], a_mesh, &a_faces)
                .chain(corners(&posed.positions[b_path], b_mesh, &b_faces))
                .collect();
            let allowed = relations.allowed_contacts.iter().any(|contact| {
                let within = |path: &SemanticPath, prefix| path.is_within(prefix);
                (within(a_path, &contact.a) && within(b_path, &contact.b))
                    || (within(a_path, &contact.b) && within(b_path, &contact.a))
            });
            Some(Finding {
                pose: pose.into(),
                kind: if allowed { Kind::Contact } else { Kind::Intersection },
                a: site(tree, a_path, &a_faces),
                b: site(tree, b_path, &b_faces),
                count: hits.len(),
                size: diagonal(bounds(&corners)),
                at: mean(&corners),
            })
        })
        .collect()
}

fn detached(
    tree: &PartTree,
    attachment: &RigidAttachment,
    rest: &Evaluated,
    posed: &Evaluated,
    pose: &str,
) -> Option<Finding> {
    let joints = &tree.skeleton.as_ref().expect("attachments resolve to joints").names;
    let joint = joints
        .iter()
        .position(|name| *name == attachment.joint)
        .expect("resolved joint");
    let expected = carry(
        &rest.positions[&attachment.part],
        &rest.joints[joint],
        &posed.joints[joint],
    );
    let actual = &posed.positions[&attachment.part];
    let mesh = &tree.parts[&attachment.part];
    let scope: BTreeSet<u32> = attachment.region.as_ref().map_or_else(
        || (0..u32::try_from(actual.len()).expect("vertex counts fit u32")).collect(),
        |region| {
            mesh.regions[region]
                .iter()
                .flat_map(|&face| mesh.indices[face as usize])
                .collect()
        },
    );
    let drift: Vec<(u32, f32)> = scope
        .into_iter()
        .map(|vertex| (vertex, distance(actual[vertex as usize], expected[vertex as usize])))
        .collect();
    let moved: BTreeSet<u32> = drift
        .iter()
        .filter(|&&(_, drift)| drift > attachment.tolerance)
        .map(|&(vertex, _)| vertex)
        .collect();
    let &(worst, size) = drift.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if moved.is_empty() {
        return None;
    }
    let faces: BTreeSet<u32> = (0..)
        .zip(mesh.indices.iter())
        .filter(|(_, face)| face.iter().any(|vertex| moved.contains(vertex)))
        .map(|(face, _)| face)
        .collect();
    Some(Finding {
        pose: pose.into(),
        kind: Kind::Detached,
        a: site(tree, &attachment.part, &faces),
        b: Site {
            path: attachment.joint.clone(),
            faces: Vec::new(),
            regions: Vec::new(),
            joints: Vec::new(),
        },
        count: moved.len(),
        size,
        at: actual[worst as usize],
    })
}

fn site(tree: &PartTree, path: &SemanticPath, faces: &BTreeSet<u32>) -> Site {
    let mesh = &tree.parts[path];
    let mut ranges: Vec<[u32; 2]> = Vec::new();
    for &face in faces {
        match ranges.last_mut() {
            Some(range) if range[1] + 1 == face => range[1] = face,
            _ => ranges.push([face, face]),
        }
    }
    let mut weights: BTreeMap<u16, f32> = BTreeMap::new();
    if let (Some(joints), Some(skin)) = (&mesh.joints, &mesh.weights) {
        let vertices: BTreeSet<u32> = faces.iter().flat_map(|&face| mesh.indices[face as usize]).collect();
        for vertex in vertices {
            for (&joint, &weight) in joints[vertex as usize].iter().zip(&skin[vertex as usize]) {
                *weights.entry(joint).or_default() += weight;
            }
        }
    }
    let mut ranked: Vec<_> = weights.into_iter().filter(|&(_, weight)| weight > 0.0).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let names = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
    Site {
        path: path.clone(),
        faces: ranges,
        regions: mesh
            .regions
            .iter()
            .filter(|(_, region)| region.iter().any(|face| faces.contains(face)))
            .map(|(name, _)| name.clone())
            .collect(),
        joints: ranked
            .into_iter()
            .map(|(joint, _)| names[usize::from(joint)].clone())
            .collect(),
    }
}

fn delta(findings: &[Finding], coverage: &Coverage, baseline: &Report) -> Delta {
    let poses: Vec<String> = coverage
        .poses
        .iter()
        .filter(|pose| baseline.coverage.poses.contains(pose))
        .cloned()
        .collect();
    let counts = |findings: &[Finding]| -> BTreeMap<(String, Kind, SemanticPath, SemanticPath), usize> {
        findings
            .iter()
            .filter(|finding| poses.contains(&finding.pose))
            .map(|f| ((f.pose.clone(), f.kind, f.a.path.clone(), f.b.path.clone()), f.count))
            .collect()
    };
    let (before, after) = (counts(&baseline.findings), counts(findings));
    let changes: Vec<Change> = before
        .keys()
        .chain(after.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter_map(|key| {
            let (was, now) = (before.get(key).copied(), after.get(key).copied());
            (was != now).then(|| Change {
                pose: key.0.clone(),
                kind: key.1,
                a: key.2.clone(),
                b: key.3.clone(),
                before: was.unwrap_or_default(),
                after: now.unwrap_or_default(),
            })
        })
        .collect();
    Delta {
        increased: changes.iter().filter(|change| change.after > change.before).count(),
        decreased: changes.iter().filter(|change| change.after < change.before).count(),
        poses,
        changes,
    }
}

fn corners<'a>(
    positions: &'a [[f32; 3]],
    mesh: &'a Mesh,
    faces: &'a BTreeSet<u32>,
) -> impl Iterator<Item = [f32; 3]> + 'a {
    faces
        .iter()
        .flat_map(|&face| mesh.indices[face as usize].map(|vertex| positions[vertex as usize]))
}

fn bounds(points: &[[f32; 3]]) -> [[f32; 3]; 2] {
    points
        .iter()
        .fold([[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]], |[low, high], point| {
            [
                std::array::from_fn(|axis| low[axis].min(point[axis])),
                std::array::from_fn(|axis| high[axis].max(point[axis])),
            ]
        })
}

fn overlap(a: [[f32; 3]; 2], b: [[f32; 3]; 2]) -> bool {
    (0..3).all(|axis| a[0][axis] <= b[1][axis] && b[0][axis] <= a[1][axis])
}

fn diagonal([low, high]: [[f32; 3]; 2]) -> f32 {
    distance(low, high)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum::<f32>().sqrt()
}

fn mean(points: &[[f32; 3]]) -> [f32; 3] {
    let (sum, count) = points.iter().fold(([0.0; 3], 0.0), |(sum, count), point| {
        (std::array::from_fn(|axis| sum[axis] + point[axis]), count + 1.0)
    });
    sum.map(|total: f32| total / count)
}
