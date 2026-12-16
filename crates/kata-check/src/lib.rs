use std::collections::{BTreeMap, BTreeSet};

pub use kata_kernel::Pose;
use kata_kernel::{PoseError, carry, evaluate, resolve, world_matrices};
use kata_lib::intersect::{Hits, intersecting_faces, self_intersecting_faces, surface};
use kata_model::{AllowedContact, Column, Mapping, Mesh, PartTree, Relations, RigidAttachment, SemanticPath};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const POSES_SCHEMA: u32 = 2;
pub const REPORT_SCHEMA: u32 = 3;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseSet {
    /// Left out, the schema this Kata reads.
    #[serde(default = "poses_schema")]
    pub schema: u32,
    pub poses: Vec<Pose>,
}

const fn poses_schema() -> u32 {
    POSES_SCHEMA
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("pose set schema is {0}; this Kata reads schema {POSES_SCHEMA}")]
    Schema(u32),
    #[error("pose {0} appears twice; pose names must be unique")]
    Duplicate(String),
    #[error("{0}")]
    Turn(PoseError),
    #[error(
        "the baseline report is schema {0}; this Kata compares schema {REPORT_SCHEMA}: pass the baseline character \
         itself (baseline=character, or --baseline=model file) to compare against it"
    )]
    BaselineSchema(u32),
    #[error(
        "the baseline report lists only part of its issues ({0} left out): pass the baseline character itself \
         (baseline=character, or --baseline=model file) to compare against it, or a report made with top 0"
    )]
    BaselineOmits(usize),
}

/// What the check reads from data rather than code.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// Crossings no deeper than this apart are touch.
    pub touch: f32,
    /// Source ops whose parts overlap themselves by construction, so crossings within one such part are contact.
    pub self_contact: Vec<String>,
    /// Severity measures, most important first, by which issues of one class rank.
    pub rank: Vec<Measure>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    Visible,
    Size,
    Poses,
    Count,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub schema: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<SemanticPath>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub problems: usize,
    pub defaults: Vec<String>,
    pub inputs: Inputs,
    pub totals: Totals,
    /// Findings grouped by kind, part pair and region over all poses, worst first.
    pub issues: Vec<Issue>,
    /// Issues left out of `issues` by the caller's limit.
    #[serde(default)]
    pub omitted: usize,
    /// Every finding with its faces; empty unless detail was asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<Finding>,
    pub coverage: Coverage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<Delta>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inputs {
    pub poses: String,
    pub mapping: Option<String>,
    pub relations: String,
    #[serde(default)]
    pub touch: f32,
    /// The fingerprint of the character checked; reports from before it carry none.
    #[serde(default)]
    pub character: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Intersection,
    Contact,
    Touch,
    Detached,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub pose: String,
    pub kind: Kind,
    pub a: Site,
    pub b: Site,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    pub count: usize,
    pub size: f32,
    pub at: [f32; 3],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub findings: BTreeMap<Kind, usize>,
    pub issues: BTreeMap<Kind, usize>,
}

impl Totals {
    #[must_use]
    pub fn problem_issues(&self) -> usize {
        PROBLEMS.iter().filter_map(|kind| self.issues.get(kind)).sum()
    }
}

/// The findings of one kind between one part pair (and region) over every pose, with the measures to rank them by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Issue {
    pub kind: Kind,
    pub a: Site,
    pub b: Site,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Faces (or moved vertices) per pose where it occurs.
    pub poses: BTreeMap<String, usize>,
    /// The pose with the most, and its count, extent in meters and point.
    pub worst: String,
    pub count: usize,
    pub size: f32,
    pub at: [f32; 3],
    /// Count in the pose with no turns, expressions or morphs, when that pose was checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest: Option<usize>,
    /// Pixels of the faces involved seen in the views `triage` rendered, most over poses and views.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct IssueRow {
    pub kind: Kind,
    pub a: String,
    pub a_regions: String,
    pub a_joints: String,
    pub b: String,
    pub b_regions: String,
    pub b_joints: String,
    pub region: String,
    pub poses: usize,
    pub worst: String,
    pub count: usize,
    pub size: f32,
    pub rest: Option<usize>,
    pub visible: Option<usize>,
}

impl Issue {
    #[must_use]
    pub fn row(&self) -> IssueRow {
        IssueRow {
            kind: self.kind,
            a: self.a.path.clone(),
            a_regions: self.a.regions.join(" "),
            a_joints: self.a.joints.join(" "),
            b: self.b.path.clone(),
            b_regions: self.b.regions.join(" "),
            b_joints: self.b.joints.join(" "),
            region: self.region.clone().unwrap_or_default(),
            poses: self.poses.len(),
            worst: self.worst.clone(),
            count: self.count,
            size: self.size,
            rest: self.rest,
            visible: self.visible,
        }
    }

    fn measure(&self, measure: Measure) -> f64 {
        let float = |n: usize| f64::from(u32::try_from(n).unwrap_or(u32::MAX));
        match measure {
            Measure::Visible => float(self.visible.unwrap_or_default()),
            Measure::Size => f64::from(self.size),
            Measure::Poses => float(self.poses.len()),
            Measure::Count => float(self.count),
        }
    }
}

/// Orders issues: problems before the rest, then by each measure in turn, then by name.
pub fn rank(issues: &mut [Issue], order: &[Measure]) {
    issues.sort_by(|a, b| {
        let class = |issue: &Issue| PROBLEMS.contains(&issue.kind);
        class(b)
            .cmp(&class(a))
            .then_with(|| {
                order
                    .iter()
                    .map(|&measure| b.measure(measure).total_cmp(&a.measure(measure)))
                    .find(|ordering| ordering.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| (a.kind, &a.a.path, &a.b.path, &a.region).cmp(&(b.kind, &b.a.path, &b.b.path, &b.region)))
    });
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Site {
    pub path: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub faces: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub pose: String,
    pub kind: Kind,
    pub a: String,
    pub a_faces: String,
    pub a_regions: String,
    pub a_joints: String,
    pub b: String,
    pub b_faces: String,
    pub b_regions: String,
    pub b_joints: String,
    pub region: String,
    pub count: usize,
    pub size: f32,
    pub at_x: f32,
    pub at_y: f32,
    pub at_z: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Coverage {
    pub poses: Vec<String>,
    pub skipped_poses: Vec<Skip>,
    pub parts: Vec<SemanticPath>,
    pub skipped_parts: Vec<Skip>,
    pub part_pairs: usize,
    #[serde(default)]
    pub self_checks: usize,
    /// The pose with no turns, expressions or morphs, which issues compare their count with.
    #[serde(default)]
    pub neutral: Option<String>,
    pub unturned_joints: Vec<String>,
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
    pub changed_inputs: Vec<String>,
    /// Issues that grew, problems only.
    pub increased: usize,
    pub decreased: usize,
    pub touch_increased: usize,
    pub touch_decreased: usize,
    pub changes: Vec<Change>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    pub kind: Kind,
    pub a: String,
    pub b: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Counts summed over the poses both reports checked.
    pub before: usize,
    pub after: usize,
    /// Those poses where the count differs.
    pub poses: Vec<String>,
}

impl Finding {
    #[must_use]
    pub fn row(&self) -> Row {
        let words = |items: &[String]| items.join(" ");
        let faces = |ranges: &[[u32; 2]]| {
            ranges
                .iter()
                .map(|&[first, last]| {
                    if first == last {
                        first.to_string()
                    } else {
                        format!("{first}-{last}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        Row {
            pose: self.pose.clone(),
            kind: self.kind,
            a: self.a.path.clone(),
            a_faces: faces(&self.a.faces),
            a_regions: self.a.regions.join(" "),
            a_joints: words(&self.a.joints),
            b: self.b.path.clone(),
            b_faces: faces(&self.b.faces),
            b_regions: self.b.regions.join(" "),
            b_joints: words(&self.b.joints),
            region: self.region.clone().unwrap_or_default(),
            count: self.count,
            size: self.size,
            at_x: self.at[0],
            at_y: self.at[1],
            at_z: self.at[2],
        }
    }
}

pub fn check(
    tree: &PartTree,
    poses: &PoseSet,
    mapping: Option<&Mapping>,
    relations: &Relations,
    limits: &Limits,
    baseline: Option<&Report>,
) -> Result<Report, Error> {
    if poses.schema != POSES_SCHEMA {
        return Err(Error::Schema(poses.schema));
    }
    if let Some(found) = baseline
        .map(|baseline| baseline.schema)
        .filter(|&found| found != REPORT_SCHEMA)
    {
        return Err(Error::BaselineSchema(found));
    }
    if let Some(omitted) = baseline.map(|baseline| baseline.omitted).filter(|&omitted| omitted > 0) {
        return Err(Error::BaselineOmits(omitted));
    }
    let mut names = BTreeSet::new();
    if let Some(pose) = poses.poses.iter().find(|pose| !names.insert(&pose.name)) {
        return Err(Error::Duplicate(pose.name.clone()));
    }
    let joints = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
    let (parts, empty): (Vec<_>, Vec<_>) = tree.parts.iter().partition(|(_, mesh)| !mesh.indices.is_empty());
    let (used, skipped_relations) = usable(tree, &parts, joints, relations);
    let mut coverage = Coverage {
        parts: parts.iter().map(|(path, _)| (*path).clone()).collect(),
        skipped_parts: empty.iter().map(|(path, _)| skip(path, "has no faces")).collect(),
        part_pairs: parts.len() * parts.len().saturating_sub(1) / 2,
        self_checks: parts.len(),
        skipped_relations,
        ..Coverage::default()
    };
    let mut findings = Vec::new();
    let mut turned = BTreeSet::new();
    for spec in &poses.poses {
        let (pose, now, shaped) = match states(tree, spec, mapping) {
            Ok(states) => states,
            Err(error @ PoseError::Turn { .. }) => return Err(Error::Turn(error)),
            Err(error) => {
                coverage.skipped_poses.push(skip(&spec.name, &error.to_string()));
                continue;
            }
        };
        findings.extend(intersections(
            tree,
            &parts,
            &now,
            &used.allowed_contacts,
            limits,
            &spec.name,
        ));
        findings.extend(
            used.rigid_attachments
                .iter()
                .filter_map(|attachment| detached(tree, attachment, &shaped, &now, &spec.name)),
        );
        turned.extend(pose.joints.into_keys());
        coverage.poses.push(spec.name.clone());
    }
    coverage.neutral = neutral(poses, &coverage.poses);
    coverage.unturned_joints = joints
        .iter()
        .filter(|joint| !turned.contains(*joint))
        .cloned()
        .collect();
    coverage.relations = used;
    let defaults = mapping
        .is_none()
        .then(|| "no mapping given: poses that name standard joints or expressions are skipped".to_owned())
        .into_iter()
        .collect();
    let inputs = Inputs {
        poses: digest(poses),
        mapping: mapping.map(digest),
        relations: digest(relations),
        touch: limits.touch,
        character: None,
    };
    let issues = issues(&findings, coverage.neutral.as_deref(), &limits.rank);
    let delta = baseline.map(|baseline| delta(&issues, &coverage, &inputs, baseline));
    let totals = totals(&findings, &issues);
    Ok(Report {
        schema: REPORT_SCHEMA,
        pending: Vec::new(),
        warnings: Vec::new(),
        problems: findings
            .iter()
            .filter(|finding| PROBLEMS.contains(&finding.kind))
            .count(),
        defaults,
        inputs,
        totals,
        issues,
        omitted: 0,
        findings,
        coverage,
        delta,
    })
}

/// The pose with no turns, expressions or morphs, if it was checked.
fn neutral(poses: &PoseSet, checked: &[String]) -> Option<String> {
    poses
        .poses
        .iter()
        .find(|pose| {
            pose.bones.is_empty() && pose.joints.is_empty() && pose.expressions.is_empty() && pose.morphs.is_empty()
        })
        .map(|pose| pose.name.clone())
        .filter(|name| checked.contains(name))
}

fn totals(findings: &[Finding], issues: &[Issue]) -> Totals {
    let tally = |kinds: Vec<Kind>| {
        kinds.into_iter().fold(BTreeMap::new(), |mut tally, kind| {
            *tally.entry(kind).or_default() += 1;
            tally
        })
    };
    Totals {
        findings: tally(findings.iter().map(|finding| finding.kind).collect()),
        issues: tally(issues.iter().map(|issue| issue.kind).collect()),
    }
}

fn usable(
    tree: &PartTree,
    parts: &[(&SemanticPath, &Mesh)],
    joints: &[String],
    relations: &Relations,
) -> (Relations, Vec<Skip>) {
    let names_part = |prefix: &SemanticPath| parts.iter().any(|(path, _)| path.is_within(prefix));
    let (contacts, stray): (Vec<&AllowedContact>, Vec<_>) = relations
        .allowed_contacts
        .iter()
        .partition(|contact| names_part(&contact.a) && names_part(&contact.b));
    let (attachments, unresolved): (Vec<&RigidAttachment>, Vec<_>) =
        relations.rigid_attachments.iter().partition(|attachment| {
            tree.parts.get(&attachment.part).is_some_and(|mesh| {
                attachment
                    .region
                    .as_ref()
                    .is_none_or(|region| mesh.regions.get(region).is_some_and(|faces| !faces.is_empty()))
            }) && joints.contains(&attachment.joint)
        });
    let skipped = stray
        .iter()
        .map(|contact| {
            skip(
                &format!("allowed contact of {} and {}", contact.a, contact.b),
                "names no part with faces",
            )
        })
        .chain(unresolved.iter().map(|attachment| {
            skip(
                &format!("{RIGID} of {} to {}", attachment.part, attachment.joint),
                "the character lacks this part or joint, or the region is missing or empty",
            )
        }))
        .collect();
    let used = Relations {
        allowed_contacts: contacts.into_iter().cloned().collect(),
        rigid_attachments: attachments.into_iter().cloned().collect(),
        ..Relations::default()
    };
    (used, skipped)
}

fn states(tree: &PartTree, spec: &Pose, mapping: Option<&Mapping>) -> Result<(Pose, Evaluated, Evaluated), PoseError> {
    let pose = resolve(spec, mapping)?;
    let shape = Pose {
        morphs: pose.morphs.clone(),
        ..Pose::default()
    };
    let now = Evaluated::of(&kata_kernel::pose(tree, &pose, None)?);
    let shaped = Evaluated::of(&kata_kernel::pose(tree, &shape, None)?);
    Ok((pose, now, shaped))
}

fn digest(value: &impl Serialize) -> String {
    fingerprint([serde_json::to_vec(value).expect("inputs serialize").as_slice()])
}

/// FNV-1a over the bytes of every chunk, as 16 hex digits.
pub fn fingerprint<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> String {
    let hash = chunks
        .into_iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{hash:016x}")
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
    contacts: &[AllowedContact],
    limits: &Limits,
    pose: &str,
) -> Vec<Finding> {
    let surfaces: Vec<_> = parts
        .par_iter()
        .map(|(path, mesh)| surface(&posed.positions[*path], &mesh.indices).expect("parts with faces"))
        .collect();
    let pairs: Vec<_> = (0..parts.len())
        .flat_map(|a| (a..parts.len()).map(move |b| (a, b)))
        .collect();
    pairs
        .into_par_iter()
        .flat_map_iter(|(a, b)| {
            let Hits { crossing, touching } = if a == b {
                self_intersecting_faces(&surfaces[a], limits.touch)
            } else {
                intersecting_faces(&surfaces[a], &surfaces[b], limits.touch)
            };
            let ((a_path, _), (b_path, _)) = (parts[a], parts[b]);
            let allowed = (a == b
                && parts[a]
                    .1
                    .top()
                    .is_some_and(|step| limits.self_contact.contains(&step.op)))
                || contacts.iter().any(|contact| {
                    let within = |path: &SemanticPath, prefix| path.is_within(prefix);
                    (within(a_path, &contact.a) && within(b_path, &contact.b))
                        || (within(a_path, &contact.b) && within(b_path, &contact.a))
                });
            let crossed = if allowed { Kind::Contact } else { Kind::Intersection };
            [(crossed, crossing), (Kind::Touch, touching)]
                .into_iter()
                .filter(|(_, hits)| !hits.is_empty())
                .map(move |(kind, hits)| located(tree, posed, [parts[a], parts[b]], &hits, kind, pose))
        })
        .collect()
}

fn located(
    tree: &PartTree,
    posed: &Evaluated,
    [(a_path, a_mesh), (b_path, b_mesh)]: [(&SemanticPath, &Mesh); 2],
    hits: &[[u32; 2]],
    kind: Kind,
    pose: &str,
) -> Finding {
    let a_faces: BTreeSet<u32> = hits.iter().map(|hit| hit[0]).collect();
    let b_faces: BTreeSet<u32> = hits.iter().map(|hit| hit[1]).collect();
    let corners: Vec<[f32; 3]> = corners(&posed.positions[a_path], a_mesh, &a_faces)
        .chain(corners(&posed.positions[b_path], b_mesh, &b_faces))
        .collect();
    Finding {
        pose: pose.into(),
        kind,
        a: site(tree, a_path, &a_faces),
        b: site(tree, b_path, &b_faces),
        region: None,
        count: hits.len(),
        size: diagonal(kata_model::bounds(corners.iter().copied())),
        at: mean(&corners),
    }
}

fn detached(
    tree: &PartTree,
    attachment: &RigidAttachment,
    shaped: &Evaluated,
    posed: &Evaluated,
    pose: &str,
) -> Option<Finding> {
    let skeleton = tree.skeleton.as_ref().expect("attachments resolve to joints");
    let joint = skeleton.index(&attachment.joint).expect("resolved joint");
    let expected = carry(
        &shaped.positions[&attachment.part],
        &shaped.joints[joint],
        &posed.joints[joint],
    );
    let actual = &posed.positions[&attachment.part];
    let mesh = &tree.parts[&attachment.part];
    let scope: BTreeSet<u32> = attachment.region.as_ref().map_or_else(
        || (0..u32::try_from(actual.len()).expect("vertex counts fit u32")).collect(),
        |region| mesh.face_vertices(&mesh.regions[region]),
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
        region: attachment.region.clone(),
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
        path: path.to_string(),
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

/// The issues of findings, ranked.
#[must_use]
pub fn issues(findings: &[Finding], neutral: Option<&str>, order: &[Measure]) -> Vec<Issue> {
    let mut grouped: BTreeMap<_, Issue> = BTreeMap::new();
    for finding in findings {
        let issue = grouped
            .entry((finding.kind, &finding.a.path, &finding.b.path, &finding.region))
            .or_insert_with(|| Issue {
                kind: finding.kind,
                a: Site {
                    faces: Vec::new(),
                    ..finding.a.clone()
                },
                b: Site {
                    faces: Vec::new(),
                    ..finding.b.clone()
                },
                region: finding.region.clone(),
                poses: BTreeMap::new(),
                worst: finding.pose.clone(),
                count: 0,
                size: 0.0,
                at: finding.at,
                rest: None,
                visible: None,
            });
        *issue.poses.entry(finding.pose.clone()).or_default() += finding.count;
        for (known, found) in [(&mut issue.a, &finding.a), (&mut issue.b, &finding.b)] {
            union(&mut known.regions, &found.regions);
            union(&mut known.joints, &found.joints);
        }
        issue.size = issue.size.max(finding.size);
        if issue.poses[&finding.pose] > issue.count {
            issue.count = issue.poses[&finding.pose];
            issue.worst.clone_from(&finding.pose);
            issue.at = finding.at;
        }
    }
    let mut issues: Vec<Issue> = grouped.into_values().collect();
    for issue in &mut issues {
        issue.rest = neutral.map(|pose| issue.poses.get(pose).copied().unwrap_or_default());
    }
    rank(&mut issues, order);
    issues
}

fn union(known: &mut Vec<String>, found: &[String]) {
    for name in found {
        if !known.contains(name) {
            known.push(name.clone());
        }
    }
}

fn delta(issues: &[Issue], coverage: &Coverage, inputs: &Inputs, baseline: &Report) -> Delta {
    let poses: Vec<String> = coverage
        .poses
        .iter()
        .filter(|pose| baseline.coverage.poses.contains(pose))
        .cloned()
        .collect();
    let by_key = |issues: &'_ [Issue]| -> BTreeMap<_, BTreeMap<String, usize>> {
        issues
            .iter()
            .map(|issue| {
                let counts = issue
                    .poses
                    .iter()
                    .filter(|(pose, _)| poses.contains(pose))
                    .map(|(pose, &count)| (pose.clone(), count))
                    .collect();
                (
                    (
                        issue.kind,
                        issue.a.path.clone(),
                        issue.b.path.clone(),
                        issue.region.clone(),
                    ),
                    counts,
                )
            })
            .collect()
    };
    let (before, after) = (by_key(&baseline.issues), by_key(issues));
    let none = BTreeMap::new();
    let changes: Vec<Change> = before
        .keys()
        .chain(after.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter_map(|key| {
            let (was, now) = (before.get(key).unwrap_or(&none), after.get(key).unwrap_or(&none));
            let differing: Vec<String> = poses
                .iter()
                .filter(|pose| was.get(*pose) != now.get(*pose))
                .cloned()
                .collect();
            (!differing.is_empty()).then(|| Change {
                kind: key.0,
                a: key.1.clone(),
                b: key.2.clone(),
                region: key.3.clone(),
                before: was.values().sum(),
                after: now.values().sum(),
                poses: differing,
            })
        })
        .collect();
    let was = &baseline.inputs;
    Delta {
        changed_inputs: [
            ("poses", was.poses != inputs.poses),
            ("mapping", was.mapping != inputs.mapping),
            ("relations", was.relations != inputs.relations),
            ("touch", was.touch.to_bits() != inputs.touch.to_bits()),
        ]
        .into_iter()
        .filter(|&(_, changed)| changed)
        .map(|(name, _)| name.to_owned())
        .collect(),
        increased: moved(&changes, PROBLEMS, true),
        decreased: moved(&changes, PROBLEMS, false),
        touch_increased: moved(&changes, &[Kind::Touch], true),
        touch_decreased: moved(&changes, &[Kind::Touch], false),
        poses,
        changes,
    }
}

/// How a skipped rigid attachment is named in coverage; its drift goes unchecked.
pub const RIGID: &str = "rigid attachment";

pub const PROBLEMS: &[Kind] = &[Kind::Intersection, Kind::Detached];

fn moved(changes: &[Change], kinds: &[Kind], up: bool) -> usize {
    changes
        .iter()
        .filter(|change| {
            kinds.contains(&change.kind) && (change.after > change.before) == up && change.after != change.before
        })
        .count()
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
