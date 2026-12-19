//! Describe a loaded character in the Kata standard: joints, parts, regions, landmarks, expressions and rest pose.
mod expressions;
mod joints;
mod landmarks;
mod names;
mod pose;
mod report;
mod roles;

use std::collections::BTreeMap;
use std::sync::Arc;

use kata_kernel::joint_positions;
use kata_model::source::{SourceMap, sources};
use kata_model::standard::standard;
use kata_model::{Mapping, Mesh, MorphBind, PartTree, SemanticPath, Step};
pub use report::{Annotation, Facing, Item, Part, Rest, Status};
use serde_json::json;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Data(String),
    #[error("{0}")]
    Gpu(#[from] kata_gpu::Error),
}

fn candidates() -> Vec<&'static SourceMap> {
    sources().iter().filter(|map| !map.joints.is_empty()).collect()
}

fn source_names() -> Vec<&'static str> {
    candidates().into_iter().map(|map| map.name.as_str()).collect()
}

fn choose(tree: &PartTree, hint: Option<&str>) -> Result<(&'static SourceMap, names::Matcher, report::Source), Error> {
    let standard = standard();
    let maps = candidates();
    let mut scores = BTreeMap::new();
    let mut best: Option<(&SourceMap, names::Matcher, usize)> = None;
    for map in &maps {
        if hint.is_some_and(|hint| hint != map.name) {
            continue;
        }
        let matcher = names::Matcher::new(map, standard)?;
        let score = tree
            .skeleton
            .as_ref()
            .map_or(0, |skeleton| joints::score(skeleton, &matcher, standard));
        scores.insert(map.name.clone(), score);
        if best.as_ref().is_none_or(|&(_, _, top)| score > top) {
            best = Some((map, matcher, score));
        }
    }
    let Some((map, matcher, _)) = best else {
        return Err(Error::Input(format!(
            "no source map {}; source maps: {}",
            hint.unwrap_or_default(),
            source_names().join(", ")
        )));
    };
    Ok((
        map,
        matcher,
        report::Source {
            name: map.name.clone(),
            given: hint.is_some(),
            scores,
        },
    ))
}

pub fn annotate(tree: &PartTree, hint: Option<&str>, rest: bool) -> Result<(PartTree, Annotation), Error> {
    run(tree, hint, rest, true)
}
pub struct Annotated {
    pub parts: BTreeMap<SemanticPath, Mesh>,
    pub skeleton: Option<kata_model::Skeleton>,
    pub mapping: Mapping,
    pub report: Annotation,
}
pub fn annotate_raw(
    parts: BTreeMap<SemanticPath, Mesh>,
    skeleton: Option<kata_model::Skeleton>,
    mapping: Mapping,
    hint: Option<&str>,
    rest: bool,
) -> Result<Annotated, Error> {
    let (tree, report) = run(
        &PartTree {
            parts,
            skeleton,
            mapping,
            ..PartTree::default()
        },
        hint,
        rest,
        false,
    )?;
    Ok(Annotated {
        parts: tree.parts,
        skeleton: tree.skeleton,
        mapping: tree.mapping,
        report,
    })
}
fn run(tree: &PartTree, hint: Option<&str>, rest: bool, record: bool) -> Result<(PartTree, Annotation), Error> {
    let standard = standard();
    let (map, matcher, chosen) = choose(tree, hint)?;
    let (work, normalized) = compacted(tree);
    let mut losses = unknown_joints(tree);
    let joints = work
        .skeleton
        .as_ref()
        .map(|skeleton| joints::map(skeleton, &work, &matcher, map, standard));
    let bones = joints.as_ref().map_or_default(|joints| joints.bones.clone());
    let (work, mut facing) = pose::facing(&work, &bones, standard);
    let context = roles::Context {
        standard,
        map,
        matcher: &matcher,
        joints: joints.as_ref(),
        midline: midline(&work, &bones, standard),
    };
    let classified: Vec<roles::Classified> = work
        .parts
        .iter()
        .map(|(path, mesh)| context.classify(&work, path, mesh))
        .collect();
    let renamed = paths(&classified, &work, standard)?;
    for path in &mut facing.unskinned {
        if let Some(new) = path.parse::<SemanticPath>().ok().and_then(|old| renamed.get(&old)) {
            *path = new.to_string();
        }
    }
    let mut work = renamed_parts(&work, &classified, &renamed, record.then_some(map.name.as_str()));
    rename_relations(&mut work, &renamed, &mut losses);
    let authored = rebound(&tree.mapping.expressions, &renamed);
    let (expressions, expression_items) = expressions::infer(&work, &authored, &matcher, standard);
    let (mut work, rest_report) = if rest {
        pose::rest(&work, &bones, standard)?
    } else {
        let skipped = Rest {
            name: standard.rest.name.clone(),
            ..Rest::default()
        };
        (work, skipped)
    };
    let landmark_items = place_landmarks(&mut work, &classified, &renamed, &bones);
    work.mapping = Mapping { bones, expressions };
    work.standard = Some(standard.version);
    let parts = part_items(&work, classified, &renamed);
    let (joint_items, secondary) = joints.map_or_default(|joints| (joints.items, joints.secondary));
    let summary = [
        ("joints", report::tally(joint_items.iter().map(|item| &item.status))),
        ("parts", report::tally(parts.iter().map(|part| &part.status))),
        (
            "landmarks",
            report::tally(landmark_items.iter().map(|item| &item.status)),
        ),
        (
            "expressions",
            report::tally(expression_items.iter().map(|item| &item.status)),
        ),
    ]
    .into_iter()
    .map(|(name, counts)| (name.to_owned(), counts))
    .collect();
    let annotation = Annotation {
        standard: standard.version,
        source: chosen,
        summary,
        joints: joint_items,
        secondary,
        parts,
        landmarks: landmark_items,
        expressions: expression_items,
        facing,
        rest: rest_report,
        normalized,
        losses,
    };
    Ok((work, annotation))
}

fn compacted(tree: &PartTree) -> (PartTree, Vec<String>) {
    let mut work = tree.clone();
    let (mut parts, mut before, mut after) = (0, 0, 0);
    for mesh in work.parts.values_mut() {
        if let Some(compacted) = pose::compact(mesh) {
            (parts, before, after) = (
                parts + 1,
                before + mesh.positions.len(),
                after + compacted.positions.len(),
            );
            *mesh = compacted;
        }
    }
    let notes = (parts > 0)
        .then(|| {
            format!(
                "dropped vertices no face uses from {parts} parts that shared vertex buffers ({before} -> {after} \
                 vertices); faces, regions and landmarks keep their numbers"
            )
        })
        .into_iter()
        .collect();
    (work, notes)
}

fn unknown_joints(tree: &PartTree) -> Vec<String> {
    let dropped: Vec<String> = tree
        .mapping
        .bones
        .iter()
        .filter(|(_, joint)| {
            tree.skeleton
                .as_ref()
                .is_none_or(|skeleton| !skeleton.names.contains(joint))
        })
        .map(|(name, joint)| format!("{name} -> {joint}"))
        .collect();
    if dropped.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "mapping names joints the skeleton lacks: {}",
        dropped.join(", ")
    )]
}

fn renamed_parts(
    work: &PartTree,
    classified: &[roles::Classified],
    renamed: &BTreeMap<SemanticPath, SemanticPath>,
    source: Option<&str>,
) -> PartTree {
    let parts = classified
        .iter()
        .map(|found| {
            let mesh = &work.parts[&found.from];
            let mut regions = mesh.regions.clone();
            regions.extend(found.regions.clone());
            let new = renamed[&found.from].clone();
            let provenance = source.filter(|_| new != found.from).map(|source| {
                vec![Arc::new(Step::new(
                    "annotate",
                    json!({"from": found.from.as_str(), "source": source}),
                ))]
            });
            let mesh = Mesh {
                regions,
                recipe: provenance.unwrap_or_else(|| mesh.recipe.clone()),
                ..mesh.clone()
            };
            (new, mesh)
        })
        .collect();
    PartTree { parts, ..work.clone() }
}

fn rebound(
    expressions: &BTreeMap<String, Vec<MorphBind>>,
    renamed: &BTreeMap<SemanticPath, SemanticPath>,
) -> BTreeMap<String, Vec<MorphBind>> {
    expressions
        .iter()
        .map(|(name, binds)| {
            let binds = binds
                .iter()
                .filter_map(|bind| {
                    Some(MorphBind {
                        part: renamed.get(&bind.part)?.clone(),
                        ..bind.clone()
                    })
                })
                .collect();
            (name.clone(), binds)
        })
        .collect()
}

fn place_landmarks(
    work: &mut PartTree,
    classified: &[roles::Classified],
    renamed: &BTreeMap<SemanticPath, SemanticPath>,
    bones: &BTreeMap<String, String>,
) -> Vec<Item> {
    let standard = standard();
    let mut marks = landmarks::Landmarks::new(work, bones, standard);
    let mut by_role: BTreeMap<&str, Vec<landmarks::Group>> = BTreeMap::new();
    for found in classified {
        let Some(role) = &found.role else { continue };
        let path = renamed[&found.from].clone();
        let mesh = &work.parts[&path];
        let regions = mesh
            .regions
            .iter()
            .map(|(name, faces)| (name.clone(), faces.to_vec()))
            .collect();
        by_role.entry(role).or_default().push((path, mesh, regions));
    }
    for (role, parts) in &by_role {
        marks.role(role, parts);
    }
    let landmarks::Landmarks { found, items, .. } = marks;
    for (path, anchors) in found {
        if let Some(mesh) = work.parts.get_mut(&path) {
            mesh.landmarks.extend(anchors);
        }
    }
    items
}

fn part_items(
    work: &PartTree,
    classified: Vec<roles::Classified>,
    renamed: &BTreeMap<SemanticPath, SemanticPath>,
) -> Vec<Part> {
    classified
        .into_iter()
        .map(|found| {
            let path = &renamed[&found.from];
            Part {
                regions: work.parts[path].regions.keys().cloned().collect(),
                path: path.to_string(),
                from: found.from.to_string(),
                status: found.status,
                role: found.role,
                confidence: found.confidence,
                evidence: found.evidence,
            }
        })
        .collect()
}

fn midline(tree: &PartTree, bones: &BTreeMap<String, String>, standard: &kata_model::standard::Standard) -> f32 {
    let Some(skeleton) = &tree.skeleton else { return 0.0 };
    let positions = joint_positions(skeleton);
    let root = standard.skeleton.joints.iter().find(|joint| joint.parent.is_none());
    root.and_then(|root| bones.get(&root.name))
        .and_then(|joint| skeleton.index(joint))
        .map_or(0.0, |joint| positions[joint].x)
}

fn paths(
    classified: &[roles::Classified],
    tree: &PartTree,
    standard: &kata_model::standard::Standard,
) -> Result<BTreeMap<SemanticPath, SemanticPath>, Error> {
    let mut groups: BTreeMap<String, Vec<&roles::Classified>> = BTreeMap::new();
    for found in classified {
        groups.entry(found.path(standard)).or_default().push(found);
    }
    let mut renamed = BTreeMap::new();
    for (base, mut members) in groups {
        members.sort_by_key(|found| std::cmp::Reverse(tree.parts[&found.from].indices.len()));
        for (rank, found) in members.into_iter().enumerate() {
            let text = if rank == 0 {
                base.clone()
            } else {
                format!("{base}.{}", rank + 1)
            };
            let path = text.parse().map_err(|error| Error::Data(format!("{error}")))?;
            renamed.insert(found.from.clone(), path);
        }
    }
    Ok(renamed)
}

fn rename_relations(tree: &mut PartTree, renamed: &BTreeMap<SemanticPath, SemanticPath>, losses: &mut Vec<String>) {
    let mut rename = |path: &mut SemanticPath| {
        if let Some(new) = renamed.get(path) {
            path.clone_from(new);
        } else if !tree.parts.keys().any(|part| part.is_within(path)) {
            losses.push(format!(
                "relation names {path}, which no part is at or under after renaming"
            ));
        }
    };
    let relations = &mut tree.relations;
    for contact in &mut relations.allowed_contacts {
        rename(&mut contact.a);
        rename(&mut contact.b);
    }
    for attachment in &mut relations.rigid_attachments {
        rename(&mut attachment.part);
    }
}
