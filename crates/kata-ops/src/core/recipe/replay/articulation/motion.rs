//! Live turns, rest bakes and refits occupy the same order as articulated
//! edits. Apply the skeleton once, and a bake or morph once per affected mesh.
use super::{anchors, rig};
use crate::recipe::replay::{Ran, Replay, members, ordered, timeline};
use crate::{Error, input, typed};
use kata_kernel::{Pose, bake_mesh, matrix, normal_matrices};
use kata_model::{PartTree, SemanticPath, Skeleton, Step};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const LIVE: &str = "pose";
pub const BAKE: &str = "bake_rest_pose";
pub const REPLACE: &str = "with_skeleton";
pub const APPEND: &str = "append_chains";
pub const REFIT: &str = "rig_refit";

pub const fn replay(op: &'static str) -> Replay {
    Replay {
        freeze_error: Some("A rig edit cannot freeze an individual member. Revise the shared input instead."),
        ..Replay::new(op, run).takes(&[])
    }
}

pub fn is_motion(step: &Step) -> bool {
    matches!(step.op.as_str(), LIVE | BAKE | REFIT | REPLACE | APPEND)
}

pub fn install(
    tree: &PartTree,
    value: &mut PartTree,
    op: &str,
    params: Value,
    bake: Option<&PartTree>,
) -> Result<(), Error> {
    let Some((anchor, _)) = tree
        .parts
        .iter()
        .flat_map(|(p, m)| m.recipe.iter().map(move |s| (p, s)))
        .filter(|(_, s)| {
            s.reads.is_empty() && (s.op == crate::recipe::JOINT_POSE || members::is_layout(s) || is_motion(s))
        })
        .max_by_key(|(_, s)| s.order)
    else {
        return Ok(());
    };
    let at = timeline::next(tree);
    let mut paths = BTreeSet::from([anchor.clone()]);
    if op == BAKE {
        paths.extend(
            tree.parts
                .iter()
                .filter(|(_, m)| m.joints.is_some())
                .map(|(p, _)| p.clone()),
        );
    }
    if let Some(binds) = params["pose"]["morphs"].as_array() {
        for bind in binds {
            paths.insert(typed("morph part", &bind["part"])?);
        }
    }
    let driver = ordered(tree, &tree.parts.keys().cloned().collect())?
        .into_iter()
        .find(|path| paths.contains(path))
        .expect("rig edit anchor");
    let mut root = Step::new(op, params);
    root.stash = json!({"members":paths});
    if let Some(turned) = bake {
        palette(&mut root, turned);
    }
    remember(&mut root, tree, value);
    for path in paths {
        let mut step = if path == driver {
            root.clone()
        } else {
            let mut child = Step::new(op, json!({}));
            child.reads.push(driver.clone());
            child
        };
        step.stash["transform"] = json!(at);
        step.stash["part"] = json!(path);
        timeline::stamp(
            &tree.parts[&path],
            value.parts.get_mut(&path).expect("rig member"),
            step,
            at,
        );
    }
    Ok(())
}

pub fn remember(root: &mut Step, before: &PartTree, after: &PartTree) {
    if let (Some(a), Some(b)) = (&before.skeleton, &after.skeleton) {
        root.stash["rig"] = rig::capture(a);
        root.stash["result_rig"] = rig::capture(b);
    }
}

fn palette(root: &mut Step, turned: &PartTree) {
    root.stash["bake"] = json!(
        kata_kernel::skinning(turned)
            .into_iter()
            .map(kata_kernel::rows)
            .collect::<Vec<_>>()
    );
}

pub fn append(rig: &mut Skeleton, parent: Option<&str>, chains: &[Vec<(String, [f32; 3])>]) -> Result<(), Error> {
    let id = parent
        .map(|parent| {
            rig.index(parent)
                .ok_or_else(|| Error::Input(format!("no parent joint {parent}")))
        })
        .transpose()?
        .map(u16::try_from)
        .transpose()
        .map_err(input)?;
    kata_kernel::skeleton::append_chains(rig, id, chains).map_err(Error::Input)?;
    Ok(())
}

pub fn prepare(tree: &mut PartTree, root: &mut Step) -> Result<(), Error> {
    let before = tree.clone();
    match root.op.as_str() {
        REFIT => anchors::refit(tree, root)?,
        APPEND => {
            let s = tree
                .skeleton
                .as_mut()
                .ok_or_else(|| input("restore the parent skeleton"))?;
            anchors::append(s, root)?;
        }
        REPLACE | crate::recipe::DEFORM => {
            let s = tree
                .skeleton
                .as_ref()
                .ok_or_else(|| input("restore the edited skeleton"))?;
            let a = rig::read(s, &root.stash["rig"])?;
            let b = rig::read(s, &root.stash["result_rig"])?;
            tree.skeleton = Some(super::history::carry(&a, &b, s)?);
        }
        _ => {
            let pose: Pose = typed("pose", &root.params["pose"])?;
            let resolved = kata_kernel::resolve(&pose, None).map_err(input)?;
            let paths: BTreeSet<SemanticPath> = typed("members", &root.stash["members"])?;
            if let Some(bind) = resolved.morphs.iter().find(|b| !paths.contains(&b.part)) {
                return Err(input(format!(
                    "{} is outside the original pose. Apply a new pose to include it",
                    bind.part
                )));
            }
            let turned = PartTree {
                skeleton: kata_kernel::posed_skeleton(tree, &resolved).map_err(input)?,
                ..PartTree::default()
            };
            tree.skeleton = if root.op == BAKE {
                palette(root, &turned);
                kata_kernel::bake(&turned)?.skeleton
            } else {
                turned.skeleton
            };
        }
    }
    remember(root, &before, tree);
    Ok(())
}

fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if !matches!(step.op.as_str(), LIVE | BAKE) {
        return Ok(tree.parts[path].clone().into());
    }
    let owner = members::owner(tree, step)?;
    let pose: Pose = typed("pose", &owner.params["pose"])?;
    let mut mesh = kata_kernel::morphed(path, &tree.parts[path], &pose.morphs)?;
    if step.op == BAKE && mesh.joints.is_some() {
        let rows: Vec<[[f32; 4]; 4]> = typed("bake matrices", &owner.stash["bake"])?;
        let palette: Vec<_> = rows.iter().map(matrix).collect();
        mesh = bake_mesh(&mesh, &palette, &normal_matrices(&palette))?;
    }
    Ok(mesh.into())
}
