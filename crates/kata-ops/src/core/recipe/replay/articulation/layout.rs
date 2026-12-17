//! A layout and a rig can name the same centre differently. Preserve the
//! offset from the solved landmark, including on rigs added after the layout.
use crate::{Error, input, typed};
use glam::DVec3;
use kata_anatomy::{proportion, structure::Landmarks};
use kata_kernel::joints::Joints;
use kata_model::{PartTree, Step};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub layout: proportion::Layout,
    #[serde(default)]
    controls: proportion::Controls,
}

impl Settings {
    pub fn solve(&self) -> Result<proportion::Solution, Error> {
        proportion::solve(&self.layout, &self.controls).map_err(input)
    }
}

pub fn settings(step: &Step) -> Result<Settings, Error> {
    typed("body_proportion", &step.params)
}

pub fn revise(tree: &mut PartTree, prior: &Step, next: &Step) -> Result<(), Error> {
    if tree.skeleton.is_some() {
        carry(
            tree,
            &settings(prior)?.solve()?.joints,
            &settings(next)?.solve()?.joints,
            next,
        );
    }
    Ok(())
}

fn anchor<'a>(points: &'a Landmarks, name: &str, p: DVec3) -> Option<(&'a String, &'a [f64; 3])> {
    points.get_key_value(name).or_else(|| {
        let distance = |v: &[f64; 3]| p.distance_squared((*v).into());
        points.iter().min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
    })
}

pub fn carry(tree: &mut PartTree, from: &Landmarks, to: &Landmarks, step: &Step) {
    let Some(rig) = &tree.skeleton else { return };
    if from == to {
        return;
    }
    // Other skeleton roots may share this file and have no link to the layout.
    let root = |joint: usize| {
        std::iter::successors(Some(joint), |&i| usize::try_from(rig.parents[i]).ok())
            .last()
            .expect("starts at joint")
    };
    let mut weighted = BTreeSet::new();
    for (path, mesh) in &tree.parts {
        if let (Some(indices), Some(weights)) = (&mesh.joints, &mesh.weights)
            && step
                .stash
                .as_array()
                .is_some_and(|paths| paths.iter().any(|v| v == path.as_str()))
        {
            for (&i, &weight) in indices.values.iter().zip(weights.values.iter()) {
                if weight > 0. && usize::from(i) < rig.names.len() {
                    weighted.insert(usize::from(i));
                }
            }
        }
    }
    let roots: BTreeSet<_> = weighted.into_iter().map(root).collect();
    let positions = kata_kernel::joint_positions(rig);
    let shifts: Vec<_> = rig
        .names
        .iter()
        .zip(positions)
        .enumerate()
        .map(|(index, (name, p))| {
            if !roots.contains(&root(index)) && !from.contains_key(name) {
                return glam::Vec3::ZERO;
            }
            anchor(from, name, p.as_dvec3())
                .and_then(|(k, &a)| to.get(k).map(|&b| (DVec3::from(b) - DVec3::from(a)).as_vec3()))
                .unwrap_or_default()
        })
        .collect();
    tree.skeleton = Some(kata_kernel::field::move_joints(rig, &shifts));
}

// A rigid assembly may have no skin and no skeleton. Remember the chosen
// landmark by name so even a large length change cannot switch endpoints.
pub fn anchors(tree: &PartTree, step: &Step, input: &Joints, sources: &Joints) -> Result<Value, Error> {
    let mut anchors = json!({});
    if input.keys().all(|name| sources.contains_key(name)) {
        return Ok(anchors);
    }
    let Some(objects) = step.params["objects"].as_object() else {
        return Ok(anchors);
    };
    for root in tree
        .parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter(|s| super::super::members::is_layout(s) && s.reads.is_empty())
    {
        let Some(paths) = root.stash.as_array() else { continue };
        if !objects
            .values()
            .filter_map(Value::as_array)
            .flatten()
            .any(|p| paths.contains(p))
        {
            continue;
        }
        let layout = settings(root)?;
        let points = layout.solve()?.joints;
        for (name, j) in input {
            if sources.contains_key(name) {
                continue;
            }
            let old = &step.stash["anchors"][name];
            let candidates = if old.is_null() && step.stash.get("source").is_some() {
                &layout.layout.landmarks
            } else {
                &points
            };
            if let Some((key, p)) = old["name"]
                .as_str()
                .or_else(|| anchor(candidates, name, j.pivot.into()).map(|(k, _)| k.as_str()))
                .and_then(|k| points.get_key_value(k))
            {
                anchors[name] = json!({"name":key,"pivot":p,"rest":root.params["layout"]["landmarks"][key]});
            }
        }
    }
    Ok(anchors)
}
