//! Carry literal points across revisions of the frame in which they were
//! entered. Chain points are in bind space. Refit points are in live space.
use super::{motion, rig};
use crate::{Error, input, typed};
use glam::{DMat4, Vec3};
use kata_kernel::{field::rest_worlds, matrix, spec::Point};
use kata_model::{PartTree, Skeleton, Step};
use serde_json::json;
use std::collections::BTreeMap;

fn carry(point: &mut [f32; 3], transform: DMat4) -> Result<(), Error> {
    let p = transform.transform_point3(Vec3::from(*point).as_dvec3()).as_vec3();
    if !p.is_finite() {
        return Err(input("restore an invertible joint frame to carry the saved point"));
    }
    *point = p.to_array();
    Ok(())
}

pub(super) fn append(now: &mut Skeleton, root: &mut Step) -> Result<(), Error> {
    let parent: Option<String> = typed("parent", &root.params["parent"])?;
    let mut chains: Vec<Vec<(String, [f32; 3])>> = typed("chains", &root.params["chains"])?;
    let old = rig::read(now, &root.stash["rig"])?;
    if let Some(i) = parent.as_deref().and_then(|name| old.index(name)) {
        let bind = |s: &Skeleton| matrix(&s.inverse_binds[i]).as_dmat4();
        if bind(&old) != bind(now) {
            let change = bind(now).inverse() * bind(&old);
            for (_, point) in chains.iter_mut().flatten() {
                carry(point, change)?;
            }
            root.params["chains"] = json!(chains);
        }
    }
    motion::append(now, parent.as_deref(), &chains)
}

fn move_literal(anchor: &mut Point, transform: DMat4) -> Result<(), Error> {
    match anchor {
        Point::Point(p) => carry(p, transform),
        Point::Mix(terms) => terms.iter_mut().try_for_each(|(p, _)| move_literal(p, transform)),
        _ => Ok(()),
    }
}

pub(super) fn refit(tree: &mut PartTree, root: &mut Step) -> Result<(), Error> {
    let mut anchors: BTreeMap<String, Point> = typed("anchors", &root.params["anchors"])?;
    if let Some(now) = &tree.skeleton {
        let old = rig::read(now, &root.stash["rig"])?;
        let from = rest_worlds(&old);
        let to = rest_worlds(now);
        for (key, anchor) in &mut anchors {
            let name = tree.mapping.bones.get(key).unwrap_or(key);
            if let Some(i) = old.index(name)
                && from[i] != to[i]
            {
                move_literal(anchor, to[i] * from[i].inverse())?;
            }
        }
        root.params["anchors"] = json!(anchors);
    }
    kata_rig::refit(tree, &anchors).map_err(input)
}
