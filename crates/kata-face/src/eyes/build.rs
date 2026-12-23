use super::{
    assemble,
    data::{Keep, Pivot, data},
    frame::Eye,
    gaze, generated, joint, local, motion,
    opening::openings,
    rim, surfaces,
};
use crate::{Error, input};
use glam::DVec3;
use kata_model::{Mapping, Mesh, PartTree, SemanticPath, Skeleton};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub struct Context {
    pub supports: BTreeMap<SemanticPath, Mesh>,
    pub skeleton: Option<Skeleton>,
    pub joints: BTreeMap<String, String>,
}
impl Context {
    fn tree(self) -> PartTree {
        PartTree {
            parts: self.supports,
            skeleton: self.skeleton,
            mapping: Mapping {
                bones: self.joints,
                ..Mapping::default()
            },
            ..PartTree::default()
        }
    }
}
fn positions(face: &Mesh) -> Vec<DVec3> {
    face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect()
}

pub fn sync(
    tree: &mut PartTree,
    face: &mut Mesh,
    d: &super::data::Design,
    data: &super::data::Data,
    pair: &[super::opening::Opening],
    own: Option<&surfaces::Surfaces>,
) -> Result<(), Error> {
    if !d
        .support
        .as_ref()
        .is_some_and(|s| s.pivot == Some(Pivot::Keep(Keep::Joint)))
    {
        let xyz = positions(face);
        let mut frames = [(DVec3::ZERO, DVec3::ZERO); 2];
        for (frame, o) in frames.iter_mut().zip(pair) {
            let eye = Eye::new(&xyz, Some((face, d)), o, d, data, own)?;
            *frame = (eye.world_pivot(), eye.pole());
        }
        gaze::pivots(tree, data, frames)?;
    }
    let head = joint(tree, &data.joints.fixed)?;
    if face.joints.is_none() {
        face.joints = Some(vec![[head, 0, 0, 0]; face.positions.len()].into());
        face.weights = Some(vec![[1., 0., 0., 0.]; face.positions.len()].into());
    }
    Ok(())
}

pub fn rig(
    mut face: Mesh,
    context: Context,
    design: &Value,
    keep: &[String],
) -> Result<(Mesh, Skeleton, Value), Error> {
    let data = data()?;
    let d = data.construct(Some(design))?;
    let mut tree = context.tree();
    let own = surfaces::gather(&tree, &data.face, &d, &data)?;
    let pair = openings(&face)?;
    let mut drivers = BTreeMap::new();
    for side in keep {
        if !pair.iter().any(|o| o.side == side) {
            return Err(input(format!("unknown rim {side}")));
        }
        drivers.insert(side.clone(), side.clone());
    }
    let fit = motion::fit(&mut face, &pair, &d, &data, &drivers, own.as_ref())?;
    sync(&mut tree, &mut face, &d, &data, &pair, own.as_ref())?;
    let path = crate::parse(&data.face)?;
    let mut binds = BTreeMap::new();
    for (name, _) in &face.morphs {
        if name.starts_with("eye.") {
            binds.insert(name.as_str(), super::binding::eye(&path, name, 1., &data));
        }
    }
    for key in [
        "eye.half",
        "eye.smile",
        "eye.look_up",
        "eye.look_down",
        "eye.lower_lift",
    ] {
        let mix = super::binding::eye(&path, key, 1., &data);
        if mix.iter().all(|b| binds.contains_key(b.morph.as_str())) {
            binds.insert(key, mix);
        }
    }
    let mut report = json!({"design":d,"curves":rim::describe(&face,&pair),"bound_rims":keep,"expression_binds":binds});
    fit.annotate(&mut report);
    Ok((face, tree.skeleton.expect("mapped head"), report))
}

#[derive(serde::Deserialize)]
pub struct Selection {
    overrides: Option<Value>,
    groups: Option<BTreeSet<String>>,
    roles: Option<BTreeSet<String>>,
    tessellation: Option<Value>,
}

pub fn layers(
    face: &Mesh,
    context: Context,
    design: &Value,
    selection: Selection,
) -> Result<(BTreeMap<String, Mesh>, Value), Error> {
    let tree = context.tree();
    let mut data = data()?;
    let tessellation = data.resolve_tessellation(selection.tessellation.as_ref())?;
    data.mesh = tessellation;
    let shared = data.construct(Some(design))?;
    let (d, overrides) = local::resolve(&data, &shared, selection.overrides.as_ref())?;
    let groups = match (selection.groups, &selection.roles) {
        (Some(_), Some(_)) => return Err(input("choose groups or roles")),
        (Some(groups), None) => groups,
        (None, roles) => data
            .groups
            .iter()
            .filter(|(_, members)| roles.as_ref().is_none_or(|r| members.iter().any(|m| r.contains(m))))
            .map(|(k, _)| k.clone())
            .collect(),
    };
    generated(&shared, &groups)?;
    let mut roles = BTreeSet::new();
    for group in &groups {
        roles.extend(
            data.groups
                .get(group)
                .ok_or_else(|| input(format!("unknown eye group {group}")))?
                .iter()
                .cloned(),
        );
    }
    if let Some(selected) = selection.roles {
        if let Some(role) = selected.difference(&roles).next() {
            return Err(input(format!("unknown eye role {role}")));
        }
        roles = selected;
    }
    let own = surfaces::gather(&tree, &data.face, &shared, &data)?;
    let xyz = positions(face);
    let pair = openings(face)?;
    let frames = pair
        .iter()
        .map(|o| Eye::new(&xyz, Some((face, &shared)), o, &d, &data, own.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fit = super::FitReport::default();
    for eye in &frames {
        eye.support.check(&eye.rim(), &d)?;
        if roles.contains("sclera") {
            fit.socket(eye);
        }
        if roles.contains("iris") {
            fit.iris(eye);
        }
    }
    let built: Vec<_> = frames.iter().map(|eye| eye.layers(&groups)).collect();
    let mut meshes = BTreeMap::new();
    for (at, (role, _)) in built[0].iter().enumerate() {
        if roles.remove(role) {
            let mut mesh = assemble::build(&tree, face, &frames, &built, at)?;
            if role == "lid" {
                rim::identify(&mut mesh, face, &pair);
            }
            meshes.insert(role.clone(), mesh);
        }
    }
    let mut report = json!({"empty":roles,"overrides":overrides,"design":d,"tessellation":tessellation});
    fit.annotate(&mut report);
    Ok((meshes, report))
}
