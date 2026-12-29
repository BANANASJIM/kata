use super::{
    assemble,
    binding::{Binds, expressions},
    data::{Keep, Pivot, data},
    frame::Eye,
    gaze, generated, joint,
    lids::{self, Lids},
    local, motion,
    opening::openings,
    rim, surfaces,
};
use crate::{Error, input};
use glam::DVec3;
use kata_model::{Attribute, Mapping, Mesh, PartTree, SemanticPath, Skeleton};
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

/// From a point to the centre its skin turns about.
const HINGE: &str = "hinge";

fn sync(
    tree: &mut PartTree,
    face: &mut Mesh,
    d: &super::data::Design,
    data: &super::data::Data,
    pair: &[super::opening::Opening],
    own: Option<&surfaces::Surfaces>,
    fit: &mut super::FitReport,
) -> Result<Value, Error> {
    let xyz = positions(face);
    let mut eyes = Vec::new();
    for o in pair {
        eyes.push(Eye::new(&xyz, Some((face, d)), o, d, data, own)?);
    }
    // A lash on the lid turns with it about the ball the lid slides over.
    let mut hinge = vec![[0.; 3]; xyz.len()];
    for eye in &eyes {
        let center = eye.center + eye.scale * eye.support.hinge();
        for v in eye.o.ring() {
            hinge[v] = (center - xyz[v]).as_vec3().to_array();
        }
    }
    if !d
        .support
        .as_ref()
        .is_some_and(|s| s.pivot == Some(Pivot::Keep(Keep::Joint)))
    {
        let frames = [0, 1].map(|i| (eyes[i].world_pivot(), eyes[i].pole()));
        gaze::pivots(tree, data, frames)?;
    }
    let mut clearance = json!({});
    for eye in &mut eyes {
        clearance[eye.o.side] = json!(eye.fit_wall(face, fit));
    }
    drop(eyes);
    face.attributes
        .insert(HINGE.into(), Attribute::floats(3, hinge.into_flattened()));
    let head = joint(tree, &data.joints.fixed)?;
    if face.joints.is_none() {
        face.joints = Some(vec![[head, 0, 0, 0]; face.positions.len()].into());
        face.weights = Some(vec![[1., 0., 0., 0.]; face.positions.len()].into());
    }
    Ok(clearance)
}

/// Where what looks like a part of the eye is drawn instead.
const STROKES: &str = "layer_strip draws lashes, eyeliner, crease and brow";

/// What a face remembers of its eyes: enough to build the layers behind them and to change them later.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Known {
    design: Value,
    /// The lines drawn, in opening widths from the middle of the left opening, so they go where the face goes.
    lids: Lids,
    /// The morphs the rig wrote.
    morphs: BTreeSet<String>,
}

/// What the rig found, beside the face and its skeleton.
pub struct Rigged {
    pub expressions: Binds,
    pub report: Value,
    pub known: Known,
}

pub fn rig(
    mut face: Mesh,
    context: Context,
    known: Option<Known>,
    design: Option<&Value>,
    lids: &Lids,
) -> Result<(Mesh, Skeleton, Rigged), Error> {
    let mut data = data()?;
    let mut d = data.resolve(known.as_ref().map(|k| &k.design), design)?;
    data.mesh.resolve_side_wrap(&d);
    data.probe = data.mesh;
    let mut tree = context.tree();
    let own = surfaces::gather(&tree, &data.face, &d, &data)?;
    let mut pair = openings(&face)?;
    let mut drawn = Lids::new();
    if let Some(known) = known {
        // Everything of an earlier rig is made again, so nothing of it is left on a rim or a ball it was not made for.
        face.morphs.retain(|(name, _)| !known.morphs.contains(name));
        let (middle, width) = (pair[0].middle(&face), pair[0].width);
        drawn = known.lids;
        lids::moved(&mut drawn, |p| middle + width * p);
    }
    lids::over(&mut drawn, lids);
    let mut fit = super::FitReport::default();
    if motion::reshape(&mut face, &pair, &d, &data, &drawn, own.as_ref(), &mut fit)? {
        pair = openings(&face)?;
    }
    d.place(&pair[0], &face)?;
    let fitted = motion::fit(&mut face, &pair, &mut d, &data, &drawn, own.as_ref(), &mut fit)?;
    let mut report = json!({"design": d, "lids": fitted.told});
    if let Some(blink) = fitted.blink {
        blink.annotate(&mut report);
    }
    report["clearance"] = sync(&mut tree, &mut face, &d, &data, &pair, own.as_ref(), &mut fit)?;
    rim::name(&mut face, &pair);
    let expressions = expressions(
        face.morphs.iter().map(|(name, _)| name.as_str()),
        &fitted.made,
        &data,
        d.yaw_gain() > 0.,
    );
    fit.annotate(&mut report);
    drawn.retain(|name, _| lids::parted(name).0 != lids::REST);
    let (middle, width) = (pair[0].middle(&face), pair[0].width);
    lids::moved(&mut drawn, |p| (p - middle) / width);
    let known = Known {
        design: json!(d),
        lids: drawn,
        morphs: fitted.made,
    };
    Ok((
        face,
        tree.skeleton.expect("mapped head"),
        Rigged {
            expressions,
            report,
            known,
        },
    ))
}

#[derive(serde::Deserialize)]
pub struct Selection {
    groups: Option<BTreeSet<String>>,
    roles: Option<BTreeSet<String>>,
    tessellation: Option<Value>,
    #[serde(default)]
    per_side: bool,
    #[serde(default)]
    backing: bool,
}

impl Selection {
    fn resolve(self, data: &super::data::Data) -> Result<(BTreeSet<String>, BTreeSet<String>), Error> {
        let mut selected = self.roles;
        if self.backing
            && let Some(roles) = &mut selected
        {
            roles.insert("backing".into());
        }
        let mut groups = match (self.groups, &selected) {
            (Some(_), Some(_)) => return Err(input("choose groups or roles")),
            (Some(groups), None) => groups,
            (None, roles) => data
                .groups
                .iter()
                .filter(|(_, members)| roles.as_ref().is_none_or(|r| members.iter().any(|m| r.contains(m))))
                .map(|(k, _)| k.clone())
                .collect(),
        };
        let mut roles = BTreeSet::new();
        for group in &groups {
            roles.extend(
                data.groups
                    .get(group)
                    .ok_or_else(|| {
                        let known: Vec<_> = data.groups.keys().map(String::as_str).collect();
                        input(format!(
                            "no eye group {group}; the groups are {}. {STROKES}",
                            known.join(", ")
                        ))
                    })?
                    .iter()
                    .cloned(),
            );
        }
        if let Some(selected) = selected {
            if let Some(role) = selected.difference(&roles).next() {
                let known: Vec<_> = data.groups.values().flatten().map(String::as_str).collect();
                return Err(input(format!(
                    "no eye role {role}; the roles are {}. {STROKES}",
                    known.join(", ")
                )));
            }
            roles = selected;
        } else if self.backing {
            groups.insert("socket".into());
            roles.insert("backing".into());
        } else {
            roles.remove("backing");
        }
        Ok((groups, roles))
    }
}

pub fn layers(
    face: &Mesh,
    context: Context,
    known: &Known,
    design: Option<&Value>,
    selection: Selection,
) -> Result<(BTreeMap<String, Mesh>, Value), Error> {
    let tree = context.tree();
    let mut data = data()?;
    data.mesh = data.resolve_tessellation(selection.tessellation.as_ref())?;
    let pair = openings(face)?;
    let shared = data.resolve(Some(&known.design), None)?;
    data.probe.resolve_side_wrap(&shared);
    if selection
        .tessellation
        .as_ref()
        .is_none_or(|spec| spec.get("iris").is_none())
    {
        data.mesh.resolve_side_wrap(&shared);
    }
    let (d, changed) = local::resolve(&data, &shared, design, |d| d.place(&pair[0], face))?;
    let per_side = selection.per_side;
    let (groups, mut roles) = selection.resolve(&data)?;
    generated(&shared, &groups)?;
    let own = surfaces::gather(&tree, &data.face, &shared, &data)?;
    let xyz = positions(face);
    let mut frames = pair
        .iter()
        .map(|o| Eye::new(&xyz, Some((face, &shared)), o, &d, &data, own.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fit = super::FitReport::default();
    let mut clearance = json!({});
    for eye in &mut frames {
        if roles.contains("lid") {
            clearance[eye.o.side] = json!(eye.fit_wall(face, &mut fit));
        }
        eye.support.check(&eye.rim(), &d)?;
        if roles.contains("sclera") {
            fit.socket(eye);
        }
        if roles.contains("iris") {
            fit.iris(eye);
        }
    }
    let built: Vec<_> = frames
        .iter()
        .map(|eye| eye.layers(face, &groups, roles.contains("backing")))
        .collect();
    let mut meshes = BTreeMap::new();
    for (at, (role, _)) in built[0].iter().enumerate() {
        if roles.remove(role) {
            if per_side && role == "iris" {
                for (eye, patches) in frames.iter().zip(&built) {
                    let mesh = assemble::build(
                        &tree,
                        face,
                        std::slice::from_ref(eye),
                        std::slice::from_ref(patches),
                        at,
                    )?;
                    meshes.insert(format!("iris.{}", eye.o.side), mesh);
                }
                continue;
            }
            let mut mesh = assemble::build(&tree, face, &frames, &built, at)?;
            if role == "lid" {
                rim::identify(&mut mesh, face, &pair);
            }
            meshes.insert(role.clone(), mesh);
        }
    }
    let mut report = json!({"clearance":clearance,"empty":roles,"changed":changed,"design":d,"tessellation":data.mesh});
    fit.annotate(&mut report);
    Ok((meshes, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(
        groups: Option<&[&str]>,
        roles: Option<&[&str]>,
        backing: bool,
    ) -> Result<(BTreeSet<String>, BTreeSet<String>), Error> {
        let data = data().expect("bundled eyes");
        let sel = Selection {
            groups: groups.map(|items| items.iter().map(|&s| s.to_owned()).collect()),
            roles: roles.map(|items| items.iter().map(|&s| s.to_owned()).collect()),
            tessellation: None,
            per_side: false,
            backing,
        };
        sel.resolve(&data)
    }

    #[test]
    fn backing_flag_unions_with_explicit_roles_and_groups() {
        let (groups, roles) = resolve(None, Some(&["iris", "sclera"]), true).expect("roles + backing");
        assert_eq!(groups, BTreeSet::from(["optics".into(), "socket".into()]));
        assert_eq!(
            roles,
            BTreeSet::from(["backing".into(), "iris".into(), "sclera".into()])
        );

        let (groups, roles) = resolve(None, Some(&["iris"]), true).expect("optics role + backing");
        assert_eq!(groups, BTreeSet::from(["optics".into(), "socket".into()]));
        assert_eq!(roles, BTreeSet::from(["backing".into(), "iris".into()]));

        let (_, dedup) = resolve(None, Some(&["sclera", "backing"]), true).expect("no duplicate backing");
        assert_eq!(dedup, BTreeSet::from(["backing".into(), "sclera".into()]));

        let (_, explicit_only) = resolve(None, Some(&["sclera", "backing"]), false).expect("explicit backing role");
        assert_eq!(explicit_only, BTreeSet::from(["backing".into(), "sclera".into()]));

        let (groups, roles) = resolve(Some(&["optics"]), None, true).expect("optics group + backing");
        assert!(groups.contains("optics") && groups.contains("socket"));
        assert!(roles.contains("backing") && roles.contains("iris") && !roles.contains("sclera"));

        assert!(resolve(None, Some(&["iris", "bogus"]), true).is_err());
        assert!(resolve(Some(&["bogus"]), None, true).is_err());
    }
}
