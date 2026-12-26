//! Edit a forest of rest landmarks. Unedited branches inherit their parent's displacement.

mod profile;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub use profile::{Profile, Scale};

use glam::DVec3;
use kata_kernel::field::displace_mesh;
use kata_model::{Level, Mesh, Skeleton};
use serde::{Deserialize, Serialize};

use crate::Error;
use crate::structure::{Kind, Landmarks, Segment, Side, Transform, align::segment_transform, landmark};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    pub landmarks: Landmarks,
    /// An axis goes from parent to child. Several parts can share a segment.
    pub segments: Vec<Segment>,
    /// Rest length fraction preserved at each end of a long bone.
    pub ends: f64,
    /// Carry joints with a segment, including an intervening bone between two carried joints.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mounts: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Controls {
    /// Scale of the rest axis by segment, before offsets.
    pub length_scale: BTreeMap<String, f64>,
    /// Optional transverse scales by long segment, sampled before axial stretch.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, Profile>,
    /// Rigid right-handed rotation of the whole segment about its target axis.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub roll_deg: BTreeMap<String, f64>,
    /// Additional world-space displacement by joint, inherited by descendants.
    pub shift_m: Landmarks,
    /// Absolute position by joint. Only its incoming segment accommodates the target.
    pub targets_m: Landmarks,
}

#[derive(Debug, PartialEq)]
struct Placement {
    frame: Transform,
    profile: Option<Profile>,
}

impl Placement {
    fn apply(&self, point: DVec3) -> DVec3 {
        self.profile.as_ref().map_or_else(
            || self.frame.apply(point),
            |section| self.frame.apply_section(point, |t| section.at(t)),
        )
    }
}

#[derive(Debug)]
pub struct Solution {
    pub joints: Landmarks,
    pub lengths_m: BTreeMap<String, f64>,
    parts: BTreeMap<String, Option<Arc<Placement>>>,
}

impl Solution {
    fn transform(&self, path: &str) -> Option<&Placement> {
        self.parts.get(path)?.as_deref()
    }

    #[must_use]
    pub fn position(&self, path: &str, point: DVec3) -> DVec3 {
        self.transform(path).map_or(point, |t| t.apply(point))
    }

    /// Several parts share one profile. A section edit can leave entire parts outside its support.
    #[must_use]
    pub fn unchanged(&self, old: Option<&Self>, path: &str, rest: Option<&Mesh>) -> bool {
        let before = old.and_then(|s| s.transform(path));
        let after = self.transform(path);
        if before == after {
            return true;
        }
        let Some(mesh) = rest else {
            return false;
        };
        if ![before, after].into_iter().flatten().any(|p| p.profile.is_some()) {
            return false;
        }
        let same = |point: glam::Vec3| {
            let v = point.as_dvec3();
            before.map_or(v, |t| t.apply(v)) == after.map_or(v, |t| t.apply(v))
        };
        mesh.positions.iter().enumerate().all(|(i, &p)| {
            let point = glam::Vec3::from(p);
            same(point)
                && mesh
                    .morphs
                    .iter()
                    .all(|(_, m)| same(point + glam::Vec3::from(m.positions[i])))
        })
    }

    pub fn apply(&self, path: &str, mesh: &Mesh) -> Result<Mesh, Error> {
        let Some(t) = self
            .parts
            .get(path)
            .ok_or_else(|| Error(format!("no segment for part {path}")))?
        else {
            return Ok(mesh.clone());
        };
        let stiffness = mesh.stiffness();
        let displace = |i: usize, p: glam::Vec3| {
            let point = p.as_dvec3();
            let mut moved = t.apply(point);
            if let Some(s) = &stiffness
                && s[i] > 0.
            {
                moved = moved.lerp(t.frame.rigid(point), f64::from(s[i]));
            }
            (moved - point).as_vec3()
        };
        let mut out = displace_mesh(mesh, &displace).unwrap_or_else(|| mesh.clone());
        if out.column(Level::Point, "rest").is_some() {
            let used = kata_kernel::field::referenced(&out);
            kata_kernel::field::carry_rest_with(&mut out, &used, &displace);
        }
        Ok(out)
    }
}

fn references(segment: &Segment) -> impl Iterator<Item = &String> {
    let side = match &segment.side {
        Side::Direction(_) => None,
        Side::Pair(pair) => Some(pair),
    };
    segment
        .axis
        .iter()
        .chain(side.into_iter().flatten())
        .chain(segment.twist.iter().flatten())
}

fn mounts<'a>(
    layout: &'a Layout,
    controls: &Controls,
) -> Result<BTreeMap<&'a String, (&'a Segment, &'a Segment)>, Error> {
    let mut mounted = BTreeMap::new();
    for (joint, parent) in &layout.mounts {
        let owner = layout
            .segments
            .iter()
            .find(|s| &s.name == parent)
            .ok_or_else(|| Error(format!("mount {joint} needs a known segment, got {parent}")))?;
        let edge = layout
            .segments
            .iter()
            .find(|s| &s.axis[1] == joint)
            .filter(|s| s.axis[0] == owner.axis[1] || layout.mounts.get(&s.axis[0]) == Some(parent))
            .ok_or_else(|| {
                Error(format!(
                    "mount {joint} needs a link from the end of {parent} or another joint on it"
                ))
            })?;
        if edge.parts.is_empty()
            && (controls.targets_m.contains_key(joint)
                || controls.shift_m.contains_key(joint)
                || controls.length_scale.contains_key(&edge.name)
                || controls.profiles.contains_key(&edge.name)
                || controls.roll_deg.contains_key(&edge.name))
        {
            return Err(Error(format!(
                "mount {joint} follows {parent}. Remove the mount to edit {joint} or {}",
                edge.name
            )));
        }
        if owner.parts.is_empty() && layout.mounts.contains_key(&owner.axis[1]) {
            return Err(Error(format!(
                "mount {joint} needs a segment with its own frame, got {parent}"
            )));
        }
        mounted.insert(joint, (owner, edge));
    }
    Ok(mounted)
}

fn joints(layout: &Layout, controls: &Controls) -> Result<Landmarks, Error> {
    let rest = &layout.landmarks;
    let mut names = BTreeMap::new();
    let mut roots = rest.keys().collect::<BTreeSet<_>>();
    let mut children = BTreeMap::<_, Vec<_>>::new();
    let mut mounted = mounts(layout, controls)?;
    for segment in &layout.segments {
        let [a, b] = &segment.axis;
        if names.insert(&segment.name, segment.kind).is_some() {
            return Err(Error(format!("duplicate segment {}", segment.name)));
        }
        if segment.pin.is_some() {
            return Err(Error(format!(
                "{}: use targets_m on a joint instead of pin",
                segment.name
            )));
        }
        if !rest.contains_key(a) || !rest.contains_key(b) {
            return Err(Error(format!("{} needs landmarks {a} and {b}", segment.name)));
        }
        if !roots.remove(b) {
            return Err(Error(format!("joint {b} has multiple parent segments")));
        }
        if controls.targets_m.contains_key(b) && controls.length_scale.contains_key(&segment.name) {
            return Err(Error(format!(
                "choose targets_m on {b} or length_scale on {}",
                segment.name
            )));
        }
        if !mounted.contains_key(b) {
            children.entry(a).or_default().push(segment);
        }
    }
    for (name, angle) in &controls.roll_deg {
        if !names.contains_key(name) || !angle.is_finite() {
            return Err(Error(format!(
                "roll_deg needs a known segment and finite angle, got {name} = {angle}"
            )));
        }
    }
    for (name, profile) in &controls.profiles {
        if names.get(name) != Some(&Kind::Long) {
            return Err(Error(format!("profiles needs a known long segment, got {name}")));
        }
        profile.check(name)?;
    }
    for (name, &scale) in &controls.length_scale {
        if !names.contains_key(name) || !scale.is_finite() || scale <= 0. {
            return Err(Error(format!(
                "length_scale needs a known segment and positive scale, got {name} = {scale}"
            )));
        }
    }
    for name in controls.shift_m.keys().chain(controls.targets_m.keys()) {
        if !rest.contains_key(name) {
            return Err(Error(format!("unknown joint {name}")));
        }
        if controls.shift_m.contains_key(name) && controls.targets_m.contains_key(name) {
            return Err(Error(format!("choose shift_m or targets_m on {name}")));
        }
    }
    let mut ready: Vec<_> = roots.into_iter().map(|root| (root, DVec3::from(rest[root]))).collect();
    let mut moved = Landmarks::new();
    loop {
        while let Some((a, inherited)) = ready.pop() {
            let base = DVec3::from(rest[a]);
            let position = controls.targets_m.get(a).map_or_else(
                || inherited + DVec3::from(controls.shift_m.get(a).copied().unwrap_or_default()),
                |&p| DVec3::from(p),
            );
            if !base.is_finite() || !position.is_finite() {
                return Err(Error(format!("joint {a} needs finite coordinates")));
            }
            moved.insert(a.clone(), position.to_array());
            for &segment in children.get(a).into_iter().flatten() {
                let b = &segment.axis[1];
                let child = DVec3::from(rest[b]);
                let scale = controls.length_scale.get(&segment.name).copied().unwrap_or(1.);
                ready.push((b, child + ((position - base) + (child - base) * (scale - 1.))));
            }
        }
        let Some((&joint, &(owner, edge))) = mounted.iter().find(|(_, (s, edge))| {
            moved.contains_key(&edge.axis[0]) && references(s).all(|n| landmark(&moved, n).is_ok())
        }) else {
            break;
        };
        let p = DVec3::from(rest[joint]);
        let t = placement(layout, &moved, owner, controls)?;
        let end = t.map_or(p, |pose| pose.apply(p));
        let start = DVec3::from(moved[&edge.axis[0]]);
        let scale = controls.length_scale.get(&edge.name).copied().unwrap_or(1.);
        ready.push((joint, end + (end - start) * (scale - 1.)));
        mounted.remove(joint);
    }
    if let Some(name) = rest.keys().find(|a| !moved.contains_key(*a)) {
        return Err(Error(format!(
            "cycle in the parent chain of joint {name} or unresolved mount references"
        )));
    }
    Ok(moved)
}

fn placement(
    layout: &Layout,
    target: &Landmarks,
    segment: &Segment,
    controls: &Controls,
) -> Result<Option<Placement>, Error> {
    let source = &layout.landmarks;
    let mut t = segment_transform(source, target, segment, Some(1.), layout.ends)?;
    if segment.kind == Kind::Rigid {
        if segment.twist.is_some() {
            return Err(Error(format!(
                "{}: use side to orient a rigid segment without twist",
                segment.name
            )));
        }
        if (t.size - 1.).abs() > f64::from(f32::EPSILON) {
            return Err(Error(format!(
                "{}: rigid segment of length {} m cannot reach {} m. Change the target or use kind long",
                segment.name, t.length, t.reach
            )));
        }
        t.size = 1.;
        t.reach = t.length;
    }
    let angle = controls.roll_deg.get(&segment.name).copied().unwrap_or_default() % 360.;
    let profile = controls.profiles.get(&segment.name).filter(|p| !p.unit()).cloned();
    if angle != 0. {
        t.roll(angle.to_radians());
    }
    if angle != 0. || profile.is_some() {
        return Ok(Some(Placement { frame: t, profile }));
    }
    // Skip the frame round trip on untouched branches, including points exactly on coordinate planes.
    for name in references(segment) {
        if landmark(source, name)? != landmark(target, name)? {
            return Ok(Some(Placement {
                frame: t,
                profile: None,
            }));
        }
    }
    Ok(None)
}

pub fn solve(layout: &Layout, controls: &Controls) -> Result<Solution, Error> {
    if !(0. ..0.5).contains(&layout.ends) {
        return Err(Error("ends must be a fraction in [0, 0.5)".into()));
    }
    let joints = joints(layout, controls)?;
    let mut parts = BTreeMap::new();
    let mut lengths_m = BTreeMap::new();
    for segment in &layout.segments {
        let [a, b] = &segment.axis;
        lengths_m.insert(segment.name.clone(), DVec3::from(joints[a]).distance(joints[b].into()));
        if layout.mounts.contains_key(b) && segment.parts.is_empty() {
            continue;
        }
        let t = placement(layout, &joints, segment, controls)?.map(Arc::new);
        for path in &segment.parts {
            if parts.insert(path.clone(), t.clone()).is_some() {
                return Err(Error(format!("part {path} belongs to multiple segments")));
            }
        }
    }
    Ok(Solution {
        joints,
        lengths_m,
        parts,
    })
}

#[must_use]
pub fn anchor<'a>(points: &'a Landmarks, name: &str, p: DVec3) -> Option<(&'a String, &'a [f64; 3])> {
    points.get_key_value(name).or_else(|| {
        let distance = |v: &[f64; 3]| p.distance_squared((*v).into());
        points.iter().min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
    })
}

#[must_use]
pub fn carry<'a>(rig: &Skeleton, meshes: impl Iterator<Item = &'a Mesh>, from: &Landmarks, to: &Landmarks) -> Skeleton {
    if from == to {
        return rig.clone();
    }
    // Other skeleton roots may share this file and have no link to the layout.
    let root = |joint: usize| {
        std::iter::successors(Some(joint), |&i| usize::try_from(rig.parents[i]).ok())
            .last()
            .expect("starts at joint")
    };
    let mut weighted = BTreeSet::new();
    for mesh in meshes {
        if let (Some(indices), Some(weights)) = (&mesh.joints, &mesh.weights) {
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
    kata_kernel::field::move_joints(rig, &shifts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::Morph;
    use serde_json::json;

    fn layout() -> Layout {
        serde_json::from_value(json!({
            "landmarks":{"r":[0,0,0],"a":[1,0,0],"b":[1,-1,0],"c":[1,-2,0],"other":[-1,0,0]},
            "segments":[
                {"name":"tip","axis":["b","c"],"side":[0,0,1],"kind":"rigid","parts":["cap"]},
                {"name":"middle","axis":["a","b"],"side":[0,0,1],"kind":"long","parts":["near","far"]},
                {"name":"first","axis":["r","a"],"side":[0,0,1],"kind":"long","parts":["bar"]},
                {"name":"branch","axis":["r","other"],"side":[0,0,1],"kind":"long","parts":["opposite"]}
            ],
            "ends":0.25
        }))
        .expect("rest layout")
    }

    fn edit(layout: &Layout, values: serde_json::Value) -> Result<Solution, Error> {
        solve(layout, &serde_json::from_value(values).expect("controls"))
    }

    fn triangle(positions: [[f32; 3]; 3]) -> Mesh {
        Mesh {
            positions: positions.into(),
            point_ids: Some([9, 7, 5].into()),
            indices: [[0, 1, 2]].into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn only_shafts_stretch_and_children_inherit_each_shift_once() -> Result<(), Error> {
        let layout = layout();
        let pose = edit(&layout, json!({"length_scale":{"first":1.5,"middle":0.75}}))?;
        assert_eq!(pose.joints["a"], [1.5, 0., 0.]);
        assert_eq!(pose.joints["b"], [1.5, -0.75, 0.]);
        assert_eq!(pose.joints["c"], [1.5, -1.75, 0.]);
        assert_eq!(pose.joints["other"], layout.landmarks["other"]);
        let mut mesh = triangle([[0.125, 0., 0.], [0.5, 0.25, 0.], [0.875, 0., 0.]]);
        mesh.morphs.push((
            "detail".into(),
            Morph {
                positions: [[0.125, 0., 0.]; 3].into(),
                normals: None,
            },
        ));
        let bar = pose.apply("bar", &mesh)?;
        assert_eq!(&*bar.positions, &[[0.125, 0., 0.], [0.75, 0.25, 0.], [1.375, 0., 0.]]);
        assert_eq!(bar.morphs[0].1.positions[1], [0.25, 0., 0.]);
        assert_eq!(bar.point_ids, mesh.point_ids);
        assert_eq!(pose.apply("opposite", &mesh)?, mesh);
        let tip = pose.apply("cap", &mesh)?;
        assert_eq!(tip.positions[1], [1., 0.5, 0.]);
        assert_eq!(tip.morphs, mesh.morphs);
        assert_eq!(solve(&layout, &Controls::default())?.apply("bar", &mesh)?, mesh);
        Ok(())
    }

    #[test]
    fn absolute_target_changes_the_incoming_bone_and_stops_propagation() -> Result<(), Error> {
        let pose = edit(&layout(), json!({"shift_m":{"a":[0,0.5,0]},"targets_m":{"b":[1,-1,0]}}))?;
        assert_eq!(pose.joints["c"], [1., -2., 0.]);
        assert!((pose.lengths_m["middle"] - 1.5).abs() < f64::EPSILON);
        let mesh = triangle([[1., 0., 0.], [1., -1., 0.], [1., -0.5, 0.125]]);
        let middle = pose.apply("near", &mesh)?;
        assert_eq!(middle, pose.apply("far", &mesh)?);
        assert_eq!(pose.apply("bar", &mesh)?.positions[0], middle.positions[0]);
        assert_eq!(middle.positions[0], [1., 0.5, 0.]);
        assert_eq!(middle.positions[1], mesh.positions[1]);
        assert_eq!(pose.apply("cap", &mesh)?, mesh);
        Ok(())
    }

    #[test]
    fn rigid_segment_can_turn_but_cannot_stretch() -> Result<(), Error> {
        let layout = layout();
        let pose = edit(&layout, json!({"targets_m":{"c":[2,-1,0]}}))?;
        let mesh = triangle([[1., -1., 0.], [1., -2., 0.], [1., -1., 0.125]]);
        let turned = pose.apply("cap", &mesh)?;
        assert_eq!(&*turned.positions, &[[1., -1., 0.], [2., -1., 0.], [1., -1., 0.125]]);
        assert!(edit(&layout, json!({"targets_m":{"c":[3,-1,0]}})).is_err());
        let mut twisted = layout;
        twisted.segments[0].twist = Some(["a".into(), "other".into()]);
        assert!(edit(&twisted, json!({"shift_m":{"other":[0,0,1]}})).is_err());
        Ok(())
    }

    #[test]
    fn reject_conflicts_collapsed_shafts_and_ambiguous_ownership() {
        let mut layout = layout();
        for patch in [
            json!({"length_scale":{"missing":1}}),
            json!({"length_scale":{"first":0.5}}),
            json!({"shift_m":{"a":[1,0,0]},"targets_m":{"a":[0,1,0]}}),
            json!({"length_scale":{"first":1.2},"targets_m":{"a":[0,1,0]}}),
        ] {
            assert!(edit(&layout, patch).is_err());
        }
        layout.segments[2].axis[0] = "c".into();
        assert!(edit(&layout, json!({})).is_err());
        layout.segments[2].axis[0] = "r".into();
        layout.segments[2].parts.push("cap".into());
        assert!(edit(&layout, json!({})).is_err());
    }

    #[test]
    fn apply_updates_rest_attribute() -> Result<(), Error> {
        let layout = layout();
        let pose = edit(&layout, json!({"length_scale":{"first":1.5}}))?;
        let positions = [[0.125, 0., 0.], [0.5, 0.25, 0.], [0.875, 0., 0.], [0.5, 0., 0.]];
        let rest = [[0.125, 0., 0.], [0.4, 0.25, 0.], [0.875, 0., 0.], [0.5, 0., 0.]];
        let expected_rest = [
            pose.position("bar", glam::Vec3::from(rest[0]).as_dvec3())
                .as_vec3()
                .to_array(),
            pose.position("bar", glam::Vec3::from(rest[1]).as_dvec3())
                .as_vec3()
                .to_array(),
            pose.position("bar", glam::Vec3::from(rest[2]).as_dvec3())
                .as_vec3()
                .to_array(),
            rest[3],
        ];
        let mut mesh = Mesh {
            positions: positions.into(),
            point_ids: Some([9, 7, 5, 3].into()),
            indices: [[0, 1, 2]].into(),
            ..Mesh::default()
        };
        mesh.attributes.insert(
            "rest".into(),
            kata_model::Attribute::floats(3, rest.as_flattened().to_vec()),
        );
        let bar = pose.apply("bar", &mesh)?;
        let got = bar.attributes["rest"].as_floats().expect("floats").as_chunks::<3>().0;
        for (actual, wanted) in got.iter().zip(expected_rest.iter()) {
            assert!(glam::Vec3::from(*actual).abs_diff_eq(glam::Vec3::from(*wanted), 1e-6));
        }
        assert_eq!(bar.positions[3], positions[3]);
        assert_ne!(got[1], bar.positions[1]);

        mesh.attributes
            .insert("stiffness".into(), kata_model::Attribute::floats(1, [0., 0.5, 1., 0.]));
        let resisted = pose.apply("bar", &mesh)?;
        let carried = resisted.attributes["rest"]
            .as_floats()
            .expect("floats")
            .as_chunks::<3>()
            .0;
        for (actual, original, full) in [
            (carried, rest, got),
            (resisted.positions.as_ref(), positions, bar.positions.as_ref()),
        ] {
            assert_eq!(actual[0], full[0]);
            assert!((actual[1][0] - f32::midpoint(original[1][0], full[1][0])).abs() < 1e-6);
            assert_eq!(actual[2], original[2]);
        }
        Ok(())
    }
}
