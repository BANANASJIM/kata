use crate::Error;
use crate::structure::{self as st, Bone, Landmarks, Layout, bones};
use glam::DVec3;
use kata_lib::project::Projector;
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

pub type Parts = BTreeMap<String, Mesh>;

pub(super) fn part<'a>(tree: &'a Parts, path: &str) -> Result<&'a Mesh, Error> {
    tree.get(path).ok_or_else(|| Error(format!("unknown part {path}")))
}

fn moved(mesh: &Mesh, positions: &[DVec3]) -> Mesh {
    let mut out = mesh.clone();
    out.positions = positions
        .iter()
        .map(|p| p.as_vec3().to_array())
        .collect::<Vec<_>>()
        .into();
    out.normals = Some(kata_lib::mesh::vertex_normals(&out.positions, &out.indices));
    out
}

pub(super) fn points(mesh: &Mesh) -> Vec<DVec3> {
    mesh.positions.iter().map(|&p| glam::Vec3::from(p).as_dvec3()).collect()
}

pub(super) struct Surfaces<'a> {
    tree: &'a Parts,
    built: BTreeMap<String, Arc<Projector>>,
}

impl<'a> Surfaces<'a> {
    pub(super) const fn new(tree: &'a Parts) -> Self {
        Self {
            tree,
            built: BTreeMap::new(),
        }
    }

    pub(super) fn get(&mut self, path: &str) -> Result<Arc<Projector>, Error> {
        if let Some(p) = self.built.get(path) {
            return Ok(p.clone());
        }
        let surface =
            Arc::new(Projector::new(part(self.tree, path)?, None).map_err(|e| Error(format!("{path}: {e}")))?);
        self.built.insert(path.to_owned(), surface.clone());
        Ok(surface)
    }
}

/// A bone part path, its index among the muscle's segments, its surface and its segment axis.
type Spanned = (String, usize, Arc<Projector>, (DVec3, DVec3));

struct Spans {
    names: Vec<String>,
    bones: Vec<Spanned>,
}

fn spans(layout: &Layout, muscle: &st::Muscle, surfaces: &mut Surfaces<'_>) -> Result<Spans, Error> {
    let mut bones = Vec::new();
    for (k, name) in muscle.segments.iter().enumerate() {
        let segment = layout
            .segments
            .iter()
            .find(|s| &s.name == name)
            .ok_or_else(|| Error(format!("muscle segment {name} is not a layout segment")))?;
        let axis = (
            st::landmark(&layout.landmarks, &segment.axis[0])?,
            st::landmark(&layout.landmarks, &segment.axis[1])?,
        );
        for path in &segment.parts {
            bones.push((path.clone(), k, surfaces.get(path)?, axis));
        }
    }
    Ok(Spans {
        names: muscle.segments.clone(),
        bones,
    })
}

impl Spans {
    fn bones(&self) -> Vec<Bone<'_>> {
        self.bones
            .iter()
            .map(|(name, segment, surface, axis)| Bone {
                name,
                segment: *segment,
                surface,
                axis: *axis,
            })
            .collect()
    }
}

/// Settle the source bones under the skin.
fn alignment(source: &Parts, layout: &Layout, joints: &Landmarks, skin: &Projector) -> Result<st::Alignment, Error> {
    let bones = layout
        .segments
        .iter()
        .map(|s| {
            let mut all = Vec::new();
            for path in &s.parts {
                all.extend(points(part(source, path)?));
            }
            Ok((s.name.clone(), all))
        })
        .collect::<Result<_, Error>>()?;
    let under = st::Under {
        skin: st::Skin::new(skin)?,
        bones,
    };
    st::align(layout, joints, &under)
}

fn attachment(
    layout: &Layout,
    muscle: &st::Muscle,
    path: &str,
    points: &[DVec3],
    bones: &[Bone<'_>],
) -> Result<st::Ends, Error> {
    st::find_ends(points, bones, layout.touch_m, muscle.attachment_bones.as_ref())
        .map_err(|e| Error(format!("{path}: {e}")))
}

fn weights(layout: &Layout, muscle: &st::Muscle, span: &Spans, points: &[DVec3], found: &st::Ends) -> Vec<Vec<f64>> {
    let bones = span.bones();
    let mut weights = st::weights(points, &bones, span.names.len(), layout.falloff_m);
    if muscle.attachment_bones.is_some() {
        found.pin(&bones, &mut weights);
    }
    weights
}

/// Each end's move, limited, and the slides the limit clamped.
fn limited(
    layout: &Layout,
    muscle: &st::Muscle,
    path: &str,
    names: [&str; 2],
) -> Result<([st::Move; 2], BTreeMap<String, Value>), Error> {
    if let Some(bone) = muscle.moves.keys().find(|b| !names.contains(&b.as_str())) {
        return Err(Error(format!(
            "{path}: moves name {bone}, which is not one of its ends {names:?}"
        )));
    }
    let moves = names.map(|n| muscle.moves.get(n).copied().unwrap_or_default().limited(layout.limit_m));
    let clamped = muscle
        .moves
        .iter()
        .filter(|(_, m)| m.limited(layout.limit_m) != **m)
        .map(|(b, m)| {
            let applied = m.limited(layout.limit_m).slide_m;
            (b.clone(), json!({"requested_m": m.slide_m, "applied_m": applied}))
        })
        .collect();
    Ok((moves, clamped))
}

pub fn place(
    tree: &Parts,
    layout: &Layout,
    joints: &Landmarks,
    skin: &Mesh,
) -> Result<(Parts, BTreeMap<String, Value>), Error> {
    let surface = Projector::new(skin, None).map_err(|e| Error(format!("skin: {e}")))?;
    let aligned = alignment(tree, layout, joints, &surface)?;
    let mut value = Parts::new();
    for segment in &layout.segments {
        let t = &aligned.transforms[&segment.name];
        for path in &segment.parts {
            let mesh = part(tree, path)?;
            let placed: Vec<DVec3> = points(mesh).into_iter().map(|p| t.apply(p)).collect();
            value.insert(path.clone(), moved(mesh, &placed));
        }
    }
    let mut surfaces = Surfaces::new(tree);
    let mut ends = BTreeMap::new();
    let mut clamped = BTreeMap::new();
    for (path, muscle) in &layout.muscles {
        let mesh = part(tree, path)?;
        let span = spans(layout, muscle, &mut surfaces)?;
        let bones = span.bones();
        let source = points(mesh);
        let found = attachment(layout, muscle, path, &source, &bones)?;
        let names = found.bones.map(|b| bones[b].name);
        let (moves, slides) = limited(layout, muscle, path, names)?;
        let source = st::move_ends(&source, &found, &bones, moves);
        let weights = weights(layout, muscle, &span, &source, &found);
        let transforms: Vec<_> = span.names.iter().map(|n| &aligned.transforms[n]).collect();
        let mut placed = st::carry(&source, &weights, &transforms);
        if let Some(scale) = muscle.belly_scale {
            st::shape_belly(&mut placed, &found, scale).map_err(|e| Error(format!("{path}: {e}")))?;
        }
        value.insert(path.clone(), moved(mesh, &placed));
        ends.insert(path.clone(), names.map(str::to_owned));
        if !slides.is_empty() {
            clamped.insert(path.clone(), slides);
        }
    }
    let segments: BTreeMap<_, _> = aligned
        .transforms
        .iter()
        .map(|(name, t)| {
            let row = json!({"uniform": t.size, "joint_to_joint": t.reach / t.length, "shaft": t.shaft(),
                             "twist_deg": t.twist.to_degrees(), "pin_offset_m": t.pin_offset});
            (name.clone(), row)
        })
        .collect();
    let clearance = bones::clearance(&value, layout, &surface)?;
    let meeting = bones::joints(&value, tree, layout, &aligned)?;
    let report = BTreeMap::from([
        ("body_size".into(), json!(aligned.body)),
        ("segments".into(), json!(segments)),
        ("targets_m".into(), json!(aligned.target)),
        ("offsets_m".into(), json!(aligned.offsets)),
        ("bones".into(), json!(clearance)),
        ("joints".into(), json!(meeting)),
        ("ends".into(), json!(ends)),
        ("clamped".into(), json!(clamped)),
    ]);
    Ok((value, report))
}
