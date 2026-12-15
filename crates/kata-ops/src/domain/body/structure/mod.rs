mod bones;
mod check;

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use kata_anatomy::structure::{self as st, Bone, Landmarks, Layout};
use kata_lib::project::Projector;
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, op, param};
use crate::{Error, Receipt, input, parse, part, recipe::append};

pub use check::{CHECK, run_check};

const LAYOUT: crate::Param = param(
    "layout",
    "{landmarks: source-frame {name: XYZ}, rules: {landmark: {joint: target joint} | {carry: segment} | {similar: \
     [a, b]}}, segments: ordered [{name, axis: [start, end], side: XYZ or [a, b], kind: rigid|long, optional \
     twist: [a, b], pin: landmark, parts: bone part paths}], body: {from: segment names, passes}, ends: \
     unstretched fraction at each long-bone end, muscles: {part path: {segments, optional attachment_bones: \
     [bone part, bone part], belly_scale, moves: {attachment bone part: {slide_m, turn_deg}}}}, falloff_m, \
     touch_m, limit_m, fit: {rigid: segment names, chains: [[long segment names, each starting where the last \
     ends]], clearance_m: {segment: m}, target_m, turn_deg, hinge_m, stride, rounds, iterations}, \
     joint_m}. Landmark names `mid:a,b` are midpoints",
)
.of(Ty::Object("StructureLayout"))
.unit("m");

const JOINTS: crate::Param = param("joints", "target joint positions {name: XYZ} in the character's frame")
    .of(Ty::Map(&Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float])))
    .unit("m");

const SKIN: crate::Param = param(
    "skin",
    "the closed, outward-wound skin part path the bones settle under",
)
.of(Ty::Str);

pub const ALIGN: OpSpec = op(
    "structure_align",
    "Settle an anatomical atlas's bone parts under the skin, the target joints as hints, and carry its muscle \
     parts with them. Segments are first placed on their landmarks: rigid segments (ribcage, pelvis, vertebrae, \
     scapula, hand, foot) rotate and scale uniformly by their axis ratio; long bones keep their ends at the body \
     size and stretch only the shaft, and one whose ends leave no shaft is invalid_input. Then each fit.rigid \
     segment is refit by one rotation, uniform scale and shift: its axis landmarks' placed targets and a small \
     turn are soft, and its bones keep clearance_m inside the skin. The refit carries its axis landmarks unless \
     an earlier refit or chain placed them. Each fit.chains chain of long bones keeps its first joint and moves \
     the others from their targets so its bones keep their clearance. The cost scales are target_m, turn_deg and \
     hinge_m; every stride-th vertex is fitted, then vertices still too close join for up to rounds rounds. \
     Muscles blend the transforms of their segments by distance to the segments' bones. Each muscle attaches to \
     two bones: its attachment_bones, whose contacts then follow only their own segment, else the two touched \
     bones farthest apart along it. moves, keyed by attachment bone, slide an attachment along or turn it around \
     its segment axis, seated on the bone; slides clamp to limit_m. belly_scale scales the belly's radius at \
     mid-path. The receipt gives body_size, per-segment scales (uniform, joint_to_joint, shaft, twist_deg, \
     pin_offset_m: how far a pin moved the segment), targets_m, offsets_m (how far each joint-ruled landmark \
     settled from its joint), bones (per bone part clearance_m: least distance inside the skin, negative when \
     out, and outside: vertices out), joints (bones of different segments within joint_m in the source: gap_m \
     [source, aligned], negative when they overlap, and each side's segment scale), each muscle's ends and \
     clamped slides {part: {bone: {requested_m, applied_m}}}. Not replayable: to tune, edit layout or joints and \
     rerun on the original character",
    &[CHARACTER, LAYOUT, JOINTS, SKIN],
    &["<parts>/positions", "<parts>/normals", "<parts>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

fn points(mesh: &Mesh) -> Vec<DVec3> {
    mesh.positions.iter().map(|&p| glam::Vec3::from(p).as_dvec3()).collect()
}

fn moved(mesh: &Mesh, positions: &[DVec3], path: &str) -> Mesh {
    let mut out = mesh.clone();
    out.positions = positions
        .iter()
        .map(|p| p.as_vec3().to_array())
        .collect::<Vec<_>>()
        .into();
    out.normals = Some(kata_lib::mesh::vertex_normals(&out.positions, &out.indices));
    crate::recipe::edit::checkpoint(&mut out.recipe, mesh);
    append(&mut out, ALIGN.name, json!({"path": path}));
    out
}

struct Surfaces<'a> {
    tree: &'a PartTree,
    built: BTreeMap<String, Arc<Projector>>,
}

impl<'a> Surfaces<'a> {
    const fn new(tree: &'a PartTree) -> Self {
        Self {
            tree,
            built: BTreeMap::new(),
        }
    }

    fn get(&mut self, path: &str) -> Result<Arc<Projector>, Error> {
        if let Some(p) = self.built.get(path) {
            return Ok(p.clone());
        }
        let surface = Arc::new(crate::geometry::projector(part(self.tree, path)?, path, None)?);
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
            .ok_or_else(|| input(format!("muscle segment {name} is not a layout segment")))?;
        let axis = (
            st::landmark(&layout.landmarks, &segment.axis[0]).map_err(input)?,
            st::landmark(&layout.landmarks, &segment.axis[1]).map_err(input)?,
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

fn skin(tree: &PartTree, path: &str) -> Result<Projector, Error> {
    crate::geometry::projector(part(tree, path)?, path, None)
}

/// Settle the source bones under the skin.
fn alignment(source: &PartTree, layout: &Layout, joints: &Landmarks, skin: &Projector) -> Result<st::Alignment, Error> {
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
        skin: st::Skin::new(skin).map_err(input)?,
        bones,
    };
    st::align(layout, joints, &under).map_err(input)
}

fn attachment(
    layout: &Layout,
    muscle: &st::Muscle,
    path: &str,
    points: &[DVec3],
    bones: &[Bone<'_>],
) -> Result<st::Ends, Error> {
    st::find_ends(points, bones, layout.touch_m, muscle.attachment_bones.as_ref())
        .map_err(|e| input(format!("{path}: {e}")))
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
        return Err(input(format!(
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

pub fn align(tree: &PartTree, layout: &Layout, joints: &Landmarks, skin_path: &str) -> Result<crate::Edit, Error> {
    let surface = skin(tree, skin_path)?;
    let aligned = alignment(tree, layout, joints, &surface)?;
    let mut value = tree.clone();
    for segment in &layout.segments {
        let t = &aligned.transforms[&segment.name];
        for path in &segment.parts {
            let mesh = part(tree, path)?;
            let placed: Vec<DVec3> = points(mesh).into_iter().map(|p| t.apply(p)).collect();
            value.parts.insert(parse(path)?, moved(mesh, &placed, path));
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
            st::shape_belly(&mut placed, &found, scale).map_err(|e| input(format!("{path}: {e}")))?;
        }
        value.parts.insert(parse(path)?, moved(mesh, &placed, path));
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
    let mut receipt = Receipt::new(ALIGN.name, tree, &value);
    receipt.repeat_with(json!({"layout": layout, "joints": joints, "skin": skin_path}));
    Ok(receipt
        .with("body_size", aligned.body)
        .with("segments", segments)
        .with("targets_m", aligned.target)
        .with("offsets_m", aligned.offsets)
        .with("bones", clearance)
        .with("joints", meeting)
        .with("ends", ends)
        .with("clamped", clamped)
        .into_edit(value))
}

pub fn run_align(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    align(
        args.character("character")?,
        &args.json("layout")?,
        &args.json("joints")?,
        args.str("skin")?,
    )
    .map(crate::Out::edit)
}
