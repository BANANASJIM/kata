use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use kata_anatomy::structure::{self as st, Bone, Landmarks, Layout, Thresholds};
use kata_lib::project::Projector;
use kata_model::{CHARACTER_TY, EDIT_TY, JSON_TY, Mesh, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, op, param};
use crate::{Error, Receipt, input, parse, part, recipe::append};

const LAYOUT: crate::Param = param(
    "layout",
    "{landmarks: source-frame {name: XYZ}, rules: {landmark: {joint: target joint} | {carry: segment} | {similar: \
     [a, b]}}, segments: ordered [{name, axis: [start, end], side: XYZ or [a, b], kind: rigid|long, optional \
     body_cross, twist: [a, b], pin: landmark, parts: bone part paths}], body: {from: segment names, passes}, \
     ends: unstretched fraction at each long-bone end, muscles: {part path: {segments, optional attachment_bones: \
     [bone part, bone part], belly_scale, moves: {attachment bone part: {slide_m, turn_deg}}}}, falloff_m, touch_m, \
     limit_m}. Landmark names `mid:a,b` are midpoints",
)
.of(Ty::Object("StructureLayout"))
.unit("m");

const JOINTS: crate::Param = param("joints", "target joint positions {name: XYZ} in the character's frame")
    .of(Ty::Map(&Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float])))
    .unit("m");

pub const ALIGN: OpSpec = op(
    "structure_align",
    "Align an anatomical atlas's bone parts to target joints and carry its muscle parts with them. Rigid \
     segments (ribcage, pelvis, vertebrae, scapula, hand, foot) rotate and scale uniformly by their axis ratio, or \
     across the axis by the body size with body_cross. Long bones keep their ends at the body size and stretch \
     only the shaft; a long bone whose ends leave no shaft is invalid_input. Muscles blend the transforms of their \
     segments by distance to the segments' bones. Each muscle attaches to two bones: its attachment_bones, whose \
     contacts then follow only their own segment, else the two touched bones farthest apart along it. moves, \
     keyed by attachment bone, slide an attachment along or turn it around its segment axis, seated on the bone; \
     slides clamp to limit_m. belly_scale scales the belly's radius at mid-path. The receipt gives body_size, \
     per-segment scales (uniform, cross, joint_to_joint, shaft, twist_deg, pin_offset_m: how far a pin moved the \
     segment), targets_m, each muscle's ends (its two attachment bones) and clamped slides {part: {bone: \
     {requested_m, applied_m}}}. Not replayable: to tune, edit layout or joints and rerun on the original \
     character",
    &[CHARACTER, LAYOUT, JOINTS],
    &["<parts>/positions", "<parts>/normals", "<parts>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub const CHECK: OpSpec = op(
    "structure_check",
    "Measure an aligned structure against its source: per muscle part its ends and same_bone (only one bone \
     touched), the attachment drift \
     (distance of each originally touching vertex to the same bone after aligning: median, p95, max), the \
     volume ratio over the volume its segments imply, vertices deeper than depth_m inside its segments' bones, \
     and vertices outside the closed skin part if given; per bone part its vertices outside the skin; and for \
     each pair of muscle groups (part path without its last segment) that lie within adjacent_m in the source, \
     the smallest gap before and after. Pure query",
    &[
        CHARACTER,
        param("source", "the character before structure_align").of(CHARACTER_TY),
        LAYOUT,
        JOINTS,
        param("thresholds", "{depth_m, adjacent_m}")
            .of(Ty::Object("StructureThresholds"))
            .unit("m"),
        param("skin", "a closed, outward-wound skin part path; None skips skin checks")
            .of(Ty::Str)
            .optional(),
    ],
    &[],
)
.returns(JSON_TY)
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

impl Surfaces<'_> {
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

fn alignment(layout: &Layout, joints: &Landmarks) -> Result<st::Alignment, Error> {
    st::align(
        &layout.landmarks,
        joints,
        &layout.segments,
        &layout.rules,
        &layout.body,
        layout.ends,
    )
    .map_err(input)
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

pub fn align(tree: &PartTree, layout: &Layout, joints: &Landmarks) -> Result<crate::Edit, Error> {
    let aligned = alignment(layout, joints)?;
    let mut value = tree.clone();
    for segment in &layout.segments {
        let t = &aligned.transforms[&segment.name];
        for path in &segment.parts {
            let mesh = part(tree, path)?;
            let placed: Vec<DVec3> = points(mesh).into_iter().map(|p| t.apply(p)).collect();
            value.parts.insert(parse(path)?, moved(mesh, &placed, path));
        }
    }
    let mut surfaces = Surfaces {
        tree,
        built: BTreeMap::new(),
    };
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
            let row = json!({"uniform": t.size, "cross": t.cross, "joint_to_joint": t.reach / t.length,
                             "shaft": t.shaft(), "twist_deg": t.twist.to_degrees(), "pin_offset_m": t.pin_offset});
            (name.clone(), row)
        })
        .collect();
    let mut receipt = Receipt::new(ALIGN.name, tree, &value);
    receipt.repeat_with(json!({"layout": layout, "joints": joints}));
    Ok(receipt
        .with("body_size", aligned.body)
        .with("segments", segments)
        .with("targets_m", aligned.target)
        .with("ends", ends)
        .with("clamped", clamped)
        .into_edit(value))
}

fn signed(surface: &Projector, p: DVec3) -> f64 {
    surface
        .closest(p.as_vec3().to_array())
        .signed_distance
        .map_or(f64::NAN, f64::from)
}

fn distance(surface: &Projector, p: DVec3) -> f64 {
    f64::from(surface.closest(p.as_vec3().to_array()).distance)
}

fn group(path: &str) -> &str {
    path.rsplit_once('.').map_or(path, |(g, _)| g)
}

pub fn check(
    tree: &PartTree,
    source: &PartTree,
    layout: &Layout,
    joints: &Landmarks,
    thresholds: Thresholds,
    skin: Option<&str>,
) -> Result<Value, Error> {
    let aligned = alignment(layout, joints)?;
    let skin = skin
        .map(|path| crate::geometry::projector(part(tree, path)?, path, None))
        .transpose()?;
    let mut before = Surfaces {
        tree: source,
        built: BTreeMap::new(),
    };
    let mut after = Surfaces {
        tree,
        built: BTreeMap::new(),
    };
    let mut muscles = BTreeMap::new();
    for (path, muscle) in &layout.muscles {
        let span = spans(layout, muscle, &mut before)?;
        let bones = span.bones();
        let was = points(part(source, path)?);
        let now = points(part(tree, path)?);
        let found = attachment(layout, muscle, path, &was, &bones)?;
        let placed = span
            .bones
            .iter()
            .map(|(name, ..)| after.get(name))
            .collect::<Result<Vec<_>, _>>()?;
        let mut drift: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (i, bone) in found.touching.iter().enumerate() {
            if let Some(b) = *bone {
                drift
                    .entry(bones[b].name.to_owned())
                    .or_default()
                    .push(distance(&placed[b], now[i]));
            }
        }
        let weights = weights(layout, muscle, &span, &was, &found);
        #[allow(clippy::cast_precision_loss)]
        let expected: f64 = weights
            .iter()
            .map(|w| {
                w.iter()
                    .zip(&span.names)
                    .map(|(x, n)| x * aligned.transforms[n].volume())
                    .sum::<f64>()
            })
            .sum::<f64>()
            / weights.len() as f64;
        let faces = &part(tree, path)?.indices;
        let ratio = st::volume(&now, faces) / st::volume(&was, faces) / expected;
        let inside = now
            .iter()
            .filter(|p| placed.iter().any(|s| signed(s, **p) < -thresholds.depth_m))
            .count();
        let outside = skin
            .as_ref()
            .map(|s| now.iter().filter(|p| signed(s, **p) > 0.0).count());
        let drift: BTreeMap<_, _> = drift.into_iter().map(|(b, d)| (b, st::spread(d))).collect();
        muscles.insert(
            path.clone(),
            json!({"ends": found.bones.map(|b| bones[b].name), "same_bone": found.bones[0] == found.bones[1],
                   "drift_m": drift, "volume_ratio": ratio, "inside_bone": inside, "outside_skin": outside,
                   "vertices": now.len()}),
        );
    }
    let bones: BTreeMap<_, _> = match &skin {
        Some(s) => layout
            .segments
            .iter()
            .flat_map(|seg| &seg.parts)
            .map(|path| {
                let now = points(part(tree, path)?);
                Ok((path.clone(), now.iter().filter(|p| signed(s, **p) > 0.0).count()))
            })
            .collect::<Result<_, Error>>()?,
        None => BTreeMap::new(),
    };
    let gaps = gaps(tree, source, layout, thresholds.adjacent_m)?;
    Ok(json!({
        "body_size": aligned.body,
        "muscles": muscles,
        "bones_outside_skin": bones,
        "gaps_m": gaps,
    }))
}

fn merged(tree: &PartTree, paths: &[&String]) -> Result<Mesh, Error> {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for path in paths {
        let mesh = part(tree, path)?;
        let base = u32::try_from(positions.len()).map_err(input)?;
        positions.extend(mesh.positions.iter().copied());
        indices.extend(mesh.indices.iter().map(|f| f.map(|i| i + base)));
    }
    Ok(Mesh {
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    })
}

fn gaps(tree: &PartTree, source: &PartTree, layout: &Layout, adjacent: f64) -> Result<BTreeMap<String, Value>, Error> {
    let mut groups: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
    for path in layout.muscles.keys() {
        groups.entry(group(path)).or_default().push(path);
    }
    let meshes = |t: &PartTree| -> Result<BTreeMap<&str, Mesh>, Error> {
        groups.iter().map(|(g, paths)| Ok((*g, merged(t, paths)?))).collect()
    };
    let (was, now) = (meshes(source)?, meshes(tree)?);
    let mut out = BTreeMap::new();
    let names: Vec<&str> = groups.keys().copied().collect();
    for (i, a) in names.iter().enumerate() {
        let near = crate::geometry::projector(&was[a], a, None)?;
        let after = crate::geometry::projector(&now[a], a, None)?;
        for b in &names[i + 1..] {
            let smallest = |surface: &Projector, mesh: &Mesh| {
                points(mesh)
                    .iter()
                    .map(|p| distance(surface, *p))
                    .fold(f64::INFINITY, f64::min)
            };
            let before = smallest(&near, &was[b]);
            if before < adjacent {
                out.insert(
                    format!("{a}|{b}"),
                    json!({"source": before, "aligned": smallest(&after, &now[b])}),
                );
            }
        }
    }
    Ok(out)
}

pub fn run_align(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    align(
        args.character("character")?,
        &args.json("layout")?,
        &args.json("joints")?,
    )
    .map(crate::Out::edit)
}

pub fn run_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    check(
        args.character("character")?,
        args.character("source")?,
        &args.json("layout")?,
        &args.json("joints")?,
        args.json("thresholds")?,
        args.str_opt("skin")?,
    )
    .map(|report| crate::Out::json(&report))
}
