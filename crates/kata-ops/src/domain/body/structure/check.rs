use std::collections::BTreeMap;

use glam::DVec3;
use kata_anatomy::structure::{self as st, Landmarks, Layout, Thresholds};
use kata_lib::project::Projector;
use kata_model::{CHARACTER_TY, JSON_TY, Mesh, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use super::bones::{self, side};
use super::{JOINTS, LAYOUT, SKIN, Surfaces, alignment, attachment, points, skin, spans, weights};
use crate::spec::{CHARACTER, op, param};
use crate::{Error, input, part};

pub const CHECK: OpSpec = op(
    "structure_check",
    "Measure a settled structure against its source: per muscle part its ends and same_bone (only one bone \
     touched), the attachment drift (distance of each originally touching vertex to the same bone after \
     aligning: median, p95, max), the volume ratio over the volume its segments imply, vertices deeper than \
     depth_m inside its segments' bones and vertices outside the skin; per bone part its clearance_m (least \
     distance inside the skin, negative when out) and outside (vertices out); joints: bones of different \
     segments within joint_m in the source, their gap_m [source, aligned] (negative when they overlap) and \
     each side's segment scale; and for each pair of muscle groups (part path without its last segment) that \
     lie within adjacent_m in the source, the smallest gap before and after. Pure query",
    &[
        CHARACTER,
        param("source", "the character before structure_align").of(CHARACTER_TY),
        LAYOUT,
        JOINTS,
        param("thresholds", "{depth_m, adjacent_m}")
            .of(Ty::Object("StructureThresholds"))
            .unit("m"),
        SKIN,
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

/// Signed distance to a closed surface; NaN for an open one, which has no inside to be deep in.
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
    skin_path: &str,
) -> Result<Value, Error> {
    let surface = skin(source, skin_path)?;
    let aligned = alignment(source, layout, joints, &surface)?;
    let skin = skin(tree, skin_path)?;
    let mut before = Surfaces::new(source);
    let mut after = Surfaces::new(tree);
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
        let outside = now.iter().filter(|p| side(&skin, **p) > 0.0).count();
        let drift: BTreeMap<_, _> = drift.into_iter().map(|(b, d)| (b, st::spread(d))).collect();
        muscles.insert(
            path.clone(),
            json!({"ends": found.bones.map(|b| bones[b].name), "same_bone": found.bones[0] == found.bones[1],
                   "drift_m": drift, "volume_ratio": ratio, "inside_bone": inside, "outside_skin": outside,
                   "vertices": now.len()}),
        );
    }
    Ok(json!({
        "body_size": aligned.body,
        "muscles": muscles,
        "bones": bones::clearance(tree, layout, &skin)?,
        "joints": bones::joints(tree, source, layout, &aligned)?,
        "gaps_m": gaps(tree, source, layout, thresholds.adjacent_m)?,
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

pub fn run_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    check(
        args.character("character")?,
        args.character("source")?,
        &args.json("layout")?,
        &args.json("joints")?,
        args.json("thresholds")?,
        args.str("skin")?,
    )
    .map(|report| crate::Out::json(&report))
}
