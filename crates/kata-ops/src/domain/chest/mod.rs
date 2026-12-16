mod contact;
mod design;
mod fair;
mod fold;
mod footprint;
mod module;
mod profile;
mod release;

use std::collections::BTreeMap;

use glam::Vec3;
use kata_lib::mesh::vertex_normals;
use kata_lib::project::Projector;
use kata_model::{EDIT_TY, MM_PER_M, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::recipe::{append, edit::checkpoint, replay::Ran};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Error, Receipt, input, parse, part, receipt::Status, thresholds, typed};
use design::Footprint;

const MOUNT: OpSpec = op(
    "chest_mount",
    "Mount the breast module on the torso. The module is the skin the shape part moves, picked out by the boxes over \
     the ribs of both sides in the bundled chest standard (ribs 2 to 6, sternal border to mid-axillary line), so the \
     seam is one loop where the shape stops moving the skin. It keeps \
     the skin's point and face IDs, UVs and weights and takes the shape's positions; creases the shape adds over the \
     flat skin past a limit are softened when that lowers them, and the module is pushed off the walls by a margin \
     with the seam held. The seam stays on the skin with the skin's normals and is listed by point ID in column \
     chest.seam and in the receipt. Penetration is measured against the walls: module vertices inside a closed wall \
     and module faces crossing wall faces. Revise the step to change the shape or the footprint.",
    &[
        CHARACTER,
        PATH,
        param("skin", "the torso part the module sits on, like skin_torso").of(Ty::Str),
        param(
            "shape",
            "a part with the skin's vertices and triangles in the same order whose positions hold the breast shape, \
             such as a variation of the same body",
        )
        .of(Ty::Str),
        param(
            "footprint",
            "overrides merged over the bundled footprint: {ribs: {pattern, first, last}, sternum: [part], moving_mm: \
             skin the shape moves less than this is torso}",
        )
        .of(Ty::Object("Footprint"))
        .unit("mm")
        .optional(),
        param(
            "walls",
            "bone and muscle parts the module must stay outside; default every part named bone_* or muscle_*",
        )
        .of(Ty::List(&Ty::Str))
        .optional(),
    ],
    &["{path}/*"],
)
.returns(EDIT_TY)
.errors(&["bundled_data", "invalid_input", "unknown_part"]);

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "chest",
    summary: "Continuous chest profiles on a rest skin and separate modules mounted on the chest wall",
    replays: &[
        crate::recipe::replay::Replay::new(MOUNT.name, replay_mount).reads(reads),
        profile::REPLAY,
    ],
    ops: &[
        crate::Op::new(MOUNT, run_mount),
        crate::Op::new(profile::SPEC, profile::run_profile),
    ],
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    path: String,
    skin: String,
    shape: String,
    #[serde(default)]
    footprint: Option<Value>,
    #[serde(default)]
    walls: Option<Vec<String>>,
}

fn run_mount(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let inputs = Inputs {
        path: args.str("path")?.to_owned(),
        skin: args.str("skin")?.to_owned(),
        shape: args.str("shape")?.to_owned(),
        footprint: args.json_opt("footprint")?,
        walls: args.json_opt("walls")?,
    };
    mount(args.character("character")?, &inputs).map(crate::Out::edit)
}

fn replay_mount(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let inputs: Inputs = typed(MOUNT.name, &step.params)?;
    let mut edit = mount(tree, &inputs)?;
    let mesh = edit
        .value
        .parts
        .remove(path)
        .ok_or_else(|| input(format!("{} made no part {path}", MOUNT.name)))?;
    let notes = Value::Object(std::mem::take(&mut edit.receipt.extras));
    Ok(Ran {
        params: mesh.top().map(|step| step.params.clone()),
        notes: edit.receipt.replay_notes(notes),
        mesh,
    })
}

fn reads(step: &Step) -> Vec<SemanticPath> {
    let Ok(inputs) = typed::<Inputs>(MOUNT.name, &step.params) else {
        return Vec::new();
    };
    let footprint: Option<Footprint> = inputs.footprint.and_then(|v| serde_json::from_value(v).ok());
    let bones = footprint.iter().flat_map(|f| {
        f.sternum
            .iter()
            .cloned()
            .chain(SIDES.iter().flat_map(|(side, _)| f.ribs(side)))
    });
    [inputs.skin, inputs.shape]
        .into_iter()
        .chain(bones)
        .chain(inputs.walls.into_iter().flatten())
        .filter_map(|name| parse(&name).ok())
        .collect()
}

/// The rib pattern's side names and the sign of x on each.
const SIDES: [(&str, f32); 2] = [("L", 1.0), ("R", -1.0)];

/// The module cut where the shape moves the skin, at the shape's positions.
struct Placed {
    module: Mesh,
    cut_rows: Vec<usize>,
    seam: Vec<u32>,
    closed: bool,
    faces: Vec<u32>,
    /// Largest shape offset dropped to put the seam on the skin, m.
    dropped: f32,
    footprint: Value,
}

fn place(tree: &PartTree, inputs: &Inputs, footprint: &Footprint) -> Result<Placed, Error> {
    let skin = part(tree, &inputs.skin)?;
    let shape = part(tree, &inputs.shape)?;
    if shape.positions.len() != skin.positions.len() || shape.indices != skin.indices {
        return Err(input(
            "shape must have the skin's vertices and triangles in the same order",
        ));
    }
    let parts = |names: &[String]| names.iter().map(|n| part(tree, n)).collect::<Result<Vec<_>, _>>();
    let sternum = parts(&footprint.sternum)?;
    let boxes = SIDES
        .iter()
        .map(|&(side, sign)| {
            Ok((
                footprint::wall_box(&parts(&footprint.ribs(side))?, &sternum, sign)?,
                sign,
            ))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let faces = footprint::moving(skin, shape, &boxes, footprint.moving_mm / MM_PER_M)?;
    let module::Cut {
        mesh: mut module,
        rows,
        seam,
        closed,
    } = module::cut(skin, &faces);
    let mut points: Vec<[f32; 3]> = rows.iter().map(|&r| shape.positions[r]).collect();
    let mut dropped = 0.0_f32;
    for &i in &seam {
        let row = rows[i as usize];
        dropped = dropped.max(Vec3::from(shape.positions[row]).distance(Vec3::from(skin.positions[row])));
        points[i as usize] = skin.positions[row];
    }
    module.positions = points.into();
    let footprint = json!({"rib_boxes_m": boxes.iter().map(|(b, _)| b).collect::<Vec<_>>(), "faces": faces.len()});
    Ok(Placed {
        module,
        cut_rows: rows,
        seam,
        closed,
        faces,
        dropped,
        footprint,
    })
}

/// The whole skin as it will look once both sides are welded: the shape where it moves the skin, this module on top.
fn assembled(skin: &Mesh, shape: &Mesh, moving_m: f32, placed: &Placed) -> Vec<[f32; 3]> {
    let mut points: Vec<[f32; 3]> = skin
        .positions
        .iter()
        .zip(shape.positions.iter())
        .map(|(&s, &p)| {
            if Vec3::from(p).distance(Vec3::from(s)) > moving_m {
                p
            } else {
                s
            }
        })
        .collect();
    for (&row, &p) in placed.cut_rows.iter().zip(placed.module.positions.iter()) {
        points[row] = p;
    }
    points
}

/// Soften creases past the limit when that lowers the sharpest one. Returns the folds before and after, degrees, and
/// the largest move, m.
fn soften(skin: &Mesh, shape: &Mesh, moving_m: f32, placed: &mut Placed, fold: &design::Fold) -> (f32, f32, f32) {
    let before = fold::added(
        skin,
        &assembled(skin, shape, moving_m, placed),
        &placed.faces,
        fold.soften_deg,
    );
    if before.sharp.is_empty() {
        return (before.max_deg, before.max_deg, 0.0);
    }
    let local: BTreeMap<usize, usize> = placed.cut_rows.iter().enumerate().map(|(i, &r)| (r, i)).collect();
    let sharp: Vec<usize> = before.sharp.iter().filter_map(|r| local.get(r).copied()).collect();
    let offsets: Vec<Vec3> = placed
        .cut_rows
        .iter()
        .zip(placed.module.positions.iter())
        .map(|(&r, &p)| Vec3::from(p) - Vec3::from(skin.positions[r]))
        .collect();
    let smoothed = fair::smoothed(&placed.module, &offsets, &sharp, &placed.seam, fold);
    let kept = placed.module.positions.clone();
    placed.module.positions = placed
        .cut_rows
        .iter()
        .zip(&smoothed)
        .map(|(&r, o)| (Vec3::from(skin.positions[r]) + *o).to_array())
        .collect::<Vec<_>>()
        .into();
    let after = fold::added(
        skin,
        &assembled(skin, shape, moving_m, placed),
        &placed.faces,
        fold.soften_deg,
    );
    if after.max_deg >= before.max_deg {
        placed.module.positions = kept;
        return (before.max_deg, before.max_deg, 0.0);
    }
    let moved = offsets
        .iter()
        .zip(&smoothed)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, f32::max);
    (before.max_deg, after.max_deg, moved)
}

fn wall_names(tree: &PartTree, inputs: &Inputs, standard: &design::Standard) -> Vec<String> {
    inputs.walls.clone().unwrap_or_else(|| {
        tree.parts
            .keys()
            .map(|n| n.as_str().to_owned())
            .filter(|n| standard.walls.iter().any(|prefix| n.starts_with(prefix.as_str())))
            .collect()
    })
}

/// Gives the seam the skin's normals and returns how far the seam lies from the skin, m.
fn match_seam(skin: &Mesh, placed: &mut Placed) -> Result<f32, Error> {
    let skin_normals = skin
        .normals
        .clone()
        .unwrap_or_else(|| vertex_normals(&skin.positions, &skin.indices));
    let module = &mut placed.module;
    let mut normals = vertex_normals(&module.positions, &module.indices).to_vec();
    let projector = Projector::new(skin, None).map_err(input)?;
    let mut on_skin = 0.0_f32;
    for &i in &placed.seam {
        let i = i as usize;
        normals[i] = skin_normals[placed.cut_rows[i]];
        on_skin = on_skin.max(projector.closest(module.positions[i]).distance);
    }
    module.normals = Some(normals.into());
    Ok(on_skin)
}

struct Readings {
    dropped: f32,
    inside: usize,
    crossing: usize,
    clearance: f32,
    on_skin: f32,
    folds: (f32, f32, f32),
    fold_final: f32,
    pushed: f32,
}

fn mount(tree: &PartTree, inputs: &Inputs) -> Result<crate::Edit, Error> {
    let standard = design::standard()?;
    let footprint = standard.footprint.resolve(inputs.footprint.as_ref())?;
    let (skin, shape) = (part(tree, &inputs.skin)?, part(tree, &inputs.shape)?);
    let moving_m = footprint.moving_mm / MM_PER_M;
    let mut placed = place(tree, inputs, &footprint)?;
    let folds = soften(skin, shape, moving_m, &mut placed, &standard.fold);
    let names = wall_names(tree, inputs, &standard);
    let walls = names
        .iter()
        .map(|n| Ok((n.as_str(), part(tree, n)?)))
        .collect::<Result<Vec<_>, Error>>()?;
    let mobility = release::weights(&placed.module, &placed.seam, standard.release_mm / MM_PER_M);
    let pushed = contact::clear(&mut placed.module, &walls, &mobility, &standard.clear)?;
    let touch = thresholds()?.touch;
    let measured: BTreeMap<_, _> = walls
        .iter()
        .map(|(n, wall)| ((*n).to_owned(), contact::against(&placed.module, wall, touch)))
        .collect();
    let fold_final = fold::added(
        skin,
        &assembled(skin, shape, moving_m, &placed),
        &placed.faces,
        standard.fold.max_deg,
    )
    .max_deg;
    let on_skin = match_seam(skin, &mut placed)?;
    let readings = Readings {
        dropped: placed.dropped,
        inside: measured.values().map(|w| w.inside).sum(),
        crossing: measured.values().map(|w| w.crossing).sum(),
        clearance: measured.values().map(|w| w.clearance_m).fold(f32::MAX, f32::min),
        on_skin,
        folds,
        fold_final,
        pushed,
    };
    let params = json!({"path": inputs.path, "skin": inputs.skin, "shape": inputs.shape,
                        "footprint": serde_json::to_value(&footprint).map_err(input)?, "walls": names});
    let path = parse(&inputs.path)?;
    let mut module = std::mem::take(&mut placed.module);
    checkpoint(&mut module.recipe, skin);
    append(&mut module, MOUNT.name, params.clone());
    let value = crate::insert_part(tree.clone(), path.clone(), module)?;
    let mut receipt = Receipt::new(MOUNT.name, tree, &value);
    receipt.repeat_with(params);
    record(&mut receipt, &readings, &standard, touch, placed.closed);
    let open: Vec<_> = measured
        .iter()
        .filter(|(_, w)| w.open)
        .map(|(n, _)| n.clone())
        .collect();
    if !open.is_empty() {
        receipt.warnings.push(format!(
            "Not closed solids, vertices inside not measured: {}",
            open.join(", ")
        ));
    }
    let ids = value.parts[&path].point_keys();
    let mut sources = standard.footprint.sources;
    sources.extend(standard.sources);
    Ok(receipt
        .with(
            "seam",
            json!({"name": standard.seam,
                             "point_ids": placed.seam.iter().map(|&i| ids[i as usize]).collect::<Vec<_>>()}),
        )
        .with("footprint", placed.footprint)
        .with("walls", measured)
        .with("sources", sources)
        .into_edit(value))
}

fn record(receipt: &mut Receipt, r: &Readings, standard: &design::Standard, touch: f32, closed: bool) {
    let readings = &mut receipt.readings;
    let max_fold = standard.fold.max_deg;
    readings.check(
        "module vertices inside the wall",
        Status::tested(r.inside == 0),
        0,
        r.inside,
        "count",
    );
    readings.check(
        "module faces crossing the wall",
        Status::tested(r.crossing == 0),
        0,
        r.crossing,
        "count",
    );
    readings.check("seam is one closed loop", Status::tested(closed), true, closed, "bool");
    readings.check(
        "seam distance to skin",
        Status::tested(r.on_skin <= touch),
        touch * MM_PER_M,
        r.on_skin * MM_PER_M,
        "mm",
    );
    readings.check(
        "sharpest crease added over the flat skin",
        Status::tested(r.fold_final <= max_fold),
        max_fold,
        r.fold_final,
        "deg",
    );
    readings.effect("shape offset dropped on the seam", 0, r.dropped * MM_PER_M, "mm");
    readings.effect("sharpest crease the shape brings", 0, r.folds.0, "deg");
    readings.effect("sharpest crease after softening", 0, r.folds.1, "deg");
    readings.effect("softened", 0, r.folds.2 * MM_PER_M, "mm");
    readings.effect("pushed off the wall", 0, r.pushed * MM_PER_M, "mm");
    readings.effect("wall clearance", standard.clear.margin_mm, r.clearance * MM_PER_M, "mm");
}
