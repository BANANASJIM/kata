//! The part is the bake. Keep the design independent of the current result.
use kata_garment::{
    drape::{Cut, Draft, Fold, Interface, Local, Outline, Region},
    fit::Contact,
};
use kata_kernel::Pose;
use kata_model::{EDIT_TY, JSON_TY, Mesh, OpSpec, PartTree, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    Edit, Error, input, layer,
    modeling::{attached, defaults, generated, generation_receipt, typed},
    parse, part,
    spec::{CHARACTER, PATH, op, param},
    surface::{colliders, frame},
};

const CHANGES: &[&str] = &[
    "<path>/*",
    "relations/attachments",
    "<dependent layers>/*",
    "mapping/expressions",
];

pub const DRAPE: OpSpec = op(
    "garment_drape",
    "Sew named material panels and relax a thin shell with offline VBD. Bake a mesh, keeping the editable pattern. \
     Receipt charts, fit and last_step_m measure the result. Use garment_review for contact and pose reports.",
    &[
        CHARACTER,
        PATH,
        param(
            "pattern",
            "{panels: {ID: {rest: [width,height] or XY grid or {outline:[[x,y],...]}, rows: XYZ placement grid, resolution: [rows,columns], pins: \
             [[u,v]], uv: [u0,v0,u1,v1], guide, grain, fabric, shape_rest, pleat}}, fabrics, interfaces: {ID: {edges: [{panel,edge,range}], gather, allowance}}, \
             seams: {ID: [interface,interface]}, pins: [interface], folds: {ID: {panel,line: \
             [[u,v],...],width,depth,angle,skew,taper,post}}, solve, contacts as surface_review, body, region, blend, \
             material, thickness, layer as surface_panels}. Grids sample independently at resolution (default rows \
             shape), down cross across faces out. For outlines, grid spans the bounding box, resolution adds interior samples. Use perimeter: {panel, range:[a,b]} instead of edges, index N closes to zero. Directed edges as surface_panels, lists concatenate intervals. Whole \
             shorter edges refine. A whole edge matches a chain by material arc. gather divides stitch lengths. allowance is cut margin beyond the stitch line. \
             Panel UV runs [0,1] left to right and top to bottom regardless of texture. Fold width is UV radius, skew \
             (-1,1) broadens the positive side of the directed line, signed depth before and post after solve, taper \
             fades each end over 0..0.5 of line length, angle biases signed material tangent turn. fabric is a key in fabrics or a record \
             {warp,weft,shear,bend:[warp,weft],density,friction,thickness}. grain rotates warp from material +Y. \
             shape_rest: [top,bottom] blends squared rest edge lengths from flat (0) to placed (1). \
             Panel pleat: {kind (knife, box, accordion, gather, ruffle), count, spacing (return layer gap, defaults to fabric thickness), \
             heading (ruffle transition length in m), stitch (sewn length down from top), reverse, memory (0..1), intervals (optional interval counts per repeat), press (signed dihedral spring coefficient in N m per radian, default 0)}. Cut extra row length, specify intervals or divide them evenly. \
             Fabric thickness adds contact radii, independent of mesh thickness. solve: {backend (auto, cpu or gpu), steps (0 for \
             placement), iterations, dt, damping (velocity retained), gravity, density, stretch, shear, bend, guide \
             (placement spring), relaxation, contact (offset stiffness), stitch (tack stiffness), smooth (post passes on simulated displacement), \
             search (DAT proximity), self_gap (null disables self contact)}. Start separated, inspect residuals after \
             post and lining. body binds skin, contacts select frozen obstacles. Use layer_bind with seam to attach trim.",
        )
        .of(Ty::Object("GarmentPattern")).unit("m, degrees, s, kg/m², N/m, guide N/m³, normalized UV").defaults(pattern_defaults),
    ],
    CHANGES,
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["dress = kata.garment_drape(character, 'dress', {'panels': {'front': {'rows': rows, 'rest': [0.32, 0.5], \
                 'resolution': [65, 49]}}})"]);

pub const EDIT: OpSpec = op(
    "garment_edit",
    "Patch a saved pattern by name. Rebuild from placement or freeze all but a local region. Refresh attached layers.",
    &[
        CHARACTER,
        PATH,
        param(
            "edit",
            "{patch: partial garment_drape pattern (objects merge, arrays replace, null deletes), local: optional {panel: \
             ID}, {seam: ID} for adjacent panels or {fold: ID} for old and new support. Omit local on topology changes. \
             Empty edit re-solves against current contacts. Manual skin survives on unchanged topology without body or blend. \
             Local edits keep the unselected exterior positions. A fold-only patch adds the difference between \
             two local solves to the current mesh.",
        )
        .of(Ty::Object("GarmentEdit")).unit("as garment_drape").defaults(edit_defaults),
    ],
        CHANGES,
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edit = kata.garment_edit(dress, 'dress', {'patch': {'folds': {'third': {'post': 0.004}}}, 'local': {'fold': \
                 'third'}})"]);

pub const REVIEW: OpSpec = op(
    "garment_review",
    "Measure the current mesh by panel, fold and seam. Strain compares to material, surface.strain to bind. \
     Crossings name the involved regions. Missing outline hits are null.",
    &[
        CHARACTER,
        PATH,
        param(
            "review",
            "{contacts, poses as surface_review, outline: [{height: Y, axis: horizontal XYZ, extent: [min,max], panel: \
             optional region}]}. Defaults to pattern contacts and bind. Outline gives signed projected errors at both \
             section extrema.",
        )
        .of(Ty::Object("GarmentReview"))
        .unit("m, strain as fraction"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["report = kata.garment_review(dress, 'dress', {'poses': kata.default_poses()['poses']})"]);

fn pattern_defaults() -> Value {
    let mut out = defaults::<Draft>(&json!({"panels":{}}));
    out["panels"]["*"] = defaults::<Cut>(&json!({"rows":[],"rest":[1,1]}));
    out["interfaces"]["*"] = defaults::<Interface>(&json!({"edges":[]}));
    out["folds"]["*"] = defaults::<Fold>(&json!({"panel":"panel","line":[],"width":1}));
    out
}

#[derive(Deserialize, serde::Serialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Change {
    patch: serde_json::Map<String, Value>,
    local: Option<Local>,
}

fn edit_defaults() -> Value {
    json!(Change::default())
}

pub(crate) fn source(mesh: &Mesh) -> Result<&Value, Error> {
    let s = mesh.source.as_ref().ok_or_else(|| input("give a garment_drape part"))?;
    if s.op == DRAPE.name {
        return Ok(&s.params["pattern"]);
    }
    let mut prior = &s.params["on"];
    while let Some(op) = prior.get("op") {
        if op == DRAPE.name {
            return Ok(&prior["params"]["pattern"]);
        }
        prior = &prior["params"]["on"];
    }
    Err(input("give a garment_drape part with its saved pattern"))
}

fn build(tree: &PartTree, path: &str, raw: &Value, op: &OpSpec, region: Option<&Region>) -> Result<Edit, Error> {
    let draft: Draft = typed("pattern", raw)?;
    let key = parse(path)?;
    if draft.body.as_ref() == Some(&key) {
        return Err(input("use a separate body path"));
    }
    let body = draft.body.as_ref().map(|id| part(tree, id.as_str())).transpose()?;
    let names = tree.skeleton.as_ref().map_or(&[][..], |s| &s.names);
    let assembly = draft.assemble().map_err(input)?;
    let mut built = assembly
        .drape(&draft, body, names, &colliders(tree, path, &draft.contacts)?, region)
        .map_err(input)?;
    if op.name == EDIT.name && draft.body.is_none() && draft.blend.is_none() {
        let before = part(tree, path)?;
        let saved = source(before)?;
        if saved["body"].is_null()
            && saved["blend"].is_null()
            && before.indices == built.mesh.indices
            && before.positions.len() == built.mesh.positions.len()
            && before.regions == built.mesh.regions
        {
            built.mesh.joints.clone_from(&before.joints);
            built.mesh.weights.clone_from(&before.weights);
        }
    }
    let fit = assembly.measures(&draft, &built.mesh).map_err(input)?;
    let mut edited = generated(
        attached(tree.clone(), &key, draft.body.as_ref()),
        key.clone(),
        built.mesh,
        &DRAPE,
        &draft,
    )?;
    layer::refresh_from(&mut edited, &key)?;
    let mut receipt = generation_receipt(op.name, tree, &edited, path, "pattern", raw)?
        .with("charts", assembly.layout)
        .with("construction", assembly.construction)
        .with("fit", fit)
        .with("backend", built.backend)
        .with("selected", built.selected)
        .with("last_step_m", built.last_step_m);
    if let Some(old) = tree.parts.get(&key) {
        if old.joints.is_some() && part(&edited, path)?.joints.is_none() {
            receipt
                .losses
                .push(format!("{path}: dropped previous skin, bind again or supply body"));
        }
        if !old.morphs.is_empty() {
            receipt
                .losses
                .push(format!("{path}: reapply {} morphs to the new drape", old.morphs.len()));
        }
    }
    Ok(receipt.into_edit(edited))
}

pub fn drape(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    build(tree, path, raw, &DRAPE, None)
}

fn merge(target: &mut Value, patch: serde_json::Map<String, Value>) {
    for (name, value) in patch {
        if value.is_null() {
            if let Some(obj) = target.as_object_mut() {
                obj.remove(&name);
            }
        } else if let Value::Object(fields) = value {
            if !target[&name].is_object() {
                target[&name] = json!({});
            }
            merge(&mut target[&name], fields);
        } else {
            target[&name] = value;
        }
    }
}

pub fn edit(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let change: Change = typed("edit", raw)?;
    let mesh = part(tree, path)?;
    let mut pattern = source(mesh)?.clone();
    let old: Draft = typed("source.pattern", &pattern)?;
    pattern["material"] = json!(mesh.material);
    pattern["layer"] = json!(mesh.layer);
    let fold_patch =
        matches!(change.local, Some(Local::Fold(_))) && change.patch.len() == 1 && change.patch.contains_key("folds");
    merge(&mut pattern, change.patch);
    let region = change.local.as_ref().map(|local| Region {
        old: &old,
        mesh,
        local,
        fold_patch,
    });
    build(tree, path, &pattern, &EDIT, region.as_ref())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    contacts: Option<Vec<Contact>>,
    poses: Option<Vec<Pose>>,
    #[serde(default)]
    outline: Vec<Outline>,
}

pub fn review(tree: &PartTree, path: &str, raw: &Value) -> Result<Value, Error> {
    let query: Query = typed("review", raw)?;
    let mesh = part(tree, path)?;
    let draft: Draft = typed("source.pattern", source(mesh)?)?;
    let assembly = draft.assemble().map_err(input)?;
    let rules = query.contacts.as_deref().unwrap_or(&draft.contacts);
    let poses = query
        .poses
        .map_or_else(|| vec![None], |poses| poses.into_iter().map(Some).collect());
    let mut frames = Vec::new();
    for pose in &poses {
        let current = frame(tree, pose.as_ref())?;
        let report = assembly
            .review(
                &draft,
                mesh,
                part(&current, path)?,
                &colliders(&current, path, rules)?,
                &query.outline,
            )
            .map_err(input)?;
        let mut row = json!(report);
        row["pose"] = json!(pose.as_ref().map(|p| &p.name));
        frames.push(row);
    }
    Ok(json!({"path":path,"contacts":rules,"frames":frames}))
}

pub fn cloth_motion(
    cloth: crate::Triangles<'_>,
    body: crate::Triangles<'_>,
    vertices: usize,
    settings: &kata_garment::drape::MotionSettings,
) -> Result<(Vec<[f32; 3]>, kata_garment::drape::MotionReport), Error> {
    kata_garment::drape::cloth_motion(cloth.0, cloth.1, body.0, body.1, vertices, settings).map_err(input)
}

fn run_shell(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shell: Value = args.json("shell")?;
    crate::garment_shell(args.character("character")?, args.str("path")?, &shell).map(crate::Out::edit)
}

fn run_drape(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let pattern: Value = args.json("pattern")?;
    drape(args.character("character")?, args.str("path")?, &pattern).map(crate::Out::edit)
}

fn run_edit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let patch: Value = args.json("edit")?;
    edit(args.character("character")?, args.str("path")?, &patch).map(crate::Out::edit)
}

fn run_review(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let request: Value = args.json("review")?;
    review(args.character("character")?, args.str("path")?, &request).map(|report| crate::Out::json(&report))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "garment",
    summary: "garments sewn from named panels",
    ops: &[
        crate::Op::new(crate::core::modeling::GARMENT, run_shell),
        crate::Op::new(DRAPE, run_drape),
        crate::Op::new(EDIT, run_edit),
        crate::Op::new(REVIEW, run_review),
    ],
};
