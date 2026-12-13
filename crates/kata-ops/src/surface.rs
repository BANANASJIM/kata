use kata_garment::Pattern;
use kata_lib::section::section;
use kata_model::{EDIT_TY, JSON_TY, Ty};
use serde_json::{Value, json};

use crate::modeling::{attached, defaults, generated, typed};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Edit, Error, OpSpec, PartTree, generation_receipt, parse, part};

pub const SECTION: OpSpec = op(
    "surface_section",
    "Slice a bind mesh into segments {face, points} and sample all radial hits in meters.",
    &[
        CHARACTER,
        PATH,
        param(
            "plane",
            "{origin, normal, optional region, optional rays: [[x,y,z],...]}. Directions project into the \
             plane. radii lists sorted nonnegative distances per ray, [] on a miss. On-plane vertices count as \
             positive, coplanar faces are skipped.",
        )
        .of(Ty::Object("Plane"))
        .unit("m"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["cut = kata.surface_section(character, 'body', {'origin':[0,1,0], 'normal':[0,1,0], 'rays':[[0,0,1]]})"]);

pub const PANELS: OpSpec = op(
    "surface_panels",
    "Sew named 3D panels into one Part with face regions, UV islands and optional lining. Receipt \
             charts locate the front vertices.",
    &[
        CHARACTER,
        PATH,
        param(
            "pattern",
            "{panels: {NAME: {rows: points [R,C,3] or band: {points, width, offset}, columns, uvs, normals}}, \
             seams, thickness, layer, material, hair, body, region, blend}. Give rows or a band. Down cross \
             across faces out. Optional columns resamples each polyline at equal arc intervals, or sets band \
             resolution (default 2). Band projects centers and samples on body by winding, width and offset \
             scalar or per center. Optional uvs and normals are flat row-major lists of vectors. Each seam is \
             two {panel, edge: left|right|top|bottom, range: optional inclusive [start,end]} with equal \
             counts. Reverse indices to flip. Joined positions average, UVs stay split. Positive thickness \
             adds inward lining and boundary rim. hair writes _HAIR_FLOW along columns in UV space. Optional \
             body transfers weights and anchors for follow. Optional blend as garment_shell, per exterior \
             vertex in sorted panel order, first coincident sample wins.",
        )
        .of(Ty::Object("Pattern"))
        .defaults(pattern_defaults)
        .unit("m"),
    ],
    &["<path>/*", "relations/attachments"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "edit = kata.surface_panels(character, 'cloth.panel', {'panels': {'front': {'rows': rows}}, \
             'body': 'body', 'thickness': 0.001})",
]);

fn pattern_defaults() -> Value {
    let mut out = defaults::<Pattern>(&json!({"panels":{}}));
    out["panels"]["*"] = defaults::<kata_lib::panels::Panel>(&json!({}));
    out
}

pub fn surface_section(tree: &PartTree, path: &str, raw: &Value) -> Result<Value, Error> {
    let plane = typed("plane", raw)?;
    Ok(json!(section(part(tree, path)?, &plane).map_err(Error::Input)?))
}

pub fn surface_panels(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let pattern: Pattern = typed("pattern", raw)?;
    let target = parse(path)?;
    if pattern.body.as_ref() == Some(&target) {
        return Err(Error::Input("use a separate path for the attachment surface".into()));
    }
    let body = pattern.body.as_ref().map(|p| part(tree, p.as_str())).transpose()?;
    let names = tree.skeleton.as_ref().map_or(&[][..], |s| &s.names);
    let (mesh, charts) =
        kata_garment::panels(body, names, &pattern).map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let edited = generated(
        attached(tree.clone(), &target, pattern.body.as_ref()),
        target,
        mesh,
        &PANELS,
        &pattern,
    )?;
    Ok(generation_receipt(PANELS.name, tree, &edited, path, "pattern", raw)?
        .with("charts", charts)
        .into_edit(edited))
}
