use kata_annotate::Annotation;
use kata_model::{EDIT_TY, Footprint, JSON_TY, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, op, param};
use crate::{Args, Edit, Error, Out, Receipt};

pub const DEFAULT_STANDARD: OpSpec = op(
    "default_standard",
    "The bundled Kata standard with joints, part rules, expression controls, inference rules, geometry measured on \
     game models by body type, anatomical measures and the parametric template schema",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const ANNOTATE: OpSpec = op(
    "annotate",
    "Describe a character in the Kata standard (default_standard()). Maps its joints to Kata joint names (the \
     humanoid by the source's names, every other joint into a namespace like spring.hair or extra), names each \
     part by role (body.skin, head.face, eye.L.iris, hair.front, cloth.skirt...) with regions and landmarks, \
     finds expression controls and composes the compound expressions, turns a character that faces -Z to face \
     +Z, and bakes the standard rest pose. Keeps what the character already has (a VRM's humanoid and \
     expressions, standard paths, landmarks) as authored. The receipt holds, per joint, part, landmark and \
     expression its status (authored | inferred | composed | missing), confidence and evidence; the source map \
     used and the scores that chose it; whether it turned; the rest-pose turns; normalizations; losses",
    &[
        CHARACTER,
        param(
            "source",
            "the source map whose names to read (sources()): generic, vroid, mmd, mixamo; None picks the one \
             whose joint names match best",
        )
        .of(Ty::Choice(&["generic", "vroid", "mmd", "mixamo"]))
        .optional(),
        param(
            "rest",
            "bake the standard rest pose (A-pose); False keeps the source's rest",
        )
        .of(Ty::Bool)
        .or("True"),
    ],
    &[],
)
.footprint(Footprint {
    changes: &[
        "<part>/* (parts get standard semantic paths, regions and landmarks)",
        "skeleton/* (a facing turn, then the standard rest pose)",
        "mapping/*",
        "relations/* (renamed parts)",
        "standard",
    ],
    knock_on: &[
        "positions, normals and morph deltas follow the facing turn and the rest pose as bake_rest_pose moves \
         them; unskinned parts turn with the facing, and follow the rest pose only through a rigid attachment",
        "vertices no face uses are dropped; face numbers, regions and landmarks stay",
    ],
    side_effects: &["paths change, so scripts that named the source paths need the report's parts[].from"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "bundled_data"])
.examples(&["edit = kata.annotate(kata.load(\"avatar.vrm\")[0])\nprint(edit.receipt.summary())"]);

fn annotated(tree: &PartTree, source: Option<&str>, rest: bool) -> Result<(PartTree, Annotation), Error> {
    kata_annotate::annotate(tree, source, rest).map_err(|error| match error {
        kata_annotate::Error::Input(message) => Error::Input(message).suggest("kata.sources()"),
        kata_annotate::Error::Data(message) => Error::Input(message),
    })
}
pub fn annotate(tree: &PartTree, source: Option<&str>, rest: bool) -> Result<Edit, Error> {
    let (annotated, annotation) = annotated(tree, source, rest)?;
    let mut receipt = Receipt::new("annotate", tree, &annotated);
    let Value::Object(mut report) = json!(annotation) else {
        unreachable!("an annotation serializes to an object")
    };
    if let Some(Value::Array(losses)) = report.remove("losses") {
        receipt.losses = losses
            .iter()
            .filter_map(|loss| loss.as_str().map(str::to_owned))
            .collect();
    }
    if source.is_none() {
        receipt
            .defaults
            .push("source: the map whose joint names match best (see source)".to_owned());
    }
    for (kind, counts) in report.get("summary").and_then(Value::as_object).into_iter().flatten() {
        if let Some(missing) = counts.get("missing").and_then(Value::as_u64).filter(|&n| n > 0) {
            receipt.warnings.push(format!("{missing} {kind} missing (see {kind})"));
        }
    }
    receipt.extras = report;
    Ok(receipt.into_edit(annotated))
}

pub(super) fn run_annotate(args: &Args<'_>) -> Result<Out, Error> {
    annotate(
        args.character("character")?,
        args.str_opt("source")?,
        args.json("rest")?,
    )
    .map(Out::edit)
}
