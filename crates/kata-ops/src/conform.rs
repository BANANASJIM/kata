use kata_conform::{Report, Standard};

use kata_model::{CHARACTER_TY, JSON_TY, Ty};

use super::{Error, Mapping, OpSpec, PartTree, op, param};

pub const STANDARD: &str = include_str!("../../../assets/standard.json");

pub const CONFORM: OpSpec = op(
    "conform",
    "Measure the character's geometry against the standard's geometry profile and judge each item: proportions (head \
     heights, eye and mouth lines, eye whites, joint and skin widths, leg, arm and foot lengths), topology (eye and \
     mouth opening loops and their concentric rings, face and total triangles), separate face parts, rest pose \
     angles and skeleton coverage. Per item: id, family, unit, value, band [min, max] (null is open), target, status \
     pass | fail | unknown, evidence (standard joints with the joints they resolved to, parts, landmarks, notes), \
     location (a model-space point) and, when unknown, what is missing. Unknown never passes. Standard joints \
     resolve through mapping by standard name (like upper_arm.L), then by joint name; joints the standard's \
     secondary patterns name (spring.*) own no vertices. Standard parts resolve by semantic path or region; a part \
     kind no part carries is unknown while any part sits outside the standard paths, and fail otherwise \
     (default_standard)",
    &[
        param("character", "a character").of(CHARACTER_TY),
        param("profile", "a profile name from default_standard: female or male").of(Ty::Str),
        param(
            "mapping",
            "{bones: {standard joint name: joint name}, expressions: {...}}; a JSON file for the CLI; None is the \
             character's own mapping",
        )
        .of(Ty::Object("Mapping"))
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(Ty::Object("ConformReport"))
.errors(&["invalid_input", "unknown_name", "bundled_data"]);

pub const DEFAULT_STANDARD: OpSpec = op(
    "default_standard",
    "The bundled Kata standard with joints, part rules, expression controls, inference rules, geometry profiles \
     for conform and the anatomy definitions, measurement rules and reference bands for anatomy",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub fn conform(tree: &PartTree, profile: &str, mapping: Option<&Mapping>) -> Result<Report, Error> {
    let standard = Standard::parse(STANDARD).map_err(|e| Error::Bundled(format!("bundled standard: {e}")))?;
    kata_conform::conform(tree, &standard, profile, Some(mapping.unwrap_or(&tree.mapping)))
        .map_err(|e| Error::Input(e.to_string()))
}
