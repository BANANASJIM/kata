use kata_conform::{Aliases, Report, Standard};

use super::{Error, Mapping, OpSpec, Param, PartTree, from_json, op, param};

pub const STANDARD: &str = include_str!("../../../assets/standard.json");
pub const ALIASES: &str = include_str!("../../../assets/aliases.json");

pub const CONFORM: OpSpec = op(
    "conform",
    "Measure the character's geometry against the standard's geometry profile and judge each item: proportions \
     (head heights, eye and mouth lines, eye whites, joint and skin widths, leg, arm and foot lengths), topology \
     (eye and mouth opening loops and their concentric rings, face and total triangles), separate face parts, rest \
     pose angles and skeleton coverage. Per item: id, family, unit, value, band [min, max] (null is open), target, \
     status pass | fail | unknown, evidence (standard joints with the joints they resolved to, parts, landmarks, \
     notes), location (a model-space point) and, when unknown, what is missing. Unknown never passes. Standard \
     joints resolve through mapping (by standard name, or the humanoid bone name aliases list), then by joint name; \
     standard parts by path, by the role an adapter recorded in a part's source, or by region (default_standard)",
    &[
        param("character", "a character"),
        param("profile", "a profile name from default_standard: female or male"),
        Param {
            default: Some("None"),
            ..param(
                "mapping",
                "{bones: {standard joint or humanoid bone: joint name}, expressions: {...}}; a JSON file for the CLI",
            )
        },
    ],
    &[],
);

pub const DEFAULT_STANDARD: OpSpec = op(
    "default_standard",
    "The bundled standard: the geometry section's joints, part rules, measuring method, metric definitions and the \
     per-profile targets, bands and their sources that conform uses",
    &[],
    &[],
);

pub fn conform(tree: &PartTree, profile: &str, mapping: Option<&Mapping>) -> Result<Report, Error> {
    let standard = Standard::parse(STANDARD).map_err(|e| Error::Input(format!("bundled standard: {e}")))?;
    let aliases: Aliases = from_json("bundled aliases", ALIASES)?;
    kata_conform::conform(tree, &standard, &aliases, profile, mapping).map_err(|e| Error::Input(e.to_string()))
}
