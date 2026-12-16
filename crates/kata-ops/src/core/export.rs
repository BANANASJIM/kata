use kata_export::{Kind, Manifest, Profile};
use kata_model::{CHARACTER_TY, Mapping, OpSpec, PartTree, RECEIPT_TY, Ty};
use serde_json::Map;

use crate::spec::{MAPPING, op, param};
use crate::{Args, Error, OWN_MAPPING, Out, Receipt};

pub const EXPORT: OpSpec = op(
    "export",
    "Write a lossy copy in another format and return what it lost or changed; the character is unchanged. A \
     profile with a rest pose (vrm1: the T-pose VRM 1.0 requires) turns the mapped bones it aims (arms, hands, \
     fingers) to it and bakes that as the rest, as bake_rest_pose does, and lists each turn. For plain glTF, the manifest \
     includes the character's own mapping when present so with_mapping can restore it",
    &[
        param("character", "a character").of(CHARACTER_TY),
        param(
            "profile",
            "a built-in profile name (vrm1 or gltf) or the path of a profile JSON file",
        )
        .of(Ty::Str),
        MAPPING.optional(),
        param(
            "meta",
            "format metadata the profile requires, like name and authors; a JSON file for the CLI",
        )
        .of(Ty::Object("Meta"))
        .optional(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, RECEIPT_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data"])
.examples(&[
    "data, receipt = kata.export(character, \"vrm1\", meta={\"name\": \"A\", \"authors\": \
     [\"me\"]})\nprint(receipt.losses)",
]);

pub fn export(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<(Vec<u8>, Manifest), Error> {
    let result = distribution(tree, profile, mapping, meta)?;
    Ok((result.bytes, result.manifest))
}

pub fn distribution(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<kata_export::Distribution, Error> {
    if profile == kata_export::CORE {
        return Ok(kata_export::core(tree)?);
    }
    let profile = match Profile::builtin(profile) {
        Some(profile) => profile,
        None => Profile::parse(&std::fs::read_to_string(profile).map_err(|_| {
            let mut names = Profile::builtin_names();
            names.push(kata_export::CORE);
            let message = format!(
                "no profile {profile}; built-in profiles: {}; or give the path of a profile JSON file",
                names.join(", ")
            );
            Error::unknown("unknown_name", profile, names, message)
        })?)?,
    };
    let invalid = |what: &'static str| move |error: serde_json::Error| Error::Input(format!("{what}: {error}"));
    Ok(kata_export::vrm(
        tree,
        &profile,
        &mapping
            .map(serde_json::from_str::<Mapping>)
            .transpose()
            .map_err(invalid("mapping"))?
            .unwrap_or_else(|| tree.mapping.clone()),
        &meta
            .map_or_else(|| Ok(Map::new()), serde_json::from_str)
            .map_err(invalid("meta"))?,
    )?)
}
/// The exported bytes and a receipt: what the copy lost, converted or defaulted; the character is unchanged.
pub fn export_receipt(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<(Vec<u8>, Receipt), Error> {
    let (bytes, manifest) = export(tree, profile, mapping, meta)?;
    let mut receipt = Receipt::new("export", tree, tree);
    receipt.mode = crate::receipt::Mode::Report;
    for entry in &manifest {
        let line = format!("{}: {}", entry.subject, entry.note);
        match entry.kind {
            Kind::Dropped => receipt.losses.push(line),
            Kind::Converted => receipt.warnings.push(format!("converted {line}")),
            Kind::Defaulted => receipt.defaults.push(line),
            Kind::Suspect => receipt.warnings.push(line),
        }
    }
    if mapping.is_none() {
        receipt.defaults.push(OWN_MAPPING.to_owned());
    }
    Ok((bytes, receipt.with("manifest", manifest)))
}

pub(super) fn run_export(args: &Args<'_>) -> Result<Out, Error> {
    let mapping = args.text_opt("mapping")?;
    let meta = args.text_opt("meta")?;
    let (bytes, receipt) = export_receipt(
        args.character("character")?,
        args.str("profile")?,
        mapping.as_deref(),
        meta.as_deref(),
    )?;
    crate::board::exported(&bytes);
    Ok(Out::Tuple(vec![Out::Bytes(bytes), Out::Receipt(Box::new(receipt))]))
}
