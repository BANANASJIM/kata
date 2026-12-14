use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, part, recipe::append};
use kata_anatomy::tissue::section::{self, Fit, Piece};
use kata_model::{EDIT_TY, JSON_TY, OpSpec, Ty};
use serde_json::{Value, json};

pub const FIT: OpSpec = op(
    "tissue_fit",
    "Measure a star-shaped skin span and register interior solids at corresponding cross sections. \
     Returns an editable profile without the target, per-ray radial_error_m (filtered minus measured), \
     counts of multiple_hits (nearest wins) and empty_sectors [interval, ray] without observed interior. \
     Fit one limb segment at a time. Each ray must hit skin. The prescribed fat thickness is a prior.",
    &[
        CHARACTER,
        PATH,
        param(
            "fit",
            "{axis: {start, end, lateral} (endpoints in meters and a transverse direction), \
        stations: increasing axial fractions, sides: rays per ring, harmonics: angular modes to retain, \
        fat_m: radial thickness per station, sources: [{axis, parts: {solid part path: material key}}], \
        optional fair: {settings, level} as in subd_fair, with vertices numbered station first then ray}. \
        Move centers of freely moving rings and radial samples before building the volume. \
        Each source frame registers to the skin frame. Use closed solids. Sample interior spans halfway between rays and rings.",
        )
        .of(Ty::Object("TissueFit")),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub const MESH: OpSpec = op(
    "tissue_mesh",
    "Build the outer quad cage and a conforming tetrahedral grid from an editable tissue_fit profile. \
     Receipt includes system and pins for tissue_solve, missing (structures without cells) and \
     shared_rigid (node to multiple fixed structures). \
     A rigid cell pins its corners. Interior gaps get support. Overlap resolves rigid first, then in profile order. \
     The end cuts are open on skin. Use tissue_solve with {from_mesh: true} to keep the recipe editable.",
    &[
        CHARACTER,
        PATH,
        param(
            "profile",
            "{axis, rings: [{t, offset_m: transverse pair, core_m: radial samples, fat_m}], \
        sectors: [interval][sector][{name, range: [inner,outer] fractions of core}], materials: {name: key}}.",
        )
        .of(Ty::Object("TissueProfile")),
        param(
            "settings",
            "{layers: radial cells inside fat, rigid, support, fat: material keys, \
        materials: {key: {density, mu, kappa, stretch}}, skin and solver as for tissue_solve}. \
        Use zero density for fixed solids. Fibers follow the span axis.",
        )
        .of(Ty::Object("TissueMesh")),
    ],
    &["{path}/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let target = part(tree, args.str("path")?)?;
    let fit: Fit = args.json("fit")?;
    let meshes = fit
        .sources
        .iter()
        .flat_map(|source| source.parts.keys())
        .map(|path| Ok((path.clone(), part(tree, path)?)))
        .collect::<Result<_, Error>>()?;
    Ok(Out::json(&section::fit(target, &meshes, &fit).map_err(input)?))
}

pub(super) fn generate(params: &Value) -> Result<Piece, Error> {
    let profile = serde_json::from_value(params["profile"].clone()).map_err(input)?;
    let settings = serde_json::from_value(params["settings"].clone()).map_err(input)?;
    section::build(&profile, &settings).map_err(input)
}

pub fn run_mesh(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let profile: Value = args.json("profile")?;
    let settings: Value = args.json("settings")?;
    let params = json!({"path":path,"profile":profile,"settings":settings});
    let Piece {
        mut cage,
        system,
        pins,
        missing,
        shared_rigid,
    } = generate(&params)?;
    cage.normals = Some(kata_lib::mesh::vertex_normals(&cage.positions, &cage.indices));
    append(&mut cage, MESH.name, params);
    let value = crate::insert_part(tree.clone(), parse(path)?, cage)?;
    let mut receipt = Receipt::new(MESH.name, tree, &value)
        .with("system", system)
        .with("pins", pins)
        .with("shared_rigid", shared_rigid)
        .with("missing", &missing);
    if !missing.is_empty() {
        receipt
            .warnings
            .push("Some source structures have no cells. Inspect missing and refine the discretization.".to_string());
    }
    Ok(Out::edit(receipt.into_edit(value)))
}
