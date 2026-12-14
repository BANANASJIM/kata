#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]
//! Layered eyes: iris, pupil, highlights, sclera, lids and lashes, each a part that follows the face.
mod assemble;
mod data;
mod frame;
mod ink;
mod layers;
mod math;
mod opening;
mod patch;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{ChannelValue, EDIT_TY, Material, Mesh, OpSpec, PartTree, Pbr, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::recipe::replay::{self, Ran, Replay};
use crate::recipe::{defaults_used, flatten, stamp};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, with_material};
use data::{Data, data};

pub(super) const SPEC: OpSpec = op(
    "eye_layers",
    "Generate the eye layers of both eyes from the openings of the head face: iris, pupil and highlights \
     (rotating with the eye joints), sclera, lid wall and lid shadow, lashes and fold line (following the \
     head). Each layer is one part <prefix>.<layer> with a region eye.<side>.<layer> per eye, UVs, skin \
     and the face's morphs carried over, and the material eyes.<layer>. The openings come from the \
     face's eye.<side>.inner and outer corner landmarks on its open boundary. The step reads the face, so \
     revising the head rebuilds the layers and keeps hand edits",
    &[
        CHARACTER,
        param(
            "prefix",
            "the part path the layers go under; None is the bundled prefix",
        )
        .of(Ty::Str)
        .optional()
        .keyword(),
        param("face", "the head face part; None is the bundled one")
            .of(Ty::Str)
            .optional()
            .keyword(),
        param(
            "design",
            "sparse overrides of the bundled eye design: sizes and offsets in opening widths, positive depth \
             recedes, glints a list of {x, y, rx, ry} in iris radii. The recipe stores the resolved design",
        )
        .of(Ty::Object("EyeDesign"))
        .defaults(design_defaults)
        .optional()
        .keyword()
        .unit("opening widths"),
        param(
            "groups",
            "optics (iris, pupil, highlight), socket (sclera, lid, lid_shadow) and ink (lashes, line) to \
             generate; None is all. Existing parts of a chosen group the design no longer makes are removed",
        )
        .of(Ty::List(&Ty::Choice(&["optics", "socket", "ink"])))
        .optional()
        .keyword(),
        param(
            "materials",
            "{layer: material name} to take a layer's material from an existing one; others get a flat default",
        )
        .of(Ty::Map(&Ty::Str))
        .optional()
        .keyword(),
    ],
    &["<prefix>.<layer>/*", "materials/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["edit = kata.eye_layers(character, groups=['optics'], design={'iris_width': 0.6})"]);

fn design_defaults() -> Value {
    data().expect("bundled eyes").design
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Request {
    prefix: Option<String>,
    face: Option<String>,
    design: Option<Value>,
    groups: Option<Vec<String>>,
    materials: BTreeMap<String, String>,
}

impl Request {
    fn read(args: &Args<'_>) -> Result<Self, Error> {
        Ok(Self {
            prefix: args.str_opt("prefix")?.map(str::to_owned),
            face: args.str_opt("face")?.map(str::to_owned),
            design: args.json_opt("design")?,
            groups: args.json_opt("groups")?,
            materials: args.json_opt("materials")?.unwrap_or_default(),
        })
    }
}

fn joint(tree: &PartTree, name: &str) -> Result<u16, Error> {
    let target = tree.mapping.bones.get(name).map_or(name, String::as_str);
    tree.skeleton
        .as_ref()
        .and_then(|skeleton| skeleton.names.iter().position(|n| n == target))
        .and_then(|at| u16::try_from(at).ok())
        .ok_or_else(|| input(format!("expected a mapped {name} joint")))
}

fn material(tree: &PartTree, data: &Data, role: &str, source: Option<&String>, reveal: f64) -> Result<Material, Error> {
    let spec = &data.materials[role];
    let mut material = match source {
        Some(name) => tree.materials.get(name).cloned().ok_or_else(|| {
            input(format!(
                "missing {role} material {name}; add it with with_material first"
            ))
        })?,
        None => Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some(spec.color),
                ..Pbr::default()
            }),
            ..Material::default()
        },
    };
    material.double_sided = Some(true);
    if spec.blend {
        material.alpha_mode = Some(kata_model::AlphaMode::Blend);
    }
    let toon = material.toon.get_or_insert_default();
    toon.class = Some("eye".into());
    let channel = |value: Value| ChannelValue {
        value: Some(value),
        ..ChannelValue::default()
    };
    toon.channels.insert("eye.layer".into(), channel(json!(spec.layer)));
    let reveal = if role == "lashes" { reveal } else { 0. };
    toon.channels
        .insert("eye.see_through_hair".into(), channel(json!(reveal)));
    Ok(material)
}

fn generate(tree: &PartTree, request: &Request) -> Result<(PartTree, Value), Error> {
    let data = data()?;
    let prefix = request.prefix.as_deref().unwrap_or(&data.prefix);
    let face_path = request.face.as_deref().unwrap_or(&data.face);
    let design = data.resolve(request.design.as_ref())?;
    let groups: BTreeSet<String> = request
        .groups
        .clone()
        .unwrap_or_else(|| data.groups.keys().cloned().collect())
        .into_iter()
        .collect();
    if groups.is_empty() {
        return Err(input("choose eye groups from optics, socket, ink"));
    }
    if let Some(unknown) = groups.iter().find(|g| !data.groups.contains_key(*g)) {
        return Err(input(format!(
            "unknown eye group {unknown}; groups: optics, socket, ink"
        )));
    }
    let roles: BTreeSet<&str> = groups
        .iter()
        .flat_map(|g| &data.groups[g])
        .map(String::as_str)
        .collect();
    if let Some(unknown) = request.materials.keys().find(|r| !roles.contains(r.as_str())) {
        return Err(input(format!("unknown eye layer {unknown} for the chosen groups")));
    }
    let face = crate::part(tree, face_path)?;
    let positions: Vec<DVec3> = face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let openings = opening::openings(face)?;
    let built: Vec<_> = openings
        .iter()
        .map(|o| frame::Eye::new(&positions, &face.indices, o, &design, &data).layers(&groups))
        .collect();
    let mut work = tree.clone();
    for role in &roles {
        work.parts.remove(&parse(&format!("{prefix}.{role}"))?);
    }
    let resolved = json!({
        "prefix": prefix,
        "face": face_path,
        "design": design,
        "groups": groups,
        "materials": request.materials,
    });
    let mut made = Vec::new();
    for (at, (role, _)) in built[0].iter().enumerate() {
        let eyes = openings
            .iter()
            .zip(&built)
            .map(|(o, layers)| {
                let side = o.side;
                let name = if data.moving.contains(role) {
                    format!("{}{side}", data.joints.moving)
                } else {
                    data.joints.fixed.clone()
                };
                Ok((side, joint(tree, &name)?, layers[at].1.as_slice()))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let name = format!("eyes.{role}");
        let mut mesh = assemble::part(face, role, data.moving.contains(role), &eyes, &name)?;
        let path: SemanticPath = parse(&format!("{prefix}.{role}"))?;
        let mut params = resolved.clone();
        params["path"] = json!(path);
        stamp(&mut mesh, SPEC.name, params);
        work = with_material(
            &work,
            &name,
            material(tree, &data, role, request.materials.get(role), design.lash_reveal)?,
        )?;
        work = insert_part(work, path.clone(), mesh)?;
        made.push(path);
    }
    Ok((work, json!({"resolved": resolved, "parts": made})))
}

pub(super) fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let request = Request::read(args)?;
    let (edited, info) = generate(tree, &request)?;
    let given = json!({"design": request.design.as_ref().unwrap_or(&Value::Null)});
    let mut receipt = Receipt::new(SPEC.name, tree, &edited).with("parts", &info["parts"]);
    flatten(
        "design",
        &defaults_used(&given["design"], &info["resolved"]["design"]),
        &mut receipt.defaults,
    );
    Ok(Out::edit(receipt.into_edit(edited)))
}

fn replay_layer(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let request: Request = serde_json::from_value(step.params.clone()).map_err(input)?;
    let (edited, _) = generate(tree, &request)?;
    let mesh: Mesh = edited
        .parts
        .get(path)
        .cloned()
        .ok_or_else(|| input(format!("{} made no part {path}", SPEC.name)))?;
    Ok(Ran::from(mesh))
}

pub(super) const REPLAY: Replay = Replay::new(SPEC.name, replay_layer)
    .start()
    .reads(|step| replay::named(step, "/face"));
