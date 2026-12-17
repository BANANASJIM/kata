//! Shading programs: the ABI, the built-in programs, and checking an agent's own.

mod normals;

use std::collections::BTreeMap;
use std::path::Path;

use kata_model::{
    Attribute, ChannelValue, EDIT_TY, Image, JSON_TY, OpSpec, Param, PartTree, Sampler, TextureRef, Ty, Wrap,
};
use kata_view::{ABI, ABI_SOURCE, LIGHTS, Program, threshold};
use serde_json::{Map, Value, json};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Edit, Error, RECIPE, Receipt, bundled, input, part, with_image, with_material, with_part};

pub const DEFAULT_SHADING: OpSpec = op(
    "default_shading",
    "Returns debug effect names, face chart defaults, plus the shading ABI and programs {abi, abi_source: the WGSL declarations every \
     program sees (LIGHTS is the light count, lights), lights, default: the program render uses, programs: {name: \
     {manifest, source}}}. A program defines fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult; \
     the built-ins are examples on the same ABI, to copy and change",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

const MANIFEST: Param = param(
    "manifest",
    "a manifest file, its source WGSL file named relative to it, or the manifest as a value {abi: kata.shading/1, \
     name, source: the WGSL file name, used in diagnostics, inputs: {name: {semantic: a registry channel or your \
     own (studio.*), type: f32 | vec2 | vec3 | vec4 | u32 | i32 | bool, default (required where the registry has \
     none), range, and for your own channels colorSpace, component, sampling}}, params: {name: {type, default}}, \
     passes: [{id, entry}] starting with surface, optional hull (also defines extrude(uv0,uv1) returning width \
     and depth offset), cornea and reveal. Read input with read_<name>(uv_<name>(g)), presence with has_<name>(), \
     a param with params.<name>. displacedAlpha tests output alpha for a resampled cutout or BLEND. raw uses \
     float32 with no blending",
)
.of(Ty::Union(&[Ty::File, Ty::Object("Manifest")]));
const SOURCE: Param = param(
    "source",
    "the WGSL when manifest is a value; None reads the manifest's source file",
)
.of(Ty::Str)
.optional();

pub const LOAD_SHADING: OpSpec = op(
    "load_shading",
    "Check a shading program against the ABI: the manifest's types (errors name the JSON pointer, what was \
     expected and what was found), then the WGSL with naga (errors name the file, line and column, with the line). \
     Returns {manifest, source, reads}, a value render takes as shading; reads lists what the entry can reach: \
     surface fields, inputs and other material data (ramp), from which render's coverage reports the material \
     data the program leaves unread and the defaults its inputs take",
    &[MANIFEST, SOURCE],
    &[],
)
.returns(crate::spec::PROGRAM_TY)
.errors(&["invalid_input", "io"])
.examples(&[
    "rim = kata.load_shading(\"examples/shading/rim.json\")\nr = kata.render(c, shading=rim)\nprint(r.summary[\"coverage\"])",
]);

pub fn default_shading() -> Result<Value, Error> {
    let bundle: Value = bundled("bundled recipe", RECIPE)?;
    let programs: Map<String, Value> = kata_view::builtins()
        .map(|(manifest, source)| {
            (
                manifest["name"].as_str().unwrap_or_default().to_owned(),
                json!({"manifest": manifest, "source": source}),
            )
        })
        .collect();
    Ok(json!({
        "abi": ABI,
        "abi_source": ABI_SOURCE,
        "debug":kata_view::DEBUG,
        "face":settings(threshold::FACE,None)?,
        "normals":normals::defaults()?,
        "lights": LIGHTS,
        "default": bundle["options"]["shading"]["program"],
        "programs": programs,
    }))
}

/// A program from a manifest file, its source read from beside it.
pub fn load_file(manifest: &Path) -> Result<Program, Error> {
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|source| Error::Io {
            file: path.display().to_string(),
            source,
        })
    };
    let value: Value = crate::from_json(&manifest.display().to_string(), &read(manifest)?)?;
    let source = match value["source"].as_str() {
        Some(file) => read(&manifest.parent().unwrap_or_else(|| Path::new("")).join(file))?,
        None => String::new(),
    };
    Ok(Program::load(&value, &source)?)
}

pub const FACE_THRESHOLD: OpSpec = op(
    "face_threshold",
    "Generate a linear 16-bit angular shadow map on a free UV set and bind a private face material. \
     Keeps existing UVs and other users of the material. The receipt gives settings and binding.",
    &[
        CHARACTER,
        PATH,
        param(
            "settings",
            "Override default_shading()['face']. contours are [absolute yaw degrees, shadow edge in half widths \
             from the nose]. nose is a landmark name, nose_height its fallback fraction from the bottom. \
             nose_radius, nose_shadow and cheek shape the boundary. detail controls lip and nose accents. \
             resolution is the PNG side in pixels. targets replaces contours with increasing [yaw degrees, image name] \
             pairs in 0..180. Use square black (shadow) and white (lit) images of that size. Once dark, a texel \
             stays dark. conflicts lists ignored relighting by yaw, pixel count and [row, first, last] inclusive runs.",
        )
        .of(Ty::Object("FaceThreshold"))
        .optional()
        .keyword(),
    ],
    &["<path>/*", "images/<name>/*", "materials/<name>/*"],
)
.returns(EDIT_TY)
.errors(&["unknown_part", "invalid_input", "render", "bundled_data"]);

pub const OUTLINE_NORMALS: OpSpec = op(
    "outline_normals",
    "Bake angle-weighted normals across equal positions in one part. Region multipliers write \
     _KATA_OUTLINE_WIDTH. The smallest wins at shared vertices.",
    &[
        CHARACTER,
        PATH,
        param("widths", "region to width multiplier. None preserves existing widths")
            .of(Ty::Map(&Ty::Float))
            .unit("ratio")
            .optional()
            .keyword(),
    ],
    &["<path>/attributes.*", "<path>/recipe"],
)
.returns(EDIT_TY)
.errors(&["unknown_part", "invalid_input"]);

fn settings(data: &str, overrides: Option<Map<String, Value>>) -> Result<Value, Error> {
    let mut result: Map<_, _> = bundled("shading", data)?;
    result.extend(overrides.unwrap_or_default());
    Ok(Value::Object(result))
}

fn private_name<T>(library: &BTreeMap<String, T>, base: String) -> String {
    if !library.contains_key(&base) {
        return base;
    }
    (2..=library.len() + 1)
        .map(|i| format!("{base}.{i}"))
        .find(|n| !library.contains_key(n))
        .expect("finite library")
}

fn bind_face(toon: &mut kata_model::Toon, image_name: &str, coord: u32, detail: f32) {
    let clamp = Some(Wrap::ClampToEdge);
    let texture = TextureRef {
        tex_coord: Some(coord),
        sampler: Some(Sampler {
            wrap_s: clamp,
            wrap_t: clamp,
            ..Sampler::default()
        }),
        ..TextureRef::new(image_name.to_owned())
    };
    toon.class = Some("face".into());
    toon.channels.insert(
        "face.detail".into(),
        ChannelValue {
            value: Some(json!(detail)),
            ..ChannelValue::default()
        },
    );
    toon.channels.insert(
        "face.threshold".into(),
        ChannelValue {
            texture: Some(texture),
            ..ChannelValue::default()
        },
    );
}

pub fn face_threshold(tree: &PartTree, path: &str, overrides: Option<Map<String, Value>>) -> Result<Edit, Error> {
    let mut mesh = part(tree, path)?.clone();
    let options = settings(threshold::FACE, overrides)?;
    let face: threshold::Face = crate::typed("settings", &options)?;
    let threshold::Chart { uv, png, conflicts } = face.chart(&mesh, &tree.images)?;
    let image_key = format!("{path}.threshold");
    let material_key = format!("{path}.face");
    let mut material = mesh
        .material
        .as_ref()
        .and_then(|n| tree.materials.get(n))
        .cloned()
        .unwrap_or_default();
    let toon = material.toon.get_or_insert_default();
    let generated = toon
        .channels
        .get("face.threshold")
        .and_then(|c| c.texture.as_ref())
        .filter(|t| {
            t.image.starts_with(&image_key) && mesh.material.as_ref().is_some_and(|n| n.starts_with(&material_key))
        });
    let reusable = generated.is_some() && tree.parts.values().filter(|m| m.material == mesh.material).count() == 1;
    let name = mesh
        .material
        .clone()
        .filter(|_| reusable)
        .unwrap_or_else(|| private_name(&tree.materials, material_key));
    let image_name = generated
        .filter(|t| {
            reusable
                && !face.targets.iter().any(|(_, key)| key == &t.image)
                && tree
                    .materials
                    .values()
                    .flat_map(kata_model::Material::textures)
                    .filter(|r| r.image == t.image)
                    .count()
                    == 1
        })
        .map_or_else(|| private_name(&tree.images, image_key), |t| t.image.clone());
    let coord = generated
        .and_then(|t| t.tex_coord)
        .unwrap_or_else(|| u32::from(mesh.uvs.is_some()));
    if coord == 0 {
        mesh.uvs = Some(uv.into());
    } else {
        if mesh.attributes.contains_key("TEXCOORD_1") && generated.is_none() {
            return Err(input(
                "face chart needs one available UV set; both TEXCOORD_0 and TEXCOORD_1 are in use",
            ));
        }
        mesh.attributes
            .insert("TEXCOORD_1".into(), Attribute::floats(2, uv.into_flattened()));
    }
    bind_face(toon, &image_name, coord, face.detail);
    mesh.material = Some(name.clone());
    let after = with_image(
        tree,
        &image_name,
        Image {
            mime_type: "image/png".into(),
            data: png.into(),
        },
    )?;
    let after = with_part(&with_material(&after, &name, material)?, path, mesh)?;
    let mut receipt = Receipt::new(FACE_THRESHOLD.name, tree, &after);
    receipt.extras.insert("settings".into(), options);
    if !conflicts.is_empty() {
        receipt
            .warnings
            .push("Face targets relit shadowed pixels. See conflicts for the ignored runs.".into());
    }
    receipt.extras.insert("conflicts".into(), json!(conflicts));
    receipt.extras.insert(
        "binding".into(),
        json!({"image":image_name,"material":name,"texCoord":coord}),
    );
    Ok(receipt.into_edit(after))
}

pub fn outline_normals(tree: &PartTree, path: &str, widths: Option<BTreeMap<String, f32>>) -> Result<Edit, Error> {
    let mut mesh = part(tree, path)?.clone();
    let normals = kata_view::smooth_normals(&mesh.positions, &mesh.indices);
    mesh.attributes.insert(
        kata_model::OUTLINE_NORMAL.into(),
        Attribute::floats(3, normals.as_flattened()),
    );
    if let Some(widths) = widths {
        let mut values = vec![f32::INFINITY; mesh.positions.len()];
        for (name, width) in widths {
            let faces = mesh
                .regions
                .get(&name)
                .ok_or_else(|| input(format!("no region {name} in {path}")))?;
            for &i in faces.iter() {
                for v in mesh.indices[i as usize] {
                    values[v as usize] = values[v as usize].min(width);
                }
            }
        }
        for x in &mut values {
            if x.is_infinite() {
                *x = 1.;
            }
        }
        mesh.attributes
            .insert(kata_model::OUTLINE_WIDTH.into(), Attribute::floats(1, values));
    }
    let after = with_part(tree, path, mesh)?;
    Ok(Receipt::new(OUTLINE_NORMALS.name, tree, &after).into_edit(after))
}

fn run_default_shading(_: &crate::Args<'_>) -> Result<crate::Out, Error> {
    Ok(crate::Out::json(&default_shading()?))
}

fn run_load_shading(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let program = if let Some(path) = args.file_opt("manifest").ok().flatten() {
        load_file(path)?
    } else {
        let manifest: Value = args.json("manifest")?;
        let source = args
            .str_opt("source")?
            .ok_or_else(|| Error::Input("a manifest value needs source, the WGSL text".to_owned()))?;
        Program::load(&manifest, source).map_err(Error::from)?
    };
    Ok(crate::Out::json(&program))
}

fn run_face_threshold(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    face_threshold(
        args.character("character")?,
        args.str("path")?,
        args.json_opt("settings")?,
    )
    .map(crate::Out::edit)
}

fn run_outline_normals(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    outline_normals(
        args.character("character")?,
        args.str("path")?,
        args.json_opt("widths")?,
    )
    .map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "shading",
    summary: "toon shading programs and the maps and normals they use",
    replays: &[
        crate::recipe::replay::Replay::new(normals::SPEC.name, crate::recipe::replay::call).reads(normals::reads),
    ],
    ops: &[
        crate::Op::new(DEFAULT_SHADING, run_default_shading),
        crate::Op::new(LOAD_SHADING, run_load_shading),
        crate::Op::new(FACE_THRESHOLD, run_face_threshold),
        crate::Op::new(OUTLINE_NORMALS, run_outline_normals),
        crate::Op::new(normals::SPEC, normals::run),
    ],
};
