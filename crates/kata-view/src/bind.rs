//! What a program's inputs take from each material, and what each material has that the program leaves unread.

use kata_model::{Component, Material, Origin, TextureRef, Toon, registry};
use serde::Serialize;
use serde_json::{Value, json};

use crate::program::{Input, Program};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Material,
    Class,
    Manifest,
    Registry,
}

/// An input as one material gives it: the constant, how a texture decodes, and where the value came from.
pub struct Bound<'a> {
    pub values: [f32; 4],
    /// Textured flag, scale, offset and component index.
    pub decode: [f32; 4],
    pub texture: Option<&'a TextureRef>,
    pub value: Value,
    pub source: Source,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Coverage {
    pub material: String,
    pub program: String,
    pub losses: Vec<Loss>,
    pub defaults: Vec<Defaulted>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Loss {
    pub semantic: String,
    pub reason: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Defaulted {
    pub semantic: String,
    pub value: Value,
    pub source: Source,
}

/// The base colour factor a part is drawn with.
pub fn base_factor(material: Option<&Material>, fallback: [f32; 3]) -> [f32; 4] {
    material
        .and_then(|material| material.pbr_metallic_roughness.as_ref()?.base_color_factor)
        .unwrap_or([fallback[0], fallback[1], fallback[2], 1.0])
}

/// The value of `input` for `material`: the material, its class, the manifest default, then the registry default.
pub fn bind<'a>(input: &Input, material: Option<&'a Material>, base: [f32; 4]) -> Bound<'a> {
    let empty = Toon::default();
    let toon = material.and_then(|material| material.toon.as_ref()).unwrap_or(&empty);
    let resolved = registry()
        .resolve(toon, &input.semantic)
        .filter(|resolved| resolved.source != Origin::Registry || input.default.is_none());
    let (channel, source) = resolved.map_or_else(
        || (None, Source::Manifest),
        |resolved| {
            let source = match resolved.source {
                Origin::Material => Source::Material,
                Origin::Class => Source::Class,
                Origin::Registry => Source::Registry,
            };
            (Some(resolved.channel), source)
        },
    );
    let value = channel.as_ref().map_or_else(
        || input.default.clone().expect("a checked manifest gives a default"),
        |channel| {
            channel.base_tint.map_or_else(
                || {
                    channel
                        .value
                        .clone()
                        .or_else(|| input.default.clone())
                        .unwrap_or_default()
                },
                |tint| json!(std::array::from_fn::<f32, 3, _>(|axis| base[axis] * tint[axis])),
            )
        },
    );
    let mut values = [0.0; 4];
    let numbers = value.as_array().cloned().unwrap_or_else(|| vec![value.clone()]);
    for (slot, number) in values.iter_mut().zip(&numbers) {
        #[allow(clippy::cast_possible_truncation)]
        let number = number
            .as_f64()
            .or_else(|| number.as_bool().map(f64::from))
            .unwrap_or_default() as f32;
        *slot = number;
    }
    let def = registry().channels.get(&input.semantic);
    let texture = material.and_then(|material| material.toon.as_ref()?.channels.get(&input.semantic)?.texture.as_ref());
    let component = channel
        .as_ref()
        .and_then(|channel| channel.component)
        .or(input.component)
        .or_else(|| def.and_then(|def| def.component))
        .unwrap_or(Component::R);
    let decode = [
        f32::from(u8::from(texture.is_some())),
        channel.as_ref().and_then(|channel| channel.scale).unwrap_or(1.0),
        channel.as_ref().and_then(|channel| channel.offset).unwrap_or(0.0),
        f32::from(component as u8),
    ];
    Bound {
        values,
        decode,
        texture,
        value,
        source,
    }
}

/// The material data `program` leaves unread, and the values its inputs take from elsewhere than the material.
#[allow(clippy::float_cmp)]
pub fn coverage(name: &str, material: &Material, program: &Program, fallback: [f32; 3]) -> Coverage {
    let reads = &program.reads;
    let core = &registry().core;
    let pbr = material.pbr_metallic_roughness.as_ref();
    let core_pbr = core.pbr_metallic_roughness.as_ref();
    let differs = |field: fn(&kata_model::Pbr) -> Option<f32>| {
        pbr.and_then(field)
            .is_some_and(|value| Some(value) != core_pbr.and_then(field))
    };
    let mut unread = Vec::new();
    let base = pbr.is_some_and(|pbr| {
        pbr.base_color_texture.is_some() || pbr.base_color_factor.is_some_and(|factor| factor != [1.0; 4])
    });
    for (field, present) in [
        ("base", base),
        ("metallic", differs(|pbr| pbr.metallic_factor)),
        ("roughness", differs(|pbr| pbr.roughness_factor)),
        (
            "emissive",
            material.emissive_factor.is_some_and(|factor| factor != [0.0; 3]),
        ),
    ] {
        if present && !reads.surface.contains(field) {
            unread.push(field.to_owned());
        }
    }
    if let Some(toon) = &material.toon {
        let read = |semantic: &str| program.manifest.inputs.values().any(|input| input.semantic == semantic);
        for (channel, value) in &toon.channels {
            let default = registry().channels.get(channel).and_then(|def| def.default.as_ref());
            let set = value.texture.is_some() || value.base_tint.is_some() || value.value.as_ref() != default;
            if set && !read(channel) {
                unread.push(channel.clone());
            }
        }
        if toon.ramp.is_some() && !reads.material.contains("ramp") {
            unread.push("ramp".to_owned());
        }
    }
    let base = base_factor(Some(material), fallback);
    let mut defaults: Vec<Defaulted> = program
        .manifest
        .inputs
        .iter()
        .filter(|(key, _)| reads.inputs.contains(*key))
        .map(|(_, input)| (input, bind(input, Some(material), base)))
        .filter(|(_, bound)| bound.source != Source::Material)
        .map(|(input, bound)| Defaulted {
            semantic: input.semantic.clone(),
            value: bound.value,
            source: bound.source,
        })
        .collect();
    if reads.material.contains("ramp") && material.toon.as_ref().is_none_or(|toon| toon.ramp.is_none()) {
        let stops = &registry().ramp.stops;
        defaults.push(Defaulted {
            semantic: "ramp".to_owned(),
            value: json!([stops[0].at, stops[stops.len() - 1].at]),
            source: Source::Registry,
        });
    }
    Coverage {
        material: name.to_owned(),
        program: program.manifest.name.clone(),
        losses: unread
            .into_iter()
            .map(|semantic| Loss {
                semantic,
                reason: "unread",
            })
            .collect(),
        defaults,
    }
}

/// The two stops a program's ramp runs between.
pub fn ramp(material: Option<&Material>) -> [f32; 2] {
    let empty = Toon::default();
    let toon = material.and_then(|material| material.toon.as_ref()).unwrap_or(&empty);
    let stops = &registry().ramp(toon).0.stops;
    [stops[0].at, stops[stops.len() - 1].at]
}
