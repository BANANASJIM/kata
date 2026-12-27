use std::collections::{BTreeMap, BTreeSet};

use kata_model::ColorSpace;
use serde_json::{Value, json};

use super::parse::read_json;
use super::types::{
    Bound, ChannelType, Component, Coverage, DEFAULT_RAMP_END, DEFAULT_RAMP_START, Defaulted, Loss, MAGENTA, Source,
    StructuredMaterial,
};
use crate::light::CAMERA;
use crate::program::{Input, Program};

#[must_use]
pub fn base_factor(material: Option<&StructuredMaterial>, fallback: [f32; 3]) -> [f32; 4] {
    material.map_or(
        [fallback[0], fallback[1], fallback[2], 1.0],
        StructuredMaterial::base_factor,
    )
}

fn value_to_vec4(value: &Value) -> [f32; 4] {
    let mut out = [0.0; 4];
    let items: Vec<&Value> = value.as_array().map_or_else(|| vec![value], |arr| arr.iter().collect());
    for (slot, item) in out.iter_mut().zip(items) {
        #[allow(clippy::cast_possible_truncation)]
        let num = item
            .as_f64()
            .or_else(|| item.as_bool().map(f64::from))
            .unwrap_or_default() as f32;
        *slot = num;
    }
    out
}

/// Resolve one manifest input against a structured material by its dot path.
#[must_use]
pub fn bind<'a>(input: &Input, material: Option<&'a StructuredMaterial>) -> Bound<'a> {
    let encoding = Program::encoding(input);
    let is_srgb_color =
        encoding.color_space == ColorSpace::Srgb && matches!(input.ty, ChannelType::Vec3 | ChannelType::Vec4);
    let default_component = input.component.unwrap_or(Component::R);

    if let Some(mat) = material {
        if let Some(binding) = mat.textures.get(&input.path) {
            let component = binding.component.unwrap_or(default_component);
            let is_normal = input.path == "open_pbr.geometry_normal";
            let is_shift = input.path == "kata_toon.shading_shift";
            let (values, value, scale, offset) = if is_srgb_color {
                let factor = binding.factor.clone().unwrap_or_else(|| {
                    if input.ty == ChannelType::Vec4 {
                        json!([1, 1, 1, 1])
                    } else {
                        json!([1, 1, 1])
                    }
                });
                (value_to_vec4(&factor), factor, 1.0, 0.0)
            } else {
                let scale = if is_normal {
                    1.0
                } else {
                    let default_scale = if input.ty == ChannelType::U32 { 255.0 } else { 1.0 };
                    let base_scale = binding.scale.unwrap_or(default_scale);
                    let factor_mul = if is_shift {
                        1.0
                    } else {
                        binding.factor.as_ref().and_then(read_json::<f32>).unwrap_or(1.0)
                    };
                    base_scale * factor_mul
                };
                let offset = binding.offset.unwrap_or(0.0);
                (value_to_vec4(&input.default), input.default.clone(), scale, offset)
            };
            return Bound {
                values,
                decode: [1.0, scale, offset, f32::from(component as u8)],
                texture: Some(binding),
                value,
                source: Source::Material,
            };
        }
        if mat.missing_textures.contains(&input.path) {
            let fallback = if is_srgb_color {
                if input.ty == ChannelType::Vec4 {
                    json!([1.0, 0.0, 1.0, 1.0])
                } else {
                    json!(MAGENTA)
                }
            } else {
                input.default.clone()
            };
            return Bound {
                values: value_to_vec4(&fallback),
                decode: [0.0, 1.0, 0.0, f32::from(default_component as u8)],
                texture: None,
                value: fallback,
                source: Source::Material,
            };
        }
        if let Some(raw) = mat.lookup(&input.path)
            && !raw.is_object()
        {
            return Bound {
                values: value_to_vec4(raw),
                decode: [0.0, 1.0, 0.0, f32::from(default_component as u8)],
                texture: None,
                value: raw.clone(),
                source: Source::Material,
            };
        }
    }

    Bound {
        values: value_to_vec4(&input.default),
        decode: [0.0, 1.0, 0.0, f32::from(default_component as u8)],
        texture: None,
        value: input.default.clone(),
        source: Source::Manifest,
    }
}

fn collect_leaf_paths(prefix: &str, map: &BTreeMap<String, Value>, out: &mut Vec<String>) {
    for (key, value) in map {
        let path = format!("{prefix}.{key}");
        if let Some(obj) = value.as_object() {
            if obj.contains_key("image") {
                out.push(path);
            } else {
                let nested: BTreeMap<String, Value> = obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                collect_leaf_paths(&path, &nested, out);
            }
        } else {
            out.push(path);
        }
    }
}

fn open_pbr_key_read(key: &str, reads: &crate::Reads, read_paths: &BTreeSet<&str>) -> bool {
    let full = format!("open_pbr.{key}");
    if read_paths.contains(full.as_str()) {
        return true;
    }
    match key {
        "base_color" | "base_weight" | "geometry_opacity" => reads.surface.contains("base"),
        "base_metalness" => reads.surface.contains("metallic"),
        "specular_roughness" => reads.surface.contains("roughness"),
        "specular_weight" => reads.surface.contains("specular_weight"),
        "specular_color" => reads.surface.contains("specular_color"),
        "specular_ior" => reads.surface.contains("specular_ior"),
        "coat_weight" => reads.surface.contains("coat_weight"),
        "coat_roughness" => reads.surface.contains("coat_roughness"),
        "fuzz_weight" => reads.surface.contains("fuzz_weight"),
        "fuzz_color" => reads.surface.contains("fuzz_color"),
        "fuzz_roughness" => reads.surface.contains("fuzz_roughness"),
        "subsurface_weight" => reads.surface.contains("subsurface_weight"),
        "subsurface_color" => reads.surface.contains("subsurface_color"),
        "emission_color" | "emission_luminance" => reads.surface.contains("emissive"),
        _ => false,
    }
}

/// Pass opacities that no blending extra pass of the program can apply.
fn unblended_opacities(material: &StructuredMaterial, program: &Program) -> Vec<String> {
    let extra = &program.manifest.passes[1..];
    material
        .draw
        .stencil
        .iter()
        .flat_map(|stencil| &stencil.passes)
        .filter(|(id, cfg)| {
            cfg.enabled
                && cfg.opacity < 1.0
                && !extra
                    .iter()
                    .any(|pass| pass.id == **id && (pass.blend.is_some() || cfg.blend_mode.is_some()))
        })
        .map(|(id, _)| format!("draw.stencil.passes.{id}.opacity"))
        .collect()
}

fn unread_kata_toon(
    material: &StructuredMaterial,
    reads: &crate::Reads,
    read_paths: &BTreeSet<&str>,
    reads_ramp: bool,
    has_outline: bool,
    unread: &mut Vec<String>,
) {
    for (key, value) in &material.raw_kata_toon {
        let path = format!("kata_toon.{key}");
        match key.as_str() {
            "ramp" if !reads_ramp => unread.push(path),
            "shading_toony" | "shading_shift" if !reads_ramp && !read_paths.contains(path.as_str()) => {
                unread.push(path);
            }
            "reference_frame" if !reads.material.contains("reference_frame") => unread.push(path),
            "matcap_blend" if !reads.material.contains("matcap_blend") => unread.push(path),
            "outline" if !has_outline => unread.push(path),
            "ramp" | "shading_toony" | "shading_shift" | "reference_frame" | "matcap_blend" | "outline" => {}
            _ => {
                if let Some(obj) = value.as_object()
                    && !obj.contains_key("image")
                {
                    let nested: BTreeMap<String, Value> = obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    let mut leaves = Vec::new();
                    collect_leaf_paths(&path, &nested, &mut leaves);
                    for leaf in leaves {
                        let read_by_host = leaf == "kata_toon.specular_band.tangent_axis"
                            && reads.material.contains("specular_band_tangent_axis");
                        if !read_by_host && !read_paths.contains(leaf.as_str()) {
                            unread.push(leaf);
                        }
                    }
                } else if !read_paths.contains(path.as_str()) {
                    unread.push(path);
                }
            }
        }
    }
}

/// Report unread material keys and manifest-defaulted inputs for a program.
#[must_use]
pub fn coverage(name: &str, material: &StructuredMaterial, program: &Program) -> Coverage {
    let reads = &program.reads;
    let read_paths: BTreeSet<&str> = reads
        .inputs
        .iter()
        .map(|key| program.manifest.inputs[key].path.as_str())
        .collect();
    let reads_ramp = reads.material.contains("ramp") || reads.material.contains("regional_ramp");
    let has_outline = program.has_extrude_pass();

    let mut unread = Vec::new();
    for key in material.raw_open_pbr.keys() {
        if !open_pbr_key_read(key, reads, &read_paths) {
            unread.push(format!("open_pbr.{key}"));
        }
    }
    unread_kata_toon(material, reads, &read_paths, reads_ramp, has_outline, &mut unread);
    unread.extend(unblended_opacities(material, program));

    let mut defaults: Vec<Defaulted> = program
        .manifest
        .inputs
        .iter()
        .filter(|(key, _)| reads.inputs.contains(*key))
        .map(|(_, input)| (input, bind(input, Some(material))))
        .filter(|(_, bound)| bound.source != Source::Material)
        .map(|(input, bound)| Defaulted {
            semantic: input.path.clone(),
            value: bound.value,
            source: bound.source,
        })
        .collect();
    if reads_ramp && !material.ramp.explicit {
        defaults.push(Defaulted {
            semantic: "kata_toon.ramp".to_owned(),
            value: json!([DEFAULT_RAMP_START, DEFAULT_RAMP_END]),
            source: Source::Manifest,
        });
    }
    if reads.material.contains("reference_frame") && material.reference_frame.is_none() {
        defaults.push(Defaulted {
            semantic: "kata_toon.reference_frame".to_owned(),
            value: json!(CAMERA),
            source: Source::Manifest,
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
