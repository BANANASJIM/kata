use crate::{Error, Scene, SceneInput, TextureData};
use kata_model::{AlphaMode, ChannelValue, ColorSpace, Material, Pbr, TextureRef, Toon, registry};
use serde::Deserialize;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Sections {
    open_pbr: BTreeMap<String, Value>,
    kata_toon: BTreeMap<String, Value>,
    draw: BTreeMap<String, Value>,
}

pub struct Prepared<'a> {
    pub materials: BTreeMap<String, Material>,
    pub images: Cow<'a, BTreeMap<String, TextureData>>,
    pub missing: BTreeSet<String>,
    pub losses: Vec<String>,
}

fn slot(name: &str, prefix: &str) -> Result<(), Error> {
    if name.starts_with(prefix) && name.len() > prefix.len() {
        Ok(())
    } else {
        Err(Error::Material(format!("expected {prefix}<name>, got {name}")))
    }
}

pub fn prepare<'a>(input: &SceneInput<'a>, scene: &Scene, base: [f32; 3]) -> Result<Prepared<'a>, Error> {
    for name in input.materials.keys() {
        slot(name, "material/")?;
    }
    for name in input.images.keys() {
        slot(name, "image/")?;
    }
    let mut out = Prepared {
        materials: BTreeMap::new(),
        images: Cow::Borrowed(input.images),
        missing: BTreeSet::new(),
        losses: vec![],
    };
    for name in scene.shown.iter().filter_map(|p| p.material) {
        if out.materials.contains_key(name) {
            continue;
        }
        slot(name, "material/")?;
        let sections = if let Some(data) = input.materials.get(name) {
            serde_json::from_value(data.clone()).map_err(|e| Error::Material(format!("{name}: {e}")))?
        } else {
            out.missing.insert(name.into());
            Sections {
                open_pbr: BTreeMap::from([("base_color".into(), json!(MAGENTA))]),
                ..Sections::default()
            }
        };
        let material = out.convert(name, sections, base)?;
        out.materials.insert(name.into(), material);
    }
    Ok(out)
}
const MAGENTA: [f32; 3] = [1., 0., 1.];

fn read<T: serde::de::DeserializeOwned>(v: &Value) -> Option<T> {
    serde_json::from_value(v.clone()).ok()
}

impl Prepared<'_> {
    fn texture(&mut self, name: &str, section: &str, key: &str, v: &Value) -> Result<Option<TextureRef>, Error> {
        let Some(image) = v["image"].as_str() else {
            return Ok(None);
        };
        slot(image, "image/")?;
        if !self.images.contains_key(image) {
            self.missing.insert(image.into());
            return Ok(None);
        }
        for field in v.as_object().expect("image binding").keys() {
            if !(matches!(field.as_str(), "image" | "texcoord")
                || (field == "component" && matches!(key, "specular_roughness" | "base_metalness"))
                || (field == "scale" && key == "geometry_normal" && v[field].is_number()))
            {
                self.losses.push(format!("{name}: {section}.{key}.{field}"));
            }
        }
        let mut texture = TextureRef::new(image.into());
        texture.tex_coord = read(&v["texcoord"]);
        texture.scale = read(&v["scale"]);
        Ok(Some(texture))
    }

    fn convert(&mut self, name: &str, sections: Sections, base: [f32; 3]) -> Result<Material, Error> {
        let mut mat = Material::default();
        let mut pbr = Pbr::default();
        let mut toon = Toon::default();
        let mut rgb = base;
        let mut alpha = 1.;
        let mut maps = [None, None];
        for (key, v) in sections.open_pbr {
            let texture = self.texture(name, "open_pbr", &key, &v)?;
            match key.as_str() {
                "base_color" => {
                    rgb = read(&v).unwrap_or_else(|| if texture.is_some() { [1.; 3] } else { MAGENTA });
                    pbr.base_color_texture = texture;
                }
                "geometry_opacity" if v.is_number() => alpha = read(&v).expect("number"),
                "geometry_normal" if v.is_object() => mat.normal_texture = texture,
                "emission_color" => {
                    mat.emissive_factor =
                        Some(read(&v).unwrap_or_else(|| if texture.is_some() { [1.; 3] } else { MAGENTA }));
                    mat.emissive_texture = texture;
                }
                "specular_roughness" | "base_metalness" => {
                    let i = usize::from(key == "base_metalness");
                    let factor = texture.map_or_else(
                        || read(&v),
                        |t| {
                            let c = match v["component"].as_str() {
                                Some("g" | "y") => 1,
                                Some("b" | "z") => 2,
                                Some("a" | "w") => 3,
                                _ => 0,
                            };
                            maps[i] = Some((t, c));
                            Some(1.)
                        },
                    );
                    if i == 0 {
                        pbr.roughness_factor = factor;
                    } else {
                        pbr.metallic_factor = factor;
                    }
                }
                _ => self.losses.push(format!("{name}: open_pbr.{key}")),
            }
        }
        pbr.base_color_factor = Some([rgb[0], rgb[1], rgb[2], alpha]);
        self.pack(name, &maps, &mut pbr)?;
        mat.pbr_metallic_roughness = Some(pbr);
        self.draw(name, sections.draw, &mut mat, &mut toon)?;
        self.toon(name, sections.kata_toon, &mut toon)?;
        mat.toon = Some(toon);
        Ok(mat)
    }

    fn draw(
        &mut self,
        name: &str,
        fields: BTreeMap<String, Value>,
        mat: &mut Material,
        toon: &mut Toon,
    ) -> Result<(), Error> {
        for (key, v) in fields {
            match key.as_str() {
                "alpha_mode" => {
                    mat.alpha_mode = Some(match v.as_str() {
                        Some("opaque") => AlphaMode::Opaque,
                        Some("blend") => AlphaMode::Blend,
                        Some("mask") => AlphaMode::Mask,
                        _ => return Err(Error::Material(format!("{name}: invalid alpha_mode"))),
                    });
                }
                "alpha_cutoff" => mat.alpha_cutoff = read(&v),
                "double_sided" => mat.double_sided = v.as_bool(),
                "render_queue" => channel(toon, "order.queue_offset", v),
                "depth_write" => channel(toon, "order.z_write", v),
                "cast_shadow" => channel(toon, "shadow.cast", v),
                "receive_shadow" => channel(toon, "shadow.receive", json!(u8::from(v == true))),
                _ => self.losses.push(format!("{name}: draw.{key}")),
            }
        }
        Ok(())
    }

    fn toon(&mut self, name: &str, fields: BTreeMap<String, Value>, toon: &mut Toon) -> Result<(), Error> {
        let mut shift = 0.;
        let mut width = None;
        for (key, v) in fields {
            let texture = self.texture(name, "kata_toon", &key, &v)?;
            match key.as_str() {
                "shade_color" if v.is_array() => channel(toon, "shade", v),
                "shade_color" if texture.is_some() => {
                    toon.channels.insert(
                        "shade".into(),
                        ChannelValue {
                            texture,
                            ..ChannelValue::default()
                        },
                    );
                }
                "shade_color" if v["image"].is_string() => channel(toon, "shade", json!(MAGENTA)),
                "outline" => {
                    if let Some(outline) = read(&v) {
                        toon.outline = Some(outline);
                    } else {
                        self.losses.push(format!("{name}: kata_toon.outline"));
                    }
                }
                "shading_shift" if v.is_number() => shift = read(&v).expect("number"),
                "shading_toony" if v.is_number() => width = Some(1. - read::<f32>(&v).expect("number")),
                _ => self.losses.push(format!("{name}: kata_toon.{key}")),
            }
        }
        if shift != 0. || width.is_some() {
            let mut ramp = registry().ramp.clone();
            for (stop, sign) in ramp.stops.iter_mut().zip([-1., 1.]) {
                stop.at = width.map_or(stop.at, |w| sign * w) - shift;
            }
            toon.ramp = Some(ramp);
        }
        Ok(())
    }

    fn pack(&mut self, name: &str, maps: &[Option<(TextureRef, usize)>; 2], pbr: &mut Pbr) -> Result<(), Error> {
        let mut packed = None;
        for (i, map) in maps.iter().enumerate() {
            let Some((texture, c)) = map else { continue };
            let (size, src) = self.images[&texture.image].channel(*c)?;
            let (dims, binding, pixels) =
                packed.get_or_insert_with(|| (size, texture.clone(), vec![u16::MAX; src.len() * 4]));
            if *dims != size || binding.tex_coord.unwrap_or_default() != texture.tex_coord.unwrap_or_default() {
                self.losses.push(format!(
                    "{name}: incompatible specular_roughness and base_metalness texture sizes or UVs"
                ));
                pbr.roughness_factor = None;
                pbr.metallic_factor = None;
                return Ok(());
            }
            for (pixel, x) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                pixel[i + 1] = x;
            }
        }
        if let Some((size, mut texture, pixels)) = packed {
            texture.image = name.into();
            self.images.to_mut().insert(
                name.into(),
                TextureData::Rgba16 {
                    size,
                    pixels,
                    color_space: ColorSpace::Linear,
                },
            );
            pbr.metallic_roughness_texture = Some(texture);
        }
        Ok(())
    }
}
fn channel(toon: &mut Toon, key: &str, value: Value) {
    toon.channels.insert(
        key.into(),
        ChannelValue {
            value: Some(value),
            ..ChannelValue::default()
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_data_uses_selected_roughness_and_metalness_channels() {
        let image = TextureData::Rgba8 {
            size: [1, 1],
            pixels: vec![10, 20, 30, 40],
            color_space: ColorSpace::Linear,
        };
        let mut prepared = Prepared {
            materials: BTreeMap::new(),
            images: Cow::Owned(BTreeMap::from([("image/data".into(), image)])),
            missing: BTreeSet::new(),
            losses: vec![],
        };
        let sections = serde_json::from_value(json!({"open_pbr":{
            "specular_roughness":{"image":"image/data","component":"a"},
            "base_metalness":{"image":"image/data","component":"r"}
        }}))
        .expect("structured material");
        prepared.convert("material/test", sections, [0.; 3]).expect("packed");
        let TextureData::Rgba16 { pixels, .. } = &prepared.images["material/test"] else {
            panic!("expected linear 16-bit pixels")
        };
        assert_eq!(pixels, &[u16::MAX, 40 * 257, 10 * 257, u16::MAX]);
    }
}
