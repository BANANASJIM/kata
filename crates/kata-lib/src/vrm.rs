pub mod constraint;
pub mod spring_bone;
use std::collections::{BTreeMap, BTreeSet};

use kata_model::protocol::protocol;
use kata_model::source::{MToonV0, SourceMap, Unlit, source};
use kata_model::{
    AlphaMode, ExpressionOptions, FirstPersonType, MToon, Mapping, Material, MaterialColorBind, MaterialColorType,
    MorphBind, OutlineWidthMode, OverrideType, PartTree, Pbr, Report, SemanticPath, TextureRef, TextureTransformBind,
};
use serde::Deserialize;
use serde_json::{Value, json};

pub const VRM0: &str = "VRM";
pub const VRM1: &str = "VRMC_vrm";
const CONSUMED: [&str; 3] = ["humanoid", "expressions", "blendShapeMaster"];

pub(crate) struct Edge<'a> {
    map: &'static SourceMap,
    extension: &'a Value,
    name: &'static str,
}

impl<'a> Edge<'a> {
    #[must_use]
    pub(crate) fn of(root: &'a Value) -> Option<Self> {
        let extensions = root.get("extensions")?;
        [(VRM1, "vrm1"), (VRM0, "vrm0")].into_iter().find_map(|(key, map)| {
            Some(Self {
                map: source(map)?,
                extension: extensions.get(key)?,
                name: key,
            })
        })
    }

    #[must_use]
    pub(crate) fn materials(&self) -> Option<Migration<'a>> {
        let rules = self.map.mtoon.as_ref()?;
        let properties = self.extension.get("materialProperties")?.as_array()?;
        Some(Migration {
            rules,
            queues: Queues::new(properties, rules),
            properties,
        })
    }

    pub(crate) fn semantics(
        &self,
        parts: &Parts,
        tree: &PartTree,
        report: &mut Report,
    ) -> (Mapping, BTreeMap<String, ExpressionOptions>) {
        let (expressions, expression_options) = self.expressions(parts, tree, report);
        let mapping = Mapping {
            bones: self.bones(parts, report),
            expressions,
        };
        let leftover: Vec<&str> = self
            .extension
            .as_object()
            .into_iter()
            .flat_map(|map| map.keys())
            .map(String::as_str)
            .filter(|key| self.name != VRM1 || !matches!(*key, "firstPerson" | "meta" | "lookAt"))
            .filter(|key| !CONSUMED.contains(key) && *key != "materialProperties" && *key != "specVersion")
            .collect();
        if !leftover.is_empty() {
            report.losses.push(format!(
                "dropped {} {}: Kata keeps the humanoid, expressions and materials",
                self.name,
                leftover.join(", ")
            ));
        }
        (mapping, expression_options)
    }

    fn vrm1_object(&self, key: &str, report: &mut Report) -> Option<&Value> {
        if self.name != VRM1 {
            return None;
        }
        let value = self.extension.get(key)?;
        if !value.is_object() {
            report.losses.push(format!("dropped {VRM1} {key}: expected an object"));
            return None;
        }
        Some(value)
    }

    pub(crate) fn meta(&self, parts: &Parts, tree: &mut PartTree, report: &mut Report) {
        let Some(Value::Object(mut meta)) = self.vrm1_object("meta", report).cloned() else {
            return;
        };
        if let Some(index) = meta.remove("thumbnailImage") {
            let image = index
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| parts.images.get(i))
                .filter(|name| tree.images.contains_key(*name));
            if let Some(name) = image {
                meta.insert("thumbnailImage".into(), json!(name));
            } else {
                report
                    .losses
                    .push(format!("dropped {VRM1} meta.thumbnailImage: invalid image {index}"));
            }
        }
        tree.vrm_meta = Some(meta);
    }

    pub(crate) fn look_at(&self, tree: &mut PartTree, report: &mut Report) {
        tree.look_at = self.vrm1_object("lookAt", report).cloned();
    }

    pub(crate) fn first_person(&self, parts: &Parts, tree: &mut PartTree, report: &mut Report) {
        #[derive(Deserialize)]
        struct Annotation {
            node: u64,
            #[serde(rename = "type")]
            mode: FirstPersonType,
        }

        if self.name != VRM1 {
            return;
        }
        let Some(raw) = self.extension.pointer("/firstPerson/meshAnnotations") else {
            return;
        };
        let Some(rows) = raw.as_array() else {
            report
                .losses
                .push("dropped VRMC_vrm firstPerson.meshAnnotations: expected an array".into());
            return;
        };
        for (index, row) in rows.iter().enumerate() {
            let Ok(Annotation { node, mode }) = Annotation::deserialize(row) else {
                report
                    .losses
                    .push(format!("dropped invalid VRMC_vrm firstPerson.meshAnnotations[{index}]"));
                continue;
            };
            let mut matched = false;
            for path in parts.of_node(node).filter(|path| tree.parts.contains_key(*path)) {
                tree.first_person.insert(path.clone(), mode);
                matched = true;
            }
            if !matched {
                report.losses.push(format!(
                    "dropped VRMC_vrm firstPerson annotation for node {node}: no mesh"
                ));
            }
        }
    }

    fn bones(&self, parts: &Parts, report: &mut Report) -> BTreeMap<String, String> {
        let Some(human) = self.extension.pointer("/humanoid/humanBones") else {
            return BTreeMap::new();
        };
        let entries: Vec<(String, Option<u64>)> = match human {
            Value::Array(items) => items
                .iter()
                .filter_map(|item| Some((item.get("bone")?.as_str()?.to_owned(), item.get("node")?.as_u64())))
                .collect(),
            Value::Object(map) => map
                .iter()
                .map(|(bone, item)| (bone.clone(), item.get("node").and_then(Value::as_u64)))
                .collect(),
            _ => Vec::new(),
        };
        let mut bones = BTreeMap::new();
        for (bone, node) in entries {
            let Some(name) = self.map.humanoid.get(&bone) else {
                report.losses.push(format!(
                    "dropped {} humanoid bone {bone}: no Kata joint maps from it",
                    self.name
                ));
                continue;
            };
            match node.and_then(|node| parts.joints.get(&node)) {
                Some(joint) => {
                    bones.insert(name.clone(), joint.clone());
                }
                None => report.losses.push(format!(
                    "dropped {} humanoid bone {bone} ({name}): its node is not a skin joint",
                    self.name
                )),
            }
        }
        bones
    }

    fn read_vrm1_options(
        &self,
        name: &str,
        kata: &str,
        value: &Value,
        parts: &Parts,
        report: &mut Report,
    ) -> ExpressionOptions {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct RawColorBind {
            material: u64,
            #[serde(rename = "type")]
            kind: MaterialColorType,
            target_value: [f32; 4],
        }

        #[derive(Deserialize)]
        struct RawTransformBind {
            material: u64,
            #[serde(default)]
            scale: Option<[f32; 2]>,
            #[serde(default)]
            offset: Option<[f32; 2]>,
        }

        let mut options = ExpressionOptions::default();
        for (idx, item) in value
            .get("materialColorBinds")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            match RawColorBind::deserialize(item) {
                Ok(raw) => {
                    let mat = usize::try_from(raw.material).ok().and_then(|i| parts.materials.get(i));
                    if let Some(material) = mat {
                        options.material_colors.push(MaterialColorBind {
                            material: material.clone(),
                            kind: raw.kind,
                            target_value: raw.target_value,
                        });
                    } else {
                        report.losses.push(format!(
                            "{} expression {name} ({kata}): dropped materialColorBinds[{idx}] referencing unknown material {}",
                            self.name, raw.material
                        ));
                    }
                }
                Err(_) => report.losses.push(format!(
                    "{} expression {name} ({kata}): dropped invalid materialColorBinds[{idx}]",
                    self.name
                )),
            }
        }
        for (idx, item) in value
            .get("textureTransformBinds")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            match RawTransformBind::deserialize(item) {
                Ok(raw) => {
                    let mat = usize::try_from(raw.material).ok().and_then(|i| parts.materials.get(i));
                    if let Some(material) = mat {
                        options.texture_transforms.push(TextureTransformBind {
                            material: material.clone(),
                            scale: raw.scale,
                            offset: raw.offset,
                        });
                    } else {
                        report.losses.push(format!(
                            "{} expression {name} ({kata}): dropped textureTransformBinds[{idx}] referencing unknown material {}",
                            self.name, raw.material
                        ));
                    }
                }
                Err(_) => report.losses.push(format!(
                    "{} expression {name} ({kata}): dropped invalid textureTransformBinds[{idx}]",
                    self.name
                )),
            }
        }
        options.is_binary = value.get("isBinary") == Some(&json!(true));
        let parse_override = |key: &str, report: &mut Report| -> Option<OverrideType> {
            let raw = value.get(key)?;
            match OverrideType::deserialize(raw) {
                Ok(OverrideType::None) => None,
                Ok(mode) => Some(mode),
                Err(_) => {
                    report.losses.push(format!(
                        "{} expression {name} ({kata}): dropped invalid {key} {raw}",
                        self.name
                    ));
                    None
                }
            }
        };
        options.override_blink = parse_override("overrideBlink", report);
        options.override_look_at = parse_override("overrideLookAt", report);
        options.override_mouth = parse_override("overrideMouth", report);
        options
    }

    fn report_legacy_expression_flags(&self, name: &str, kata: &str, value: &Value, report: &mut Report) {
        let flags: Vec<&str> = ["materialColorBinds", "textureTransformBinds", "materialValues"]
            .into_iter()
            .filter(|flag| {
                value
                    .get(*flag)
                    .and_then(Value::as_array)
                    .is_some_and(|items| !items.is_empty())
            })
            .chain(std::iter::once("isBinary").filter(|flag| value.get(*flag) == Some(&json!(true))))
            .chain(
                ["overrideBlink", "overrideLookAt", "overrideMouth"]
                    .into_iter()
                    .filter(|flag| {
                        value
                            .get(*flag)
                            .and_then(Value::as_str)
                            .is_some_and(|mode| mode != "none")
                    }),
            )
            .collect();
        if !flags.is_empty() {
            report.losses.push(format!(
                "{} expression {name} ({kata}): dropped {}; Kata expressions are morph binds",
                self.name,
                flags.join(", ")
            ));
        }
    }

    fn expressions(
        &self,
        parts: &Parts,
        tree: &PartTree,
        report: &mut Report,
    ) -> (BTreeMap<String, Vec<MorphBind>>, BTreeMap<String, ExpressionOptions>) {
        let unit = self.map.bind_weight_unit.unwrap_or(1.0);
        let mut groups = Vec::new();
        if let Some(sets) = self.extension.get("expressions").and_then(Value::as_object) {
            for (kind, set) in sets {
                for (name, value) in set.as_object().into_iter().flatten() {
                    let preset = (kind == "preset").then_some(name.as_str());
                    groups.push((name.clone(), preset, value, "morphTargetBinds", "node"));
                }
            }
        }
        for value in self
            .extension
            .pointer("/blendShapeMaster/blendShapeGroups")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let name = value.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
            let preset = value.get("presetName").and_then(Value::as_str);
            groups.push((name, preset, value, "binds", "mesh"));
        }
        let mut expressions = BTreeMap::new();
        let mut expression_options = BTreeMap::new();
        for (name, preset, value, key, target) in groups {
            let kata = self.expression_name(&name, preset);
            let mut binds = Vec::new();
            for bind in value.get(key).and_then(Value::as_array).into_iter().flatten() {
                let (Some(at), Some(index)) = (
                    bind.get(target).and_then(Value::as_u64),
                    bind.get("index").and_then(Value::as_u64),
                ) else {
                    continue;
                };
                #[allow(clippy::cast_possible_truncation)]
                let weight = bind.get("weight").and_then(Value::as_f64).unwrap_or_default() as f32 * unit;
                let paths: Vec<&SemanticPath> = if target == "mesh" {
                    parts.of_mesh(at).collect()
                } else {
                    parts.of_node(at).collect()
                };
                let before = binds.len();
                for path in paths {
                    let morph = usize::try_from(index)
                        .ok()
                        .and_then(|index| tree.parts.get(path)?.morphs.get(index));
                    if let Some((morph, delta)) = morph
                        && !delta.is_zero()
                    {
                        binds.push(MorphBind {
                            part: path.clone(),
                            morph: morph.clone(),
                            weight,
                        });
                    }
                }
                if binds.len() == before {
                    report.losses.push(format!(
                        "{} expression {name}: bind to {target} {at} morph {index} moves no part; dropped",
                        self.name
                    ));
                }
            }
            let opts = if self.name == VRM1 {
                self.read_vrm1_options(&name, &kata, value, parts, report)
            } else {
                self.report_legacy_expression_flags(&name, &kata, value, report);
                ExpressionOptions::default()
            };
            // A declared rest expression has no morph binds by design.
            let recipes = &protocol().expressions.compounds;
            let rest = value.get(key).is_none() && recipes.get(&kata).is_some_and(BTreeMap::is_empty);
            let has_options = !opts.is_empty();
            if !binds.is_empty() || rest || has_options {
                if !binds.is_empty() || rest {
                    expressions.entry(kata.clone()).or_insert(binds);
                }
                if has_options {
                    expression_options.entry(kata).or_insert(opts);
                }
            }
        }
        (expressions, expression_options)
    }

    fn expression_name(&self, name: &str, preset: Option<&str>) -> String {
        if let Some(kata) = preset.and_then(|preset| self.map.presets.get(preset)) {
            return kata.clone();
        }
        let protocol = protocol();
        let lower = name.to_lowercase();
        let known = protocol
            .expressions
            .compounds
            .keys()
            .chain(protocol.expressions.controls.values().flatten())
            .find(|known| known.to_lowercase() == lower);
        known.cloned().unwrap_or_else(|| {
            let leaf = SemanticPath::from_name(name).map_or_else(|_| "unnamed".to_owned(), String::from);
            self.map
                .custom
                .as_ref()
                .map_or_else(|| leaf.clone(), |space| format!("{space}.{leaf}"))
        })
    }
}

#[derive(Default)]
pub(crate) struct Parts {
    pub nodes: BTreeMap<u64, Vec<SemanticPath>>,
    pub meshes: BTreeMap<u64, BTreeSet<u64>>,
    pub joints: BTreeMap<u64, String>,
    pub materials: Vec<String>,
    pub images: Vec<String>,
}

impl Parts {
    fn of_node(&self, node: u64) -> impl Iterator<Item = &SemanticPath> {
        self.nodes.get(&node).into_iter().flatten()
    }

    fn of_mesh(&self, mesh: u64) -> impl Iterator<Item = &SemanticPath> {
        self.meshes
            .get(&mesh)
            .into_iter()
            .flatten()
            .flat_map(|&node| self.of_node(node))
    }
}

pub(crate) struct Migration<'a> {
    rules: &'static MToonV0,
    queues: Queues,
    properties: &'a [Value],
}

struct Queues {
    transparent: BTreeMap<i64, i32>,
    zwrite: BTreeMap<i64, i32>,
}

impl Queues {
    fn new(properties: &[Value], rules: &MToonV0) -> Self {
        let mut transparent = BTreeSet::new();
        let mut zwrite = BTreeSet::new();
        for props in properties {
            let props = Props { props, rules };
            if let Some((queue, written)) = props.queue() {
                if written {
                    zwrite.insert(queue);
                } else {
                    transparent.insert(queue);
                }
            }
        }
        let offsets = |queues: BTreeSet<i64>, kind: &str, base: i64| {
            let [low, high] = rules.queue_offsets[kind];
            queues
                .into_iter()
                .enumerate()
                .map(|(rank, queue)| {
                    let rank = i64::try_from(rank).expect("queue counts fit i64") + base;
                    let offset = i32::try_from(rank.clamp(i64::from(low), i64::from(high))).expect("clamped");
                    (queue, offset)
                })
                .collect()
        };
        let count = i64::try_from(transparent.len()).expect("queue counts fit i64");
        Self {
            transparent: offsets(transparent, "transparent", 1 - count),
            zwrite: offsets(zwrite, "transparent_zwrite", 0),
        }
    }
}

struct Props<'a> {
    props: &'a Value,
    rules: &'a MToonV0,
}

impl Props<'_> {
    fn shader(&self) -> Option<&str> {
        self.props.get("shader").and_then(Value::as_str)
    }

    fn unlit(&self) -> Option<Unlit> {
        self.shader().and_then(|shader| self.rules.unlit.get(shader)).copied()
    }

    #[allow(clippy::cast_possible_truncation)]
    fn float(&self, name: &str) -> f32 {
        let (key, default) = &self.rules.floats[name];
        self.props
            .pointer(&format!("/floatProperties/{key}"))
            .and_then(Value::as_f64)
            .map_or(*default, |value| value as f32)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn vector(&self, name: &str) -> Option<[f32; 4]> {
        let (key, _) = &self.rules.vectors[name];
        let values = self.props.pointer(&format!("/vectorProperties/{key}"))?.as_array()?;
        Some(std::array::from_fn(|axis| {
            values
                .get(axis)
                .and_then(Value::as_f64)
                .map_or(self.rules.vectors[name].1[axis], |value| value as f32)
        }))
    }

    fn color(&self, name: &str) -> [f32; 4] {
        self.vector(name).unwrap_or_else(|| self.rules.vectors[name].1)
    }

    fn is(&self, name: &str, value: f32) -> bool {
        (self.float(name) - value).abs() < f32::EPSILON
    }

    fn keyword(&self, name: &str) -> Option<bool> {
        let key = &self.rules.keywords[name];
        self.props
            .pointer(&format!("/keywordMap/{key}"))
            .map(|value| value == &json!(true))
    }

    fn texture(&self, name: &str) -> Option<u64> {
        let key = &self.rules.textures[name];
        self.props.pointer(&format!("/textureProperties/{key}"))?.as_u64()
    }

    fn queue(&self) -> Option<(i64, bool)> {
        let unlit = self.unlit();
        let zwrite_shader = unlit == Some(Unlit::TransparentZwrite);
        let transparent = self.keyword("blend") == Some(true) || unlit == Some(Unlit::Transparent) || zwrite_shader;
        let written = self.is("zwrite", self.rules.zwrite_on) || zwrite_shader;
        let queue = self.props.get("renderQueue").and_then(Value::as_i64)?;
        transparent.then_some((queue, written))
    }

    fn transform(&self) -> Option<Value> {
        let [x, y, sx, sy] = self.vector("main_transform")?;
        Some(json!({"KHR_texture_transform": {"offset": [x, 1.0 - sy - y], "scale": [sx, sy]}}))
    }
}

impl Migration<'_> {
    pub(crate) fn material(
        &self,
        index: usize,
        base: &Material,
        image: &dyn Fn(u64) -> Option<String>,
    ) -> Option<Result<Material, String>> {
        let props = Props {
            props: self.properties.get(index)?,
            rules: self.rules,
        };
        let shader = props.shader()?;
        let unlit = props.unlit();
        if unlit.is_none() && shader != self.rules.shader {
            return Some(Err(format!(
                "VRM 0.x shader {shader} has no MToon 1.0 form; kept the glTF material"
            )));
        }
        let texture = |name: &str, transformed: bool| -> Result<Option<TextureRef>, String> {
            let Some(index) = props.texture(name) else {
                return Ok(None);
            };
            let image = image(index).ok_or_else(|| format!("VRM 0.x texture {index} names no image Kata kept"))?;
            Ok(Some(TextureRef {
                extensions: if transformed { props.transform() } else { None },
                ..TextureRef::new(image)
            }))
        };
        let queue = props.queue().map_or(0, |(queue, written)| {
            let table = if written {
                &self.queues.zwrite
            } else {
                &self.queues.transparent
            };
            table[&queue]
        });
        Some(unlit.map_or_else(
            || self.mtoon(&props, queue, &texture, base),
            |unlit| self.unlit(&props, unlit, queue, &texture, base),
        ))
    }

    fn gamma(&self, value: f32) -> f32 {
        value.max(0.0).powf(self.rules.gamma)
    }

    fn rgb(&self, color: [f32; 4]) -> [f32; 3] {
        [self.gamma(color[0]), self.gamma(color[1]), self.gamma(color[2])]
    }

    fn unlit(
        &self,
        props: &Props,
        unlit: Unlit,
        queue: i32,
        texture: &Texture,
        base: &Material,
    ) -> Result<Material, String> {
        let raw = props.color("base_color");
        let color = [self.gamma(raw[0]), self.gamma(raw[1]), self.gamma(raw[2]), raw[3]];
        let base_texture = texture("base", true)?;
        Ok(Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some(color),
                base_color_texture: base_texture.clone(),
                ..Pbr::default()
            }),
            alpha_mode: Some(match unlit {
                Unlit::Opaque => AlphaMode::Opaque,
                Unlit::Cutout => AlphaMode::Mask,
                Unlit::Transparent | Unlit::TransparentZwrite => AlphaMode::Blend,
            }),
            alpha_cutoff: (unlit == Unlit::Cutout).then(|| props.float("cutoff")),
            mtoon: Some(MToon {
                transparent_with_z_write: Some(unlit == Unlit::TransparentZwrite),
                render_queue_offset_number: Some(queue),
                shade_color_factor: Some([color[0], color[1], color[2]]),
                shade_multiply_texture: base_texture,
                ..MToon::default()
            }),
            ..base.clone()
        })
    }

    fn mtoon(&self, props: &Props, queue: i32, texture: &Texture, base: &Material) -> Result<Material, String> {
        let transparent = props.keyword("blend") == Some(true);
        let cutout = props.keyword("cutout") == Some(true);
        let color = props.color("base_color");
        let shift = props.float("shade_shift");
        let toony = props.float("shade_toony");
        let toony = (1.0 - toony).mul_add(0.5f32.mul_add(shift, 0.5), toony);
        let gi = props.float("gi_intensity");
        let matcap = texture("matcap", false)?;
        let mixed = props.is("outline_color_mode", self.rules.outline_color_mixed);
        Ok(Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some([
                    self.gamma(color[0]),
                    self.gamma(color[1]),
                    self.gamma(color[2]),
                    color[3],
                ]),
                base_color_texture: texture("base", true)?,
                ..Pbr::default()
            }),
            normal_texture: texture("normal", true)?.map(|normal| TextureRef {
                scale: Some(props.float("normal_scale")),
                ..normal
            }),
            emissive_texture: texture("emission", true)?,
            emissive_factor: Some(self.rgb(props.color("emission_color"))),
            alpha_mode: Some(if transparent {
                AlphaMode::Blend
            } else if cutout {
                AlphaMode::Mask
            } else {
                AlphaMode::Opaque
            }),
            alpha_cutoff: cutout.then(|| props.float("cutoff")),
            double_sided: Some(props.is("cull", self.rules.cull_off)),
            mtoon: Some(MToon {
                transparent_with_z_write: Some(transparent && props.is("zwrite", self.rules.zwrite_on)),
                render_queue_offset_number: Some(queue),
                shade_color_factor: Some(self.rgb(props.color("shade_color"))),
                shade_multiply_texture: texture("shade", true)?,
                shading_shift_factor: Some(-shift - (1.0 - toony)),
                shading_shift_texture: None,
                shading_toony_factor: Some(toony),
                gi_equalization_factor: Some(1.0 - gi),
                matcap_factor: matcap.as_ref().map(|_| [1.0; 3]),
                matcap_texture: matcap,
                parametric_rim_color_factor: Some(self.rgb(props.color("rim_color"))),
                rim_multiply_texture: texture("rim", true)?,
                rim_lighting_mix_factor: Some(props.float("rim_mix")),
                parametric_rim_fresnel_power_factor: Some(props.float("rim_fresnel")),
                parametric_rim_lift_factor: Some(props.float("rim_lift")),
                outline_width_mode: Some(outline_mode(&self.rules.outline_modes, props.float("outline_mode"))),
                outline_width_factor: Some(self.rules.outline_width_unit * props.float("outline_width")),
                outline_width_multiply_texture: texture("outline_width", true)?,
                outline_color_factor: Some(self.rgb(props.color("outline_color"))),
                outline_lighting_mix_factor: Some(if mixed { props.float("outline_mix") } else { 0.0 }),
                uv_animation_mask_texture: texture("uv_mask", true)?,
                uv_animation_scroll_x_speed_factor: Some(props.float("scroll_x")),
                uv_animation_scroll_y_speed_factor: Some(-props.float("scroll_y")),
                uv_animation_rotation_speed_factor: Some(props.float("rotation")),
            }),
            ..base.clone()
        })
    }
}

type Texture<'a> = dyn Fn(&str, bool) -> Result<Option<TextureRef>, String> + 'a;

fn outline_mode(modes: &[String], index: f32) -> OutlineWidthMode {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let name = modes.get(index as usize).or_else(|| modes.first());
    name.and_then(|name| serde_json::from_value(json!(name)).ok())
        .unwrap_or(OutlineWidthMode::None)
}

#[cfg(test)]
mod tests {
    use kata_model::Material;
    use serde_json::json;

    use super::{Edge, VRM0};

    #[test]
    fn vrm0_migration_keeps_unlit_alpha_linear_handles_false_blend_zero_gi_and_negative_gamma() {
        let root = json!({
            "extensions": {
                VRM0: {
                    "materialProperties": [
                        {
                            "shader": "VRM/UnlitTransparent",
                            "renderQueue": 3000,
                            "vectorProperties": {"_Color": [-0.25, 0.5, 1.0, 0.5]}
                        },
                        {
                            "shader": "VRM/MToon",
                            "renderQueue": 2000,
                            "keywordMap": {"_ALPHABLEND_ON": false},
                            "floatProperties": {"_IndirectLightIntensity": 0.0},
                            "vectorProperties": {"_Color": [-0.1, 0.5, 0.5, 1.0]}
                        }
                    ]
                }
            }
        });
        let edge = Edge::of(&root).expect("vrm0 edge");
        let migration = edge.materials().expect("materials");

        let unlit = migration
            .material(0, &Material::default(), &|_| None)
            .expect("present")
            .expect("migrated");
        let base_color = unlit
            .pbr_metallic_roughness
            .expect("pbr")
            .base_color_factor
            .expect("color");
        assert_eq!(base_color[0].to_bits(), 0.0_f32.to_bits());
        assert!(base_color.iter().all(|v| v.is_finite()));
        assert!((base_color[3] - 0.5).abs() < 1e-6, "alpha must stay linear");

        let mtoon_mat = migration
            .material(1, &Material::default(), &|_| None)
            .expect("present")
            .expect("migrated");
        let mtoon = mtoon_mat.mtoon.expect("mtoon");
        assert_eq!(mtoon.render_queue_offset_number, Some(0));
        assert!(mtoon.gi_equalization_factor.is_some_and(|v| (v - 1.0).abs() < 1e-6));
        let mtoon_color = mtoon_mat
            .pbr_metallic_roughness
            .expect("pbr")
            .base_color_factor
            .expect("color");
        assert_eq!(mtoon_color[0].to_bits(), 0.0_f32.to_bits());
    }
}
