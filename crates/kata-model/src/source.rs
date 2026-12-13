use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

const BUNDLED: &[(&str, &str)] = &[
    ("generic", include_str!("../../../assets/sources/generic.json")),
    ("vroid", include_str!("../../../assets/sources/vroid.json")),
    ("mmd", include_str!("../../../assets/sources/mmd.json")),
    ("mixamo", include_str!("../../../assets/sources/mixamo.json")),
    ("vrm0", include_str!("../../../assets/sources/vrm0.json")),
    ("vrm1", include_str!("../../../assets/sources/vrm1.json")),
];

static MAPS: LazyLock<Vec<SourceMap>> = LazyLock::new(|| {
    let raw: Vec<SourceMap> = BUNDLED
        .iter()
        .map(|(name, text)| serde_json::from_str(text).unwrap_or_else(|error| panic!("source map {name}: {error}")))
        .collect();
    raw.iter().map(|map| map.resolved(&raw)).collect()
});

#[must_use]
pub fn sources() -> &'static [SourceMap] {
    &MAPS
}

#[must_use]
pub fn source(name: &str) -> Option<&'static SourceMap> {
    MAPS.iter().find(|map| map.name == name)
}

#[must_use]
pub fn raw_sources() -> Value {
    BUNDLED
        .iter()
        .map(|(name, text)| {
            (
                (*name).to_owned(),
                serde_json::from_str(text).expect("bundled source maps parse"),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceMap {
    pub name: String,
    #[serde(default)]
    pub extends: Option<String>,
    #[serde(default)]
    pub normalize: Normalize,
    #[serde(default)]
    pub sides: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub joints: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub secondary: Vec<Secondary>,
    #[serde(default)]
    pub parts: Vec<PartRule>,
    #[serde(default)]
    pub slots: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    #[serde(default)]
    pub expressions: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub humanoid: BTreeMap<String, String>,
    #[serde(default)]
    pub presets: BTreeMap<String, String>,
    #[serde(default)]
    pub custom: Option<String>,
    #[serde(default)]
    pub bind_weight_unit: Option<f32>,
    #[serde(default)]
    pub mtoon: Option<MToonV0>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Normalize {
    #[serde(default)]
    pub strip: Vec<String>,
    #[serde(default)]
    pub extract: Vec<String>,
    #[serde(default)]
    pub morphs: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Secondary {
    pub namespace: String,
    pub tokens: Vec<String>,
    #[serde(default)]
    pub under: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartRule {
    pub role: String,
    #[serde(default)]
    pub slot: Option<String>,
    pub tokens: Vec<String>,
    pub weight: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MToonV0 {
    pub shader: String,
    pub unlit: BTreeMap<String, Unlit>,
    pub keywords: BTreeMap<String, String>,
    pub vectors: BTreeMap<String, (String, [f32; 4])>,
    pub floats: BTreeMap<String, (String, f32)>,
    pub textures: BTreeMap<String, String>,
    pub outline_modes: Vec<String>,
    pub outline_width_unit: f32,
    pub gamma: f32,
    pub cull_off: f32,
    pub zwrite_on: f32,
    pub outline_color_mixed: f32,
    pub queue_offsets: BTreeMap<String, [i32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unlit {
    Opaque,
    Cutout,
    Transparent,
    TransparentZwrite,
}

impl SourceMap {
    fn resolved(&self, all: &[Self]) -> Self {
        let Some(parent) = self
            .extends
            .as_ref()
            .and_then(|name| all.iter().find(|map| &map.name == name))
        else {
            return self.clone();
        };
        let parent = parent.resolved(all);
        let mut joints = parent.joints;
        for (name, aliases) in &self.joints {
            let inherited = joints.remove(name).unwrap_or_default();
            joints.insert(name.clone(), aliases.iter().cloned().chain(inherited).collect());
        }
        let mut expressions = parent.expressions;
        for (name, aliases) in &self.expressions {
            let inherited = expressions.remove(name).unwrap_or_default();
            expressions.insert(name.clone(), aliases.iter().cloned().chain(inherited).collect());
        }
        let mut slots = parent.slots;
        for (role, table) in &self.slots {
            let merged = slots.entry(role.clone()).or_default();
            for (slot, tokens) in table {
                let inherited = merged.remove(slot).unwrap_or_default();
                merged.insert(slot.clone(), tokens.iter().cloned().chain(inherited).collect());
            }
        }
        let chain = |mine: &[String], theirs: Vec<String>| mine.iter().cloned().chain(theirs).collect();
        Self {
            name: self.name.clone(),
            extends: self.extends.clone(),
            normalize: Normalize {
                strip: chain(&self.normalize.strip, parent.normalize.strip),
                extract: chain(&self.normalize.extract, parent.normalize.extract),
                morphs: chain(&self.normalize.morphs, parent.normalize.morphs),
            },
            sides: if self.sides.is_empty() {
                parent.sides
            } else {
                self.sides.clone()
            },
            joints,
            secondary: self.secondary.iter().cloned().chain(parent.secondary).collect(),
            parts: self.parts.iter().cloned().chain(parent.parts).collect(),
            slots,
            expressions,
            humanoid: parent.humanoid.into_iter().chain(self.humanoid.clone()).collect(),
            presets: parent.presets.into_iter().chain(self.presets.clone()).collect(),
            custom: self.custom.clone().or(parent.custom),
            bind_weight_unit: self.bind_weight_unit.or(parent.bind_weight_unit),
            mtoon: self.mtoon.clone().or(parent.mtoon),
        }
    }
}
