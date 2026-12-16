use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::standard::STANDARD;
use crate::{ChannelValue, Component, Material, Ramp, Toon};

static BUNDLED: LazyLock<Registry> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct File {
        materials: Registry,
    }
    serde_json::from_str::<File>(STANDARD)
        .expect("the bundled standard has a materials section")
        .materials
});

#[must_use]
pub fn registry() -> &'static Registry {
    &BUNDLED
}

/// The material standard in `assets/standard.json`: channels, class defaults and the initial values of new materials.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registry {
    pub version: String,
    pub custom_prefix: String,
    pub core: Material,
    pub ramp: Ramp,
    pub classes: BTreeMap<String, BTreeMap<String, ChannelValue>>,
    pub channels: BTreeMap<String, ChannelDef>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelDef {
    pub semantic: String,
    #[serde(rename = "type")]
    pub ty: ChannelType,
    #[serde(default)]
    pub default: Option<Value>,
    #[serde(default)]
    pub range: Option<[f32; 2]>,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub color_space: Option<ColorSpace>,
    #[serde(default)]
    pub sampling: Option<Sampling>,
    #[serde(default)]
    pub component: Option<Component>,
    #[serde(default)]
    pub core: bool,
    /// Optional spellings for u32 indices, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelType {
    F32,
    Vec2,
    Vec3,
    Vec4,
    U32,
    I32,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    Srgb,
    Linear,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    #[default]
    Linear,
    Nearest,
}

/// How a texture's bytes are read: decoded as colour or as data, interpolated or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encoding {
    pub color_space: ColorSpace,
    pub sampling: Sampling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Material,
    Class,
    Registry,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Resolved {
    pub channel: ChannelValue,
    pub source: Origin,
}

impl ChannelType {
    #[must_use]
    pub fn fits(self, value: &Value) -> bool {
        let numbers = |count: usize| {
            value
                .as_array()
                .is_some_and(|items| items.len() == count && items.iter().all(Value::is_number))
        };
        match self {
            Self::F32 => value.is_number(),
            Self::Vec2 => numbers(2),
            Self::Vec3 => numbers(3),
            Self::Vec4 => numbers(4),
            Self::U32 => value.is_u64(),
            Self::I32 => value.is_i64(),
            Self::Bool => value.is_boolean(),
        }
    }
}

impl Registry {
    /// A channel's value from the first layer that has it: the material, its class, the registry default.
    #[must_use]
    pub fn resolve(&self, toon: &Toon, name: &str) -> Option<Resolved> {
        let explicit = toon.channels.get(name);
        let class = toon
            .class
            .as_ref()
            .and_then(|class| self.classes.get(class))
            .and_then(|defaults| defaults.get(name));
        let default = self.channels.get(name).and_then(|def| def.default.clone());
        let source = if explicit.is_some() {
            Origin::Material
        } else if class.is_some() {
            Origin::Class
        } else {
            default.as_ref()?;
            Origin::Registry
        };
        let fallback = ChannelValue {
            value: default,
            ..ChannelValue::default()
        };
        let channel = [class, explicit]
            .into_iter()
            .flatten()
            .fold(fallback, |lower, upper| upper.over(&lower));
        Some(Resolved { channel, source })
    }

    #[must_use]
    pub fn ramp<'a>(&'a self, toon: &'a Toon) -> (&'a Ramp, Origin) {
        toon.ramp
            .as_ref()
            .map_or((&self.ramp, Origin::Registry), |ramp| (ramp, Origin::Material))
    }

    #[must_use]
    pub fn encoding(&self, channel: &str) -> Encoding {
        let def = self.channels.get(channel);
        Encoding {
            color_space: def.and_then(|def| def.color_space).unwrap_or(ColorSpace::Linear),
            sampling: def.and_then(|def| def.sampling).unwrap_or_default(),
        }
    }

    /// The first thing wrong with a semantic material, as a JSON pointer, what was expected and what exists.
    ///
    /// # Errors
    /// Names the field, the expected type, the value found and the fields that exist.
    pub fn validate(&self, toon: &Toon) -> Result<(), String> {
        for (name, channel) in &toon.channels {
            let Some(def) = self.channels.get(name) else {
                if name.starts_with(&self.custom_prefix) {
                    continue;
                }
                let known: Vec<&str> = self.channels.keys().map(String::as_str).collect();
                return Err(format!(
                    "/channels/{name}: no such channel; channels: {}; your own start with {}",
                    known.join(", "),
                    self.custom_prefix
                ));
            };
            if let Some(value) = &channel.value {
                let pointer = format!("/channels/{name}/value");
                if let Some(choice) = value.as_str()
                    && !def.choices.is_empty()
                {
                    if !def.choices.iter().any(|name| name == choice) {
                        return Err(format!(
                            "{pointer}: expected one of {}, got {value}",
                            def.choices.join(", ")
                        ));
                    }
                } else if !def.ty.fits(value) {
                    return Err(format!("{pointer}: expected {:?}, got {value}", def.ty));
                }
                if !def.choices.is_empty() && value.as_u64().is_some_and(|n| n >= def.choices.len() as u64) {
                    return Err(format!(
                        "{pointer}: expected one of {}, got {value}",
                        def.choices.join(", ")
                    ));
                }
            }
            if channel.texture.is_some() && def.color_space.is_none() {
                return Err(format!("/channels/{name}/texture: this channel takes no texture"));
            }
            if channel.base_tint.is_some() && def.ty != ChannelType::Vec3 {
                return Err(format!(
                    "/channels/{name}/baseTint: only vec3 colour channels take a tint"
                ));
            }
        }
        if let Some(ramp) = &toon.ramp {
            self.validate_stops(toon, &ramp.stops, "/ramp/stops")?;
            for (id, row) in &ramp.rows {
                self.validate_stops(toon, &row.stops, &format!("/ramp/rows/{id}/stops"))?;
            }
        }
        Ok(())
    }

    /// A note for each constant outside its channel's range.
    pub fn outside(&self, material: &str, toon: &Toon) -> impl Iterator<Item = String> {
        toon.channels.iter().filter_map(move |(name, channel)| {
            let [low, high] = self.channels.get(name)?.range?;
            let value = channel.value.as_ref()?;
            let number = value
                .as_f64()
                .into_iter()
                .chain(value.as_array().into_iter().flatten().filter_map(Value::as_f64))
                .find(|number| *number < f64::from(low) || *number > f64::from(high))?;
            Some(format!(
                "material {material}: /channels/{name}/value: {number} is outside the range [{low}, {high}]"
            ))
        })
    }

    fn validate_stops(&self, toon: &Toon, stops: &[crate::Stop], path: &str) -> Result<(), String> {
        if stops.len() < 2 || stops.windows(2).any(|pair| pair[0].at > pair[1].at) {
            return Err(format!("{path}: expected at least two stops with `at` ascending"));
        }
        for (index, stop) in stops.iter().enumerate() {
            for (field, name) in [("color", Some(&stop.color)), ("cool", stop.cool.as_ref())] {
                let Some(name) = name else { continue };
                if !self
                    .channels
                    .get(name)
                    .is_some_and(|def| matches!(def.ty, ChannelType::Vec3 | ChannelType::Vec4))
                    && !toon.channels.get(name).is_some_and(|ch| {
                        ch.base_tint.is_some()
                            || ch
                                .value
                                .as_ref()
                                .is_some_and(|v| ChannelType::Vec3.fits(v) || ChannelType::Vec4.fits(v))
                    })
                {
                    let mut known = String::new();
                    for (key, def) in &self.channels {
                        if matches!(def.ty, ChannelType::Vec3 | ChannelType::Vec4) {
                            write!(known, " {key}").expect("writing to a string");
                        }
                    }
                    return Err(format!(
                        "{path}/{index}/{field}: {name:?} is not a colour channel; colours:{known}"
                    ));
                }
            }
        }
        Ok(())
    }
}
