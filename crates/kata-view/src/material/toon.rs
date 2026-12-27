//! Validate both the hull state and the shader inputs before missing textures can mask bad bindings.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::Value;

use super::types::{Component, OutlineMode, OutlineState};
use crate::{Error, OutlineUnit};

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Field {
    Mode,
    Unit,
    Number,
    Nonnegative,
    Ratio,
    Color,
    Rgb,
    WidthTexture,
    Image,
    Texcoord,
    String,
    Object,
    Component,
}

type Fields = BTreeMap<&'static str, Field>;
static SCHEMA: LazyLock<BTreeMap<&str, Fields>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../python/kata/core/toon_fields.json"))
        .expect("the bundled toon field schema parses")
});

fn rgb(value: &Value) -> bool {
    <[f64; 3]>::deserialize(value).is_ok_and(|channels| channels.into_iter().all(|v| (0.0..=1.0).contains(&v)))
}

fn check_field(path: &str, kind: Field, value: &Value) -> Result<(), Error> {
    let number = value.as_f64().filter(|v| v.abs() <= f64::from(f32::MAX));
    let (valid, allowed) = match kind {
        Field::Mode => (
            value.is_string() && OutlineMode::deserialize(value).is_ok(),
            "none or hull",
        ),
        Field::Unit => (
            value.is_string() && OutlineUnit::deserialize(value).is_ok(),
            "world_mm or screen_ratio",
        ),
        Field::Number => (number.is_some(), "a finite number"),
        Field::Nonnegative => (number.is_some_and(|v| v >= 0.0), "a finite non-negative number"),
        Field::Ratio => (number.is_some_and(|v| (0.0..=1.0).contains(&v)), "a number in [0, 1]"),
        Field::Color if value.is_object() => return check_fields(path, "color_texture", value),
        Field::Color | Field::Rgb => (rgb(value), "an RGB triple in [0, 1]"),
        Field::WidthTexture => return check_fields(path, "width_texture", value),
        Field::Image => (
            value.as_str().is_some_and(|s| s.starts_with("image/") && s != "image/"),
            "an image/<name> slot",
        ),
        Field::Texcoord => (value.is_u64(), "a non-negative integer"),
        Field::String => (value.is_string(), "a color space name"),
        Field::Object => (value.is_object(), "a sampler mapping"),
        Field::Component => (
            value.as_str().and_then(Component::parse).is_some(),
            "r/g/b/a or x/y/z/w",
        ),
    };
    if !valid {
        return Err(Error::Material(format!("{path} got {value}, allowed: {allowed}")));
    }
    Ok(())
}

fn check_fields(path: &str, section: &str, value: &Value) -> Result<(), Error> {
    let rules = &SCHEMA[section];
    let keys = || rules.keys().copied().collect::<Vec<_>>().join(", ");
    let Some(fields) = value.as_object() else {
        return Err(Error::Material(format!(
            "{path} got {value}, allowed: a mapping with keys {}",
            keys()
        )));
    };
    for (key, field) in fields {
        let Some(&kind) = rules.get(key.as_str()) else {
            return Err(Error::Material(format!(
                "{path} has unknown key {key:?}, allowed: {}",
                keys()
            )));
        };
        check_field(&format!("{path}.{key}"), kind, field)?;
    }
    if rules.contains_key("image") && !fields.contains_key("image") {
        return Err(Error::Material(format!(
            "{path}.image is required, allowed: an image/<name> slot"
        )));
    }
    Ok(())
}

pub(super) fn parse(name: &str, toon: &BTreeMap<String, Value>) -> Result<Option<OutlineState>, Error> {
    if let Some(value) = toon.get("rim") {
        check_fields(&format!("{name}: kata_toon.rim"), "rim", value)?;
    }
    let Some(value) = toon.get("outline") else {
        return Ok(None);
    };
    let path = format!("{name}: kata_toon.outline");
    check_fields(&path, "outline", value)?;
    let state = OutlineState::deserialize(value).map_err(|err| Error::Material(format!("{path}: {err}")))?;
    if let (Some(min_px), Some(max_px)) = (state.min_width_px, state.max_width_px)
        && min_px > max_px
    {
        return Err(Error::Material(format!(
            "{path}.min_width_px ({min_px}) must be <= max_width_px ({max_px})"
        )));
    }
    Ok(Some(state))
}
