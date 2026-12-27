use std::collections::BTreeMap;

use serde_json::Value;

use super::parse::read_json;
use super::types::{
    DEFAULT_RAMP_END, DEFAULT_RAMP_START, DEFAULT_TOONY, Interpolation, RampColor, RampData, RampRow, RampStop,
    StructuredMaterial,
};
use crate::Error;

#[allow(clippy::cast_possible_truncation)]
fn parse_rgb(path: &str, value: &Value) -> Result<[f32; 3], Error> {
    let Some(items) = value.as_array().filter(|items| items.len() == 3) else {
        return Err(Error::Material(format!(
            "{path} got {value}, allowed: an RGB triple in [0, 1]"
        )));
    };
    let mut rgb = [0.0f32; 3];
    for (slot, item) in rgb.iter_mut().zip(items) {
        let Some(channel) = item.as_f64().filter(|v| (0.0..=1.0).contains(v)) else {
            return Err(Error::Material(format!(
                "{path} got {value}, allowed: an RGB triple in [0, 1]"
            )));
        };
        *slot = channel as f32;
    }
    Ok(rgb)
}

fn parse_ramp_color(path: &str, value: &Value) -> Result<RampColor, Error> {
    if let Some(keyword) = value.as_str() {
        return match keyword {
            "shade" => Ok(RampColor::Shade),
            "mid" => Ok(RampColor::Mid),
            "base" => Ok(RampColor::Base),
            _ => Err(Error::Material(format!(
                "{path} got {value}, allowed: shade, mid, base, an RGB triple, or {{\"multiply\": [r, g, b]}}"
            ))),
        };
    }
    if let Some(obj) = value.as_object() {
        if obj.len() == 1
            && let Some(mul) = obj.get("multiply")
        {
            return parse_rgb(&format!("{path}.multiply"), mul).map(RampColor::Multiply);
        }
        return Err(Error::Material(format!(
            "{path} got {value}, allowed: {{\"multiply\": [r, g, b]}}"
        )));
    }
    parse_rgb(path, value).map(RampColor::Constant)
}

fn parse_interpolation(path: &str, value: &Value) -> Result<Interpolation, Error> {
    if value.is_string()
        && let Some(mode) = read_json::<Interpolation>(value)
    {
        return Ok(mode);
    }
    Err(Error::Material(format!(
        "{path} got {value}, allowed: linear, smooth, step"
    )))
}

#[allow(clippy::cast_possible_truncation)]
fn parse_ramp_stops(path: &str, value: &Value, shift: f32) -> Result<Vec<RampStop>, Error> {
    let Some(items) = value.as_array().filter(|items| items.len() >= 2) else {
        return Err(Error::Material(format!(
            "{path} got {value}, allowed: a sequence of at least 2 ramp stops"
        )));
    };
    let mut stops = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let stop_path = format!("{path}[{idx}]");
        let Some(obj) = item.as_object() else {
            return Err(Error::Material(format!(
                "{stop_path} got {item}, allowed: a stop object with 'at' and 'color'"
            )));
        };
        for key in obj.keys() {
            if !matches!(key.as_str(), "at" | "color" | "cool") {
                return Err(Error::Material(format!(
                    "{stop_path} has unknown key {key:?}, allowed: at, color, cool"
                )));
            }
        }
        let Some(at_val) = obj
            .get("at")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && v.abs() <= f64::from(f32::MAX))
        else {
            return Err(Error::Material(format!("{stop_path}.at must be a finite number")));
        };
        let at = at_val as f32 - shift;
        let color = obj.get("color").map_or(Ok(RampColor::Base), |c| {
            parse_ramp_color(&format!("{stop_path}.color"), c)
        })?;
        let cool = obj
            .get("cool")
            .map(|c| parse_ramp_color(&format!("{stop_path}.cool"), c))
            .transpose()?;
        stops.push(RampStop { at, color, cool });
    }
    Ok(stops)
}

fn parse_ramp_rows(base_path: &str, raw_rows_val: &Value, shift: f32) -> Result<BTreeMap<u32, RampRow>, Error> {
    let Some(raw_rows) = raw_rows_val.as_object() else {
        return Err(Error::Material(format!(
            "{base_path}.rows got {raw_rows_val}, allowed: an object of u32 row IDs"
        )));
    };
    let mut rows = BTreeMap::new();
    for (id_str, row_val) in raw_rows {
        let id = (!id_str.is_empty() && id_str.bytes().all(|b| b.is_ascii_digit()))
            .then(|| id_str.parse::<u32>().ok())
            .flatten()
            .ok_or_else(|| {
                Error::Material(format!(
                    "{base_path}.rows[{id_str:?}] must be an ASCII u32 integer string key"
                ))
            })?;
        let row_path = format!("{base_path}.rows.{id_str}");
        let Some(row_obj) = row_val.as_object() else {
            return Err(Error::Material(format!(
                "{row_path} got {row_val}, allowed: an object with 'stops' and optional 'interpolation'"
            )));
        };
        for key in row_obj.keys() {
            if !matches!(key.as_str(), "stops" | "interpolation") {
                return Err(Error::Material(format!(
                    "{row_path} has unknown key {key:?}, allowed: stops, interpolation"
                )));
            }
        }
        let row_interp = row_obj
            .get("interpolation")
            .map(|v| parse_interpolation(&format!("{row_path}.interpolation"), v))
            .transpose()?
            .unwrap_or_default();
        let stops_val = row_obj.get("stops").ok_or_else(|| {
            Error::Material(format!(
                "{row_path}.stops is required, allowed: a sequence of at least 2 ramp stops"
            ))
        })?;
        let row_stops = parse_ramp_stops(&format!("{row_path}.stops"), stops_val, shift)?;
        rows.insert(
            id,
            RampRow {
                stops: row_stops,
                interpolation: row_interp,
            },
        );
    }
    Ok(rows)
}

pub(super) fn parse_ramp(name: &str, kata_toon: &BTreeMap<String, Value>) -> Result<RampData, Error> {
    let scalar_shift = kata_toon
        .get("shading_shift")
        .and_then(|v| read_json::<f32>(v).or_else(|| v.as_object()?.get("factor").and_then(read_json::<f32>)));
    let toony = kata_toon.get("shading_toony").and_then(read_json::<f32>);
    if let Some(ramp_val) = kata_toon.get("ramp") {
        let base_path = format!("{name}: kata_toon.ramp");
        let Some(ramp_obj) = ramp_val.as_object() else {
            return Err(Error::Material(format!(
                "{base_path} got {ramp_val}, allowed: an object with 'stops', 'interpolation', and/or 'rows'"
            )));
        };
        for key in ramp_obj.keys() {
            if !matches!(key.as_str(), "stops" | "interpolation" | "rows") {
                return Err(Error::Material(format!(
                    "{base_path} has unknown key {key:?}, allowed: stops, interpolation, rows"
                )));
            }
        }
        let shift = scalar_shift.unwrap_or(0.0);
        let interpolation = ramp_obj
            .get("interpolation")
            .map(|v| parse_interpolation(&format!("{base_path}.interpolation"), v))
            .transpose()?
            .unwrap_or_default();
        let parsed_stops = ramp_obj
            .get("stops")
            .map(|v| parse_ramp_stops(&format!("{base_path}.stops"), v, shift))
            .transpose()?;
        let rows = ramp_obj
            .get("rows")
            .map(|v| parse_ramp_rows(&base_path, v, shift))
            .transpose()?
            .unwrap_or_default();
        if parsed_stops.is_some() || !rows.is_empty() {
            let stops = parsed_stops.unwrap_or_else(|| {
                let t = toony.unwrap_or(DEFAULT_TOONY);
                vec![
                    RampStop {
                        at: t - 1.0 - shift,
                        color: RampColor::Shade,
                        cool: None,
                    },
                    RampStop {
                        at: 1.0 - t - shift,
                        color: RampColor::Base,
                        cool: None,
                    },
                ]
            });
            return Ok(RampData {
                stops,
                interpolation,
                rows,
                explicit: true,
            });
        }
    }
    if scalar_shift.is_some() || toony.is_some() {
        let s = scalar_shift.unwrap_or(0.0);
        let t = toony.unwrap_or(DEFAULT_TOONY);
        return Ok(RampData {
            stops: vec![
                RampStop {
                    at: t - 1.0 - s,
                    color: RampColor::Shade,
                    cool: None,
                },
                RampStop {
                    at: 1.0 - t - s,
                    color: RampColor::Base,
                    cool: None,
                },
            ],
            interpolation: Interpolation::Linear,
            rows: BTreeMap::new(),
            explicit: true,
        });
    }
    Ok(RampData::default())
}

#[must_use]
pub fn ramp_bounds(material: Option<&StructuredMaterial>) -> [f32; 2] {
    material.map_or([DEFAULT_RAMP_START, DEFAULT_RAMP_END], StructuredMaterial::ramp_bounds)
}

/// Pack ramp row headers followed by stop triples `(position and sources, warm, cool)` for `kata_rows`.
/// Source codes: `0` constant RGB, `1` shade, `2` base, `3` multiply by base, `4` mid.
#[must_use]
pub fn rows(material: Option<&StructuredMaterial>) -> Vec<[f32; 4]> {
    let default_ramp = RampData::default();
    let ramp = material.map_or(&default_ramp, |m| &m.ramp);
    let bits = f32::from_bits;
    let index = |n: usize| bits(u32::try_from(n).expect("buffer index fits"));
    let mut data = vec![[0.0; 4]; ramp.rows.len() + 2];
    data[0][0] = index(ramp.rows.len() + 1);
    let encode_color = |color: RampColor| -> (f32, [f32; 4]) {
        match color {
            RampColor::Shade => (1.0, [0.0; 4]),
            RampColor::Base => (2.0, [0.0; 4]),
            RampColor::Multiply([r, g, b]) => (3.0, [r, g, b, 1.0]),
            RampColor::Mid => (4.0, [0.0; 4]),
            RampColor::Constant([r, g, b]) => (0.0, [r, g, b, 1.0]),
        }
    };
    let mut append = |slot: usize, id: u32, stops: &[RampStop], mode: Interpolation| {
        let interpolation = match mode {
            Interpolation::Linear => 0.0,
            Interpolation::Smooth => 1.0,
            Interpolation::Step => 2.0,
        };
        data[slot] = [bits(id), index(data.len()), index(stops.len()), interpolation];
        for stop in stops {
            let (a, warm) = encode_color(stop.color);
            let (b, cool) = stop.cool.map_or((a, warm), encode_color);
            data.extend([[stop.at, a, b, 0.0], warm, cool]);
        }
    };
    append(1, 0, &ramp.stops, ramp.interpolation);
    for (i, (&id, row)) in ramp.rows.iter().enumerate() {
        append(i + 2, id, &row.stops, row.interpolation);
    }
    data
}
