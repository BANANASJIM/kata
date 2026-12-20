use std::collections::BTreeMap;

use serde_json::Value;

use super::parse::read_json;
use super::types::{
    DEFAULT_RAMP_END, DEFAULT_RAMP_START, DEFAULT_TOONY, Interpolation, RampColor, RampData, RampRow, RampStop,
    StructuredMaterial,
};

fn parse_ramp_color(value: &Value) -> RampColor {
    if let Some(rgb) = read_json::<[f32; 3]>(value) {
        return RampColor::Constant(rgb);
    }
    match value.as_str() {
        Some("shade") => RampColor::Shade,
        Some("mid") => RampColor::Mid,
        _ => RampColor::Base,
    }
}

fn parse_ramp_stops(items: &[Value], shift: f32) -> Option<Vec<RampStop>> {
    if items.len() < 2 {
        return None;
    }
    let mut stops = Vec::with_capacity(items.len());
    for item in items {
        let obj = item.as_object()?;
        let at = obj.get("at").and_then(read_json::<f32>)? - shift;
        let color = obj.get("color").map_or(RampColor::Base, parse_ramp_color);
        let cool = obj.get("cool").map(parse_ramp_color);
        stops.push(RampStop { at, color, cool });
    }
    Some(stops)
}

pub(super) fn parse_ramp(kata_toon: &BTreeMap<String, Value>) -> RampData {
    let scalar_shift = kata_toon
        .get("shading_shift")
        .and_then(|v| read_json::<f32>(v).or_else(|| v.as_object()?.get("factor").and_then(read_json::<f32>)));
    let toony = kata_toon.get("shading_toony").and_then(read_json::<f32>);
    if let Some(ramp_obj) = kata_toon.get("ramp").and_then(Value::as_object)
        && let Some(stops_arr) = ramp_obj.get("stops").and_then(Value::as_array)
        && let Some(stops) = parse_ramp_stops(stops_arr, scalar_shift.unwrap_or(0.0))
    {
        let interpolation = ramp_obj
            .get("interpolation")
            .and_then(read_json::<Interpolation>)
            .unwrap_or_default();
        let mut rows = BTreeMap::new();
        if let Some(raw_rows) = ramp_obj.get("rows").and_then(Value::as_object) {
            for (id_str, row_val) in raw_rows {
                if let Ok(id) = id_str.parse::<u32>()
                    && let Some(row_obj) = row_val.as_object()
                    && let Some(row_stops) = row_obj
                        .get("stops")
                        .and_then(Value::as_array)
                        .and_then(|arr| parse_ramp_stops(arr, scalar_shift.unwrap_or(0.0)))
                {
                    let row_interp = row_obj
                        .get("interpolation")
                        .and_then(read_json::<Interpolation>)
                        .unwrap_or_default();
                    rows.insert(
                        id,
                        RampRow {
                            stops: row_stops,
                            interpolation: row_interp,
                        },
                    );
                }
            }
        }
        return RampData {
            stops,
            interpolation,
            rows,
            explicit: true,
        };
    }
    if scalar_shift.is_some() || toony.is_some() {
        let s = scalar_shift.unwrap_or(0.0);
        let t = toony.unwrap_or(DEFAULT_TOONY);
        return RampData {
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
        };
    }
    RampData::default()
}

#[must_use]
pub fn ramp_bounds(material: Option<&StructuredMaterial>) -> [f32; 2] {
    material.map_or([DEFAULT_RAMP_START, DEFAULT_RAMP_END], StructuredMaterial::ramp_bounds)
}

/// Pack ramp row headers followed by stop triples `(position and sources, warm, cool)` for `kata_rows`.
/// Source codes: `0` constant RGB, `1` shade, `2` base, `4` mid.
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
