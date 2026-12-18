//! Long numeric arrays in a recipe file are stored as deflated little-endian bytes in base64. Unpacking gives back
//! the same JSON values: integers stay integers, and a float that is an exact f32 is stored as one.
use std::io::{Read, Write};

use serde_json::{Map, Number, Value, json};

use crate::{Error, input};

const KEY: &str = "$packed";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    U8,
    U16,
    U32,
    U64,
    I64,
    F32,
    F64,
}

const KINDS: [Kind; 7] = [
    Kind::U8,
    Kind::U16,
    Kind::U32,
    Kind::U64,
    Kind::I64,
    Kind::F32,
    Kind::F64,
];

impl Kind {
    const fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    fn of(number: &Number) -> Self {
        let float = || {
            let value = number.as_f64().expect("a float");
            #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
            if f64::from(value as f32) == value {
                Self::F32
            } else {
                Self::F64
            }
        };
        let unsigned = |n: u64| match n {
            0..=0xFF => Self::U8,
            0x100..=0xFFFF => Self::U16,
            0x1_0000..=0xFFFF_FFFF => Self::U32,
            _ => Self::U64,
        };
        match (number.as_u64(), number.is_i64()) {
            (Some(n), _) => unsigned(n),
            (None, true) => Self::I64,
            (None, false) => float(),
        }
    }

    fn join(self, other: Self) -> Option<Self> {
        let unsigned = |k: Self| k <= Self::U64;
        match (self, other) {
            (a, b) if unsigned(a) && unsigned(b) => Some(a.max(b)),
            (a, b) if a == b => Some(a),
            (Self::F32 | Self::F64, Self::F32 | Self::F64) => Some(Self::F64),
            _ => None,
        }
    }
}

/// The numbers of an array of numbers, or of an array of equally long arrays of numbers, with their row width.
fn numbers(items: &[Value]) -> Option<(Vec<&Number>, usize)> {
    let width = match items.first()? {
        Value::Number(_) => 0,
        Value::Array(row) => row.len(),
        _ => return None,
    };
    let mut out = Vec::with_capacity(items.len() * width.max(1));
    for item in items {
        match (item, width) {
            (Value::Number(n), 0) => out.push(n),
            (Value::Array(row), w) if w > 0 && row.len() == w => {
                for value in row {
                    out.push(value.as_number()?);
                }
            }
            _ => return None,
        }
    }
    Some((out, width))
}

fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).expect("writing to memory");
    encoder.finish().expect("writing to memory")
}

fn inflate(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::DeflateDecoder::new(bytes).read_to_end(&mut out)?;
    Ok(out)
}

fn encode(numbers: &[&Number], kind: Kind) -> Vec<u8> {
    let mut bytes = Vec::new();
    for n in numbers {
        let unsigned = || n.as_u64().expect("unsigned");
        match kind {
            #[allow(clippy::cast_possible_truncation)]
            Kind::U8 => bytes.push(unsigned() as u8),
            #[allow(clippy::cast_possible_truncation)]
            Kind::U16 => bytes.extend((unsigned() as u16).to_le_bytes()),
            #[allow(clippy::cast_possible_truncation)]
            Kind::U32 => bytes.extend((unsigned() as u32).to_le_bytes()),
            Kind::U64 => bytes.extend(unsigned().to_le_bytes()),
            Kind::I64 => bytes.extend(n.as_i64().expect("i64").to_le_bytes()),
            #[allow(clippy::cast_possible_truncation)]
            Kind::F32 => bytes.extend((n.as_f64().expect("f32") as f32).to_le_bytes()),
            Kind::F64 => bytes.extend(n.as_f64().expect("f64").to_le_bytes()),
        }
    }
    bytes
}

/// The value with each array of at least `at` numbers packed.
#[must_use]
pub fn pack(value: &Value, at: usize) -> Value {
    match value {
        Value::Object(map) => Value::Object(map.iter().map(|(k, v)| (k.clone(), pack(v, at))).collect()),
        Value::Array(items) => {
            if let Some((found, width)) = numbers(items).filter(|(found, _)| found.len() >= at)
                && let Some(kind) = found
                    .iter()
                    .map(|n| Kind::of(n))
                    .try_fold(Kind::of(found[0]), Kind::join)
            {
                return json!({KEY: {
                    "kind": kind.name(), "width": width, "count": items.len(),
                    "data": base64::encode(deflate(&encode(&found, kind))),
                }});
            }
            Value::Array(items.iter().map(|v| pack(v, at)).collect())
        }
        other => other.clone(),
    }
}

fn decode(packed: &Map<String, Value>) -> Result<Value, Error> {
    let bad = || input("a packed array in the recipe file is malformed");
    let zipped = base64::decode(packed["data"].as_str().ok_or_else(bad)?).map_err(|_| bad())?;
    let bytes = inflate(&zipped).map_err(|_| bad())?;
    let width = usize::try_from(packed["width"].as_u64().ok_or_else(bad)?).map_err(|_| bad())?;
    let kind = KINDS.into_iter().find(|k| packed["kind"] == k.name()).ok_or_else(bad)?;
    let numbers: Vec<Value> = bytes
        .chunks_exact(kind.size())
        .map(|w| {
            let word = |n: usize| -> [u8; 8] {
                let mut full = [0; 8];
                full[..n].copy_from_slice(w);
                full
            };
            match kind {
                Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64 => json!(u64::from_le_bytes(word(kind.size()))),
                Kind::I64 => json!(i64::from_le_bytes(word(8))),
                Kind::F32 => json!(f64::from(f32::from_le_bytes(w.try_into().expect("4 bytes")))),
                Kind::F64 => json!(f64::from_le_bytes(word(8))),
            }
        })
        .collect();
    let items: Vec<Value> = if width == 0 {
        numbers
    } else {
        numbers.chunks(width).map(|row| Value::Array(row.to_vec())).collect()
    };
    if Some(items.len() as u64) != packed["count"].as_u64() {
        return Err(bad());
    }
    Ok(Value::Array(items))
}

/// The value with every packed array restored.
pub fn unpack(value: Value) -> Result<Value, Error> {
    Ok(match value {
        Value::Object(map) => {
            if map.len() == 1
                && let Some(Value::Object(packed)) = map.get(KEY)
            {
                return decode(packed);
            }
            Value::Object(
                map.into_iter()
                    .map(|(k, v)| Ok((k, unpack(v)?)))
                    .collect::<Result<_, Error>>()?,
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(unpack).collect::<Result<_, _>>()?),
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::{pack, unpack};
    use serde_json::json;

    #[test]
    fn packing_restores_the_same_values() {
        let rows: Vec<_> = (0..600u16)
            .map(|i| json!([f64::from(f32::from(i) * 0.1), 1.0]))
            .collect();
        let value = json!({
            "small": (0..2000).map(|i| i % 200).collect::<Vec<u32>>(),
            "wide": (0..2000u64).map(|i| i << 40).collect::<Vec<_>>(),
            "signed": (0..2000i64).map(|i| -i).collect::<Vec<_>>(),
            "rows": rows,
            "fine": (0..2000).map(|i| f64::from(i) * 0.1).collect::<Vec<_>>(),
            "mixed": (0..2000).map(|i| if i % 2 == 0 { json!(i) } else { json!(0.5) }).collect::<Vec<_>>(),
            "short": [1, 2, 3],
        });
        let packed = pack(&value, 1024);
        assert!(packed["small"].get("$packed").is_some() && packed["mixed"].is_array());
        assert_eq!(unpack(packed).expect("unpacks"), value);
    }
}
