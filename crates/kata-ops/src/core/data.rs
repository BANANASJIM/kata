//! Bundled data by name: the standard, source maps, poses and each domain's own tables.
use kata_model::{JSON_TY, OpSpec, Ty};
use serde_json::{Map, Value, json};

use crate::Data;
use crate::spec::{domains, op, param};
use crate::{Args, Error, Out};

pub const DATA: OpSpec = op(
    "data",
    "Bundled data by name, as plain values to read, change and pass back. Without a name, every name with what it \
     holds",
    &[param("name", "a name, as data() lists them").of(Ty::Str).optional()],
    &[],
)
.returns(JSON_TY)
.errors(&["unknown_name", "bundled_data"])
.examples(&["print(kata.data())\nposes = kata.data('poses')['poses']"]);

pub const CORE: &[Data] = &[
    Data {
        name: "standard",
        summary: "The Kata standard: joints, part rules, expression controls, inference rules, geometry measured on \
                  game models by body type, and the anatomy section (structures, landmarks, metrics and bands)",
        read: || Ok(Out::Json(crate::STANDARD.to_owned())),
    },
    Data {
        name: "sources",
        summary: "Per source (VRM 0.x, VRM 1.0, VRoid, MMD/PMX, Mixamo, generic) its names for Kata joints, parts, \
                  slots and expressions; annotate and load read them",
        read: || Ok(Out::json(&kata_model::source::raw_sources())),
    },
    Data {
        name: "poses",
        summary: "The pose set {schema, poses: [POSE as in pose]}; it names Kata standard joints and expressions",
        read: || Ok(Out::Json(crate::DEFAULT_POSES.to_owned())),
    },
];

fn entries() -> impl Iterator<Item = &'static Data> {
    domains().flat_map(|domain| domain.data)
}

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let Some(name) = args.str_opt("name")? else {
        let names: Map<String, Value> = entries()
            .map(|data| (data.name.to_owned(), json!(data.summary)))
            .collect();
        return Ok(Out::json(&names));
    };
    let data = entries().find(|data| data.name == name).ok_or_else(|| {
        let known: Vec<&str> = entries().map(|data| data.name).collect();
        let message = format!("no data {name}; data() lists them: {}", known.join(", "));
        Error::unknown("unknown_name", name, known, message).suggest("kata.data()")
    })?;
    (data.read)()
}
