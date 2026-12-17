use std::collections::BTreeMap;

use kata_model::{Param, PartTree, Ty};
use kata_ops::{Arg, Args, Out};
use serde_json::{Value, json};

use super::{Failure, Verb, inline, inspect, json_flag, write};

fn argument(param: &Param, flags: &BTreeMap<&str, String>) -> Result<Arg<'static>, Failure> {
    let key = param.name;
    let Some(text) = flags.get(key) else {
        return match param.default_value() {
            Some(Value::Null) => Ok(Arg::None),
            Some(Value::String(name)) => Ok(Arg::Str(name)),
            Some(value) => Ok(Arg::Json(value.to_string())),
            None => Err(Failure::Usage(format!("missing --{key}"))),
        };
    };
    Ok(match param.ty {
        Ty::Str | Ty::Choice(_) => Arg::Str(text.clone()),
        Ty::Union(_) if !inline(text) => Arg::Str(text.clone()),
        _ => Arg::Json(json_flag::<Value>(flags, key)?.expect("present flag").to_string()),
    })
}

pub fn run(
    verb: &Verb,
    files: &[&str],
    flags: &BTreeMap<&str, String>,
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    let op = kata_ops::lookup(verb.ops[0])?;
    let file = |key| verb.positional.iter().position(|&s| s == key).map(|i| files[i]);
    let tree = file("file").map(load).transpose()?;
    let reference = file("reference")
        .or_else(|| flags.get("reference").map(String::as_str))
        .map(load)
        .transpose()?;
    let baseline = flags.get("baseline").map(|file| load(file)).transpose()?;
    let mut args = Args::default();
    for param in op.spec.params {
        let arg = match param.name {
            "character" => Arg::Character(tree.as_ref().expect("a character file")),
            "reference" => reference.as_ref().map_or(Arg::None, Arg::Character),
            "baseline" => baseline.as_ref().map_or(Arg::None, Arg::Character),
            "turnaround" => Arg::File(file("turnaround").expect("turnaround path").into()),
            _ => argument(param, flags)?,
        };
        args.push(param.name, arg);
    }
    let png = || file("png").expect("image output");
    let data = match op.call(&args)? {
        Out::Picture(bytes, data) => {
            write(png(), &bytes)?;
            data
        }
        Out::Edit(edit) => {
            if edit.receipt.mode == kata_ops::Mode::Exact {
                return Ok(json!(edit.receipt));
            }
            return super::written(file("out").expect("edit output"), &edit);
        }
        Out::Json(data) => data,
        Out::Camera(camera) => return Ok(json!(camera)),
        Out::Render(frame) => return inspect(&frame, png(), flags, load),
        _ => unreachable!("contract output"),
    };
    Ok(kata_ops::from_json(op.spec.name, &data)?)
}
