use kata_model::{CHARACTER_TY, FACES_TY, JSON_TY, OpSpec, POINTS_TY, Param, Ty};
use serde_json::{Map, Value, json};

use crate::core::op::{Domain, Op};
use crate::{DOMAINS, ERRORS, Error};

pub const fn param(name: &'static str, help: &'static str) -> Param {
    Param::new(name, help)
}

pub const fn op(
    name: &'static str,
    summary: &'static str,
    params: &'static [Param],
    changes: &'static [&'static str],
) -> OpSpec {
    OpSpec::new(name, summary, params).changes(changes)
}

macro_rules! mapping_shape {
    () => {
        "{bones: {Kata standard joint: joint name}, expressions: {Kata expression: [{part, morph, weight}]}}"
    };
}
pub(crate) use mapping_shape;

pub const MAPPING: Param = param(
    "mapping",
    concat!(
        mapping_shape!(),
        ", names as default_standard() gives them; a JSON file for the CLI; None is the character's own mapping"
    ),
)
.of(Ty::Object("Mapping"));
/// A toon shading program, as `load_shading` and the shading options take it.
pub const PROGRAM_TY: Ty = Ty::Object("ShadingProgram");
/// A camera argument, as `core::view` reads it.
pub const CAMERA_TY: Ty = Ty::Union(&[
    Ty::Value("Camera"),
    Ty::Value("Render"),
    Ty::Tuple(&[Ty::Float, Ty::Float]),
    Ty::Object("CameraFields"),
]);
/// How to draw, for an op that shows colour.
pub const RECIPE: Param = param(
    "recipe",
    "how to draw, as for render; None is default_recipe()[\"recipe\"]",
)
.of(Ty::Object("Recipe"))
.unit("as for render")
.optional()
.keyword();
pub const CHARACTER: Param = param("character", "a character").of(CHARACTER_TY);
pub const TOUCH: Param = param(
    "touch",
    "meters; a crossing pair is touching, not crossing, when neither face reaches more than touch through the \
     other's plane (the shallower side counts), like a closed eyelid meeting the lower lid; None is 0.00001",
)
.of(Ty::Float)
.unit("m")
.optional();
pub const POSITIONS: Param = param("positions", "vertex positions, (N, 3)").of(POINTS_TY).unit("m");
pub const FACES: Param = param("faces", "triangles, (F, 3)").of(FACES_TY).unit("vertex index");
pub const PATH: Param = param("path", "semantic path of a part, like hair.bangs.L").of(Ty::Str);
pub const LIMIT: Param = param("limit", "influences kept per vertex, 1 to 4")
    .of(Ty::Int)
    .unit("influences")
    .or("4");

pub const SPEC: OpSpec = op(
    "spec",
    "The contract of one op: its signature, input and output schema with units and defaults, footprint, errors \
     and examples. Without a name, every op with a one-line summary, the ops of each domain, the coordinate convention \
     and the error codes",
    &[param("name", "an op name, as spec() lists them").of(Ty::Str).optional()],
    &[],
)
.returns(JSON_TY)
.errors(&["unknown_name"])
.examples(&["print(kata.spec()[\"ops\"])\nprint(kata.spec(\"deform\")[\"signature\"])"]);

/// Every domain, core first.
pub fn domains() -> impl Iterator<Item = &'static Domain> {
    std::iter::once(&crate::core::CORE).chain(DOMAINS.iter().copied())
}

/// Every op's contract, domain by domain.
pub fn ops() -> impl Iterator<Item = &'static OpSpec> {
    domains().flat_map(|domain| domain.ops).map(|op| &op.spec)
}

/// One op by name.
pub fn lookup(name: &str) -> Result<&'static Op, Error> {
    domains()
        .flat_map(|domain| domain.ops)
        .find(|op| op.spec.name == name)
        .ok_or_else(|| {
            let known: Vec<&str> = ops().map(|op| op.name).collect();
            let message = format!("no op {name}; spec() lists them: {}", known.join(", "));
            Error::unknown("unknown_name", name, known, message).suggest("kata.spec()")
        })
}

/// One op's contract by name, or the catalog of every op.
pub fn spec(name: Option<&str>) -> Result<Value, Error> {
    let Some(name) = name else {
        let ops: Map<String, Value> = ops().map(|op| (op.name.to_owned(), json!(op.headline()))).collect();
        let domains: Map<String, Value> = domains()
            .map(|domain| {
                let names: Vec<&str> = domain.ops.iter().map(|op| op.spec.name).collect();
                (domain.name.to_owned(), json!({"summary": domain.summary, "ops": names}))
            })
            .collect();
        let errors: Map<String, Value> = ERRORS
            .iter()
            .map(|(code, meaning)| ((*code).to_owned(), json!(meaning)))
            .collect();
        return Ok(json!({
            "convention": kata_model::CONVENTION,
            "ops": ops,
            "domains": domains,
            "errors": errors,
        }));
    };
    lookup(name).map(|op| json!(op.spec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::INFLUENCES;

    #[test]
    fn the_limit_default_is_the_influence_cap() {
        assert_eq!(LIMIT.default, Some(INFLUENCES.to_string().as_str()));
    }

    #[test]
    fn the_stated_touch_is_the_bundled_one() {
        let touch = crate::thresholds().expect("bundled").touch;
        assert!(TOUCH.help.ends_with(&format!("None is {touch}")), "{}", TOUCH.help);
    }
}
