//! A part as one of its steps found or left it, for an algorithm that computes that step.
use kata_model::{OpSpec, Ty};

use crate::recipe::replay::{self, Replayed};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};

pub const SPEC: OpSpec = op(
    "stage",
    "The part as step found it (before) or left it (after), from the character as it stands. Compute a caller's \
     step from before, and read another part's step from after.",
    &[
        CHARACTER,
        PATH,
        param("step", "step name, as recipe(character, path) lists it").of(Ty::Str),
        param("when", "before or after the step")
            .of(Ty::Choice(&["before", "after"]))
            .keyword()
            .or("'before'"),
    ],
    &[],
)
.returns(Ty::Value("Part"))
.errors(&["invalid_input", "unknown_part"]);

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let index = replay::find(part(tree, path)?, path, args.str("step")?)?;
    let end = match args.str_opt("when")?.unwrap_or("before") {
        "before" if index == 0 => {
            return Err(input(format!(
                "{path}:{} is the first step; it finds no part. Ask for when='after'",
                args.str("step")?
            )));
        }
        "before" => index,
        "after" => index + 1,
        other => return Err(input(format!("when is before or after, not {other}"))),
    };
    let mesh = replay::rewind(tree, &parse(path)?, end, &mut Replayed::scratch())?;
    Ok(Out::Part(Box::new(mesh)))
}
