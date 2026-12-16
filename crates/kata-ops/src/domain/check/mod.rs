pub mod conform;

use crate::Error;

fn run_conform(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let mapping: Option<kata_model::Mapping> = args.json_opt("mapping")?;
    crate::measure::conform(args.character("character")?, args.str("profile")?, mapping.as_ref())
        .map(|report| crate::Out::json(&report))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "check",
    summary: "report where a character departs from the standard",
    replays: &[],
    ops: &[
        crate::Op::new(conform::CONFORM, run_conform),
        crate::Op::new(conform::DEFAULT_STANDARD, |_| {
            Ok(crate::Out::Json(crate::STANDARD.to_owned()))
        }),
    ],
};
