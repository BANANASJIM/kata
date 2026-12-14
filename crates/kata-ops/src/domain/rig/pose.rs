use crate::spec::{CHARACTER, op, param};
use kata_model::{OpSpec, Ty};

pub const SPEC: OpSpec = op(
    "rig_pose",
    "Resolve two-axis controls from character.relations.couplings into a pose for pose(). Each control has \
     bind [u,v], increasing grid [us,vs], and a chain of {joint,axes,angles}. Supply three ordered model axes \
     and angle triples in degrees, u varying fastest. Frames are absolute relative to the chain base. \
     Optional glide {positions,indices,markers,iterations,prior_m?,minimum_gap_m?} adjusts the first two frames. \
     prior_m tracks bind distances from second-link markers to a fixed triangle surface (model space, metres). \
     minimum_gap_m uses outward winding and projects close markers out, up to their bind gap. It also works \
     alone for free separation and tangential sliding. Check remaining intersections after the iteration budget. \
     Optional shapes [{part,grid,keys}] blend morph names (null for zero). Out-of-grid inputs are errors.",
    &[
        CHARACTER,
        param("controls", "Coupling name to [u,v] coordinates.")
            .of(Ty::Map(&Ty::Tuple(&[Ty::Float, Ty::Float])))
            .unit("grid coordinates"),
    ],
    &[],
)
.returns(Ty::Object("Pose"))
.errors(&["invalid_input"]);

pub fn run_pose(args: &crate::Args<'_>) -> Result<crate::Out, crate::Error> {
    let pose = kata_rig::coupling::pose(args.character("character")?, &args.json("controls")?).map_err(crate::input)?;
    Ok(crate::Out::json(&pose))
}
