use kata_lib::strip::Profile;
use kata_model::Ty;

use crate::spec::{op, param};
use crate::{Error, OpSpec};

pub const PROFILE: OpSpec = op(
    "profile",
    "Expand a scalar or check a sampled profile, returning one value per point.",
    &[
        param("value", "a scalar or array (JSON file in the CLI)")
            .of(Ty::Union(&[Ty::Float, Ty::Array("float32", &["N"])]))
            .unit("the profile's own unit"),
        param("count", "number of points").of(Ty::Int).unit("points"),
    ],
    &[],
)
.returns(Ty::Array("float32", &["N"]))
.errors(&["invalid_input"]);

pub const STRIP: OpSpec = op(
    crate::geometry::STRIP,
    "Build a Part with UVs and normals. Repeat each row's first point at its end for a closed seam.",
    &[
        param("rows", "points (R, C, 3), a JSON file in the CLI")
            .of(Ty::Array("float32", &["R", "C", "3"]))
            .unit("m"),
        param("v", "one V coordinate per row, a JSON file in the CLI")
            .of(Ty::Array("float32", &["R"]))
            .unit(
                "texture \
                                                                                                              V",
            ),
    ],
    &[],
)
.returns(Ty::Value("Part"))
.errors(&["invalid_input"]);

pub fn profile(value: &Profile, count: usize) -> Result<Vec<f32>, Error> {
    value.values("value", count).map_err(Error::Input)
}
