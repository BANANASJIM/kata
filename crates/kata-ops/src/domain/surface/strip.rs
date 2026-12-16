use kata_model::Ty;

use crate::OpSpec;
use crate::spec::{op, param};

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
