use kata_model::{OpSpec, Ty};

use crate::spec::{LIMIT, op, param};

pub const LIMIT_WEIGHTS: OpSpec = op(
    "limit_weights",
    "Per vertex: sum the weights of repeated joints, keep the largest limit influences, rescale them to sum 1 (a \
     vertex whose kept weights sum to 0 stays as it is) and pad unused slots with joint 0, weight 0",
    &[
        param("joints", "joints of a part, (N, 4)")
            .of(Ty::Array("uint16", &["N", "4"]))
            .unit("joint index"),
        param("weights", "weights of a part, (N, 4)")
            .of(Ty::Array("float32", &["N", "4"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

pub const PACK_WEIGHTS: OpSpec = op(
    "pack_weights",
    "Dense weights (N, joints) to the (N, 4) joints and weights a part holds, the way limit_weights does",
    &[
        param("dense", "one column per joint, (N, J)")
            .of(Ty::Array("float32", &["N", "J"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "skin",
    summary: "skin weights: merge, blend, limit, pack and transfer",
    ops: &[
        crate::Op::contract(crate::core::primitives::MERGE),
        crate::Op::contract(crate::core::primitives::BLEND),
        crate::Op::contract(crate::core::modeling::CLOSEST),
        crate::Op::contract(crate::core::modeling::TRANSFER),
        crate::Op::contract(LIMIT_WEIGHTS),
        crate::Op::contract(PACK_WEIGHTS),
    ],
};
