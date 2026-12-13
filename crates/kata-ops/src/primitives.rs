use kata_kernel::weights::{self, Weights};
use kata_lib::strip::{Profile, Strip};

use kata_model::{EDIT_TY, Ty};

use super::{CHARACTER, Error, LIMIT, Mesh, OpSpec, PartTree, Skin, op, param};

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
    "strip",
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

pub const APPEND: OpSpec = op(
    "append_chains",
    "Return a character with chains under a shared parent. Joint axes inherit the parent bind frame.",
    &[
        CHARACTER,
        param("parent", "joint name").of(Ty::Str),
        param(
            "chains",
            "list of chains of [name, [x,y,z]] in bind space, a JSON file in the CLI",
        )
        .of(Ty::List(&Ty::List(&Ty::Tuple(&[
            Ty::Str,
            Ty::Array("float32", &["3"]),
        ]))))
        .unit("m"),
    ],
    &["skeleton/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"]);

pub const MERGE: OpSpec = op(
    "merge_weights",
    "Sum repeated joints in encounter order, preserving total weight and padding to four slots.",
    &[
        param("joints", "joint indices (N, 4)")
            .of(Ty::Array("uint16", &["N", "4"]))
            .unit("joint index"),
        param("weights", "weights (N, 4)")
            .of(Ty::Array("float32", &["N", "4"]))
            .unit("weight"),
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

pub const BLEND: OpSpec = op(
    "blend_weights",
    "Merge, limit and normalize arbitrary-length rows. Return joints, weights and dropped mass (1 for an unweighted \
     row).",
    &[
        param("joints", "joint indices per vertex")
            .of(Ty::Array("uint16", &["N", "K"]))
            .unit("joint index"),
        param("weights", "weights in matching rows")
            .of(Ty::Array("float32", &["N", "K"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(Ty::Map(&Ty::Array("any", &["N", "4"])))
.errors(&["invalid_input"]);

pub fn profile(value: &Profile, count: usize) -> Result<Vec<f32>, Error> {
    value.values("value", count).map_err(Error::Input)
}

pub fn strip(rows: &[Vec<[f32; 3]>], v: &[f32]) -> Result<Mesh, Error> {
    if rows.len() < 2 || v.len() != rows.len() {
        return Err(Error::Input("give at least two rows and one v per row".into()));
    }
    let mut strip = Strip::default();
    for (i, (points, &v)) in rows.iter().zip(v).enumerate() {
        strip
            .row(points, v, i == 0)
            .map_err(|e| Error::Input(format!("row {i}: {e}")))?;
    }
    let mut mesh = strip.finish();
    super::modeling::stamp(&mut mesh, STRIP.name, serde_json::json!({"rows":rows,"v":v}));
    Ok(mesh)
}

pub fn append_chains(tree: &PartTree, parent: &str, chains: &[Vec<(String, [f32; 3])>]) -> Result<PartTree, Error> {
    let mut tree = tree.clone();
    let rig = tree
        .skeleton
        .as_mut()
        .ok_or_else(|| Error::Input("chains need a skeleton".into()))?;
    let id = rig
        .names
        .iter()
        .position(|name| name == parent)
        .ok_or_else(|| Error::Input(format!("no parent joint {parent}")))?;
    let id = u16::try_from(id).map_err(|error| Error::Input(error.to_string()))?;
    kata_kernel::skeleton::append_chains(rig, id, chains).map_err(Error::Input)?;
    Ok(tree)
}

pub fn merge_weights(joints: &[[u16; 4]], weights: &[[f32; 4]]) -> Result<Skin, Error> {
    matching_rows(joints.len(), weights.len())?;
    let (joints, weights): (Vec<_>, Vec<_>) = joints.iter().zip(weights).map(|(&j, &w)| weights::merged(j, w)).unzip();
    Ok((joints.into(), weights.into()))
}

pub fn blend_weights(joints: &[Vec<u16>], weights: &[Vec<f32>], limit: usize) -> Result<Vec<Weights>, Error> {
    matching_rows(joints.len(), weights.len())?;
    joints
        .iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (j, w))| {
            if j.len() != w.len() {
                return Err(Error::Input(format!(
                    "row {i}: {} joints but {} weights",
                    j.len(),
                    w.len()
                )));
            }
            weights::pack_row(j.iter().copied().zip(w.iter().copied()), limit).map_err(|e| Error::Input(e.to_string()))
        })
        .collect()
}

pub fn matching_rows(joints: usize, weights: usize) -> Result<(), Error> {
    if joints != weights {
        return Err(Error::Input(format!(
            "joints has {joints} rows and weights {weights}; they need the same"
        )));
    }
    Ok(())
}
