use kata_model::{Anchor, Mesh, OpSpec, SemanticPath, Ty};
use serde::{Deserialize, Serialize};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input};

pub(super) const ADDRESS: OpSpec = op(
    "address",
    "Attach the current polygon ID and ordered point IDs to a triangle anchor for explain(sample=...). Resolve on the source topology before editing.",
    &[
        CHARACTER,
        PATH,
        param("anchor", "Triangle index and corner weights as {face, barycentric}.").of(Ty::Object("SurfaceAnchor")),
        param("level","Resolve this triangle on the cage evaluated at this subdivision level.").of(Ty::Int).keyword().optional().unit("subdivisions"),
    ],
    &[],
)
.returns(Ty::Object("SurfaceAddress"))
.errors(&["invalid_input", "unknown_part"])
.examples(&["sample = kata.address(character, path, anchor)\nhit = kata.explain(frame, sample=sample)['sample']"]);

#[derive(Deserialize, Serialize)]
pub struct Address {
    pub path: SemanticPath,
    pub anchor: Anchor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<u32>,
    pub face_id: u64,
    pub point_ids: [u64; 3],
}

impl Address {
    pub(super) fn new(path: &SemanticPath, mesh: &Mesh, anchor: Anchor) -> Self {
        let face = anchor.face as usize;
        let polygon = mesh.triangle_polygons()[face];
        let ids = mesh.point_keys();
        Self {
            path: path.clone(),
            anchor,
            level: None,
            face_id: mesh.face_keys()[polygon as usize],
            point_ids: mesh.indices[face].map(|v| ids[v as usize]),
        }
    }

    pub(super) fn validate(&self) -> Result<(), Error> {
        let weights = self.anchor.barycentric;
        if weights.iter().any(|&w| !(0.0..=1.).contains(&w)) || (weights.iter().sum::<f32>() - 1.).abs() > f32::EPSILON
        {
            return Err(input("sample barycentric weights must be nonnegative and sum to one"));
        }
        Ok(())
    }
}

pub(super) fn run_address(args: &Args<'_>) -> Result<Out, Error> {
    let path = args.str("path")?;
    let part = crate::part(args.character("character")?, path)?;
    let level = args.json_opt("level")?;
    let view = level.map(|n| crate::core::subdivision::evaluate(part, n)).transpose()?;
    let part = view.as_ref().map_or(part, |(mesh, _, _)| mesh);
    let anchor: Anchor = args.json("anchor")?;
    if anchor.face as usize >= part.indices.len() {
        return Err(input(format!("no triangle {} on {path}", anchor.face)));
    }
    let mut address = Address::new(&crate::parse(path)?, part, anchor);
    address.level = level;
    address.validate()?;
    Ok(Out::json(&serde_json::json!(address)))
}
