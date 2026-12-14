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
        param("anchor", "{face, barycentric} or a bound material station {curve: step name, mark} or {curve, t}. Use {uv: [u,v], lining: bool} on a curve-built patch. With a curve, give level to interpolate along the evaluated chain after any density change.").of(Ty::Object("SurfaceAnchor")),
        param("level","Resolve this triangle on the cage evaluated at this subdivision level.").of(Ty::Int).keyword().optional().unit("subdivisions"),
    ],
    &[],
)
.returns(Ty::Object("SurfaceAddress"))
.errors(&["invalid_input", "unknown_part", "unknown_name"])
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
    let raw: serde_json::Value = args.json("anchor")?;
    let anchor = if raw.get("uv").is_some() {
        let location: Material = crate::typed("patch anchor", &raw)?;
        let (columns, rows) = crate::core::patch::axes(part)?;
        kata_lib::subd::patch::anchor(
            part,
            view.as_ref().map(|(_, basis, _)| basis),
            &columns,
            &rows,
            location.uv,
            location.lining,
        )
        .map_err(input)?
    } else if raw.get("curve").is_some() {
        let location: Location = crate::typed("curve anchor", &raw)?;
        let (mesh, basis, _) = view
            .as_ref()
            .ok_or_else(|| input("curve address needs a subdivision level"))?;
        let index = crate::recipe::replay::find(part, path, &location.curve)?;
        let binding = crate::core::structure::Binding::read(&part.recipe[index])?;
        let t = match (location.t, location.mark) {
            (Some(t), None) => t,
            (None, Some(mark)) => binding.mark(&mark)?,
            _ => return Err(input("give either mark or t for a curve address")),
        };
        let (edge, fraction) = binding.guide()?.bracket(part, basis.level, t).map_err(input)?;
        basis.edge_anchor(mesh, edge, fraction).map_err(input)?
    } else {
        crate::typed("anchor", &raw)?
    };
    let part = view.as_ref().map_or(part, |(mesh, _, _)| mesh);
    if anchor.face as usize >= part.indices.len() {
        return Err(input(format!("no triangle {} on {path}", anchor.face)));
    }
    let mut address = Address::new(&crate::parse(path)?, part, anchor);
    address.level = level;
    address.validate()?;
    let mut result = serde_json::json!(address);
    if raw.get("curve").is_some() || raw.get("uv").is_some() {
        result["station"] = raw;
    }
    Ok(Out::json(&result))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Location {
    curve: String,
    t: Option<f64>,
    mark: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Material {
    uv: [f64; 2],
    #[serde(default)]
    lining: bool,
}
