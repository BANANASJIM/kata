use super::{Assembly, Draft, Id, Mesh, Named, Vec3, station};
use crate::fit::{self, Collider};
use kata_model::Anchor;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

impl Draft {
    pub fn pattern(pattern: serde_json::Map<String, Value>) -> Result<Self, String> {
        for name in pattern.keys() {
            if !matches!(name.as_str(), "panels" | "interfaces" | "seams" | "pins") {
                return Err(format!("unknown pattern field {name}"));
            }
        }
        let draft: Self = serde_json::from_value(Value::Object(pattern)).map_err(|e| e.to_string())?;
        if draft
            .panels
            .values()
            .any(|cut| cut.fabric.is_some() || cut.guide.is_some() || cut.bend_scale.is_some())
        {
            return Err("give fabric and guide separately when preparing the membrane".into());
        }
        Ok(draft)
    }

    fn surface(&self, a: &Assembly) -> Result<Mesh, String> {
        let mut xyz: Vec<_> = a.strip.positions.iter().copied().map(Vec3::from).collect();
        a.weld(&mut xyz);
        let mut mesh = self.sheet(a, &xyz)?;
        let ids: Vec<_> = self.samples(a).collect();
        station::identify(&mut mesh, a.leader.iter().map(|&i| ids[i]));
        Ok(mesh)
    }

    pub fn assemble_geometry(&self, weld: bool) -> Result<(Mesh, Value), String> {
        let a = self.compile(false, weld)?;
        let mesh = self.surface(&a)?;
        let ids = mesh.point_keys();
        let pinned: BTreeSet<_> = ids
            .iter()
            .zip(&a.pinned)
            .filter_map(|(&id, &pin)| pin.then_some(id))
            .collect();
        let panels: Named<_> = a
            .layout
            .iter()
            .map(|(id, c)| (id.clone(), &ids[c.start..c.start + c.rows * c.columns]))
            .collect();
        let mut edges = BTreeSet::new();
        let mut seams = Named::new();
        for (name, [left, right]) in &self.seams {
            for side in [left, right] {
                for edge in &a.edges[side] {
                    let mut pair = edge.map(|i| ids[i]);
                    pair.sort_unstable();
                    edges.insert(pair);
                }
            }
            let mut pairs: Vec<_> = a.pairs(left, right).map(|(i, j)| [ids[i], ids[j]]).collect();
            pairs.dedup();
            seams.insert(name.clone(), pairs);
        }
        let rest: Vec<_> = a.rest.iter().map(|v| v.extend(0.).to_array()).collect();
        let report = json!({
            "charts": a.layout,
            "construction": a.construction,
            "threads": a.tracks,
            "pinned_ids": pinned,
            "seams": seams,
            "panel_point_ids": panels,
            "rest": rest,
            "edges": edges
        });
        Ok((mesh, report))
    }

    pub fn prepare(&self, ids: &[u64], triangles: &[[u32; 3]], moduli: &super::Moduli) -> Result<super::Sheet, String> {
        if moduli
            .stretch_n_m
            .iter()
            .chain(&moduli.bend_nm)
            .any(|&k| !k.is_finite() || k < 0.)
        {
            return Err("stretch_n_m and bend_nm must be finite and nonnegative".into());
        }
        let lookup: BTreeMap<_, _> = ids.iter().copied().zip(0_u32..).collect();
        let a = self.compile(false, true)?;
        let samples: Vec<_> = self.samples(&a).collect();
        let welded = samples.len() != ids.len();
        let points: Vec<_> = a
            .leader
            .iter()
            .enumerate()
            .map(|(i, &j)| {
                lookup
                    .get(&samples[if welded { j } else { i }])
                    .copied()
                    .ok_or("missing panel station")
            })
            .collect::<Result<_, _>>()?;
        if !a
            .strip
            .indices
            .iter()
            .map(|f| f.map(|i| points[i as usize]))
            .eq(triangles.iter().copied())
        {
            return Err("panel topology changed after assembly".into());
        }
        a.cloth(self, &points, super::cloth::ClothInput::Material(moduli))
    }

    // Restore panel-local rows after packing has merged welded stations and split UV islands.
    fn stations(&self, mesh: &Mesh) -> Result<(Assembly, Mesh), String> {
        let points: BTreeMap<_, _> = mesh
            .point_keys()
            .iter()
            .copied()
            .zip(mesh.positions.iter().copied())
            .collect();
        let mut a = self.compile(false, true)?;
        if self.samples(&a).all(|id| points.contains_key(&id)) {
            a.leader = (0..a.rest.len()).collect();
        }
        let mut sheet = self.surface(&a)?;
        sheet.positions = sheet
            .point_keys()
            .iter()
            .map(|id| points.get(id).copied().ok_or_else(|| format!("missing station {id}")))
            .collect::<Result<_, _>>()?;
        Ok((a, sheet))
    }
}

#[derive(Serialize)]
struct Inspection {
    #[serde(flatten)]
    review: fit::Review,
    #[serde(flatten)]
    pattern: Option<super::Measures>,
}

pub fn measure(
    mesh: &Mesh,
    rest: &Mesh,
    draft: Option<&Draft>,
    colliders: &[Collider],
) -> Result<impl Serialize + use<>, String> {
    if rest.positions.len() != mesh.positions.len() || rest.indices != mesh.indices {
        return Err("rest and garment must share topology".into());
    }
    let pattern = if let Some(d) = draft {
        let (a, sheet) = d.stations(mesh)?;
        Some(a.labels(d, &sheet)?.measures(false))
    } else {
        None
    };
    Ok(Inspection {
        review: fit::review(rest, mesh, colliders)?,
        pattern,
    })
}

pub fn seam_anchors(mesh: &Mesh, draft: &Draft, seam: &Id, at: &[f32]) -> Result<Vec<Anchor>, String> {
    let (a, sheet) = draft.stations(mesh)?;
    if !mesh.indices.starts_with(&sheet.indices)
        && mesh.face_keys().get(..sheet.indices.len()) != Some(sheet.face_keys().as_ref())
    {
        return Err("seam anchors need the assembled face order".into());
    }
    a.anchors(draft, &sheet, seam, at)
}
