use super::{Assembly, Draft, Id, Mesh, Named, Vec3, station};
use crate::fit::{self, Collider};
use kata_lib::intersect::{self_intersecting_faces, surface};
use kata_model::Anchor;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

impl Draft {
    fn surface(&self, a: &Assembly) -> Result<Mesh, String> {
        let mut xyz: Vec<_> = a.strip.positions.iter().copied().map(Vec3::from).collect();
        a.weld(&mut xyz);
        let mut mesh = self.sheet(a, &xyz)?;
        let ids: Vec<_> = a.samples().collect();
        station::identify(&mut mesh, a.leader.iter().map(|&i| ids[i]));
        Ok(mesh)
    }

    pub fn assemble_geometry(&self, weld: bool) -> Result<(Mesh, Value), String> {
        let a = self.compile(weld)?;
        let mut mesh = self.surface(&a)?;
        let mut rest: Vec<_> = a.rest.iter().map(|v| v.extend(0.).to_array()).collect();
        self.crease_normals(&a, &mut mesh, &mut rest)?;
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
        let target = surface(&mesh.positions, &mesh.indices).ok_or("need a panel with triangles")?;
        let crossings = self_intersecting_faces(&target, 0.).crossing;
        let mut warnings = Vec::new();
        if let Some(&[i, j]) = crossings.first() {
            let faces = mesh.face_keys();
            warnings.push(format!(
                "assembled panels have {} self-crossings (first faces {} and {}), inspect the placement and seams",
                crossings.len(),
                faces[i as usize],
                faces[j as usize]
            ));
        }
        let report = json!({
            "rest": rest,
            "warnings": warnings,
            "charts": a.layout,
            "construction": a.construction,
            "threads": a.tracks,
            "pinned_ids": pinned,
            "seams": seams,
            "panel_point_ids": panels,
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
        let a = self.compile(true)?;
        let samples: Vec<_> = a.samples().collect();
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
        let point_ids: Vec<u64> = points.iter().map(|&r| ids[r as usize]).collect();
        a.cloth(self, &point_ids, moduli)
    }

    // Restore panel-local rows after packing has merged welded stations and split UV islands.
    fn stations(&self, mesh: &Mesh) -> Result<(Assembly, Mesh), String> {
        let points: BTreeMap<_, _> = mesh
            .point_keys()
            .iter()
            .copied()
            .zip(mesh.positions.iter().copied())
            .collect();
        let mut a = self.compile(true)?;
        if a.samples().all(|id| points.contains_key(&id)) {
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
    review: fit::ReviewReport,
    face_strain: Vec<Option<f64>>,
    #[serde(flatten)]
    pattern: Option<super::Measures>,
}

// Follow the measured triangles back to panel-local stations. Cuts may
// share points at sewn edges, and lining and rim inherit panel regions.
fn panel_faces(a: &Assembly, sheet: &mut Mesh, mesh: &Mesh) -> Result<Vec<usize>, String> {
    let point_ids = mesh.point_keys();
    let stations = sheet.point_keys();
    let faces = mesh.face_keys();
    let polygons = mesh.triangle_polygons();
    let mut source = Vec::new();
    let mut indices = Vec::new();
    for (id, chart) in &a.layout {
        let rows: BTreeMap<_, _> = (0_u32..)
            .zip(stations.iter())
            .skip(chart.start)
            .take(chart.rows * chart.columns)
            .map(|(i, &key)| (key, i))
            .collect();
        let region = mesh
            .regions
            .get(id.as_str())
            .ok_or_else(|| format!("missing panel {id}"))?;
        let start = indices.len();
        for &tri in region.iter() {
            let corners = mesh.indices[tri as usize].map(|i| rows.get(&point_ids[i as usize]).copied());
            if let [Some(i), Some(j), Some(k)] = corners {
                indices.push([i, j, k]);
                source.push(polygons[tri as usize] as usize);
            }
        }
        if indices.len() - start != sheet.regions[id.as_str()].len() {
            return Err(format!("panel {id}: changed topology, re-drape"));
        }
    }
    sheet.indices = indices.into();
    sheet.face_ids = Some(source.iter().map(|&i| faces[i]).collect());
    Ok(source)
}

pub fn measure(
    mesh: &Mesh,
    rest: &Mesh,
    draft: Option<&Draft>,
    colliders: &[Collider],
) -> Result<impl Serialize + use<>, String> {
    let mut review = fit::review_report(rest, mesh, colliders)?;
    let mut face_strain = std::mem::take(&mut review.face_strain);
    let pattern = if let Some(d) = draft {
        let (a, mut sheet) = d.stations(mesh)?;
        let polygons = panel_faces(&a, &mut sheet, mesh)?;
        face_strain.fill(None);
        Some(a.labels(d, &sheet).measures(&mut face_strain, &polygons))
    } else {
        None
    };
    Ok(Inspection {
        review,
        face_strain,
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
