//! Report actual exterior geometry against flat cloth, independent of pose.
use super::{Assembly, Collider, Draft, Id, Mesh, Named, Vec3};
use crate::fit;
use kata_lib::section::{Plane, section};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outline {
    pub height: f32,
    pub axis: [f32; 3],
    pub extent: [f32; 2],
    pub panel: Option<String>,
}

#[derive(Serialize)]
struct Site {
    face: usize,
    panel: String,
    seams: Vec<Id>,
    panel_uv: [[f32; 2]; 3],
    xy_m: [[f32; 2]; 3],
    interface_arc_m: Named<f32>,
    folds: Vec<Id>,
}

#[derive(Serialize)]
struct PanelReport {
    area_m2: f32,
    fabric: super::fabric::Fabric,
    mass_kg: f32,
    placement: fit::Strain,
    strain: fit::Strain,
    worst: Option<Site>,
    worst_edge: Option<super::metric::EdgeStrain>,
    stack: Option<super::metric::Stack>,
}

#[derive(Serialize)]
struct Length {
    gather: f32,
    material_m: f32,
    projected_m: f32,
    actual_m: f32,
    stitch_strain: Option<f32>,
    allowance_m: f32,
    threads: Vec<super::metric::Thread>,
}

#[derive(Serialize)]
struct Seam {
    intervals: usize,
    ease_m: f32,
    mismatch_m: f32,
    gap_m: f32,
}

#[derive(Serialize)]
struct FoldReport {
    panel: Id,
    samples: usize,
    max_move_m: f32,
}

#[derive(Serialize)]
pub struct Measures {
    panels: Named<PanelReport>,
    interfaces: Named<Length>,
    seams: Named<Seam>,
    folds: Named<FoldReport>,
}

#[derive(Serialize)]
struct Extent {
    actual_m: f32,
    error_m: f32,
    site: Site,
}

#[derive(Serialize)]
struct Crossing {
    other: Option<Id>,
    count: usize,
    first: Site,
    second: Option<Site>,
}

#[derive(Serialize)]
pub struct Review {
    #[serde(flatten)]
    measures: Measures,
    outline: Vec<[Option<Extent>; 2]>,
    crossings: Vec<Crossing>,
    surface: fit::Review,
}

struct Labels<'a> {
    mesh: &'a Mesh,
    assembly: &'a Assembly,
    draft: &'a Draft,
    names: Vec<&'a str>,
    seams: Vec<Vec<Id>>,
    arcs: Vec<Vec<(Id, f32)>>,
}

impl Labels<'_> {
    fn site(&self, face: usize) -> Site {
        let panel = self.names[face].to_string();
        let mut seams = Vec::new();
        let ids = self.mesh.indices[face].map(|i| i as usize % self.assembly.rest.len());
        for i in ids {
            for id in &self.seams[i] {
                if !seams.contains(id) {
                    seams.push(id.clone());
                }
            }
        }
        let folds = self
            .draft
            .folds
            .iter()
            .filter(|(_, f)| {
                f.panel.as_str() == panel && ids.iter().any(|&i| f.profile(self.assembly.strip.uvs[i].into()).0 > 0.)
            })
            .map(|(id, _)| id.clone())
            .collect();
        Site {
            face,
            panel,
            seams,
            panel_uv: ids.map(|i| self.assembly.strip.uvs[i]),
            xy_m: ids.map(|i| self.assembly.rest[i].to_array()),
            interface_arc_m: ids.iter().flat_map(|&i| self.arcs[i].iter().cloned()).collect(),
            folds,
        }
    }

    fn outline(&self, goal: &Outline) -> Result<[Option<Extent>; 2], String> {
        let axis = Vec3::from(goal.axis)
            .reject_from_normalized(Vec3::Y)
            .try_normalize()
            .ok_or("give a horizontal outline axis")?;
        let cut = section(
            self.mesh,
            &Plane {
                origin: [0., goal.height, 0.],
                normal: Vec3::Y.to_array(),
                region: goal.panel.clone(),
                rays: vec![],
            },
        )?;
        let hits = cut
            .segments
            .iter()
            .flat_map(|s| s.points.map(|p| (Vec3::from(p).dot(axis), s.face)));
        let lo = hits.clone().min_by(|a, b| a.0.total_cmp(&b.0));
        let hi = hits.max_by(|a, b| a.0.total_cmp(&b.0));
        Ok(std::array::from_fn(|i| {
            [lo, hi][i].map(|(actual_m, face)| Extent {
                actual_m,
                error_m: actual_m - goal.extent[i],
                site: self.site(face),
            })
        }))
    }

    fn measures(&self) -> Measures {
        let a = self.assembly;
        let metric = super::metric::Metrics::new(a, self.draft, self.mesh);
        let flat: Vec<_> = a.rest.iter().map(|p| p.extend(0.).to_array()).collect();
        let initial = Mesh {
            positions: a.strip.positions.clone().into(),
            ..self.mesh.clone()
        };
        let mut panels = Named::new();
        for id in a.layout.keys() {
            let faces = || self.mesh.regions[id.as_str()].iter().map(|&i| i as usize);
            let strain = fit::strain(&flat, self.mesh, faces());
            let placement = fit::strain(&flat, &initial, faces());
            let area_m2 = faces()
                .map(|i| {
                    let [p, q, r] = self.mesh.indices[i].map(|j| a.rest[j as usize]);
                    (q - p).perp_dot(r - p).abs() * 0.5
                })
                .sum();
            let fabric = self.draft.panels[id].material(self.draft).expect("validated fabric");
            let worst = strain.face.map(|i| self.site(i));
            panels.insert(
                id.clone(),
                PanelReport {
                    area_m2,
                    fabric,
                    mass_kg: area_m2 * fabric.density,
                    stack: metric.stack(id, fabric.thickness),
                    placement,
                    strain,
                    worst,
                    worst_edge: metric.worst(id),
                },
            );
        }
        let distance = |i: usize, j: usize| Vec3::from(self.mesh.positions[i]).distance(self.mesh.positions[j].into());
        let mut interfaces = Named::new();
        for (id, edges) in &a.edges {
            let side = &self.draft.interfaces[id];
            let material_m = edges.iter().map(|&[i, j]| a.rest[i].distance(a.rest[j])).sum::<f32>();
            let actual_m: f32 = edges.iter().map(|&[i, j]| distance(i, j)).sum();
            interfaces.insert(
                id.clone(),
                Length {
                    gather: side.gather,
                    material_m,
                    projected_m: material_m / side.gather,
                    actual_m,
                    stitch_strain: (material_m > 0.).then(|| (actual_m / material_m).mul_add(side.gather, -1.)),
                    allowance_m: side.allowance,
                    threads: metric.threads(id),
                },
            );
        }
        let mut seams = Named::new();
        for (name, [left, right]) in &self.draft.seams {
            let (p, q) = (&interfaces[left], &interfaces[right]);
            let gap_m = a.pairs(left, right).map(|(i, j)| distance(i, j)).fold(0., f32::max);
            seams.insert(
                name.clone(),
                Seam {
                    intervals: a.edges[left].len(),
                    ease_m: p.material_m - q.material_m,
                    mismatch_m: p.projected_m - q.projected_m,
                    gap_m,
                },
            );
        }
        Measures {
            panels,
            interfaces,
            seams,
            folds: self.folds(),
        }
    }

    fn folds(&self) -> Named<FoldReport> {
        let a = self.assembly;
        let mut folds = Named::new();
        for (id, f) in &self.draft.folds {
            let c = &a.layout[&f.panel];
            let mut report = FoldReport {
                panel: f.panel.clone(),
                samples: 0,
                max_move_m: 0.,
            };
            for i in c.start..c.start + c.rows * c.columns {
                if f.profile(a.strip.uvs[i].into()).0 > 0. {
                    report.samples += 1;
                    let delta = Vec3::from(self.mesh.positions[i]).distance(a.strip.positions[i].into());
                    report.max_move_m = report.max_move_m.max(delta);
                }
            }
            folds.insert(id.clone(), report);
        }
        folds
    }
}

impl Assembly {
    fn labels<'a>(&'a self, draft: &'a Draft, mesh: &'a Mesh) -> Result<Labels<'a>, String> {
        let n = self.rest.len();
        let mut names = vec![""; mesh.indices.len()];
        if n == 0 || mesh.positions.len() < n {
            return Err("re-drape the changed panel layout".into());
        }
        for id in self.layout.keys() {
            let faces = mesh
                .regions
                .get(id.as_str())
                .ok_or_else(|| format!("missing region {id}, re-drape"))?;
            for &i in faces.iter() {
                if mesh.indices[i as usize].iter().any(|&v| v as usize >= n) {
                    return Err(format!("{id}: changed topology, re-drape"));
                }
                names[i as usize] = id.as_str();
            }
        }
        // Lining mirrors exterior face order, rims carry a boundary vertex.
        for (i, name) in names.iter_mut().enumerate() {
            if name.is_empty() {
                let v = mesh.indices[i][0] as usize % n;
                if let Some((id, _)) = self.layout.iter().rev().find(|(_, c)| v >= c.start) {
                    *name = id.as_str();
                }
            }
        }
        let mut seams = vec![Vec::new(); n];
        for (name, sides) in &draft.seams {
            for side in sides {
                for &v in self.edges[side].as_flattened() {
                    seams[v].push(name.clone());
                }
            }
        }
        let mut arcs = vec![vec![]; n];
        for (id, edges) in &self.edges {
            let lengths = super::arc(&self.rest, edges);
            for (k, &[i, j]) in edges.iter().enumerate() {
                arcs[i].push((id.clone(), lengths[k]));
                arcs[j].push((id.clone(), lengths[k + 1]));
            }
        }
        Ok(Labels {
            arcs,
            mesh,
            assembly: self,
            draft,
            names,
            seams,
        })
    }

    pub fn measures(&self, draft: &Draft, mesh: &Mesh) -> Result<Measures, String> {
        Ok(self.labels(draft, mesh)?.measures())
    }

    pub fn review(
        &self,
        draft: &Draft,
        rest: &Mesh,
        mesh: &Mesh,
        colliders: &[Collider],
        outline: &[Outline],
    ) -> Result<Review, String> {
        self.guides(draft)?;
        let labels = self.labels(draft, mesh)?;
        let mut crossings = Vec::new();
        let surface = fit::review_with(rest, mesh, colliders, |other, hits| {
            let mut by_panel = std::collections::BTreeMap::new();
            for &[i, j] in hits {
                let key = (
                    labels.names[i as usize],
                    other.is_none().then(|| labels.names[j as usize]),
                );
                let index = by_panel.entry(key).or_insert_with(|| {
                    crossings.push(Crossing {
                        other: other.cloned(),
                        count: 0,
                        first: labels.site(i as usize),
                        second: other.is_none().then(|| labels.site(j as usize)),
                    });
                    crossings.len() - 1
                });
                crossings[*index].count += 1;
            }
        })?;
        let outline = outline
            .iter()
            .map(|goal| labels.outline(goal))
            .collect::<Result<_, _>>()?;
        Ok(Review {
            measures: labels.measures(),
            outline,
            crossings,
            surface,
        })
    }
}
