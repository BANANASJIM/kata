//! Separate pattern take-up and placed rest shape from remaining stretch.
//! Measure along triangle edges, including any edge on a gathering line.
use super::{Assembly, Draft, Edge, Id, Mesh, Vec3};
use kata_lib::topology::edge_key;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub(super) struct EdgeStrain {
    ends: Edge,
    panel_uv: [[f32; 2]; 2],
    cut_m: f32,
    gathered_m: f32,
    rest_m: f32,
    actual_m: f32,
    elastic: f32,
}

#[derive(Serialize)]
pub(super) struct Thread {
    fed_m: f32,
    actual_m: f32,
    peak_n: f32,
    worst: Edge,
}

#[derive(Serialize)]
pub(super) struct Stack {
    samples: usize,
    below_thickness: usize,
    reversed: usize,
    min_gap_m: f32,
    worst: Edge,
}

pub(super) struct Metrics<'a> {
    a: &'a Assembly,
    draft: &'a Draft,
    mesh: &'a Mesh,
    gathered: BTreeMap<(usize, usize), f32>,
}

impl<'a> Metrics<'a> {
    pub(super) fn new(a: &'a Assembly, draft: &'a Draft, mesh: &'a Mesh) -> Self {
        Self {
            a,
            draft,
            mesh,
            gathered: a.gathered(draft),
        }
    }

    fn distance(&self, [i, j]: Edge) -> f32 {
        Vec3::from(self.mesh.positions[i]).distance(self.mesh.positions[j].into())
    }

    pub(super) fn edges(&self, id: &Id) -> (Option<EdgeStrain>, [f64; 2]) {
        let a = self.a;
        let cut = &self.draft.panels[id];
        let mut seen = std::collections::HashSet::new();
        let mut strains = Vec::new();
        let worst = self.mesh.regions[id.as_str()]
            .iter()
            .flat_map(|&k| {
                let [i, j, l] = self.mesh.indices[k as usize].map(|v| v as usize);
                [[i, j], [j, l], [l, i]]
            })
            .filter_map(|ends @ [i, j]| {
                let gather = self.gathered.get(&edge_key(i, j)).copied().unwrap_or(1.);
                let cut_m = a.rest[i].distance(a.rest[j]);
                let rest_m = a.rest_length(cut, i, j, gather);
                let actual_m = self.distance(ends);
                (rest_m > 0.).then(|| EdgeStrain {
                    ends,
                    panel_uv: ends.map(|v| a.strip.uvs[v]),
                    cut_m,
                    gathered_m: cut_m / gather,
                    rest_m,
                    actual_m,
                    elastic: actual_m / rest_m - 1.,
                })
            })
            .inspect(|edge| {
                let [a, b] = edge.ends;
                if seen.insert(edge_key(a, b)) {
                    strains.push(f64::from(edge.elastic));
                }
            })
            .max_by(|a, b| a.elastic.abs().total_cmp(&b.elastic.abs()));
        (
            worst,
            [5., 95.].map(|p| kata_model::interpolated_percentile(&strains, p)),
        )
    }

    pub(super) fn stack(&self, id: &Id, thickness: f32) -> Option<Stack> {
        let samples = &self.a.construction.get(id)?.returns;
        let mut report = Stack {
            samples: samples.len(),
            below_thickness: 0,
            reversed: 0,
            min_gap_m: f32::INFINITY,
            worst: [0; 2],
        };
        for &ids in samples {
            let gap = |points: &[[f32; 3]]| {
                let [a, b, c, d] = ids.map(|i| Vec3::from(points[i]));
                (d - a).cross(c - a).normalize_or_zero().dot(b - a)
            };
            let distance = gap(&self.mesh.positions) * gap(&self.a.strip.positions).signum();
            report.below_thickness += usize::from(distance < thickness);
            report.reversed += usize::from(distance < 0.);
            if distance < report.min_gap_m {
                report.min_gap_m = distance;
                report.worst = [ids[0], ids[1]];
            }
        }
        (!samples.is_empty()).then_some(report)
    }

    pub(super) fn threads(&self, id: &Id) -> Vec<Thread> {
        let Some(machine) = &self.draft.interfaces[id].machine else {
            return vec![];
        };
        self.a.tracks[id]
            .iter()
            .map(|track| {
                let mut report = Thread {
                    fed_m: 0.,
                    actual_m: 0.,
                    peak_n: 0.,
                    worst: track.stitches[0].ends,
                };
                for s in &track.stitches {
                    let chord = self.distance(s.ends);
                    let extension = |ratio: f32| (chord / (s.fed_m * ratio) - 1.).max(0.);
                    let band = machine
                        .elastic
                        .as_ref()
                        .map_or(0., |e| e.stiffness * extension(e.ratio));
                    let force = machine.tension.mul_add(extension(1.), band);
                    if force > report.peak_n {
                        report.peak_n = force;
                        report.worst = s.ends;
                    }
                    report.fed_m += s.fed_m;
                    report.actual_m += chord;
                }
                report
            })
            .collect()
    }
}
