//! Material coordinates stay panel-local even when several corners share a solver point.
use super::{Assembly, Draft, Vec2, Vec3, edge_key};
use kata_kernel::hinge;
use kata_physics::TriRest;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub struct Moduli {
    pub stretch_n_m: [f32; 2],
    pub bend_nm: [f32; 2],
}

#[derive(Clone, Debug, Serialize)]
pub struct ClothSegment {
    pub a: u64,
    pub b: u64,
    pub rest_m: f64,
    pub stiffness_n_m: f64,
    pub tension_only: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ClothHinge {
    pub verts: [u64; 4],
    pub rest_angle: f64,
    pub edge_over_height: f64,
    pub stiffness: f64,
}

#[derive(Default, Serialize)]
pub struct Sheet {
    pub tri_rest: Vec<TriRest>,
    pub segments: Vec<ClothSegment>,
    pub hinges: Vec<ClothHinge>,
}

// Orient the first material edge along +X. The membrane law is invariant under in-plane rotation.
fn triangle([base, left, right]: [f64; 3]) -> Option<TriRest> {
    let offset = base.mul_add(base, left.mul_add(left, -right * right)) / (2. * base);
    let height = offset.mul_add(-offset, left * left).sqrt();
    let area = base * height * 0.5;
    (area.is_finite() && area > 0.).then(|| TriRest {
        dm_inv: [1. / base, -offset / (base * height), 0., 1. / height],
        area,
    })
}

impl super::Cut {
    fn stiffness(&self, edge: Vec2, [warp, weft]: [f32; 2]) -> f32 {
        let axis = Vec2::from_angle(self.grain.to_radians()).perp();
        (warp - weft).mul_add(axis.dot(edge.normalize_or_zero()).powi(2), weft)
    }
}

impl Assembly {
    fn presses(&self, draft: &Draft) -> BTreeMap<(usize, usize), (f32, f32)> {
        let mut result = BTreeMap::new();
        let mut press = |line: &[usize], k: f32, memory: f32, release: Option<[f32; 2]>| {
            let mut distance = 0.;
            for pair in line.windows(2) {
                let (i, j) = (pair[0], pair[1]);
                let length = self.rest[i].distance(self.rest[j]);
                let fade = release.map_or(0., |[lo, hi]| {
                    ((length.mul_add(0.5, distance) - lo) / (hi - lo)).clamp(0., 1.)
                });
                result.insert(edge_key(i, j), (k, memory * (1. - fade)));
                distance += length;
            }
        };
        for (id, folds) in &self.construction {
            let pleat = draft.panels[id].pleat.as_ref().expect("formed pleat");
            for line in &folds.creases {
                press(line, pleat.press, pleat.memory, pleat.release);
            }
        }
        for hem in &self.hems {
            press(&hem.line, hem.press, 1., None);
        }
        result
    }

    pub(super) fn cloth(&self, draft: &Draft, points: &[u64], moduli: &Moduli) -> Result<Sheet, String> {
        let gathered = self.gathered(draft);
        let presses = self.presses(draft);
        let mut sheet = Sheet::default();
        let mut springs = BTreeMap::new();
        for (id, range) in &self.faces {
            let cut = &draft.panels[id];
            let length =
                |i, j| f64::from(self.rest_length(cut, i, j, gathered.get(&edge_key(i, j)).copied().unwrap_or(1.)));
            let chart = &self.layout[id];
            for face in range.clone() {
                let [a, b, c] = self.strip.indices[face].map(|v| v as usize);
                let lengths = [length(a, b), length(a, c), length(b, c)];
                let metric = triangle(lengths).ok_or_else(|| format!("panel {id}: invalid rest triangle {face}"))?;
                let area = metric.area;
                sheet.tri_rest.push(metric);
                // Include both cell diagonals so a bias cut has two distinct yarn families.
                let diagonal = (chart.rows > 1).then(|| {
                    let cell = range.start + ((face - range.start) / 2) * 2;
                    (
                        self.strip.indices[cell][0] as usize,
                        self.strip.indices[cell + 1][2] as usize,
                    )
                });
                let edges = [(a, b), (b, c), (c, a)].into_iter().chain(diagonal);
                let alignment = |(i, j): (usize, usize)| cut.stiffness(self.rest[i] - self.rest[j], [1., 0.]);
                let order =
                    |&first: &(usize, usize), &second: &(usize, usize)| alignment(first).total_cmp(&alignment(second));
                let warp = edges.clone().max_by(order).expect("triangle edges");
                let weft = edges.min_by(order).expect("triangle edges");
                for ((i, j), modulus) in [warp, weft].into_iter().zip(moduli.stretch_n_m) {
                    if points[i] == points[j] || modulus <= 0. {
                        continue;
                    }
                    let span = length(i, j);
                    let factor = area / (span * span);
                    let spring = springs.entry(edge_key(i, j)).or_insert(ClothSegment {
                        a: points[i],
                        b: points[j],
                        rest_m: span,
                        stiffness_n_m: 0.,
                        tension_only: false,
                    });
                    spring.stiffness_n_m = factor.mul_add(f64::from(modulus), spring.stiffness_n_m);
                }
            }
            let faces = range.clone().map(|f| (f, self.strip.indices[f].map(|i| i as usize)));
            for pair in hinge::pairs(faces) {
                let [i, j, _, _] = pair.points;
                let l = length(i, j);
                let area: f64 = pair.faces.map(|f| sheet.tri_rest[f].area).iter().sum();
                let (press, memory) = presses.get(&edge_key(i, j)).copied().unwrap_or_default();
                let edge = (self.rest[i] - self.rest[j]).perp();
                let k = cut.stiffness(edge, moduli.bend_nm);
                let angle = if memory == 0. {
                    0.
                } else {
                    let xyz = pair.points.map(|v| Vec3::from(self.strip.positions[v]));
                    hinge::measure(xyz).ok_or("degenerate crease")?.0 * memory
                };
                sheet.hinges.push(ClothHinge {
                    verts: pair.points.map(|v| points[v]),
                    rest_angle: f64::from(angle),
                    edge_over_height: l * l / area,
                    stiffness: (k + press).into(),
                });
            }
        }
        sheet.segments.extend(springs.into_values());
        for (id, tracks) in &self.tracks {
            let machine = draft.interfaces[id].machine.as_ref().expect("compiled machine");
            for span in tracks.iter().flat_map(|t| &t.stitches) {
                let [a, b] = span.ends.map(|i| points[i]);
                let mut cord = |rest: f32, k: f32| {
                    if a != b && k > 0. {
                        sheet.segments.push(ClothSegment {
                            a,
                            b,
                            rest_m: f64::from(rest),
                            stiffness_n_m: f64::from(k) / f64::from(rest),
                            tension_only: true,
                        });
                    }
                };
                cord(span.fed_m, machine.tension);
                if let Some(e) = &machine.elastic {
                    cord(span.fed_m * e.ratio, e.stiffness);
                }
            }
        }
        Ok(sheet)
    }
}
impl Assembly {
    // Interpolate squared lengths in the two metrics. Keep density, UV,
    // sewing ease and reported strain in the original material space.
    pub(super) fn rest_length(&self, cut: &super::Cut, i: usize, j: usize, gather: f32) -> f32 {
        let flat = self.rest[i].distance_squared(self.rest[j]) / gather.powi(2);
        let [top, bottom] = cut.shape_rest;
        let t = self.strip.uvs[i][1].midpoint(self.strip.uvs[j][1]);
        let alpha = (bottom - top).mul_add(t, top);
        let placed = Vec3::from(self.strip.positions[i]).distance_squared(self.strip.positions[j].into());
        placed.mul_add(alpha, flat * (1. - alpha)).sqrt()
    }

    pub(super) fn gathered(&self, draft: &Draft) -> BTreeMap<(usize, usize), f32> {
        let mut gathered = BTreeMap::new();
        for (id, edges) in &self.edges {
            let factor = draft.interfaces[id].gather;
            if (factor - 1.0).abs() > f32::EPSILON {
                for &[i, j] in edges {
                    gathered.insert(edge_key(i, j), factor);
                }
            }
        }
        gathered
    }
}

#[cfg(test)]
mod tests {
    use super::Moduli;
    use crate::drape::Draft;

    #[test]
    fn machine_stitch_and_elastic_cords_scale_stiffness_by_rest_length() {
        let draft: Draft = serde_json::from_value(serde_json::json!({
            "panels": {
                "a": {
                    "rest": [1.0, 1.0],
                    "resolution": [2, 5],
                    "rows": [
                        [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
                    ]
                }
            },
            "interfaces": {
                "top": {
                    "edges": [{"panel": "a", "edge": "top"}],
                    "machine": {
                        "pitch": 0.25,
                        "tension": 50.0,
                        "elastic": {"ratio": 0.8, "stiffness": 12.0}
                    }
                }
            }
        }))
        .expect("valid draft");
        let assembly = draft.compile(false).expect("compiled");
        let points: Vec<u64> = (0..u64::try_from(assembly.rest.len()).expect("small")).collect();
        let moduli = Moduli {
            stretch_n_m: [0.0, 0.0],
            bend_nm: [0.0, 0.0],
        };
        let sheet = assembly.cloth(&draft, &points, &moduli).expect("cloth");
        assert_eq!(sheet.segments.len(), 8);
        let mut stitch_count = 0;
        let mut elastic_count = 0;
        for seg in &sheet.segments {
            assert!(seg.tension_only);
            let axial_ea = seg.stiffness_n_m * seg.rest_m;
            if (seg.rest_m - 0.25).abs() < 1e-6 {
                assert!((axial_ea - 50.0).abs() < 1e-5, "stitch EA was {axial_ea}");
                assert!((seg.stiffness_n_m - 200.0).abs() < 1e-5);
                stitch_count += 1;
            } else {
                assert!((seg.rest_m - 0.20).abs() < 1e-6);
                assert!((axial_ea - 12.0).abs() < 1e-5, "elastic EA was {axial_ea}");
                assert!((seg.stiffness_n_m - 60.0).abs() < 1e-5);
                elastic_count += 1;
            }
        }
        assert_eq!((stitch_count, elastic_count), (4, 4));
    }
}
