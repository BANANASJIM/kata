//! Material coordinates stay panel-local even when several corners share a solver point.
use super::{Assembly, Draft, Vec3, edge_key, guide::Guide};
use kata_kernel::hinge;
use kata_stark::{Hinge, Segment, TriRest};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub struct Moduli {
    pub stretch_n_m: [f32; 2],
    pub bend_nm: [f32; 2],
}

#[derive(Clone, Copy)]
pub(super) enum ClothInput<'a> {
    Material(&'a Moduli),
    Guided(&'a [Guide]),
}

impl ClothInput<'_> {
    fn turn(self, i: usize, j: usize, edge: super::Vec2) -> f64 {
        if let Self::Guided(guides) = self
            && (edge.x == 0. || edge.y == 0.)
        {
            let turn = guides[i].angle.midpoint(guides[j].angle);
            let axis = edge.normalize_or_zero();
            return f64::from(turn.dot(axis * axis));
        }
        0.
    }
}

#[derive(Default, Serialize)]
pub struct Sheet {
    pub tri_rest: Vec<TriRest>,
    pub segments: Vec<Segment>,
    pub hinges: Vec<Hinge>,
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

    pub(super) fn cloth(&self, draft: &Draft, points: &[u32], input: ClothInput<'_>) -> Result<Sheet, String> {
        let gathered = self.gathered(draft);
        let presses = self.presses(draft);
        let mut sheet = Sheet::default();
        let mut springs = BTreeMap::new();
        for (id, range) in &self.faces {
            let cut = &draft.panels[id];
            let (stretch, bend) = if let ClothInput::Material(m) = input {
                (m.stretch_n_m, m.bend_nm)
            } else {
                let f = cut.material(draft)?;
                ([f.warp, f.weft], f.bend)
            };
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
                for ((i, j), modulus) in [warp, weft].into_iter().zip(stretch) {
                    if points[i] == points[j] || modulus <= 0. {
                        continue;
                    }
                    let span = length(i, j);
                    let width = area / span;
                    let spring = springs.entry(edge_key(i, j)).or_insert(Segment {
                        a: points[i],
                        b: points[j],
                        rest_m: span,
                        stiffness_n_m: 0.,
                        tension_only: false,
                    });
                    spring.stiffness_n_m = width.mul_add(f64::from(modulus), spring.stiffness_n_m);
                }
            }
            let faces = range.clone().map(|f| (f, self.strip.indices[f].map(|i| i as usize)));
            for pair in hinge::pairs(faces) {
                let [i, j, _, _] = pair.points;
                let l = length(i, j);
                let area: f64 = pair.faces.map(|f| sheet.tri_rest[f].area).iter().sum();
                let (press, memory) = presses.get(&edge_key(i, j)).copied().unwrap_or_default();
                let edge = (self.rest[i] - self.rest[j]).perp();
                let k = cut.stiffness(edge, bend);
                let angle = if memory == 0. {
                    0.
                } else {
                    let xyz = pair.points.map(|v| Vec3::from(self.strip.positions[v]));
                    hinge::measure(xyz).ok_or("degenerate crease")?.0 * memory
                };
                sheet.hinges.push(Hinge {
                    verts: pair.points.map(|v| points[v]),
                    rest_angle: f64::from(angle) + input.turn(i, j, edge),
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
                        sheet.segments.push(Segment {
                            a,
                            b,
                            rest_m: rest.into(),
                            stiffness_n_m: k.into(),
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
    use super::*;
    use serde_json::json;

    #[test]
    fn a_fold_touching_a_weld_uses_the_guide_on_its_own_panel() {
        let draft: Draft = serde_json::from_value(json!({
            "panels":{
                "a":{"rest":[1,1],"resolution":[3,2],"rows":[[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]},
                "b":{"rest":[1,1],"resolution":[3,2],"rows":[[[1,1,0],[2,1,0]],[[1,0,0],[2,0,0]]]}
            },
            "interfaces":{
                "a_right":{"edges":[{"panel":"a","edge":"right"}]},
                "b_left":{"edges":[{"panel":"b","edge":"left"}]}
            },
            "seams":{"join":["a_right","b_left"]},
            "folds":{"crease":{"panel":"b","line":[[0,0.5],[1,0.5]],"width":0.1,"angle":45}}
        }))
        .expect("two panels");
        let assembly = draft.assemble().expect("welded panels");
        let points: Vec<_> = assembly
            .leader
            .iter()
            .map(|&v| u32::try_from(v).expect("point"))
            .collect();
        assert_eq!(points[8], points[3]);
        let guides = assembly.guides(&draft).expect("fold");
        let sheet = assembly
            .cloth(&draft, &points, ClothInput::Guided(&guides))
            .expect("cloth");
        let crease: Vec<_> = sheet
            .hinges
            .iter()
            .filter(|h| h.rest_angle.abs() > f64::EPSILON)
            .collect();
        assert_eq!(crease.len(), 1);
        let [a, b, _, _] = crease[0].verts;
        assert_eq!(edge_key(a, b), (3, 9));
        assert!((crease[0].rest_angle - std::f64::consts::FRAC_PI_4).abs() < f64::from(f32::EPSILON));
    }
}
