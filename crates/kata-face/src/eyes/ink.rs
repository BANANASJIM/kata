use std::collections::BTreeMap;

use glam::{DVec2, DVec3};

use super::frame::Eye;
use super::math::{gradient, polyfit};
use super::patch::{Follow, Patch, strip};

#[derive(Clone, Copy, PartialEq)]
enum Edge {
    Upper,
    Lower,
    Fold,
}

/// A thread along one lid with the structure curve basis over the lid's vertices.
struct Ribbon {
    patch: Patch,
    columns: usize,
    t: Vec<f64>,
    basis: Vec<Vec<f64>>,
}

impl Ribbon {
    fn row(&self, row: usize) -> &[DVec3] {
        &self.patch.xyz[row * self.columns..(row + 1) * self.columns]
    }
}

fn combine(basis: &[f64], points: &[DVec3]) -> DVec3 {
    basis.iter().zip(points).map(|(&w, &p)| p * w).sum()
}

impl Eye<'_> {
    /// Where across the lid each station of the thread starts and ends, in opening widths.
    fn offsets(&self, edge: Edge, t: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (d, r) = (self.d, &self.t.ribbon);
        let lower = edge == Edge::Lower;
        t.iter()
            .map(|&t| {
                let taper = (std::f64::consts::PI * t).sin().max(r.taper.floor).powf(r.taper.power);
                let corner = (-(((1. - t) / r.corner).powi(2))).exp();
                let width = if lower { d.lower_liner } else { d.liner };
                let (start, width) = match edge {
                    Edge::Fold => (
                        d.liner * r.start.fold[1].mul_add(t, r.start.fold[0]) + d.fold_gap * taper,
                        d.fold_width,
                    ),
                    Edge::Lower => (-r.start.lower * width * taper, width),
                    Edge::Upper => (-r.start.upper * width * taper, width),
                };
                let end = start + width * taper * (r.span + t);
                match edge {
                    Edge::Lower => {
                        let [low, high, at, sigma] = r.lower.scale;
                        let scale = low + high * (-(((t - at) / sigma).powi(2))).exp();
                        (start * scale, end * scale + d.wing * r.reach * corner.powi(2))
                    }
                    Edge::Upper => (start, end + d.wing * r.reach * corner),
                    Edge::Fold => (start, end),
                }
            })
            .unzip()
    }

    fn ribbon(&self, edge: Edge) -> Ribbon {
        let r = &self.t.ribbon;
        let lower = edge == Edge::Lower;
        let ids = if lower { &self.o.lower } else { &self.o.upper };
        let points: Vec<DVec3> = ids.iter().map(|&v| self.xyz[v]).collect();
        let spans = self.t.mesh.ribbon_samples - 1;
        let samples: Vec<_> = (0..=spans).map(|i| i as f64 / spans as f64).collect();
        let mut basis = self.basis(ids, &samples);
        let mut arc: Vec<DVec3> = basis.iter().map(|row| combine(row, &points)).collect();
        if edge == Edge::Fold {
            let stop = (arc.len() as f64 * r.fold.keep).round_ties_even() as usize;
            let stop = stop.max(r.fold.floor).min(arc.len());
            arc = arc[1..stop].to_vec();
            basis = basis[1..stop].to_vec();
        }
        let t: Vec<_> = (0..arc.len()).map(|i| i as f64 / (arc.len() - 1) as f64).collect();
        let xy: Vec<DVec2> = arc.iter().map(|p| p.truncate()).collect();
        let cross: Vec<DVec2> = gradient(&xy)
            .iter()
            .map(|g| {
                let c = DVec2::new(-g.y, g.x) * if lower { -1. } else { 1. };
                c / c.length().max(1e-9)
            })
            .collect();
        let (start, end) = self.offsets(edge, &t);
        let clearance = if lower { r.clearance.lower } else { r.clearance.upper };
        let mut rows = Vec::new();
        for &[f, lift] in &r.rows {
            for (i, c) in cross.iter().enumerate() {
                let mut delta = *c * (start[i] + f * (end[i] - start[i]));
                if edge == Edge::Fold {
                    delta.x *= r.fold.x;
                }
                rows.push((arc[i].truncate() + delta).extend(arc[i].z + delta.dot(self.slope) + clearance * lift));
            }
        }
        self.drape(&mut rows, clearance);
        if edge == Edge::Upper {
            for (i, p) in rows.iter_mut().enumerate() {
                let col = i % t.len();
                let blend = (t[col] / r.corner).min(1.);
                p.z = (arc[col].z + r.clearance.lower) * (1. - blend) + p.z * blend;
            }
        }
        let columns = t.len();
        if edge == Edge::Fold {
            // One smooth depth profile across the thread; a pointwise projection traces every facet of the brow.
            let peak: Vec<f64> = (0..columns)
                .map(|i| {
                    (0..r.rows.len())
                        .map(|row| rows[row * columns + i].z)
                        .fold(f64::MIN, f64::max)
                })
                .collect();
            let smooth = polyfit(&t, &peak, r.fold.degree.min(columns - 1));
            let lift = peak.iter().zip(&smooth).map(|(p, s)| p - s).fold(f64::MIN, f64::max);
            for (i, p) in rows.iter_mut().enumerate() {
                p.z = smooth[i % columns] + lift;
            }
        }
        let uv =
            r.v.iter()
                .flat_map(|&v| t.iter().map(move |&t| DVec2::new(t, v)))
                .collect();
        let mut patch = Patch {
            xyz: rows,
            triangles: strip(r.rows.len(), columns, false),
            uv,
            follow: Follow::Curve {
                ids: ids.clone(),
                weights: (0..r.rows.len()).flat_map(|_| basis.clone()).collect(),
            },
        };
        if lower {
            patch.flip();
        }
        Ribbon {
            patch,
            columns,
            t,
            basis,
        }
    }

    // Project the outer edge forward but return its backing to the skin.
    // Extruding a constant depth leaves a slit above the iris in oblique views.
    fn sweep(&self, upper: &mut Ribbon) {
        let r = &self.t.ribbon;
        let n = upper.patch.xyz.len();
        upper.patch.thicken(self.d.lid_depth);
        let (front, back) = upper.patch.xyz.split_at_mut(n);
        for (i, (a, b)) in front.iter_mut().zip(back).enumerate() {
            let t = upper.t[i % upper.columns];
            let [f, _] = r.rows[i / upper.columns];
            let rise = f * (t / r.corner).min(1.);
            a.z += rise * r.sweep * self.d.liner * (std::f64::consts::PI * t).sin();
            b.z -= rise * r.clearance.upper;
        }
    }

    /// Anchor each pair of roots to the curved liner so the wing follows closure.
    fn wing(&self, ribbon: &Ribbon, lower: bool) -> Patch {
        let w = &self.t.wing;
        let steps = self.t.mesh.wing_steps;
        let size = if lower { self.d.lower_wing } else { self.d.wing };
        let edge = ribbon.row(self.t.ribbon.rows.len() - 1);
        let Follow::Curve { ids, .. } = &ribbon.patch.follow else {
            unreachable!("a ribbon follows its curve")
        };
        let blades = if lower { &w.lower } else { &w.upper };
        let (mut points, mut weights, mut triangles): (Vec<DVec3>, Vec<Vec<f64>>, Vec<[u32; 3]>) = Default::default();
        for &[at, span, length, height, reach] in blades {
            let j = ribbon.t.partition_point(|&v| v < at + span).min(edge.len() - 1).max(1);
            let i = ribbon.t.partition_point(|&v| v < at - span).min(j - 1);
            let roots = [edge[i], ribbon.row(self.t.ribbon.rows.len() / 2)[j]];
            let root = (roots[0] + roots[1]) / 2.;
            let count = points.len();
            for k in 0..steps {
                let f = k as f64 / (steps - 1) as f64;
                let xy = DVec2::new(length, height * w.curl[1].mul_add(f, w.curl[0])) * (size * f);
                let taper = (1. - f).powf(w.taper);
                let delta = xy.extend(xy.dot(self.slope) + size * reach * f);
                for (index, point) in [i, j].into_iter().zip(roots) {
                    points.push(root + (point - root) * taper + delta);
                    weights.push(
                        (0..ids.len())
                            .map(|c| {
                                ribbon.basis[index][c] * taper
                                    + (ribbon.basis[i][c] + ribbon.basis[j][c]) * (1. - taper) / 2.
                            })
                            .collect(),
                    );
                }
                if k > 0 {
                    let a = u32::try_from(count + 2 * k).expect("small patch");
                    triangles.extend([[a - 2, a - 1, a], [a, a - 1, a + 1]]);
                }
            }
            points.pop();
            weights.pop();
            triangles.pop();
        }
        let pairs = (steps - 1) * 2;
        let ring: Vec<DVec2> = (0..pairs)
            .map(|k| DVec2::from(w.uv.pair[k % 2]))
            .chain([DVec2::from(w.uv.tip)])
            .collect();
        let mut uv: Vec<DVec2> = (0..blades.len()).flat_map(|_| ring.clone()).collect();
        if lower {
            for p in &mut uv {
                p.y *= w.uv.lower_v;
            }
        }
        self.drape(&mut points, self.t.drape);
        let mut patch = Patch {
            xyz: points,
            triangles,
            uv,
            follow: Follow::Curve {
                ids: ids.clone(),
                weights,
            },
        };
        if lower {
            patch.flip();
        }
        patch
    }

    /// A translucent bridge between the lid chains at matching arc fractions.
    pub(super) fn shadow(&self) -> Patch {
        let s = &self.t.shadow;
        let samples = self.t.mesh.shadow_samples;
        let u: Vec<f64> = (0..samples)
            .map(|i| s.margin + (1. - 2. * s.margin) * i as f64 / (samples - 1) as f64)
            .collect();
        let (top, bottom) = (self.basis(&self.o.upper, &u), self.basis(&self.o.lower, &u));
        let ids: Vec<usize> = self.o.upper.iter().chain(&self.o.lower).copied().collect();
        let weights: Vec<Vec<f64>> = [0., self.d.lid_shadow]
            .iter()
            .flat_map(|&f| {
                top.iter()
                    .zip(&bottom)
                    .map(move |(a, b)| a.iter().map(|w| w * (1. - f)).chain(b.iter().map(|w| w * f)).collect())
            })
            .collect();
        let points: Vec<DVec3> = weights
            .iter()
            .map(|row| {
                let mut p: DVec3 = row.iter().zip(&ids).map(|(&w, &v)| self.xyz[v] * w).sum();
                p.z -= self.d.lid_depth * s.depth;
                p
            })
            .collect();
        let uv = [s.margin, 1. - s.margin]
            .iter()
            .flat_map(|&v| u.iter().map(move |&u| DVec2::new(u, v)))
            .collect();
        let mut patch = Patch {
            xyz: points,
            triangles: strip(2, samples, false),
            uv,
            follow: Follow::Curve { ids, weights },
        };
        patch.flip();
        patch
    }

    /// Lashes, the lower liner, wings and the fold line, welded at the outer corner.
    pub(super) fn ink(&self) -> BTreeMap<&'static str, Vec<Patch>> {
        let mut upper = self.ribbon(Edge::Upper);
        let mut lashes = Vec::new();
        let mut tail = Vec::new();
        if self.d.lower_liner != 0. {
            let mut lower = self.ribbon(Edge::Lower);
            let (a, b) = (upper.columns, lower.columns);
            for row in 0..self.t.ribbon.rows.len() {
                for (ia, ib) in [(row * a, row * b), (row * a + a - 1, row * b + b - 1)] {
                    let (p, q) = (upper.patch.xyz[ia], lower.patch.xyz[ib]);
                    let joint = ((p + q) / 2.).truncate().extend(p.z.max(q.z));
                    upper.patch.xyz[ia] = joint;
                    lower.patch.xyz[ib] = joint;
                }
            }
            if self.d.lower_wing != 0. {
                tail.push(self.wing(&lower, true));
            }
            lashes.push(lower.patch);
        }
        self.sweep(&mut upper);
        if self.d.wing != 0. {
            tail.push(self.wing(&upper, false));
        }
        let mut result = BTreeMap::new();
        if self.d.fold_width != 0. {
            result.insert("line", vec![self.ribbon(Edge::Fold).patch]);
        }
        lashes.extend(tail);
        for patch in &mut lashes {
            patch.thicken(self.d.lid_depth);
        }
        lashes.insert(0, upper.patch);
        result.insert("lashes", lashes);
        result
    }
}
