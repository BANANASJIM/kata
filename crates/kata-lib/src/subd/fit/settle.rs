//! Reduce the remaining guide error while keeping the original smoothness terms active.
use super::{DMat3, DVec3, Goal, Guard, Row, SETTLED_M, Site, StepLimit, apply, guard::Step, meets::Meet, term};

const ROUNDS: usize = 8;
const GAIN: f64 = 0.85;
const STOP: f64 = 0.01;
const CAP_TOLERANCES: f64 = 6.;
const CAP_EDGES: f64 = 0.12;
const MAX_GROWTH: f64 = 1.01;

struct Anchor<'a> {
    row: &'a Row,
    site: Option<&'a Site>,
    point: DVec3,
    pull: f64,
    tolerance: f64,
    offset: DVec3,
    free: bool,
}

impl Goal<'_> {
    fn errors(&self, anchors: &[Anchor], x: &[DVec3]) -> (f64, f64) {
        let mut worst = 0_f64;
        let mut sum = 0_f64;
        for anchor in anchors {
            let p = apply(anchor.row, x);
            let target = match anchor.site {
                Some(site) if site.border => continue,
                Some(site) => self.lines[site.line].anchor(site, p).point,
                None => anchor.point,
            };
            let error = p.distance(target) / anchor.tolerance;
            if anchor.free {
                worst = worst.max(error);
            }
            sum = error.mul_add(error, sum);
        }
        (worst, sum.sqrt())
    }

    /// Hold the nearest points fixed for the solve, but score each result against the curves themselves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn settle(
        &self,
        prior: &[(Row, DMat3, DVec3)],
        meets: &[Meet],
        meet_firm: &[Vec<f64>],
        guard: &Guard,
        sites: &[Site],
        x: &mut Vec<DVec3>,
        mut positions: Vec<DVec3>,
        trace: &mut Vec<f64>,
    ) -> Result<(), String> {
        let grid = guard.grid;
        let mut tilts = Vec::new();
        let mut anchors = Vec::new();
        for site in sites {
            let p = apply(&site.row, x);
            let mark = self.lines[site.line].anchor(site, p);
            if let Some(normal) = mark.normal {
                self.tilt(site, normal, &mut tilts);
            }
            anchors.push(Anchor {
                row: &site.row,
                site: Some(site),
                point: mark.point,
                pull: site.pull * site.anchor_weight(),
                tolerance: site.tolerance,
                offset: DVec3::ZERO,
                free: !site.border && self.can_move(&site.row, mark.point - p),
            });
        }
        for point in &self.point_goals {
            let row = &grid.surface.rows[point.control];
            anchors.push(Anchor {
                row,
                site: None,
                point: point.goal,
                pull: point.pull,
                tolerance: point.tolerance,
                offset: DVec3::ZERO,
                free: self.can_move(row, point.goal - apply(row, x)),
            });
        }
        self.both_sides(&mut tilts);
        let (mut worst, mut error) = self.errors(&anchors, x);
        if worst <= STOP {
            return Ok(());
        }
        let folded = self.turned_back(&grid.surface, x);
        let edge_cap = self.edge * self.whole.size * CAP_EDGES;
        let mut best = (error, x.clone(), trace.len());
        for round in 0..ROUNDS {
            let mut guides: Vec<_> = anchors
                .iter_mut()
                .map(|anchor| {
                    if anchor.free {
                        let residual = anchor.point - apply(anchor.row, x);
                        let cap = (anchor.tolerance * CAP_TOLERANCES).min(edge_cap);
                        anchor.offset = (anchor.offset + residual * GAIN).clamp_length_max(cap);
                    }
                    (
                        anchor.row.clone(),
                        DMat3::IDENTITY * anchor.pull,
                        anchor.point + anchor.offset,
                    )
                })
                .collect();
            self.both_sides(&mut guides);
            guides.extend(self.meet_terms(meets, x, meet_firm));
            let terms: Vec<_> = guides.iter().chain(&tilts).chain(prior).map(term).collect();
            let dx = self.solve(&terms, x)?;
            let Step { x: next, at, part, .. } = guard.careful(x, &positions, &dx, StepLimit::Settle(&folded));
            let previous = error;
            (worst, error) = self.errors(&anchors, &next);
            if round > 0 && error > previous * MAX_GROWTH {
                break;
            }
            for anchor in &mut anchors {
                let stopped = anchor.row.iter().any(|&(j, w)| w != 0. && part[j] == 0.);
                anchor.free &= !stopped;
            }
            let step = x.iter().zip(&next).map(|(p, q)| p.distance(*q)).fold(0., f64::max);
            trace.push(step);
            *x = next;
            positions = at;
            if error < best.0 {
                best = (error, x.clone(), trace.len());
            }
            if worst <= STOP || step < SETTLED_M {
                break;
            }
        }
        *x = best.1;
        trace.truncate(best.2);
        Ok(())
    }
}
