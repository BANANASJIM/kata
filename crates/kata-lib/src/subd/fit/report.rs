use glam::DVec3;
use kata_model::{MM_PER_M, Mesh};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::{Goal, Grid, Line, Row, Site, apply, float, lines::Mark};
use crate::subd::{Surface, curve::project_segment};
use crate::topology::edge_key;

/// How many curves or clashes one warning names.
const NAMED: usize = 3;

/// Places on the surface along one curve, with the place of the curve each belongs to.
type Track = Vec<(DVec3, Mark, Site)>;

impl Goal<'_> {
    pub(super) fn audit(&self, grid: &Grid, x: &[DVec3], target: Option<&Mesh>, maps: bool) -> Result<Value, String> {
        let mut report = self.report(grid, x, maps)?;
        if let (Some(check), Some(target)) = (&self.settings.coverage, target) {
            report["coverage"] = check.audit(target, self.cage, &grid.surface, x)?;
        }
        Ok(report)
    }

    pub(super) fn report(&self, grid: &Grid, x: &[DVec3], maps: bool) -> Result<Value, String> {
        let mut report = json!({"regions":{},"curves":self.curves(grid, x)?});
        let pos = grid.surface.positions(x);
        let hits = self.correspond(grid, &pos);
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut map = Vec::new();
        for (i, (probe, hit)) in grid.probes.iter().zip(&hits).enumerate() {
            let name = &self.patches[probe.patch].name;
            let delta = pos[probe.sample] - hit.point;
            groups.entry(probe.patch).or_default().push((delta.length(), i));
            if maps {
                map.push(json!([
                    "regions",
                    name,
                    probe.sample,
                    delta.length(),
                    delta.dot(hit.normal)
                ]));
            }
        }
        for (patch, list) in groups {
            let patch = &self.patches[patch];
            let (mut stats, i) = spread(list, patch.tolerance);
            let probe = &grid.probes[i];
            let hit = &hits[i];
            let p = pos[probe.sample];
            stats["worst"] = self.worst(&grid.surface.rows[probe.sample], p, hit.point);
            stats["worst"]["sample"] = json!(probe.sample);
            stats["worst"]["location"] = json!({"polygon":probe.polygon,"face_id":self.cage.face_ids[probe.polygon],
                "target_triangle":hit.index,"normal_m":(p - hit.point).dot(hit.normal)});
            report["regions"][&patch.name] = stats;
        }
        if maps {
            report["map"] = Value::Array(map);
        }
        Ok(report)
    }

    fn tracks(&self, grid: &Grid, x: &[DVec3]) -> Result<Vec<Track>, String> {
        let mut out: Vec<_> = self.lines.iter().map(|_| Track::new()).collect();
        for site in self.sites(grid, x)? {
            let p = apply(&site.row, x);
            let mark = self.lines[site.line].compare(&site, p);
            out[site.line].push((p, mark, site));
        }
        Ok(out)
    }

    fn curves(&self, grid: &Grid, x: &[DVec3]) -> Result<Value, String> {
        let tracks = self.tracks(grid, x)?;
        let mut out = json!({});
        for (line, track) in self.lines.iter().zip(&tracks) {
            let list = track
                .iter()
                .enumerate()
                .map(|(i, (p, mark, _))| (p.distance(mark.point), i))
                .collect();
            let (mut stats, i) = spread(list, line.tolerance);
            let (p, mark, site) = &track[i];
            stats["worst"] = self.worst(&site.row, *p, mark.point);
            stats["worst"]["t"] = json!(mark.t);
            stats["worst"]["control"] = json!(line.control(mark.t));
            let tilts = track
                .iter()
                .filter_map(|(_, mark, site)| Some((site.tilt(x, mark.normal?), mark.t)));
            if let Some((deg, t)) = tilts.max_by(|a, b| a.0.total_cmp(&b.0)) {
                stats["normals"] = json!({"tolerance_deg":line.normal_tolerance_deg(),"max_deg":deg,
                    "worst":{"t":t,"control":line.control(t)}});
            }
            out[line.name] = stats;
        }
        Ok(out)
    }

    fn worst(&self, row: &Row, p: DVec3, goal: DVec3) -> Value {
        let delta = p - goal;
        let mut controls = Vec::new();
        let mut movable = 0.;
        for &(j, w) in row.iter().filter(|(_, w)| *w != 0.) {
            let correction = self.free[j] * -delta;
            movable = w.mul_add(correction.length(), movable);
            controls.push((self.cage.first[j], w, float(correction)));
        }
        controls.sort_by(|a, b| b.1.total_cmp(&a.1));
        let d = delta.length();
        json!({"at_m":float(p),"delta_m":float(-delta),
            "point_ids":controls.iter().map(|c| self.cage.point_ids[self.cage.column[c.0]]).collect::<Vec<_>>(),
            "controls":controls,"movable_fraction":if d > 0. { movable / d } else { 1. }})
    }

    /// Places where two curves pass over the same spot of the surface further apart than both tolerances allow.
    /// No surface can follow both there, whatever the residuals say.
    pub(super) fn conflicts(&self, grid: &Grid, x: &[DVec3]) -> Result<Vec<Conflict<'_>>, String> {
        let near = self.cage.mean_edge() / f64::from(1_u32 << grid.level);
        let tracks: Vec<Vec<_>> = self
            .tracks(grid, x)?
            .into_iter()
            .map(|track| {
                track
                    .into_iter()
                    .map(|(p, mark, _)| (p, mark.point - p, mark.t))
                    .collect()
            })
            .collect();
        let mut out = Vec::new();
        for (i, a) in tracks.iter().enumerate() {
            for (j, b) in tracks.iter().enumerate().skip(i + 1) {
                let allowed = self.lines[i].tolerance + self.lines[j].tolerance;
                let mut worst: Option<Conflict> = None;
                for &(p, off, t) in a {
                    let (d, other, u) = b
                        .windows(2)
                        .map(|pair| {
                            let edge = pair[1].0 - pair[0].0;
                            let along = project_segment(p - pair[0].0, edge);
                            let f = along.length() / edge.length().max(f64::MIN_POSITIVE);
                            let end = if f < 0.5 { &pair[0] } else { &pair[1] };
                            ((pair[0].0 + along).distance(p), pair[0].1.lerp(pair[1].1, f), end.2)
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .expect("a curve has at least two sites");
                    let gap = off.distance(other);
                    if d < near && gap > worst.as_ref().map_or(allowed, |w| w.gap) {
                        worst = Some(Conflict {
                            curves: [(i, t), (j, u)]
                                .map(|(line, t)| (self.lines[line].name, self.lines[line].control(t))),
                            gap,
                            at: p,
                        });
                    }
                }
                out.extend(worst);
            }
        }
        out.sort_by(|a, b| b.gap.total_cmp(&a.gap));
        Ok(out)
    }

    /// Cage faces where the surface at `x` turns back over itself and the start did not.
    pub(super) fn folds(&self, surface: &Surface, x: &[DVec3]) -> BTreeSet<usize> {
        let mut edges = BTreeMap::<_, Vec<_>>::new();
        for (id, f) in surface.faces.iter().enumerate() {
            for k in 0..f.len() {
                edges.entry(edge_key(f[k], f[(k + 1) % f.len()])).or_default().push(id);
            }
        }
        let creased = |a: usize, b: usize| {
            let on: Vec<_> = self.cage.faces[a]
                .iter()
                .filter(|i| self.cage.faces[b].contains(i))
                .collect();
            a != b && on.iter().any(|&&i| on.iter().any(|&&j| self.cage.creased(i, j)))
        };
        let turned = |x: &[DVec3]| -> BTreeSet<[usize; 2]> {
            let p = surface.positions(x);
            let normals: Vec<_> = surface
                .faces
                .iter()
                .map(|f| (p[f[2]] - p[f[0]]).cross(p[f[3]] - p[f[1]]))
                .collect();
            edges
                .values()
                .filter_map(|e| <[usize; 2]>::try_from(&e[..]).ok())
                .filter(|&[a, b]| normals[a].dot(normals[b]) < 0.)
                .map(|e| e.map(|f| surface.parents[f]))
                .filter(|&[a, b]| !creased(a, b))
                .collect()
        };
        turned(x)
            .difference(&turned(&self.cage.positions))
            .flatten()
            .copied()
            .collect()
    }

    /// Curves by their largest distance from the surface. The fit spreads the error of a wrong curve, so its mean
    /// distance stays small and only the peak tends to single it out.
    pub(super) fn ranked(&self, curves: &Value) -> Vec<&Line<'_>> {
        let mut out: Vec<_> = self.lines.iter().collect();
        out.sort_by(|a, b| peak(&curves[b.name]).total_cmp(&peak(&curves[a.name])));
        out
    }

    /// What an agent should look at first, in words.
    pub(super) fn warnings(ranked: &[&Line], curves: &Value, conflicts: &[Conflict], folded: usize) -> Vec<String> {
        let mut out = Vec::new();
        let missed: Vec<_> = ranked
            .iter()
            .filter(|line| curves[line.name]["mean_m"].as_f64().is_some_and(|d| d > line.tolerance))
            .collect();
        if !missed.is_empty() {
            let named: Vec<_> = missed
                .iter()
                .take(NAMED)
                .map(|line| {
                    let stats = &curves[line.name];
                    let control = stats["worst"]["control"].as_str().unwrap_or_default();
                    format!(
                        "{} up to {:.2} mm at control {control}",
                        line.name,
                        peak(stats) * f64::from(MM_PER_M)
                    )
                })
                .collect();
            out.push(format!(
                "{} of {} curves keep more than their tolerance_m from the surface on average: {}; check those controls, or lower tolerance_m to pull harder",
                missed.len(),
                ranked.len(),
                named.join(", ")
            ));
        }
        if !conflicts.is_empty() {
            let named: Vec<_> = conflicts
                .iter()
                .take(NAMED)
                .map(|c| {
                    let [(a, p), (b, q)] = c.curves;
                    format!(
                        "{a} (control {p}) and {b} (control {q}) {:.2} mm apart",
                        c.gap * f64::from(MM_PER_M)
                    )
                })
                .collect();
            let rest = match conflicts.len().saturating_sub(NAMED) {
                0 => String::new(),
                n => format!(", and {n} more in conflicts"),
            };
            out.push(format!(
                "curves disagree where they pass the same place, and no surface can follow both: {}{rest}; move one of each pair",
                named.join(", ")
            ));
        }
        if folded > 0 {
            out.push(format!(
                "the surface folds over at {folded} cage faces, see folded_face_ids; a curve there probably sits at the wrong place of the start: name its vertices, or start closer to the curves"
            ));
        }
        out
    }
}

fn peak(stats: &Value) -> f64 {
    stats["max_m"].as_f64().unwrap_or_default()
}

pub(super) struct Conflict<'a> {
    /// Name of each curve, and its control nearest to the place.
    curves: [(&'a str, &'a str); 2],
    gap: f64,
    at: DVec3,
}

impl Conflict<'_> {
    pub(super) fn json(&self) -> Value {
        json!({"curves":self.curves.map(|c| c.0),"controls":self.curves.map(|c| c.1),"gap_m":self.gap,"at_m":float(self.at)})
    }
}

/// Statistics of (distance, index) pairs, and the index of the largest.
fn spread(mut list: Vec<(f64, usize)>, tolerance: f64) -> (Value, usize) {
    list.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = list.len();
    let (max, i) = list[n - 1];
    let stats = json!({
        "count":n,"tolerance_m":tolerance,"over":list.iter().filter(|a|a.0>tolerance).count(),
        "mean_m":list.iter().map(|a|a.0).sum::<f64>()/n as f64,
        "p99_m":list[(99*n).div_ceil(100)-1].0,"p95_m":list[(95*n).div_ceil(100)-1].0,"max_m":max});
    (stats, i)
}
