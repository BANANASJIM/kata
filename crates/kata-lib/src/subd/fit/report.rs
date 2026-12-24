use glam::DVec3;
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::{
    Goal, Grid, Row, Site, apply, float,
    lines::{Facing, Mark},
};
use crate::subd::{Surface, curve::project_segment};
use crate::topology::edge_key;

/// How many names one warning gives.
const NAMED: usize = 4;
/// Rounds of closest points between two curves. Each takes the pair nearer to where the curves meet.
const MEET: usize = 20;
/// Part of the distance between sites within which two places are the same cage point.
const SAME: f64 = 1e-6;
/// Share of the pull that reaches the cage where nothing holds it, less a little for points far to the side.
const FREE: f64 = 0.9;

/// Places on the surface along one curve, with the place of the curve each belongs to.
pub(super) type Track = Vec<(DVec3, Mark, Site)>;

impl Goal<'_> {
    pub(super) fn audit(&self, grid: &Grid, x: &[DVec3], target: Option<&Mesh>) -> Result<(Value, Vec<Track>), String> {
        let tracks = self.tracks(grid, x)?;
        let mut report = self.regions(grid, x);
        report["curves"] = self.curves(&tracks, x);
        if let (Some(check), Some(target)) = (&self.settings.coverage, target) {
            report["coverage"] = check.audit(target, self.cage, &grid.surface, x)?;
        }
        Ok((report, tracks))
    }

    fn regions(&self, grid: &Grid, x: &[DVec3]) -> Value {
        let mut report = json!({"regions":{}});
        let pos = grid.surface.positions(x);
        let hits = self.correspond(grid, &pos);
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut map = Vec::new();
        for (i, (probe, hit)) in grid.probes.iter().zip(&hits).enumerate() {
            let name = &self.patches[probe.patch].name;
            let delta = pos[probe.sample] - hit.point;
            groups.entry(probe.patch).or_default().push((delta.length(), i));
            if self.settings.details {
                map.push(json!([name, probe.sample, delta.length(), delta.dot(hit.normal)]));
            }
        }
        for (patch, list) in groups {
            let patch = &self.patches[patch];
            let (mut stats, i) = spread(list, patch.tolerance);
            let probe = &grid.probes[i];
            let hit = &hits[i];
            let p = pos[probe.sample];
            stats["worst"] = self.worst(&grid.surface.rows[probe.sample], p, hit.point);
            stats["worst"]["location"] = json!({"polygon":probe.polygon,"face_id":self.cage.face_ids[probe.polygon],
                "target_triangle":hit.index,"normal_m":(p - hit.point).dot(hit.normal)});
            report["regions"][&patch.name] = stats;
        }
        if self.settings.details {
            report["map"] = Value::Array(map);
        }
        report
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

    fn curves(&self, tracks: &[Track], x: &[DVec3]) -> Value {
        let mut out = json!({});
        for (line, track) in self.lines.iter().zip(tracks) {
            let (p, mark, site) = furthest(track);
            let mut stats = json!({"tolerance_m":line.tolerance,"mean_m":mean(track.iter().map(miss)),
                "max_m":p.distance(mark.point),"worst":self.worst(&site.row, *p, mark.point)});
            stats["worst"]["t"] = json!(mark.t);
            stats["worst"]["control"] = json!(line.control(mark.t));
            let tilts: Vec<_> = track
                .iter()
                .filter_map(|(_, mark, site)| Some((site.tilt(x, mark.normal?), mark.t)))
                .collect();
            if let Some(&(deg, t)) = tilts.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
                stats["normals"] = json!({"tolerance_deg":line.normal_tolerance_deg(),
                    "mean_deg":mean(tilts.iter().map(|t| t.0)),"max_deg":deg,"control":line.control(t)});
            }
            out[line.name] = stats;
        }
        out
    }

    fn worst(&self, row: &Row, p: DVec3, goal: DVec3) -> Value {
        let mut out = json!({"at_m":float(p),"delta_m":float(goal - p)});
        if self.settings.details {
            let mut controls: Vec<_> = row
                .iter()
                .filter(|c| c.1 != 0.)
                .map(|&(j, w)| (self.cage.point_ids[j], w, float(self.free[j] * (goal - p))))
                .collect();
            controls.sort_by(|a, b| b.1.total_cmp(&a.1));
            out["controls"] = json!(controls);
        }
        out
    }

    /// What an agent needs to act on: the curves in order of their miss, what is wrong, and what to do about it.
    pub(super) fn review(&self, grid: &Grid, places: &[Site], x: &[DVec3], after: &Value, tracks: &[Track]) -> Value {
        let positions = grid.surface.positions(x);
        let facing = Facing::new(&grid.surface, &positions);
        let near = self.cage.mean_edge() / f64::from(1_u32 << grid.level);
        let conflicts = self.conflicts(tracks, &facing, near);
        let folded = self.folds(&grid.surface, &positions);

        let mut ranked: Vec<_> = self.lines.iter().zip(tracks).collect();
        ranked.sort_by(|a, b| miss(furthest(b.1)).total_cmp(&miss(furthest(a.1))));
        let mut causes = BTreeMap::<Cause, Vec<String>>::new();
        for (line, track) in &ranked {
            let stats = &after["curves"][line.name];
            let over = |value: &Value, limit: &Value| value.as_f64() > limit.as_f64();
            if over(&stats["mean_m"], &stats["tolerance_m"]) {
                let clash = conflicts.iter().any(|c| c.curves.iter().any(|c| c.0 == line.name));
                let cause = self.cause(track);
                if !(clash && cause == Cause::Stiff) {
                    let control = line.control(first_far(track));
                    causes
                        .entry(cause)
                        .or_default()
                        .push(format!("{} at {control}", line.name));
                }
            }
            if over(&stats["normals"]["mean_deg"], &stats["normals"]["tolerance_deg"]) {
                let control = stats["normals"]["control"].as_str().unwrap_or_default();
                causes
                    .entry(Cause::Normals)
                    .or_default()
                    .push(format!("{} at {control}", line.name));
            }
        }
        for (line, (from, to)) in self.guesses(places) {
            let (a, b) = (self.lines[line].control(from), self.lines[line].control(to));
            causes
                .entry(Cause::Guess)
                .or_default()
                .push(format!("{} (from {a} to {b})", self.lines[line].name));
        }
        for c in &conflicts {
            let [(a, p), (b, q)] = c.curves;
            causes
                .entry(Cause::Conflicts)
                .or_default()
                .push(format!("{a} at {p} and {b} at {q}"));
        }
        let mut warnings: Vec<_> = causes.into_iter().map(|(cause, names)| cause.advice(names)).collect();
        if !folded.is_empty() {
            warnings.push(self.unfold(&folded, tracks, x));
        }
        let mut report = json!({"worst_curves":ranked.iter().map(|(line, _)| line.name).collect::<Vec<_>>(),
            "conflicts":conflicts.iter().map(Conflict::json).collect::<Vec<_>>(),
            "folded_face_ids":folded.iter().map(|&f| self.cage.face_ids[f]).collect::<Vec<_>>()});
        if !warnings.is_empty() {
            report["warnings"] = json!(warnings);
        }
        report
    }

    /// Why the surface stays away from a curve, from the place where it is furthest.
    fn cause(&self, track: &Track) -> Cause {
        let (p, mark, site) = furthest(track);
        let gap = mark.point - *p;
        let free: f64 = site
            .row
            .iter()
            .map(|&(j, w)| w * (self.free[j] * gap).length() / gap.length())
            .sum();
        if free < FREE {
            Cause::Held
        } else if site.border {
            Cause::Past
        } else {
            Cause::Stiff
        }
    }

    /// Stretches, as line to (t from, t to), whose place on the start is a guess: it leaves out more than a cage face,
    /// or two parts of the start are about as near.
    fn guesses(&self, places: &[Site]) -> BTreeMap<usize, (f64, f64)> {
        let start = &self.cage.positions;
        let edge = self.cage.mean_edge();
        let mut out = BTreeMap::new();
        for s in places.windows(2).filter(|s| s[0].line == s[1].line) {
            let line = &self.lines[s[0].line];
            let surface = apply(&s[0].row, start).distance(apply(&s[1].row, start));
            let [a, b] = [&s[0], &s[1]].map(|s| line.compare(s, DVec3::ZERO).point);
            let skips = !line.chained() && surface > a.distance(b) + edge;
            if skips || !s[0].steady || !s[1].steady {
                out.entry(s[0].line).or_insert((s[0].t, s[1].t)).1 = s[1].t;
            }
        }
        out
    }

    /// Places where two curves pass over the same spot of the surface and miss each other by more than both tolerances.
    /// Curves that meet there agree, however far the surface stays from either.
    fn conflicts(&self, tracks: &[Track], facing: &Facing, near: f64) -> Vec<Conflict<'_>> {
        let mut out = Vec::new();
        for (i, a) in tracks.iter().enumerate() {
            for (j, b) in tracks.iter().enumerate().skip(i + 1) {
                let [one, two] = [&self.lines[i], &self.lines[j]];
                let mut worst: Option<Conflict> = None;
                for (place, mark, _) in a {
                    let beside = b
                        .windows(2)
                        .map(|pair| {
                            let along = project_segment(*place - pair[0].0, pair[1].0 - pair[0].0);
                            (pair[0].0 + along).distance(*place)
                        })
                        .fold(f64::INFINITY, f64::min);
                    if beside >= near {
                        continue;
                    }
                    let shared = one.chained() && two.chained() && beside < near * SAME;
                    let (mut p, mut t) = (mark.point, mark.t);
                    let (mut q, mut u) = two.closest(p);
                    for _ in 0..MEET {
                        (p, t) = one.closest(q);
                        (q, u) = two.closest(p);
                    }
                    let apart = p - q;
                    let height = apart.dot(facing.at((p + q) / 2.).0).abs();
                    // One cage point cannot lie on both. Elsewhere curves side by side can share a slope, and only a gap
                    // that is mostly height keeps them apart.
                    let gap = if shared { apart.length() } else { height };
                    if (shared || 2. * height * height > apart.length_squared())
                        && gap > worst.as_ref().map_or(one.tolerance + two.tolerance, |w| w.gap)
                    {
                        worst = Some(Conflict {
                            curves: [(one.name, one.control(t)), (two.name, two.control(u))],
                            gap,
                            at: (p + q) / 2.,
                        });
                    }
                }
                out.extend(worst);
            }
        }
        out.sort_by(|a, b| b.gap.total_cmp(&a.gap));
        out
    }

    /// Cage faces where the surface turns back over itself and the start did not.
    fn folds(&self, surface: &Surface, positions: &[DVec3]) -> BTreeSet<usize> {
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
        let turned = |p: &[DVec3]| -> BTreeSet<[usize; 2]> {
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
        turned(positions)
            .difference(&turned(&surface.positions(&self.cage.positions)))
            .flatten()
            .copied()
            .collect()
    }

    /// Advice for these folded cage faces. They mostly come from a curve without vertices that holds the wrong part of
    /// the start, next to one that moves far.
    fn unfold(&self, faces: &BTreeSet<usize>, tracks: &[Track], x: &[DVec3]) -> String {
        if self.lines.is_empty() {
            return "the surface folds over at folded_face_ids; start closer to the target".into();
        }
        let nearest = |loose: bool| {
            let mut names = Vec::new();
            for &f in faces {
                let corners = &self.cage.faces[f];
                let middle = corners.iter().map(|&i| x[i]).sum::<DVec3>() / corners.len() as f64;
                let distance = |track: &Track| track.iter().map(|t| t.0.distance(middle)).fold(f64::INFINITY, f64::min);
                let found = self
                    .lines
                    .iter()
                    .zip(tracks)
                    .filter(|(line, _)| !loose || !line.chained())
                    .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)));
                if let Some((line, _)) = found
                    && !names.iter().any(|n| n == line.name)
                {
                    names.push(line.name.to_owned());
                }
            }
            names
        };
        let beside = list(nearest(false));
        let loose = nearest(true);
        if loose.is_empty() {
            format!(
                "the surface folds over at folded_face_ids, beside {beside}; look there first, and where the picture is wrong add curves with vertices around it to guide those faces"
            )
        } else {
            format!(
                "the surface folds over at folded_face_ids, beside {beside}; look there first, a tight corner may be right as it is. Where the picture is wrong, give vertices to the curves around it, first {}. If you cannot, move the openings in a step before, with reach_m to keep the rest in place",
                list(loose)
            )
        }
    }
}

/// Some of the names, in a steady order.
fn list(mut names: Vec<String>) -> String {
    let more = names.len() > NAMED;
    names.truncate(NAMED);
    names.sort();
    names.join(", ") + if more { " and others" } else { "" }
}

fn miss((p, mark, _): &(DVec3, Mark, Site)) -> f64 {
    p.distance(mark.point)
}

fn furthest(track: &Track) -> &(DVec3, Mark, Site) {
    track
        .iter()
        .max_by(|a, b| miss(a).total_cmp(&miss(b)))
        .expect("a curve has sites")
}

/// Where a curve first comes near its largest miss. Of two ends as far off this always names the same one.
fn first_far(track: &Track) -> f64 {
    let most = miss(furthest(track));
    let found = track.iter().find(|place| miss(place) >= 0.9 * most);
    found.expect("the furthest place").1.t
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// What is wrong, in the order in which it is worth fixing.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Cause {
    Guess,
    Conflicts,
    Held,
    Past,
    Normals,
    Stiff,
}

impl Cause {
    /// Words without numbers, so that a warning only changes when what it is about does.
    fn advice(&self, names: Vec<String>) -> String {
        let list = list(names);
        match self {
            Self::Guess => format!(
                "{list}: the place on the start jumps there, because two parts of it are as near or it has a gap; give the curve vertices, or bring the start closer first"
            ),
            Self::Conflicts => format!(
                "these curves cross without meeting, so no surface can follow both: {list}; move one until they meet, see conflicts for the gaps"
            ),
            Self::Held => format!(
                "fixed, slides or reach_m holds the cage where these curves miss most: {list}; free the points there or raise reach_m"
            ),
            Self::Past => format!(
                "these curves run past the border of the cage: {list}; shorten them, or name the border points that should follow in vertices"
            ),
            Self::Normals => format!(
                "the surface does not turn to the normals of {list}; lower normal_tolerance_deg to turn it harder, or check them against the curves beside"
            ),
            Self::Stiff => format!(
                "the surface stays further from these curves than their tolerance_m on average: {list}; lower it to pull harder, or give the cage more faces there"
            ),
        }
    }
}

struct Conflict<'a> {
    /// Name of each curve, and its control nearest to the place.
    curves: [(&'a str, &'a str); 2],
    gap: f64,
    at: DVec3,
}

impl Conflict<'_> {
    fn json(&self) -> Value {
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
