use glam::{DMat3, DVec3};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use super::{
    Goal, Grid, Row, Site, apply, float,
    lines::{Line, Mark, Start, View},
    twins::flip,
};
use crate::intersect;
use crate::subd::{Surface, curve::project_segment};
use crate::topology::edge_key;

/// How many names one warning gives, and how many places far from every curve a report has.
const NAMED: usize = 4;
const PLACES: usize = 3;
/// Mean edges of the cage beyond which a place counts as far from every curve.
const FAR: f64 = 3.;
/// Share of the pull that reaches the cage where nothing holds it, less a little for points far to the side.
const FREE: f64 = 0.9;
/// Cosine of a turn that lays a surface back onto itself. A sharp edge turns less.
const BACK: f64 = -0.9;
/// Multiple of its tolerance beyond which a curve is worth a word.
const OVER: f64 = 1.25;
/// Part of their distance on the start at which points crowd together along a curve.
const CROWDED: f64 = 0.2;
/// Times larger or smaller beyond which the start as a whole moved a lot, or would have.
const MUCH: f64 = 1.25;
/// Degrees of a turn of the whole start that may as well come from curves at the wrong places.
const TURNED: f64 = 60.;
/// Times the step along a curve that its place on the surface may move between two neighbors.
const JUMP: f64 = 4.;
/// Part of its own extent to which a curve can be meant.
const EXACT: f64 = 0.01;
/// Part of a cage edge within which a line on the start runs along the image of another.
const NEXT: f64 = 0.1;
/// Cage edges around a place where curves miss each other in which the surface gives way to both.
const REACH: f64 = 3.;

/// Places on the surface along one curve, with the place of the curve each belongs to.
type Track<'a> = Vec<(DVec3, Mark, &'a Site)>;

/// The surface at given controls, with the places of the curves on it.
pub(super) struct Look<'a> {
    grid: &'a Grid,
    sites: &'a [Site],
    x: &'a [DVec3],
    /// Large on a dense cage, and few questions need it.
    view: OnceCell<View<'a>>,
    tracks: Vec<Track<'a>>,
    /// The tracks, and where a place of a curve is further from the surface than the surface there is from the curve.
    full: Vec<Track<'a>>,
}

impl<'a> Look<'a> {
    pub(super) fn new(goal: &Goal, grid: &'a Grid, sites: &'a [Site], x: &'a [DVec3]) -> Result<Self, String> {
        let mut look = Self {
            grid,
            sites,
            x,
            view: OnceCell::new(),
            tracks: goal.tracks(sites, x),
            full: Vec::new(),
        };
        look.full = goal.both_ways(&look)?;
        Ok(look)
    }

    fn view(&self) -> Result<&View<'a>, String> {
        if let Some(view) = self.view.get() {
            return Ok(view);
        }
        let view = View::new(&self.grid.surface, self.x)?;
        Ok(self.view.get_or_init(|| view))
    }
}

impl Goal<'_> {
    pub(super) fn audit(&self, look: &Look, target: Option<&Mesh>) -> Result<Value, String> {
        let Look { grid, x, .. } = *look;
        let mut report = json!({"curves":self.curves(look)});
        if let Some(target) = target {
            let regions = self.regions(grid, x);
            for (key, value) in regions.as_object().expect("a report") {
                report[key] = value.clone();
            }
            if let Some(check) = &self.settings.coverage {
                report["coverage"] = check.audit(target, self.cage, &grid.surface, x)?;
            }
        }
        Ok(report)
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

    fn tracks<'s>(&self, sites: &'s [Site], x: &[DVec3]) -> Vec<Track<'s>> {
        let mut out: Vec<_> = self.lines.iter().map(|_| Track::new()).collect();
        for site in sites {
            let p = apply(&site.row, x);
            let mark = self.lines[site.line].compare(site, p);
            out[site.line].push((p, mark, site));
        }
        out
    }

    fn both_ways<'s>(&self, look: &Look<'s>) -> Result<Vec<Track<'s>>, String> {
        let back = |(line, track): (&Line, &Track<'s>)| {
            let path: Vec<_> = track.iter().map(|t| t.0).collect();
            // Under a curve without a start the surface may slide, as long as it passes through the curve somewhere.
            let view = matches!(line.start, Start::Nearest).then(|| look.view()).transpose()?;
            let mut all: Track = track
                .iter()
                .filter(|_| view.is_none())
                .map(|t| (t.0, t.1, t.2))
                .collect();
            all.extend(line.marks().map(|mark| {
                let c = mark.point;
                let steps = path.windows(2).map(|e| e[0] + project_segment(c - e[0], e[1] - e[0]));
                let near = |p: &DVec3| p.distance_squared(c);
                let on = steps.enumerate().min_by(|a, b| near(&a.1).total_cmp(&near(&b.1)));
                let (k, on) = on.expect("a curve has sites");
                (view.map_or(on, |view| view.closest(c)), mark, track[k].2)
            }));
            Ok(all)
        };
        self.lines.iter().zip(&look.tracks).map(back).collect()
    }

    /// The line each curve holds on the surface and how far it stays from the curve, to draw them.
    pub(super) fn lines_on(&self, look: &Look) -> Result<Value, String> {
        if self.lines.is_empty() {
            return Ok(json!({}));
        }
        let view = look.view()?;
        let named = self.lines.iter().zip(&look.tracks).map(|(line, track)| {
            let points: Vec<_> = track.iter().map(|t| float(t.0)).collect();
            let normals: Vec<_> = track.iter().map(|t| float(view.normal(t.0))).collect();
            let misses: Vec<_> = track.iter().map(miss).collect();
            let limits: Vec<_> = track.iter().map(|t| t.2.tolerance).collect();
            let entry = json!({"points":points,"normals":normals,"miss_m":misses,"tolerance_m":limits});
            (line.name.to_owned(), entry)
        });
        Ok(Value::Object(named.collect()))
    }

    /// How far the surface and each curve stay apart, the one furthest beyond its tolerance first.
    fn curves(&self, look: &Look) -> Value {
        let x = look.x;
        let mut named: Vec<_> = self
            .lines
            .iter()
            .zip(&look.tracks)
            .zip(&look.full)
            .map(|((line, track), full)| {
                let most = full.iter().max_by(|a, b| miss(a).total_cmp(&miss(b)));
                let (p, mark, site) = most.expect("a curve has sites");
                let mut stats = json!({"max_m":p.distance(mark.point),"mean_m":mean(full.iter().map(miss)),
                    "control":line.control(mark.t),"t":mark.t,"at_m":float(*p),"start":match line.start {
                        Start::Chain(_) => "chain",
                        Start::Drawn(..) => "curve",
                        Start::Nearest => "nearest",
                    },"tolerance_m":site.tolerance});
                if !line.looped() && !matches!(line.start, Start::Nearest) && track[0].2.home > track[1].2.home {
                    stats["reversed"] = json!(true);
                }
                let tilts: Vec<_> = track
                    .iter()
                    .filter_map(|(_, mark, site)| Some((site.tilt(x, mark.normal?), mark.t)))
                    .collect();
                if let Some(&(deg, t)) = tilts.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
                    stats["normals"] = json!({"tolerance_deg":line.normal_tolerance_deg(),
                        "mean_deg":mean(tilts.iter().map(|t| t.0)),"max_deg":deg,"control":line.control(t)});
                }
                if self.settings.details {
                    stats["worst"] = self.worst(&site.row, *p, mark.point);
                }
                (over(furthest(full)), line.name.to_owned(), stats)
            })
            .collect();
        named.sort_by(|a, b| b.0.total_cmp(&a.0));
        Value::Object(named.into_iter().map(|(_, name, stats)| (name, stats)).collect())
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

    /// Add to a report what an agent needs to act on: what is wrong, where, and what to do about it. `near` is the cage
    /// on which curves without a start found their places, and `history` how the pull went.
    pub(super) fn review(
        &self,
        look: &Look,
        near: &[DVec3],
        history: &[Value],
        report: &mut Value,
    ) -> Result<(), String> {
        let Look { sites, x, tracks, .. } = look;
        let conflicts = self.conflicts(look)?;
        let mut warnings = self.guesses(sites, near);
        warnings.extend(self.sides(tracks));
        warnings.extend(self.whole());
        warnings.extend(self.missed(look, &conflicts, report));
        warnings.extend(self.crowded(tracks, x));
        warnings.extend(self.unsettled(report, history));
        report["loose"] = self.loose(sites, tracks, x);
        warnings.extend(self.dragged(report));
        let (folded, word) = self.folded(look)?;
        warnings.extend(word);
        report["folded_face_ids"] = folded.iter().map(|&f| self.cage.face_ids[f]).collect();
        report["conflicts"] = conflicts.iter().map(Conflict::json).collect();
        if self.settings.details {
            report["corners"] = self.corners(look)?;
            report["strain"] = self.strain(tracks, x);
            report["history"] = json!(history);
        }
        if !warnings.is_empty() {
            report["warnings"] = json!(warnings);
        }
        Ok(())
    }

    /// Curves that the surface does not reach or turn to, and why.
    fn missed(&self, look: &Look, conflicts: &[Conflict], report: &Value) -> Vec<String> {
        let mut far = BTreeMap::<Cause, Vec<(f64, String)>>::new();
        let mut turned = Vec::new();
        for (line, track) in self.lines.iter().zip(&look.full) {
            let homes = || track.iter().map(|t| t.2.home);
            let ends = [
                homes().fold(f64::INFINITY, f64::min),
                homes().fold(f64::NEG_INFINITY, f64::max),
            ];
            // Curves that miss each other keep the surface from both, but only around that place.
            let left: Vec<_> = track
                .iter()
                .filter(|place| {
                    let reach = REACH * self.edge_at(&place.2.row);
                    !conflicts.iter().any(|c| {
                        c.curves.iter().any(|c| c.0 == line.name)
                            && c.gap >= miss(place)
                            && c.at.distance(place.1.point) < c.gap + reach
                    })
                })
                .collect();
            if let Some(worst) = left
                .iter()
                .max_by(|a, b| over(a).total_cmp(&over(b)))
                .filter(|worst| over(worst) > OVER)
            {
                // Of two ends as far off this always names the same one.
                let first = left
                    .iter()
                    .find(|place| over(place) >= 0.9 * over(worst))
                    .expect("the worst place");
                let place = format!("{} at {} ({})", line.name, line.control(first.1.t), about(miss(first)));
                let beyond = !line.looped() && !(ends[0]..=ends[1]).contains(&line.fraction(worst.1.t));
                let cause = match self.cause(worst) {
                    _ if beyond => Cause::Past,
                    Cause::Stiff if miss(worst) < EXACT * line.extent => Cause::Exact,
                    cause => cause,
                };
                far.entry(cause).or_default().push((miss(worst), place));
            }
            let normals = &report["curves"][line.name]["normals"];
            if normals["mean_deg"].as_f64() > normals["tolerance_deg"].as_f64() {
                let control = normals["control"].as_str().unwrap_or_default();
                turned.push(format!("{} at {control}", line.name));
            }
        }
        let mut misses = clashes(conflicts);
        misses.extend(far.into_iter().map(|(cause, mut places)| {
            places.sort_by(|a, b| b.0.total_cmp(&a.0));
            let most = places[0].0;
            let names = places.into_iter().map(|place| place.1).collect();
            (
                most,
                format!("the surface does not reach {}: {}", list(names), cause.advice()),
            )
        }));
        misses.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut warnings: Vec<_> = misses.into_iter().map(|m| m.1).collect();
        if !turned.is_empty() {
            warnings.push(format!(
                "the surface does not turn to the normals of {}; lower normal_tolerance_deg to turn it harder, or check them against the curves beside",
                list(turned)
            ));
        }
        warnings
    }

    /// Cage faces where the surface passes through itself, or else turns back onto itself, and a word about them.
    fn folded(&self, look: &Look) -> Result<(BTreeSet<usize>, Option<String>), String> {
        let Look { grid, x, tracks, .. } = look;
        let positions = grid.surface.positions(x);
        let crossed = self.crossed(&grid.surface, &positions, &self.folds(&grid.surface, &positions, 0.))?;
        let least = if self.lines.is_empty() { 0. } else { BACK };
        let turned_back = self.folds(&grid.surface, &positions, least);
        let through = !crossed.is_empty();
        let folded = if through { crossed } else { turned_back };
        let word = (!folded.is_empty()).then(|| {
            let beside = self.beside_faces(&folded, tracks, x);
            if self.lines.is_empty() {
                "the surface folds over at folded_face_ids; start closer to the target".into()
            } else if through {
                format!("the surface passes through itself at folded_face_ids, beside {beside}; check the start of the curves around it, or add one that guides those faces")
            } else {
                format!("the surface turns back onto itself at folded_face_ids, beside {beside}, without passing through; closed lips and lids do that and are fine, elsewhere it is a fold: look there")
            }
        });
        Ok((folded, word))
    }

    /// Curves whose place on the start may be a wrong one: drawn beside it, far from it, or jumping over it.
    fn guesses(&self, sites: &[Site], near: &[DVec3]) -> Vec<String> {
        let mut far = vec![0_f64; self.lines.len()];
        let mut jumps = BTreeMap::<usize, f64>::new();
        for (k, site) in sites.iter().enumerate() {
            let line = &self.lines[site.line];
            // Past a border there is no nearer place to find.
            if !site.border || !matches!(line.start, Start::Nearest) {
                far[site.line] = far[site.line].max(site.off);
            }
            let next = sites.get(k + 1).filter(|next| next.line == site.line);
            if let (Start::Nearest, Some(next)) = (&line.start, next) {
                let step = (next.home - site.home) * line.length();
                let [p, q] = [site, next].map(|site| apply(&site.row, near));
                if p.distance(q) > JUMP * step {
                    jumps.entry(site.line).or_insert(site.home);
                }
            }
        }
        let mut out = Vec::new();
        for (drawn, limit, advice) in [
            (
                true,
                self.edge / 2.,
                "the start of these curves does not lie on the cage: LIST; draw it on the start cage, not on the reference, or give cage points",
            ),
            (
                false,
                self.edge * self.whole.size,
                "nothing says where these curves lie on the start, and the nearest place is far enough away to be a wrong one: LIST; give each a start, or name the cage edges it follows region/<name>",
            ),
        ] {
            let mut found: Vec<_> = far
                .iter()
                .zip(&self.lines)
                .filter(|(gap, line)| **gap > limit && matches!(line.start, Start::Drawn(..)) == drawn)
                .collect();
            found.sort_by(|a, b| b.0.total_cmp(a.0));
            if !found.is_empty() {
                let names = found
                    .iter()
                    .map(|(gap, line)| format!("{} ({})", line.name, about(**gap)));
                out.push(advice.replace("LIST", &list(names.collect())));
            }
        }
        if !jumps.is_empty() {
            let at = |(i, home): (usize, f64)| {
                let line = &self.lines[i];
                format!("{} at {}", line.name, line.control(line.parameter(home)))
            };
            out.push(format!(
                "the place on the start jumps along {}, because two parts of it are as near, as on a thin part; give each a start",
                list(jumps.into_iter().map(at).collect())
            ));
        }
        out
    }

    /// What a mirrored pull cannot keep: curves for the other side, or two sides that differ.
    fn sides(&self, tracks: &[Track]) -> Vec<String> {
        let Some(twins) = &self.twins else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let start = |t: &(DVec3, Mark, &Site)| apply(&t.2.row, &self.cage.positions);
        let across: Vec<_> = self
            .lines
            .iter()
            .zip(tracks)
            .filter(|(line, track)| {
                let count = track.len() as f64;
                let from = track.iter().map(|t| start(t).x).sum::<f64>() / count;
                let to = track.iter().map(|t| line.station(t.2.home).x).sum::<f64>() / count;
                from * to < 0. && from.abs() > self.edge / 2. && to.abs() > self.edge * self.whole.size / 2.
            })
            .map(|(line, _)| line.name.to_owned())
            .collect();
        if !across.is_empty() {
            out.push(format!(
                "the curve lies on the other side of x = 0 than its start: {}; give both on one side, mirror pulls the other",
                list(across)
            ));
        }
        let mut found = Vec::new();
        // A line in the plane is its own image, and has its own word where it leaves it.
        let off: Vec<_> = (0..tracks.len())
            .filter(|&i| tracks[i].iter().any(|t| self.beside(start(t))))
            .collect();
        for (k, &i) in off.iter().enumerate() {
            for &j in &off[k..] {
                let [one, two] = [&tracks[i], &tracks[j]];
                let path: Vec<_> = two.iter().map(|t| flip(start(t))).collect();
                let on = |t: &(DVec3, Mark, &Site)| {
                    let p = start(t);
                    path.windows(2)
                        .any(|e| (e[0] + project_segment(p - e[0], e[1] - e[0])).distance(p) < self.edge * NEXT)
                };
                // Most of a line on the image of the other, not just a crossing.
                let checks = [&one[0], &one[one.len() / 3], &one[one.len() / 2], &one[one.len() - 1]];
                if checks.iter().filter(|t| on(t)).count() < 3 {
                    continue;
                }
                let gaps = one.iter().filter(|t| on(t)).map(|t| {
                    let p = self.lines[i].station(t.2.home);
                    let gap = flip(self.lines[j].closest(flip(p)).0).distance(p);
                    (gap / t.2.tolerance, gap, self.lines[i].control(t.1.t))
                });
                if let Some((times, gap, control)) = gaps.max_by(|a, b| a.0.total_cmp(&b.0))
                    && times > 2.
                {
                    let names = if i == j {
                        format!("{} is not the same on both sides of x = 0", self.lines[i].name)
                    } else {
                        format!(
                            "{} and {} are not mirror images",
                            self.lines[i].name, self.lines[j].name
                        )
                    };
                    found.push((gap, format!("{names} ({} at {control})", about(gap))));
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        if !found.is_empty() {
            out.push(format!(
                "mirror gives both sides one shape in between: {}; give one side only, or pull without mirror",
                list(found.into_iter().map(|f| f.1).collect())
            ));
        }
        let sharp = &self.cage.sharp.edges;
        let lone = sharp.iter().find(|&(&(a, b), value)| {
            let other = sharp.get(&edge_key(twins.of(a), twins.of(b)));
            other.is_none_or(|other| (other - value).abs() > 0.)
        });
        if let Some((&(a, b), _)) = lone {
            out.push(format!(
                "the creases of the cage are not the same on both sides of x = 0, so the surface is not either: the edge from point {} to {} has another crease than its image; run topology.crease on both sides",
                self.cage.point_ids[a], self.cage.point_ids[b]
            ));
        }
        out
    }

    /// A word about how the start moved as a whole, where that is a lot.
    fn whole(&self) -> Option<String> {
        let (size, angle) = (self.whole.size, self.whole.angle());
        let given = self.settings.size.is_some();
        let scaled = !given && !(1. / MUCH..=MUCH).contains(&size);
        if !scaled && angle < TURNED {
            return None;
        }
        let mut moves = Vec::new();
        if scaled {
            moves.push(format!("brought to {size:.2} times its size"));
        }
        if angle >= TURNED {
            moves.push(format!("turned by {angle:.0} degrees"));
        }
        let keep = if scaled { ", or keep its size with size=1" } else { "" };
        Some(format!(
            "the whole start was {} to fit the curves; if that is wrong, check their units and starts{keep}",
            moves.join(" and ")
        ))
    }

    /// Parts that no curve decides and that still went along with a pull on a part of the cage.
    fn dragged(&self, report: &Value) -> Option<String> {
        let most = report["loose"]
            .as_array()?
            .iter()
            .filter(|place| place["far_m"].as_f64() > Some(FAR * self.edge))
            .filter_map(|place| place["moved_m"].as_f64())
            .fold(0., f64::max);
        (self.whole.kept.is_some() && !self.settings.held() && most > self.edge / 2.).then(|| {
            format!(
                "the curves only cover a part of the start, and the rest went along, by up to {}; to change a part of a finished cage give reach_m, to move all of it give curves for the rest",
                about(most)
            )
        })
    }

    /// How the start moved as a whole before the pull.
    pub(super) fn moved(&self) -> Value {
        let start = &self.cage.positions;
        let middle = start.iter().sum::<DVec3>() / start.len() as f64;
        let shift = float(self.whole.apply(middle) - middle);
        let mut whole = json!({"size":self.whole.size,"turn_deg":self.whole.angle(),"shift_m":shift});
        if let Some(why) = self.whole.kept {
            whole["kept"] = json!(why);
        }
        whole
    }

    /// A pull that ended before the surface came to rest.
    fn unsettled(&self, report: &Value, history: &[Value]) -> Option<String> {
        let last = history.last()?;
        let step = last["max_steps_m"].as_array()?.last()?.as_f64()?;
        let curves = report["curves"].as_object()?.values();
        let tightest = curves
            .filter_map(|curve| curve["tolerance_m"].as_f64())
            .fold(f64::INFINITY, f64::min);
        (self.targets.is_empty() && last["settled"] == false && step > tightest).then(|| {
            format!(
                "the pull ended after its last step while points still moved by {}; give the stage more iterations",
                about(step)
            )
        })
    }

    /// Curves that make a V with their mirror image where their line on the start does not.
    fn corners(&self, look: &Look) -> Result<Value, String> {
        let (now, before) = (look.view()?, View::new(&look.grid.surface, &self.cage.positions)?);
        let mut found = Vec::new();
        for (line, track) in self.lines.iter().zip(&look.tracks) {
            let first = [&track[0], &track[1]];
            let last = [&track[track.len() - 1], &track[track.len() - 2]];
            for [(_, mark, end), (_, next, inner)] in [first, last] {
                let [p, q] = [end, inner].map(|site| apply(&site.row, &self.cage.positions));
                if self.twins.is_none() || self.beside(p) || !self.beside(q) {
                    continue;
                }
                let turn = v_shape(mark.point, next.point, now);
                if turn > v_shape(p, q, &before) + line.normal_tolerance_deg() {
                    found.push((turn, line.name, line.control(mark.t)));
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(found
            .into_iter()
            .map(|(turn, curve, control)| json!({"curve":curve,"control":control,"deg":turn}))
            .collect())
    }

    /// How many times longer than on the start, as a whole brought to its curves, an edge of the cage became.
    fn times(&self, (a, b): (usize, usize), x: &[DVec3]) -> f64 {
        x[a].distance(x[b]) / self.rest[a].distance(self.rest[b]).max(f64::MIN_POSITIVE)
    }

    /// The curve on the surface nearest to a place.
    fn nearest(&self, tracks: &[Track], p: DVec3) -> Option<&str> {
        let gap = |track: &Track| track.iter().map(|t| t.0.distance(p)).fold(f64::INFINITY, f64::min);
        let near = self.lines.iter().zip(tracks);
        near.min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
            .map(|(line, _)| line.name)
    }

    /// The edges of the cage that became the most shorter and longer than on the start.
    fn strain(&self, tracks: &[Track], x: &[DVec3]) -> Value {
        let twin = |i: usize| self.twins.as_ref().map_or(i, |twins| twins.of(i));
        let least = self.edge * self.whole.size / 100.;
        let mut edges: Vec<_> = self
            .cage
            .edges()
            .into_iter()
            .filter(|&(a, b)| (a, b) <= edge_key(twin(a), twin(b)) && self.rest[a].distance(self.rest[b]) > least)
            .collect();
        edges.sort_by(|&a, &b| self.times(a, x).total_cmp(&self.times(b, x)));
        let middle = |(a, b): (usize, usize)| (x[a] + x[b]) / 2.;
        let pick = |edges: &mut dyn Iterator<Item = (usize, usize)>| -> Value {
            let mut picked = Vec::<(usize, usize)>::new();
            for edge in edges {
                let apart = |&other: &(usize, usize)| {
                    middle(other).distance(middle(edge)) > REACH * self.edge * self.whole.size
                };
                if picked.len() < PLACES && picked.iter().all(apart) {
                    picked.push(edge);
                }
            }
            let place = |&(a, b): &(usize, usize)| {
                json!({"times":self.times((a, b), x),"at_m":float(middle((a, b))),
                    "point_ids":[self.cage.point_ids[a], self.cage.point_ids[b]],"nearest":self.nearest(tracks, middle((a, b)))})
            };
            picked.iter().map(place).collect()
        };
        json!({"shortest":pick(&mut edges.iter().copied()),"longest":pick(&mut edges.iter().rev().copied())})
    }

    /// Curves along which points of the cage pile up. The surface wrinkles across them however well it follows.
    fn crowded(&self, tracks: &[Track], x: &[DVec3]) -> Option<String> {
        let mut found: Vec<_> = self
            .lines
            .iter()
            .zip(tracks)
            .filter_map(|(line, track)| {
                let chain = line.cage_chain()?;
                let stride = (track.len() - 1) / (chain.len() - 1);
                let (k, times) = chain
                    .windows(2)
                    .map(|e| self.times((e[0], e[1]), x))
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                let place = format!(
                    "{} at {} ({times:.2} times)",
                    line.name,
                    line.control(track[k * stride].1.t)
                );
                (times < CROWDED).then_some((times, place))
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let names = found.into_iter().map(|place| place.1).collect::<Vec<_>>();
        (!names.is_empty()).then(|| {
            format!(
                "points of the cage crowd together along {} their distance on the start, which wrinkles the surface: the curves that cross it there leave them no room; move one, or say with at which point goes to which control",
                list(names)
            )
        })
    }

    /// Way over the start from each control to what decides its place: a curve, or a face that follows the target.
    pub(super) fn undecided(&self, sites: &[Site]) -> Vec<f64> {
        let mut far = self.distances(sites);
        for (face, &patch) in self.cage.faces.iter().zip(&self.owner) {
            if self.patches[patch].weight > 0. {
                for &i in face {
                    far[i] = 0.;
                }
            }
        }
        far
    }

    /// Places off the curves, the furthest first: those that nothing but the shape of the start decides, and those that
    /// the pull moved the most.
    fn loose(&self, sites: &[Site], tracks: &[Track], x: &[DVec3]) -> Value {
        let far = self.undecided(sites);
        let moved: Vec<_> = x.iter().zip(&self.rest).map(|(p, q)| p.distance(*q)).collect();
        let off = |least: f64| {
            let far = &far;
            (0..far.len())
                .filter(move |&i| far[i].is_finite() && far[i] > least && self.free[i] != DMat3::ZERO)
                .filter(|&i| self.twins.as_ref().is_none_or(|twins| i <= twins.of(i)))
                .collect::<Vec<_>>()
        };
        let mut picked = self.first(off(FAR * self.edge), &far, |i| far[i]);
        picked.extend(self.first(off(self.edge), &moved, |_| FAR * self.edge));
        picked.sort_by(|&a, &b| far[b].total_cmp(&far[a]).then(a.cmp(&b)));
        picked.dedup();
        let place = |&i: &usize| json!({"at_m":float(x[i]),"far_m":far[i],"moved_m":moved[i],"nearest":self.nearest(tracks, x[i])});
        picked.iter().map(place).collect()
    }

    /// The first controls by `rank`, each further from the ones before it than the `room` they take.
    fn first(&self, mut order: Vec<usize>, rank: &[f64], room: impl Fn(usize) -> f64) -> Vec<usize> {
        let start = &self.cage.positions;
        order.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]));
        let mut picked = Vec::<usize>::new();
        for i in order {
            if picked.len() < PLACES && picked.iter().all(|&j| start[i].distance(start[j]) > room(j)) {
                picked.push(i);
            }
        }
        picked
    }

    /// Why the surface stays away from a curve at a place.
    fn cause(&self, (p, mark, site): &(DVec3, Mark, &Site)) -> Cause {
        let gap = mark.point - *p;
        let free: f64 = site
            .row
            .iter()
            .map(|&(j, w)| w * (self.free[j] * gap).length() / gap.length())
            .sum();
        let middle = apply(&site.row, &self.cage.positions);
        if free < FREE {
            Cause::Held
        } else if self.twins.is_some() && !self.beside(middle) && gap.x.abs() > FREE * gap.length() {
            Cause::Off
        } else if site.border {
            Cause::Past
        } else {
            Cause::Stiff
        }
    }

    /// Places where two curves pass over the same spot of the start, or of the surface where one has no start, and miss
    /// each other by more than both tolerances. Curves that meet there agree, however far the surface stays from either.
    fn conflicts(&self, look: &Look) -> Result<Vec<Conflict<'_>>, String> {
        let tracks = &look.tracks;
        let near = self.edge / f64::from(1_u32 << look.grid.level);
        let mut found = Vec::new();
        // Two chains only meet in a cage point, which cannot lie on both curves.
        let start = &self.cage.positions;
        let mut shared = BTreeMap::<_, Vec<(usize, &Mark, f64)>>::new();
        for (i, track) in tracks.iter().enumerate() {
            for (_, mark, site) in track.iter().filter(|_| matches!(self.lines[i].start, Start::Chain(_))) {
                let place = apply(&site.row, start).to_array().map(f64::to_bits);
                shared.entry(place).or_default().push((i, mark, site.tolerance));
            }
        }
        for lines in shared.values() {
            for (k, &(i, mark, own)) in lines.iter().enumerate() {
                for &(j, _, other) in lines[k + 1..].iter().filter(|other| other.0 != i) {
                    let (apart, meeting) = self.meet([i, j], mark);
                    found.push((
                        [i, j],
                        Conflict {
                            gap: apart.length(),
                            ..meeting
                        },
                        own + other,
                    ));
                }
            }
        }
        // Elsewhere curves may lie side by side on the surface, and only the height between them keeps it from both.
        for (i, a) in tracks.iter().enumerate() {
            for (j, b) in tracks.iter().enumerate().skip(i + 1) {
                let kinds = [i, j].map(|i| &self.lines[i].start);
                if kinds.iter().all(|start| matches!(start, Start::Chain(_))) {
                    continue;
                }
                let guessed = kinds.iter().any(|start| matches!(start, Start::Nearest));
                let place = |t: &(DVec3, Mark, &Site)| if guessed { t.0 } else { apply(&t.2.row, start) };
                let path: Vec<_> = b.iter().map(place).collect();
                let near = |p: DVec3, k: usize| {
                    (path[k] + project_segment(p - path[k], path[k + 1] - path[k])).distance(p) < near
                };
                for t in a {
                    let p = place(t);
                    // The two sides of a thin wall are near in space only.
                    let on = |k: usize| near(p, k) && self.neighbors(&t.2.row, &b[k].2.row);
                    if let Some(k) = (0..path.len() - 1).find(|&k| on(k)) {
                        let (apart, meeting) = self.meet([i, j], &t.1);
                        let height = apart.dot(look.view()?.normal(meeting.at)).abs();
                        let both = t.2.tolerance + b[k].2.tolerance;
                        found.push(([i, j], Conflict { gap: height, ..meeting }, both));
                    }
                }
            }
        }
        found.retain(|(_, c, both)| c.gap > *both);
        found.sort_by(|a, b| b.1.gap.total_cmp(&a.1.gap));
        let mut seen = BTreeSet::new();
        found.retain(|(pair, ..)| seen.insert(*pair));
        Ok(found.into_iter().map(|(_, conflict, _)| conflict).collect())
    }

    /// Whether two places are in the same part of the cage: the controls nearest to them share a face.
    fn neighbors(&self, one: &Row, two: &Row) -> bool {
        let [a, b] = [one, two].map(|row| row.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|k| k.0));
        let has = |face: &Vec<usize>, i: Option<usize>| i.is_some_and(|i| face.contains(&i));
        a == b || self.cage.faces.iter().any(|face| has(face, a) && has(face, b))
    }

    /// The shortest way between two curves around a place on the first.
    fn meet(&self, pair: [usize; 2], mark: &Mark) -> (DVec3, Conflict<'_>) {
        let [one, two] = pair.map(|i| &self.lines[i]);
        let (own, other) = one.meet(two, mark.t);
        let curves = [(one.name, one.control(own.t)), (two.name, two.control(other.t))];
        let at = (own.point + other.point) / 2.;
        let extent = one.extent.max(two.extent);
        (
            own.point - other.point,
            Conflict {
                curves,
                gap: 0.,
                at,
                extent,
            },
        )
    }

    /// Cage faces where the surface turns by more than the angle with cosine `least` from one small face to the next, and
    /// the start did not.
    fn folds(&self, surface: &Surface, positions: &[DVec3], least: f64) -> BTreeSet<usize> {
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
                .map(|f| (p[f[2]] - p[f[0]]).cross(p[f[3]] - p[f[1]]).normalize_or_zero())
                .collect();
            edges
                .values()
                .filter_map(|e| <[usize; 2]>::try_from(&e[..]).ok())
                .filter(|&[a, b]| normals[a].dot(normals[b]) < least)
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

    /// Those of the folded cage faces that pass through a face near them. The others may just be sharp.
    fn crossed(
        &self,
        surface: &Surface,
        positions: &[DVec3],
        folded: &BTreeSet<usize>,
    ) -> Result<BTreeSet<usize>, String> {
        let corners: BTreeSet<_> = folded.iter().flat_map(|&f| &self.cage.faces[f]).collect();
        let near: Vec<_> = self
            .cage
            .faces
            .iter()
            .map(|f| f.iter().any(|i| corners.contains(i)))
            .collect();
        let (triangles, parents): (Vec<_>, Vec<_>) = surface
            .triangles()?
            .into_iter()
            .enumerate()
            .map(|(k, triangle)| (triangle, surface.parents[k / 2]))
            .filter(|&(_, parent)| near[parent])
            .unzip();
        let points: Vec<_> = positions.iter().map(|&p| float(p)).collect();
        let hits = intersect::surface(&points, &triangles).map(|s| intersect::self_intersecting_faces(&s, 0.));
        Ok(hits
            .into_iter()
            .flat_map(|hits| hits.crossing)
            .flatten()
            .map(|k| parents[k as usize])
            .collect())
    }

    /// Curves beside these cage faces.
    fn beside_faces(&self, faces: &BTreeSet<usize>, tracks: &[Track], x: &[DVec3]) -> String {
        let mut names = BTreeSet::new();
        for &f in faces {
            let corners = &self.cage.faces[f];
            let middle = corners.iter().map(|&i| x[i]).sum::<DVec3>() / corners.len() as f64;
            names.extend(self.nearest(tracks, middle).map(str::to_owned));
        }
        list(names.into_iter().collect())
    }
}

/// Degrees that a line from `p` on x = 0 to `q` turns, within a surface, into its mirror image. Turning with the surface,
/// as over a ridge, is no V.
fn v_shape(p: DVec3, q: DVec3, surface: &View) -> f64 {
    let up = surface.normal(p).cross(DVec3::X).normalize_or_zero();
    let way = q - p;
    2. * way.dot(up).abs().atan2(way.x.abs()).to_degrees()
}

/// Some of the names, in the order given.
fn list(mut names: Vec<String>) -> String {
    let more = names.len() > NAMED;
    names.truncate(NAMED);
    names.join(", ") + if more { " and others" } else { "" }
}

/// A distance in one digit, so that a warning stays the same until what it is about changes.
fn about(m: f64) -> String {
    let mm = m * f64::from(kata_model::MM_PER_M);
    let digit = 10_f64.powf(mm.max(f64::MIN_POSITIVE).log10().floor());
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let places = (-digit.log10()).max(0.).round() as usize;
    format!("about {:.places$} mm", (mm / digit).round() * digit)
}

/// What to do about curves that miss each other. Where they do by less than anyone draws to, no curve is wrong, and
/// the cage is fine enough to show it.
fn clashes(conflicts: &[Conflict]) -> Vec<(f64, String)> {
    let (small, large): (Vec<_>, Vec<_>) = conflicts.iter().partition(|c| c.gap < EXACT * c.extent);
    let mut out = blame(large);
    if let [most, ..] = small[..] {
        let count = if small.len() == 1 {
            "2 curves cross".into()
        } else {
            format!("curves cross at {} places", small.len())
        };
        out.push((
            most.gap,
            format!(
                "{count} without meeting, but by no more than {}, as at {} of {}: raise tolerance_m to that, and the surface goes smoothly between them",
                about(most.gap),
                most.curves[0].1,
                most.curves[0].0
            ),
        ));
    }
    out
}

/// One warning for each curve that explains the most conflicts, with the largest gap it explains.
fn blame(conflicts: Vec<&Conflict>) -> Vec<(f64, String)> {
    let mut left = conflicts;
    let mut out = Vec::new();
    while !left.is_empty() {
        let mut count = BTreeMap::<&str, (usize, f64)>::new();
        for conflict in &left {
            for (name, _) in conflict.curves {
                let entry = count.entry(name).or_default();
                *entry = (entry.0 + 1, entry.1 + conflict.gap);
            }
        }
        let most = count
            .iter()
            .max_by(|a, b| a.1.0.cmp(&b.1.0).then(a.1.1.total_cmp(&b.1.1)));
        let name = *most.expect("a conflict has curves").0;
        let (own, rest): (Vec<_>, Vec<_>) = left.into_iter().partition(|c| c.curves.iter().any(|c| c.0 == name));
        left = rest;
        let gap = own[0].gap;
        let [(_, mine), other] = own[0].sides(name);
        out.push((
            gap,
            if own.len() == 1 {
                format!(
                    "{name} and {} cross on the surface but are {} apart, at {mine} and {}; move one until they meet",
                    other.0,
                    about(gap),
                    other.1
                )
            } else {
                let others = own.iter().map(|c| c.sides(name)[1].0.to_owned()).collect();
                format!(
                    "{name} misses {} curves that it crosses on the surface, by up to {} at {mine}: {}; look at {name} first",
                    own.len(),
                    about(gap),
                    list(others)
                )
            },
        ));
    }
    out
}

fn miss((p, mark, _): &(DVec3, Mark, &Site)) -> f64 {
    p.distance(mark.point)
}

/// A miss as a part of what is allowed there.
fn over(place: &(DVec3, Mark, &Site)) -> f64 {
    miss(place) / place.2.tolerance
}

/// Where a curve is furthest beyond its tolerance.
fn furthest<'t, 's>(track: &'t Track<'s>) -> &'t (DVec3, Mark, &'s Site) {
    track
        .iter()
        .max_by(|a, b| over(a).total_cmp(&over(b)))
        .expect("a curve has sites")
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// Why the surface stays away from a curve.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Cause {
    Held,
    Off,
    Past,
    Stiff,
    Exact,
}

impl Cause {
    const fn advice(&self) -> &'static str {
        match self {
            Self::Held => "fixed, slides or reach_m holds the cage there; free those points or raise reach_m",
            Self::Off => "the mirror image pulls that point the other way; put it on x = 0",
            Self::Past => {
                "the curve goes on past the border of the cage or the end of its start; shorten it, or make the start as long"
            }
            Self::Exact => {
                "the curves there may not agree closer than that, or the cage has too few faces; raise tolerance_m, or add an edge loop"
            }
            Self::Stiff => {
                "other curves, or too few cage faces, hold it back there; look at that place, then correct a curve or add an edge loop"
            }
        }
    }
}

struct Conflict<'a> {
    /// Name of each curve, and its control nearest to the place.
    curves: [(&'a str, &'a str); 2],
    gap: f64,
    at: DVec3,
    /// Extent of the larger curve.
    extent: f64,
}

impl<'a> Conflict<'a> {
    fn json(&self) -> Value {
        json!({"curves":self.curves.map(|c| c.0),"controls":self.curves.map(|c| c.1),"gap_m":self.gap,"at_m":float(self.at)})
    }

    /// The control of the named curve, and the other curve with its control.
    fn sides(&self, name: &str) -> [(&'a str, &'a str); 2] {
        let [a, b] = self.curves;
        if a.0 == name { [a, b] } else { [b, a] }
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
