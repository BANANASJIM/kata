use glam::{DMat3, DVec3};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::cell::{LazyCell, OnceCell};
use std::collections::{BTreeMap, BTreeSet};

use super::crossings::{Crossing, crossings, region};
use super::{
    Edge, Goal, Grid, MIDDLE, Row, Site,
    against::{Against, OffTargetCurve},
    apply, float,
    held::{Course, Leg, Stops},
    lines::{Line, Mark, Start, View},
    meets::Mode,
    twins::flip,
};
use crate::subd::{Surface, Topology, curve::project_segment};
use crate::topology::edge_key;

/// How many names one warning gives, and how many places far from every curve a report has.
const NAMED: usize = 4;
pub(super) const PLACES: usize = 3;
/// Mean edges of the cage beyond which a place counts as far from every curve.
pub(super) const FAR: f64 = 3.;
/// Share of the pull that reaches the cage where nothing holds it, less a little for points far to the side.
const FREE: f64 = 0.9;
/// Cosine of a turn that lays a surface back onto itself. A sharp edge turns less.
pub(super) const BACK: f64 = -0.9;
/// How a warning about a curve or point that the surface stays away from begins.
pub(super) const SHORT: &str = "the surface does not reach";
/// Multiple of its tolerance beyond which a curve is worth a word.
pub(super) const OVER: f64 = 1.25;
/// Part of their distance on the start at which points crowd together along a curve.
pub(super) const CROWDED: f64 = 0.2;
/// Times larger or smaller beyond which the size of the start rather says that the units differ.
const MUCH: f64 = 3.;
/// The same for one curve against the others.
const OTHER_UNIT: f64 = 20.;
/// Degrees of a turn of the whole start that may as well come from curves at the wrong places.
const TURNED: f64 = 60.;
/// Times the step along a curve that its place on the surface may move between two neighbors.
const JUMP: f64 = 4.;
/// Part of its own extent to which a curve can be meant.
const EXACT: f64 = 0.01;
/// Part of a cage edge within which a line on the start runs along the image of another.
const NEXT: f64 = 0.1;
/// Bend in degrees next to which a wave on a plain surface counts in full, and the part of the bend of the start from
/// which a wave is worth a look.
const PLAIN_DEG: f64 = 6.;
const WAVE: f64 = 0.1;
/// Steps of the cage between places whose bends are compared, for dents and for wider bumps.
const SPANS: [usize; 3] = [1, 2, 4];
/// Edges of the cage, and part of the way to the next control, by which a control has to stand out of line.
const OUT_OF_LINE: f64 = 0.6;
const STEEP: f64 = 0.25;
/// Part of that by which those beside it then stand out the other way.
const ALONE: f64 = 0.1;
/// Tolerances from the line on which a curve should end beyond which it ends somewhere else.
const ASTRAY: f64 = 3.;
/// Cage edges around a place where curves miss each other in which the surface gives way to both.
const REACH: f64 = 3.;

/// How the start and the surface bend at a control along a line of the cage.
pub(super) struct Bend {
    pub(super) was: f64,
    pub(super) more: f64,
    /// The controls to both sides, each after the one before it on the way there.
    ends: [[usize; 2]; 2],
}

/// By a neighbor of a control and the control, for the line that comes from there.
pub(super) type Bends = BTreeMap<[usize; 2], Bend>;

/// Places on the surface along one curve, with the place of the curve each belongs to.
pub(super) type Track<'a> = Vec<(DVec3, Mark, &'a Site)>;

/// The surface at given controls, with the places of the curves on it.
pub(super) struct Look<'a> {
    pub(super) grid: &'a Grid,
    pub(super) sites: &'a [Site],
    pub(super) x: &'a [DVec3],
    /// Large on a dense cage, and few questions need it.
    view: OnceCell<View<'a>>,
    against: OnceCell<Against>,
    off_target: OnceCell<Vec<OffTargetCurve>>,
    cage_crossings: OnceCell<Vec<Crossing>>,
    pub(super) tracks: Vec<Track<'a>>,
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
            against: OnceCell::new(),
            off_target: OnceCell::new(),
            cage_crossings: OnceCell::new(),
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

    pub(super) fn against(&self, goal: &Goal) -> Result<&Against, String> {
        if let Some(against) = self.against.get() {
            return Ok(against);
        }
        let against = goal.against(self.grid, self.x)?;
        Ok(self.against.get_or_init(|| against))
    }

    pub(super) fn cage_crossings(&self, goal: &Goal) -> Result<&[Crossing], String> {
        if let Some(found) = self.cage_crossings.get() {
            return Ok(found);
        }
        let found = goal.cage_crossings(self)?;
        Ok(self.cage_crossings.get_or_init(|| found))
    }

    pub(super) fn off_target_curves(&self, goal: &Goal) -> Result<&[OffTargetCurve], String> {
        if let Some(found) = self.off_target.get() {
            return Ok(found);
        }
        let found = goal.off_target_curves(self)?;
        Ok(self.off_target.get_or_init(|| found))
    }
}

impl Goal<'_> {
    pub(super) fn audit(&self, look: &Look, target: Option<&Mesh>) -> Result<Value, String> {
        let Look { grid, x, .. } = *look;
        let mut report = json!({"curves":self.curves(look)});
        if !self.point_goals.is_empty() {
            report["points"] = self.points_report(look);
        }
        if !self.settings.meets.is_empty() {
            report["meets"] = self.meets_report(grid, x);
        }
        if let Some(target) = target {
            let regions = self.compared(look)?;
            for (key, value) in regions.as_object().expect("a report") {
                report[key] = value.clone();
            }
            if let Some(check) = &self.settings.coverage {
                report["coverage"] = check.audit(target, self.cage, &grid.surface, x)?;
            }
        }
        Ok(report)
    }

    /// How far chosen cage points' limit positions stay from their goals.
    fn points_report(&self, look: &Look) -> Value {
        let mut entries: Vec<_> = self
            .point_goals
            .iter()
            .map(|pg| {
                let p = apply(&look.grid.surface.rows[pg.control], look.x);
                let miss = p.distance(pg.goal);
                (pg, p, miss)
            })
            .collect();
        entries.sort_by(|a, b| b.2.total_cmp(&a.2));
        let (worst_pg, worst_p, worst_miss) = entries[0];
        let mean_m = entries.iter().map(|e| e.2).sum::<f64>() / entries.len() as f64;
        let mut out = json!({
            "count": entries.len(),
            "max_m": worst_miss,
            "mean_m": mean_m,
            "worst_point_id": self.cage.point_ids[worst_pg.control],
            "at_m": float(worst_p),
            "tolerance_m": worst_pg.tolerance,
        });
        if self.settings.details {
            let list: Vec<_> = entries
                .into_iter()
                .map(|(pg, p, miss)| {
                    json!({
                        "point_id": self.cage.point_ids[pg.control],
                        "miss_m": miss,
                        "at_m": float(p),
                        "goal_m": float(pg.goal),
                        "tolerance_m": pg.tolerance,
                    })
                })
                .collect();
            out["misses"] = json!(list);
        }
        out
    }

    /// Whether a place has its own word. The other side of a mirrored cage says the same.
    pub(super) fn counts(&self, p: DVec3) -> bool {
        self.twins.is_none() || p.x >= -self.edge * MIDDLE
    }

    pub(super) fn whereabouts(&self, p: DVec3) -> String {
        whereabouts(p, self.edge * self.whole.size)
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
                .filter(|t| view.is_none() && t.2.counts())
                .map(|t| (t.0, t.1, t.2))
                .collect();
            let here = |mark: &Mark| {
                let s = line.fraction(mark.t);
                let away = |t: &&(DVec3, Mark, &Site)| (t.2.home - s).abs();
                let nearest = track.iter().min_by(|a, b| away(a).total_cmp(&away(b)));
                nearest.is_some_and(|t| t.2.counts())
            };
            all.extend(line.marks().filter(here).map(|mark| {
                let c = mark.point;
                let (k, on) = passes(&path, c);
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
                    "control":line.control(mark.t),"at_m":float(*p),"start":match line.start {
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
                    stats["t"] = json!(mark.t);
                    stats["worst"] = self.worst(&site.row, *p, mark.point);
                }
                (over(furthest(full)), line.name.to_owned(), stats)
            })
            .collect();
        named.sort_by(|a, b| b.0.total_cmp(&a.0));
        Value::Object(named.into_iter().map(|(_, name, stats)| (name, stats)).collect())
    }

    pub(super) fn worst(&self, row: &Row, p: DVec3, goal: DVec3) -> Value {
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
    /// on which curves without a start found their places, and `course` is how the pull went.
    pub(super) fn review(
        &self,
        look: &Look,
        near: &[DVec3],
        course: &Course,
        report: &mut Value,
    ) -> Result<(), String> {
        let Look { sites, x, tracks, .. } = look;
        let conflicts = self.conflicts(look)?;
        let positions = look.grid.surface.positions(x);
        let bends = self.bends(look, &positions)?;
        let crossings = self.crossings(look, &positions)?;
        let cage_crossings = look.cage_crossings(self)?;
        let (folded, word) = self.folded(look, &crossings);
        let mut warnings = self.guesses(sites, near);
        if let Some(word) = self.units(tracks) {
            // Everything else follows that curve, and the others look wrong for it.
            warnings.push(word);
        } else {
            let (words, explained) = self.ends(look);
            warnings.extend(words);
            warnings.extend(self.astray(look));
            warnings.extend(self.sides(tracks));
            warnings.extend(self.whole());
            if let Some(word) = self.strangers(look)? {
                warnings.push(word);
            } else {
                warnings.extend(self.slip_warnings(look));
                warnings.extend(self.parted_warning(x));
                let off_target = look.off_target_curves(self)?;
                warnings.extend(self.off_target_warning(off_target));
                let missed = self.missed(look, &conflicts, &explained, report, course);
                let (short, off) = self.apart(look, course)?;
                let point_miss = report
                    .get("points")
                    .and_then(|points| points["max_m"].as_f64())
                    .unwrap_or_default();
                let miss = tracks.iter().flatten().map(miss).fold(point_miss, f64::max);
                let [first, second] = if off > miss { [short, missed] } else { [missed, short] };
                warnings.extend(first.into_iter().chain(second));
                warnings.extend(self.ridges(look, &bends[0])?);
            }
        }
        let broken = crossings
            .iter()
            .chain(cage_crossings)
            .filter(|c| !c.on_start)
            .flat_map(|c| &c.faces)
            .chain(&folded);
        warnings.extend(self.swapped(look, &broken.copied().collect()));
        warnings.extend(self.crowded(tracks, x));
        warnings.extend(self.bunched(tracks, x));
        if let Some(meets) = report["meets"].as_array() {
            warnings.extend(self.meet_warnings(look, meets));
        }
        warnings.extend(self.unsettled(report, &course.history));
        warnings.extend(self.idle_rules());
        report["loose"] = self.loose(look)?;
        warnings.extend(self.dragged(report));
        report["waves"] = self.waved(look, &self.waves(&bends));
        warnings.extend(self.through(&crossings));
        report["crossings"] = crossings.iter().map(|c| c.json(&self.cage.face_ids)).collect();
        warnings.extend(self.cage_through(cage_crossings));
        report["cage_crossings"] = cage_crossings.iter().map(|c| c.json(&self.cage.face_ids)).collect();
        warnings.extend(word);
        report["folded_face_ids"] = folded.iter().map(|&f| self.cage.face_ids[f]).collect();
        report["conflicts"] = conflicts.iter().map(Conflict::json).collect();
        if self.settings.details {
            report["corners"] = self.corners(look)?;
            report["strain"] = self.strain(tracks, x);
            report["history"] = json!(course.history);
        }
        if !warnings.is_empty() {
            report["warnings"] = json!(warnings);
        }
        Ok(())
    }

    /// A single chain can leave a miss along the last edge at an extraordinary vertex.
    fn pole_misses(
        &self,
        line: &Line,
        track: &Track,
        conflicts: &[Conflict],
        ends: &mut Vec<(f64, String)>,
    ) -> Vec<(DVec3, f64)> {
        let mut covered = Vec::new();
        let Start::Chain(chain) = &line.start else {
            return covered;
        };
        if line.looped() {
            return covered;
        }
        let stride = (track.len() - 1) / (chain.len() - 1);
        let last = track.len() - 1;
        for (index, edge) in [(0, &track[..=stride]), (last, &track[last - stride..])] {
            let end = &track[index];
            let Some(c) = end.2.end_control else { continue };
            let Some(valence) = self.lone_poles.get(&c) else {
                continue;
            };
            let reach = REACH * self.edge_at(&end.2.row);
            if conflicts
                .iter()
                .any(|conflict| conflict.touches(line.name, end.1.point, reach))
            {
                continue;
            }
            let worst = edge
                .iter()
                .max_by(|a, b| over(a).total_cmp(&over(b)))
                .expect("edge has sites");
            if over(end) <= 1. && over(worst) <= OVER {
                continue;
            }
            let id = self.cage.point_ids[c];
            let gap = miss(worst);
            let place = format!(
                "{} at {} ({valence}-pole {id}, {}, {})",
                line.name,
                line.control(worst.1.t),
                self.whereabouts(worst.0),
                about(gap)
            );
            ends.push((gap, place));
            covered.push((end.1.point, reach));
        }
        covered
    }

    fn point_misses(&self, look: &Look, course: &Course, far: &mut BTreeMap<Cause, Vec<(f64, String)>>) {
        for point in &self.point_goals {
            let row = &look.grid.surface.rows[point.control];
            let p = apply(row, look.x);
            let gap = point.goal - p;
            let dist = gap.length();
            let stopped = course.holds(row);
            if dist > point.tolerance && (stopped || dist > OVER * point.tolerance) {
                let cause = match course
                    .blame(row, |x| apply(row, x).distance(point.goal))
                    .map(Cause::after)
                {
                    Some(Some(cause)) => cause,
                    _ if stopped => Cause::Turn,
                    _ => self.cause(row, gap, false),
                };
                let place = format!(
                    "point {} {} ({})",
                    self.cage.point_ids[point.control],
                    self.whereabouts(p),
                    about(dist)
                );
                far.entry(cause).or_default().push((dist, place));
            }
        }
    }

    /// Curves and pinned limit points that the surface does not reach or turn to, and why.
    fn missed(
        &self,
        look: &Look,
        conflicts: &[Conflict],
        explained: &BTreeSet<[&str; 2]>,
        report: &Value,
        course: &Course,
    ) -> Vec<String> {
        let mut far = BTreeMap::<Cause, Vec<(f64, String)>>::new();
        let mut stops = Stops::new(self, course);
        let mut pole_ends = Vec::new();
        let mut turned = Vec::new();
        // What follows from a line that ends on the wrong one needs no word of its own.
        let astray: BTreeSet<_> = explained.iter().map(|pair| pair[0]).collect();
        let placed = self.lines.iter().zip(&look.tracks).zip(&look.full);
        for ((line, site_track), track) in placed.filter(|((line, _), _)| !astray.contains(line.name)) {
            let pole_covered = self.pole_misses(line, site_track, conflicts, &mut pole_ends);
            let released = site_track.iter().filter(|t| !t.2.counts());
            let homes = || track.iter().chain(released.clone()).map(|t| t.2.home);
            let ends = [
                homes().fold(f64::INFINITY, f64::min),
                homes().fold(f64::NEG_INFINITY, f64::max),
            ];
            // Curves that miss each other keep the surface from both, but only around that place.
            let left: Vec<_> = track
                .iter()
                .filter(|place| {
                    let reach = REACH * self.edge_at(&place.2.row);
                    !conflicts
                        .iter()
                        .any(|c| c.gap >= miss(place) && c.touches(line.name, place.1.point, reach))
                        && !pole_covered.iter().any(|&(at, r)| at.distance(place.1.point) < r)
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
                let place = format!(
                    "{} at {} {} ({})",
                    line.name,
                    line.control(first.1.t),
                    self.whereabouts(first.0),
                    about(miss(first))
                );
                let beyond = !line.looped() && !(ends[0]..=ends[1]).contains(&line.fraction(worst.1.t));
                let (site, gone) = (worst.2, miss(worst));
                let cause = match taken_away(look, line, site_track, worst, course) {
                    Some(Leg::Pull) if stops.add(&site.row, worst.0, gone, &place) => None,
                    Some(leg) => Some(Cause::after(leg).unwrap_or(Cause::Turn)),
                    None if beyond => Some(Cause::Past),
                    None => Some(match self.cause(&site.row, worst.1.point - worst.0, site.border) {
                        Cause::Stiff if gone < EXACT * line.extent => Cause::Exact,
                        cause => cause,
                    }),
                };
                if let Some(cause) = cause {
                    far.entry(cause).or_default().push((gone, place));
                }
            }
            let normals = &report["curves"][line.name]["normals"];
            if normals["mean_deg"].as_f64() > normals["tolerance_deg"].as_f64() {
                let control = normals["control"].as_str().unwrap_or_default();
                turned.push(format!("{} at {control}", line.name));
            }
        }
        self.point_misses(look, course, &mut far);
        let known = |c: &&Conflict| {
            let [a, b] = c.curves.map(|c| c.0);
            explained.contains(&[a, b]) || explained.contains(&[b, a])
        };
        let mut misses = clashes(conflicts.iter().filter(|c| !known(c)));
        if !pole_ends.is_empty() {
            pole_ends.sort_by(|a, b| b.0.total_cmp(&a.0));
            let most = pole_ends[0].0;
            let names = list(pole_ends.into_iter().map(|p| p.1).collect());
            let word = format!(
                "only one curve reaches each of these irregular poles: {names}. Try adding a crossing curve through the pole"
            );
            misses.push((most, word));
        }
        misses.extend(far.into_iter().map(|(cause, mut places)| {
            places.sort_by(|a, b| b.0.total_cmp(&a.0));
            let most = places[0].0;
            let names = places.into_iter().map(|place| place.1).collect();
            (most, format!("{SHORT} {}: {}", list(names), cause.advice()))
        }));
        misses.extend(stops.words());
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

    /// Cage faces where the surface turns back onto itself and did not on the start, with a word about them.
    fn folded(&self, look: &Look, crossings: &[Crossing]) -> (BTreeSet<usize>, Option<String>) {
        let folded = self.turned_back(&look.grid.surface, look.x);
        // Where it passes through itself it turns back as well, and that has its own word.
        let through = crossings.iter().any(|c| !c.on_start);
        let word = (!folded.is_empty() && !through).then(|| {
            if self.lines.is_empty() {
                "the surface folds over at folded_face_ids; start closer to the target".into()
            } else {
                let beside = self.beside_faces(&folded, &look.tracks, look.x);
                format!("the surface turns back onto itself at folded_face_ids, beside {beside}, without passing through; closed lips and lids do that and are fine, elsewhere it is a fold: look there")
            }
        });
        (folded, word)
    }

    pub(super) fn crossings_on(&self, look: &Look) -> Result<Value, String> {
        let found = self.crossings(look, &look.grid.surface.positions(look.x))?;
        Ok(found.iter().map(|c| c.json(&self.cage.face_ids)).collect())
    }

    pub(super) fn cage_crossings_on(&self, look: &Look) -> Result<Value, String> {
        let found = self.cage_crossings(look)?;
        Ok(found.iter().map(|c| c.json(&self.cage.face_ids)).collect())
    }

    /// Whether a crossing cage-face pair should be kept under `mirror: true`.
    /// Uses cage-polygon centroids and mirror face twins so midline-straddling quads are never dropped by diagonal bias.
    fn counts_faces(&self, x: &[DVec3], face_twins: Option<&[Option<usize>]>, faces: [usize; 2]) -> bool {
        let Some(face_twins) = face_twins else {
            return true;
        };
        let centroid_x = |f: usize| {
            let face = &self.cage.faces[f];
            face.iter().map(|&i| x[i].x).sum::<f64>() / face.len() as f64
        };
        let mid_x = f64::midpoint(centroid_x(faces[0]), centroid_x(faces[1]));
        let eps = self.edge * self.whole.size * MIDDLE;
        if mid_x > eps {
            return true;
        }
        if mid_x < -eps {
            return false;
        }
        match [face_twins[faces[0]], face_twins[faces[1]]] {
            [Some(a), Some(b)] => {
                let mut twin = [a, b];
                twin.sort_unstable();
                faces <= twin
            }
            _ => true,
        }
    }

    pub(super) fn crossings(&self, look: &Look, positions: &[DVec3]) -> Result<Vec<Crossing>, String> {
        let surface = &look.grid.surface;
        let start = look.grid.source_positions(&self.cage.positions);
        let part = |face| self.part(face, look);
        let face_twins = LazyCell::new(|| self.twins.as_ref().map(|t| t.face_twins(self.cage)));
        crossings(
            self.cage,
            &surface.faces,
            |f| surface.parents[f],
            [&start, positions],
            None,
            part,
            |faces, _| self.counts_faces(look.x, face_twins.as_deref(), faces),
        )
    }

    fn cage_crossings(&self, look: &Look) -> Result<Vec<Crossing>, String> {
        let part = |face| self.part(face, look);
        let face_twins = LazyCell::new(|| self.twins.as_ref().map(|t| t.face_twins(self.cage)));
        crossings(
            self.cage,
            &self.cage.faces,
            |f| f,
            [&self.cage.positions, look.x],
            None,
            part,
            |faces, _| self.counts_faces(look.x, face_twins.as_deref(), faces),
        )
    }

    /// A word about the places where the surface came to pass through itself.
    fn through(&self, crossings: &[Crossing]) -> Option<String> {
        let new = crossings.iter().filter(|c| !c.on_start);
        let new: Vec<_> = new.map(|c| c.word(&self.whereabouts(c.at))).collect();
        (!new.is_empty()).then(|| {
            format!(
                "the surface passes through itself where the start does not: {}; look there, then check the start of the curves around it, or add one that guides those faces. The two lines of lips or lids drawn to one place do this, too",
                list(new)
            )
        })
    }

    /// A word about the places where the control cage came to self-intersect.
    fn cage_through(&self, crossings: &[Crossing]) -> Option<String> {
        let new: Vec<_> = crossings
            .iter()
            .filter(|c| !c.on_start)
            .map(|c| c.word(&self.whereabouts(c.at)))
            .collect();
        (!new.is_empty()).then(|| {
            format!(
                "the control cage self-intersects where the start does not: {}; inspect cage_crossings face_ids with mesh.locate and check nearby curve starts or support loops",
                list(new)
            )
        })
    }

    /// What to call a face: the smallest region it is in, or else the curve nearest to it.
    fn part(&self, face: usize, look: &Look) -> String {
        let middle = || {
            let corners = &self.cage.faces[face];
            corners.iter().map(|&i| look.x[i]).sum::<DVec3>() / corners.len() as f64
        };
        let own = region(self.cage, face).or_else(|| self.nearest(&look.tracks, middle()));
        own.unwrap_or_default().to_owned()
    }

    /// For each way through a control along a line of the cage, what the start bends there in degrees and how much more
    /// the surface does: from edge to edge, and over the wider steps of `SPANS`.
    fn bends(&self, look: &Look, positions: &[DVec3]) -> Result<Vec<Bends>, String> {
        let surface = &look.grid.surface;
        let topology = Topology::new(&self.cage.base(Vec::new(), false))?;
        let before = surface.positions(&self.cage.positions);
        let (up, up_before) = (surface.normals(positions), surface.normals(&before));
        let through = |a: usize, v: usize| {
            let ring = &topology.rings[v];
            let on = |b: usize| self.folds.contains(&edge_key(v, b));
            let next = topology.next(a, v).filter(|_| ring.boundary.is_empty());
            // Across a fold the surface may turn.
            next.filter(|&b| on(a) || on(b) || !ring.neighbors.iter().any(|&i| on(i)))
        };
        // The control so many steps on from `v` through its neighbor `a`, and the one before it.
        let walk = |v: usize, a: usize, steps: usize| {
            (1..steps).try_fold([v, a], |[from, at], _| through(from, at).map(|to| [at, to]))
        };
        let bend = |p: &[DVec3], n: &[DVec3], [a, v, b]: [usize; 3]| {
            let way = |i: usize| (p[i] - p[v]).normalize_or_zero();
            (way(a) + way(b)).dot(n[v]).to_degrees()
        };
        let span = |&steps: &usize| {
            let mut out = Bends::new();
            for (v, ring) in topology.rings.iter().enumerate() {
                for &a in &ring.neighbors {
                    let ends = through(a, v).and_then(|b| Some((walk(v, a, steps)?, walk(v, b, steps)?)));
                    if let Some((one, two)) = ends {
                        let line = [one[1], v, two[1]];
                        let was = bend(&before, &up_before, line);
                        let more = bend(positions, &up, line) - was;
                        out.insert(
                            [a, v],
                            Bend {
                                was,
                                more,
                                ends: [one, two],
                            },
                        );
                    }
                }
            }
            out
        };
        Ok(SPANS.iter().map(span).collect())
    }

    /// How much each control waves: the degrees by which the surface bends there against the start while the controls to
    /// both sides bend the other way, and the same against what the start bends there anyway.
    fn waves(&self, bends: &[Bends]) -> Vec<(f64, f64)> {
        let mut out = vec![(0., 0.); self.cage.positions.len()];
        for bends in bends {
            for (&[_, v], here) in bends {
                let beside = here.ends.map(|end| bends.get(&end));
                let against = |side: Option<&Bend>| side.map_or(0., |side| -side.more * here.more.signum());
                let deg = beside.into_iter().map(against).fold(here.more.abs(), f64::min);
                let own = beside
                    .iter()
                    .flatten()
                    .map(|side| side.was.abs())
                    .fold(here.was.abs(), f64::max);
                let rank = deg / (PLAIN_DEG + own);
                if rank > out[v].1 {
                    out[v] = (deg, rank);
                }
            }
        }
        out
    }

    /// The places that wave the most for how flat they are on the start.
    fn waved(&self, look: &Look, waves: &[(f64, f64)]) -> Value {
        let half = |i: &usize| self.counts(self.cage.positions[*i]);
        let order = (0..waves.len()).filter(half).filter(|&i| waves[i].1 > WAVE).collect();
        let rank: Vec<_> = waves.iter().map(|wave| wave.1).collect();
        let place = |&i: &usize| {
            let at = apply(&look.grid.surface.rows[i], look.x);
            json!({"at_m":float(at),"deg":waves[i].0,"nearest":self.nearest(&look.tracks, at)})
        };
        self.first(order, &rank, |_| FAR * self.edge)
            .iter()
            .map(place)
            .collect()
    }

    /// Curves that end on another line than theirs does on the start. Without this the curve that it misses looks wrong,
    /// the more so the more curves end on the same wrong line.
    fn ends(&self, look: &Look) -> (Vec<String>, BTreeSet<[&str; 2]>) {
        let mut found = BTreeMap::<[&str; 2], Vec<String>>::new();
        let mut explained = BTreeSet::new();
        for (line, track) in self.lines.iter().zip(&look.tracks) {
            let Start::Chain(chain) = &line.start else { continue };
            if line.looped() {
                continue;
            }
            for (v, site) in [
                (chain[0], track[0].2),
                (chain[chain.len() - 1], track[track.len() - 1].2),
            ] {
                let end = line.station(site.home);
                let gap = |other: &Line| other.closest(end).0.distance(end) / site.tolerance;
                let meets = |other: &&Line| matches!(&other.start, Start::Chain(chain) if chain.contains(&v));
                let others = || self.lines.iter().filter(|other| other.name != line.name);
                let missed: Vec<_> = others().filter(meets).filter(|other| gap(other) > ASTRAY).collect();
                let hit = others().filter(|other| !meets(other)).find(|other| gap(other) < 1.);
                if let (Some(wanted), Some(hit)) = (missed.first(), hit) {
                    found
                        .entry([wanted.name, hit.name])
                        .or_default()
                        .push(line.name.to_owned());
                    explained.extend(missed.iter().map(|other| [line.name, other.name]));
                }
            }
        }
        let word = |([wanted, hit], names): ([&str; 2], Vec<String>)| {
            format!(
                "on the start these lines end on {wanted}, but their curves end on {hit}: {}; draw them up to {wanted}, or give each a start that ends on {hit}",
                list(names)
            )
        };
        (found.into_iter().map(word).collect(), explained)
    }

    /// Controls that stand out of the line of those beside them, further than the start does there: one wrong number moves
    /// the surface over a wide place, smoothly.
    fn astray(&self, look: &Look) -> Option<String> {
        let mut found = Vec::new();
        for (line, track) in self.lines.iter().zip(&look.tracks) {
            if matches!(line.start, Start::Nearest) || line.looped() {
                continue;
            }
            let mut places: Vec<_> = track
                .iter()
                .map(|(_, _, site)| (site.home, apply(&site.row, &self.rest)))
                .collect();
            places.sort_by(|a, b| a.0.total_cmp(&b.0));
            let start = |home: f64| {
                let k = places
                    .partition_point(|place| place.0 < home)
                    .clamp(1, places.len() - 1);
                let ((a, p), (b, q)) = (places[k - 1], places[k]);
                p.lerp(
                    q,
                    if b > a {
                        ((home - a) / (b - a)).clamp(0., 1.)
                    } else {
                        0.
                    },
                )
            };
            let given: Vec<_> = line
                .given()
                .into_iter()
                .map(|(name, home)| (name, home, line.station(home)))
                .collect();
            // How far each control inside is moved beyond what the two beside it are.
            let out: Vec<_> = given
                .windows(3)
                .map(|three| {
                    let [before, here, after] = [0, 1, 2].map(|k| three[k].2 - start(three[k].1));
                    let part = (three[1].1 - three[0].1) / (three[2].1 - three[0].1);
                    here - before.lerp(after, part)
                })
                .collect();
            for (k, own) in out.iter().enumerate() {
                let (name, _, place) = given[k + 1];
                let step = place.distance(given[k].2).min(place.distance(given[k + 2].2));
                let far = own.length();
                // A single wrong one leaves those beside it out of line the other way. A bend that is meant does not.
                let beside = [k.checked_sub(1), Some(k + 1)]
                    .into_iter()
                    .flatten()
                    .filter_map(|k| out.get(k));
                let against =
                    beside.clone().count() > 1 && beside.clone().all(|other| other.dot(*own) < -ALONE * far * far);
                if against && far > OUT_OF_LINE * self.edge * self.whole.size && far > STEEP * step {
                    let at = self.whereabouts(place);
                    found.push((far, format!("{name} of {} {at} ({})", line.name, about(far))));
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        (!found.is_empty()).then(|| {
            format!(
                "a control stands out of the line of those beside it, where the start does not: {}; check that number",
                list(found.into_iter().map(|f| f.1).collect())
            )
        })
    }

    /// Curves that lie on another side of a neighbor than their lines do on the start. Between them they push the points
    /// of the cage past each other, and the surface folds.
    /// `broken` faces pass through each other or lie back on themselves.
    fn swapped(&self, look: &Look, broken: &BTreeSet<usize>) -> Option<String> {
        let broken: BTreeSet<_> = broken.iter().flat_map(|&f| &self.cage.faces[f]).collect();
        let mut goals = vec![Vec::new(); self.cage.positions.len()];
        for (i, (line, track)) in self.lines.iter().zip(&look.tracks).enumerate() {
            let Start::Chain(chain) = &line.start else { continue };
            let stride = (track.len() - 1) / (chain.len() - 1);
            for (&control, place) in chain.iter().zip(track.iter().step_by(stride)) {
                goals[control].push((i, line.station(place.2.home), place));
            }
        }
        let mut found = BTreeMap::<_, (f64, String)>::new();
        for (a, b) in self.cage.edges() {
            let shared = goals[a].iter().any(|k| goals[b].iter().any(|l| k.0 == l.0));
            if shared {
                continue;
            }
            let way = (self.rest[b] - self.rest[a]).normalize_or_zero();
            let pairs = goals[a].iter().flat_map(|k| goals[b].iter().map(move |l| (k, l)));
            for (&(i, p, one), &(j, q, two)) in pairs {
                let past = (p - q).dot(way);
                // A sheet that rolls up turns all of its lines around and still meets them.
                let short =
                    [one, two].iter().any(|place| over(place) > OVER) || broken.contains(&a) && broken.contains(&b);
                if short && past > one.2.tolerance + two.2.tolerance {
                    let [first, second] = [(i, one), (j, two)]
                        .map(|(i, place)| format!("{} at {}", self.lines[i].name, self.lines[i].control(place.1.t)));
                    let word = format!(
                        "{first} and {second} {} (by {})",
                        self.whereabouts((p + q) / 2.),
                        about(past)
                    );
                    let entry = found.entry((i.min(j), i.max(j))).or_default();
                    if past > entry.0 {
                        *entry = (past, word);
                    }
                }
            }
        }
        let mut found: Vec<_> = found.into_values().collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        (!found.is_empty()).then(|| {
            format!(
                "curves have changed sides with the one beside them on the start, and push the points of the cage past each other: {}; move one of each two",
                list(found.into_iter().map(|f| f.1).collect())
            )
        })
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

    /// A curve of quite another size than the others, each against its line on the start.
    fn units(&self, tracks: &[Track]) -> Option<String> {
        let measure = |(line, track): (&Line, &Track)| {
            let mut places: Vec<_> = track.iter().map(|t| t.2).collect();
            places.sort_by(|a, b| a.home.total_cmp(&b.home));
            let points: Vec<_> = places.iter().map(|k| apply(&k.row, &self.cage.positions)).collect();
            let length: f64 = points.windows(2).map(|p| p[0].distance(p[1])).sum();
            (line.length() / length.max(f64::MIN_POSITIVE), length)
        };
        let measured: Vec<_> = self.lines.iter().zip(tracks).map(measure).collect();
        let mut all: Vec<_> = measured.iter().map(|&(times, _)| times).collect();
        all.sort_by(f64::total_cmp);
        let middle = *all.get(all.len() / 2).filter(|_| all.len() > 2)?;
        let odd: Vec<_> = self
            .lines
            .iter()
            .zip(measured)
            .filter(|(line, _)| !matches!(line.start, Start::Nearest))
            .filter(|(_, (times, length))| {
                *times > middle * OTHER_UNIT || (*times < middle / OTHER_UNIT && *length >= self.edge)
            })
            .map(|(line, (times, _))| {
                let digits = if times < 1. { 3 } else { 0 };
                format!("{} ({times:.digits$} times)", line.name)
            })
            .collect();
        let digits = if middle < 0.1 { 3 } else { 1 };
        (!odd.is_empty()).then(|| {
            format!(
                "these curves have another size for their lines on the start than the others, which are about {middle:.digits$} times as long: {}; check their units, for everything else follows them",
                list(odd)
            )
        })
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
        (self.whole.kept.is_some() && self.targets.is_empty() && !self.settings.held() && most > self.edge / 2.).then(|| {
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
            .chain(self.point_goals.iter().map(|pg| pg.tolerance))
            .fold(f64::INFINITY, f64::min);
        (self.targets.is_empty() && last["settled"] == false && step > tightest).then(|| {
            format!(
                "the pull ended after its last step while points still moved by {}; give the stage more iterations",
                about(step)
            )
        })
    }

    /// Rules for regions that change nothing.
    fn idle_rules(&self) -> Vec<String> {
        let mut out = Vec::new();
        let rules = &self.settings.regions;
        let unmarked = self.cage.unmarked();
        if rules.contains_key(&unmarked) && !self.has_faces(&unmarked) {
            out.push(format!(
                "the rule for {unmarked} does nothing: every face of the cage is in a region, so name those"
            ));
        }
        let fair: Vec<_> = rules
            .iter()
            .filter(|(name, rule)| rule.fair.is_some() && self.has_faces(name))
            .map(|(name, _)| name.clone())
            .collect();
        let unsaid = if self.targets.is_empty() { 0. } else { 1. };
        if !fair.is_empty() && self.stages.iter().all(|stage| stage.fair.unwrap_or(unsaid) == 0.) {
            out.push(format!(
                "the fair of {} does nothing: it multiplies the fair of a stage, and no stage has one",
                list(fair)
            ));
        }
        out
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
    pub(super) fn nearest(&self, tracks: &[Track], p: DVec3) -> Option<&str> {
        let distance = |q: DVec3| {
            let d = q.distance(p);
            if self.twins.is_some() {
                d.min(q.distance(flip(p)))
            } else {
                d
            }
        };
        let gap = |track: &Track| track.iter().map(|t| distance(t.0)).fold(f64::INFINITY, f64::min);
        let near = self.lines.iter().zip(tracks);
        near.min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
            .map(|(line, _)| line.name)
    }

    fn mirrored_edge(&self, (a, b): Edge) -> Edge {
        self.twins
            .as_ref()
            .map_or((a, b), |twins| edge_key(twins.of(a), twins.of(b)))
    }

    /// The edges of the cage that became the most shorter and longer than on the start.
    fn strain(&self, tracks: &[Track], x: &[DVec3]) -> Value {
        let least = self.edge * self.whole.size / 100.;
        let mut edges: Vec<_> = self
            .cage
            .edges()
            .into_iter()
            .filter(|&(a, b)| (a, b) <= self.mirrored_edge((a, b)) && self.rest[a].distance(self.rest[b]) > least)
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

    /// Show the worst compression across support rows, leaving deliberate seals and curve chains out.
    fn bunched(&self, tracks: &[Track], x: &[DVec3]) -> Option<String> {
        let mut along = BTreeSet::new();
        for line in &self.lines {
            if let Start::Chain(chain) = &line.start {
                along.extend(chain.windows(2).map(|e| edge_key(e[0], e[1])));
            }
        }
        let excluded = |edge: Edge| {
            along.contains(&edge)
                || self.settings.meets.iter().zip(&self.meet_chains).any(|(spec, (a, b))| {
                    let only_a = |v| a.contains(&v) && !b.contains(&v);
                    let only_b = |v| b.contains(&v) && !a.contains(&v);
                    spec.mode == Mode::Seal && (only_a(edge.0) && only_b(edge.1) || only_a(edge.1) && only_b(edge.0))
                })
        };
        let compressed = self.cage.edges().into_iter().filter_map(|edge| {
            let times = self.times(edge, x);
            let twin = self.mirrored_edge(edge);
            (times < CROWDED
                && edge <= twin
                && self.rest[edge.0] != self.rest[edge.1]
                && !excluded(edge)
                && (edge == twin || !excluded(twin)))
            .then_some((times, edge))
        });
        let (times, (a, b)) = compressed.min_by(|a, b| a.0.total_cmp(&b.0))?;
        let at = (x[a] + x[b]) / 2.;
        let curve = self
            .nearest(tracks, at)
            .map_or_else(String::new, |name| format!(" beside {name}"));
        let ids = [self.cage.point_ids[a], self.cage.point_ids[b]];
        Some(format!(
            "support rows bunch together{curve} {} at point_ids {ids:?}, just {times:.2} times their distance on the start",
            self.whereabouts(at)
        ))
    }

    fn meet_warnings(&self, look: &Look, meets: &[Value]) -> Vec<String> {
        let sampled = OnceCell::new();
        let mut warnings = Vec::new();
        for (i, entry) in meets.iter().enumerate() {
            let crossings = entry["crossings"].as_u64().expect("crossing count");
            let violation = entry["max_violation_m"].as_f64().expect("maximum violation");
            let tolerance = self.settings.meets[i].tolerance_m.or(self.settings.tolerance_m);
            let outside_local_tolerance = || {
                // With no explicit tolerance each sample has its own local edge scale.
                let meet = &sampled.get_or_init(|| self.build_meets(look.grid))[i];
                meet.pairs.iter().any(|pair| {
                    let diff = apply(&pair.row_diff, look.x);
                    meet.violation(pair, diff) > pair.tolerance
                })
            };
            if crossings > 0 || tolerance.map_or_else(outside_local_tolerance, |m| violation > m) {
                warnings.push(format!(
                    "meets[{i}] on the limit surface has {crossings} crossings and a maximum gap violation of {}",
                    about(violation)
                ));
            }
        }
        warnings
    }

    /// Way over the start from each control to what decides its place: a curve, or a face that follows the target.
    pub(super) fn undecided(&self, look: &Look) -> Result<Vec<f64>, String> {
        let mut far = self.distances(look.sites);
        let hits = self.correspond(look.grid, &look.grid.surface.positions(look.x))?;
        for (probe, _) in look
            .grid
            .probes
            .iter()
            .zip(hits)
            .filter(|(probe, hit)| hit.is_some() && probe.weight > 0.)
        {
            for &i in &self.cage.faces[probe.polygon] {
                far[i] = 0.;
            }
        }
        Ok(far)
    }

    /// Places off the curves, the furthest first: those that nothing but the shape of the start decides, and those that
    /// the pull moved the most.
    fn loose(&self, look: &Look) -> Result<Value, String> {
        let Look { x, tracks, .. } = look;
        let far = self.undecided(look)?;
        let moved: Vec<_> = x.iter().zip(&self.rest).map(|(p, q)| p.distance(*q)).collect();
        let off = |least: f64| {
            let far = &far;
            (0..far.len())
                .filter(move |&i| far[i].is_finite() && far[i] > least && self.free[i] != DMat3::ZERO)
                .filter(|&i| self.counts(self.cage.positions[i]))
                .collect::<Vec<_>>()
        };
        let mut picked = self.first(off(FAR * self.edge), &far, |i| far[i]);
        picked.extend(self.first(off(self.edge), &moved, |_| FAR * self.edge));
        picked.sort_by(|&a, &b| far[b].total_cmp(&far[a]).then(a.cmp(&b)));
        picked.dedup();
        let place = |&i: &usize| json!({"at_m":float(x[i]),"far_m":far[i],"moved_m":moved[i],"nearest":self.nearest(tracks, x[i])});
        Ok(picked.iter().map(place).collect())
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

    pub(super) fn can_move(&self, row: &Row, gap: DVec3) -> bool {
        let distance = gap.length();
        distance <= super::SETTLED_M
            || row.iter().map(|&(j, w)| w * (self.free[j] * gap).length()).sum::<f64>() >= FREE * distance
    }

    fn cause(&self, row: &Row, gap: DVec3, border: bool) -> Cause {
        let middle = apply(row, &self.cage.positions);
        if !self.can_move(row, gap) {
            Cause::Held(self.holding(row))
        } else if self.twins.is_some() && !self.beside(middle) && gap.x.abs() > FREE * gap.length() {
            Cause::Off
        } else if border {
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
    pub(super) fn folds(&self, surface: &Surface, positions: &[DVec3], least: f64) -> BTreeSet<usize> {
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
pub(super) fn list(mut names: Vec<String>) -> String {
    let more = names.len() > NAMED;
    names.truncate(NAMED);
    names.join(", ") + if more { " and others" } else { "" }
}

/// Roughly where a place is, to the nearest round step below an edge of the cage, so that a warning stays the same while
/// little changes.
pub(super) fn whereabouts(p: DVec3, edge_m: f64) -> String {
    let mm = f64::from(kata_model::MM_PER_M);
    let edge = edge_m * mm;
    let step = 10_f64.powf(edge.log10().floor());
    let step = if edge >= 5. * step { 5. * step } else { step };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let places = (-step.log10().floor()).max(0.) as usize;
    let [x, y, z] = (p * mm)
        .to_array()
        .map(|v| format!("{:.places$}", (v / step).round().mul_add(step, 0.)));
    format!("near ({x}, {y}, {z}) mm")
}

/// A distance in one digit, so that a warning stays the same until what it is about changes.
pub(super) fn about(m: f64) -> String {
    let digit = |mm: f64| 10_f64.powf(mm.max(f64::MIN_POSITIVE).log10().floor());
    let mm = m * f64::from(kata_model::MM_PER_M);
    let round = (mm / digit(mm)).round() * digit(mm);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let places = (-digit(round).log10()).max(0.).round() as usize;
    format!("about {round:.places$} mm")
}

/// What to do about curves that miss each other. Where they do by less than anyone draws to, no curve is wrong, and
/// the cage is fine enough to show it.
fn clashes<'c>(conflicts: impl Iterator<Item = &'c Conflict<'c>>) -> Vec<(f64, String)> {
    let (small, large): (Vec<_>, Vec<_>) = conflicts.partition(|c| c.gap < EXACT * c.extent);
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

/// The step of the pull that took the surface away from a curve, at one place of its track or of the curve itself.
fn taken_away(look: &Look, line: &Line, track: &Track, place: &(DVec3, Mark, &Site), course: &Course) -> Option<Leg> {
    let (p, mark, site) = place;
    let on_track = *p == apply(&site.row, look.x);
    course.blame(&site.row, |x| {
        if on_track {
            let p = apply(&site.row, x);
            return p.distance(line.compare(site, p).point);
        }
        let path: Vec<_> = track.iter().map(|t| apply(&t.2.row, x)).collect();
        passes(&path, mark.point).1.distance(mark.point)
    })
}

/// Where a path is nearest to a point, with the place there.
fn passes(path: &[DVec3], point: DVec3) -> (usize, DVec3) {
    let steps = path
        .windows(2)
        .map(|e| e[0] + project_segment(point - e[0], e[1] - e[0]));
    let near = |p: &DVec3| p.distance_squared(point);
    let on = steps.enumerate().min_by(|a, b| near(&a.1).total_cmp(&near(&b.1)));
    on.expect("a curve has sites")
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
    Turn,
    /// These constraints leave the controls no way there.
    Held(Vec<&'static str>),
    Damped,
    Beside,
    Separated,
    Off,
    Past,
    Stiff,
    Exact,
}

impl Cause {
    /// Why a step after the pull took the surface away.
    const fn after(leg: Leg) -> Option<Self> {
        match leg {
            Leg::Pull => None,
            Leg::Damp => Some(Self::Damped),
            Leg::DampGuard => Some(Self::Beside),
            Leg::Separate => Some(Self::Separated),
        }
    }

    fn advice(self) -> String {
        match self {
            Self::Held(names) => {
                let or = if names.contains(&"fixed, slides or reach_m") { " or raise reach_m" } else { "" };
                return format!("{} holds the cage there; free those points{or}", names.join(", "));
            }
            Self::Turn => "a triangle would turn over. Move the goal closer or free neighbouring controls",
            Self::Damped => {
                "stiffness between 0 and 1 lets the cage go only a part of the way there; lower it, or give respect_stiffness=False"
            }
            Self::Beside => {
                "a triangle would turn over beside points that a stiffness between 0 and 1 leaves behind; lower it there, or give respect_stiffness=False"
            }
            Self::Separated => "separate pushed the surface off there; lower its clearance_m",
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
        .into()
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
    fn touches(&self, name: &str, at: DVec3, reach: f64) -> bool {
        self.curves.iter().any(|c| c.0 == name) && self.at.distance(at) < self.gap + reach
    }

    fn json(&self) -> Value {
        json!({"curves":self.curves.map(|c| c.0),"controls":self.curves.map(|c| c.1),"gap_m":self.gap,"at_m":float(self.at)})
    }

    /// The control of the named curve, and the other curve with its control.
    fn sides(&self, name: &str) -> [(&'a str, &'a str); 2] {
        let [a, b] = self.curves;
        if a.0 == name { [a, b] } else { [b, a] }
    }
}
