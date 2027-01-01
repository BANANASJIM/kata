//! How the surface lies against the target, and what keeps it from there.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use glam::DVec3;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::report::{Bends, FAR, Look, PLACES, Track, about, list};
use super::{
    AROUND, Goal, Grid, Hit, PARTNER, Probe, SETTLED_M, TOLERANCE, apply, float,
    held::Course,
    lines::{Line, Site, Start},
};
use crate::project::Projector;
use crate::subd::curve::project_segment;

/// Degrees that the surface bends more than the start, from one edge of the cage to the next, for a ridge.
const RIDGE_DEG: f64 = 10.;
/// Part of the surface that has to be left out because the target faces the other way for a word about it.
const BACKWARDS: f64 = 0.1;
/// Places along each curve that are compared with the target.
const STATIONS: usize = 16;
/// Cosine of the angle to the normal of the target up to which a place lies over it.
const ASLANT: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Edges of the cage between most curves and the target beyond which they do not belong together.
const STRANGE: f64 = 0.2;
/// Multiple of a curve's own tolerance beyond which a curve sample counts as off-target.
const OFF_TARGET_TOL: f64 = 2.0;
/// Minimum normal alignment cosine for `closest_aligned` fallback on thin double-walled targets (60 degrees).
const ALIGNED_DOT: f64 = 0.5;
/// Part of the way between two walls that a curve may still have to go where it has come to one.
const THERE: f64 = 0.1;
/// Times what a curve may stay off that the surface may stay off the target, and the part of it beyond that for a word.
const LATE: f64 = 1.;
const MUCH_OF_IT: f64 = 0.1;

/// A curve that lies off the target surface beyond its local tolerance.
#[derive(Clone, Copy)]
pub(super) struct OffTargetCurve {
    pub(super) line: usize,
    pub(super) t: f64,
    pub(super) at: DVec3,
    pub(super) off_m: f64,
    pub(super) limit_m: f64,
}

/// A stretch of a curve that lies on the wrong side of a thin part of the target.
pub(super) struct Slip {
    pub(super) line: usize,
    /// The stations of its ends.
    pub(super) homes: [f64; 2],
    /// Between the two sides.
    apart: f64,
}

/// The surface against the target, for each probe of a grid.
pub(super) struct Against {
    pub(super) hits: Vec<Option<Hit>>,
    pub(super) places: Vec<DVec3>,
    normals: Vec<DVec3>,
    /// Probe and competing target triangles, one on each side of the surface.
    walls: Vec<(usize, [usize; 2])>,
    /// Part of the surface that would have a place on the target if that faced the other way.
    backwards: f64,
}

/// A place of the surface with one on the target.
struct Place<'a> {
    probe: usize,
    region: &'a str,
    at: DVec3,
    /// Distance outside the target, or inside with a minus.
    off: f64,
    /// Angle between the two surfaces.
    deg: f64,
    /// Distance that a curve may stay off there.
    allowed: f64,
    /// Area of the cage face, which says how much of the picture it is.
    area: f64,
}

impl Goal<'_> {
    /// Compare distances to the two forward-facing sheets. Refining the
    /// cage changes edge lengths without changing which wall owns a sample.
    fn walls(&self, probe: &Probe, at: DVec3, up: DVec3, hit: &Hit) -> Option<[usize; 2]> {
        let to = hit.point - at;
        let gap = to.length();
        let along = to.dot(up);
        if probe.weight == 0. || along.abs() <= SETTLED_M {
            return None;
        }
        let target = &self.targets[self.patches[probe.patch].projector];
        let away = -along.signum() * up;
        let (other, normal, distance) = target.cast_exit_ray(float(at), away.as_vec3())?;
        let other_up = normal?.as_dvec3();
        let distance = f64::from(distance);
        (other.anchor.face as usize != hit.index
            && distance <= AROUND * gap
            && other_up.dot(up) > 0.
            && other_up.dot(hit.normal) > 0.)
            .then_some([hit.index, other.anchor.face as usize])
    }

    /// The two walls of the target for each probe that lies between them and could go to either. It waits there until the
    /// surface beside it has brought it nearer to one.
    pub(super) fn between(&self, grid: &Grid, places: &[DVec3], hits: &[Option<Hit>]) -> Vec<Option<[usize; 2]>> {
        let normals = grid.surface.normals(places);
        let pairs = grid.probes.par_iter().zip(hits);
        pairs
            .map(|(probe, hit)| self.walls(probe, places[probe.sample], normals[probe.sample], hit.as_ref()?))
            .collect()
    }

    pub(super) fn against(&self, grid: &Grid, x: &[DVec3]) -> Result<Against, String> {
        let places = grid.surface.positions(x);
        let normals = grid.surface.normals(&places);
        let nearest = self.closest(grid, &places);
        let own = Self::own(grid, &places)?;
        let mut lost = 0.;
        let mut all = 0.;
        let checks: Vec<_> = grid
            .probes
            .iter()
            .zip(&nearest)
            .map(|(probe, hit)| {
                let k = probe.sample;
                let gap = places[k].distance(hit.point);
                normals[k].dot(hit.normal) < 0.
                    && f64::from(own.closest(float(hit.point)).distance) >= PARTNER * gap
                    && gap < AROUND * self.edges_near(probe)
            })
            .collect();
        let mut hits = self.matched(grid, &places, nearest)?;
        let between = self.between(grid, &places, &hits);
        let mut walls = Vec::new();
        for (i, ((probe, hit), (backward, pair))) in grid
            .probes
            .iter()
            .zip(&mut hits)
            .zip(checks.into_iter().zip(between))
            .enumerate()
        {
            // Only what has some place there counts.
            if hit.is_some() || backward {
                all += probe.weight;
            }
            if hit.is_none() && backward {
                lost += probe.weight;
            }
            if let Some(pair) = pair {
                walls.push((i, pair));
                *hit = None;
            }
        }
        Ok(Against {
            hits,
            places,
            normals,
            walls,
            backwards: lost / all.max(f64::MIN_POSITIVE),
        })
    }

    /// See that the target faces the way of the cage, and keep in mind what lies between two of its walls before the pull.
    pub(super) fn facing(&mut self, grid: &Grid, x: &[DVec3]) -> Result<(), String> {
        let against = self.against(grid, x)?;
        if against.backwards >= 0.5 {
            return Err(format!(
                "the faces of the target look the other way than those of the cage beside {:.0} % of it; turn them over with mesh.flip_faces",
                against.backwards * 100.
            ));
        }
        // For each face of the cage by how many the samples that know their place outnumber the others.
        let mut sure = vec![0; self.cage.faces.len()];
        for (probe, _) in grid.probes.iter().zip(&against.hits).filter(|k| k.1.is_some()) {
            sure[probe.polygon] += 1;
        }
        for &(i, _) in &against.walls {
            sure[grid.probes[i].polygon] -= 1;
        }
        self.adrift = against.walls.iter().any(|&(i, _)| sure[grid.probes[i].polygon] <= 0);
        self.torn = against.walls;
        Ok(())
    }

    /// Probes that lie between two walls of the target, or did before the pull. Those that still do come first.
    fn competing<'w>(&'w self, against: &'w Against) -> Vec<&'w (usize, [usize; 2])> {
        let still: BTreeSet<_> = against.walls.iter().map(|wall| wall.0).collect();
        let gone = self.torn.iter().filter(|wall| !still.contains(&wall.0));
        against.walls.iter().chain(gone).collect()
    }

    fn placed<'s>(&'s self, look: &'s Look) -> Result<Vec<Place<'s>>, String> {
        let against = look.against(self)?;
        let area = |polygon: usize| {
            let p = |k: usize| look.x[self.cage.faces[polygon][k]];
            let last = self.cage.faces[polygon].len() - 1;
            (p(2) - p(0)).cross(p(last) - p(1)).length() / 2.
        };
        let pairs = look.grid.probes.iter().enumerate().zip(&against.hits);
        let found = pairs
            .filter(|((_, probe), _)| probe.weight > 0.)
            .filter_map(|((i, probe), hit)| {
                let (at, hit) = (against.places[probe.sample], hit.as_ref()?);
                let gap = at - hit.point;
                Some(Place {
                    probe: i,
                    region: &self.patches[probe.patch].name,
                    at,
                    off: gap.length().copysign(gap.dot(hit.normal)),
                    deg: against.normals[probe.sample].angle_between(hit.normal).to_degrees(),
                    allowed: TOLERANCE * self.edges_near(probe),
                    area: area(probe.polygon),
                })
            });
        Ok(found.collect())
    }

    /// For each sample of the surface how far it is outside the target, or inside with a minus, and by how many degrees it
    /// faces another way. None where the target has nothing for it.
    pub(super) fn offs(&self, look: &Look) -> Result<Value, String> {
        let mut out = vec![None; look.grid.surface.rows.len()];
        for place in self.placed(look)? {
            out[look.grid.probes[place.probe].sample] = Some([place.off, place.deg]);
        }
        Ok(json!(out))
    }

    /// Distances by region, and the places that lie or face the furthest from the target.
    pub(super) fn compared(&self, look: &Look) -> Result<Value, String> {
        let details = self.settings.details;
        let against = look.against(self)?;
        let places = self.placed(look)?;
        let mut regions = BTreeMap::<usize, (Vec<&Place>, usize)>::new();
        for (probe, hit) in look.grid.probes.iter().zip(&against.hits) {
            regions.entry(probe.patch).or_default().1 += usize::from(hit.is_none());
        }
        for place in &places {
            regions
                .entry(look.grid.probes[place.probe].patch)
                .or_default()
                .0
                .push(place);
        }
        let mut out = json!({"regions":{}});
        let competing = self.competing(against);
        if let Some(&&(first, triangles)) = competing.first() {
            let faces: BTreeSet<_> = competing
                .iter()
                .map(|&&(i, _)| self.cage.face_ids[look.grid.probes[i].polygon])
                .collect();
            let chosen: BTreeSet<_> = competing[against.walls.len()..]
                .iter()
                .filter_map(|&&(i, _)| Some(against.hits[i].as_ref()?.index))
                .collect();
            let at = against.places[look.grid.probes[first].sample];
            out["wall_conflicts"] = json!({
                "count": competing.len(), "between": against.walls.len(), "face_ids": faces, "at_m": float(at),
                "target_triangles": triangles,
            });
            if !chosen.is_empty() {
                out["wall_conflicts"]["chosen_triangles"] = json!(chosen);
            }
        }
        for (patch, (mut places, beside)) in regions {
            let patch = &self.patches[patch];
            // The other side of a mirrored cage says the same.
            if !details && self.twins.is_some() && places.iter().all(|place| !self.counts(place.at)) {
                continue;
            }
            let mut stats = json!({"tolerance_m":patch.tolerance});
            places.sort_by(|a, b| a.off.abs().total_cmp(&b.off.abs()));
            if let Some(worst) = places.last() {
                let count = places.len();
                let far = |place: &&&Place| place.off.abs() > patch.tolerance;
                stats["over"] = json!(places.iter().filter(far).count());
                stats["mean_m"] = json!(places.iter().map(|place| place.off.abs()).sum::<f64>() / count as f64);
                stats["max_m"] = json!(worst.off.abs());
                if details {
                    let probe = &look.grid.probes[worst.probe];
                    let hit = against.hits[worst.probe].as_ref().expect("a place has one");
                    stats["count"] = json!(count);
                    stats["p95_m"] = json!(places[(95 * count).div_ceil(100) - 1].off.abs());
                    stats["worst"] = self.worst(&look.grid.surface.rows[probe.sample], worst.at, hit.point);
                    stats["worst"]["face_id"] = json!(self.cage.face_ids[probe.polygon]);
                    stats["worst"]["target_triangle"] = json!(hit.index);
                }
            }
            if beside > 0 {
                stats["beside"] = json!(beside);
            }
            out["regions"][&patch.name] = stats;
        }
        out["off"] = self.furthest(look, &places, "off_m", |place| place.off, |place| place.off.abs());
        // An angle on a tiny face, as in the fold of an ear, is no highlight that anyone sees.
        let seen = |place: &Place| place.deg * place.area.sqrt();
        out["turned"] = self.furthest(look, &places, "deg", |place| place.deg, seen);
        out["off_target_curves"] = look
            .off_target_curves(self)?
            .iter()
            .map(|c| self.off_target_json(c))
            .collect();
        Ok(out)
    }

    fn off_target_json(&self, entry: &OffTargetCurve) -> Value {
        let line = &self.lines[entry.line];
        json!({
            "curve": line.name,
            "control": line.control(entry.t),
            "at_m": float(entry.at),
            "off_m": entry.off_m,
            "limit_m": entry.limit_m,
        })
    }

    /// Whether the target ends at a place of it. There the surface may turn in, as at the edge of a lip, so which way it
    /// faces says nothing.
    fn at_rim(&self, p: DVec3, edge_here: f64) -> bool {
        self.rims
            .iter()
            .any(|&[a, b]| project_segment(p - a, b - a).distance(p - a) <= STRANGE * edge_here)
    }

    pub(super) fn project_curve_point(
        &self,
        projector: &Projector,
        q: DVec3,
        up: DVec3,
        edge_here: f64,
    ) -> Option<f64> {
        let near = Hit::of(&projector.oriented(float(q)));
        let hit = if up != DVec3::ZERO && up.dot(near.normal) <= 0. && !self.at_rim(near.point, edge_here) {
            #[allow(clippy::cast_possible_truncation)]
            let max_dist = (AROUND * edge_here.max(self.edge * self.whole.size)) as f32;
            let aligned = projector.closest_aligned(float(q), up.as_vec3(), ALIGNED_DOT, max_dist)?;
            let hit = Hit::of(&aligned);
            // Reject nearly orthogonal rim triangles and any same-facing wall sitting behind the wrong-facing sheet.
            if up.dot(hit.normal) < ALIGNED_DOT || (hit.point - near.point).dot(up) <= 0. {
                return None;
            }
            hit
        } else {
            near
        };
        let gap = q - hit.point;
        let far = gap.length();
        if far > SETTLED_M && gap.dot(hit.normal).abs() < ASLANT * far {
            return None;
        }
        Some(far)
    }

    /// Find where a curve lies on a wall of the target that faces away from the faces of the cage that go there, while most
    /// of it does not. On a thin part, such as an ear, a curve slips to the other side easily. A curve that lies there with
    /// most of its length is meant to, as where a rim rolls over. How a face lies is asked of the start and of the cage at
    /// `x`, which the curves have brought near: the one may stand aslant, and the other is bent where a curve slipped. Next
    /// to the stretches come the lines that lie there with most of their length.
    pub(super) fn slips(&self, grid: &Grid, sites: &[Site], x: &[DVec3]) -> (Vec<Slip>, Vec<usize>) {
        let facing = [&self.rest[..], x].map(|x| {
            let normals = grid.surface.normals(&grid.surface.positions(x));
            let of_face = |face: &Vec<usize>| face.iter().map(|&i| normals[i]).sum::<DVec3>().normalize_or_zero();
            self.cage.faces.iter().map(of_face).collect::<Vec<_>>()
        });
        let (mut out, mut behind) = (Vec::new(), Vec::new());
        for of_line in sites.chunk_by(|a, b| a.line == b.line) {
            let walls: Vec<_> = of_line.iter().map(|site| self.other_wall(site, &facing)).collect();
            let mut found = Vec::new();
            // By length, for rows of a cage lie as close as they please.
            let part = |of: Range<usize>| -> f64 {
                let gap = |k: usize| (of_line[k + 1].home - of_line[k].home).abs();
                let around =
                    |k: usize| k.checked_sub(1).map_or(0., gap) + if k + 1 < of_line.len() { gap(k) } else { 0. };
                of.map(around).sum::<f64>() / 2.
            };
            let mut length = 0.;
            let mut next = 0;
            while let Some(first) = (next..walls.len()).find(|&i| walls[i].is_some()) {
                let run = walls[first..].iter().map_while(|wall| *wall);
                let apart = run.clone().map(|wall| wall.0).fold(0., f64::max);
                let clear = run.clone().any(|wall| wall.2);
                let last = first + run.count() - 1;
                // If both walls are in reach, require a stretch of the guide, not a single noisy dip.
                let start = &of_line[first];
                let span = (of_line[last].home - start.home).abs() * self.lines[start.line].length();
                if !clear && span < self.edge_at(&start.row) {
                    next = last + 1;
                    continue;
                }
                // On its way from one wall to the other a curve belongs to neither.
                let on_its_way = |site: &&Site, end: usize| {
                    let way = walls[end].expect("one of the run").1;
                    let [here, own] = [way, -way].map(|way| self.wall(site, way));
                    here.zip(own)
                        .is_some_and(|(here, own)| own.0 > THERE * (here.0 + own.0))
                };
                let before = of_line[next..first]
                    .iter()
                    .rev()
                    .take_while(|site| on_its_way(site, first));
                let from = first - before.count();
                let after = of_line[last + 1..].iter().take_while(|site| on_its_way(site, last));
                next = last + 1 + after.count();
                length += part(from..next);
                found.push(Slip {
                    line: of_line[0].line,
                    homes: [of_line[from].home, of_line[next - 1].home],
                    apart,
                });
            }
            if 2. * length < part(0..of_line.len()) {
                out.extend(found);
            } else {
                behind.push(of_line[0].line);
            }
        }
        (out, behind)
    }

    /// How far a curve is at a site from the wall of the target that faces this way, and which way exactly that faces.
    fn wall(&self, site: &Site, way: DVec3) -> Option<(f64, DVec3)> {
        let q = self.lines[site.line].station(site.home);
        let patches = site.faces.iter().map(|&f| &self.patches[self.owner[f]]);
        let patch = patches.min_by(|a, b| a.weight.total_cmp(&b.weight))?;
        if patch.weight == 0. {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        let most = self.edge_at(&site.row) as f32;
        let hit = self.targets[patch.projector].closest_aligned(float(q), way.as_vec3(), ALIGNED_DOT, most)?;
        let hit = Hit::of(&hit);
        Some((hit.point.distance(q), hit.normal))
    }

    /// Where a curve lies on a wall that faces away from a face of the cage beside it, how far the other side of that
    /// wall is, and which way the wall under the curve faces.
    fn other_wall(&self, site: &Site, facing: &[Vec<DVec3>; 2]) -> Option<(f64, DVec3, bool)> {
        let edge = self.edge_at(&site.row);
        let limit = (STRANGE * edge).max(OFF_TARGET_TOL * site.tolerance);
        let beside = |&face: &usize| {
            let (here, way) = self.wall(site, -facing[0][face])?;
            let (own, _) = self.wall(site, -way)?;
            // The reach can include both walls of a thin tip. The nearer one must face away.
            (here < limit && here < own && facing[1][face].dot(way) < 0.).then_some((own, way, limit < own))
        };
        let q = self.lines[site.line].station(site.home);
        let found = site.faces.iter().filter_map(beside).max_by(|a, b| a.0.total_cmp(&b.0));
        found.filter(|_| !self.at_rim(q, edge))
    }

    /// Say where a curve was left out because it lies on the wrong side of a thin part, and which may lie there as a whole.
    pub(super) fn slip_warnings(&self, look: &Look) -> Vec<String> {
        let place = |slip: &Slip| {
            let line = &self.lines[slip.line];
            let [a, b] = slip.homes.map(|home| line.control(line.parameter(home)));
            let middle = f64::midpoint(slip.homes[0], slip.homes[1]);
            let away = |site: &&Site| (site.home - middle).abs();
            let sites = look.sites.iter().filter(|site| site.line == slip.line);
            let site = sites
                .min_by(|a, b| away(a).total_cmp(&away(b)))
                .expect("a curve has sites");
            let region = &self.patches[self.owner[site.faces[0]]].name;
            let at = self.whereabouts(line.station(middle));
            format!("{} from {a} to {b} in {region} {at} ({})", line.name, about(slip.apart))
        };
        let places: Vec<_> = self.slipped.iter().map(place).collect();
        let left_out = (!places.is_empty()).then(|| {
            format!(
                "on a thin part of the target these curves slip to the wall that faces away from their row of the cage, and were left out there: {}. The target alone holds the surface there. Draw them on the side of the rest of the curve to hold it closer, or, if they are meant to lie there, give that stretch as a curve of its own",
                list(places)
            )
        });
        let behind: Vec<_> = self
            .behind
            .iter()
            .map(|&line| self.lines[line].name.to_owned())
            .collect();
        let whole = (!behind.is_empty()).then(|| {
            format!(
                "at least half the length of each of these curves lies on a target wall that faces away from its cage row: {}. Is that intended, as where a rim rolls over? If not, draw the curve on the other side of that thin part",
                list(behind)
            )
        });
        left_out.into_iter().chain(whole).collect()
    }

    /// Curves that lie off the target surface on active (`weight > 0`), target-matched cage faces beyond their local limit.
    pub(super) fn off_target_curves(&self, look: &Look) -> Result<Vec<OffTargetCurve>, String> {
        if self.targets.is_empty() || self.lines.is_empty() {
            return Ok(Vec::new());
        }
        let against = look.against(self)?;
        // A curve far off turns the surface beside it away from the target, so what the start has there counts too.
        let start = self.against(look.grid, &self.rest)?;
        let mut face_matched = vec![false; self.cage.faces.len()];
        for hits in [&against.hits, &start.hits] {
            for (probe, hit) in look.grid.probes.iter().zip(hits) {
                face_matched[probe.polygon] |= probe.weight > 0. && hit.is_some();
            }
        }
        let control_normals = &against.normals[..self.cage.positions.len()];
        let mut out = Vec::new();
        for (line_idx, (line, track)) in self.lines.iter().zip(&look.tracks).enumerate() {
            let stride = match &line.start {
                Start::Chain(chain) => Some((track.len() - 1) / (chain.len() - 1)),
                _ => None,
            };
            let mut samples: Vec<(DVec3, f64, &Site)> = track
                .iter()
                .map(|&(_, _, site)| (line.station(site.home), line.parameter(site.home), site))
                .collect();
            samples.extend(line.marks().map(|mark| {
                let s = line.fraction(mark.t);
                (mark.point, mark.t, site_for_station(track, stride, line.looped(), s))
            }));
            samples.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut over = Vec::new();
            let mut max_ratio = 0.0_f64;
            for (q, t, site) in samples {
                let any_matched = site
                    .faces
                    .iter()
                    .any(|&f| self.patches[self.owner[f]].weight > 0. && face_matched[f]);
                if !any_matched {
                    continue;
                }
                let mut projectors = Vec::new();
                for &face in &site.faces {
                    let owner_patch = &self.patches[self.owner[face]];
                    if owner_patch.weight > 0. && !projectors.contains(&owner_patch.projector) {
                        projectors.push(owner_patch.projector);
                    }
                }
                let edge_here = self.edge_at(&site.row);
                let up = apply(&site.row, control_normals).normalize_or_zero();
                let Some(far) = projectors
                    .iter()
                    .filter_map(|&proj| self.project_curve_point(&self.targets[proj], q, up, edge_here))
                    .min_by(f64::total_cmp)
                else {
                    continue;
                };
                let limit = (STRANGE * edge_here).max(OFF_TARGET_TOL * site.tolerance);
                if far > limit {
                    let ratio = far / limit;
                    max_ratio = max_ratio.max(ratio);
                    over.push((ratio, far, limit, q, t));
                }
            }
            if let Some(&(_, off_m, limit_m, at, t)) = over.iter().find(|s| s.0 >= 0.9 * max_ratio) {
                out.push(OffTargetCurve {
                    line: line_idx,
                    t,
                    at,
                    off_m,
                    limit_m,
                });
            }
        }
        out.sort_by(|a, b| {
            b.off_m
                .total_cmp(&a.off_m)
                .then_with(|| self.lines[a.line].name.cmp(self.lines[b.line].name))
        });
        Ok(out)
    }

    /// Warn about isolated curves that lie off the target surface and pull against it.
    pub(super) fn off_target_warning(&self, curves: &[OffTargetCurve]) -> Option<String> {
        (!curves.is_empty()).then(|| {
            let names: Vec<_> = curves
                .iter()
                .map(|c| {
                    let line = &self.lines[c.line];
                    format!(
                        "{} at {} {} ({})",
                        line.name,
                        line.control(c.t),
                        self.whereabouts(c.at),
                        about(c.off_m)
                    )
                })
                .collect();
            format!(
                "these curves lie off the target surface and pull against it: {}; re-trace them on the target, or free their region with weight 0",
                list(names)
            )
        })
    }

    /// The first places by `rank`, each with its region and the curve nearest to it.
    fn furthest(
        &self,
        look: &Look,
        places: &[Place],
        name: &str,
        value: impl Fn(&Place) -> f64,
        rank: impl Fn(&Place) -> f64,
    ) -> Value {
        let mut order: Vec<_> = places.iter().filter(|place| self.counts(place.at)).collect();
        order.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        let mut picked = Vec::<&Place>::new();
        for place in order {
            let apart = |other: &&Place| other.at.distance(place.at) > FAR * self.edge * self.whole.size;
            if picked.len() < PLACES && picked.iter().all(apart) {
                picked.push(place);
            }
        }
        let place = |place: &&Place| {
            let mut out =
                json!({"at_m":float(place.at),"region":place.region,"nearest":self.nearest(&look.tracks, place.at)});
            out[name] = json!(value(place));
            out
        };
        picked.iter().map(place).collect()
    }

    /// Whether the curves and the target say different things: most of the curves lie far from it.
    pub(super) fn strangers(&self, look: &Look) -> Result<Option<String>, String> {
        let Some(target) = self.targets.first() else {
            return Ok(None);
        };
        let against = look.against(self)?;
        let control_normals = &against.normals[..self.cage.positions.len()];
        let edge = self.edge * self.whole.size;
        // Where the target ends its nearest place lies aside, and a curve there is none of its business.
        let over = |p: DVec3, up: DVec3| {
            let hit = Hit::of(&target.oriented(float(p)));
            if up != DVec3::ZERO && up.dot(hit.normal) < ALIGNED_DOT {
                return None;
            }
            let gap = p - hit.point;
            let far = gap.length();
            (far <= SETTLED_M || gap.dot(hit.normal).abs() >= ASLANT * far).then_some(far)
        };
        let gap = |(line, track): (&Line, &Track)| {
            let stride = match &line.start {
                Start::Chain(chain) => Some((track.len() - 1) / (chain.len() - 1)),
                _ => None,
            };
            let mut active_stations = 0_usize;
            let mut gaps = Vec::new();
            for k in 0..STATIONS {
                let s = k as f64 / STATIONS as f64;
                let site = site_for_station(track, stride, line.looped(), s);
                if site.faces.iter().all(|&f| self.patches[self.owner[f]].weight <= 0.) {
                    continue;
                }
                active_stations += 1;
                let up = apply(&site.row, control_normals).normalize_or_zero();
                if let Some(d) = over(line.station(s), up) {
                    gaps.push(d);
                }
            }
            gaps.sort_by(f64::total_cmp);
            (active_stations > 0 && gaps.len() * 2 > active_stations).then(|| gaps[gaps.len() / 2])
        };
        let mut gaps: Vec<_> = self.lines.iter().zip(&look.tracks).filter_map(gap).collect();
        gaps.sort_by(f64::total_cmp);
        let total = gaps.len();
        let Some(&middle) = gaps.get(total / 2) else {
            return Ok(None);
        };
        let off_count = gaps.iter().filter(|&&g| g > STRANGE * edge).count();
        let global_mismatch = (off_count >= 2 && off_count * 2 >= total) || (total == 1 && middle > 3. * edge);
        Ok(global_mismatch.then(|| {
            format!(
                "half of the curves beside the target lie {} or more off it, so the surface follows neither: one of the two has another size, unit or place, or looks the other way",
                about(middle)
            )
        }))
    }

    /// Why the surface is not where the target is, and the furthest that it stopped short of it.
    pub(super) fn apart(&self, look: &Look, course: &Course) -> Result<(Vec<String>, f64), String> {
        let (mut out, mut most) = (Vec::new(), 0.);
        if self.targets.is_empty() {
            return Ok((out, most));
        }
        let against = look.against(self)?;
        let competing = self.competing(against);
        // A few samples among sure ones go right by themselves.
        if (self.adrift || !against.walls.is_empty())
            && let Some(&&(i, _)) = competing.first()
        {
            let probe = &look.grid.probes[i];
            let went = "went to the wall of the faces beside them";
            let now = match against.walls.len() {
                0 => format!("they {went}"),
                left if left == competing.len() => "they stay in between".into(),
                left => format!("{left} stay in between, the others {went}"),
            };
            out.push(format!(
                "two nearby target walls compete in {} {} and at {} samples in all: {now}. Pair the faces with a target region to choose a wall",
                self.patches[probe.patch].name, self.whereabouts(against.places[probe.sample]), competing.len()
            ));
        }
        if against.backwards > BACKWARDS {
            out.push(format!(
                "{:.0} % of the surface has only faces of the target beside it that look the other way, and was left out: turn those over with mesh.flip_faces",
                against.backwards * 100.
            ));
        }
        let places = self.placed(look)?;
        let (mut all, mut late) = (0., Vec::new());
        for place in &places {
            let weight = look.grid.probes[place.probe].weight;
            all += weight;
            if place.off.abs() > LATE * place.allowed {
                late.push((place, weight));
            }
        }
        let stuck = |place: &Place| {
            let face = &self.cage.faces[look.grid.probes[place.probe].polygon];
            face.iter().any(|i| course.stopped.held.contains_key(i))
        };
        let (stopped, free): (Vec<_>, Vec<_>) = late.into_iter().partition(|(place, _)| stuck(place));
        let mut parts = BTreeMap::<&str, &Place>::new();
        for (place, _) in stopped.iter().filter(|(place, _)| self.counts(place.at)) {
            let worst = parts.entry(place.region).or_insert(place);
            if place.off.abs() > worst.off.abs() {
                *worst = place;
            }
        }
        if !parts.is_empty() {
            let mut parts: Vec<_> = parts.into_values().collect();
            parts.sort_by(|a, b| b.off.abs().total_cmp(&a.off.abs()));
            most = parts[0].off.abs();
            let word = |place: &&Place| {
                format!(
                    "{} {} ({})",
                    place.region,
                    self.whereabouts(place.at),
                    about(place.off.abs())
                )
            };
            out.push(format!(
                "the surface stopped short of the target where its faces would have turned over or crossed: {}; draw lines there that say where the points go, or free that region with weight 0",
                list(parts.iter().map(word).collect())
            ));
        }
        let part = free.iter().map(|k| k.1).sum::<f64>() / f64::max(all, f64::MIN_POSITIVE);
        if part > MUCH_OF_IT {
            let worst = free
                .iter()
                .max_by(|a, b| a.0.off.abs().total_cmp(&b.0.off.abs()))
                .expect("some are late");
            let mut offs: Vec<_> = free.iter().map(|k| k.0.off.abs()).collect();
            offs.sort_by(f64::total_cmp);
            out.push(format!(
                "{:.0} % of the surface that has a place on the target is not there yet, by {} in the middle and the most {} in {}: give the last stage more iterations, or draw a line there",
                part * 100.,
                about(offs[offs.len() / 2]),
                self.whereabouts(worst.0.at),
                worst.0.region
            ));
        }
        Ok((out, most))
    }

    /// Ridges where the target ends: the surface follows it up to there, and it goes another way than the start does on.
    pub(super) fn ridges(&self, look: &Look, bends: &Bends) -> Result<Option<String>, String> {
        if self.targets.is_empty() {
            return Ok(None);
        }
        let (has, large) = self.missing(look.grid, &look.against(self)?.hits);
        let mut on = BTreeSet::new();
        for (face, _) in self.cage.faces.iter().zip(&has).filter(|(_, has)| **has) {
            on.extend(face.iter().copied());
        }
        let border = |i: usize| on.contains(&i) && large.contains(&i);
        let mut found = BTreeMap::<&str, (f64, DVec3)>::new();
        for (&[from, i], bend) in bends {
            let at = apply(&look.grid.surface.rows[i], look.x);
            // The line there runs on from one side to the other.
            let ends = border(i) && !border(from);
            if ends && self.counts(at) && bend.more.abs() > RIDGE_DEG && bend.more.abs() > bend.was.abs() {
                let name = self.nearest(&look.tracks, at).unwrap_or_default();
                let most = found.entry(name).or_insert((0., at));
                if bend.more.abs() > most.0 {
                    *most = (bend.more.abs(), at);
                }
            }
        }
        let mut found: Vec<_> = found.into_iter().collect();
        found.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        Ok((!found.is_empty()).then(|| {
            let word = |(name, (deg, at)): &(&str, (f64, DVec3))| format!("{} beside {name} (by {deg:.0} degrees)", self.whereabouts(*at));
            format!(
                "the surface bends where the target ends, for that goes another way than the start does from there: {}; cut the target back to where it is right, or draw a line across",
                list(found.iter().map(word).collect())
            )
        }))
    }
}

/// Pair a curve arc-length station `s` with the owning `Site` along `track`, using exact edge-interior sites for
/// `Start::Chain` segments so deformed cage sliding never leaks active border ownership into freed edges.
fn site_for_station<'s>(track: &Track<'s>, stride: Option<usize>, looped: bool, s: f64) -> &'s Site {
    let mut best = (f64::INFINITY, f64::INFINITY, 0_usize, 0.0_f64);
    for (k, pair) in track.windows(2).enumerate() {
        let (a, b) = (pair[0].2.home, pair[1].2.home);
        let mid = f64::midpoint(a, b);
        let s_adj = if looped { s + (mid - s).round() } else { s };
        let (lo, hi) = (a.min(b), a.max(b));
        let dist = (lo - s_adj).max(0.).max(s_adj - hi);
        let span = (b - a).abs();
        let u = if span > 1e-12 {
            ((s_adj - a) / (b - a)).clamp(0., 1.)
        } else {
            0.5
        };
        let center_gap = (s_adj - mid).abs();
        if dist
            .total_cmp(&best.0)
            .then_with(|| center_gap.total_cmp(&best.1))
            .is_lt()
        {
            best = (dist, center_gap, k, u);
        }
    }
    let (_, _, k, u) = best;
    let idx = stride.map_or_else(
        || if u > 0.5 { k + 1 } else { k },
        |stride| {
            if u <= 1e-6 {
                k
            } else if u >= 1. - 1e-6 || k.is_multiple_of(stride) {
                k + 1
            } else {
                k
            }
        },
    );
    track[idx].2
}
