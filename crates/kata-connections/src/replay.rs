use super::{
    Capture, Channel, Connections, Contour, End, Group, Kind, Placement, Pose, Rows, State, Transfer, components,
    follow::Motion, labels, slide::Surfaces,
};
use glam::Vec3;
use kata_kernel::field::{displace_mesh, morph_target, spread};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// Sliding points with a nearer face elsewhere, that walked over a fold, and past the support's
/// edge; and supports that could not be traced, with the reason.
#[derive(Default)]
struct Slid {
    rivals: Vec<Value>,
    folds: Vec<Value>,
    beyond: Vec<Value>,
    untraced: std::collections::BTreeMap<String, String>,
    cancelled: std::collections::BTreeMap<String, Cancelled>,
}

/// Motion along a support's normal that a sliding connection removed from its points: how many,
/// the most, and whether it came from earlier steps of the part or its other connections.
#[derive(Default)]
struct Cancelled {
    support: String,
    /// No record under this follow to measure the other connections' motion from.
    unknown: bool,
    point_ids: Vec<u64>,
    normals: Vec<[f64; 3]>,
    count: usize,
    max_m: f64,
    earlier: bool,
    others: bool,
}

/// Removed normal motion below this is rounding, not another driver's work.
const CANCELLED_M: f64 = 1e-6;

impl Slid {
    fn add(&mut self, id: u64, landing: &crate::slide::Landing) {
        if let Some((face, distance)) = landing.rival {
            self.rivals.push(json!({"point_id": id, "face": landing.face,
                "rival_face": face, "rival_distance_m": distance}));
        }
        if let Some((from, to)) = landing.fold {
            self.folds
                .push(json!({"point_id": id, "from_face": from, "to_face": to}));
        }
        if landing.beyond {
            self.beyond.push(json!(id));
        }
    }
}

impl Connections {
    pub fn rigid_ends<'a>(
        &self,
        mesh: &Mesh,
        rows: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Vec<End>, String> {
        let poses = self.poses(&resolve, Channel::Rest)?;
        let mut surfaces = Surfaces::default();
        let mut result = Vec::new();
        for g in self.groups.iter().filter(|g| g.state != State::Detached) {
            let slides = g.state == State::Active && g.kind == Kind::Slide;
            let mut pairs = Vec::new();
            for &id in &g.point_ids {
                let &i = rows
                    .get(&id)
                    .and_then(|v| v.first())
                    .ok_or_else(|| format!("missing point {id}"))?;
                let start = Vec3::from(mesh.positions[i]).as_dvec3();
                let point = start + self.baseline(id).as_dvec3();
                let goal = match (&self.sites[&id].capture, poses[&id]) {
                    (Capture::Sample(sample), Pose::Triangle(now)) => {
                        let foot = |triangle: [[f32; 3]; 3]| {
                            triangle
                                .into_iter()
                                .zip(sample.anchor.barycentric)
                                .map(|(p, w)| Vec3::from(p).as_dvec3() * f64::from(w))
                                .sum::<glam::DVec3>()
                        };
                        let fit =
                            kata_kernel::field::Similarity::fit(&sample.shifts(now)).map_err(|e| e.to_string())?;
                        let offset =
                            point + Vec3::from(sample.shift.unwrap_or_default()).as_dvec3() - foot(sample.rest);
                        if g.kind == Kind::Pivot {
                            foot(now) + offset
                        } else {
                            foot(now) + kata_kernel::field::polar_rotation(fit.matrix()) * offset
                        }
                    }
                    (Capture::Pin(_), Pose::Pin(p)) => point + Vec3::from(p.delta).as_dvec3(),
                    (_, Pose::Point(p)) => Vec3::from(p).as_dvec3(),
                    _ => return Err(format!("wrong pose for {id}")),
                };
                let share = f64::from(g.rest_share(id));
                if slides && let Capture::Sample(sample) = &self.sites[&id].capture {
                    // Where it lands from its reference with no free motion since: a rigid fit
                    // starts there, so along the surface, where nothing else decides, it keeps
                    // its place.
                    let at = point.as_vec3();
                    let free = crate::slide::reference_free(sample, at);
                    let landed = surfaces.land(resolve(&g.support)?, sample, at, free).map_or_else(
                        |_| crate::slide::placed(sample, at, free),
                        |landing| landing.placed.lerp(landing.target, share),
                    );
                    pairs.push((start, landed));
                    continue;
                }
                pairs.push((start, start.lerp(goal, share)));
            }
            let kind = if g.state == State::Active { g.kind } else { Kind::Stick };
            result.push(End {
                name: g.id.clone(),
                kind,
                support: g.support.clone(),
                ids: g.point_ids.clone(),
                pairs,
            });
        }
        Ok(result)
    }

    fn poses<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        channel: Channel<'_>,
    ) -> Result<HashMap<u64, Pose>, String> {
        let mut poses: HashMap<_, _> = self
            .sites
            .iter()
            .filter_map(|(&id, site)| site.held.map(|p| (id, p)))
            .collect();
        let mut morphed = HashMap::new();
        for g in self.groups.iter().filter(|g| g.state == State::Active) {
            let rest = resolve(&g.support)?;
            let support = match channel {
                Channel::Morph(name) if g.inherits(name) => &*morphed
                    .entry(g.support.as_str())
                    .or_insert_with(|| with_morph(rest, name)),
                _ => rest,
            };
            let keys = support.point_keys();
            for &id in &g.point_ids {
                let pose = self.sites[&id]
                    .capture
                    .pose(support, &keys)
                    .map_err(|e| format!("connection {} on {}: {e}", g.id, g.support))?;
                if poses.insert(id, pose).is_some() {
                    return Err(format!("overlapping point ID {id}"));
                }
            }
        }
        Ok(poses)
    }

    pub fn placements<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<HashMap<u64, Placement>, String> {
        let poses = self.poses(resolve, Channel::Rest)?;
        let mut placements = HashMap::new();
        for (id, pose) in poses {
            let Pose::Pin(placement) = pose else {
                return Err(format!("expected a frame pin at driven point {id}"));
            };
            placements.insert(id, placement);
        }
        Ok(placements)
    }

    pub fn follow<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(Mesh, Value), String> {
        self.follow_fixed(mesh, lookup, &[], resolve, self.contour())
    }

    pub fn follow_fixed<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        contour: Contour<'_>,
    ) -> Result<(Mesh, Value), String> {
        self.follow_in(mesh, lookup, fixed, resolve, contour, Channel::Rest, false)
    }

    /// Where the part's other connections put each point, before sliding points land: the free
    /// placement a sliding point's reference is measured from.
    pub(crate) fn free_placement<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Mesh, String> {
        self.follow_in(mesh, lookup, &[], resolve, Contour::default(), Channel::Rest, true)
            .map(|(free, _)| free)
    }

    #[allow(clippy::too_many_arguments)] // `free_only` stops before landing for `free_placement`.
    fn follow_in<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        contour: Contour<'_>,
        channel: Channel<'_>,
        free_only: bool,
    ) -> Result<(Mesh, Value), String> {
        let rest = if self.baseline.is_empty() {
            None
        } else {
            let keys = mesh.point_keys();
            let anchors: HashSet<_> = fixed.iter().copied().collect();
            displace_mesh(mesh, &|i, _| {
                if anchors.contains(&keys[i]) {
                    Vec3::ZERO
                } else {
                    self.baseline(keys[i])
                }
            })
        };
        let base = rest.as_ref().unwrap_or(mesh);
        let mut motion = Motion::new(base, lookup, fixed)?;
        let mut poses = self.poses(&resolve, Channel::Rest)?;
        let mut morphed = match channel {
            Channel::Morph(_) => self.poses(&resolve, channel)?,
            Channel::Rest => HashMap::new(),
        };
        let mut slides = Vec::new();
        let mut supports = HashMap::<u64, &Group>::new();
        let mut patches = Vec::new();
        let mut bound = 0;
        for group in &self.groups {
            let mut offsets = Vec::new();
            for &id in &group.point_ids {
                supports.insert(id, group);
                if group.state != State::Detached
                    && let Capture::Sample(sample) = &self.sites[&id].capture
                {
                    offsets.push(sample.distance());
                }
            }
            if group.state != State::Detached {
                if group.state == State::Active {
                    bound += group.point_ids.len();
                }
                patches.push(
                    json!({"id":group.id, "support":group.support,"count":group.point_ids.len(),
                    "paused":group.state == State::Paused, "offset_m": spread(offsets)}),
                );
            }
        }
        // Preserve the original fit order and sharing across split patches.
        for group in self.template.iter().map(|p| &p.point_ids).chain(&self.added) {
            let mut faces = HashMap::new();
            for &id in group {
                let connection = supports.get(&id);
                if connection.is_none_or(|g| g.state == State::Detached) {
                    continue;
                }
                let pose = poses
                    .remove(&id)
                    .ok_or_else(|| format!("missing captured driven point {id}"))?;
                let shared = faces.entry(connection.map(|g| g.support.as_str())).or_default();
                let active = connection.is_some_and(|g| g.state == State::Active);
                if let Pose::Point(held) = pose {
                    let row = lookup[&id][0];
                    motion.add_fixed(id, Vec3::from(held) - Vec3::from(base.positions[row]))?;
                    continue;
                }
                let (Capture::Sample(sample), Pose::Triangle(now)) = (&self.sites[&id].capture, pose) else {
                    return Err(format!("expected a triangle at driven point {id}"));
                };
                let kind = connection.map_or(Kind::Stick, |g| g.kind);
                if active && kind == Kind::Slide {
                    let share = connection.map_or(1., |g| g.rest_share(id));
                    let group = connection.expect("an active connection");
                    slides.push((id, sample, (group.id.as_str(), group.support.as_str()), share));
                    continue;
                }
                let corners = Self::corners(id, sample, now, connection.copied(), channel, morphed.remove(&id));
                motion.add_sample(id, sample, corners, active, shared)?;
            }
        }
        if free_only {
            return motion.finish(mesh, json!({}), Contour::default());
        }
        let slid = slides.len();
        let slid_report = Self::land_all(&mut motion, slides, (mesh, base, lookup), &resolve)?;
        let mut notes = json!({"bound":bound, "fixed":fixed,"patches":patches});
        if slid > 0 {
            notes["slid"] = json!(slid);
        }
        report_slides(&mut notes, slid_report);
        motion.finish(mesh, notes, contour)
    }

    // Where a rigid fit should put a sliding point it tries at `now`: free along the surface, at
    // the normal distance its follow share asks for. An untraceable support leaves it free.
    fn slide_goal<'a>(
        &self,
        surfaces: &mut Surfaces<'a>,
        end: &End,
        k: usize,
        now: glam::DVec3,
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<glam::DVec3, String> {
        let id = end.ids[k];
        let Capture::Sample(sample) = &self.sites[&id].capture else {
            return Ok(end.pairs[k].1);
        };
        let start = end.pairs[k].0.as_vec3() + self.baseline(id);
        let Ok(landing) = surfaces.settle(resolve(&end.support)?, sample, start, now) else {
            return Ok(now);
        };
        let share = self
            .groups
            .iter()
            .find(|g| g.id == end.name)
            .map_or(1., |g| f64::from(g.rest_share(id)));
        let rest = crate::slide::rest_place(sample, start);
        Ok(crate::slide::rigid_goal(
            &landing,
            now,
            rest,
            share,
            crate::slide::gap(sample, start),
        ))
    }

    /// One rigid motion for the part from its connections' ends; sliding points land again on
    /// their supports at each trial.
    pub fn fit_rigid<'a>(
        &self,
        ends: &[&End],
        translate: bool,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<crate::Rigid, String> {
        let mut surfaces = Surfaces::default();
        let mut failure = None;
        let mut land = |end: &End, k: usize, now: glam::DVec3| {
            self.slide_goal(&mut surfaces, end, k, now, &resolve)
                .unwrap_or_else(|e| {
                    failure = Some(e);
                    end.pairs[k].1
                })
        };
        let rigid = crate::fit(ends, translate, &mut land);
        failure.map_or(Ok(rigid), Err)
    }

    /// Each end's largest miss with its points where `place` puts them: a sliding point against
    /// its normal distance from where it lands from there, since it is free along the surface.
    pub fn misses<'a>(
        &self,
        ends: &[&End],
        place: impl Fn(&End, usize) -> glam::DVec3,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Vec<f64>, String> {
        let mut surfaces = Surfaces::default();
        ends.iter()
            .map(|end| {
                (0..end.pairs.len()).try_fold(0_f64, |worst, k| {
                    let moved = place(end, k);
                    let goal = if end.kind == Kind::Slide {
                        self.slide_goal(&mut surfaces, end, k, moved, &resolve)?
                    } else {
                        end.pairs[k].1
                    };
                    Ok(worst.max(goal.distance(moved)))
                })
            })
            .collect()
    }

    /// Reports, in `notes`, how the sliding points land from where `place` finally puts them,
    /// replacing what an earlier placement reported: folds, rivals, points past an edge and
    /// supports that cannot be traced.
    pub fn report_landings<'a>(
        &self,
        ends: &[&End],
        place: impl Fn(&End, usize) -> glam::DVec3,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        notes: &mut Value,
    ) -> Result<(), String> {
        let mut surfaces = Surfaces::default();
        let mut report = Slid::default();
        for end in ends.iter().filter(|e| e.kind == Kind::Slide) {
            for (k, &id) in end.ids.iter().enumerate() {
                let Capture::Sample(sample) = &self.sites[&id].capture else {
                    continue;
                };
                let start = end.pairs[k].0.as_vec3() + self.baseline(id);
                let moved = place(end, k);
                match surfaces.settle(resolve(&end.support)?, sample, start, moved) {
                    Ok(landing) => report.add(id, &landing),
                    Err(reason) => {
                        report.untraced.insert(end.support.clone(), reason);
                    }
                }
            }
        }
        report_slides(notes, report);
        Ok(())
    }

    /// Reports, in `notes`, the motion along their supports' normals that sliding points lost in
    /// a rigid fit: between where the fit put them (`place`) and where the part's other
    /// connections alone would have (`without`), replacing what an earlier placement reported.
    ///
    /// `fit` names the follow (mode and primary) the fit ran under, or is None when no other
    /// connection takes part, so they give nothing. Where a point has no record of where the other
    /// connections alone put it under that follow, how much was removed is unknown, and the row
    /// says so instead of giving an amount.
    pub fn report_cancellations<'a>(
        &self,
        ends: &[&End],
        (place, without): (impl Fn(&End, usize) -> glam::DVec3, impl Fn(&End, usize) -> glam::DVec3),
        (fit, resolve): (Option<&str>, impl Fn(&str) -> Result<&'a Mesh, String>),
        notes: &mut Value,
    ) -> Result<(), String> {
        let mut surfaces = Surfaces::default();
        let mut cancelled = std::collections::BTreeMap::<String, Cancelled>::new();
        for end in ends.iter().filter(|e| e.kind == Kind::Slide) {
            for (k, &id) in end.ids.iter().enumerate() {
                let Capture::Sample(sample) = &self.sites[&id].capture else {
                    continue;
                };
                let start = end.pairs[k].0.as_vec3() + self.baseline(id);
                let moved = place(end, k);
                let Ok(landing) = surfaces.settle(resolve(&end.support)?, sample, start, moved) else {
                    continue;
                };
                let along = |d: glam::DVec3| d.dot(landing.normal).abs();
                // Only normal motion that earlier steps or the other connections gave counts; the
                // support's own motion is the slide's to follow.
                // Both since the reference: a switch to slide records where the other connections
                // had put the point, so their motion back from there counts too.
                let unslid = without(end, k) + self.baseline(id).as_dvec3();
                let (earlier, _) = crate::slide::free_motion(sample, start, start);
                let others = fit.map_or(Some(glam::DVec3::ZERO), |fit| {
                    crate::slide::unslid_motion(sample, start, unslid, fit)
                });
                let apart = along(without(end, k) - moved);
                let (removed, known) = others.map_or((apart, None), |others| {
                    (apart.min(along(earlier) + along(others)), Some(others))
                });
                if removed <= CANCELLED_M {
                    continue;
                }
                let entry = cancelled.entry(end.name.clone()).or_insert_with(|| Cancelled {
                    support: end.support.clone(),
                    ..Cancelled::default()
                });
                entry.count += 1;
                entry.point_ids.push(id);
                entry.normals.push(landing.normal.to_array());
                entry.earlier |= along(earlier) > CANCELLED_M;
                match known {
                    Some(others) => {
                        entry.max_m = entry.max_m.max(removed);
                        entry.others |= along(others) > CANCELLED_M;
                    }
                    None => entry.unknown = true,
                }
            }
        }
        report_cancelled(notes, cancelled);
        Ok(())
    }

    // Each sliding point lands from where the rest of its part places it, then pins there:
    // its free motion in full and its support's motion at its share.
    fn land_all<'a>(
        motion: &mut Motion<'_>,
        slides: Vec<(u64, &crate::anchors::Sample, (&str, &str), f32)>,
        (mesh, base, lookup): (&Mesh, &Mesh, &Rows),
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Slid, String> {
        let mut report = Slid::default();
        if slides.is_empty() {
            return Ok(report);
        }
        let free = motion.clone().finish(mesh, json!({}), Contour::default())?.0;
        let mut surfaces = Surfaces::default();
        for (id, sample, (group, name), share) in slides {
            let row = lookup[&id][0];
            let start = Vec3::from(base.positions[row]);
            let here = Vec3::from(free.positions[row]);
            let landing = match surfaces.land(resolve(name)?, sample, start, here) {
                Ok(landing) => landing,
                Err(reason) => {
                    report.untraced.insert(name.to_owned(), reason);
                    let placed = crate::slide::placed(sample, start, here);
                    motion.add_fixed(id, placed.as_vec3() - start)?;
                    continue;
                }
            };
            report.add(id, &landing);
            // Free motion along the support's normal is replaced by the support's, at the share.
            let (earlier, others) = crate::slide::free_motion(sample, start, here);
            let along = |d: glam::DVec3| d.dot(landing.normal).abs() * f64::from(share);
            let removed = along(earlier + others);
            if removed > CANCELLED_M {
                let entry = report.cancelled.entry(group.to_owned()).or_insert_with(|| Cancelled {
                    support: name.to_owned(),
                    ..Cancelled::default()
                });
                entry.count += 1;
                entry.point_ids.push(id);
                entry.normals.push(landing.normal.to_array());
                entry.max_m = entry.max_m.max(removed);
                entry.earlier |= along(earlier) > CANCELLED_M;
                entry.others |= along(others) > CANCELLED_M;
            }
            let target = landing.placed + (landing.target - landing.placed) * f64::from(share);
            motion.add_fixed(id, target.as_vec3() - start)?;
        }
        Ok(report)
    }

    // The static motion at its rest share, plus, in a morph channel, how far the morph moves the
    // triangle from its current static place, at the morph's own share.
    fn corners(
        id: u64,
        sample: &crate::anchors::Sample,
        now: [[f32; 3]; 3],
        connection: Option<&Group>,
        channel: Channel<'_>,
        morphed: Option<Pose>,
    ) -> [(Vec3, Vec3); 3] {
        let rest = connection.map_or(1., |g| g.rest_share(id));
        let mut corners = sample.shifts(now).map(|(p, d)| (p, d * rest));
        if let (Channel::Morph(name), Some(g), Some(Pose::Triangle(moved))) = (channel, connection, morphed)
            && let Some(share) = g.morph_share(name, id)
        {
            let extra = sample.shifts(moved);
            for (c, (static_, morph)) in corners.iter_mut().zip(sample.shifts(now).iter().zip(extra)) {
                c.1 += (morph.1 - static_.1) * share;
            }
        }
        if connection.is_some_and(|g| g.kind == Kind::Pivot) {
            // Only the foot's travel reaches a pivot, never the support's turning.
            let travel: Vec3 = corners
                .iter()
                .zip(sample.anchor.barycentric)
                .map(|(c, w)| c.1 * w)
                .sum();
            corners = corners.map(|(p, _)| (p, travel));
        }
        corners
    }

    pub fn release<'a>(
        &mut self,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        self.keep_shape(input, output, lookup, |saved, contour| {
            saved.follow_fixed(input, lookup, &[], resolve, contour)
        })
    }

    pub(super) fn pinned(&self, excluding: Option<&str>) -> HashSet<u64> {
        self.groups
            .iter()
            .filter(|g| g.state != State::Detached && Some(g.id.as_str()) != excluding)
            .flat_map(|g| g.point_ids.iter().copied())
            .collect()
    }

    // Triangle fits are independent on disconnected sheets. A custom frame
    // deformer owns its own topology, so only reset its complete reference.
    pub(super) fn free_ids(&self, mesh: &Mesh, lookup: &Rows, pinned: &HashSet<u64>) -> Result<HashSet<u64>, String> {
        if pinned.is_empty() {
            return Ok(lookup.keys().copied().collect());
        }
        if matches!(self.transfer, Transfer::LocalFrame) {
            return Ok(HashSet::new());
        }
        let (twins, _) = labels(&[], mesh, lookup)?;
        let ids = mesh.point_keys();
        Ok(components(mesh, &twins)
            .into_iter()
            .filter(|shell| !shell.iter().any(|&i| pinned.contains(&ids[i])))
            .flatten()
            .map(|i| ids[i])
            .collect())
    }

    /// Sliding points of active connections.
    #[must_use]
    pub fn slide_points(&self) -> std::collections::BTreeSet<u64> {
        self.groups
            .iter()
            .filter(|g| g.state == State::Active && g.kind == Kind::Slide)
            .flat_map(|g| g.point_ids.iter().copied())
            .collect()
    }

    /// Sliding points whose reference the last change made or replaced (a bind, a rebind or a
    /// switch to slide; not a repeat), emptied as they are read.
    pub fn take_fresh(&mut self) -> std::collections::BTreeSet<u64> {
        std::mem::take(&mut self.fresh)
    }

    /// Records, for sliding points just bound or switched, where a rigid fit's other connections
    /// alone put them (`places`, as the fit's sources moved), so their cancelled motion is
    /// measured from there.
    pub fn record_unslid(&mut self, places: &[(u64, glam::DVec3)], fit: &str) {
        for &(id, place) in places {
            let at = place + self.baseline(id).as_dvec3();
            if let Some(crate::Site {
                capture: Capture::Sample(sample),
                ..
            }) = self.sites.get_mut(&id)
            {
                crate::slide::record_unslid(sample, at, fit);
            }
        }
    }

    #[must_use]
    pub fn baseline(&self, id: u64) -> Vec3 {
        self.baseline.get(&id).copied().unwrap_or_default().into()
    }

    /// What each active connection whose support is present adds to its points' motion: the
    /// points that follow some share of the support at rest, and per inherited support morph the
    /// points that inherit it. A sliding connection only holds its points' distance to the
    /// surface and inherits no morph, so it adds nothing to a motion they already have.
    pub fn contributions<'a>(&self, resolve: impl Fn(&str) -> Result<&'a Mesh, String>) -> Vec<crate::Contribution> {
        self.groups
            .iter()
            .filter(|g| g.state == State::Active && g.kind != Kind::Slide)
            .filter_map(|g| {
                let support = resolve(&g.support).ok()?;
                let rest = g
                    .point_ids
                    .iter()
                    .copied()
                    .filter(|&id| g.rest_share(id) > 0.)
                    .collect();
                let morphs = g.morphs.as_ref().map_or_else(Vec::new, |inherit| {
                    inherit
                        .names(support.morphs.iter().map(|(n, _)| n.as_str()))
                        .into_iter()
                        .filter(|name| support.morphs.iter().any(|(n, _)| n == name))
                        .map(|name| {
                            let ids = g
                                .point_ids
                                .iter()
                                .copied()
                                .filter(|&id| g.morph_share(name, id).is_some_and(|w| w > 0.));
                            (name.to_owned(), ids.collect())
                        })
                        .collect()
                });
                Some(crate::Contribution {
                    id: g.id.clone(),
                    support: g.support.clone(),
                    rest,
                    morphs,
                })
            })
            .collect()
    }

    /// The support morphs that active connections inherit, as (support, morph) in first-seen order.
    pub fn inherited<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Vec<(String, String)>, String> {
        let mut found = Vec::new();
        for g in self.groups.iter().filter(|g| g.state == State::Active) {
            let Some(inherit) = &g.morphs else { continue };
            let support = resolve(&g.support)?;
            for name in inherit.names(support.morphs.iter().map(|(n, _)| n.as_str())) {
                if !support.morphs.iter().any(|(n, _)| n == name) {
                    return Err(format!("connection {}: {} has no morph {name}", g.id, g.support));
                }
                let pair = (g.support.clone(), name.to_owned());
                if !found.contains(&pair) {
                    found.push(pair);
                }
            }
        }
        Ok(found)
    }

    /// Rebuilds each inherited support morph on `out`, the part as `follow` left it: the morph it
    /// brought from `input` plus how far the inherited support morph moves it. Returns the names.
    pub fn inherit_morphs<'a>(
        &self,
        input: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String> + Copy,
        out: &mut Mesh,
    ) -> Result<Vec<String>, String> {
        let mut names: Vec<String> = Vec::new();
        for (_, name) in self.inherited(resolve)? {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        for name in &names {
            let (moved, _) =
                self.follow_in(input, lookup, &[], resolve, self.contour(), Channel::Morph(name), false)?;
            let kept = out.morphs.iter().position(|(n, _)| n == name);
            let deltas = (0..out.positions.len())
                .map(|i| {
                    let carried = kept.map_or(Vec3::ZERO, |k| out.morphs[k].1.positions[i].into());
                    (carried + Vec3::from(moved.positions[i]) - Vec3::from(out.positions[i])).to_array()
                })
                .collect();
            let morph = morph_target(out, deltas);
            match kept {
                Some(k) => out.morphs[k].1 = morph,
                None => out.morphs.push((name.clone(), morph)),
            }
        }
        Ok(names)
    }
}

fn with_morph(mesh: &Mesh, name: &str) -> Mesh {
    let mut morphed = mesh.clone();
    if let Some((_, morph)) = mesh.morphs.iter().find(|(n, _)| n == name) {
        morphed.positions = mesh
            .positions
            .iter()
            .zip(morph.positions.iter())
            .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
            .collect::<Vec<_>>()
            .into();
    }
    morphed
}

/// How a slide's cancelled-motion warning names motion from the part's earlier steps, so a caller
/// that knows those steps (a layer, say) can name them in its place.
pub const EARLIER_STEPS: &str = "earlier steps of the part";

// A sliding connection keeps its points' distance to its support, so it removes the motion other
// drivers give them along the support's normal; say so, naming both.
fn report_cancelled(notes: &mut Value, cancelled: std::collections::BTreeMap<String, Cancelled>) {
    let rows: Vec<Value> = cancelled
        .into_iter()
        .filter(|(_, c)| c.unknown || c.earlier || c.others)
        .map(|(id, c)| {
            if c.unknown {
                return json!({"connection": id, "support": c.support, "count": c.count, "point_ids": c.point_ids,
                    "normals": c.normals, "max_m": null,
                    "unknown": "no record of where the other connections alone put these points under this follow (mode and primary); bind, switch or set the follow again to make one"});
            }
            json!({"connection": id, "support": c.support, "count": c.count, "point_ids": c.point_ids, "normals": c.normals,
                "max_m": c.max_m, "from_earlier_steps": c.earlier, "from_other_connections": c.others})
        })
        .collect();
    notes["slide_cancelled"] = json!(rows);
    rewrite_cancelled(notes);
}

/// Writes the warnings for the rows in `slide_cancelled` again, replacing the ones there.
///
/// Drops the rows and warnings when nothing was removed. A row's `earlier_drivers` (or else its
/// `earlier_steps`), when a caller has filled it with the steps that moved the points, names them.
pub fn rewrite_cancelled(notes: &mut Value) {
    let rows = notes
        .get("slide_cancelled")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(map) = notes.as_object_mut() {
        map.remove("slide_cancelled");
        if let Some(list) = map.get_mut("warnings").and_then(Value::as_array_mut) {
            list.retain(|w| w.as_str().is_none_or(|w| !w.contains("See slide_cancelled.")));
        }
    }
    if rows.is_empty() {
        return;
    }
    if notes.get("warnings").and_then(Value::as_array).is_none() {
        notes["warnings"] = json!([]);
    }
    let warnings: Vec<Value> = rows.iter().map(|row| json!(cancelled_warning(row))).collect();
    notes["warnings"].as_array_mut().expect("warnings").extend(warnings);
    notes["slide_cancelled"] = json!(rows);
}

fn cancelled_warning(row: &Value) -> String {
    if row["max_m"].is_null() {
        let count = row["count"].as_u64().unwrap_or(0);
        let points = if count == 1 {
            "1 point".to_owned()
        } else {
            format!("{count} points")
        };
        let support = row["support"].as_str().unwrap_or_default();
        return format!(
            "connection {} slides on {support}, so it keeps the distance of {points} to {support} and may remove motion other drivers give them along its normal; how much is not known. See slide_cancelled.",
            row["connection"].as_str().unwrap_or_default()
        );
    }
    let listed = |key: &str| -> Vec<&str> {
        row[key]
            .as_array()
            .map_or_else(Vec::new, |steps| steps.iter().filter_map(Value::as_str).collect())
    };
    let described = listed("earlier_drivers");
    let named = if described.is_empty() {
        listed("earlier_steps")
    } else {
        described
    };
    let earlier = if named.is_empty() {
        EARLIER_STEPS.to_owned()
    } else {
        format!("{EARLIER_STEPS} ({})", named.join(", "))
    };
    let source = match (row["from_earlier_steps"] == true, row["from_other_connections"] == true) {
        (true, true) => format!("{earlier} and its other connections"),
        (true, false) => earlier,
        _ => "the part's other connections".to_owned(),
    };
    let count = row["count"].as_u64().unwrap_or(0);
    let points = if count == 1 {
        "1 point".to_owned()
    } else {
        format!("{count} points")
    };
    let support = row["support"].as_str().unwrap_or_default();
    format!(
        "connection {} slides on {support}, so it keeps the distance of {points} to {support} and removes up to {:.3} mm of the motion {source} give them along its normal. See slide_cancelled.",
        row["connection"].as_str().unwrap_or_default(),
        row["max_m"].as_f64().unwrap_or(0.) * 1000.
    )
}

// The keys and warnings a landing report writes, so a later report replaces them.
const SLIDE_KEYS: [&str; 3] = ["slide_folds", "slide_beyond", "slide_rivals"];
const UNTRACED: &str = "cannot be traced (";

fn report_slides(notes: &mut Value, slid: Slid) {
    let Slid {
        rivals,
        folds,
        beyond,
        untraced,
        cancelled,
    } = slid;
    report_cancelled(notes, cancelled);
    if let Some(map) = notes.as_object_mut() {
        for key in SLIDE_KEYS {
            map.remove(key);
        }
        if let Some(list) = map.get_mut("warnings").and_then(Value::as_array_mut) {
            list.retain(|w| {
                w.as_str().is_none_or(|w| {
                    !w.contains(UNTRACED) && !SLIDE_KEYS.iter().any(|k| w.contains(&format!("See {k}.")))
                })
            });
        }
    }
    let mut warnings = Vec::new();
    for (support, reason) in &untraced {
        warnings.push(format!(
            "{support} {UNTRACED}{reason}), so its sliding points hold where the rest of their part puts them"
        ));
    }
    if !folds.is_empty() {
        warnings.push(format!(
            "{} sliding points walked over a fold of their support. See slide_folds.",
            folds.len()
        ));
        notes["slide_folds"] = json!(folds);
    }
    if !beyond.is_empty() {
        warnings.push(format!(
            "{} sliding points are past the edge of their support and kept to its plane. See slide_beyond.",
            beyond.len()
        ));
        notes["slide_beyond"] = json!(beyond);
    }
    if !rivals.is_empty() {
        warnings.push(format!(
            "{} sliding points have a nearer surface elsewhere on their support and stayed on their path. See slide_rivals.",
            rivals.len()
        ));
        notes["slide_rivals"] = json!(rivals);
    }
    if warnings.is_empty() {
        if notes
            .get("warnings")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            notes.as_object_mut().map(|m| m.remove("warnings"));
        }
        return;
    }
    if notes.get("warnings").and_then(Value::as_array).is_none() {
        notes["warnings"] = json!([]);
    }
    let list = notes["warnings"].as_array_mut().expect("warnings");
    list.extend(warnings.into_iter().map(Value::from));
}
