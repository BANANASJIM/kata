use super::{
    Capture, Channel, Connections, Contour, End, Group, Kind, Placement, Pose, Rows, State, Transfer, components,
    follow::Motion, labels, slide::Surfaces,
};
use glam::Vec3;
use kata_kernel::field::{displace_mesh, morph_target, spread};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// Sliding points with a nearer face elsewhere, that walked over a fold, and past the support's edge.
type Slid = (Vec<Value>, Vec<Value>, Vec<Value>);

impl Connections {
    pub fn rigid_ends<'a>(
        &self,
        mesh: &Mesh,
        rows: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Vec<End>, String> {
        let poses = self.poses(resolve, Channel::Rest)?;
        let mut result = Vec::new();
        for g in self.groups.iter().filter(|g| g.state != State::Detached) {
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
        self.follow_in(mesh, lookup, fixed, resolve, contour, Channel::Rest)
    }

    fn follow_in<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        contour: Contour<'_>,
        channel: Channel<'_>,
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
                    slides.push((id, sample, connection.map(|g| g.support.as_str()), share));
                    continue;
                }
                let corners = Self::corners(id, sample, now, connection.copied(), channel, morphed.remove(&id));
                motion.add_sample(id, sample, corners, active, shared)?;
            }
        }
        let slid = slides.len();
        let (rivals, folds, beyond) = Self::land_all(&mut motion, slides, (mesh, base, lookup), &resolve)?;
        let mut notes = json!({"bound":bound, "fixed":fixed,"patches":patches});
        if slid > 0 {
            notes["slid"] = json!(slid);
        }
        report_slides(&mut notes, (rivals, folds, beyond));
        motion.finish(mesh, notes, contour)
    }

    // Where a sliding point should be when a trial places it at `now`.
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
        let start = end.pairs[k].0;
        let captured = start.as_vec3() + self.baseline(id) + Vec3::from(sample.shift.unwrap_or_default());
        let target = surfaces
            .target(resolve(&end.support)?, sample, captured, now.as_vec3())
            .0
            .as_dvec3();
        let share = self
            .groups
            .iter()
            .find(|g| g.id == end.name)
            .map_or(1., |g| f64::from(g.rest_share(id)));
        Ok(start.lerp(target, share))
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
    /// where it lands from there, so leaving the surface or running off its edge shows.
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

    // Each sliding point lands from where the rest of its part places it, then pins there.
    fn land_all<'a>(
        motion: &mut Motion<'_>,
        slides: Vec<(u64, &crate::anchors::Sample, Option<&str>, f32)>,
        (mesh, base, lookup): (&Mesh, &Mesh, &Rows),
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Slid, String> {
        let (mut rivals, mut folds, mut beyond) = (Vec::new(), Vec::new(), Vec::new());
        if slides.is_empty() {
            return Ok((rivals, folds, beyond));
        }
        let free = motion.clone().finish(mesh, json!({}), Contour::default())?.0;
        let mut surfaces = Surfaces::default();
        for (id, sample, support, share) in slides {
            let row = lookup[&id][0];
            let start = Vec3::from(base.positions[row]);
            let captured = start + Vec3::from(sample.shift.unwrap_or_default());
            let support = resolve(support.expect("an active connection"))?;
            let (target, landing) = surfaces.target(support, sample, captured, free.positions[row].into());
            if let Some((face, distance)) = landing.rival {
                rivals.push(json!({"point_id": id, "face": landing.face,
                    "distance_m": landing.foot.distance(free.positions[row].into()),
                    "rival_face": face, "rival_distance_m": distance}));
            }
            if let Some((from, to)) = landing.fold {
                folds.push(json!({"point_id": id, "from_face": from, "to_face": to}));
            }
            if landing.beyond {
                beyond.push(json!(id));
            }
            motion.add_fixed(id, (target - start) * share)?;
        }
        Ok((rivals, folds, beyond))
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

    #[must_use]
    pub fn baseline(&self, id: u64) -> Vec3 {
        self.baseline.get(&id).copied().unwrap_or_default().into()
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
            let (moved, _) = self.follow_in(input, lookup, &[], resolve, self.contour(), Channel::Morph(name))?;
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

fn report_slides(notes: &mut Value, (rivals, folds, beyond): Slid) {
    let mut warnings = Vec::new();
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
    if !warnings.is_empty() {
        notes["warnings"] = json!(warnings);
    }
}
