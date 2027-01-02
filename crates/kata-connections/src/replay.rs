use super::{
    Attachment, Channel, Connections, End, Kind, Rows, Sample,
    follow::Motion,
    slide::{Reference, Surfaces},
};
use glam::Vec3;
use kata_kernel::field::{morph_target, spread};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::HashMap;

type Triangle = [[f32; 3]; 3];
pub type SurfaceFrames = HashMap<u64, (glam::DMat3, f64)>;
/// Sliding points with a nearer face elsewhere, that walked over a fold, and past the support's
/// edge; and supports that could not be traced, with the reason.
#[derive(Default)]
struct Slid {
    rivals: Vec<Value>,
    folds: Vec<Value>,
    beyond: Vec<Value>,
    untraced: std::collections::BTreeMap<String, String>,
    /// Each sliding point's landing in this placement, by ID: face, foot, normal and where it was
    /// placed, so later measures keep its sheet.
    landings: serde_json::Map<String, Value>,
}

impl Slid {
    fn landed(&mut self, id: u64, support: &str, landing: &crate::slide::Landing, point: glam::DVec3) {
        self.landings.insert(
            id.to_string(),
            json!({"support": support, "face_id": landing.face_id, "triangle_row": landing.triangle_row,
                "foot": landing.foot.to_array(), "normal": landing.normal.to_array(), "point": point.to_array()}),
        );
        if let Some((face, distance)) = landing.rival {
            self.rivals.push(
                json!({"point_id": id, "support": support, "triangle_row": landing.triangle_row,
                "rival_triangle_row": face, "rival_distance_m": distance}),
            );
        }
        if let Some((from, to)) = landing.fold {
            self.folds
                .push(json!({"point_id": id, "support": support, "from_triangle_row": from, "to_triangle_row": to}));
        }
        if landing.beyond {
            self.beyond.push(json!(id));
        }
    }
}

impl Connections {
    pub fn rigid_ends_in<'a>(
        &self,
        mesh: &Mesh,
        rows: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        channel: Channel<'_>,
        uniform_scale: bool,
    ) -> Result<(Vec<End>, SurfaceFrames), String> {
        let poses = self.poses(&resolve, Channel::Rest)?;
        let morphed = match channel {
            Channel::Morph(_) => self.poses(&resolve, channel)?,
            Channel::Rest => HashMap::new(),
        };
        let mut surfaces = Surfaces::default();
        let mut result = Vec::new();
        let mut frames = HashMap::new();

        for g in &self.groups {
            let mut pairs = Vec::new();
            for &(id, ref sample) in &g.points {
                let &i = rows
                    .get(&id)
                    .and_then(|v| v.first())
                    .ok_or_else(|| format!("missing point {id}"))?;
                let start = Vec3::from(mesh.positions[i]).as_dvec3();

                let share = f64::from(g.rest_share(id));
                if g.kind == Kind::Slide {
                    let at = start.as_vec3();
                    let reference = sample.reference()?;
                    let landed = surfaces.land(resolve(&g.support)?, reference, at).map_or_else(
                        |_| reference.placed(start),
                        |landing| landing.placed.lerp(landing.target, share),
                    );
                    pairs.push((start, landed));
                    continue;
                }
                let rest_now = poses[&id];
                let now = if let (Channel::Morph(name), Some(moved)) = (channel, morphed.get(&id))
                    && let Some(mshare) = g.morph_share(name, id)
                {
                    std::array::from_fn(|k| {
                        let r = Vec3::from(rest_now[k]);
                        let m = Vec3::from(moved[k]);
                        (r + (m - r) * mshare).to_array()
                    })
                } else {
                    rest_now
                };
                let foot = |triangle: [[f32; 3]; 3]| {
                    triangle
                        .into_iter()
                        .zip(sample.anchor.barycentric)
                        .map(|(p, w)| Vec3::from(p).as_dvec3() * f64::from(w))
                        .sum::<glam::DVec3>()
                };
                let fit = kata_kernel::field::Similarity::fit(&sample.shifts(now)).map_err(|e| e.to_string())?;
                let offset = start + Vec3::from(sample.shift).as_dvec3() - foot(sample.rest);
                let rot = kata_lib::linalg::polar_rotation(fit.matrix());

                let goal = if g.kind == Kind::Pivot {
                    foot(now) + offset
                } else {
                    let area_rest = triangle_area(sample.rest);
                    let area_now = triangle_area(now);
                    let raw_scale = if area_rest > 1e-18 && area_now > 1e-18 {
                        (area_now / area_rest).sqrt()
                    } else {
                        1.0
                    };
                    let eff_rot = if (share - 1.0).abs() <= 1e-12 {
                        rot
                    } else {
                        let q = glam::DQuat::from_mat3(&rot);
                        glam::DMat3::from_quat(glam::DQuat::IDENTITY.slerp(q, share))
                    };
                    let eff_scale = share.mul_add(raw_scale - 1.0, 1.0);
                    frames.insert(id, (eff_rot, eff_scale));
                    // A part that grows with its support stands off it farther by as much.
                    foot(now) + rot * offset * if uniform_scale { raw_scale } else { 1.0 }
                };
                pairs.push((start, start.lerp(goal, share)));
            }
            result.push(End {
                name: g.id.clone(),
                kind: g.kind,
                support: g.support.clone(),
                ids: g.points.iter().map(|(id, _)| *id).collect(),
                pairs,
            });
        }
        Ok((result, frames))
    }

    fn poses<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        channel: Channel<'_>,
    ) -> Result<HashMap<u64, Triangle>, String> {
        let mut poses = HashMap::new();
        let mut morphed = HashMap::new();
        for g in &self.groups {
            let rest = resolve(&g.support)?;
            let support = match channel {
                Channel::Morph(name) if g.inherits(name) => &*morphed
                    .entry(g.support.as_str())
                    .or_insert_with(|| with_morph(rest, name)),
                _ => rest,
            };
            for (id, sample) in &g.points {
                let pose = sample
                    .position(support)
                    .map_err(|e| format!("connection {} on {}: {e}", g.id, g.support))?;
                if poses.insert(*id, pose).is_some() {
                    return Err(format!("overlapping point ID {id}"));
                }
            }
        }
        Ok(poses)
    }

    pub(super) fn follow_in<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        channel: Channel<'_>,
    ) -> Result<(Mesh, Value), String> {
        let mut motion = Motion::new(mesh, lookup, fixed)?;
        let poses = self.poses(&resolve, Channel::Rest)?;
        let mut morphed = match channel {
            Channel::Morph(_) => self.poses(&resolve, channel)?,
            Channel::Rest => HashMap::new(),
        };
        let mut slides = Vec::new();
        let mut patches = Vec::new();
        let mut bound = 0;
        for (group_idx, group) in self.groups.iter().enumerate() {
            let mut offsets = Vec::new();

            for &(id, ref sample) in &group.points {
                offsets.push(f64::from(sample.distance));
                if group.kind == Kind::Slide {
                    slides.push((id, sample.reference()?, group.support.as_str(), group.rest_share(id)));
                    continue;
                }
                let corners = Self::corners(id, sample, poses[&id], group, channel, morphed.remove(&id));
                motion.add_sample(id, group_idx, sample, corners)?;
            }
            bound += group.points.len();
            patches.push(json!({
                "id": group.id,
                "support": group.support,
                "count": group.points.len(),
                "offset_m": spread(offsets),
            }));
        }
        let slid = slides.len();
        let slid_report = Self::land_all(&mut motion, slides, (mesh, lookup), &resolve)?;
        let mut notes = json!({"bound":bound, "fixed":fixed,"patches":patches});
        if slid > 0 {
            notes["slid"] = json!(slid);
        }
        report_slides(&mut notes, slid_report);
        motion.finish(notes)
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

        let group = self
            .groups
            .iter()
            .find(|g| g.id == end.name)
            .expect("sliding connection");
        let (_, sample) = group
            .points
            .iter()
            .find(|(pid, _)| *pid == id)
            .ok_or_else(|| format!("missing sliding point {id} in connection {}", end.name))?;
        let reference = sample.reference()?;
        let Ok(landing) = surfaces.settle(resolve(&end.support)?, reference, now) else {
            return Ok(now);
        };
        let rest = reference.placed(end.pairs[k].0);
        Ok(crate::slide::rigid_goal(
            &landing,
            now,
            rest,
            f64::from(group.rest_share(id)),
            reference.gap(),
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

    pub fn fit_rigid_shell<'a>(
        &self,
        ends: &[&End],
        frames: &SurfaceFrames,
        uniform_scale: bool,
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
        let rigid = crate::fit_shell(ends, frames, uniform_scale, &mut land);
        failure.map_or(Ok(rigid), Err)
    }

    pub(super) fn inherited_names<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Vec<String>, String> {
        self.inherited(resolve)
    }

    fn land_all<'a>(
        motion: &mut Motion<'_>,
        slides: Vec<(u64, &Reference, &str, f32)>,
        (mesh, lookup): (&Mesh, &Rows),
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Slid, String> {
        let mut report = Slid::default();
        if slides.is_empty() {
            return Ok(report);
        }
        let free = motion.clone().finish(json!({}))?.0;
        let mut surfaces = Surfaces::default();
        for (id, reference, name, share) in slides {
            let row = lookup[&id][0];
            let start = Vec3::from(mesh.positions[row]);
            let here = Vec3::from(free.positions[row]);
            let landing = match surfaces.land(resolve(name)?, reference, here) {
                Ok(landing) => landing,
                Err(reason) => {
                    report.untraced.insert(name.to_owned(), reason);
                    let placed = reference.placed(here.as_dvec3());
                    motion.add_fixed(id, placed.as_vec3() - start)?;
                    continue;
                }
            };
            let target = landing.placed + (landing.target - landing.placed) * f64::from(share);
            report.landed(id, name, &landing, target);
            motion.add_fixed(id, target.as_vec3() - start)?;
        }
        Ok(report)
    }

    // The static motion at its rest share, plus, in a morph channel, how far the morph moves the
    // triangle from its current static place, at the morph's own share.
    fn corners(
        id: u64,
        sample: &Sample,
        now: [[f32; 3]; 3],
        connection: &Attachment,
        channel: Channel<'_>,
        morphed: Option<Triangle>,
    ) -> [(Vec3, Vec3); 3] {
        let rest = connection.rest_share(id);
        let mut corners = sample.shifts(now).map(|(p, d)| (p, d * rest));
        if let (Channel::Morph(name), Some(moved)) = (channel, morphed)
            && let Some(share) = connection.morph_share(name, id)
        {
            let extra = sample.shifts(moved);
            for (c, (static_, morph)) in corners.iter_mut().zip(sample.shifts(now).iter().zip(extra)) {
                c.1 += (morph.1 - static_.1) * share;
            }
        }
        if connection.kind == Kind::Pivot {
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

    fn inherited<'a>(&self, resolve: impl Fn(&str) -> Result<&'a Mesh, String>) -> Result<Vec<String>, String> {
        let mut found = Vec::new();
        for g in &self.groups {
            let Some(inherit) = &g.morphs else { continue };
            let support = resolve(&g.support)?;
            for name in inherit.names(support.morphs.iter().map(|(n, _)| n.as_str())) {
                if !support.morphs.iter().any(|(n, _)| n == name) {
                    return Err(format!("connection {}: {} has no morph {name}", g.id, g.support));
                }
                if !found.iter().any(|known| known == name) {
                    found.push(name.to_owned());
                }
            }
        }
        Ok(found)
    }

    pub(super) fn inherit_from<'a>(
        &self,
        input: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String> + Copy,
        out: &mut Mesh,
        rest: Option<&Mesh>,
    ) -> Result<Vec<String>, String> {
        let names = self.inherited(resolve)?;
        let base = rest.map_or(&out.positions, |m| &m.positions);
        for name in &names {
            let (moved, _) = self.follow_in(input, lookup, fixed, resolve, Channel::Morph(name))?;
            let kept = out.morphs.iter().position(|(n, _)| n == name);
            let deltas = (0..out.positions.len())
                .map(|i| {
                    let carried = kept.map_or(Vec3::ZERO, |k| out.morphs[k].1.positions[i].into());
                    (carried + Vec3::from(moved.positions[i]) - Vec3::from(base[i])).to_array()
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

fn triangle_area(tri: Triangle) -> f64 {
    let a = Vec3::from(tri[0]).as_dvec3();
    let b = Vec3::from(tri[1]).as_dvec3();
    let c = Vec3::from(tri[2]).as_dvec3();
    0.5 * (b - a).cross(c - a).length()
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

fn report_slides(notes: &mut Value, slid: Slid) {
    let Slid {
        rivals,
        folds,
        beyond,
        untraced,
        landings,
    } = slid;
    notes["slide_landings"] = Value::Object(landings);
    let mut warnings = Vec::new();
    for (support, reason) in &untraced {
        warnings.push(format!(
            "{support} cannot be traced ({reason}), so its sliding points hold where the rest of their part puts them"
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

    if !warnings.is_empty() {
        notes["warnings"] = json!(warnings);
    }
}
