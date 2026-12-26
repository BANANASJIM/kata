//! Data-driven body target extraction: canonical N scale, torso/limb sections, cuffs and metrics.
use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use kata_model::{Mesh, SemanticPath};

use crate::schema::{
    BodyEnd, BodySpec, Confidence, CuffRoleSpec, CuffSide, Curve, CurveKind, Error, Find, Found, Hints, Landmark,
    LimbSectionSpec, Measure, Metric, Positions, Report, Scale, Section, SurfacePoint, Target, TorsoSectionMode,
    TorsoSectionSpec, Unknown,
};
use crate::surface::{Hit, Surface};

const MIN_LOOP_SEGMENTS: usize = 3;
const STITCH_TOL_N: f64 = 1e-4;

struct SliceLoop {
    hits: Vec<Hit>,
    centroid: DVec3,
    perimeter_n: f64,
    width_n: f64,
    depth_n: f64,
    left: Hit,
    right: Hit,
    front: Hit,
    back: Hit,
}

struct BodySection {
    level: f64,
    width_n: f64,
    depth_n: f64,
    circumference_m: f64,
    left: Hit,
    right: Hit,
    front: Hit,
    back: Hit,
    confidence: Confidence,
    evidence: Vec<String>,
}

struct CuffMatch {
    vertices: Vec<usize>,
    hits: Vec<Hit>,
    confidence: Confidence,
    evidence: Vec<String>,
}

fn stitch_loops(segments: &[[Hit; 2]]) -> Vec<Vec<Hit>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();
    let tol_sq = STITCH_TOL_N * STITCH_TOL_N;
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![segments[start][0], segments[start][1]];
        let mut closed = false;
        loop {
            let tail = chain.last().expect("nonempty").p;
            let mut next = None;
            let mut best_d2 = tol_sq;
            for (idx, seg) in segments.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                let d0 = seg[0].p.distance_squared(tail);
                if d0 < best_d2 {
                    best_d2 = d0;
                    next = Some((idx, seg[1]));
                }
                let d1 = seg[1].p.distance_squared(tail);
                if d1 < best_d2 {
                    best_d2 = d1;
                    next = Some((idx, seg[0]));
                }
            }
            if let Some((idx, hit)) = next {
                used[idx] = true;
                if hit.p.distance_squared(chain[0].p) < tol_sq && chain.len() >= MIN_LOOP_SEGMENTS {
                    closed = true;
                    break;
                }
                chain.push(hit);
            } else {
                break;
            }
        }
        if closed && chain.len() >= MIN_LOOP_SEGMENTS {
            loops.push(chain);
        }
    }
    loops
}

fn summarize_loop(hits: Vec<Hit>, axis_u: DVec3, axis_v: DVec3) -> SliceLoop {
    let n = hits.len();
    let mut perimeter = 0.0;
    let mut sum = DVec3::ZERO;
    for k in 0..n {
        let a = hits[k].p;
        let b = hits[(k + 1) % n].p;
        perimeter += a.distance(b);
        sum += a;
    }
    #[allow(clippy::cast_precision_loss)]
    let centroid = sum / n as f64;
    let mut left = hits[0];
    let mut right = hits[0];
    let mut front = hits[0];
    let mut back = hits[0];
    let mut max_u = hits[0].p.dot(axis_u);
    let mut min_u = max_u;
    let mut max_v = hits[0].p.dot(axis_v);
    let mut min_v = max_v;
    for &hit in &hits[1..] {
        let u = hit.p.dot(axis_u);
        let v = hit.p.dot(axis_v);
        if u > max_u {
            max_u = u;
            left = hit;
        }
        if u < min_u {
            min_u = u;
            right = hit;
        }
        if v > max_v {
            max_v = v;
            front = hit;
        }
        if v < min_v {
            min_v = v;
            back = hit;
        }
    }
    SliceLoop {
        hits,
        centroid,
        perimeter_n: perimeter,
        width_n: max_u - min_u,
        depth_n: max_v - min_v,
        left,
        right,
        front,
        back,
    }
}

fn loop_encloses_x(loop_pts: &[Hit], px: f64, pz: f64) -> bool {
    let mut inside = false;
    let count = loop_pts.len();
    for idx in 0..count {
        let start = loop_pts[idx].p;
        let end = loop_pts[(idx + 1) % count].p;
        if (start.z > pz) != (end.z > pz) {
            let x_cross = start.x + (pz - start.z) * (end.x - start.x) / (end.z - start.z);
            if px < x_cross {
                inside = !inside;
            }
        }
    }
    inside
}

fn flip_x(p: DVec3) -> DVec3 {
    DVec3::new(-p.x, p.y, p.z)
}

fn mirror_loop_error(a: &[DVec3], b: &[DVec3]) -> f64 {
    let one_way = |src: &[DVec3], dst: &[DVec3]| {
        src.iter()
            .map(|&p| {
                let q = flip_x(p);
                dst.iter().map(|&r| q.distance(r)).fold(f64::INFINITY, f64::min)
            })
            .fold(0.0_f64, f64::max)
    };
    one_way(a, b).max(one_way(b, a))
}

struct BodyReader<'a> {
    surface: Surface,
    spec: &'a Target,
    body: &'a BodySpec,
    scale_n: f64,
    total_height_m: f64,
    scale: Scale,
    /// Canonical joint positions in body-normalized N coordinates (keyed by role name in `body.joints`).
    joints_n: BTreeMap<String, (DVec3, Confidence, String)>,
    cuffs: BTreeMap<String, CuffMatch>,
    sections: BTreeMap<String, Result<BodySection, String>>,
}

fn resolve_body_heights(
    joints_world: &BTreeMap<String, (DVec3, Confidence, String)>,
    loop_centroids: &[DVec3],
    lo: DVec3,
    hi: DVec3,
    total_height_m: f64,
) -> (f64, Confidence, f64, Confidence, Vec<String>) {
    let mut evidence = Vec::new();
    let (y_neck, neck_conf) = if let Some((p, conf, src)) = joints_world.get("neck") {
        evidence.push(format!("neck height from {src}"));
        (p.y, *conf)
    } else if let Some((_, c)) = loop_centroids
        .iter()
        .enumerate()
        .filter(|(_, c)| c.x.abs() < total_height_m * 0.15 && c.y > total_height_m.mul_add(0.75, lo.y))
        .max_by(|a, b| a.1.y.total_cmp(&b.1.y))
    {
        evidence.push("neck height from top midline open boundary loop".into());
        (c.y, Confidence::Geometric)
    } else {
        evidence.push("neck height from body vertical maximum".into());
        (hi.y, Confidence::Geometric)
    };

    let (y_ankle, ankle_conf) = match (joints_world.get("ankle_l"), joints_world.get("ankle_r")) {
        (Some((l, cl, sl)), Some((r, cr, sr))) => {
            evidence.push(format!("ankle height from mean of {sl} and {sr}"));
            (f64::midpoint(l.y, r.y), (*cl).min(*cr))
        }
        (Some((p, c, s)), None) | (None, Some((p, c, s))) => {
            evidence.push(format!("ankle height from {s}"));
            (p.y, *c)
        }
        (None, None) => {
            let low_loops: Vec<DVec3> = loop_centroids
                .iter()
                .copied()
                .filter(|c| c.y < total_height_m.mul_add(0.18, lo.y))
                .collect();
            if low_loops.is_empty() {
                evidence.push("ankle height from body vertical minimum".into());
                (lo.y, Confidence::Geometric)
            } else {
                #[allow(clippy::cast_precision_loss)]
                let y = low_loops.iter().map(|c| c.y).sum::<f64>() / low_loops.len() as f64;
                evidence.push("ankle height from lowest open boundary loop(s)".into());
                (y, Confidence::Geometric)
            }
        }
    };
    (y_neck, neck_conf, y_ankle, ankle_conf, evidence)
}

impl<'a> BodyReader<'a> {
    fn new(mut surface: Surface, spec: &'a Target, body: &'a BodySpec, hints: &Hints) -> Result<Self, Error> {
        let turn = if hints.turn {
            DMat3::from_diagonal(DVec3::new(-1.0, 1.0, -1.0))
        } else {
            DMat3::IDENTITY
        };
        let axes = turn * DMat3::from_rotation_x(hints.pitch.to_radians());
        surface.reframe(axes, DVec3::ZERO, 1.0);

        let (lo, hi) = surface
            .used()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), v| {
                (l.min(surface.at[v]), h.max(surface.at[v]))
            });
        if !lo.is_finite() || !hi.is_finite() || hi.y <= lo.y {
            return Err(Error(
                "body surface needs finite geometry with positive vertical height".into(),
            ));
        }
        let total_height_m = hi.y - lo.y;

        let mut joints_world: BTreeMap<String, (DVec3, Confidence, String)> = BTreeMap::new();
        let inv_axes = axes.transpose();
        for (role, joint_name) in &body.joints {
            if let Some(&pos) = hints.joints.get(joint_name) {
                let v = inv_axes * DVec3::from(pos);
                if v.is_finite() {
                    joints_world.insert(role.clone(), (v, Confidence::Given, format!("joint {joint_name}")));
                    continue;
                }
            }
            if let Some(hit) = surface.landmarks.get(joint_name) {
                joints_world.insert(
                    role.clone(),
                    (hit.p, Confidence::Confirmed, format!("landmark {joint_name}")),
                );
            }
        }

        let raw_loops = surface.loops();
        let loop_centroids: Vec<DVec3> = raw_loops
            .iter()
            .map(|chain| {
                #[allow(clippy::cast_precision_loss)]
                let n = chain.len().max(1) as f64;
                chain.iter().map(|&v| surface.at[v]).sum::<DVec3>() / n
            })
            .collect();

        let (y_neck, neck_conf, y_ankle, ankle_conf, evidence) =
            resolve_body_heights(&joints_world, &loop_centroids, lo, hi, total_height_m);

        let scale_n = y_neck - y_ankle;
        if !scale_n.is_finite() || scale_n <= 0.0 {
            return Err(Error(
                "body scale N requires neck height strictly above ankle height".into(),
            ));
        }

        let x_mid = match (joints_world.get("hip_l"), joints_world.get("hip_r")) {
            (Some((l, _, _)), Some((r, _, _))) => f64::midpoint(l.x, r.x),
            _ => f64::midpoint(lo.x, hi.x),
        };
        let z_mid = joints_world
            .get("pelvis")
            .map_or_else(|| f64::midpoint(lo.z, hi.z), |(p, _, _)| p.z);
        let origin = DVec3::new(x_mid, y_ankle, z_mid);
        surface.reframe(DMat3::IDENTITY, origin, scale_n);

        let joints_n: BTreeMap<String, (DVec3, Confidence, String)> = joints_world
            .into_iter()
            .map(|(k, (p, conf, src))| (k, ((p - origin) / scale_n, conf, src)))
            .collect();

        let conf = neck_conf.min(ankle_conf);
        let scale = Scale {
            e: scale_n,
            origin: (axes * origin).to_array(),
            axes: axes.to_cols_array_2d(),
            eye_confidence: conf,
            confidence: conf,
            evidence,
        };

        let mut reader = Self {
            surface,
            spec,
            body,
            scale_n,
            total_height_m,
            scale,
            joints_n,
            cuffs: BTreeMap::new(),
            sections: BTreeMap::new(),
        };
        reader.match_cuffs(&raw_loops);
        reader.extract_sections();
        Ok(reader)
    }

    fn match_cuffs(&mut self, raw_loops: &[Vec<usize>]) {
        let mut used = vec![false; raw_loops.len()];
        let centroids: Vec<DVec3> = raw_loops
            .iter()
            .map(|chain| {
                #[allow(clippy::cast_precision_loss)]
                let n = chain.len().max(1) as f64;
                chain.iter().map(|&v| self.surface.at[v]).sum::<DVec3>() / n
            })
            .collect();

        for (role, spec) in &self.body.cuffs {
            if let Some((idx, conf, why)) = self.find_cuff_loop(spec, &centroids, &used) {
                used[idx] = true;
                let vertices = raw_loops[idx].clone();
                let hits = vertices.iter().map(|&v| self.surface.vertex(v)).collect();
                self.cuffs.insert(
                    role.clone(),
                    CuffMatch {
                        vertices,
                        hits,
                        confidence: conf,
                        evidence: vec![why],
                    },
                );
            }
        }
    }

    fn find_cuff_loop(
        &self,
        spec: &CuffRoleSpec,
        centroids: &[DVec3],
        used: &[bool],
    ) -> Option<(usize, Confidence, String)> {
        let side_ok = |c: DVec3| match spec.side {
            CuffSide::Midline => c.x.abs() <= spec.max_radius_n,
            CuffSide::Left => c.x > 0.0,
            CuffSide::Right => c.x < 0.0,
        };
        if let Some((joint_p, conf, src)) = self.joints_n.get(&spec.joint) {
            let best = centroids
                .iter()
                .enumerate()
                .filter(|&(i, &c)| !used[i] && side_ok(c))
                .map(|(i, &c)| (i, c.distance(*joint_p)))
                .filter(|&(_, d)| d <= spec.max_radius_n)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((idx, d)) = best {
                return Some((idx, *conf, format!("open boundary loop {d:.3} N from {src}")));
            }
        }
        // Geometric fallback using height window and side.
        let candidates: Vec<(usize, DVec3)> = centroids
            .iter()
            .enumerate()
            .filter(|&(i, &c)| !used[i] && side_ok(c) && (spec.min_t..=spec.max_t).contains(&c.y))
            .map(|(i, &c)| (i, c))
            .collect();
        let chosen = match spec.side {
            CuffSide::Midline => candidates
                .into_iter()
                .min_by(|a, b| a.1.x.abs().total_cmp(&b.1.x.abs())),
            CuffSide::Left | CuffSide::Right => {
                if spec.max_t <= 0.25 {
                    candidates.into_iter().min_by(|a, b| a.1.y.total_cmp(&b.1.y))
                } else {
                    candidates
                        .into_iter()
                        .max_by(|a, b| a.1.x.abs().total_cmp(&b.1.x.abs()))
                }
            }
        };
        chosen.map(|(idx, c)| {
            (
                idx,
                Confidence::Geometric,
                format!("open boundary loop matched geometrically at t = {:.3}", c.y),
            )
        })
    }

    fn torso_loop_at(&self, level_t: f64) -> Option<SliceLoop> {
        let segs = self.surface.slice(1, level_t);
        let loops = stitch_loops(&segs);
        let summarized: Vec<SliceLoop> = loops
            .into_iter()
            .map(|hits| summarize_loop(hits, DVec3::X, DVec3::Z))
            .collect();
        if summarized.is_empty() {
            return None;
        }
        // Require a trunk loop enclosing or straddling the midline (x = 0); never fall back to a single limb loop.
        let enclosing = summarized
            .iter()
            .enumerate()
            .filter(|(_, l)| loop_encloses_x(&l.hits, 0.0, l.centroid.z))
            .max_by(|a, b| a.1.perimeter_n.total_cmp(&b.1.perimeter_n))
            .map(|(i, _)| i);
        let idx = enclosing.or_else(|| {
            summarized
                .iter()
                .enumerate()
                .filter(|(_, l)| l.right.p.x < 0.0 && l.left.p.x > 0.0)
                .max_by(|a, b| a.1.perimeter_n.total_cmp(&b.1.perimeter_n))
                .map(|(i, _)| i)
        })?;
        Some(summarized.into_iter().nth(idx).expect("valid index"))
    }

    fn compute_torso_section(&self, name: &str, spec: &TorsoSectionSpec) -> Result<BodySection, String> {
        let levels: Vec<f64> = if let Some([lo, hi]) = spec.window {
            let step = spec.step.unwrap_or(0.01).max(1e-4);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps = ((hi - lo) / step).round().max(1.0) as u32;
            (0..=steps)
                .map(|i| (hi - lo).mul_add(f64::from(i) / f64::from(steps), lo))
                .collect()
        } else {
            vec![spec.level]
        };

        let mut candidates = Vec::new();
        for t in levels {
            if let Some(sl) = self.torso_loop_at(t) {
                candidates.push((t, sl));
            }
        }
        if candidates.is_empty() {
            return Err(format!("torso section {name} intersects no closed trunk loop"));
        }
        let (chosen_t, chosen) = match spec.mode {
            TorsoSectionMode::Fixed => candidates
                .into_iter()
                .min_by(|a, b| (a.0 - spec.level).abs().total_cmp(&(b.0 - spec.level).abs()))
                .expect("nonempty"),
            TorsoSectionMode::MinWidth => candidates
                .into_iter()
                .min_by(|a, b| a.1.width_n.total_cmp(&b.1.width_n))
                .expect("nonempty"),
            TorsoSectionMode::MaxWidth => candidates
                .into_iter()
                .max_by(|a, b| a.1.width_n.total_cmp(&b.1.width_n))
                .expect("nonempty"),
            TorsoSectionMode::MaxFront => candidates
                .into_iter()
                .max_by(|a, b| a.1.front.p.z.total_cmp(&b.1.front.p.z))
                .expect("nonempty"),
            TorsoSectionMode::MinDepth => candidates
                .into_iter()
                .min_by(|a, b| a.1.depth_n.total_cmp(&b.1.depth_n))
                .expect("nonempty"),
        };
        Ok(BodySection {
            level: chosen_t,
            width_n: chosen.width_n,
            depth_n: chosen.depth_n,
            circumference_m: chosen.perimeter_n * self.scale_n,
            left: chosen.left,
            right: chosen.right,
            front: chosen.front,
            back: chosen.back,
            confidence: Confidence::Geometric,
            evidence: vec![format!("horizontal torso loop at t = {:.3}", chosen_t)],
        })
    }

    fn compute_limb_section(&self, name: &str, spec: &LimbSectionSpec) -> Result<BodySection, String> {
        let (a, ca, sa) = self
            .joints_n
            .get(&spec.from)
            .ok_or_else(|| format!("limb section {name} needs joint {}", spec.from))?;
        let (b, cb, sb) = self
            .joints_n
            .get(&spec.to)
            .ok_or_else(|| format!("limb section {name} needs joint {}", spec.to))?;
        let axis = (*b - *a)
            .try_normalize()
            .ok_or_else(|| format!("limb section {name}: coincident joints {sa} and {sb}"))?;
        let origin = a.lerp(*b, spec.fraction);
        let segs = self.surface.slice_plane(origin, axis);
        let loops = stitch_loops(&segs);
        if loops.is_empty() {
            return Err(format!("limb section {name} intersects no closed loop"));
        }
        let ref_up = if axis.dot(DVec3::Z).abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::X
        };
        let axis_u = axis.cross(ref_up).normalize();
        let axis_v = axis_u.cross(axis).normalize();
        let best = loops
            .into_iter()
            .map(|hits| summarize_loop(hits, axis_u, axis_v))
            .min_by(|x, y| {
                x.centroid
                    .distance_squared(origin)
                    .total_cmp(&y.centroid.distance_squared(origin))
            })
            .expect("nonempty");
        Ok(BodySection {
            level: origin.y,
            width_n: best.width_n,
            depth_n: best.depth_n,
            circumference_m: best.perimeter_n * self.scale_n,
            left: best.left,
            right: best.right,
            front: best.front,
            back: best.back,
            confidence: (*ca).min(*cb).min(Confidence::Geometric),
            evidence: vec![format!("limb cross-section at {:.2} along {sa} -> {sb}", spec.fraction)],
        })
    }

    fn extract_sections(&mut self) {
        for (name, spec) in &self.body.torso_sections {
            let result = self.compute_torso_section(name, spec);
            self.sections.insert(name.clone(), result);
        }
        for (name, spec) in &self.body.limb_sections {
            let result = self.compute_limb_section(name, spec);
            self.sections.insert(name.clone(), result);
        }
    }

    fn surface_point(&self, hit: &Hit) -> SurfacePoint {
        let (part, face, world) = self.surface.anchor_of(hit);
        SurfacePoint {
            part,
            face,
            barycentric: hit.bary,
            position: world.to_array(),
            at: hit.p.to_array(),
        }
    }

    fn nearest_surface_vertex(&self, point: DVec3) -> Option<Hit> {
        let best = self.surface.used().min_by(|&a, &b| {
            self.surface.at[a]
                .distance_squared(point)
                .total_cmp(&self.surface.at[b].distance_squared(point))
        })?;
        Some(self.surface.vertex(best))
    }

    fn landmark(&self, name: &str) -> Found<Landmark> {
        let Some(def) = self.spec.landmarks.get(name) else {
            return Found::missing(format!("no landmark {name} in the standard"));
        };
        match &def.find {
            Find::BodyJoint(role) => {
                if let Some((pos, conf, src)) = self.joints_n.get(role)
                    && let Some(hit) = self.nearest_surface_vertex(*pos)
                {
                    return Found::Known(Landmark {
                        point: self.surface_point(&hit),
                        confidence: *conf,
                        evidence: vec![format!("surface point nearest {src}")],
                    });
                }
                Found::missing(format!("missing joint {role} for landmark {name}"))
            }
            Find::BodySection { of, end } => match self.sections.get(of) {
                Some(Ok(sec)) => {
                    let hit = match end {
                        BodyEnd::Left => sec.left,
                        BodyEnd::Right => sec.right,
                        BodyEnd::Front => sec.front,
                        BodyEnd::Back => sec.back,
                    };
                    Found::Known(Landmark {
                        point: self.surface_point(&hit),
                        confidence: sec.confidence,
                        evidence: vec![format!("{end:?} end of section {of}").to_lowercase()],
                    })
                }
                Some(Err(why)) => Found::missing(why.clone()),
                None => Found::missing(format!("no section {of} in body standard")),
            },
            _ => Found::missing(format!("unsupported landmark rule for body target on {name}")),
        }
    }

    fn curve(&self, name: &str) -> Found<Curve> {
        let Some(def) = self.spec.curves.get(name) else {
            return Found::missing(format!("no curve {name} in the standard"));
        };
        match &def.kind {
            CurveKind::BodyCuff(role) => self.cuffs.get(role).map_or_else(
                || Found::missing(format!("no open boundary loop matched cuff {role}")),
                |cuff| {
                    Found::Known(Curve {
                        closed: true,
                        silhouette_view: None,
                        points: cuff.hits.iter().map(|h| self.surface_point(h)).collect(),
                        confidence: cuff.confidence,
                        evidence: cuff.evidence.clone(),
                    })
                },
            ),
            _ => Found::missing(format!("unsupported curve kind for body target on {name}")),
        }
    }

    fn section_output(&self, name: &str) -> Found<Section> {
        match self.sections.get(name) {
            Some(Ok(sec)) => Found::Known(Section {
                level: sec.level,
                width: sec.width_n,
                depth: Some(sec.depth_n),
                circumference_m: Some(sec.circumference_m),
                left: self.surface_point(&sec.left),
                right: self.surface_point(&sec.right),
                support: [sec.front.p.z, -sec.back.p.z],
                confidence: sec.confidence,
                evidence: sec.evidence.clone(),
            }),
            Some(Err(why)) => Found::missing(why.clone()),
            None => Found::missing(format!("no section {name} in body standard")),
        }
    }

    fn cuff_symmetry_error_m(&self) -> Result<(f64, Confidence, Vec<String>), String> {
        let mut worst = 0.0_f64;
        let mut conf = Confidence::Given;
        let mut evidence = Vec::new();
        let mut any = self.cuffs.get("neck").is_some_and(|neck| {
            let pts: Vec<DVec3> = neck
                .vertices
                .iter()
                .map(|&v| self.surface.at[v] * self.scale_n)
                .collect();
            worst = worst.max(mirror_loop_error(&pts, &pts));
            conf = conf.min(neck.confidence);
            evidence.push("neck".into());
            true
        });
        for (l_name, r_name) in [("wrist.L", "wrist.R"), ("ankle.L", "ankle.R")] {
            if let (Some(l), Some(r)) = (self.cuffs.get(l_name), self.cuffs.get(r_name)) {
                let lp: Vec<DVec3> = l.vertices.iter().map(|&v| self.surface.at[v] * self.scale_n).collect();
                let rp: Vec<DVec3> = r.vertices.iter().map(|&v| self.surface.at[v] * self.scale_n).collect();
                worst = worst.max(mirror_loop_error(&lp, &rp));
                conf = conf.min(l.confidence).min(r.confidence);
                evidence.push(format!("{l_name}/{r_name}"));
                any = true;
            }
        }
        if !any {
            return Err("no symmetrical cuff loops detected".into());
        }
        Ok((worst, conf, evidence))
    }

    fn arm_angle_deg(
        &self,
        upper_l: &str,
        lower_l: &str,
        upper_r: &str,
        lower_r: &str,
    ) -> Result<(f64, Confidence, Vec<String>), String> {
        let mut angles = Vec::new();
        let mut conf = Confidence::Given;
        let mut ev = Vec::new();
        for (u, l) in [(upper_l, lower_l), (upper_r, lower_r)] {
            if let (Some((pu, cu, su)), Some((pl, cl, sl))) = (self.joints_n.get(u), self.joints_n.get(l)) {
                let d = *pl - *pu;
                let horiz = d.x.abs().hypot(d.z);
                if horiz > 1e-6 || d.y.abs() > 1e-6 {
                    angles.push((-d.y).atan2(horiz).to_degrees());
                    conf = conf.min(*cu).min(*cl);
                    ev.push(format!("{su}->{sl}"));
                }
            }
        }
        if angles.is_empty() {
            Err("arm A-pose angle needs shoulder and elbow joints".into())
        } else {
            #[allow(clippy::cast_precision_loss)]
            Ok((angles.iter().sum::<f64>() / angles.len() as f64, conf, ev))
        }
    }

    fn section_circumference_mean(&self, sections: &[String]) -> Result<(f64, Confidence, Vec<String>), String> {
        let mut sum = 0.0;
        let mut count = 0_usize;
        let mut conf = Confidence::Given;
        let mut ev = Vec::new();
        for s in sections {
            if let Some(Ok(sec)) = self.sections.get(s) {
                sum += sec.circumference_m;
                count += 1;
                conf = conf.min(sec.confidence);
                ev.push(s.clone());
            }
        }
        if count == 0 {
            Err(format!("no section available among {}", sections.join(", ")))
        } else {
            #[allow(clippy::cast_precision_loss)]
            Ok((sum / count as f64, conf, ev))
        }
    }

    fn evaluate_metric(&self, name: &str, measure: &Measure) -> Result<(f64, Confidence, Vec<String>), String> {
        match measure {
            Measure::BodyHeightN => Ok((self.scale_n, self.scale.confidence, self.scale.evidence.clone())),
            Measure::BodyTotalHeight => Ok((
                self.total_height_m,
                Confidence::Geometric,
                vec!["full vertical mesh span".into()],
            )),
            Measure::BodyLegRatio => match (self.joints_n.get("hip_l"), self.joints_n.get("hip_r")) {
                (Some((l, cl, sl)), Some((r, cr, sr))) => {
                    Ok((f64::midpoint(l.y, r.y), (*cl).min(*cr), vec![sl.clone(), sr.clone()]))
                }
                (Some((p, c, s)), None) | (None, Some((p, c, s))) => Ok((p.y, *c, vec![s.clone()])),
                (None, None) => match self.sections.get("hip") {
                    Some(Ok(sec)) => Ok((sec.level, sec.confidence, sec.evidence.clone())),
                    _ => Err("leg ratio needs hip joints (thigh.L/thigh.R) or hip section".into()),
                },
            },
            Measure::BodyJointSpan { a, b } => match (self.joints_n.get(a), self.joints_n.get(b)) {
                (Some((pa, ca, sa)), Some((pb, cb, sb))) => {
                    Ok((pa.distance(*pb), (*ca).min(*cb), vec![sa.clone(), sb.clone()]))
                }
                _ => Err(format!("joint span needs both {a} and {b}")),
            },
            Measure::BodySectionWidth(sec_name) => match self.sections.get(sec_name) {
                Some(Ok(sec)) => Ok((sec.width_n, sec.confidence, vec![sec_name.clone()])),
                Some(Err(why)) => Err(why.clone()),
                None => Err(format!("no section {sec_name}")),
            },
            Measure::BodySectionCircumference { sections } => self.section_circumference_mean(sections),
            Measure::BodySectionRatio { of, to, circumference } => {
                match (self.sections.get(of), self.sections.get(to)) {
                    (Some(Ok(a)), Some(Ok(b))) => {
                        let (num, den) = if *circumference {
                            (a.circumference_m, b.circumference_m)
                        } else {
                            (a.width_n, b.width_n)
                        };
                        if den <= 0.0 {
                            Err(format!("section {to} has zero denominator"))
                        } else {
                            Ok((num / den, a.confidence.min(b.confidence), vec![of.clone(), to.clone()]))
                        }
                    }
                    (Some(Err(why)), _) | (_, Some(Err(why))) => Err(why.clone()),
                    _ => Err(format!("ratio needs sections {of} and {to}")),
                }
            }
            Measure::BodyBustProjection { bust, reference } => {
                match (self.sections.get(bust), self.sections.get(reference)) {
                    (Some(Ok(b)), Some(Ok(r))) => Ok((
                        b.front.p.z - r.front.p.z,
                        b.confidence.min(r.confidence),
                        vec![bust.clone(), reference.clone()],
                    )),
                    (Some(Err(why)), _) | (_, Some(Err(why))) => Err(why.clone()),
                    _ => Err(format!("bust projection needs sections {bust} and {reference}")),
                }
            }
            Measure::BodyArmAngle {
                upper_l,
                lower_l,
                upper_r,
                lower_r,
            } => self.arm_angle_deg(upper_l, lower_l, upper_r, lower_r),
            Measure::BodyCuffVertices(role) => self.cuffs.get(role).map_or_else(
                || Err(format!("no open boundary loop matched cuff {role}")),
                |cuff| {
                    #[allow(clippy::cast_precision_loss)]
                    Ok((cuff.vertices.len() as f64, cuff.confidence, cuff.evidence.clone()))
                },
            ),
            Measure::BodyCuffSymmetryError => self.cuff_symmetry_error_m(),
            _ => Err(format!("unsupported metric kind for body target on {name}")),
        }
    }

    fn metric(&self, name: &str) -> Found<Metric> {
        let def = &self.spec.metrics[name];
        match self.evaluate_metric(name, &def.of) {
            Err(why) => Found::missing(why),
            Ok((value, _, _)) if !value.is_finite() => {
                Found::missing(format!("{name} is not finite; check the metric inputs"))
            }
            Ok((value, confidence, evidence)) => Found::Known(Metric {
                value,
                unit: def.unit.clone(),
                confidence,
                evidence,
                band: None,
            }),
        }
    }
}

pub fn extract_body(
    meshes: &BTreeMap<SemanticPath, Mesh>,
    positions: &Positions,
    spec: &Target,
    body: &BodySpec,
    target: &str,
    parts: &[SemanticPath],
    hints: &Hints,
) -> Result<Report, Error> {
    let surface = Surface::new(meshes, &BTreeMap::new(), positions, parts, None, hints)?;
    let reader = BodyReader::new(surface, spec, body, hints)?;

    let landmarks = spec
        .landmarks
        .keys()
        .map(|name| (name.clone(), reader.landmark(name)))
        .collect();
    let curves = spec
        .curves
        .keys()
        .map(|name| (name.clone(), reader.curve(name)))
        .collect();
    let sections = spec
        .sections
        .keys()
        .map(|name| (name.clone(), reader.section_output(name)))
        .collect();
    let metrics = spec
        .metrics
        .keys()
        .map(|name| (name.clone(), reader.metric(name)))
        .collect();
    let volumes = spec
        .volumes
        .keys()
        .map(|name| {
            (
                name.clone(),
                Unknown {
                    unknown: "body volumes are not fitted by this reader".into(),
                },
            )
        })
        .collect();

    Ok(Report {
        target: target.to_owned(),
        parts: parts.to_vec(),
        scale: Found::Known(reader.scale),
        landmarks,
        curves,
        sections,
        volumes,
        metrics,
    })
}
