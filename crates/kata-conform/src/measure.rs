use std::collections::BTreeSet;

use kata_lib::mesh::position_remap;

use crate::subject::{Got, Point, Subject, merge};
use crate::{Band, Error, Evidence, Frame, Item, Metric, Status, Unit};

#[derive(Clone, Copy)]
pub enum Dim {
    Length,
    Ratio,
    Count,
    Degrees,
    Fraction,
}

pub struct Measured {
    value: f64,
    dim: Dim,
    evidence: Evidence,
    location: Option<Point>,
}

pub struct FrameData {
    face: Got<Face>,
    chin: Got<Point>,
    crown: Got<Point>,
    ground: Got<Point>,
    evidence: Evidence,
}

struct Face {
    points: Vec<Point>,
    center: f64,
    width: f64,
}

fn real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1);
    let rank = q / 100.0 * real(last);
    let low = (0..=last).rev().find(|&i| real(i) <= rank).unwrap_or(0);
    let high = (low + 1).min(last);
    sorted.get(low).map_or(f64::NAN, |&below| {
        (sorted[high] - below).mul_add(rank - real(low), below)
    })
}

fn span(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values.fold(None, |range, v| match range {
        None => Some((v, v)),
        Some((low, high)) => Some((low.min(v), high.max(v))),
    })
}

fn ptp(values: impl Iterator<Item = f64>) -> f64 {
    span(values).map_or(0.0, |(low, high)| high - low)
}

fn distance(a: Point, b: Point) -> f64 {
    (a[2] - b[2])
        .mul_add(a[2] - b[2], (a[1] - b[1]).mul_add(a[1] - b[1], (a[0] - b[0]).powi(2)))
        .sqrt()
}

fn centroid(points: &[Point]) -> Option<Point> {
    (!points.is_empty()).then(|| {
        let n = real(points.len());
        [0, 1, 2].map(|axis| points.iter().map(|p| p[axis]).sum::<f64>() / n)
    })
}

fn linspace(from: f64, to: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| from + (to - from) * real(i) / real(count.max(2) - 1))
        .collect()
}

fn highest(points: &[Point]) -> Option<Point> {
    points.iter().copied().max_by(|a, b| a[1].total_cmp(&b[1]))
}

fn lowest(points: &[Point]) -> Option<Point> {
    points.iter().copied().min_by(|a, b| a[1].total_cmp(&b[1]))
}

fn face(subject: &Subject, evidence: &mut Evidence) -> Got<Face> {
    let points = subject.kind_points("face", evidence)?;
    if points.is_empty() {
        return Err(vec!["face vertices".into()]);
    }
    let center = percentile(&points.iter().map(|p| p[0]).collect::<Vec<_>>(), 50.0);
    let width = ptp(points.iter().map(|p| p[0]));
    Ok(Face { points, center, width })
}

fn chin(subject: &Subject, face: &Face) -> Got<Point> {
    let rule = &subject.geometry.method.chin;
    let depth: Vec<f64> = face.points.iter().map(|p| p[2]).collect();
    let front = percentile(&depth, rule.front_percentile);
    let near: Vec<Point> = face
        .points
        .iter()
        .copied()
        .filter(|p| (p[0] - face.center).abs() < rule.midline * face.width && p[2] > front)
        .collect();
    lowest(&near).ok_or_else(|| vec!["face vertices in front of the face's middle, near its midline".into()])
}

fn crown(subject: &Subject, face: &Got<Face>, chin: &Got<Point>, evidence: &mut Evidence) -> Got<Point> {
    let rule = &subject.geometry.method.crown;
    let on_head = |kind: &str, evidence: &mut Evidence| -> Vec<Point> {
        let mut out = Vec::new();
        for surface in subject.surfaces(kind) {
            let mesh = &subject.tree.parts[surface.path];
            let points = subject.points(surface.path);
            let before = out.len();
            out.extend(
                surface
                    .vertices(mesh)
                    .into_iter()
                    .filter(|&v| subject.joint_of(mesh, v) == Some(rule.joint.as_str()))
                    .map(|v| points[v]),
            );
            if out.len() > before {
                evidence.parts.push(surface.label.clone());
            }
        }
        out
    };
    if subject.surfaces("hair").is_empty() {
        let mut skull = on_head("face", evidence);
        skull.extend(on_head("skin", evidence));
        let top =
            highest(&skull).ok_or_else(|| vec![format!("hair surface, or face or skin skinned to {}", rule.joint)]);
        let (top, chin) = merge(top, chin.clone())?;
        evidence.notes.push(format!(
            "crown: no hair surface; skull top over skull_fraction {}",
            rule.skull_fraction
        ));
        let y = chin[1] + (top[1] - chin[1]) / rule.skull_fraction;
        return Ok([top[0], y, top[2]]);
    }
    let cap = on_head("hair", evidence);
    let head = subject.joint(&rule.joint, evidence);
    let face = face.as_ref().map_err(Clone::clone);
    let (head, face) = merge(head, face)?;
    let depth: Vec<f64> = face.points.iter().map(|p| p[2]).collect();
    let middle = f64::midpoint(head[2], percentile(&depth, rule.front_percentile));
    let column: Vec<Point> = cap
        .iter()
        .copied()
        .filter(|p| {
            (p[0] - head[0]).abs() < rule.column_width * face.width
                && (p[2] - middle).abs() < rule.column_depth * face.width
        })
        .collect();
    if let Some(top) = highest(&column) {
        evidence.notes.push(format!(
            "crown: top of the hair skinned to {} in the column above the face",
            rule.joint
        ));
        return Ok(top);
    }
    if let Some(top) = highest(&cap) {
        evidence
            .notes
            .push(format!("crown: highest hair skinned to {}", rule.joint));
        return Ok(top);
    }
    let mut hair = Vec::new();
    for surface in subject.surfaces("hair") {
        let points = subject.points(surface.path);
        hair.extend(
            surface
                .vertices(&subject.tree.parts[surface.path])
                .into_iter()
                .map(|v| points[v]),
        );
    }
    evidence.notes.push("crown: highest hair vertex".into());
    highest(&hair).ok_or_else(|| vec!["hair vertices".into()])
}

pub fn frame(subject: &Subject) -> FrameData {
    let mut evidence = Evidence::default();
    let face = face(subject, &mut evidence);
    let chin = face.as_ref().map_err(Clone::clone).and_then(|face| chin(subject, face));
    let crown = crown(subject, &face, &chin, &mut evidence);
    let segment = &subject.geometry.method.segments.ground;
    let ground = lowest(&subject.skinned(segment, None, &mut evidence))
        .ok_or_else(|| vec![format!("a vertex skinned to {}", segment.join(", "))]);
    FrameData {
        face,
        chin,
        crown,
        ground,
        evidence,
    }
}

impl FrameData {
    fn head(&self) -> Got<f64> {
        merge(self.crown.clone(), self.chin.clone()).map(|(crown, chin)| crown[1] - chin[1])
    }

    fn stature(&self) -> Got<f64> {
        merge(self.crown.clone(), self.ground.clone()).map(|(crown, ground)| crown[1] - ground[1])
    }

    fn face(&self) -> Got<&Face> {
        self.face.as_ref().map_err(Clone::clone)
    }

    pub fn report(&self, subject: &Subject) -> Frame {
        let mut missing = Vec::new();
        let mut get = |got: Got<f64>| {
            got.map_err(|m| {
                for item in m {
                    if !missing.contains(&item) {
                        missing.push(item);
                    }
                }
            })
            .ok()
        };
        let mut evidence = self.evidence.clone();
        if subject.sign[0] < 0.0 || subject.sign[2] < 0.0 {
            evidence.notes.push(format!(
                "measured with x times {} and z times {} so the character's left is +X and it faces +Z",
                subject.sign[0], subject.sign[2]
            ));
        }
        Frame {
            chin: get(self.chin.clone().map(|p| p[1])),
            crown: get(self.crown.clone().map(|p| p[1])),
            ground: get(self.ground.clone().map(|p| p[1])),
            head: get(self.head()),
            stature: get(self.stature()),
            evidence,
            missing,
        }
    }
}

const fn length(value: f64, evidence: Evidence, location: Option<Point>) -> Measured {
    Measured {
        value,
        dim: Dim::Length,
        evidence,
        location,
    }
}

const fn of(dim: Dim, value: f64, evidence: Evidence, location: Option<Point>) -> Measured {
    Measured {
        value,
        dim,
        evidence,
        location,
    }
}

struct Opening {
    size: usize,
    rings: usize,
    points: Vec<Point>,
    evidence: Evidence,
}

fn opening(subject: &Subject, prefixes: &[String]) -> Got<Opening> {
    let loops = &subject.geometry.method.loops;
    let pattern: Vec<String> = prefixes.iter().map(|p| format!("{p}.*")).collect();
    let marked = |name: &str, prefix: &str| name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('.'));
    let surface = subject.surfaces("face").iter().find(|surface| {
        let mesh = &subject.tree.parts[surface.path];
        prefixes
            .iter()
            .all(|prefix| mesh.landmarks.keys().any(|name| marked(name, prefix)))
    });
    let Some(surface) = surface else {
        return Err(vec![format!("landmarks {} on a face surface", pattern.join(" and "))]);
    };
    let mesh = &subject.tree.parts[surface.path];
    let weld = position_remap(&mesh.positions);
    let ids: BTreeSet<u32> = mesh
        .landmarks
        .iter()
        .filter(|(name, _)| prefixes.iter().any(|prefix| marked(name, prefix)))
        .filter_map(|(_, anchor)| Subject::anchor_vertex(mesh, anchor))
        .map(|vertex| weld[vertex])
        .collect();
    let skip: BTreeSet<u32> = loops
        .interior_regions
        .iter()
        .filter_map(|region| mesh.regions.get(region))
        .flat_map(|faces| faces.iter().copied())
        .collect();
    let mut next = vec![Vec::new(); mesh.positions.len()];
    for (face, corners) in (0_u32..).zip(mesh.indices.iter()) {
        if skip.contains(&face) {
            continue;
        }
        let corners = corners.map(|v| weld[v as usize]);
        for a in corners {
            for b in corners {
                if a != b {
                    next[a as usize].push(b);
                }
            }
        }
    }
    let mut seen = ids.clone();
    let mut frontier = ids.clone();
    let mut sizes = Vec::new();
    for _ in 0..loops.ring_depth {
        let ring: BTreeSet<u32> = frontier
            .iter()
            .flat_map(|&v| next[v as usize].iter().copied())
            .filter(|v| !seen.contains(v))
            .collect();
        seen.extend(&ring);
        sizes.push(ring.len());
        frontier = ring;
    }
    let rings = sizes
        .iter()
        .take_while(|&&size| {
            sizes
                .first()
                .is_some_and(|&first| size.abs_diff(first) <= loops.ring_tolerance)
        })
        .count();
    let points = subject.points(surface.path);
    let mut evidence = Evidence {
        parts: vec![surface.label.clone()],
        landmarks: pattern,
        ..Evidence::default()
    };
    evidence.notes.push(format!("ring vertex counts outward: {sizes:?}"));
    Ok(Opening {
        size: ids.len(),
        rings,
        points: ids.iter().map(|&v| points[v as usize]).collect(),
        evidence,
    })
}

fn widths(subject: &Subject, id: &str) -> Got<Measured> {
    let rule = &subject.geometry.method.widths;
    let segments = &subject.geometry.method.segments;
    let mut evidence = Evidence::default();
    let joints = subject.joints(["upper_arm.L", "upper_arm.R", "thigh.L", "thigh.R"], &mut evidence)?;
    let [arm_l, arm_r, thigh_l, thigh_r] = joints;
    let leg = f64::midpoint(thigh_l[1], thigh_r[1]);
    let shoulder = f64::midpoint(arm_l[1], arm_r[1]);
    let reach = shoulder - leg;
    let center = f64::midpoint(arm_l[0], arm_r[0]);
    let hips = id == "hip_width";
    let segment = if hips { &segments.hips } else { &segments.torso };
    let points = subject.skinned(segment, Some("skin"), &mut evidence);
    if points.len() < rule.min_vertices {
        return Err(vec![format!(
            "at least {} skin vertices skinned to {}",
            rule.min_vertices,
            segment.join(", ")
        )]);
    }
    let rows = if hips {
        linspace(
            rule.hip_reach.mul_add(-reach, leg),
            rule.hip_reach.mul_add(reach, leg),
            rule.hip_rows,
        )
    } else {
        linspace(rule.from.mul_add(reach, leg), rule.to.mul_add(reach, leg), rule.rows)
    };
    let band = rule.band * reach;
    let measured: Vec<(f64, f64, f64)> = rows
        .iter()
        .filter(|&&y| match id {
            "chest_width" => y > rule.chest_above.mul_add(reach, leg),
            "waist_width" => {
                y > rule.waist_between[0].mul_add(reach, leg) && y < rule.waist_between[1].mul_add(reach, leg)
            }
            _ => true,
        })
        .filter_map(|&y| {
            let row: Vec<&Point> = points.iter().filter(|p| (p[1] - y).abs() < band).collect();
            let side = |sign: f64| -> Vec<f64> {
                row.iter()
                    .map(|p| (p[0] - center) * sign)
                    .filter(|&x| x > 0.0)
                    .collect()
            };
            let (left, right) = (side(1.0), side(-1.0));
            (left.len() >= rule.min_points && right.len() >= rule.min_points).then(|| {
                let depth = row.iter().map(|p| p[2]).sum::<f64>() / real(row.len());
                (
                    percentile(&left, rule.percentile) + percentile(&right, rule.percentile),
                    y,
                    depth,
                )
            })
        })
        .collect();
    let pick = if id == "waist_width" {
        measured.iter().min_by(|a, b| a.0.total_cmp(&b.0))
    } else {
        measured.iter().max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let Some(&(width, y, z)) = pick else {
        return Err(vec![format!(
            "skin rows with {} vertices on each side in the {id} search range",
            rule.min_points
        )]);
    };
    Ok(length(width, evidence, Some([center, y, z])))
}

fn coverage(subject: &Subject, names: &[String]) -> Measured {
    let missing: Vec<&str> = names
        .iter()
        .filter(|name| !subject.has(name))
        .map(String::as_str)
        .collect();
    let mut evidence = Evidence::default();
    for name in names.iter().filter(|name| subject.has(name)) {
        let _ = subject.joint(name, &mut evidence);
    }
    if !missing.is_empty() {
        evidence.notes.push(format!("absent: {}", missing.join(", ")));
    }
    of(
        Dim::Fraction,
        real(names.len() - missing.len()) / real(names.len().max(1)),
        evidence,
        None,
    )
}

#[allow(clippy::too_many_lines)]
pub fn metric(subject: &Subject, frame: &FrameData, id: &str) -> Option<Got<Measured>> {
    let method = &subject.geometry.method;
    let mut evidence = Evidence::default();
    let chin = || frame.chin.clone();
    Some(match id {
        "stature" => frame
            .stature()
            .map(|s| length(s, frame.evidence.clone(), frame.crown.clone().ok())),
        "heads_tall" => merge(frame.stature(), frame.head())
            .map(|(s, h)| of(Dim::Ratio, s / h, frame.evidence.clone(), frame.crown.clone().ok())),
        "eye_line" => merge(subject.joints(["eye.L", "eye.R"], &mut evidence), chin()).map(|([l, r], chin)| {
            let y = f64::midpoint(l[1], r[1]);
            length(
                y - chin[1],
                evidence,
                Some([f64::midpoint(l[0], r[0]), y, f64::midpoint(l[2], r[2])]),
            )
        }),
        "mouth_line" => merge(opening(subject, &method.loops.mouth), chin()).map(|(mouth, chin)| {
            let at = centroid(&mouth.points);
            length(at.map_or(0.0, |at| at[1]) - chin[1], mouth.evidence, at)
        }),
        "eye_white_width" | "eye_white_height" | "eye_white_gap" => {
            merge(frame.face(), subject.kind_points("eye_white", &mut evidence)).and_then(|(face, white)| {
                let one: Vec<Point> = white.into_iter().filter(|p| p[0] > face.center).collect();
                let at = centroid(&one).ok_or_else(|| vec!["eye-white vertices on the character's left".into()])?;
                let value = match id {
                    "eye_white_width" => ptp(one.iter().map(|p| p[0])),
                    "eye_white_height" => ptp(one.iter().map(|p| p[1])),
                    _ => 2.0 * (span(one.iter().map(|p| p[0])).map_or(0.0, |(low, _)| low) - face.center),
                };
                Ok(length(value, evidence, Some(at)))
            })
        }
        "jaw_width" => merge(merge(frame.face(), chin()), frame.head()).and_then(|((face, chin), head)| {
            let level = method.jaw.level.mul_add(head, chin[1]);
            let row: Vec<Point> = face
                .points
                .iter()
                .copied()
                .filter(|p| (p[1] - level).abs() < method.jaw.band * head)
                .collect();
            if row.len() < method.jaw.min_points {
                return Err(vec![format!(
                    "{} face vertices at the jaw level",
                    method.jaw.min_points
                )]);
            }
            let mut evidence = Evidence::default();
            evidence
                .parts
                .extend(subject.surfaces("face").iter().map(|s| s.label.clone()));
            Ok(length(ptp(row.iter().map(|p| p[0])), evidence, centroid(&row)))
        }),
        "shoulder_width" | "hip_joint_width" => {
            let names = if id == "shoulder_width" {
                ["upper_arm.L", "upper_arm.R"]
            } else {
                ["thigh.L", "thigh.R"]
            };
            subject.joints(names, &mut evidence).map(|[l, r]| {
                let mid = [0, 1, 2].map(|axis| f64::midpoint(l[axis], r[axis]));
                length((l[0] - r[0]).abs(), evidence, Some(mid))
            })
        }
        "chest_width" | "waist_width" | "hip_width" => widths(subject, id),
        "leg_length" | "leg_over_torso" => {
            let joints = subject.joints(["thigh.L", "thigh.R", "neck"], &mut evidence);
            merge(joints, frame.ground.clone()).map(|([l, r, neck], ground)| {
                let leg = f64::midpoint(l[1], r[1]);
                let at = Some([f64::midpoint(l[0], r[0]), leg, f64::midpoint(l[2], r[2])]);
                if id == "leg_length" {
                    length(leg - ground[1], evidence, at)
                } else {
                    of(Dim::Ratio, (leg - ground[1]) / (neck[1] - leg), evidence, at)
                }
            })
        }
        "thigh_over_shin" => {
            subject
                .joints(["thigh.L", "shin.L", "foot.L"], &mut evidence)
                .map(|[thigh, shin, foot]| {
                    of(
                        Dim::Ratio,
                        distance(thigh, shin) / distance(shin, foot),
                        evidence,
                        Some(shin),
                    )
                })
        }
        "upper_arm" => subject
            .joints(["upper_arm.L", "forearm.L"], &mut evidence)
            .map(|[a, b]| length(distance(a, b), evidence, Some(b))),
        "forearm" => subject
            .joints(["forearm.L", "hand.L"], &mut evidence)
            .map(|[a, b]| length(distance(a, b), evidence, Some(b))),
        "hand" => subject.joint("hand.L", &mut evidence).and_then(|hand| {
            let points = subject.skinned(&method.segments.hand, None, &mut evidence);
            let far = points
                .iter()
                .copied()
                .max_by(|a, b| distance(*a, hand).total_cmp(&distance(*b, hand)));
            far.map(|far| length(distance(far, hand), evidence, Some(far)))
                .ok_or_else(|| vec![format!("a vertex skinned to {}", method.segments.hand.join(", "))])
        }),
        "foot" => {
            let points = subject.skinned(&method.segments.foot, None, &mut evidence);
            if points.is_empty() {
                Err(vec![format!("a vertex skinned to {}", method.segments.foot.join(", "))])
            } else {
                Ok(length(ptp(points.iter().map(|p| p[2])), evidence, centroid(&points)))
            }
        }
        "eye_loop" | "eye_rings" | "mouth_loop" | "mouth_rings" => {
            let prefixes = if id.starts_with("eye") {
                &method.loops.eye
            } else {
                &method.loops.mouth
            };
            opening(subject, prefixes).map(|found| {
                let count = if id.ends_with("loop") { found.size } else { found.rings };
                of(Dim::Count, real(count), found.evidence, centroid(&found.points))
            })
        }
        "face_triangles" => {
            let surfaces = subject.surfaces("face");
            if surfaces.is_empty() {
                Err(vec!["face surface".into()])
            } else {
                evidence.parts.extend(surfaces.iter().map(|s| s.label.clone()));
                Ok(of(
                    Dim::Count,
                    real(surfaces.iter().map(|s| s.faces.len()).sum()),
                    evidence,
                    None,
                ))
            }
        }
        "triangles" => Ok(of(
            Dim::Count,
            real(subject.tree.parts.values().map(|mesh| mesh.indices.len()).sum()),
            evidence,
            None,
        )),
        "arm_angle" => subject
            .joints(["upper_arm.L", "forearm.L"], &mut evidence)
            .map(|[a, b]| {
                of(
                    Dim::Degrees,
                    (a[1] - b[1]).atan2((b[0] - a[0]).abs()).to_degrees(),
                    evidence,
                    Some(a),
                )
            }),
        "leg_spread" => subject.joints(["thigh.L", "shin.L"], &mut evidence).map(|[a, b]| {
            of(
                Dim::Degrees,
                (b[0] - a[0]).abs().atan2(a[1] - b[1]).to_degrees(),
                evidence,
                Some(a),
            )
        }),
        "skeleton.humanoid" => Ok(coverage(subject, &subject.geometry.joints.humanoid)),
        "skeleton.fingers" => Ok(coverage(subject, &subject.geometry.joints.fingers)),
        part if part.starts_with("part.") => {
            if subject.kinds.is_empty() {
                return Some(Err(vec![
                    "a part the standard's part rules identify (by path, role or region)".into(),
                ]));
            }
            let kind = &part["part.".len()..];
            let surfaces = subject.surfaces(kind);
            evidence.parts.extend(surfaces.iter().map(|s| s.label.clone()));
            let at = surfaces
                .iter()
                .flat_map(|s| {
                    let points = subject.points(s.path);
                    s.vertices(&subject.tree.parts[s.path])
                        .into_iter()
                        .map(move |v| points[v])
                })
                .collect::<Vec<_>>();
            Ok(of(Dim::Count, real(surfaces.len()), evidence, centroid(&at)))
        }
        _ => return None,
    })
}

pub fn judge(
    id: &str,
    metric: &Metric,
    band: &Band,
    measured: Got<Measured>,
    frame: &FrameData,
    subject: &Subject,
) -> Result<Item, Error> {
    let normalized = measured.and_then(|m| {
        let divisor = match (metric.unit, m.dim) {
            (Unit::Head, Dim::Length) => frame.head()?,
            (Unit::Stature, Dim::Length) => frame.stature()?,
            (Unit::Meters, Dim::Length)
            | (Unit::Ratio, Dim::Ratio)
            | (Unit::Count, Dim::Count)
            | (Unit::Degrees, Dim::Degrees)
            | (Unit::Fraction, Dim::Fraction) => 1.0,
            _ => return Ok(Err(())),
        };
        let mut evidence = m.evidence;
        if matches!(metric.unit, Unit::Head | Unit::Stature) {
            evidence.merge(Evidence {
                notes: vec![format!(
                    "normalized by frame.{}",
                    if metric.unit == Unit::Head { "head" } else { "stature" }
                )],
                ..Evidence::default()
            });
        }
        Ok(Ok((m.value / divisor, evidence, m.location)))
    });
    let (value, status, evidence, location, missing) = match normalized {
        Ok(Err(())) => {
            return Err(Error::Standard(format!(
                "metric {id} has unit {:?}, which its measurement cannot be expressed in",
                metric.unit
            )));
        }
        Ok(Ok((value, evidence, location))) => {
            let [low, high] = band.band;
            let inside = low.is_none_or(|low| value >= low) && high.is_none_or(|high| value <= high);
            let status = if inside { Status::Pass } else { Status::Fail };
            (Some(value), status, evidence, location, Vec::new())
        }
        Err(missing) => {
            let mut unique: Vec<String> = Vec::new();
            for item in missing {
                if !unique.contains(&item) {
                    unique.push(item);
                }
            }
            (None, Status::Unknown, Evidence::default(), None, unique)
        }
    };
    Ok(Item {
        id: id.into(),
        family: metric.family.clone(),
        unit: metric.unit,
        value,
        band: band.band,
        target: band.target,
        status,
        evidence,
        location: location.map(|at| subject.back(at)),
        missing,
    })
}
