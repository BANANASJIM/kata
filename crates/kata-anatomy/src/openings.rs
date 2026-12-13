use glam::{DMat3, DVec3};

use crate::surface::{Hit, Surface};
use crate::{Confidence, Hints, Openings, Outline};

#[derive(Clone, Debug)]
pub struct Opening {
    pub points: Vec<Hit>,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

impl Opening {
    pub fn center(&self) -> DVec3 {
        let (low, high) = self.bounds();
        (low + high) / 2.0
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        self.points
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(low, high), hit| {
                (low.min(hit.p), high.max(hit.p))
            })
    }
}

struct Candidate {
    vertices: Vec<usize>,
    center: DVec3,
    low: DVec3,
    high: DVec3,
}

impl Candidate {
    fn size(&self) -> DVec3 {
        self.high - self.low
    }
}

fn candidates(surface: &Surface, rules: &Openings) -> Vec<Candidate> {
    surface
        .loops()
        .into_iter()
        .filter(|vertices| vertices.len() >= rules.min_vertices)
        .map(|vertices| {
            let points: Vec<DVec3> = vertices.iter().map(|&v| surface.at[v]).collect();
            let low = points.iter().fold(DVec3::INFINITY, |a, &p| a.min(p));
            let high = points.iter().fold(DVec3::NEG_INFINITY, |a, &p| a.max(p));
            Candidate {
                vertices,
                center: (low + high) * 0.5,
                low,
                high,
            }
        })
        .collect()
}

// Scale x before the quadratic fit so the singularity check is unit independent.
fn residual(points: &[DVec3]) -> Option<f64> {
    if points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f64;
    let center = points.iter().sum::<DVec3>() / count;
    let span = points.iter().map(|p| (p.x - center.x).abs()).fold(0.0, f64::max);
    if span <= 0.0 {
        return None;
    }
    let rows: Vec<_> = points
        .iter()
        .map(|p| {
            let x = (p.x - center.x) / span;
            DVec3::new(x * x, x, 1.0)
        })
        .collect();
    let normal: DMat3 = rows
        .iter()
        .map(|r| DMat3::from_cols(*r * r.x, *r * r.y, *r * r.z))
        .sum();
    if normal.determinant() <= f64::EPSILON.sqrt() * count.powi(3) {
        return None;
    }
    let right: DVec3 = rows.iter().zip(points).map(|(r, p)| *r * (p.y - center.y)).sum();
    let fit = normal.inverse() * right;
    let error = rows
        .iter()
        .zip(points)
        .map(|(r, p)| (p.y - center.y - r.dot(fit)).powi(2))
        .sum::<f64>();
    let height = (error / count).sqrt();
    height.is_finite().then_some(height)
}

fn blink<'a>(surface: &Surface, eye: &Candidate, shapes: &[(&'a String, &[DVec3])]) -> Option<(f64, &'a String)> {
    let rest: Vec<_> = eye.vertices.iter().map(|&v| surface.at[v]).collect();
    let height = residual(&rest)?;
    if height <= eye.size().x * f64::EPSILON.sqrt() {
        return None;
    }
    shapes
        .iter()
        .filter_map(|&(name, deltas)| {
            let moved: Vec<_> = eye.vertices.iter().map(|&v| surface.at[v] + deltas[v]).collect();
            let ratio = residual(&moved)? / height;
            ratio.is_finite().then_some((ratio, name))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

fn controls<'a>(surface: &'a Surface, names: &[String], hint: Option<&String>) -> Vec<(&'a String, &'a [DVec3])> {
    surface
        .controls
        .iter()
        .filter(|(name, _)| hint.map_or_else(|| !surface.mapped || names.contains(name), |hint| hint == *name))
        .map(|(name, deltas)| (name, deltas.as_slice()))
        .collect()
}

fn hinted(surface: &Surface, outline: &Outline) -> Result<Opening, String> {
    let (mut points, evidence) = match outline {
        Outline::Ordered(names) => {
            let points = names
                .iter()
                .map(|name| {
                    surface
                        .landmarks
                        .get(name)
                        .copied()
                        .ok_or_else(|| format!("no opening landmark {name} on the selected parts"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            (points, format!("ordered landmarks {}", names.join(", ")))
        }
        Outline::Prefix(prefix) => {
            let prefixed = |key: &str| {
                surface
                    .landmarks
                    .iter()
                    .filter(|(name, _)| name.starts_with(key))
                    .map(|(_, hit)| *hit)
                    .collect::<Vec<_>>()
            };
            // The base labels both lids from the same corner. Walk back along
            // the lower lid and keep each shared corner only once.
            let mut upper = prefixed(&format!("{prefix}.upper."));
            let lower = prefixed(&format!("{prefix}.lower."));
            if upper.is_empty() && lower.is_empty() {
                upper = prefixed(&format!("{prefix}."));
            } else if upper.is_empty() || lower.is_empty() {
                return Err(format!(
                    "incomplete {prefix} lids; supply both upper and lower or an ordered list"
                ));
            } else {
                upper.extend(lower.into_iter().rev());
            }
            (upper, format!("landmarks {prefix}.*"))
        }
    };
    points.dedup_by(|a, b| a.p == b.p);
    if points.len() > 1 && points.first().map(|p| p.p) == points.last().map(|p| p.p) {
        points.pop();
    }
    if points.len() < 3
        || points
            .iter()
            .enumerate()
            .any(|(i, h)| !h.p.is_finite() || points[..i].iter().any(|q| q.p == h.p))
    {
        return Err(format!(
            "{evidence} must outline a loop of at least three distinct finite points in traversal order"
        ));
    }
    let result = Opening {
        points,
        confidence: Confidence::Given,
        evidence: vec![format!("hint: {evidence}")],
    };
    let (low, high) = result.bounds();
    if high.x <= low.x || high.y <= low.y {
        return Err(format!("{evidence} must have positive width and height"));
    }
    Ok(result)
}

fn opening(surface: &Surface, vertices: &[usize], confidence: Confidence, evidence: Vec<String>) -> Opening {
    Opening {
        points: vertices.iter().map(|&v| surface.vertex(v)).collect(),
        confidence,
        evidence,
    }
}

fn names(surface: &Surface) -> String {
    surface
        .parts
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn plausible(eye: &Candidate, rules: &Openings, span: f64) -> bool {
    let size = eye.size();
    let [narrow, wide] = rules.width_fraction;
    let [flat, tall] = rules.aspect;
    (narrow..=wide).contains(&(size.x / span)) && (flat..=tall).contains(&(size.y / size.x))
}

fn mirrored(left: &Candidate, right: &Candidate, mid: f64, rules: &Openings) -> bool {
    let width = left.size().x.max(right.size().x);
    let a = left.center - DVec3::X * mid;
    let b = right.center - DVec3::X * mid;
    a.x >= rules.apart * width
        && -b.x >= rules.apart * width
        && (a.x + b.x).abs() <= rules.mirror * width
        && (a.y - b.y).abs() <= rules.level * width
        && (a.z - b.z).abs() <= rules.mirror * width
        && (left.size().x - right.size().x).abs() <= rules.mirror * width
        && (left.size().y - right.size().y).abs() <= rules.mirror * width
}

pub fn eyes(surface: &Surface, rules: &Openings, hints: &Hints) -> Result<[Opening; 2], String> {
    if let Some(eyes) = &hints.eyes {
        return Ok([hinted(surface, &eyes.left)?, hinted(surface, &eyes.right)?]);
    }
    let shapes = controls(surface, &rules.closing_expressions, hints.blink.as_ref());
    if let Some(name) = &hints.blink
        && shapes.is_empty()
    {
        return Err(format!(
            "the blink hint names control {name}, which none of {} has",
            names(surface)
        ));
    }
    let (min, max) = surface
        .used()
        .map(|v| surface.at[v].x)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    let mid = min.midpoint(max);
    let found: Vec<_> = candidates(surface, rules)
        .into_iter()
        .filter(|eye| plausible(eye, rules, max - min))
        .collect();
    let mut pairs = Vec::new();
    for left in &found {
        for right in &found {
            if !mirrored(left, right, mid, rules) {
                continue;
            }
            let area = left.size().x.mul_add(left.size().y, right.size().x * right.size().y);
            let closes = |eye| blink(surface, eye, &shapes).filter(|(ratio, _)| *ratio <= rules.closure);
            let confirmation = closes(left).zip(closes(right));
            pairs.push((left, right, confirmation, area));
        }
    }
    let remedy =
        r#"select the centred face parts or pass hints eyes={"L": prefix, "R": prefix} with ordered landmarks"#;
    pairs.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut confirmed = pairs.iter().filter(|p| p.2.is_some());
    let best = confirmed.next();
    let Some(&(left, right, closure, area)) = best.or_else(|| pairs.first()) else {
        return Err(format!(
            "no mirrored pair of complete eye loops on {}; {remedy}",
            names(surface)
        ));
    };
    let mut evidence = vec![format!(
        "boundary loops of {} and {} vertices on {}, mirrored about the surface centre x = {mid:.6}",
        left.vertices.len(),
        right.vertices.len(),
        names(surface)
    )];
    let confidence = if let Some(((l, lm), (r, rm))) = closure {
        if confirmed
            .next()
            .is_some_and(|p| (p.3 - area).abs() <= area * f64::from(f32::EPSILON))
        {
            return Err(format!("ambiguous equal-area closing pairs; {remedy}"));
        }
        let how = if lm == rm {
            format!("control {lm} closes both")
        } else {
            format!("controls {lm} and {rm} close the left and right eyes")
        };
        evidence.push(format!(
            "{how} to {l:.3} and {r:.3} of their residual heights (limit {}), largest confirmed pair",
            rules.closure
        ));
        Confidence::Confirmed
    } else if pairs.len() == 1 && shapes.is_empty() {
        evidence.push("one eye-shaped mirrored pair, no closing control to confirm it".to_owned());
        Confidence::Geometric
    } else {
        return Err(format!(
            "no unambiguous pair with a valid closing control on each eye; {remedy}"
        ));
    };
    Ok([
        opening(surface, &left.vertices, confidence, evidence.clone()),
        opening(surface, &right.vertices, confidence, evidence),
    ])
}

pub fn mouth(surface: &Surface, rules: &Openings, hints: &Hints) -> Result<Opening, String> {
    if let Some(prefix) = &hints.mouth {
        return hinted(surface, prefix);
    }
    let shapes = controls(surface, &rules.opening_expressions, hints.open.as_ref());
    if let Some(name) = &hints.open
        && shapes.is_empty()
    {
        return Err(format!(
            "the open hint names missing control {name}; check the selected parts"
        ));
    }
    let best = candidates(surface, rules)
        .into_iter()
        .filter(|c| c.low.x < 0.0 && c.high.x > 0.0 && c.high.y < 1.0 && c.low.y > 0.0)
        .max_by(|a, b| a.size().x.total_cmp(&b.size().x))
        .ok_or_else(|| {
            format!(
                "no boundary loop crosses the midline between the chin and the eye line on {}; pass hints mouth=prefix naming landmarks on the opening",
                names(surface)
            )
        })?;
    let spread = |deltas: Option<&[DVec3]>| {
        let ys = best
            .vertices
            .iter()
            .map(|&v| surface.at[v].y + deltas.map_or(0.0, |d| d[v].y));
        ys.clone().fold(f64::NEG_INFINITY, f64::max) - ys.fold(f64::INFINITY, f64::min)
    };
    let rest = spread(None);
    if rest <= 0.0 {
        return Err("the mouth loop has zero height; supply ordered mouth landmarks".into());
    }
    let opened = shapes
        .iter()
        .map(|(name, deltas)| (spread(Some(deltas)) / rest, *name))
        .filter(|(ratio, _)| ratio.is_finite())
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let mut evidence = vec![format!(
        "the widest boundary loop crossing the midline between the chin and the eye line, {} vertices",
        best.vertices.len()
    )];
    let confidence = match opened {
        Some((ratio, name)) if ratio >= rules.opens => {
            evidence.push(format!(
                "control {name} opens it to {ratio:.1} times its height (at least {})",
                rules.opens
            ));
            Confidence::Confirmed
        }
        _ => {
            evidence.push("no opening control meets the height threshold".to_owned());
            Confidence::Geometric
        }
    };
    Ok(opening(surface, &best.vertices, confidence, evidence))
}
