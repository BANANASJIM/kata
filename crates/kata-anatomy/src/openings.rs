use glam::{DMat3, DVec3};

use crate::surface::{Hit, Surface};
use crate::{Confidence, Hints, Openings};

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

    pub fn mean(&self) -> DVec3 {
        #[allow(clippy::cast_precision_loss)]
        let count = self.points.len() as f64;
        self.points.iter().map(|hit| hit.p).sum::<DVec3>() / count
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
    mean: DVec3,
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
            #[allow(clippy::cast_precision_loss)]
            let mean = points.iter().sum::<DVec3>() / points.len() as f64;
            let low = points.iter().fold(DVec3::INFINITY, |a, &p| a.min(p));
            let high = points.iter().fold(DVec3::NEG_INFINITY, |a, &p| a.max(p));
            Candidate {
                vertices,
                mean,
                low,
                high,
            }
        })
        .collect()
}

fn residual(points: &[DVec3]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f64;
    let center = points.iter().map(|p| p.x).sum::<f64>() / count;
    let rows: Vec<DVec3> = points
        .iter()
        .map(|p| {
            let x = p.x - center;
            DVec3::new(x * x, x, 1.0)
        })
        .collect();
    let normal: DMat3 = rows
        .iter()
        .map(|r| DMat3::from_cols(*r * r.x, *r * r.y, *r * r.z))
        .sum();
    let right: DVec3 = rows.iter().zip(points).map(|(r, p)| *r * p.y).sum();
    let fit = normal.inverse() * right;
    let errors: Vec<f64> = rows.iter().zip(points).map(|(r, p)| p.y - r.dot(fit)).collect();
    let mean = errors.iter().sum::<f64>() / count;
    (errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / count).sqrt()
}

fn closure(surface: &Surface, vertices: &[usize], deltas: &[DVec3]) -> f64 {
    let rest: Vec<DVec3> = vertices.iter().map(|&v| surface.at[v]).collect();
    let moved: Vec<DVec3> = vertices.iter().map(|&v| surface.at[v] + deltas[v]).collect();
    residual(&moved) / residual(&rest)
}

fn morphs<'a>(surface: &'a Surface, hint: Option<&'a String>) -> Vec<(&'a String, &'a [DVec3])> {
    surface
        .morphs
        .iter()
        .filter(|(name, _)| hint.is_none_or(|hint| hint == *name))
        .map(|(name, deltas)| (name, deltas.as_slice()))
        .collect()
}

fn hinted(surface: &Surface, prefix: &str) -> Result<Opening, String> {
    let inner = format!("{prefix}.");
    let points: Vec<Hit> = surface
        .landmarks
        .iter()
        .filter(|(name, _)| name.starts_with(&inner))
        .map(|(_, hit)| *hit)
        .collect();
    if points.len() < 3 {
        return Err(format!(
            "the hint names landmarks {prefix}.*, and the parts have {} of them; three or more outline an opening",
            points.len()
        ));
    }
    Ok(Opening {
        points,
        confidence: Confidence::Given,
        evidence: vec![format!("hint: landmarks {prefix}.*")],
    })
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

pub fn eyes(surface: &Surface, rules: &Openings, hints: &Hints) -> Result<[Opening; 2], String> {
    if let Some(eyes) = &hints.eyes {
        return Ok([hinted(surface, &eyes.left)?, hinted(surface, &eyes.right)?]);
    }
    let found = candidates(surface, rules);
    let shapes = morphs(surface, hints.blink.as_ref());
    if let Some(name) = &hints.blink
        && shapes.is_empty()
    {
        return Err(format!(
            "the blink hint names morph {name}, which none of {} has",
            names(surface)
        ));
    }
    let mut pairs = Vec::new();
    for (i, a) in found.iter().enumerate() {
        for b in &found[i + 1..] {
            let width = a.size().x.max(b.size().x);
            let mirrored = a.mean.x * b.mean.x < 0.0
                && (a.mean.x + b.mean.x).abs() <= rules.mirror * width
                && (a.mean.y - b.mean.y).abs() <= rules.level * width
                && a.mean.x.abs().min(b.mean.x.abs()) >= rules.apart * width;
            if !mirrored {
                continue;
            }
            let (left, right) = if a.mean.x > 0.0 { (a, b) } else { (b, a) };
            let best = shapes
                .iter()
                .map(|(name, deltas)| {
                    let ratio = closure(surface, &left.vertices, deltas).max(closure(surface, &right.vertices, deltas));
                    (ratio, *name)
                })
                .filter(|(ratio, _)| ratio.is_finite())
                .min_by(|x, y| x.0.total_cmp(&y.0));
            let area = left.size().x.mul_add(left.size().y, right.size().x * right.size().y);
            pairs.push((left, right, best, area));
        }
    }
    let ratio = |pair: &(&Candidate, &Candidate, Option<(f64, &String)>, f64)| pair.2.map_or(f64::INFINITY, |b| b.0);
    let confirmed = pairs
        .iter()
        .filter(|pair| ratio(pair) <= rules.closure)
        .min_by(|x, y| ratio(x).total_cmp(&ratio(y)));
    let loops = |left: &Candidate, right: &Candidate| {
        format!(
            "boundary loops of {} and {} vertices on {}, mirrored about x = 0",
            left.vertices.len(),
            right.vertices.len(),
            names(surface)
        )
    };
    if let Some((left, right, Some((ratio, name)), _)) = confirmed {
        let evidence = vec![
            loops(left, right),
            format!(
                "morph {name} closes both to {ratio:.3} of their height (limit {})",
                rules.closure
            ),
        ];
        return Ok([
            opening(surface, &left.vertices, Confidence::Confirmed, evidence.clone()),
            opening(surface, &right.vertices, Confidence::Confirmed, evidence),
        ]);
    }
    let (left, right, best, _) = pairs
        .iter()
        .max_by(|x, y| x.3.total_cmp(&y.3))
        .ok_or_else(|| {
            format!(
                "no mirrored pair among the {} boundary loops of {} vertices or more on {}; pass hints eyes={{\"L\": prefix, \"R\": prefix}} naming landmarks on the openings",
                found.len(),
                rules.min_vertices,
                names(surface)
            )
        })?;
    let morph = best.map_or_else(
        || "no morph to confirm the pair".to_owned(),
        |(ratio, name)| format!("no morph closes the pair; the closest, {name}, leaves {ratio:.3} of their height"),
    );
    let evidence = vec![loops(left, right), "the largest mirrored pair".to_owned(), morph];
    Ok([
        opening(surface, &left.vertices, Confidence::Geometric, evidence.clone()),
        opening(surface, &right.vertices, Confidence::Geometric, evidence),
    ])
}

pub fn mouth(surface: &Surface, rules: &Openings, hints: &Hints) -> Result<Opening, String> {
    if let Some(prefix) = &hints.mouth {
        return hinted(surface, prefix);
    }
    let shapes = morphs(surface, hints.open.as_ref());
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
            .map(|&v| surface.world[v].y + deltas.map_or(0.0, |d| d[v].y));
        ys.clone().fold(f64::NEG_INFINITY, f64::max) - ys.fold(f64::INFINITY, f64::min)
    };
    let rest = spread(None);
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
                "morph {name} opens it to {ratio:.1} times its height (at least {})",
                rules.opens
            ));
            Confidence::Confirmed
        }
        _ => {
            evidence.push("no morph opens it".to_owned());
            Confidence::Geometric
        }
    };
    Ok(opening(surface, &best.vertices, confidence, evidence))
}
