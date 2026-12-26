use glam::{DMat3, DVec3};

use crate::openings::{self, Opening};
use crate::surface::Surface;
use crate::{Chin, Confidence, Find, Hints, Point, Scale, Target, first_max, frontmost};

const ALIGN: &str = "align the head upright or supply its pitch in degrees about +X";
const CHIN: &str = "select the complete lower face or pass chin naming a chin-bottom landmark";

fn bottom(surface: &Surface, rules: &Chin, center: DVec3, spacing: f64, hints: &Hints) -> Result<Point, String> {
    if let Some(name) = &hints.chin {
        let hit = surface
            .landmarks
            .get(name)
            .ok_or_else(|| format!("missing chin landmark {name}; {CHIN}"))?;
        return Ok((*hit, Confidence::Given, vec![format!("hint: chin landmark {name}")]));
    }
    let offset = |v: usize| (surface.at[v] - center) / spacing;
    let vertex = surface
        .used()
        .filter(|&v| {
            let p = offset(v);
            p.x.abs() <= rules.lateral && p.z >= -rules.behind && p.y >= -rules.reach
        })
        .min_by(|&a, &b| {
            let (a, b) = (offset(a), offset(b));
            a.y.total_cmp(&b.y).then_with(|| a.x.abs().total_cmp(&b.x.abs()))
        })
        .ok_or_else(|| format!("no midline vertex in the chin window; {CHIN}"))?;
    let p = offset(vertex);
    // Test the actual one-ring too. The last vertex before a cut can be a
    // whole edge away from the nominal window boundary on a coarse mesh.
    let epsilon = 1e-5;
    let clipped = p.y <= -rules.reach + epsilon
        || p.z <= -rules.behind + epsilon
        || p.x.abs() >= rules.lateral - epsilon
        || surface
            .tris
            .iter()
            .filter(|tri| tri.iter().any(|&v| surface.at[v] == surface.at[vertex]))
            .flatten()
            .any(|&v| offset(v).y < p.y - epsilon);
    if clipped || p.z >= rules.ahead {
        return Err(format!(
            "chin window clips the lower face or the head is pitched; {ALIGN}; {CHIN}"
        ));
    }
    if -p.y < rules.min_drop {
        return Err(format!(
            "no plausible chin at least {} eye spacings below the eyes; {CHIN}",
            rules.min_drop
        ));
    }
    Ok((
        surface.vertex(vertex),
        Confidence::Geometric,
        vec![format!(
            "chin bottom: local minimum {:.3} eye spacings below the eyes, within {} laterally and {} behind",
            -p.y, rules.lateral, rules.behind
        )],
    ))
}

fn relocate(surface: &Surface, eyes: &mut [Opening; 2]) {
    for eye in eyes {
        for hit in &mut eye.points {
            *hit = surface.locate(hit);
        }
    }
}

fn check_corners(eyes: &[Opening; 2], facing: &crate::Facing, turn: bool) -> Result<(), String> {
    let wraps = [(1.0, &eyes[0]), (-1.0, &eyes[1])].map(|(side, eye)| {
        let points = &eye.points;
        let inner = first_max(points, |p| -side * p.p.x).expect("an opening has corners");
        let outer = first_max(points, |p| side * p.p.x).expect("an opening has corners");
        (inner.p.z - outer.p.z) / (outer.p.x - inner.p.x).abs()
    });
    if wraps.iter().all(|&w| w < -facing.min_wrap) {
        return Err(if turn {
            "the turn hint reverses the face; remove turn or orient it toward +Z".into()
        } else {
            "the face looks along -Z; turn it to +Z or pass hints turn=true".into()
        });
    }
    if !wraps.iter().all(|&w| w.is_finite() && w > facing.min_wrap) {
        return Err(format!(
            "ambiguous facing: both inner eye corners must be in front of the outer ones; check eye landmarks and {ALIGN}"
        ));
    }
    Ok(())
}

fn check_nose(surface: &Surface, spec: &Target, facing: &crate::Facing, eyes: &[Opening; 2]) -> Result<(), String> {
    let name = &facing.nose;
    let Some(Find::Front(window)) = spec.landmarks.get(name).map(|def| &def.find) else {
        return Err(format!("facing needs a front window for {name} in the standard"));
    };
    let tip = frontmost(&surface.slice(0, 0.0), *window)
        .ok_or_else(|| format!("cannot check facing without {name}; select a face with a complete midline"))?;
    if tip.p.y <= window[0]
        || tip.p.y >= window[1]
        || eyes.iter().any(|eye| {
            let offset = tip.p - eye.center();
            offset.z < facing.min_projection || -offset.y < facing.min_down_slope * offset.z
        })
    {
        return Err(format!(
            "uncertain facing or pitch: {name} must project ahead of and below both eyes; check the face parts and {ALIGN}"
        ));
    }
    Ok(())
}

pub fn fit(surface: &mut Surface, spec: &Target, hints: &Hints) -> Result<(Scale, [Opening; 2], Point), String> {
    let openings_spec = spec
        .openings
        .as_ref()
        .ok_or_else(|| "head target requires openings specification".to_string())?;
    let facing = spec
        .facing
        .as_ref()
        .ok_or_else(|| "head target requires facing specification".to_string())?;
    let chin_spec = spec
        .chin
        .as_ref()
        .ok_or_else(|| "head target requires chin specification".to_string())?;
    let turn = if hints.turn {
        DMat3::from_diagonal(DVec3::new(-1.0, 1.0, -1.0))
    } else {
        DMat3::IDENTITY
    };
    let mut axes = turn * DMat3::from_rotation_x(hints.pitch.to_radians());
    surface.reframe(axes, DVec3::ZERO, 1.0);
    let mut eyes =
        openings::eyes(surface, openings_spec, hints).map_err(|why| format!("E needs both eye openings: {why}"))?;

    // The eye line fixes the lateral axis. Pitch about that line is not
    // identifiable from the two openings alone. Use the import up convention
    // (or its explicit correction) and cross-check it against chin and nose.
    let delta = eyes[0].center() - eyes[1].center();
    if !delta.is_finite() || delta.x <= 0.0 {
        return Err("E needs separated eyes with L at +X; check the eye landmarks and turn".into());
    }
    let x = delta.normalize();
    let z = x.cross(DVec3::Y).normalize();
    let basis = DMat3::from_cols(x, z.cross(x), z);
    axes *= basis;
    surface.reframe(basis, DVec3::ZERO, 1.0);
    relocate(surface, &mut eyes);
    check_corners(&eyes, facing, hints.turn)?;
    let (left, right) = (eyes[0].center(), eyes[1].center());
    let center = (left + right) * 0.5;
    let spacing = left.x - right.x;
    if spacing <= 0.0 || eyes[0].bounds().0.x <= center.x || eyes[1].bounds().1.x >= center.x {
        return Err("overlapping eye outlines; pass separate ordered eye landmarks".into());
    }
    let (hit, confidence, reasons) =
        bottom(surface, chin_spec, center, spacing, hints).map_err(|why| format!("E needs the chin bottom: {why}"))?;
    let e = center.y - hit.p.y;
    if !e.is_finite() || e <= 0.0 || (hit.p.x - center.x).abs() > chin_spec.lateral * spacing {
        return Err(format!("E needs a finite positive drop to a midline chin; {CHIN}"));
    }
    let origin = DVec3::new(center.x, hit.p.y, hit.p.z);
    surface.reframe(DMat3::IDENTITY, origin, e);
    relocate(surface, &mut eyes);
    check_nose(surface, spec, facing, &eyes)?;

    let mut evidence = eyes[0].evidence.clone();
    if eyes[1].evidence != evidence {
        evidence.extend(eyes[1].evidence.clone());
    }
    evidence.extend(reasons.clone());
    evidence.push(format!(
        "facing checked: inner corners and nose project forward (+Z in the head frame), turn={}, pitch={} degrees",
        hints.turn, hints.pitch
    ));
    let eye_confidence = eyes[0].confidence.min(eyes[1].confidence);
    let scale = Scale {
        e,
        origin: (axes * origin).to_array(),
        axes: axes.to_cols_array_2d(),
        eye_confidence,
        confidence: eye_confidence.min(confidence),
        evidence,
    };
    Ok((scale, eyes, (surface.locate(&hit), confidence, reasons)))
}
