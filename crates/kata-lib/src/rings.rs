//! Outlines square across a limb, at places picked along it.
//!
//! Each ring is found by itself, so that one at a root, where the limb runs on into what it grows from, bends no other.
//! The largest ball inside the surface that touches it at the pick (Ma, Bae and Choi, "3D medial axis point
//! approximation using nearest neighbors and the normal field", 2012) says how thick the limb is there. The shortest cut
//! through the middle of the ball is nearly square, and the middles of the cuts a little before and after it then give
//! the way the limb runs.
#![allow(clippy::cast_precision_loss)]
use std::f32::consts::{PI, TAU};

use glam::Vec3;
use kata_model::Mesh;
use rayon::prelude::*;
use serde::Serialize;

use crate::{
    mesh::vertex_normals,
    project::Projector,
    section::{Line, Plane, section},
};

type Point = [f32; 3];

#[derive(Serialize)]
pub struct Ring {
    #[serde(flatten)]
    pub line: Line,
    pub center: Point,
    pub normal: Point,
}

#[derive(Serialize)]
pub struct Rings {
    pub rings: Vec<Ring>,
    pub warnings: Vec<String>,
}

/// Turns of the first cut about the skin normal, away from the way the picks run, in degrees.
const SWEEP: i16 = 50;
const SWEEP_STEP: usize = 10;
/// How far beside a ring its neighbours are cut, in radii of the ball.
const BESIDE: f32 = 0.5;
/// Most times a cut is turned to the way its neighbours show, and the turn, in degrees, below which it is square.
const ROUNDS: usize = 12;
const SQUARE_DEG: f32 = 0.2;
/// An outline that is longer than a circle as wide as it is narrow, or than one as wide as the ball, by more than this
/// takes in more than the limb, or the limb is flat or has a layer inside, which looks the same at one place. Fingers
/// and toes stay below 1.3 and 1.6, and the outlines they grow into begin at 1.5 and 2.2.
const NARROW: f32 = 1.45;
const BALL: f32 = 2.;
/// Beside the median of its rings, a ring this much longer or shorter is probably not of the limb alone.
const LONG: f32 = 1.6;
const SHORT: f32 = 0.4;
/// Ways in which the width of an outline is taken.
const WIDTHS: u8 = 36;
/// Angle at the middle of the ball between the pick and another place it touches, in degrees, below which that is a
/// dent beside the pick and not the other side.
const DENT_DEG: f32 = 40.;
const SHRINKS: usize = 60;
/// Part of the radius by which the surface may lie inside the ball.
const TOUCHING: f32 = 1e-3;

const INTO: &str = "the points run into the surface there and not along the limb";
const NOTHING: &str = "no outline is cut there; is it past the end of the limb?";

struct Limb<'a> {
    mesh: &'a Mesh,
    projector: Projector,
    /// Pointing out of the surface, however it is wound.
    normals: Vec<Vec3>,
}

/// What is cut at one place.
struct Cut {
    line: Line,
    middle: Vec3,
    /// Takes in more than the limb.
    joined: bool,
}

/// The place of the skin at a pick, the way out of it, and the radius of the ball inside that touches it there.
struct Touch {
    out: Vec3,
    radius: f32,
}

struct Found {
    ring: Ring,
    radius: f32,
    joined: bool,
    square: bool,
}

/// A cut starts from the picked place and runs right-handed about its way.
fn turned(mut line: Line, center: Vec3, way: Vec3, from: Vec3) -> Line {
    let turn: Vec3 = line.steps().map(|[a, b]| (a - center).cross(b - center)).sum();
    if turn.dot(way) < 0. {
        line.points.reverse();
    }
    if line.closed {
        let (start, i, _) = line.nearest(from);
        let count = line.points.len();
        line.points.rotate_left((i + 1) % count);
        line.points.retain(|&p| Vec3::from(p) != start);
        line.points.insert(0, start.to_array());
    }
    line
}

/// The least width of a flat outline.
fn narrowest(line: &Line, way: Vec3) -> f32 {
    let (u, v) = way.any_orthonormal_pair();
    (0..WIDTHS)
        .map(|k| {
            let (sin, cos) = (f32::from(k) * PI / f32::from(WIDTHS)).sin_cos();
            let across = u * cos + v * sin;
            let (low, high) = line
                .points
                .iter()
                .map(|&p| Vec3::from(p).dot(across))
                .fold((f32::MAX, f32::MIN), |(low, high), x| (low.min(x), high.max(x)));
            high - low
        })
        .fold(f32::MAX, f32::min)
}

impl<'a> Limb<'a> {
    fn new(mesh: &'a Mesh) -> Result<Self, String> {
        let corners = |t: &[u32; 3]| t.map(|i| Vec3::from(mesh.positions[i as usize]));
        let middle = mesh.positions.iter().map(|&p| Vec3::from(p)).sum::<Vec3>() / mesh.positions.len().max(1) as f32;
        let volume: f32 = mesh
            .indices
            .iter()
            .map(|t| {
                let [a, b, c] = corners(t).map(|p| p - middle);
                a.dot(b.cross(c))
            })
            .sum();
        Ok(Self {
            mesh,
            projector: Projector::new(mesh, None)?,
            normals: vertex_normals(&mesh.positions, &mesh.indices)
                .iter()
                .map(|&n| Vec3::from(n) * volume.signum())
                .collect(),
        })
    }

    fn touch(&self, at: Vec3, along: Vec3) -> Result<Touch, String> {
        let hit = self.projector.closest(at.to_array());
        let corners = self.mesh.indices[hit.anchor.face as usize];
        let out = corners
            .iter()
            .zip(hit.anchor.barycentric)
            .map(|(&i, w)| self.normals[i as usize] * w)
            .sum::<Vec3>()
            .try_normalize()
            .ok_or("the surface has no direction there")?;
        let skin = Vec3::from(hit.point);
        let Some((.., through)) = self.projector.cast_exit_ray((skin - out * 1e-5).to_array(), -out) else {
            // Below lies the open end of the limb or a hole: a cut has to tell how thick it is.
            let way = along.reject_from_normalized(out).try_normalize().ok_or(INTO)?;
            let line = self.line(at, way).ok_or(NOTHING)?;
            return Ok(Touch {
                out,
                radius: narrowest(&line, way) / 2.,
            });
        };
        let mut radius = through / 2.;
        for _ in 0..SHRINKS {
            let center = skin - out * radius;
            let other = Vec3::from(self.projector.closest(center.to_array()).point);
            if other.distance(center) > radius * (1. - TOUCHING) {
                break;
            }
            let less = skin.distance_squared(other) / (2. * out.dot(skin - other));
            let center = skin - out * less;
            if (skin - center).angle_between(other - center) < DENT_DEG.to_radians() {
                break;
            }
            radius = less;
        }
        Ok(Touch { out, radius })
    }

    /// The outline nearest to a place, on the plane through it square to `way`.
    fn line(&self, at: Vec3, way: Vec3) -> Option<Line> {
        let plane = Plane {
            origin: at.to_array(),
            normal: way.to_array(),
            region: None,
            rays: Vec::new(),
        };
        section(self.mesh, &plane).ok()?.outlines.into_iter().next()
    }

    fn cut(&self, at: Vec3, way: Vec3, radius: f32) -> Option<Cut> {
        let line = self.line(at, way)?;
        let joined = line.length_m > NARROW * PI * narrowest(&line, way) || line.length_m > BALL * TAU * radius;
        Some(Cut {
            middle: line.middle(),
            line,
            joined,
        })
    }

    /// The ring at one pick. `along` is the way the picks run there.
    fn ring(&self, at: Vec3, along: Vec3) -> Result<Found, String> {
        let Touch { out, radius } = self.touch(at, along)?;
        let ahead = along.reject_from_normalized(out).try_normalize().ok_or(INTO)?;
        let aside = out.cross(ahead);
        let first = (-SWEEP..=SWEEP)
            .step_by(SWEEP_STEP)
            .filter_map(|deg| {
                let (sin, cos) = f32::from(deg).to_radians().sin_cos();
                let way = ahead * cos + aside * sin;
                Some((way, self.line(at, way)?))
            })
            // One that misses a part of the way round is no shorter way.
            .min_by(|(_, a), (_, b)| b.closed.cmp(&a.closed).then(a.length_m.total_cmp(&b.length_m)))
            .ok_or(NOTHING)?
            .0;
        let straight = self.straighten(at, first, radius);
        let way = straight.unwrap_or(first);
        let Cut { line, middle, joined } = self.cut(at, way, radius).ok_or(NOTHING)?;
        Ok(Found {
            ring: Ring {
                line: turned(line, middle, way, at),
                center: middle.to_array(),
                normal: way.to_array(),
            },
            radius,
            joined,
            square: straight.is_some(),
        })
    }

    /// Turn a cut until it is square to the way from the cut before it to the one after it. None where these take in
    /// more than the limb, or lead the cut to do so.
    fn straighten(&self, at: Vec3, mut way: Vec3, radius: f32) -> Option<Vec3> {
        for _ in 0..ROUNDS {
            let here = self.cut(at, way, radius).filter(|cut| !cut.joined)?;
            let beside = |s: f32| {
                self.cut(at + way * (s * radius), way, radius)
                    // Near the end of an open tube a cut may miss a part of the way round.
                    .filter(|cut| !cut.joined && cut.line.closed == here.line.closed)
                    .map(|cut| cut.middle)
            };
            let middles: Vec<_> = [beside(-BESIDE), Some(here.middle), beside(BESIDE)]
                .into_iter()
                .flatten()
                .collect();
            let next = (*middles.last()? - middles[0]).try_normalize()?;
            let turn = next.angle_between(way);
            way = next;
            if turn < SQUARE_DEG.to_radians() {
                return Some(way);
            }
        }
        None
    }
}

fn mm(metres: f32) -> String {
    format!("{:.0} mm", metres * 1e3)
}

/// "ring 2 is" or "rings 1, 2 are", for those that a test picks out.
fn those(found: &[Found], test: impl Fn(&Found) -> bool) -> Option<String> {
    let rows: Vec<_> = (0..found.len())
        .filter(|&k| test(&found[k]))
        .map(|k| k.to_string())
        .collect();
    match rows.as_slice() {
        [] => None,
        [one] => Some(format!("ring {one} is")),
        _ => Some(format!("rings {} are", rows.join(", "))),
    }
}

fn warnings(found: &[Found], picked: &[Vec3]) -> Vec<String> {
    let mut told: Vec<_> = found
        .iter()
        .enumerate()
        .filter(|(_, f)| f.joined)
        .map(|(k, f)| {
            format!(
                "ring {k} is {} round, a long way for a limb {} thick under the pick: it runs on into what the limb grows from or into a neighbour, or the limb is flat or has a layer inside. Draw it to see. If it runs on, pick further out, or cut there at a slant of your own with surface_section",
                mm(f.ring.line.length_m),
                mm(2. * f.radius)
            )
        })
        .collect();
    let mut lengths: Vec<_> = found
        .iter()
        .filter(|f| !f.joined)
        .map(|f| f.ring.line.length_m)
        .collect();
    lengths.sort_by(f32::total_cmp);
    let median = lengths.get((lengths.len().max(1) - 1) / 2).copied().unwrap_or(0.);
    for (k, f) in found.iter().enumerate().filter(|(_, f)| !f.joined) {
        let times = f.ring.line.length_m / median;
        let what = if times > LONG {
            "it may run on into what the limb grows from or into a neighbour"
        } else if times < SHORT {
            "it is the tip, or a small part of its own, such as a nail"
        } else {
            continue;
        };
        told.push(format!(
            "ring {k} is {times:.1} times as long as the middle one: {what}"
        ));
    }
    told.extend(those(found, |f| !f.joined && !f.square).map(|rings| {
        format!(
            "{rings} not known to be square to the limb, which is joined to something or ends too close beside to tell how it runs; the cut goes the shortest way round from the pick"
        )
    }));
    told.extend(those(found, |f| !f.ring.line.closed).map(|rings| {
        format!("{rings} open, since the surface has a hole or ends there: length_m and center are of a part of the way round")
    }));
    for (k, step) in picked.windows(2).map(|w| w[1] - w[0]).enumerate() {
        if step.dot(found[k].ring.normal.into()) <= 0. || step.dot(found[k + 1].ring.normal.into()) <= 0. {
            told.push(format!(
                "points {k} and {} do not follow one another along the limb; give them in turn, since the normals point the way they run",
                k + 1
            ));
        }
    }
    told
}

/// Cut a limb square across at each of the places picked in turn along it, on its skin or inside.
pub fn rings(mesh: &Mesh, along: &[Point]) -> Result<Rings, String> {
    let picked: Vec<_> = along.iter().map(|&p| Vec3::from(p)).collect();
    if picked.len() < 2 {
        return Err("give at least two points along the limb, so that it is known which way it runs".into());
    }
    if let Some(k) = picked.windows(2).position(|w| w[0] == w[1]) {
        return Err(format!("points {k} and {} are the same; leave one out", k + 1));
    }
    let limb = Limb::new(mesh)?;
    let last = picked.len() - 1;
    let found = (0..=last)
        .into_par_iter()
        .map(|k| {
            let along = picked[(k + 1).min(last)] - picked[k.saturating_sub(1)];
            limb.ring(picked[k], along)
                .map_err(|why| format!("no ring at point {k}: {why}"))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let warnings = warnings(&found, &picked);
    Ok(Rings {
        rings: found.into_iter().map(|f| f.ring).collect(),
        warnings,
    })
}
