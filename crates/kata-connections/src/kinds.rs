//! How a connection holds its points: stuck to the support, turning freely about a point on it,
//! or sliding along it at a kept distance; and one rigid motion that best meets them all.
use glam::{DMat3, DQuat, DVec3};
use kata_kernel::field::polar_rotation;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The points follow the support's triangles with their offsets.
    #[default]
    Stick,
    /// The points stay on their place on the support; the support's turning does not reach them.
    Pivot,
    /// The points keep their distance from the support surface and move freely along it.
    Slide,
}

/// The points of one connection before and after its support moved, and how it holds them.
/// A sliding point's target is found again from wherever the fit places it.
pub struct End {
    pub name: String,
    pub kind: Kind,
    pub support: String,
    pub ids: Vec<u64>,
    pub pairs: Vec<(DVec3, DVec3)>,
}

/// Where a trial position of a sliding point should be instead: its landing on the support plus
/// its kept offset.
pub type Land<'l> = dyn FnMut(&End, usize, DVec3) -> DVec3 + 'l;

/// One rotation about `center`, optional uniform scale, and a shift, applied as
/// `x + shift + (rotation * scale - I)(x - center)`.
pub struct Rigid {
    pub center: DVec3,
    pub shift: DVec3,
    pub rotation: DMat3,
    pub scale: f64,
    /// Rounds the sliding targets took to settle, whether they did, and why the fit stopped.
    pub rounds: usize,
    pub settled: bool,
    pub stop: Stop,
}

/// Why a rigid fit stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stop {
    /// The pivots fix the motion, or nothing else asks for any.
    Pinned,
    /// No sliding points, so one placement is exact.
    Placed,
    /// The sliding points' targets stopped moving.
    Settled,
    /// The rounds ran out with the targets still moving.
    RoundLimit,
}

impl Stop {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pinned => "pinned",
            Self::Placed => "placed",
            Self::Settled => "settled",
            Self::RoundLimit => "round_limit",
        }
    }
}

impl Rigid {
    #[must_use]
    pub fn delta(&self, x: DVec3) -> DVec3 {
        self.shift + (self.rotation * self.scale - DMat3::IDENTITY) * (x - self.center)
    }
}

// Sliding targets move with the fit, so the fit repeats until they stop moving.
const SLIDE_ROUNDS: usize = 64;
const SETTLED_M: f64 = 1e-9;

type Weighted = Vec<(usize, usize, f64)>;

fn weighted(ends: &[&End], kinds: &[Kind]) -> Weighted {
    ends.iter()
        .enumerate()
        .filter(|(_, e)| kinds.contains(&e.kind) && !e.pairs.is_empty())
        .flat_map(|(i, e)| {
            #[allow(clippy::cast_precision_loss)]
            let w = 1. / e.pairs.len() as f64;
            (0..e.pairs.len()).map(move |k| (i, k, w))
        })
        .collect()
}

fn mean(set: &[(usize, usize, f64)], at: impl Fn(usize, usize) -> DVec3) -> DVec3 {
    let total: f64 = set.iter().map(|s| s.2).sum();
    set.iter().map(|&(i, k, w)| at(i, k) * w).sum::<DVec3>() / total
}

fn covariance(pairs: impl Iterator<Item = (DVec3, DVec3, f64)>) -> DMat3 {
    pairs.fold(DMat3::ZERO, |acc, (u, v, w)| {
        acc + DMat3::from_cols(v * (u.x * w), v * (u.y * w), v * (u.z * w))
    })
}

/// What the pivots fix by themselves: a point (one place), a line (all places on one line) or
/// the whole rotation.
enum Pins {
    None,
    Point(DVec3, DVec3),
    Line {
        center: DVec3,
        shift: DVec3,
        align: DMat3,
        axis: DVec3,
    },
    Full(DMat3, DVec3, DVec3),
}

fn pins(ends: &[&End], pivots: &Weighted) -> Pins {
    if pivots.is_empty() {
        return Pins::None;
    }
    let center = mean(pivots, |i, k| ends[i].pairs[k].0);
    let goal = mean(pivots, |i, k| ends[i].pairs[k].1);
    let spread = |at: &dyn Fn(usize, usize) -> DVec3, c: DVec3| -> Vec<DVec3> {
        pivots.iter().map(|&(i, k, _)| at(i, k) - c).collect()
    };
    let from = spread(&|i, k| ends[i].pairs[k].0, center);
    let to = spread(&|i, k| ends[i].pairs[k].1, goal);
    let size = from.iter().map(|d| d.length()).fold(0., f64::max);
    if size <= SETTLED_M {
        return Pins::Point(center, goal - center);
    }
    let far = *from
        .iter()
        .max_by(|a, b| a.length().total_cmp(&b.length()))
        .expect("pivots");
    let axis = far.normalize();
    let off_line = from
        .iter()
        .map(|d| (*d - axis * d.dot(axis)).length())
        .fold(0., f64::max);
    let align = polar_rotation(covariance(
        from.iter().zip(&to).zip(pivots).map(|((&u, &v), p)| (u, v, p.2)),
    ));
    if off_line <= SETTLED_M * size.max(1.) {
        Pins::Line {
            center,
            shift: goal - center,
            align,
            axis: align * axis,
        }
    } else {
        Pins::Full(align, center, goal - center)
    }
}

/// Fits one rigid motion to the ends, each connection with equal weight.
///
/// Pivot points are met first: one pivot place fixes the centre, pivots along a line fix all but the turn about it,
/// and three or more off a line fix the motion. The other connections decide what is left.
/// Sliding points count where they land on their support, found again each round from where
/// the last round put them; the first round puts them where their ends' targets say.
pub fn fit(ends: &[&End], translate: bool, land: &mut Land<'_>) -> Rigid {
    let pivots = weighted(ends, &[Kind::Pivot]);
    let others = weighted(ends, &[Kind::Stick, Kind::Slide]);
    let fixed = pins(ends, &pivots);
    let mut rigid = match fixed {
        Pins::None => Rigid {
            center: DVec3::ZERO,
            shift: DVec3::ZERO,
            rotation: DMat3::IDENTITY,
            scale: 1.0,
            rounds: 0,
            settled: true,
            stop: Stop::Pinned,
        },
        Pins::Point(center, shift) | Pins::Line { center, shift, .. } | Pins::Full(_, center, shift) => {
            let rotation = match fixed {
                Pins::Line { align, .. } | Pins::Full(align, ..) if !translate => align,
                _ => DMat3::IDENTITY,
            };
            Rigid {
                center,
                shift,
                rotation,
                scale: 1.0,
                rounds: 0,
                settled: true,
                stop: Stop::Pinned,
            }
        }
    };
    if others.is_empty() || matches!(fixed, Pins::Full(..)) {
        return rigid;
    }
    let slides = ends.iter().any(|e| e.kind == Kind::Slide);
    let mut previous: Option<Vec<DVec3>> = None;
    for round in 1..=SLIDE_ROUNDS {
        let targets: Vec<DVec3> = others
            .iter()
            .map(|&(i, k, _)| {
                let (x, y) = ends[i].pairs[k];
                // The first round starts the sliding points where they land unmoved.
                if ends[i].kind == Kind::Slide && round > 1 {
                    land(ends[i], k, x + rigid.delta(x))
                } else {
                    y
                }
            })
            .collect();
        rigid.rounds = round;
        if let Some(old) = &previous {
            let change = old.iter().zip(&targets).map(|(a, b)| a.distance(*b)).fold(0., f64::max);
            if change <= SETTLED_M {
                rigid.stop = Stop::Settled;
                break;
            }
        }
        let sources: Vec<DVec3> = others.iter().map(|&(i, k, _)| ends[i].pairs[k].0).collect();
        let weights: Vec<f64> = others.iter().map(|s| s.2).collect();
        place(&fixed, &mut rigid, (&sources, &targets, &weights), translate);
        if !slides {
            rigid.stop = Stop::Placed;
            break;
        }
        rigid.stop = Stop::RoundLimit;
        previous = Some(targets);
    }
    rigid.settled = rigid.stop != Stop::RoundLimit;
    rigid
}

/// Fits an orthonormal `SO(3)` rigid transform (plus optional uniform isotropic scale) for one shell.
///
/// Uses full Kabsch/Procrustes when the shell's bound points span a plane or volume, and falls back
/// cleanly to the local orthonormal support-surface tangent frame when the shell is bound at a single
/// point or collinear points so rigid accessories rotate with their host surface with zero shear.
pub fn fit_shell(
    ends: &[&End],
    frames: &std::collections::HashMap<u64, (DMat3, f64)>,
    uniform_scale: bool,
    land: &mut Land<'_>,
) -> Rigid {
    let mut rigid = fit(ends, false, land);
    let mut sources = Vec::new();
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    let mut rot_sum = DMat3::ZERO;
    let mut scale_sum = 0.0_f64;
    let mut frame_weight = 0.0_f64;

    for end in ends {
        if end.pairs.is_empty() {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let w = 1.0 / end.pairs.len() as f64;
        for (k, (&id, &(x, y))) in end.ids.iter().zip(&end.pairs).enumerate() {
            let target = if end.kind == Kind::Slide && rigid.rounds > 1 {
                land(end, k, x + rigid.delta(x))
            } else {
                y
            };
            sources.push(x);
            targets.push(target);
            weights.push(w);
            if end.kind == Kind::Stick
                && let Some(&(r, s)) = frames.get(&id)
            {
                rot_sum += r * w;
                scale_sum = s.mul_add(w, scale_sum);
                frame_weight += w;
            }
        }
    }

    if sources.is_empty() {
        return rigid;
    }

    let rel: Vec<DVec3> = sources.iter().map(|&x| x - rigid.center).collect();
    let max_r = rel.iter().map(|d| d.length()).fold(0.0_f64, f64::max);
    let surface_rot = if frame_weight > 0.0 && rot_sum != DMat3::ZERO {
        Some(polar_rotation(rot_sum))
    } else {
        None
    };

    if max_r <= SETTLED_M {
        if let Some(r_surf) = surface_rot {
            rigid.rotation = r_surf;
        }
        if uniform_scale && frame_weight > 0.0 {
            let s = scale_sum / frame_weight;
            if s.is_finite() && s > 1e-6 {
                rigid.scale = s;
            }
        }
        return rigid;
    }

    // For collinear bound points, resolve the undetermined twist around the line using the surface frame.
    let far = *rel
        .iter()
        .max_by(|a, b| a.length().total_cmp(&b.length()))
        .expect("non-empty rel");
    let axis_from = far.normalize();
    let off_line = rel
        .iter()
        .map(|d| (*d - axis_from * d.dot(axis_from)).length())
        .fold(0.0_f64, f64::max);
    if off_line <= SETTLED_M * max_r.max(1.0)
        && let Some(r_surf) = surface_rot
    {
        let axis_to = (rigid.rotation * axis_from).normalize();
        let ref_vec = if axis_from.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        let perp = axis_from.cross(ref_vec).normalize();
        let proj = |v: DVec3| v - axis_to * v.dot(axis_to);
        let a = proj(rigid.rotation * perp);
        let b = proj(r_surf * perp);
        if a.length_squared() > 1e-18 && b.length_squared() > 1e-18 {
            let turn = a.cross(b).dot(axis_to).atan2(a.dot(b));
            rigid.rotation = DMat3::from_quat(DQuat::from_axis_angle(axis_to, turn)) * rigid.rotation;
        }
    }

    if uniform_scale {
        let mut var = 0.0_f64;
        let mut num = 0.0_f64;
        for ((&dx, &y), &w) in rel.iter().zip(&targets).zip(&weights) {
            var = w.mul_add(dx.length_squared(), var);
            let dy = y - (rigid.center + rigid.shift);
            num = w.mul_add(dy.dot(rigid.rotation * dx), num);
        }
        if var > 1e-18 && num > 1e-18 && num.is_finite() {
            rigid.scale = num / var;
        } else if frame_weight > 0.0 {
            let s = scale_sum / frame_weight;
            if s.is_finite() && s > 1e-6 {
                rigid.scale = s;
            }
        }
    }

    rigid
}

/// One round of the fit: the shift and the rotation the other targets ask for, within what the
/// pivots leave free.
fn place(fixed: &Pins, rigid: &mut Rigid, (sources, targets, weights): (&[DVec3], &[DVec3], &[f64]), translate: bool) {
    let total: f64 = weights.iter().sum();
    let spread = |rigid: &Rigid| {
        covariance((0..sources.len()).map(|n| {
            (
                sources[n] - rigid.center,
                targets[n] - rigid.center - rigid.shift,
                weights[n],
            )
        }))
    };
    let rotation = |c: DMat3| {
        if c == DMat3::ZERO {
            DMat3::IDENTITY
        } else {
            polar_rotation(c)
        }
    };
    match *fixed {
        Pins::None => {
            rigid.center = sources.iter().zip(weights).map(|(s, w)| *s * *w).sum::<DVec3>() / total;
            rigid.shift = (0..sources.len())
                .map(|n| (targets[n] - sources[n]) * weights[n])
                .sum::<DVec3>()
                / total;
            if !translate {
                rigid.rotation = rotation(spread(rigid));
            }
        }
        Pins::Point(..) if !translate => rigid.rotation = rotation(spread(rigid)),
        Pins::Line { align, axis, .. } if !translate => {
            // The best turn about the aligned pivot line, from the other targets.
            let (mut sin, mut cos) = (0_f64, 0_f64);
            for n in 0..sources.len() {
                let flat = |d: DVec3| d - axis * d.dot(axis);
                let a = flat(align * (sources[n] - rigid.center));
                let b = flat(targets[n] - rigid.center - rigid.shift);
                sin = a.cross(b).dot(axis).mul_add(weights[n], sin);
                cos = a.dot(b).mul_add(weights[n], cos);
            }
            let turn = if sin == 0. && cos == 0. { 0. } else { sin.atan2(cos) };
            rigid.rotation = DMat3::from_quat(DQuat::from_axis_angle(axis, turn)) * align;
        }
        _ => {}
    }
}
