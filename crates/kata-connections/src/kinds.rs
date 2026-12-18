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

impl Kind {
    #[must_use]
    pub fn is_stick(&self) -> bool {
        *self == Self::Stick
    }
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

/// One rotation about `center` and a shift, applied as `x + shift + (rotation - I)(x - center)`.
pub struct Rigid {
    pub center: DVec3,
    pub shift: DVec3,
    pub rotation: DMat3,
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
        self.shift + (self.rotation - DMat3::IDENTITY) * (x - self.center)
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
