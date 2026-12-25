//! Which side of a quad grid is its outer one: the side to which a layer can be lifted off its wearer, and on which it
//! is seen.

use std::f64::consts::PI;

use glam::DVec3;
use kata_lib::bulk::Bulk;
use kata_model::Mesh;
use serde::Serialize;

use crate::quad_grid::QuadGrid;

/// Most places to look from along the lines and across them.
const PLACES: [usize; 2] = [16, 32];
/// Least roundness that tells the outer side without a body: about 15 degrees from the first line to the last. How the
/// lines run says nothing, for they swing out and in.
const ROUND: f64 = 0.005;
/// Least share of its places' pull by which a side has to win, all in all and of what speaks for either side.
const CLEAR: [f64; 2] = [0.1, 0.4];
/// How far towards the body a layer looks, as [`Facing::away_from_body`] has it, if the point it faces away from is wrong.
const AT_BODY: f64 = -0.5;
/// Least share of its normals that a layer has in common to face one way.
const ONE_WAY: f64 = 0.35;

/// What tells the outer side, besides the surface itself.
#[derive(Clone, Copy, Default)]
pub struct Wearer<'a> {
    pub body: Option<&'a Mesh>,
    /// A point the layer faces away from, which settles the matter.
    pub away_from: Option<[f64; 3]>,
}

/// The outer side of a surface as a sign on the normals of its grid.
pub struct Outside {
    pub sign: f64,
    pub facing: Facing,
    pub warning: Option<String>,
}

/// Where a layer turns its outer side, for its author to check.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Facing {
    /// Where most of the outer side looks, or "all round".
    pub faces: String,
    /// How far lifting the layer takes it away from the body: 1 straight away, 0 along it, -1 straight at it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub away_from_body: Option<f64>,
    /// Mean distance of the strips' middle lines from the body, below 0 inside it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_body_m: Option<f64>,
}

/// Strips of the surface square to its lines.
struct Row {
    middles: Vec<DVec3>,
    /// Normals as long as the area of each place, on the side of the grid's normals.
    areas: Vec<DVec3>,
    /// How round the row is, from 0 for a flat one to 1 for a tube, below 0 if the grid's normals look into it.
    round: f64,
}

fn rows(grid: &QuadGrid) -> Vec<Row> {
    let columns = grid.grid[0].len();
    let across = columns - usize::from(!grid.periodic);
    let along = grid.grid.len() - 1;
    (0..along)
        .step_by(along.div_ceil(PLACES[0]))
        .map(|r| {
            let quad = |c: usize| {
                let next = (c + 1) % columns;
                [
                    grid.grid[r][c],
                    grid.grid[r][next],
                    grid.grid[r + 1][next],
                    grid.grid[r + 1][c],
                ]
            };
            let edge = |c: usize| {
                let c = c % columns;
                (grid.positions[grid.grid[r][c]] + grid.positions[grid.grid[r + 1][c]]) * 0.5
            };
            let area = |c: usize| {
                let [a, b, c, d] = quad(c);
                let [diagonal, other] = [
                    grid.positions[c] - grid.positions[a],
                    grid.positions[d] - grid.positions[b],
                ];
                let square = diagonal.cross(other) * 0.5;
                let normal: DVec3 = [a, b, c, d].iter().map(|&v| grid.normals[v]).sum();
                square * square.dot(normal).signum()
            };
            let origin = edge(0).midpoint(edge(across));
            let (mut inside, mut length) = (0.0, edge(across).distance(edge(0)));
            for c in 0..across {
                let step = edge(c).distance(edge(c + 1));
                let out = area(c).normalize_or_zero();
                let height = (edge(c).midpoint(edge(c + 1)) - origin).dot(out);
                inside = (height * step).mul_add(0.5, inside);
                length += step;
            }
            // A circle has the most room inside for its length.
            let filled = 4.0 * PI * inside / (length * length);
            let picked: Vec<usize> = (0..across).step_by(across.div_ceil(PLACES[1])).collect();
            Row {
                middles: picked.iter().map(|&c| edge(c).midpoint(edge(c + 1))).collect(),
                areas: picked.into_iter().map(area).collect(),
                round: filled * filled.abs(),
            }
        })
        .collect()
}

/// In words where most of the areas look: +x is the figure's left, +y up and +z its front.
fn direction(areas: impl Iterator<Item = DVec3>) -> String {
    let (sum, whole) = areas.fold((DVec3::ZERO, 0.0), |(sum, whole), area| {
        (sum + area, whole + area.length())
    });
    let shared = sum / whole;
    if shared.length() < ONE_WAY {
        return "all round".into();
    }
    let way = shared.normalize();
    let mut named: Vec<(f64, &str)> = [
        (way.x, ["left", "right"]),
        (way.y, ["up", "down"]),
        (way.z, ["front", "back"]),
    ]
    .into_iter()
    .filter(|(part, _)| part.abs() > 0.4)
    .map(|(part, [plus, minus])| (part.abs(), if part > 0.0 { plus } else { minus }))
    .collect();
    named.sort_by(|a, b| b.0.total_cmp(&a.0));
    named.iter().map(|&(_, name)| name).collect::<Vec<_>>().join(" and ")
}

/// The outer side of a surface.
///
/// Two things make it the outer one: lifting the layer to that side takes it away from the body, and the layer is seen
/// from there, not from inside its own hollow. Places near the body, where a layer lies on it, count most. Where nothing
/// tells, it is `guess`.
pub fn outside(grid: &QuadGrid, wearer: Wearer<'_>, guess: f64) -> Outside {
    let rows = rows(grid);
    let middles: Vec<DVec3> = rows.iter().flat_map(|row| row.middles.iter().copied()).collect();
    let away = wearer
        .body
        .map(|body| Bulk::new(&body.positions, &body.indices).away(&middles));
    let mut place = 0;
    let (mut lifted, mut seen, mut whole, mut before, mut beside) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for row in &rows {
        let mut weight = 0.0;
        for (&middle, &area) in row.middles.iter().zip(&row.areas) {
            let pull = away.as_ref().map_or(1.0, |away| {
                lifted += away[place].dot(area);
                away[place].length()
            });
            weight = pull.mul_add(area.length(), weight);
            if let Some(point) = wearer.away_from {
                let from = middle - DVec3::from(point);
                before += from.dot(area);
                beside = from.length().mul_add(area.length(), beside);
            }
            place += 1;
        }
        seen = weight.mul_add(row.round, seen);
        whole += weight;
    }
    let [lifted, seen] = [lifted / whole, seen / whole];
    let sum = lifted + seen;
    let told = if wearer.away_from.is_some() {
        before
    } else if away.is_some() || seen.abs() >= ROUND {
        sum
    } else {
        0.0
    };
    let sign = if told == 0.0 { guess } else { told.signum() };
    let facing = Facing {
        faces: direction(
            rows.iter()
                .flat_map(|row| row.areas.iter().map(move |&area| area * sign)),
        ),
        away_from_body: away.is_some().then_some(lifted * sign),
        from_body_m: None,
    };
    let clear = sum.abs() >= CLEAR[0].max(CLEAR[1] * (lifted.abs() + seen.abs()));
    let way_out = "Look whether that is right, or settle it with `away_from`: a point that the layer faces away from, such \
                   as the middle of the head, or of a tail";
    let warning = if wearer.away_from.is_some() {
        if before.abs() < CLEAR[0] * beside {
            Some(
                "`away_from` lies beside the layer, neither before it nor behind it, so its outer side is a guess"
                    .to_owned(),
            )
        } else {
            (lifted * sign < AT_BODY).then(|| {
                format!(
                    "the strips face the body, {}, as `away_from` says: the point may lie on the outer side of the layer, \
                     or not be in metres",
                    facing.faces
                )
            })
        }
    } else if away.is_some() {
        (!clear).then(|| {
            format!(
                "the outer side is a guess, {}: lifting the layer there does not clearly take it away from `body`, or \
                 it bends the other way. {way_out}",
                facing.faces
            )
        })
    } else {
        (told == 0.0).then(|| {
            "the surface is flat across its lines, so its outer side is a guess: the one on which the lines count from \
             left to right with the root edge on top. Give `body`, and the strips face away from it, or a point as \
             `away_from`"
                .to_owned()
        })
    };
    Outside { sign, facing, warning }
}
