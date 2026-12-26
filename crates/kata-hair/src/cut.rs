//! Ends that are not cut straight: slanted, hollow between two points, or split into several.

use glam::DVec3;
use kata_lib::loft::step;

use crate::builder::CardBuilder;
use crate::section::SectionProfile;
use crate::sweep::SweepRing;

/// How far up a cut is felt, in depths of its deepest place, as long as the strand allows.
const FELT: f64 = 3.0;

/// The outline of an end: shares of the width from the left rim to the right one, each with the share of the length that
/// the strand reaches there.
pub type Outline = Vec<[f64; 2]>;

fn at(line: &[[f64; 2]], x: f64) -> f64 {
    let i = line.partition_point(|p| p[0] < x).clamp(1, line.len() - 1);
    let [[x0, y0], [x1, y1]] = [line[i - 1], line[i]];
    (y1 - y0).mul_add(((x - x0) / (x1 - x0)).clamp(0.0, 1.0), y0)
}

fn share(section: &SectionProfile, vertex: usize) -> f64 {
    f64::midpoint(section.lateral(vertex), 1.0)
}

/// Where across the width each vertex of the section goes so that every corner of the outline has one in the outer wall,
/// and in the inner one if that has enough of them.
pub fn columns(section: &SectionProfile, outline: &[[f64; 2]]) -> Result<Vec<f64>, String> {
    let [outer, inner] = section
        .wall_vertices()
        .map(|wall| wall.iter().map(|&j| share(section, j)).collect::<Vec<_>>());
    if outline.len() > outer.len() {
        return Err(format!(
            "a `cut` has {} corners, and the section {:?} has {} points across for them",
            outline.len(),
            section.name,
            outer.len()
        ));
    }
    let drift = held(&outer, outline);
    let within = if inner.len() >= outline.len() {
        held(&inner, outline)
    } else {
        drift.clone()
    };
    Ok((0..section.vertices.len())
        .map(|j| at(if j > section.right_edge { &within } else { &drift }, share(section, j)))
        .collect())
}

/// The places along a wall that go to the corners of the outline, each with that of its corner.
fn held(own: &[f64], outline: &[[f64; 2]]) -> Outline {
    let mut held = vec![[own[0], outline[0][0]]];
    let mut next = 1;
    for (k, corner) in outline.iter().enumerate().skip(1) {
        // Leave a column for every corner to come.
        let last = own.len() - (outline.len() - k);
        let nearest = (next..=last)
            .min_by(|&a, &b| (own[a] - corner[0]).abs().total_cmp(&(own[b] - corner[0]).abs()))
            .unwrap_or(last);
        let column = if k + 1 == outline.len() { own.len() - 1 } else { nearest };
        held.push([own[column], corner[0]]);
        next = column + 1;
    }
    held
}

/// The share of the length down to which each vertex of the section goes.
///
/// The inner wall may have fewer vertices than the outline has corners. It then stays back far enough to leave the
/// hollows open that the outer one has.
fn reach(walls: &[Vec<usize>; 2], ends: &[f64], outline: &[[f64; 2]]) -> Vec<f64> {
    let mut reach: Vec<f64> = ends.iter().map(|&x| at(outline, x)).collect();
    let [outer, inner] = walls;
    let free = |j: usize| !outer.contains(&j);
    for pair in inner.windows(2).chain(inner.windows(2).rev()) {
        let [a, b] = [pair[0], pair[1]];
        for &[x, y] in outline {
            let t = (x - ends[a]) / (ends[b] - ends[a]);
            let over = reach[b].mul_add(t, reach[a] * (1.0 - t)) - y;
            if !(0.0..=1.0).contains(&t) || over <= 0.0 {
                continue;
            }
            // Only the vertices that the outer wall does not share give way.
            let give = f64::from(u8::from(free(a))).mul_add(1.0 - t, f64::from(u8::from(free(b))) * t);
            for j in [a, b] {
                if free(j) && give > 0.0 {
                    reach[j] -= over / give;
                }
            }
        }
    }
    reach
}

/// Draws the end of a swept strand back to its outline.
///
/// Every column runs down the same card, but ends where the outline says. Those with a corner of the outline drift there.
pub fn draw_back(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings: &[SweepRing],
    outline: &[[f64; 2]],
    ends: &[f64],
) {
    let (first, last) = (rings[0].v, rings[rings.len() - 1].v);
    let deepest = outline.iter().map(|corner| 1.0 - corner[1]).fold(0.0, f64::max);
    let from = FELT.mul_add(-deepest, last).max(first);
    if last <= from {
        return;
    }
    let places: Vec<Vec<DVec3>> = rings
        .iter()
        .map(|ring| ring.points.iter().map(|&id| builder.point(id)).collect())
        .collect();
    let walls = section.wall_vertices();
    let reached = reach(&walls, ends, outline);
    let on_wall = |ring: usize, wall: &[usize], x: f64| {
        let k = wall
            .partition_point(|&j| share(section, j) < x)
            .clamp(1, wall.len() - 1);
        let [a, b] = [wall[k - 1], wall[k]];
        let t = (x - share(section, a)) / (share(section, b) - share(section, a));
        places[ring][a].lerp(places[ring][b], t.clamp(0.0, 1.0))
    };
    for ring in rings.iter().filter(|ring| ring.v > from) {
        let down = (ring.v - from) / (last - from);
        let felt = down.powi(2);
        // The columns are in place before the strand reaches down to the deepest corner, so none bridges a hollow.
        let aside = step(0.0, 1.0 - 1.0 / FELT, down);
        for (j, &id) in ring.points.iter().enumerate() {
            let own = share(section, j);
            let x = (ends[j] - own).mul_add(aside, own);
            let v = (1.0 - reached[j]).mul_add(-felt, ring.v).max(first);
            let k = rings.partition_point(|other| other.v < v).clamp(1, rings.len() - 1);
            let t = (v - rings[k - 1].v) / (rings[k].v - rings[k - 1].v);
            let wall = &walls[usize::from(j > section.right_edge)];
            let place = on_wall(k - 1, wall, x).lerp(on_wall(k, wall, x), t);
            builder.reseat(id, place, [rings[k - 1].points[0], rings[k].points[0]], t);
        }
    }
}
