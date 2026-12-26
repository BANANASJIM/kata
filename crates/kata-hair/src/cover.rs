//! Strands that should lie under another layer of hair and lie on the outside of one of its locks.

use std::collections::BTreeMap;

use kata_lib::rays::{Hit, Rays};
use kata_model::Mesh;

use crate::findings::{APART, Line, Spot, listed};
use crate::report::CoverReport;

/// Height above a lock of the cover from which the middle of a strand shows, and from which an edge does.
const SHOWS_M: [f64; 2] = [1e-3, 2e-3];
/// Shortest stretch over which it does, unless the line crosses the cover.
const SHOWS_LONG_M: [f64; 2] = [5e-3, 1e-2];
/// Farthest that a lock of the cover belongs to the strand below or above it.
const REACH_M: f64 = 0.03;

/// Where a strand lies on the outside of a lock of the cover, and how far off it.
struct Outside<'a> {
    lock: Option<&'a str>,
    from: f64,
    to: f64,
    height: f64,
    /// Whether it is only an edge of the strand.
    edge: bool,
}

/// The outer wall of a layer of hair, by the names of its locks.
struct Cover<'a> {
    rays: Rays<'a>,
    /// Name of the lock each triangle belongs to.
    locks: Vec<Option<&'a str>>,
}

impl<'a> Cover<'a> {
    fn new(mesh: &'a Mesh) -> Result<Self, String> {
        let mut locks = vec![None; mesh.indices.len()];
        let mut regions: Vec<_> = mesh
            .regions
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), "outer" | "inner"))
            .collect();
        // The smallest region that holds a face says most about it, so it is written last.
        regions.sort_by_key(|(_, faces)| std::cmp::Reverse(faces.len()));
        for (name, faces) in regions {
            for &face in faces.iter() {
                locks[face as usize] = Some(name.as_str());
            }
        }
        let outside: Vec<u32> = mesh
            .regions
            .get("outer")
            .map_or_else(|| (0..).take(mesh.indices.len()).collect(), |faces| faces.to_vec());
        let triangles = outside.iter().map(|&face| mesh.indices[face as usize]).collect();
        Ok(Self {
            rays: Rays::from_triangles(&mesh.positions, triangles, Some(outside))?,
            locks,
        })
    }

    /// The nearest place of the cover that faces the same way as a spot, on its inner or its outer side.
    fn near(&self, spot: &Spot, inward: bool) -> Result<Option<Hit>, String> {
        let along = if inward { -spot.out } else { spot.out };
        let hits = self
            .rays
            .cast(&[spot.at.as_vec3().to_array()], &[along.as_vec3().to_array()], true)?;
        Ok(hits.into_iter().find(|hit| {
            f64::from(hit.distance) <= REACH_M && spot.out.as_vec3().dot(glam::Vec3::from(hit.normal)) > 0.0
        }))
    }

    /// The locks on whose outside the line down a strand lies with nothing over it, and whether it runs under any.
    fn hold(&self, line: &Line, edge: bool) -> Result<(Vec<Outside<'a>>, bool), String> {
        let mut found: BTreeMap<Option<&str>, (Outside<'a>, f64)> = BTreeMap::new();
        let mut last = line.first().map(|spot| spot.at);
        let mut under = false;
        for spot in line {
            let step = last.replace(spot.at).map_or(0.0, |last| last.distance(spot.at));
            if self.near(spot, false)?.is_some() {
                under = true;
                continue;
            }
            let Some(hit) = self.near(spot, true)? else { continue };
            let (lock, height) = (self.locks[hit.triangle_row as usize], f64::from(hit.distance));
            if height > SHOWS_M[usize::from(edge)] {
                let start = Outside {
                    lock,
                    from: spot.u,
                    to: spot.u,
                    height,
                    edge,
                };
                let (held, length) = found.entry(lock).or_insert((start, 0.0));
                held.to = spot.u;
                held.height = held.height.max(height);
                *length += step;
            }
        }
        let shown = found
            .into_values()
            .filter(|(_, length)| under || *length >= SHOWS_LONG_M[usize::from(edge)]);
        Ok((shown.map(|(held, _)| held).collect(), under))
    }
}

/// The lines down the middle and the two edges of every strand.
pub struct Lines<'a> {
    pub middles: &'a BTreeMap<i32, Line>,
    pub edges: &'a [BTreeMap<i32, Line>; 2],
}

/// How the strands lie under `cover`, and in words which do not. An edge is told where the middle lies well.
pub fn check<'a>(
    cover: &Mesh,
    lines: &Lines<'_>,
    name: impl Fn(i32) -> &'a str,
) -> Result<(CoverReport, Vec<String>), String> {
    let cover = Cover::new(cover)?;
    let mut report = CoverReport {
        strands: lines.middles.len(),
        under: 0,
        outside: 0,
    };
    let mut found = Vec::new();
    for (&strand, line) in lines.middles {
        let (mut outside, mut under) = cover.hold(line, false)?;
        for rim in lines.edges.iter().filter_map(|edge| edge.get(&strand)) {
            let (shown, below) = cover.hold(rim, true)?;
            under |= below;
            for edge in shown {
                match outside.iter_mut().find(|spot| spot.lock == edge.lock) {
                    Some(spot) if spot.edge && spot.height < edge.height => *spot = edge,
                    Some(_) => (),
                    None => outside.push(edge),
                }
            }
        }
        report.under += usize::from(under);
        report.outside += usize::from(!outside.is_empty());
        found.extend(outside.into_iter().map(|place| (name(strand), place)));
    }
    let place = |at: &Outside<'_>| {
        let lock = at
            .lock
            .map_or_else(|| "the cover".to_owned(), |lock| format!("{lock} of the cover"));
        format!(
            "{lock} from {:.2} to {:.2} of its length, up to {:.1} mm",
            at.from,
            at.to,
            at.height * 1e3
        )
    };
    let told = if report.under + report.outside == 0 && report.strands > 0 {
        vec!["`cover` lies neither over these strands nor under them, so it tells nothing about them".to_owned()]
    } else if report.outside > APART {
        let mut names: Vec<&str> = found.iter().map(|&(name, _)| name).collect();
        names.dedup();
        let worst = found.iter().max_by(|a, b| a.1.height.total_cmp(&b.1.height));
        worst
            .map(|(name, at)| {
                format!(
                    "{} lie outside the cover, {name} the furthest: outside {}",
                    listed(&names),
                    place(at)
                )
            })
            .into_iter()
            .collect()
    } else {
        found
            .iter()
            .map(|(name, at)| {
                let what = if at.edge { "has an edge" } else { "lies" };
                format!("{name} {what} outside {}", place(at))
            })
            .collect()
    };
    Ok((report, told))
}
