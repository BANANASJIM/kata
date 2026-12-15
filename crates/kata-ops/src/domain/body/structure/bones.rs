//! How settled bones sit: how close each comes to the skin, and how bones of different segments meet.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_anatomy::structure::{Alignment, Layout};
use kata_lib::project::{Projection, Projector};
use kata_model::PartTree;
use serde_json::{Value, json};

use super::{Surfaces, points};
use crate::{Error, part};

/// Signed distance to a surface, negative inside: by its volume when closed, else by its nearest face's winding.
pub fn side(surface: &Projector, p: DVec3) -> f64 {
    sided(&surface.closest(p.as_vec3().to_array()))
}

fn sided(hit: &Projection) -> f64 {
    let by_winding = if hit.behind { -hit.distance } else { hit.distance };
    f64::from(hit.signed_distance.unwrap_or(by_winding))
}

/// Per bone part: its least distance inside the skin (negative when out) and how many vertices are out.
pub fn clearance(tree: &PartTree, layout: &Layout, skin: &Projector) -> Result<BTreeMap<String, Value>, Error> {
    layout
        .segments
        .iter()
        .flat_map(|s| &s.parts)
        .map(|path| {
            let depths: Vec<f64> = points(part(tree, path)?).iter().map(|p| side(skin, *p)).collect();
            let out = depths.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let outside = depths.iter().filter(|d| **d > 0.0).count();
            Ok((path.clone(), json!({"clearance_m": -out, "outside": outside})))
        })
        .collect()
}

/// The least signed gap between two bones, negative when either reaches into the other. Only points within
/// `within` of the other bone are sided: an open bone's winding says nothing about points far from it.
fn gap(points: [&[DVec3]; 2], surfaces: [&Projector; 2], within: f64) -> f64 {
    let into = |from: &[DVec3], other: &Projector| {
        from.iter()
            .map(|p| {
                let hit = other.closest(p.as_vec3().to_array());
                let distance = f64::from(hit.distance);
                if distance < within { sided(&hit) } else { distance }
            })
            .fold(f64::INFINITY, f64::min)
    };
    into(points[0], surfaces[1]).min(into(points[1], surfaces[0]))
}

fn near(a: &[DVec3], b: &[DVec3], within: f64) -> bool {
    let bounds = |p: &[DVec3]| {
        p.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), q| {
            (lo.min(*q), hi.max(*q))
        })
    };
    let ((alo, ahi), (blo, bhi)) = (bounds(a), bounds(b));
    (alo - within).cmple(bhi).all() && (blo - within).cmple(ahi).all()
}

/// Bones of different segments within `joint_m` in the source: their gap before and after, and each side's
/// segment scale.
pub fn joints(
    tree: &PartTree,
    source: &PartTree,
    layout: &Layout,
    aligned: &Alignment,
) -> Result<BTreeMap<String, Value>, Error> {
    let mut bones = Vec::new();
    for segment in &layout.segments {
        for path in &segment.parts {
            let points = [points(part(source, path)?), points(part(tree, path)?)];
            bones.push((segment.name.as_str(), path, points));
        }
    }
    let (mut was, mut now) = (Surfaces::new(source), Surfaces::new(tree));
    let mut out = BTreeMap::new();
    for (i, (sa, a, pa)) in bones.iter().enumerate() {
        for (sb, b, pb) in &bones[i + 1..] {
            if sa == sb || !near(&pa[0], &pb[0], layout.joint_m) {
                continue;
            }
            let before = gap([&pa[0], &pb[0]], [&*was.get(a)?, &*was.get(b)?], layout.joint_m);
            if before >= layout.joint_m {
                continue;
            }
            let after = gap([&pa[1], &pb[1]], [&*now.get(a)?, &*now.get(b)?], layout.joint_m);
            let scale = [sa, sb].map(|s| aligned.transforms[*s].size);
            out.insert(format!("{a}|{b}"), json!({"gap_m": [before, after], "scale": scale}));
        }
    }
    Ok(out)
}
