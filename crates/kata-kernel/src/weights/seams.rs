//! Which copies of a point share skin weights, without joining surfaces that only touch.

use kata_lib::mesh::cut_pairs;
use kata_model::{Sets, SkinRows};
use std::collections::BTreeMap;

type Skin<'a> = (&'a SkinRows<u16>, &'a SkinRows<f32>);

/// A point on a border that meets another one, where nothing tells a cut from two surfaces that only touch.
#[derive(Debug)]
pub struct Undecided {
    pub point: usize,
    /// The part of its weight that is on other joints than that of the point it meets.
    pub apart: f32,
}

/// Copies whose weights differ by no more than this share get one row unasked. It moves neither side by more than half of
/// that share, so it does no harm where two surfaces only touch, and importers round the copies of a seam by less.
const SAME_WEIGHTS: f32 = 0.01;

/// The part of its weight that one point has on other joints than another. All of it, if the other has none.
fn weights_apart(joints: &SkinRows<u16>, weights: &SkinRows<f32>, [a, b]: [usize; 2]) -> f32 {
    let mut shares: BTreeMap<u16, f32> = BTreeMap::new();
    for (i, sign) in [(a, 1.), (b, -1.)] {
        let mass = weights[i].iter().sum::<f32>().max(f32::MIN_POSITIVE);
        for (&joint, &weight) in joints[i].iter().zip(&weights[i]) {
            *shares.entry(joint).or_default() += sign * weight / mass;
        }
    }
    let more = |sign: f32| shares.values().map(|share| (sign * share).max(0.)).sum::<f32>();
    more(1.).max(more(-1.))
}

pub struct Seams {
    pub first: Vec<u32>,
    pub undecided: Vec<Undecided>,
}

impl Seams {
    pub fn find(
        positions: &[[f32; 3]],
        faces: &[[u32; 3]],
        skin: Option<Skin<'_>>,
        cut: Option<&[bool]>,
        groups: Option<&[i32]>,
    ) -> Result<Self, String> {
        let n = positions.len();
        if cut.is_some_and(|cut| cut.len() != n) {
            return Err("weld_seams needs to know of each point whether it is on a cut".into());
        }
        if groups.is_some_and(|groups| groups.len() != n) {
            return Err("point_groups length does not match point count".into());
        }
        if let Some((joints, weights)) = skin
            && (joints.len() != n || weights.len() != n || joints.width != weights.width)
        {
            return Err("skin dimensions do not match point count".into());
        }
        let mut copies = Sets::new(n);
        let mut undecided: BTreeMap<usize, f32> = BTreeMap::new();
        for pair in cut_pairs(positions, faces, cut.is_some()) {
            let pair @ [a, b] = pair.map(|i| i as usize);
            if groups.is_some_and(|g| g[a] != g[b]) {
                continue;
            }
            let apart = skin.map_or(0., |(joints, weights)| weights_apart(joints, weights, pair));
            match cut.map(|cut| [cut[a], cut[b]]) {
                Some([true, true]) => copies.join(a, b),
                Some([false, false]) => {}
                None if apart <= SAME_WEIGHTS => copies.join(a, b),
                _ => {
                    for i in pair {
                        let most = undecided.entry(i).or_default();
                        *most = most.max(apart);
                    }
                }
            }
        }
        Ok(Self {
            first: copies.roots(),
            undecided: undecided
                .into_iter()
                .map(|(point, apart)| Undecided { point, apart })
                .collect(),
        })
    }

    /// Only the cut test uses triangles. Smoothing still follows the original polygon edges.
    pub fn sheet(
        positions: &[[f32; 3]],
        corners: &[u32],
        sizes: &[u32],
        skin: Option<Skin<'_>>,
        cut: Option<&[bool]>,
        groups: Option<&[i32]>,
        rings: Option<&[u32]>,
    ) -> Result<Self, String> {
        if sizes.iter().map(|&n| n as usize).sum::<usize>() > corners.len() {
            return Err("faces name more corners than there are".into());
        }
        if let Some(corner) = corners.iter().find(|&&v| v as usize >= positions.len()) {
            return Err(format!("faces name point {corner} of {}", positions.len()));
        }
        let mut triangles = Vec::new();
        let mut rest = corners;
        for &size in sizes {
            let (face, after) = rest.split_at(size as usize);
            rest = after;
            for i in 2..face.len() {
                triangles.push([face[0], face[i - 1], face[i]]);
            }
        }
        let mut seams = Self::find(positions, &triangles, skin, cut, groups)?;
        // Independent hair cards can cross at the same centre. Only members of the same ring move together.
        if let Some(rings) = rings {
            if rings.len() != positions.len() {
                return Err("rings length does not match point count".into());
            }
            let mut leaders = BTreeMap::new();
            for (row, &ring) in rings.iter().enumerate() {
                let key = (ring, groups.map(|g| g[row]));
                seams.first[row] = *leaders.entry(key).or_insert(seams.first[row]);
            }
        }
        Ok(seams)
    }

    #[must_use]
    pub fn groups(&self) -> Vec<Vec<usize>> {
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (i, &leader) in self.first.iter().enumerate() {
            if leader as usize != i {
                groups.entry(leader).or_insert_with(|| vec![leader as usize]).push(i);
            }
        }
        groups.into_values().collect()
    }
}
