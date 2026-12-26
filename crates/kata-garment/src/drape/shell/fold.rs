//! Split the lining at a folded fan with no common inward direction.
use super::{MovedEdges, Shell, inner, sorted};
use glam::{DVec3, Vec3};
use kata_lib::panels::offset_axis;
use kata_model::Mesh;
use std::collections::{BTreeMap, BTreeSet};

struct Corner {
    face: u32,
    next: u32,
    prev: u32,
    normal: DVec3,
}

struct Split {
    offsets: [DVec3; 2],
    second: BTreeSet<u32>,
}

fn split(fan: &[Corner], ray: impl Fn(u32) -> DVec3) -> Option<Split> {
    let folds: Vec<_> = fan
        .iter()
        .filter_map(|left| {
            let right = fan.iter().find(|right| right.prev == left.next)?;
            (left.normal.dot(right.normal) < 0.).then_some((left, right))
        })
        .collect();
    let &[(left, right), (other, opposite)] = folds.as_slice() else {
        return None;
    };
    if left.normal.dot(ray(right.next)) < 0. {
        // Inside a narrow return each end of the ridge needs its own
        // bisector between the two transverse rays of the cloth.
        let across = |a: &Corner, b: &Corner| -(ray(a.prev) + ray(b.next)).normalize_or_zero();
        Some(Split {
            offsets: [across(left, right), across(other, opposite)],
            second: [other.face, opposite.face].into(),
        })
    } else {
        // Bisect each wall normal with the ridge direction. A straight
        // chord between opposite normals can cut back through a bent ridge.
        let ridge = ((left.normal + right.normal).normalize_or_zero()
            + (other.normal + opposite.normal).normalize_or_zero())
        .normalize_or_zero();
        let (front, back): (Vec<_>, Vec<_>) = fan.iter().partition(|corner| corner.normal.dot(left.normal) >= 0.);
        let axis = |side: &[&Corner]| {
            let wall = offset_axis(&side.iter().map(|c| c.normal).collect::<Vec<_>>());
            (wall + ridge).normalize_or_zero()
        };
        Some(Split {
            offsets: [axis(&front), axis(&back)],
            second: back.iter().map(|corner| corner.face).collect(),
        })
    }
}

fn splits(mesh: &Mesh, twin: &[u32], shell: &Shell) -> BTreeMap<u32, Split> {
    let point = |i: u32| Vec3::from(mesh.positions[i as usize]).as_dvec3();
    let mut fans: Vec<_> = (0..twin.len()).map(|_| Vec::new()).collect();
    for (face, tri) in (0_u32..).zip(mesh.indices.iter()) {
        let [a, b, c] = tri.map(point);
        let normal = (b - a).cross(c - a).normalize();
        let [a, b, c] = tri.map(|i| twin[i as usize]);
        for (i, next, prev) in [(a, b, c), (b, c, a), (c, a, b)] {
            fans[i as usize].push(Corner {
                face,
                next,
                prev,
                normal,
            });
        }
    }
    (0_u32..)
        .zip(fans)
        .filter_map(|(i, fan)| {
            let offset = point(i) - Vec3::from(shell.positions[twin.len() + i as usize]).as_dvec3();
            if fan.iter().all(|c| c.normal.dot(offset) > 0.) {
                return None;
            }
            let cut = split(&fan, |j| (point(j) - point(i)).normalize())?;
            Some((i, cut))
        })
        .collect()
}

impl Shell {
    pub(super) fn split_folds(&mut self, mesh: &Mesh, twin: &[u32], thickness: f32) -> Result<MovedEdges, String> {
        let cuts = splits(mesh, twin, self);
        if cuts.is_empty() {
            return Ok(MovedEdges::new());
        }
        let n = twin.len();
        let mut copies = BTreeMap::new();
        for (i, &station) in twin.iter().enumerate() {
            let Some(cut) = cuts.get(&station) else { continue };
            let [first, second] = cut
                .offsets
                .map(|axis| (Vec3::from(mesh.positions[i]) - thickness * axis.as_vec3()).to_array());
            self.positions[n + i] = first;
            copies.insert(n + i, u32::try_from(self.positions.len()).map_err(|e| e.to_string())?);
            self.positions.push(second);
            self.ids.push(inner(self.ids[n + i]));
            self.rows.push(self.rows[i]);
        }
        for (face, parent) in self.indices.iter_mut().zip(&self.parents).skip(mesh.indices.len()) {
            for row in face {
                let i = *row as usize;
                if let Some(&copy) = copies.get(&i)
                    && cuts[&twin[i - n]].second.contains(&parent.expect("shell parent"))
                {
                    *row = copy;
                }
            }
        }
        Ok(self.close_splits(mesh.indices.len(), twin))
    }

    // Rejoin each cut edge. One split endpoint opens a triangle, two
    // split endpoints open a quad. Compare IDs across UV and normal seams.
    fn close_splits(&mut self, start: usize, twin: &[u32]) -> MovedEdges {
        let mut moved = MovedEdges::new();
        let end = self.indices.len();
        let mut pairs = BTreeMap::new();
        for face in start..end {
            let [a, b, c] = self.indices[face];
            for (i, j) in [(a, b), (b, c), (c, a)] {
                if (i as usize) < twin.len() || (j as usize) < twin.len() {
                    continue;
                }
                let [from, to] = [i, j].map(|x| twin[self.rows[x as usize] as usize]);
                if i.max(j) as usize >= 2 * twin.len() {
                    let source = sorted([from, to].map(|row| self.ids[row as usize]));
                    moved.insert(source, sorted([i, j].map(|row| self.ids[row as usize])));
                }
                if let Some((right, left)) = pairs.remove(&(to, from)) {
                    for tri in [[j, i, left], [left, right, j]] {
                        if self.ids[tri[1] as usize] != self.ids[tri[2] as usize] {
                            self.indices.push(tri);
                            self.parents.push(self.parents[face]);
                        }
                    }
                } else {
                    pairs.insert((from, to), (i, j));
                }
            }
        }
        moved
    }
}
