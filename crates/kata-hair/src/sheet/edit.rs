use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::{Id, Lock, Point, Style, fan::Relayout};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    #[serde(default)]
    edits: Vec<Edit>,
    relayout: Option<Relayout>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    id: Id,
    range: Option<[usize; 2]>,
    set: Option<Values>,
    delta: Option<Values>,
    freeze: Option<bool>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Values {
    tip: Option<Point>,
    tip_span: Option<Point>,
    thickness: Option<f32>,
    left: Option<Point>,
    right: Option<Point>,
    ridge: Option<Point>,
    width: Option<f32>,
    depth: Option<f32>,
    bulge: Option<f32>,
    tilt: Option<f32>,
}

impl Lock {
    fn change(&mut self, values: &Values, range: Option<[usize; 2]>, delta: bool) -> Result<(), String> {
        let shift = |p: &mut Point, target| {
            if let Some(t) = target {
                *p = if delta {
                    (Vec3::from(*p) + Vec3::from(t)).to_array()
                } else {
                    t
                };
            }
        };
        let update = |old, value| if delta { old + value } else { value };
        shift(&mut self.tip, values.tip);
        shift(&mut self.tip_span, values.tip_span);
        if let Some(thickness) = values.thickness {
            self.thickness = update(self.thickness, thickness);
        }
        if let Some(rise) = values.bulge {
            self.bulge = update(self.bulge, rise);
        }
        if let Some(angle) = values.tilt {
            self.tilt = update(self.tilt, angle);
        }
        if values.ridge.is_none()
            && values.left.is_none()
            && values.right.is_none()
            && values.width.is_none()
            && values.depth.is_none()
        {
            return Ok(());
        }
        let last = self.left.len() - 1;
        let [a, b] = range.unwrap_or([1, last]);
        if a > b || b > last {
            return Err(format!("give an inclusive range in 0..={last}, or edit tip"));
        }
        if a == 0 && (values.width.is_some() || values.depth.is_some()) {
            return Err("use left or right for scalp roots, width and depth start at 1".into());
        }
        for i in a..=b {
            let (l, r) = (&mut self.left[i], &mut self.right[i]);
            shift(l, values.left);
            shift(r, values.right);
            if values.ridge.is_some() {
                let ridge = self.ridge.get_or_insert_with(|| vec![[0.; 3]; last + 1]);
                shift(&mut ridge[i], values.ridge);
            }
            if let Some(width) = values.width {
                let span = Vec3::from(*r) - Vec3::from(*l);
                let center = (Vec3::from(*r) + Vec3::from(*l)) * 0.5;
                let axis = span
                    .try_normalize()
                    .ok_or_else(|| format!("control {i} has zero width, move an edge first"))?;
                let half = axis * (0.5 * update(span.length(), width));
                *l = (center - half).to_array();
                *r = (center + half).to_array();
            }
            if let Some(depth) = values.depth {
                let dz = if delta { depth } else { depth - l[2].midpoint(r[2]) };
                l[2] += dz;
                r[2] += dz;
            }
        }
        Ok(())
    }
}

impl Style {
    // One writer per shared edge. Direct edits propagate from either side.
    // When laying out, the left-hand lock owns the edge unless its neighbour is frozen.
    pub(super) fn share(&mut self, changed: Option<&Id>, proposed: Option<&BTreeMap<Id, Lock>>) {
        for (a, b, end) in &self.forks {
            if changed.is_some_and(|id| id != a && id != b) {
                continue;
            }
            let from_b = match (changed, proposed) {
                (Some(id), _) => id == b,
                (_, Some(locks)) => !locks.contains_key(b),
                _ => self.locks[b].frozen,
            };
            let (source, target) = if from_b { (b, a) } else { (a, b) };
            let points = if from_b {
                &self.locks[source].left
            } else {
                &self.locks[source].right
            };
            let shared = points[..=*end].to_vec();
            let dest = self.locks.get_mut(target).expect("validated fork");
            let edge = if from_b { &mut dest.right } else { &mut dest.left };
            edge[..=*end].copy_from_slice(&shared);
        }
    }

    pub fn edit(&mut self, batch: &Batch) -> Result<BTreeSet<Id>, String> {
        let mut requested = BTreeSet::new();
        self.validate()?;
        for edit in &batch.edits {
            let id = &edit.id;
            requested.insert(id.clone());
            let lock = self
                .locks
                .get_mut(id)
                .ok_or_else(|| format!("no lock {id}, see part.regions"))?;
            for (values, delta) in [(&edit.set, false), (&edit.delta, true)] {
                if let Some(values) = values {
                    lock.change(values, edit.range, delta)
                        .map_err(|e| format!("{id}: {e}"))?;
                }
            }
            if let Some(freeze) = edit.freeze {
                lock.frozen = freeze;
            }
            self.share(Some(id), None);
        }
        if let Some(layout) = &batch.relayout {
            self.relayout(layout, &mut requested)?;
        }
        Ok(requested)
    }
}
