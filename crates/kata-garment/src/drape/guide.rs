use super::{Assembly, Draft, Id, Mesh, Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fold {
    pub panel: Id,
    pub line: Vec<[f32; 2]>,
    pub width: f32,
    #[serde(default)]
    pub depth: f32,
    #[serde(default)]
    pub angle: f32,
    #[serde(default)]
    pub post: f32,
    #[serde(default)]
    pub skew: f32,
    #[serde(default)]
    pub taper: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Local {
    Panel(Id),
    Seam(Id),
    Fold(Id),
}

impl Fold {
    /// Influence at a material coordinate, with the same skew and taper as the solver.
    #[must_use]
    pub fn weight(&self, uv: [f32; 2]) -> f32 {
        self.profile(uv.into()).0
    }

    pub(super) fn profile(&self, uv: Vec2) -> (f32, Vec2) {
        let mut best = f32::INFINITY;
        let mut tangent = Vec2::ZERO;
        let mut side = 0.0;
        let mut along = 0.;
        let mut total = 0.;
        for pair in self.line.windows(2) {
            let start = Vec2::from(pair[0]);
            let d = Vec2::from(pair[1]) - start;
            let from = uv - start;
            let t = (from.dot(d) / d.length_squared()).clamp(0.0, 1.0);
            let dist = (from - t * d).length();
            if dist < best {
                best = dist;
                tangent = d.normalize();
                side = tangent.perp_dot(from);
                along = t.mul_add(d.length(), total);
            }
            total += d.length();
        }
        // Compact support is also the footprint of a local fold edit.
        let radius = self.width * self.skew.mul_add(side.signum(), 1.0);
        let r = (best / radius).min(1.0);
        let falloff = |s: f32| (1.0 - s).powi(2) * s.mul_add(2.0, 1.0);
        let end = if self.taper > 0. {
            let t = (along.min(total - along) / (self.taper * total)).clamp(0., 1.);
            falloff(1. - t)
        } else {
            1.
        };
        (falloff(r) * end, tangent)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Guide {
    pub depth: f32,
    pub post: f32,
    // Target normal turning angle across each chart axis.
    pub angle: Vec2,
}

impl Assembly {
    pub(super) fn guides(&self, draft: &Draft) -> Result<Vec<Guide>, String> {
        let mut guides = vec![Guide::default(); self.rest.len()];
        for (name, fold) in &draft.folds {
            if fold.line.len() < 2
                || fold.width <= 0.0
                || !(0.0..=0.5).contains(&fold.taper)
                || fold.skew.abs() >= 1.0
                || fold.line.windows(2).any(|p| Vec2::from(p[0]) == Vec2::from(p[1]))
            {
                return Err(format!(
                    "fold {name}: give distinct consecutive UV points, positive width, taper 0..0.5, |skew| < 1"
                ));
            }
            let c = self
                .layout
                .get(&fold.panel)
                .ok_or_else(|| format!("fold {name}: no panel {}", fold.panel))?;
            let end = c.start + c.rows * c.columns;
            for (g, &uv) in guides[c.start..end].iter_mut().zip(&self.strip.uvs[c.start..end]) {
                let (w, t) = fold.profile(uv.into());
                g.depth = fold.depth.mul_add(w, g.depth);
                g.post = fold.post.mul_add(w, g.post);
                let axis = t.perp();
                g.angle += axis * axis * (fold.angle.to_radians() * w);
            }
        }
        Ok(guides)
    }

    pub(super) fn active(&self, draft: &Draft, old: &Draft, local: &Local) -> Result<Vec<bool>, String> {
        let mut selected = vec![false; self.rest.len()];
        let mut panel = |id: &Id, fold: Option<&Fold>| -> Result<(), String> {
            let c = self.layout.get(id).ok_or_else(|| format!("no panel {id}"))?;
            for (i, v) in selected.iter_mut().enumerate().skip(c.start).take(c.rows * c.columns) {
                *v |= fold.is_none_or(|f| f.profile(self.strip.uvs[i].into()).0 > 0.0);
            }
            Ok(())
        };
        match local {
            Local::Panel(id) => panel(id, None)?,
            Local::Seam(id) => {
                for side in draft.seams.get(id).ok_or_else(|| format!("no seam {id}"))? {
                    if let Some(edge) = &draft.interfaces[side].perimeter {
                        panel(&edge.panel, None)?;
                    }
                    for e in &draft.interfaces[side].edges {
                        panel(&e.panel, None)?;
                    }
                }
            }
            Local::Fold(id) => {
                let mut found = false;
                for f in [old, draft].into_iter().filter_map(|d| d.folds.get(id)) {
                    panel(&f.panel, Some(f))?;
                    found = true;
                }
                if !found {
                    return Err(format!("no fold {id}"));
                }
            }
        }
        // Keep the common edge fixed if even one copy belongs to the frozen side.
        for (i, &root) in self.leader.iter().enumerate() {
            selected[root] &= selected[i];
        }
        Ok(self.leader.iter().map(|&r| selected[r]).collect())
    }

    pub(super) fn weld(&self, xyz: &mut [Vec3]) {
        let mut sums = vec![(Vec3::ZERO, 0.0); xyz.len()];
        let mut fixed = vec![false; xyz.len()];
        for (i, &r) in self.leader.iter().enumerate() {
            fixed[r] |= self.pinned[i];
        }
        for (i, &r) in self.leader.iter().enumerate() {
            if self.pinned[i] || !fixed[r] {
                sums[r].0 += xyz[i];
                sums[r].1 += 1.0;
            }
        }
        for (i, &r) in self.leader.iter().enumerate() {
            xyz[i] = sums[r].0 / sums[r].1;
        }
    }

    pub(super) fn displace(&self, xyz: &mut [Vec3], guides: &[Guide], height: impl Fn(&Guide) -> f32) {
        let mut normals = vec![Vec3::ZERO; xyz.len()];
        for &face in &self.strip.indices {
            let [a, b, c] = face.map(|i| xyz[i as usize]);
            let normal = (b - a).cross(c - a);
            for i in face {
                normals[self.leader[i as usize]] += normal;
            }
        }
        for (i, p) in xyz.iter_mut().enumerate() {
            if !self.pinned[i] {
                *p += normals[self.leader[i]].normalize_or_zero() * height(&guides[i]);
            }
        }
        self.weld(xyz);
    }
}

pub struct Region<'a> {
    pub old: &'a Draft,
    pub mesh: &'a Mesh,
    pub local: &'a Local,
    pub fold_patch: bool,
}
