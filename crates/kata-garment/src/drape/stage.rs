//! Preview the loose assembly, then weld and solve under the same local boundary.
use super::{Assembly, Collider, Draft, Mesh, Named, Region, Vec3, guide, solve};

pub struct Built {
    pub mesh: Mesh,
    pub last_step_m: f32,
    pub backend: String,
    pub selected: usize,
    pub before_weld: Named<f32>,
    pub sewing_backend: Option<String>,
}

impl Assembly {
    pub fn drape(
        &mut self,
        draft: &Draft,
        body: Option<&Mesh>,
        names: &[String],
        colliders: &[Collider],
        region: Option<&Region>,
    ) -> Result<Built, String> {
        draft.solve.validate()?;
        let guides = self.guides(draft)?;
        let active = if let Some(r) = region {
            if draft.sizes()? != r.old.sizes()?
                || r.mesh.positions.len() < self.rest.len()
                || r.old.assemble()?.strip.indices != self.strip.indices
            {
                return Err("layout changed, omit local for a full drape".into());
            }
            self.active(draft, r.old, r.local)?
        } else {
            vec![true; self.rest.len()]
        };
        let freeze = |xyz: &mut [Vec3]| {
            if let Some(r) = region {
                for (i, p) in xyz.iter_mut().enumerate() {
                    if !active[i] {
                        *p = r.mesh.positions[i].into();
                    }
                }
            }
        };
        let baseline = region
            .filter(|r| r.fold_patch)
            .map(|r| self.guides(r.old))
            .transpose()?;
        let domain = solve::Domain {
            active: &active,
            colliders,
        };
        let mut solve = |fields: &[guide::Guide]| -> Result<_, String> {
            let mut xyz: Vec<_> = self.strip.positions.iter().copied().map(Vec3::from).collect();
            let place = |a: &Self, xyz: &mut [Vec3]| {
                a.displace(xyz, fields, |g| g.depth);
                freeze(xyz);
            };
            let mut before_weld = Named::new();
            let mut sewing_backend = None;
            if let Some(sew) = &draft.sew {
                let joined = std::mem::replace(&mut self.leader, (0..xyz.len()).collect());
                place(self, &mut xyz);
                let stage = self.relax(draft, &mut xyz, fields, &domain, true);
                self.leader = joined;
                let stage = stage?;
                for (id, [left, right]) in &draft.seams {
                    let gap = self
                        .pairs(left, right)
                        .map(|(i, j)| xyz[i].distance(xyz[j]))
                        .fold(0., f32::max);
                    before_weld.insert(id.clone(), gap);
                }
                if sew.preview {
                    return Ok((xyz, stage, before_weld, None));
                }
                sewing_backend = Some(stage.1);
                self.weld(&mut xyz);
            } else {
                place(self, &mut xyz);
            }
            let residual = self.relax(draft, &mut xyz, fields, &domain, false)?;
            self.displace(&mut xyz, fields, |g| g.post);
            Ok((xyz, residual, before_weld, sewing_backend))
        };
        let (mut xyz, (last_step_m, backend), before_weld, sewing_backend) = solve(&guides)?;
        if let (Some(r), Some(previous)) = (region, baseline) {
            // The frozen boundary differs from the original full solve.
            // Subtract its response under the old guides, preserving sculpt
            // detail and making repeated edits to the same value drift-free.
            let (baseline, ..) = solve(&previous)?;
            for (i, p) in xyz.iter_mut().enumerate() {
                *p = Vec3::from(r.mesh.positions[i]) + (*p - baseline[i]);
            }
        }
        freeze(&mut xyz);
        let mesh = draft.render(self, &xyz, body, names)?;
        Ok(Built {
            mesh,
            last_step_m,
            backend,
            before_weld,
            sewing_backend,
            selected: active.iter().filter(|&&v| v).count(),
        })
    }
}
