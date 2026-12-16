//! Preview the loose assembly, then weld and solve under the same local boundary.
use super::{Assembly, Collider, Draft, Mesh, Named, Offsets, Region, Vec3, guide, solve};
use kata_lib::blend::Joints;
use std::collections::HashMap;

pub struct Built {
    pub mesh: Mesh,
    pub last_step_m: f32,
    pub backend: String,
    pub active: Vec<bool>,
    pub offsets: Offsets,
    pub before_weld: Named<f32>,
    pub sewing_backend: Option<String>,
}

struct Boundary {
    active: Vec<bool>,
    fixed: Vec<(usize, Vec3)>,
    delta: Vec<(usize, [f64; 3])>,
}

impl Boundary {
    fn hold(&self, xyz: &mut [Vec3]) {
        for &(i, p) in &self.fixed {
            xyz[i] = p;
        }
    }
}

impl Assembly {
    fn boundary(&self, draft: &Draft, region: Option<&Region>) -> Result<Boundary, String> {
        let mut boundary = Boundary {
            active: vec![true; self.rest.len()],
            fixed: Vec::new(),
            delta: Vec::new(),
        };
        match region {
            Some(Region::Local { old, mesh, local, .. }) => {
                if draft.sizes()? != old.sizes()?
                    || mesh.positions.len() != self.rest.len() * draft.walls().count()
                    || old.assemble()?.strip.indices != self.strip.indices
                {
                    return Err("layout changed, omit local for a full drape".into());
                }
                boundary.active = self.active(draft, old, local)?;
                for (i, &movable) in boundary.active.iter().enumerate() {
                    if !movable {
                        boundary.fixed.push((i, mesh.positions[i].into()));
                    }
                }
            }
            Some(Region::Replay { mesh, ids, offsets }) => {
                let frozen: std::collections::HashSet<_> = ids.iter().copied().collect();
                let saved: HashMap<_, _> = mesh
                    .point_keys()
                    .iter()
                    .copied()
                    .zip(mesh.positions.iter().copied())
                    .filter(|(id, _)| frozen.contains(id))
                    .collect();
                for (i, id) in draft.samples(self).take(self.rest.len()).enumerate() {
                    if let Some(&position) = saved.get(&id) {
                        boundary.active[i] = false;
                        boundary.fixed.push((i, position.into()));
                    } else if let Some(&offset) = offsets.get(&id) {
                        boundary.delta.push((i, offset));
                    }
                }
                if boundary.delta.len() != offsets.len() {
                    return Err(
                        "local fold samples changed. Restore their sampling or use revise(..., freeze=False)".into(),
                    );
                }
            }
            None => {}
        }
        Ok(boundary)
    }

    pub fn drape(
        &mut self,
        draft: &Draft,
        body: Option<&Mesh>,
        joints: Joints<'_>,
        colliders: &[Collider],
        region: Option<&Region>,
    ) -> Result<Built, String> {
        draft.solve.validate()?;
        let guides = self.guides(draft)?;
        let boundary = self.boundary(draft, region)?;
        let active = &boundary.active;
        let domain = solve::Domain { active, colliders };
        let baseline = if let Some(Region::Local {
            old,
            mesh,
            fold_patch: true,
            ..
        }) = region
        {
            Some((mesh, self.guides(old)?))
        } else {
            None
        };
        let mut solve = |fields: &[guide::Guide]| -> Result<_, String> {
            let mut xyz: Vec<_> = self.strip.positions.iter().copied().map(Vec3::from).collect();
            let place = |a: &Self, xyz: &mut [Vec3]| {
                a.displace(xyz, fields, |g| g.depth);
                boundary.hold(xyz);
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
        let mut offsets = Offsets::new();
        if let Some((mesh, old)) = baseline {
            // Keep the difference between the existing drape and the old guides solved under this boundary.
            let (baseline, ..) = solve(&old)?;
            let keys = mesh.point_keys();
            for (i, p) in xyz.iter_mut().enumerate().filter(|(i, _)| active[*i]) {
                let corrected = Vec3::from(mesh.positions[i]) + (*p - baseline[i]);
                if corrected != *p {
                    offsets.insert(keys[i], (corrected.as_dvec3() - p.as_dvec3()).to_array());
                    *p = corrected;
                }
            }
        }
        for (i, delta) in &boundary.delta {
            xyz[*i] = (xyz[*i].as_dvec3() + glam::DVec3::from(*delta)).as_vec3();
        }
        boundary.hold(&mut xyz);
        let mesh = draft.render(self, &xyz, body, joints)?;
        Ok(Built {
            mesh,
            last_step_m,
            backend,
            active: boundary.active,
            offsets,
            before_weld,
            sewing_backend,
        })
    }
}
