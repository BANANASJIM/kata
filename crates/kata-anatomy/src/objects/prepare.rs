use super::{Body, Material, Object, Scene, material, shell::normal, volume::boundary};
use glam::{DVec3, Vec3};
use kata_model::Mesh;
use std::collections::BTreeMap;

impl Scene {
    pub(super) fn add(&mut self, name: &str, mesh: &Mesh, body: &Body) -> Result<(), String> {
        let mat = Material::read(mesh)?;
        let rigid = matches!(mat, Material::Rigid);
        if body.guide_n_m < 0. {
            return Err(format!("guide_n_m must be nonnegative, got {}", body.guide_n_m));
        }
        if rigid && body.guide_n_m > 0. {
            return Err("guide_n_m requires a soft object".into());
        }
        if rigid && !body.loads_n.is_empty() {
            return Err("loads_n requires a soft object".into());
        }
        let start = self.start.len();
        self.start
            .extend(mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()));
        let surface = start..self.start.len();
        if surface.is_empty() || mesh.indices.is_empty() {
            return Err("supply a triangle surface".into());
        }
        let first = self.tets.len();
        let mut scale = vec![0.; surface.len()];
        match (mat, &body.volume) {
            (Material::Rigid, None) => (),
            (Material::Solid { mu_pa, kappa_pa }, Some(volume)) => {
                let mut rest = material::rest(mesh)?;
                for &[r, p] in &volume.interior {
                    rest.push(DVec3::from(r));
                    self.start.push(DVec3::from(p));
                }
                scale.resize(rest.len(), 0.);
                let mut cells = volume.build(&rest, &mut scale, mu_pa.into(), kappa_pa.into())?;
                check_surface(mesh, &cells)?;
                for cell in &mut cells {
                    cell.ids = cell.ids.map(|i| i + start);
                    if cell.elastic(&self.start).determinant() <= 0. {
                        return Err(format!(
                            "inverted initial cell {:?}, reduce the pose step",
                            cell.ids.map(|i| i - start)
                        ));
                    }
                }
                self.tets.extend(cells);
            }
            (Material::Membrane { tension_n_m, area_n_m }, None) => {
                self.add_membrane(mesh, start, tension_n_m, area_n_m, &mut scale)?;
            }
            _ => return Err("supply volume exactly for solid parts".into()),
        }
        let end = self.start.len();
        self.fixed.resize(end, rigid);
        self.loads.resize(end, DVec3::ZERO);
        self.guide.resize(end, body.guide_n_m);
        let ids: BTreeMap<_, _> = mesh.point_keys().iter().copied().zip(surface.clone()).collect();
        if !rigid && ids.len() != surface.len() {
            return Err("weld seam copies to a single simulation point per point ID".into());
        }
        let index = |id: &u64| ids.get(id).copied().ok_or_else(|| format!("unknown point ID {id}"));
        for id in &body.fixed {
            self.fixed[index(id)?] = true;
        }
        for (id, &load) in &body.loads_n {
            self.loads[index(id)?] = DVec3::from(load);
        }
        for (i, k) in (start..end).zip(scale) {
            if k <= 0. && !self.fixed[i] {
                return Err(format!("unconnected node {}", i - start));
            }
            self.scale
                .push(if self.fixed[i] { 1. } else { (k + self.guide[i]).sqrt() });
        }
        self.bodies.insert(
            name.into(),
            Object {
                interior: surface.end..end,
                surface,
                cells: first..self.tets.len(),
                mesh: mesh.clone(),
            },
        );
        Ok(())
    }

    fn add_membrane(
        &mut self,
        mesh: &Mesh,
        start: usize,
        tension_n_m: f32,
        area_n_m: f32,
        scale: &mut [f64],
    ) -> Result<(), String> {
        let rest = material::rest(mesh)?;
        for tri in &mesh.indices[..] {
            let ids = tri.map(|i| i as usize);
            let area = normal(ids, &rest).length() * 0.5;
            let nodes = ids.map(|i| start + i);
            if area == 0. || normal(nodes, &self.start).length() == 0. {
                return Err(format!("degenerate membrane triangle {tri:?}"));
            }
            self.triangles.push((nodes, area, area_n_m.into()));
            let [a, b, c] = ids;
            for [i, j] in [[a, b], [b, c], [c, a]] {
                let len = rest[i].distance(rest[j]);
                let stiffness = f64::from(tension_n_m) * area / (3. * len * len);
                self.springs.push(([start + i, start + j], len, stiffness));
                scale[i] += stiffness;
                scale[j] += stiffness;
            }
        }
        Ok(())
    }
}

fn check_surface(mesh: &Mesh, cells: &[super::Tet]) -> Result<(), String> {
    let mut faces = boundary(cells.iter().map(|c| c.ids))?;
    let mut supplied: Vec<_> = mesh.indices.iter().map(|f| f.map(|i| i as usize)).collect();
    for tris in [&mut faces, &mut supplied] {
        for t in tris.iter_mut() {
            t.sort_unstable();
        }
        tris.sort_unstable();
    }
    if faces != supplied {
        return Err("cell boundary must match the part triangles".into());
    }
    Ok(())
}
