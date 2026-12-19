//! Evaluate a captured placement against current support meshes.
use crate::{Attachment, Connections, End, Kind, Rows, meet::Meet};
use glam::Vec3;
use kata_kernel::field::{displace_mesh, morph_target, referenced};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

type Coverage<'a> = (&'a [[f32; 3]], &'a std::collections::BTreeSet<u64>);

#[derive(Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Soft,
    Rigid,
    Translate,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default)]
    mode: Mode,
    primary: Option<String>,
    #[serde(default)]
    meets: Vec<Meet>,
    #[serde(default)]
    fixed: Vec<u64>,
}

impl Policy {
    pub fn bind<'a>(
        &self,
        mesh: &Mesh,
        rows: &Rows,
        targets: Vec<Value>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        cover: bool,
    ) -> Result<Vec<Attachment>, String> {
        let links = Connections::capture(mesh, rows, targets, resolve)?;
        if !self.fixed.is_empty() {
            if self.mode != Mode::Soft {
                return Err("fixed points require soft mode".into());
            }
            crate::labels(&self.fixed, mesh, rows)?;
            let active = links.active_ids();
            if let Some(id) = self.fixed.iter().find(|id| active.contains(id)) {
                return Err(format!("fixed point ID {id} has an active connection"));
            }
        }
        if cover {
            links.name_free("cover", true)?;
        }
        if let Some(id) = &self.primary
            && !(cover && id == "cover")
            && !links.groups.iter().any(|g| g.id == *id)
        {
            return Err(format!("no connection named {id}"));
        }
        if self.mode == Mode::Soft && self.primary.is_some() {
            return Err("primary requires rigid or translate mode".into());
        }
        if !self.meets.is_empty() {
            let used = referenced(mesh);
            let mut names = std::collections::BTreeSet::new();
            for meet in &self.meets {
                meet.validate()?;
                links.name_free(&meet.id, true)?;
                if !meet.id.is_empty() && !names.insert(&meet.id) {
                    return Err(format!("duplicate meet {}", meet.id));
                }
                for line in [&meet.a, &meet.b] {
                    crate::selected_rows(&used, rows, line)?;
                }
            }
        }
        Ok(links.into_attachments())
    }

    pub fn follow<'a>(
        &self,
        attachments: Vec<Attachment>,
        mesh: &Mesh,
        rows: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String> + Copy,
        cover: Option<Coverage<'_>>,
    ) -> Result<(Mesh, Value), String> {
        let links = Connections::from_attachments(attachments);
        let mut report = json!({});
        let mut active = links.active_ids();
        let keys = mesh.point_keys();
        let mut out = if self.mode == Mode::Soft {
            let mut out = if active.is_empty() {
                mesh.clone()
            } else {
                let (mut moved, notes) = links.follow_fixed(mesh, rows, &self.fixed, resolve, links.contour())?;
                report["attachment"] = notes;
                report["morphs"] = json!(links.inherit_from(mesh, rows, &self.fixed, resolve, &mut moved, None)?);
                moved
            };
            active.extend(&self.fixed);
            if let Some((target, sites)) = cover
                && let Some(moved) = displace_mesh(&out, &|i, p| {
                    if sites.contains(&keys[i]) && !active.contains(&keys[i]) {
                        Vec3::from(target[i]) - p
                    } else {
                        Vec3::ZERO
                    }
                })
            {
                out = moved;
            }
            out
        } else {
            let mut ends = links.rigid_ends(mesh, rows, resolve)?;
            if let Some((target, sites)) = cover {
                let mut end = End {
                    name: "cover".into(),
                    support: String::new(),
                    kind: Kind::Stick,
                    ids: vec![],
                    pairs: vec![],
                };
                for (i, &id) in keys.iter().enumerate() {
                    if !active.contains(&id) && sites.contains(&id) {
                        end.ids.push(id);
                        end.pairs.push((
                            Vec3::from(mesh.positions[i]).as_dvec3(),
                            Vec3::from(target[i]).as_dvec3(),
                        ));
                    }
                }
                if !end.ids.is_empty() {
                    ends.push(end);
                }
            }
            let chosen: Vec<_> = ends
                .iter()
                .filter(|e| self.primary.as_ref().is_none_or(|id| id == &e.name))
                .collect();
            if chosen.is_empty() && self.primary.is_some() {
                return Err("no matching connection for rigid fit".into());
            }
            let fit = links.fit_rigid(&chosen, self.mode == Mode::Translate, resolve)?;
            report["fit"] = json!({"rounds":fit.rounds,"settled":fit.settled,"stop":fit.stop.name()});
            let mut fitted =
                displace_mesh(mesh, &|_, p| fit.delta(p.as_dvec3()).as_vec3()).unwrap_or_else(|| mesh.clone());
            if links.groups.iter().any(|g| g.morphs.is_some()) {
                let (rest, _) = links.follow_fixed(mesh, rows, &self.fixed, resolve, links.contour())?;
                report["morphs"] =
                    json!(links.inherit_from(mesh, rows, &self.fixed, resolve, &mut fitted, Some(&rest))?);
            }
            fitted
        };
        let mut notes = vec![];
        for meet in &self.meets {
            notes.push(close(&mut out, rows, meet)?);
        }
        report["meets"] = Value::Array(notes);
        Ok((out, report))
    }
}

fn close(mesh: &mut Mesh, rows: &Rows, meet: &Meet) -> Result<Value, String> {
    let mut closed: Vec<_> = mesh.positions.iter().copied().map(Vec3::from).collect();
    let index = meet
        .morph
        .as_ref()
        .map(|name| {
            mesh.morphs
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| format!("missing morph {name}"))
        })
        .transpose()?;
    if let Some(k) = index {
        for (p, &delta) in closed.iter_mut().zip(mesh.morphs[k].1.positions.iter()) {
            *p += Vec3::from(delta);
        }
    }
    let solved = meet
        .solve(mesh, rows, &closed)
        .map_err(|lost| format!("{}: {} {:?}", meet.id, lost.reason, lost.missing))?;
    if let Some(k) = index {
        let deltas = mesh.morphs[k]
            .1
            .positions
            .iter()
            .zip(&solved.shifts)
            .map(|(&d, s)| (Vec3::from(d) + *s).to_array())
            .collect();
        mesh.morphs[k].1 = morph_target(mesh, deltas);
    } else if let Some(moved) = displace_mesh(mesh, &|i, _| solved.shifts[i]) {
        *mesh = moved;
    }
    Ok(solved.notes)
}
