//! Evaluate a captured placement against current support meshes.
use crate::{
    Attachment, Channel, Connections, End, Kind, Places, Rigid, Rows, Target, count_split_faces, grouped_shells,
    labels, meet::Meet,
};
use glam::{DMat3, Vec3};
use kata_kernel::field::{Centres, displace_mesh, morph_target, referenced};
use kata_model::{Column, Mesh, Morph, Values, VectorTransform, standard::core_standard};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};

type Coverage<'a> = (&'a [[f32; 3]], &'a BTreeSet<u64>);
type ShellEndBuckets = HashMap<usize, (Vec<u64>, Vec<(glam::DVec3, glam::DVec3)>)>;

#[derive(Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Soft,
    Rigid,
    RigidPerShell,
    Translate,
}

#[derive(Default, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ScaleMode {
    #[default]
    None,
    Uniform,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_default_scale_mode(mode: &ScaleMode) -> bool {
    matches!(mode, ScaleMode::None)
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group_attr: Option<String>,
    #[serde(default, skip_serializing_if = "is_default_scale_mode")]
    scale_mode: ScaleMode,
}

impl Policy {
    pub fn bind<'a>(
        &self,
        mesh: &Mesh,
        rows: &Rows,
        targets: Vec<Target>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        cover: bool,
    ) -> Result<Vec<Attachment>, String> {
        let links = Connections::capture(mesh, rows, targets, resolve)?;
        if !self.fixed.is_empty() {
            if self.mode != Mode::Soft {
                return Err("fixed points require soft mode".into());
            }
            labels(&self.fixed, mesh, rows)?;
            let active = links.active_ids();
            if let Some(id) = self.fixed.iter().find(|id| active.contains(id)) {
                return Err(format!("fixed point ID {id} has an active connection"));
            }
        }
        if self.group_attr.is_some() {
            if self.mode != Mode::RigidPerShell {
                return Err("group_attr requires rigid_per_shell mode".into());
            }
            let (twins, _) = labels(&[], mesh, rows)?;
            grouped_shells(mesh, &twins, self.group_attr.as_deref())?;
        }
        if self.scale_mode != ScaleMode::None && !matches!(self.mode, Mode::Rigid | Mode::RigidPerShell) {
            return Err("scale_mode requires rigid or rigid_per_shell mode".into());
        }
        if cover {
            links.name_free("cover")?;
        }
        if let Some(id) = &self.primary
            && !(cover && id == "cover")
            && !links.groups.iter().any(|g| g.id == *id)
        {
            return Err(format!("no connection named {id}"));
        }
        if self.mode == Mode::Soft && self.primary.is_some() {
            return Err("primary requires rigid, rigid_per_shell, or translate mode".into());
        }
        if !self.meets.is_empty() {
            let used = referenced(mesh);
            let mut names = BTreeSet::new();
            for meet in &self.meets {
                meet.validate()?;
                links.name_free(&meet.id)?;
                if !meet.id.is_empty() && !names.insert(&meet.id) {
                    return Err(format!("duplicate meet {}", meet.id));
                }
                for line in [&meet.a, &meet.b] {
                    crate::selected_rows(&used, rows, line)?;
                }
            }
        }
        Ok(links.groups)
    }

    pub fn follow<'a>(
        &self,
        mut attachments: Vec<Attachment>,
        mesh: &Mesh,
        rows: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String> + Copy,
        cover: Option<Coverage<'_>>,
    ) -> Result<(Mesh, Value), String> {
        let mut warnings = Vec::new();
        for group in &mut attachments {
            let support = resolve(&group.support)?;
            let cut = group.find(support, &Places::new(support))?;
            if cut > 0 {
                warnings.push(crate::cut_since(&group.id, &group.support, cut, group.points.len()));
            }
        }
        let links = Connections { groups: attachments };
        let mut report = json!({});
        let mut active = links.active_ids();
        let keys = mesh.point_keys();
        let mut out = if self.mode == Mode::Soft {
            let mut out = if active.is_empty() {
                mesh.clone()
            } else {
                let (mut moved, mut notes) = links.follow_in(mesh, rows, &self.fixed, resolve, Channel::Rest)?;
                if let Some(Value::Array(told)) = notes.as_object_mut().and_then(|notes| notes.remove("warnings")) {
                    warnings.extend(told.iter().filter_map(Value::as_str).map(str::to_owned));
                }
                report["attachment"] = notes;
                report["morphs"] = json!(links.inherit_from(mesh, rows, &self.fixed, resolve, &mut moved, None)?);
                moved
            };
            active.extend(&self.fixed);
            let stiffness = mesh.stiffness();
            if let Some((target, sites)) = cover
                && let Some(moved) = displace_mesh(&out, Centres::Stay, &|i, p| {
                    if sites.contains(&keys[i]) && !active.contains(&keys[i]) {
                        (Vec3::from(target[i]) - p) * stiffness.as_deref().map_or(1., |s| 1. - s[i])
                    } else {
                        Vec3::ZERO
                    }
                })
            {
                out = moved;
            }
            out
        } else if self.mode == Mode::RigidPerShell {
            self.follow_rigid_per_shell(
                &links,
                mesh,
                rows,
                &keys,
                &active,
                resolve,
                cover,
                &mut report,
                &mut warnings,
            )?
        } else {
            let (mut ends, frames) = links.rigid_ends_in(
                mesh,
                rows,
                resolve,
                Channel::Rest,
                self.scale_mode == ScaleMode::Uniform,
            )?;
            push_cover_end(&mut ends, mesh, &keys, &active, cover);
            let chosen: Vec<_> = ends
                .iter()
                .filter(|e| self.primary.as_ref().is_none_or(|id| id == &e.name))
                .collect();
            if chosen.is_empty() && self.primary.is_some() {
                return Err("no matching connection for rigid fit".into());
            }
            let fit = if self.mode == Mode::Rigid && self.scale_mode == ScaleMode::Uniform {
                links.fit_rigid_shell(&chosen, &frames, true, resolve)?
            } else {
                links.fit_rigid(&chosen, self.mode == Mode::Translate, resolve)?
            };
            report["fit"] = json!({
                "rounds": fit.rounds,
                "settled": fit.settled,
                "stop": fit.stop.name(),
                "scale_mode": self.scale_mode,
            });
            let mut fitted = apply_rigid_transform(mesh, |_| Some(&fit));
            if links.groups.iter().any(|g| g.morphs.is_some()) {
                let (rest, _) = links.follow_in(mesh, rows, &self.fixed, resolve, Channel::Rest)?;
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
        if !warnings.is_empty() {
            report["warnings"] = json!(warnings);
        }
        Ok((out, report))
    }

    #[allow(clippy::too_many_arguments)]
    fn follow_rigid_per_shell<'a>(
        &self,
        links: &Connections,
        mesh: &Mesh,
        rows: &Rows,
        keys: &[u64],
        active: &BTreeSet<u64>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String> + Copy,
        cover: Option<Coverage<'_>>,
        report: &mut Value,
        warnings: &mut Vec<String>,
    ) -> Result<Mesh, String> {
        let (twins, _) = labels(&[], mesh, rows)?;
        let shells = grouped_shells(mesh, &twins, self.group_attr.as_deref())?;
        let mut shell_of = vec![None; twins.len()];
        for (shell_idx, members) in shells.iter().enumerate() {
            for &row in members {
                shell_of[row] = Some(shell_idx);
            }
        }
        if let Some(attr_name) = &self.group_attr {
            let split_faces = count_split_faces(mesh, &twins, &shell_of);
            if split_faces > 0 {
                warnings.push(format!(
                    "{split_faces} face(s) span multiple {attr_name:?} rigid groups and will stretch between independent rigid frames"
                ));
            }
        }
        let (fits, unbound) = self.solve_shell_fits(
            links,
            mesh,
            rows,
            keys,
            active,
            &twins,
            &shells,
            &shell_of,
            resolve,
            cover,
            Channel::Rest,
        )?;
        let fitted_count = fits.iter().filter(|f| f.is_some()).count();
        let max_rounds = fits
            .iter()
            .filter_map(Option::as_ref)
            .map(|f| f.rounds)
            .max()
            .unwrap_or(0);
        let all_settled = fits.iter().filter_map(Option::as_ref).all(|f| f.settled);
        report["shells"] = json!(shells.len());
        report["fitted_shells"] = json!(fitted_count);
        report["unbound_component_ids"] = json!(unbound);
        report["fit"] = json!({
            "shells": shells.len(),
            "fitted": fitted_count,
            "rounds": max_rounds,
            "settled": all_settled,
            "scale_mode": self.scale_mode,
        });
        let mut fitted = apply_shell_fits(mesh, &twins, &shell_of, &fits);
        if links.groups.iter().any(|g| g.morphs.is_some()) {
            let names = links.inherited_names(resolve)?;
            for name in &names {
                let (morph_fits, _) = self.solve_shell_fits(
                    links,
                    mesh,
                    rows,
                    keys,
                    active,
                    &twins,
                    &shells,
                    &shell_of,
                    resolve,
                    cover,
                    Channel::Morph(name),
                )?;
                let moved = apply_shell_fits(mesh, &twins, &shell_of, &morph_fits);
                let kept = fitted.morphs.iter().position(|(n, _)| n == name);
                let deltas = (0..fitted.positions.len())
                    .map(|i| {
                        let carried = kept.map_or(Vec3::ZERO, |k| fitted.morphs[k].1.positions[i].into());
                        (carried + Vec3::from(moved.positions[i]) - Vec3::from(fitted.positions[i])).to_array()
                    })
                    .collect();
                let morph = morph_target(&fitted, deltas);
                match kept {
                    Some(k) => fitted.morphs[k].1 = morph,
                    None => fitted.morphs.push((name.clone(), morph)),
                }
            }
            report["morphs"] = json!(names);
        }
        Ok(fitted)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_shell_fits<'a>(
        &self,
        links: &Connections,
        mesh: &Mesh,
        rows: &Rows,
        keys: &[u64],
        active: &BTreeSet<u64>,
        twins: &[u32],
        shells: &[Vec<usize>],
        shell_of: &[Option<usize>],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        cover: Option<Coverage<'_>>,
        channel: Channel<'_>,
    ) -> Result<(Vec<Option<Rigid>>, Vec<u64>), String> {
        let uniform_scale = self.scale_mode == ScaleMode::Uniform;
        let (mut ends, frames) = links.rigid_ends_in(mesh, rows, &resolve, channel, uniform_scale)?;
        push_cover_end(&mut ends, mesh, keys, active, cover);
        let chosen: Vec<_> = ends
            .iter()
            .filter(|e| self.primary.as_ref().is_none_or(|id| id == &e.name))
            .collect();
        if chosen.is_empty() && self.primary.is_some() {
            return Err("no matching connection for rigid fit".into());
        }

        let mut per_shell_ends: Vec<Vec<End>> = (0..shells.len()).map(|_| Vec::new()).collect();
        for end in &chosen {
            let mut grouped: ShellEndBuckets = HashMap::new();
            for (&id, &pair) in end.ids.iter().zip(&end.pairs) {
                let Some(row) = rows.get(&id).and_then(|v| v.first().copied()) else {
                    continue;
                };
                if let Some(shell_idx) = shell_of[twins[row] as usize] {
                    let entry = grouped.entry(shell_idx).or_default();
                    entry.0.push(id);
                    entry.1.push(pair);
                }
            }
            for (shell_idx, (ids, pairs)) in grouped {
                per_shell_ends[shell_idx].push(End {
                    name: end.name.clone(),
                    kind: end.kind,
                    support: end.support.clone(),
                    ids,
                    pairs,
                });
            }
        }

        let mut fits = Vec::with_capacity(shells.len());
        let mut unbound = Vec::new();
        for (shell_idx, members) in shells.iter().enumerate() {
            let shell_ends = &per_shell_ends[shell_idx];
            if shell_ends.is_empty() {
                if let Some(&first_row) = members.first() {
                    unbound.push(keys[first_row]);
                }
                fits.push(None);
                continue;
            }
            let refs: Vec<&End> = shell_ends.iter().collect();
            let fit = links.fit_rigid_shell(&refs, &frames, uniform_scale, &resolve)?;
            fits.push(Some(fit));
        }
        Ok((fits, unbound))
    }
}

fn push_cover_end(ends: &mut Vec<End>, mesh: &Mesh, keys: &[u64], active: &BTreeSet<u64>, cover: Option<Coverage<'_>>) {
    let Some((target, sites)) = cover else {
        return;
    };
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

fn rotate_unit_dir(rot: DMat3, dir: [f32; 3]) -> [f32; 3] {
    if rot == DMat3::IDENTITY {
        return dir;
    }
    let v = Vec3::from(dir).as_dvec3();
    if v.length_squared() == 0.0 {
        return dir;
    }
    (rot * v).normalize_or_zero().as_vec3().to_array()
}

fn apply_rigid_transform<'a>(mesh: &Mesh, fit_for: impl Fn(usize) -> Option<&'a Rigid>) -> Mesh {
    let used = referenced(mesh);
    let positions: Column<[f32; 3]> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(v, &p)| {
            if !used[v] {
                return p;
            }
            let Some(fit) = fit_for(v) else {
                return p;
            };
            let delta = fit.delta(Vec3::from(p).as_dvec3()).as_vec3();
            if delta == Vec3::ZERO {
                p
            } else {
                (Vec3::from(p) + delta).to_array()
            }
        })
        .collect();

    let normals = mesh.normals.as_ref().map(|old| {
        old.iter()
            .enumerate()
            .map(|(v, &n_row)| {
                if !used[v] {
                    return n_row;
                }
                fit_for(v).map_or(n_row, |fit| rotate_unit_dir(fit.rotation, n_row))
            })
            .collect()
    });

    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let deltas: Column<[f32; 3]> = morph
                .positions
                .iter()
                .enumerate()
                .map(|(v, &row)| {
                    if !used[v] {
                        return row;
                    }
                    let Some(fit) = fit_for(v) else {
                        return row;
                    };
                    let d = Vec3::from(row).as_dvec3();
                    if d == glam::DVec3::ZERO {
                        return row;
                    }
                    (fit.rotation * (d * fit.scale)).as_vec3().to_array()
                })
                .collect();
            let target_normals = morph.normals.as_ref().map(|old| {
                old.iter()
                    .enumerate()
                    .map(|(v, &row)| {
                        if !used[v] {
                            return row;
                        }
                        let Some(fit) = fit_for(v) else {
                            return row;
                        };
                        (fit.rotation * Vec3::from(row).as_dvec3()).as_vec3().to_array()
                    })
                    .collect()
            });
            (
                name.clone(),
                Morph {
                    positions: deltas,
                    normals: target_normals,
                },
            )
        })
        .collect();

    let mut out = Mesh {
        positions,
        normals,
        morphs,
        ..mesh.clone()
    };
    transport_rigid_vector_attributes(&mut out, &used, &fit_for);
    out
}

fn transport_rigid_vector_attributes<'a>(
    mesh: &mut Mesh,
    used: &[bool],
    fit_for: &impl Fn(usize) -> Option<&'a Rigid>,
) {
    let n = mesh.positions.len();
    let std = core_standard();
    for (name, attr) in &mut mesh.attributes {
        let Some(transform) = std.vector_transform(attr.level, name) else {
            continue;
        };
        let Values::F32(vals) = &mut attr.values else {
            continue;
        };
        match transform {
            VectorTransform::Normal | VectorTransform::Tangent if attr.width == 3 && vals.len() == n * 3 => {
                let mut next = vals.to_vec();
                for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    if used[v]
                        && let Some(fit) = fit_for(v)
                    {
                        *chunk = rotate_unit_dir(fit.rotation, *chunk);
                    }
                }
                *vals = next.into();
            }
            VectorTransform::Tangent if attr.width == 4 && vals.len() == n * 4 => {
                let mut next = vals.to_vec();
                for (v, chunk) in next.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    if used[v]
                        && let Some(fit) = fit_for(v)
                    {
                        let [x, y, z] = rotate_unit_dir(fit.rotation, [chunk[0], chunk[1], chunk[2]]);
                        chunk[0] = x;
                        chunk[1] = y;
                        chunk[2] = z;
                    }
                }
                *vals = next.into();
            }
            VectorTransform::Offset if attr.width == 3 && vals.len() == n * 3 => {
                let mut next = vals.to_vec();
                for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    if used[v]
                        && let Some(fit) = fit_for(v)
                    {
                        let offset = Vec3::from(*chunk).as_dvec3();
                        *chunk = (fit.rotation * (offset * fit.scale)).as_vec3().to_array();
                    }
                }
                *vals = next.into();
            }
            _ => {}
        }
    }
}

fn apply_shell_fits(mesh: &Mesh, twins: &[u32], shell_of: &[Option<usize>], fits: &[Option<Rigid>]) -> Mesh {
    apply_rigid_transform(mesh, |v| shell_of[twins[v] as usize].and_then(|s| fits[s].as_ref()))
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
    } else if let Some(moved) = displace_mesh(mesh, Centres::Stay, &|i, _| solved.shifts[i]) {
        *mesh = moved;
    }
    Ok(solved.notes)
}
