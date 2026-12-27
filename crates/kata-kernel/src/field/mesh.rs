//! Pure single-mesh deformation kernels without `PartTree` or recipe state.
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3, Mat3, Vec3};
use kata_model::{Column, Level, Mesh, Morph, Values, area_sums_f64};
use serde::{Deserialize, Serialize};

use super::carry::{displace_mesh, referenced, transport};
use super::similarity::{Similarity, polar_rotation};
use super::{Axes, FieldError, Local, Project, Term, Tools, geodesic};
use crate::fold::{MeshFolds, Policy, Reference};
use crate::surface::{self, shifted};

pub const DEFAULT_GAP: f32 = 0.0005;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshTerm {
    #[serde(default)]
    pub group: usize,
    pub origin: [f32; 3],
    pub axes: [[f32; 3]; 3],
    pub space: [[f32; 3]; 3],
    pub reach: [f32; 3],
    pub falloff: [f32; 2],
    pub pivot: [f32; 3],
    pub shift: [f32; 3],
    pub scale: [f32; 3],
    pub turn: [[f32; 3]; 3],
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub geodesic: bool,
    #[serde(default)]
    pub seeds: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    #[default]
    Surface,
    Vertex,
    None,
}

#[derive(Clone, Debug, Serialize)]
pub struct Unclosed {
    pub morph: String,
    pub opened: usize,
    pub contacts: usize,
    pub opening: f32,
}

#[derive(Debug, Default, Serialize)]
pub struct MeshReport {
    pub unreachable: Vec<f64>,
    pub folds: MeshFolds,
    pub unclosed: Vec<Unclosed>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

struct ExpandedTerm {
    term: Term,
    geodesic: bool,
    seeds: Option<Vec<u32>>,
}

fn expand_terms(raw: &[MeshTerm]) -> Result<Vec<ExpandedTerm>, FieldError> {
    let mut expanded = Vec::with_capacity(raw.len());
    for (index, spec) in raw.iter().enumerate() {
        let term = Term {
            group: spec.group,
            axes: Axes(spec.axes.map(Vec3::from)),
            space: Axes(spec.space.map(Vec3::from)),
            origin: Vec3::from(spec.origin),
            reach: Vec3::from(spec.reach),
            falloff: spec.falloff,
            pivot: Vec3::from(spec.pivot),
            shift: Vec3::from(spec.shift),
            scale: Vec3::from(spec.scale),
            turn: Mat3::from_cols_array_2d(&spec.turn),
        };
        term.validate()
            .map_err(|error| FieldError(format!("term {index}: {error}")))?;
        if spec.mirror {
            expanded.push(ExpandedTerm {
                term: term.mirrored(),
                geodesic: spec.geodesic,
                seeds: spec.seeds.clone(),
            });
        }
        expanded.push(ExpandedTerm {
            term,
            geodesic: spec.geodesic,
            seeds: spec.seeds.clone(),
        });
    }
    expanded.sort_by_key(|entry| entry.term.group);
    Ok(expanded)
}

fn build_local<'a>(
    mesh: &'a Mesh,
    expanded: &'a [ExpandedTerm],
    tools: Tools,
) -> Result<(Local<'a>, Vec<f64>), FieldError> {
    let mut terms = Vec::with_capacity(expanded.len());
    let mut surface = None;
    let mut twins = None;
    let mut unreachable = Vec::new();
    for entry in expanded {
        let distances = if entry.geodesic && !mesh.indices.is_empty() {
            if let Some(seeds) = &entry.seeds
                && let Some(&bad) = seeds.iter().find(|&&f| f as usize >= mesh.indices.len())
            {
                return Err(FieldError(format!(
                    "seed face {bad} is out of range for mesh with {} triangles",
                    mesh.indices.len()
                )));
            }
            if surface.is_none() {
                surface = Some((mesh, (tools.project)(mesh).map_err(FieldError)?));
            }
            let twins = twins.get_or_insert_with(|| (tools.remap)(&mesh.positions));
            let distances = geodesic::detours(mesh, twins, entry.term.origin, entry.seeds.as_deref());
            let count = referenced(mesh).into_iter().filter(|v| *v).count();
            let reached = distances.iter().flatten().count();
            #[allow(clippy::cast_precision_loss)]
            let fraction = if count == 0 {
                0.0
            } else {
                (count - reached) as f64 / count as f64
            };
            unreachable.push(fraction);
            Some(distances)
        } else {
            None
        };
        terms.push((&entry.term, distances));
    }
    Ok((Local { terms, surface }, unreachable))
}

fn rigid_vertices(mesh: &Mesh, faces: &[u32]) -> Result<Option<BTreeSet<u32>>, FieldError> {
    if faces.is_empty() {
        return Ok(None);
    }
    let mut verts = BTreeSet::new();
    for &face in faces {
        let corners = mesh.indices.get(face as usize).ok_or_else(|| {
            FieldError(format!(
                "rigid face {face} is out of range for mesh with {} triangles",
                mesh.indices.len()
            ))
        })?;
        verts.extend(corners);
    }
    Ok(Some(verts))
}

fn fit_rigid(mesh: &Mesh, local: &Local<'_>, subset: Option<&BTreeSet<u32>>) -> Result<Similarity, FieldError> {
    let mut samples = Vec::new();
    let mut seen = BTreeSet::new();
    for &v in mesh.indices.as_flattened() {
        if subset.is_some_and(|verts| !verts.contains(&v)) {
            continue;
        }
        let row = mesh.positions[v as usize];
        if seen.insert(row.map(f32::to_bits)) {
            let p = Vec3::from(row);
            samples.push((p, local.displace(Some(v as usize), p)));
        }
    }
    Similarity::fit(&samples)
}

pub fn carry_rest_with(mesh: &mut Mesh, used: &[bool], shift: &dyn Fn(usize, Vec3) -> Vec3) {
    let Some(attr) = mesh.column_mut(Level::Point, "rest") else {
        return;
    };
    if attr.width != 3 {
        return;
    }
    if let Values::F32(values) = &mut attr.values {
        let mut next: Vec<f32> = values.to_vec();
        let mut changed = false;
        for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if !used[v] {
                continue;
            }
            let p = Vec3::from(*chunk);
            let d = shift(v, p);
            if d != Vec3::ZERO {
                *chunk = (p + d).to_array();
                changed = true;
            }
        }
        if changed {
            *values = next.into();
        }
    }
}

fn unclosed_mesh(before: &Mesh, after: &Mesh, gap: f32, remap: fn(&[[f32; 3]]) -> Vec<u32>) -> Vec<Unclosed> {
    if after.positions == before.positions && after.morphs == before.morphs {
        return Vec::new();
    }
    let twins = remap(&before.positions);
    let mut found = Vec::new();
    for (index, (name, _)) in after.morphs.iter().enumerate() {
        let contacts = surface::contacts(before, index, gap, &twins);
        let openings: Vec<f32> = contacts
            .iter()
            .map(|contact| {
                (
                    surface::gap(before, index, contact),
                    surface::gap(after, index, contact),
                )
            })
            .filter(|&(was, now)| now - was > gap)
            .map(|(_, now)| now)
            .collect();
        if !openings.is_empty() {
            found.push(Unclosed {
                morph: name.clone(),
                opened: openings.len(),
                contacts: contacts.len(),
                opening: openings.iter().copied().fold(0.0, f32::max),
            });
        }
    }
    found
}

fn build_report(
    before: &Mesh,
    after: &Mesh,
    reference: Reference<'_>,
    folds_policy: Policy,
    gap: f32,
    unreachable: Vec<f64>,
    remap: fn(&[[f32; 3]]) -> Vec<u32>,
) -> Result<MeshReport, FieldError> {
    if !gap.is_finite() || gap < 0.0 {
        return Err(FieldError("gap must be finite and non-negative".into()));
    }
    let folds = MeshFolds::find(before, after, folds_policy, reference)?;
    let unclosed = unclosed_mesh(before, after, gap, remap);
    let mut warnings = Vec::new();
    if folds.inverted > 0 || folds.collapsed > 0 {
        let ambiguous = folds
            .kinds
            .values()
            .flatten()
            .filter(|&&kind| kind == "ambiguous")
            .count();
        let note = if ambiguous > 0 {
            format!(" and {ambiguous} with ambiguous winding")
        } else {
            String::new()
        };
        warnings.push(format!(
            "deform folded {} inverted and {} collapsed triangles{note} (see folds.faces)",
            folds.inverted - ambiguous,
            folds.collapsed
        ));
    }
    for open in &unclosed {
        warnings.push(format!(
            "{} opened {} of {} contacts, up to {} m",
            open.morph, open.opened, open.contacts, open.opening
        ));
    }
    Ok(MeshReport {
        unreachable,
        folds,
        unclosed,
        warnings,
    })
}

fn apply_shift(mesh: &Mesh, used: &[bool], shift: &dyn Fn(usize, Vec3) -> Vec3) -> Mesh {
    let mut out = displace_mesh(mesh, shift).unwrap_or_else(|| mesh.clone());
    carry_rest_with(&mut out, used, shift);
    if out.positions == mesh.positions
        && out.morphs == mesh.morphs
        && out.column(Level::Point, "rest") == mesh.column(Level::Point, "rest")
    {
        return mesh.clone();
    }
    out
}

/// Apply resolved field terms to a single mesh, updating normals, morphs and any `rest` attribute.
///
/// `rigid_faces`: `None` for non-rigid; `Some(&[])` for a whole-mesh rigid similarity fit;
/// `Some(faces)` to fit only those triangles rigidly.
pub fn apply_mesh(
    mesh: &Mesh,
    terms: &[MeshTerm],
    rigid_faces: Option<&[u32]>,
    folds_policy: Policy,
    gap: f32,
    tools: Tools,
) -> Result<(Mesh, MeshReport), FieldError> {
    let expanded = expand_terms(terms)?;
    if expanded.is_empty() {
        let report = build_report(
            mesh,
            mesh,
            Reference::Rigid(DMat3::IDENTITY),
            folds_policy,
            gap,
            Vec::new(),
            tools.remap,
        )?;
        return Ok((mesh.clone(), report));
    }
    let (local, unreachable) = build_local(mesh, &expanded, tools)?;
    let used = referenced(mesh);
    let (edited, rigid_matrix) = match rigid_faces {
        None => (
            apply_shift(mesh, &used, &|v, p| local.displace(Some(v), p)),
            DMat3::IDENTITY,
        ),
        Some(faces) => {
            let subset = rigid_vertices(mesh, faces)?;
            let motion = fit_rigid(mesh, &local, subset.as_ref())?;
            subset.map_or_else(
                || (apply_shift(mesh, &used, &|_, p| motion.shift(p)), motion.matrix()),
                |verts| {
                    let shift = |v: usize, p: Vec3| {
                        let row = u32::try_from(v).expect("vertex index");
                        if verts.contains(&row) {
                            motion.shift(p)
                        } else {
                            local.displace(Some(v), p)
                        }
                    };
                    (apply_shift(mesh, &used, &shift), DMat3::IDENTITY)
                },
            )
        }
    };
    let report = build_report(
        mesh,
        &edited,
        Reference::Rigid(rigid_matrix),
        folds_policy,
        gap,
        unreachable,
        tools.remap,
    )?;
    Ok((edited, report))
}

fn positions_only(mesh: &Mesh, used: &[bool], shifts: &[Vec3]) -> Mesh {
    let positions: Column<[f32; 3]> = mesh
        .positions
        .iter()
        .zip(shifts)
        .enumerate()
        .map(|(v, (&p, &d))| {
            if !used[v] || d == Vec3::ZERO {
                p
            } else {
                (Vec3::from(p) + d).to_array()
            }
        })
        .collect();
    if positions == mesh.positions {
        mesh.clone()
    } else {
        let mut out = Mesh {
            positions,
            ..mesh.clone()
        };
        carry_rest_with(&mut out, used, &|v, _| shifts[v]);
        out
    }
}

/// Carry positions, authored directions and morph offsets by a field of local rigid frames.
pub fn displace_mesh_frames(
    mesh: &Mesh,
    displacements: &[[f32; 3]],
    frames: &[DMat3],
    transport: Transport,
    folds_policy: Policy,
    gap: f32,
    tools: Tools,
) -> Result<(Mesh, MeshReport), FieldError> {
    if frames.len() != mesh.positions.len()
        || displacements.len() != frames.len()
        || frames.iter().any(|f| !f.is_finite())
        || displacements.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(FieldError(
            "expected a finite rotation and displacement per vertex".into(),
        ));
    }
    let shift = |i: usize, point: Vec3| {
        let delta = point - Vec3::from(mesh.positions[i]);
        Vec3::from(displacements[i]) + (frames[i] * delta.as_dvec3()).as_vec3() - delta
    };
    let used = referenced(mesh);
    let out = if transport == Transport::None {
        let shifts: Vec<_> = displacements.iter().copied().map(Vec3::from).collect();
        positions_only(mesh, &used, &shifts)
    } else {
        let mut out =
            super::displace_mesh_with_jacobian(mesh, &shift, &|i, _| frames[i]).unwrap_or_else(|| mesh.clone());
        carry_rest_with(&mut out, &used, &shift);
        out
    };
    let reference = Reference::Surface(frames);
    let report = build_report(mesh, &out, reference, folds_policy, gap, Vec::new(), tools.remap)?;
    Ok((out, report))
}

/// Apply per-vertex displacements to a single mesh with surface or vertex morph transport.
pub fn displace_mesh_arrays(
    mesh: &Mesh,
    displacements: &[[f32; 3]],
    transport_policy: Transport,
    folds_policy: Policy,
    gap: f32,
    tools: Tools,
) -> Result<(Mesh, MeshReport), FieldError> {
    if displacements.len() != mesh.positions.len() {
        return Err(FieldError(format!(
            "displacements has {} rows; mesh has {} vertices",
            displacements.len(),
            mesh.positions.len()
        )));
    }
    let shifts: Vec<Vec3> = displacements.iter().copied().map(Vec3::from).collect();
    if shifts.iter().any(|d| !d.is_finite()) {
        return Err(FieldError("non-finite displacement".into()));
    }
    let used = referenced(mesh);
    let edited = match transport_policy {
        Transport::None => positions_only(mesh, &used, &shifts),
        Transport::Vertex => apply_shift(mesh, &used, &|v, _| shifts[v]),
        Transport::Surface => {
            let projector: OnceCell<Result<Project, String>> = OnceCell::new();
            let shift = |vertex: usize, p: Vec3| {
                if p == Vec3::from(mesh.positions[vertex]) || mesh.indices.is_empty() {
                    return shifts[vertex];
                }
                let Ok(project) = projector.get_or_init(|| (tools.project)(mesh)) else {
                    return shifts[vertex];
                };
                let anchor = project(p);
                mesh.indices[anchor.face as usize]
                    .iter()
                    .zip(anchor.barycentric)
                    .map(|(&corner, weight)| shifts[corner as usize] * weight)
                    .sum()
            };
            let out = apply_shift(mesh, &used, &shift);
            if let Some(Err(error)) = projector.into_inner() {
                return Err(FieldError(error));
            }
            out
        }
    };
    let report = build_report(
        mesh,
        &edited,
        Reference::Rigid(DMat3::IDENTITY),
        folds_policy,
        gap,
        Vec::new(),
        tools.remap,
    )?;
    Ok((edited, report))
}

fn rest_slice(mesh: &Mesh) -> Option<&[[f32; 3]]> {
    let attr = mesh.column(Level::Point, "rest").filter(|attr| attr.width == 3)?;
    Some(attr.as_floats()?.as_chunks::<3>().0)
}

fn rest_by_id(mesh: &Mesh) -> Option<BTreeMap<u64, Vec3>> {
    let slice = rest_slice(mesh)?;
    let ids = mesh.point_keys();
    Some(
        ids.iter()
            .copied()
            .zip(slice)
            .map(|(id, &c)| (id, Vec3::from(c)))
            .collect(),
    )
}

fn local_rotations_for(
    now_ids: &[u64],
    now_positions: &[[f32; 3]],
    now_indices: &[[u32; 3]],
    cur_ids: &[u64],
    cur_positions: &[[f32; 3]],
    cur_indices: &[[u32; 3]],
) -> BTreeMap<u64, DMat3> {
    let now_pos: BTreeMap<u64, DVec3> = now_ids
        .iter()
        .copied()
        .zip(now_positions.iter())
        .map(|(id, &p)| (id, Vec3::from(p).as_dvec3()))
        .collect();
    let cur_pos: BTreeMap<u64, DVec3> = cur_ids
        .iter()
        .copied()
        .zip(cur_positions.iter())
        .map(|(id, &p)| (id, Vec3::from(p).as_dvec3()))
        .collect();

    let mut now_normals: BTreeMap<u64, DVec3> = BTreeMap::new();
    for (&id, sum) in now_ids.iter().zip(area_sums_f64(now_indices, now_positions)) {
        *now_normals.entry(id).or_insert(DVec3::ZERO) += sum;
    }
    let mut cur_normals: BTreeMap<u64, DVec3> = BTreeMap::new();
    for (&id, sum) in cur_ids.iter().zip(area_sums_f64(cur_indices, cur_positions)) {
        *cur_normals.entry(id).or_insert(DVec3::ZERO) += sum;
    }

    let mut cov: BTreeMap<u64, DMat3> = BTreeMap::new();
    let mut edge_scale: BTreeMap<u64, f64> = BTreeMap::new();
    for &face in now_indices {
        let corners = face.map(|v| now_ids[v as usize]);
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (u, v) = (corners[a], corners[b]);
            let (Some(&na), Some(&nb), Some(&ca), Some(&cb)) =
                (now_pos.get(&u), now_pos.get(&v), cur_pos.get(&u), cur_pos.get(&v))
            else {
                continue;
            };
            let e_now = nb - na;
            let e_cur = cb - ca;
            let outer = DMat3::from_cols(e_cur * e_now.x, e_cur * e_now.y, e_cur * e_now.z);
            let scale = e_now.length() * e_cur.length();
            *cov.entry(u).or_insert(DMat3::ZERO) += outer;
            *cov.entry(v).or_insert(DMat3::ZERO) += outer;
            *edge_scale.entry(u).or_insert(0.0) += scale;
            *edge_scale.entry(v).or_insert(0.0) += scale;
        }
    }

    let mut rotations = BTreeMap::new();
    for &id in cur_pos.keys() {
        let mut matrix = cov.get(&id).copied().unwrap_or(DMat3::ZERO);
        if let (Some(n_now), Some(n_cur)) = (
            now_normals.get(&id).and_then(|v| v.try_normalize()),
            cur_normals.get(&id).and_then(|v| v.try_normalize()),
        ) {
            let weight = edge_scale.get(&id).copied().filter(|&s| s > 0.0).unwrap_or(1.0);
            matrix += DMat3::from_cols(n_cur * n_now.x, n_cur * n_now.y, n_cur * n_now.z) * weight;
        }
        let rot = if matrix.as_ref().iter().all(|&x| x == 0.0) {
            DMat3::IDENTITY
        } else {
            polar_rotation(matrix)
        };
        rotations.insert(id, rot);
    }
    rotations
}

#[allow(clippy::too_many_arguments)]
fn residual_morphs(
    current: &Mesh,
    now: &Mesh,
    wanted: &Mesh,
    positions: &Column<[f32; 3]>,
    normals: Option<&Column<[f32; 3]>>,
    rotations: &BTreeMap<u64, DMat3>,
    used: &[bool],
    moved: bool,
) -> Vec<(String, Morph)> {
    let cur_ids = current.point_keys();
    let now_ids = now.point_keys();
    let wanted_ids = wanted.point_keys();
    let now_morphs: BTreeMap<&str, &Morph> = now.morphs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let wanted_morphs: BTreeMap<&str, &Morph> = wanted.morphs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    current
        .morphs
        .iter()
        .map(|(name, morph)| {
            let (Some(nm), Some(wm)) = (now_morphs.get(name.as_str()), wanted_morphs.get(name.as_str())) else {
                return (name.clone(), morph.clone());
            };
            let now_m: BTreeMap<u64, Vec3> = now_ids
                .iter()
                .copied()
                .zip(nm.positions.iter())
                .map(|(id, &d)| (id, Vec3::from(d)))
                .collect();
            let wanted_m: BTreeMap<u64, Vec3> = wanted_ids
                .iter()
                .copied()
                .zip(wm.positions.iter())
                .map(|(id, &d)| (id, Vec3::from(d)))
                .collect();
            let deltas: Column<[f32; 3]> = morph
                .positions
                .iter()
                .enumerate()
                .map(|(v, &row)| {
                    if !used[v] {
                        return row;
                    }
                    let id = cur_ids[v];
                    let (Some(&nd), Some(&wd)) = (now_m.get(&id), wanted_m.get(&id)) else {
                        return row;
                    };
                    let residual = wd - nd;
                    if residual == Vec3::ZERO {
                        return row;
                    }
                    let rot = rotations.get(&id).copied().unwrap_or(DMat3::IDENTITY);
                    (Vec3::from(row) + (rot * residual.as_dvec3()).as_vec3()).to_array()
                })
                .collect();
            let changed = moved || deltas != morph.positions;
            let target_normals = morph.normals.as_ref().map(|old| {
                if !changed {
                    return old.clone();
                }
                let targets = |rest: &Column<[f32; 3]>, delta: &Column<[f32; 3]>| -> Column<[f32; 3]> {
                    shifted(rest, delta).map(|p| p.to_array()).collect()
                };
                transport(
                    &current.indices,
                    &targets(&current.positions, &morph.positions),
                    &targets(positions, &deltas),
                    old,
                    current.normals.as_ref().zip(normals),
                )
            });
            (
                name.clone(),
                Morph {
                    positions: deltas,
                    normals: target_normals,
                },
            )
        })
        .collect()
}

fn residual_rest(out: &mut Mesh, cur_ids: &[u64], now: &Mesh, wanted: &Mesh, used: &[bool]) {
    let (Some(now_rest), Some(wanted_rest)) = (rest_by_id(now), rest_by_id(wanted)) else {
        return;
    };
    let rest_rotations = match (rest_slice(now), rest_slice(out)) {
        (Some(now_slice), Some(cur_slice)) if now_slice != cur_slice => {
            let now_ids = now.point_keys();
            local_rotations_for(&now_ids, now_slice, &now.indices, cur_ids, cur_slice, &out.indices)
        }
        _ => BTreeMap::new(),
    };
    let Some(attr) = out.column_mut(Level::Point, "rest") else {
        return;
    };
    if attr.width != 3 {
        return;
    }
    if let Values::F32(values) = &mut attr.values {
        let mut next: Vec<f32> = values.to_vec();
        for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if !used.get(v).copied().unwrap_or(false) {
                continue;
            }
            let id = cur_ids[v];
            if let (Some(&nr), Some(&wr)) = (now_rest.get(&id), wanted_rest.get(&id)) {
                let residual = wr - nr;
                if residual != Vec3::ZERO {
                    let rot = rest_rotations.get(&id).copied().unwrap_or(DMat3::IDENTITY);
                    *chunk = (Vec3::from(*chunk) + (rot * residual.as_dvec3()).as_vec3()).to_array();
                }
            }
        }
        *values = next.into();
    }
}

/// Apply only what following its supports did not already give a driven mesh.
///
/// Computes `wanted = apply_mesh(before, terms)`, then transports the residual `wanted - now`
/// into `current`'s local vertex frames so later support rotations turn the residual with the mesh.
#[allow(clippy::too_many_arguments)]
pub fn carry_residual(
    current: &Mesh,
    before: &Mesh,
    now: &Mesh,
    terms: &[MeshTerm],
    rigid_faces: Option<&[u32]>,
    folds_policy: Policy,
    gap: f32,
    tools: Tools,
) -> Result<(Mesh, MeshReport), FieldError> {
    if terms.is_empty() {
        let report = build_report(
            current,
            current,
            Reference::Rigid(DMat3::IDENTITY),
            folds_policy,
            gap,
            Vec::new(),
            tools.remap,
        )?;
        return Ok((current.clone(), report));
    }
    let (wanted, wanted_report) = apply_mesh(before, terms, rigid_faces, folds_policy, gap, tools)?;
    let cur_ids = current.point_keys();
    let now_ids = now.point_keys();
    let now_pos: BTreeMap<u64, Vec3> = now_ids
        .iter()
        .copied()
        .zip(now.positions.iter())
        .map(|(id, &p)| (id, Vec3::from(p)))
        .collect();
    let wanted_pos: BTreeMap<u64, Vec3> = wanted
        .point_keys()
        .iter()
        .copied()
        .zip(wanted.positions.iter())
        .map(|(id, &p)| (id, Vec3::from(p)))
        .collect();
    let rotations = if current.positions == now.positions && current.indices == now.indices {
        BTreeMap::new()
    } else {
        local_rotations_for(
            &now_ids,
            &now.positions,
            &now.indices,
            &cur_ids,
            &current.positions,
            &current.indices,
        )
    };
    let used = referenced(current);

    let positions: Column<[f32; 3]> = current
        .positions
        .iter()
        .enumerate()
        .map(|(v, &p)| {
            if !used[v] {
                return p;
            }
            let id = cur_ids[v];
            let (Some(&np), Some(&wp)) = (now_pos.get(&id), wanted_pos.get(&id)) else {
                return p;
            };
            let delta = wp - np;
            if delta == Vec3::ZERO {
                return p;
            }
            let rot = rotations.get(&id).copied().unwrap_or(DMat3::IDENTITY);
            (Vec3::from(p) + (rot * delta.as_dvec3()).as_vec3()).to_array()
        })
        .collect();
    let moved = positions != current.positions;
    let normals = current.normals.as_ref().map(|old| {
        if moved {
            transport(&current.indices, &current.positions, &positions, old, None)
        } else {
            old.clone()
        }
    });
    let morphs = residual_morphs(
        current,
        now,
        &wanted,
        &positions,
        normals.as_ref(),
        &rotations,
        &used,
        moved,
    );
    let mut out = Mesh {
        positions,
        normals,
        morphs,
        ..current.clone()
    };
    residual_rest(&mut out, &cur_ids, now, &wanted, &used);

    let report = build_report(
        current,
        &out,
        Reference::Rigid(DMat3::IDENTITY),
        folds_policy,
        gap,
        wanted_report.unreachable,
        tools.remap,
    )?;
    Ok((out, report))
}

/// Evaluate where free or mesh-bound points move under resolved field terms.
pub fn displace_points_mesh(
    points: &[[f32; 3]],
    terms: &[MeshTerm],
    mesh: Option<&Mesh>,
    rigid_faces: Option<&[u32]>,
    tools: Tools,
) -> Result<Vec<[f32; 3]>, FieldError> {
    if points.iter().any(|p| !Vec3::from(*p).is_finite()) {
        return Err(FieldError("preview points must be finite".into()));
    }
    let expanded = expand_terms(terms)?;
    if expanded.is_empty() {
        return Ok(points.to_vec());
    }
    let moved = |shift: &dyn Fn(usize, Vec3) -> Vec3| -> Vec<[f32; 3]> {
        points
            .iter()
            .enumerate()
            .map(|(i, &row)| {
                let p = Vec3::from(row);
                (p + shift(i, p)).to_array()
            })
            .collect()
    };
    let Some(mesh) = mesh else {
        let local = Local {
            terms: expanded.iter().map(|e| (&e.term, None)).collect(),
            surface: None,
        };
        return Ok(moved(&|_, p| local.displace(None, p)));
    };
    let (local, _) = build_local(mesh, &expanded, tools)?;
    let same_positions = mesh.positions.as_ref() == points;
    let used = if same_positions { referenced(mesh) } else { Vec::new() };
    match rigid_faces {
        None => Ok(moved(&|i, p| {
            if same_positions {
                if used[i] {
                    local.displace(Some(i), p)
                } else {
                    Vec3::ZERO
                }
            } else {
                local.displace(None, p)
            }
        })),
        Some(faces) => {
            let subset = rigid_vertices(mesh, faces)?;
            let motion = fit_rigid(mesh, &local, subset.as_ref())?;
            let Some(verts) = subset else {
                return Ok(moved(&|i, p| {
                    if same_positions && !used[i] {
                        Vec3::ZERO
                    } else {
                        motion.shift(p)
                    }
                }));
            };
            if same_positions {
                return Ok(moved(&|i, p| {
                    if !used[i] {
                        return Vec3::ZERO;
                    }
                    let row = u32::try_from(i).expect("vertex index");
                    if verts.contains(&row) {
                        motion.shift(p)
                    } else {
                        local.displace(Some(i), p)
                    }
                }));
            }
            let project = (tools.project)(mesh).map_err(FieldError)?;
            Ok(moved(&|_, p| {
                let a = project(p);
                if mesh.indices[a.face as usize]
                    .iter()
                    .zip(a.barycentric)
                    .all(|(v, w)| w == 0.0 || verts.contains(v))
                {
                    motion.shift(p)
                } else {
                    local.displace(None, p)
                }
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn dummy_tools() -> Tools {
        Tools {
            remap: |positions| (0..u32::try_from(positions.len()).expect("len")).collect(),
            project: |_| Err("unused in unit test".into()),
        }
    }

    #[test]
    fn local_frames_preserve_half_turns_and_expose_reversed_winding() {
        let mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            morphs: vec![(
                "raised".into(),
                Morph {
                    positions: [[0., 0., 0.1]; 3].into(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };
        let frames = [DMat3::from_diagonal(DVec3::new(1., -1., -1.)); 3];
        for (dy, inverted) in [(-2., 0), (1., 2)] {
            let shifts = [[0.5, 0., 0.], [0.5, 0., 0.], [0.5, dy, 0.]];
            let (_, report) = displace_mesh_frames(
                &mesh,
                &shifts,
                &frames,
                Transport::Surface,
                Policy::default(),
                DEFAULT_GAP,
                dummy_tools(),
            )
            .expect("finite");
            assert_eq!(report.folds.triangles, 2);
            assert_eq!(report.folds.inverted, inverted);
        }
    }

    fn world_term(shift: [f32; 3]) -> MeshTerm {
        MeshTerm {
            group: 0,
            origin: [0.0, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            space: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reach: [10.0, 10.0, 10.0],
            falloff: [1.0, 2.0],
            pivot: [0.0, 0.0, 0.0],
            shift,
            scale: [1.0, 1.0, 1.0],
            turn: Mat3::IDENTITY.to_cols_array_2d(),
            mirror: false,
            geodesic: false,
            seeds: None,
        }
    }

    #[test]
    fn residual_rotates_in_local_frame_including_in_plane_twist() {
        let base = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            point_ids: Some([10, 11, 12].into()),
            ..Mesh::default()
        };
        // Field shifts along +X by 0.5; support follow did nothing (now == base).
        let term = world_term([0.5, 0.0, 0.0]);
        // Support later rotated 90 degrees about +Z (in-plane twist where normal +Z stays fixed!).
        let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let current = Mesh {
            positions: base.positions.iter().map(|&p| (q * Vec3::from(p)).to_array()).collect(),
            ..base.clone()
        };
        let (out, report) = carry_residual(
            &current,
            &base,
            &base,
            &[term],
            None,
            Policy::default(),
            0.0005,
            dummy_tools(),
        )
        .expect("residual");
        assert_eq!(report.folds.inverted + report.folds.collapsed, 0);
        // The +0.5 X residual rotated 90 degrees about Z into +0.5 Y.
        for (&cur, &res) in current.positions.iter().zip(out.positions.iter()) {
            let diff = Vec3::from(res) - Vec3::from(cur);
            assert!(diff.abs_diff_eq(Vec3::new(0.0, 0.5, 0.0), 1e-5), "{diff:?}");
        }
    }
}
