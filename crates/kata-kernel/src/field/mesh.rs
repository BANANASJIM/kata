//! Pure single-mesh deformation kernels without `PartTree` or recipe state.
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, Mat3, Vec3};
use kata_lib::{mesh::position_remap, project::Projector};
use kata_model::standard::core_standard;
use kata_model::{Column, Level, Mesh, Morph, Values, VectorTransform};
use serde::{Deserialize, Serialize};

use super::carry::{Centres, Field, displace_mesh, displace_with_field, referenced, transport, turn_directions};
use super::rings::ring_rotations;
use super::similarity::Similarity;
use super::{Axes, FieldError, Local, Term, geodesic};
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

fn build_local<'a>(mesh: &'a Mesh, expanded: &'a [ExpandedTerm]) -> Result<(Local<'a>, Vec<f64>), FieldError> {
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
                surface = Some((mesh, Projector::new(mesh, None).map_err(FieldError)?));
            }
            let twins = twins.get_or_insert_with(|| position_remap(&mesh.positions));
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

fn unclosed_mesh(before: &Mesh, after: &Mesh, gap: f32) -> Vec<Unclosed> {
    if after.positions == before.positions && after.morphs == before.morphs {
        return Vec::new();
    }
    let twins = position_remap(&before.positions);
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
) -> Result<MeshReport, FieldError> {
    if !gap.is_finite() || gap < 0.0 {
        return Err(FieldError("gap must be finite and non-negative".into()));
    }
    let folds = MeshFolds::find(before, after, folds_policy, reference)?;
    let unclosed = unclosed_mesh(before, after, gap);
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

fn apply_shift(mesh: &Mesh, used: &[bool], centres: Centres, shift: &dyn Fn(usize, Vec3) -> Vec3) -> Mesh {
    let mut out = displace_mesh(mesh, centres, shift).unwrap_or_else(|| mesh.clone());
    carry_rest_with(&mut out, used, shift);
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
        )?;
        return Ok((mesh.clone(), report));
    }
    let (local, unreachable) = build_local(mesh, &expanded)?;
    let used = referenced(mesh);
    let (edited, rigid_matrix) = match rigid_faces {
        None => (
            apply_shift(mesh, &used, Centres::Move, &|v, p| local.displace(Some(v), p)),
            DMat3::IDENTITY,
        ),
        Some(faces) => {
            let subset = rigid_vertices(mesh, faces)?;
            let motion = fit_rigid(mesh, &local, subset.as_ref())?;
            subset.map_or_else(
                || {
                    (
                        apply_shift(mesh, &used, Centres::Move, &|_, p| motion.shift(p)),
                        motion.matrix(),
                    )
                },
                |verts| {
                    let shift = |v: usize, p: Vec3| {
                        let row = u32::try_from(v).expect("vertex index");
                        if verts.contains(&row) {
                            motion.shift(p)
                        } else {
                            local.displace(Some(v), p)
                        }
                    };
                    (apply_shift(mesh, &used, Centres::Move, &shift), DMat3::IDENTITY)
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

/// Move a mesh by a motion of space with all that is stored on it. Its vertices go by `displacements` and other places by
/// `field`. `frames` turn the directions, where the motion has its own.
pub fn displace_mesh_field(
    mesh: &Mesh,
    displacements: &[[f32; 3]],
    field: &Field<'_>,
    frames: Option<&[DMat3]>,
    folds_policy: Policy,
    gap: f32,
) -> Result<(Mesh, MeshReport), FieldError> {
    let shifts: Vec<_> = displacements.iter().copied().map(Vec3::from).collect();
    let mut out = displace_with_field(mesh, &shifts, field, field, frames).unwrap_or_else(|| mesh.clone());
    carry_rest_with(&mut out, &referenced(mesh), &|v, rest| {
        let arm = rest - Vec3::from(mesh.positions[v]);
        let turned = frames.map_or(arm, |frames| (frames[v] * arm.as_dvec3()).as_vec3());
        shifts[v] + turned - arm
    });
    let report = build_report(mesh, &out, reference(frames), folds_policy, gap, Vec::new())?;
    Ok((out, report))
}

/// Move the points and any `rest` shape alone, and leave directions, morphs and offsets as they are.
pub fn place_mesh(
    mesh: &Mesh,
    displacements: &[[f32; 3]],
    frames: Option<&[DMat3]>,
    folds_policy: Policy,
    gap: f32,
) -> Result<(Mesh, MeshReport), FieldError> {
    let shifts: Vec<_> = displacements.iter().copied().map(Vec3::from).collect();
    let out = positions_only(mesh, &referenced(mesh), &shifts);
    let report = build_report(mesh, &out, reference(frames), folds_policy, gap, Vec::new())?;
    Ok((out, report))
}

fn reference(frames: Option<&[DMat3]>) -> Reference<'_> {
    frames.map_or(Reference::Rigid(DMat3::IDENTITY), Reference::Surface)
}

/// Apply per-vertex displacements to a single mesh with surface or vertex morph transport.
pub fn displace_mesh_arrays(
    mesh: &Mesh,
    displacements: &[[f32; 3]],
    transport_policy: Transport,
    folds_policy: Policy,
    gap: f32,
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
        Transport::Vertex => apply_shift(mesh, &used, Centres::Stay, &|v, _| shifts[v]),
        Transport::Surface => {
            let projector: OnceCell<Result<Projector, String>> = OnceCell::new();
            let shift = |vertex: usize, p: Vec3| {
                if p == Vec3::from(mesh.positions[vertex]) || mesh.indices.is_empty() {
                    return shifts[vertex];
                }
                let Ok(surface) = projector.get_or_init(|| Projector::new(mesh, None)) else {
                    return shifts[vertex];
                };
                let anchor = surface.closest(p.to_array()).anchor;
                mesh.indices[anchor.face as usize]
                    .iter()
                    .zip(anchor.barycentric)
                    .map(|(&corner, weight)| shifts[corner as usize] * weight)
                    .sum()
            };
            let out = apply_shift(mesh, &used, Centres::Stay, &shift);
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
    )?;
    Ok((edited, report))
}

fn point_rows<'a>(mesh: &'a Mesh, name: &str) -> Option<&'a [[f32; 3]]> {
    let attr = mesh.column(Level::Point, name).filter(|attr| attr.width == 3)?;
    Some(attr.as_floats()?.as_chunks::<3>().0)
}

fn by_id(mesh: &Mesh, rows: &[[f32; 3]]) -> BTreeMap<u64, Vec3> {
    mesh.point_keys()
        .iter()
        .copied()
        .zip(rows.iter().copied().map(Vec3::from))
        .collect()
}

/// How the faces of `now` around each point turned on the way to `current`, by point ID.
fn turns_since(now: &Mesh, now_rows: &[[f32; 3]], current: &Mesh, rows: &[[f32; 3]]) -> BTreeMap<u64, DMat3> {
    let keys = now.point_keys();
    let current = by_id(current, rows);
    let after: Vec<Option<Vec3>> = keys.iter().map(|id| current.get(id).copied()).collect();
    let faces: Vec<_> = now
        .indices
        .iter()
        .copied()
        .filter(|face| face.iter().all(|&v| after[v as usize].is_some()))
        .collect();
    let after: Vec<[f32; 3]> = after.iter().map(|p| p.unwrap_or_default().to_array()).collect();
    keys.iter()
        .copied()
        .zip(ring_rotations(&faces, &keys, now_rows, &after))
        .filter_map(|(id, turn)| Some((id, turn?)))
        .collect()
}

/// What an edit asks of each point beyond what it got, by ID, and how the frame of each point has turned since.
struct Residual<'a> {
    ids: &'a [u64],
    used: &'a [bool],
    rotations: &'a BTreeMap<u64, DMat3>,
}

impl Residual<'_> {
    fn add(
        &self,
        rows: &[[f32; 3]],
        now: &BTreeMap<u64, Vec3>,
        wanted: &BTreeMap<u64, Vec3>,
    ) -> impl Iterator<Item = [f32; 3]> {
        rows.iter().enumerate().map(|(v, &row)| {
            let id = self.ids[v];
            let (true, Some(&now), Some(&wanted)) = (self.used[v], now.get(&id), wanted.get(&id)) else {
                return row;
            };
            let residual = wanted - now;
            if residual == Vec3::ZERO {
                return row;
            }
            let turn = self.rotations.get(&id).copied().unwrap_or(DMat3::IDENTITY);
            (Vec3::from(row) + (turn * residual.as_dvec3()).as_vec3()).to_array()
        })
    }

    fn add_to_column(&self, out: &mut Mesh, name: &str, now: &Mesh, wanted: &Mesh) {
        let (Some(now_rows), Some(wanted_rows)) = (point_rows(now, name), point_rows(wanted, name)) else {
            return;
        };
        let (now, wanted) = (by_id(now, now_rows), by_id(wanted, wanted_rows));
        if let Some(rows) = point_rows(out, name) {
            let next: Vec<f32> = self.add(rows, &now, &wanted).flatten().collect();
            if let Some(attr) = out.column_mut(Level::Point, name) {
                attr.values = Values::F32(next.into());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn residual_morphs(
    current: &Mesh,
    now: &Mesh,
    wanted: &Mesh,
    positions: &Column<[f32; 3]>,
    normals: Option<&Column<[f32; 3]>>,
    residual: &Residual<'_>,
    moved: bool,
) -> Vec<(String, Morph)> {
    let now_morphs: BTreeMap<&str, &Morph> = now.morphs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let wanted_morphs: BTreeMap<&str, &Morph> = wanted.morphs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    current
        .morphs
        .iter()
        .map(|(name, morph)| {
            let (Some(nm), Some(wm)) = (now_morphs.get(name.as_str()), wanted_morphs.get(name.as_str())) else {
                return (name.clone(), morph.clone());
            };
            let (now_m, wanted_m) = (by_id(now, &nm.positions), by_id(wanted, &wm.positions));
            let deltas: Column<[f32; 3]> = residual.add(&morph.positions, &now_m, &wanted_m).collect();
            let changed = moved || deltas != morph.positions;
            let target_normals = morph.normals.as_ref().map(|old| {
                if !changed {
                    return old.clone();
                }
                let targets = |rest: &Column<[f32; 3]>, delta: &Column<[f32; 3]>| -> Column<[f32; 3]> {
                    shifted(rest, delta).map(|p| p.to_array()).collect()
                };
                transport(
                    current,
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
) -> Result<(Mesh, MeshReport), FieldError> {
    if terms.is_empty() {
        let report = build_report(
            current,
            current,
            Reference::Rigid(DMat3::IDENTITY),
            folds_policy,
            gap,
            Vec::new(),
        )?;
        return Ok((current.clone(), report));
    }
    let (wanted, wanted_report) = apply_mesh(before, terms, rigid_faces, folds_policy, gap)?;
    let cur_ids = current.point_keys();
    let rotations = if current.positions == now.positions && current.indices == now.indices {
        BTreeMap::new()
    } else {
        turns_since(now, &now.positions, current, &current.positions)
    };
    let used = referenced(current);

    let residual = Residual {
        ids: &cur_ids,
        used: &used,
        rotations: &rotations,
    };
    let positions: Column<[f32; 3]> = residual
        .add(
            &current.positions,
            &by_id(now, &now.positions),
            &by_id(&wanted, &wanted.positions),
        )
        .collect();
    let moved = positions != current.positions;
    let mut out = Mesh {
        positions,
        ..current.clone()
    };
    turn_directions(current, &mut out, &used, None);
    out.morphs = residual_morphs(
        current,
        now,
        &wanted,
        &out.positions,
        out.normals.as_ref(),
        &residual,
        moved,
    );
    for (name, attr) in &current.attributes {
        if core_standard().vector_transform(attr.level, name) == Some(VectorTransform::Offset) {
            residual.add_to_column(&mut out, name, now, &wanted);
        }
    }
    let rest_rotations = match (point_rows(now, "rest"), point_rows(current, "rest")) {
        (Some(now_rest), Some(rest)) if now_rest != rest => turns_since(now, now_rest, current, rest),
        _ => BTreeMap::new(),
    };
    Residual {
        rotations: &rest_rotations,
        ..residual
    }
    .add_to_column(&mut out, "rest", now, &wanted);

    let report = build_report(
        current,
        &out,
        Reference::Rigid(DMat3::IDENTITY),
        folds_policy,
        gap,
        wanted_report.unreachable,
    )?;
    Ok((out, report))
}

/// Evaluate where free or mesh-bound points move under resolved field terms.
pub fn displace_points_mesh(
    points: &[[f32; 3]],
    terms: &[MeshTerm],
    mesh: Option<&Mesh>,
    rigid_faces: Option<&[u32]>,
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
    let (local, _) = build_local(mesh, &expanded)?;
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
            let surface = Projector::new(mesh, None).map_err(FieldError)?;
            Ok(moved(&|_, p| {
                let a = surface.closest(p.to_array()).anchor;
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
    use glam::{DVec3, Quat};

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
            let around = |places: &[(usize, Vec3)]| {
                let turned = |v: usize, p: Vec3| {
                    let arm = p - Vec3::from(mesh.positions[v]);
                    Vec3::from(shifts[v]) + (frames[v] * arm.as_dvec3()).as_vec3() - arm
                };
                places.iter().map(|&(v, p)| turned(v, p)).collect()
            };
            let (_, report) =
                displace_mesh_field(&mesh, &shifts, &around, Some(&frames), Policy::default(), DEFAULT_GAP)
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
        let (out, report) =
            carry_residual(&current, &base, &base, &[term], None, Policy::default(), 0.0005).expect("residual");
        assert_eq!(report.folds.inverted + report.folds.collapsed, 0);
        // The +0.5 X residual rotated 90 degrees about Z into +0.5 Y.
        for (&cur, &res) in current.positions.iter().zip(out.positions.iter()) {
            let diff = Vec3::from(res) - Vec3::from(cur);
            assert!(diff.abs_diff_eq(Vec3::new(0.0, 0.5, 0.0), 1e-5), "{diff:?}");
        }
    }
}
