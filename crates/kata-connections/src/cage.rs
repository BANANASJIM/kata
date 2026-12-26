//! Cage deformation orchestration: ID mapping, weight blending, frozen restoration, and surface transport.

use std::collections::{BTreeSet, HashMap};

use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_kernel::field::{Transport, Unclosed, displace_mesh_arrays, displace_mesh_frames};
use kata_kernel::fold::{MeshFolds, Policy};
use kata_lib::cage::{ExteriorMode, SurfaceCoordinates, eval_green, eval_mvc, eval_tet, polar_rotation};
use kata_model::{Level, Mesh, Values};
use serde::Serialize;

use crate::FIELD_TOOLS;
use crate::clearance::{restore_frozen_vertices, shift_isolated_vertices};

/// Cage evaluation inputs for one binding method.
pub enum CageBinding<'a> {
    Surface(SurfaceCoordinates<'a>),
    Tet {
        rest: &'a [[f64; 3]],
        tet_verts: &'a [[u32; 4]],
        weights: &'a [[f64; 4]],
        exterior: &'a [u8],
        offset: &'a [[f64; 3]],
        mode: ExteriorMode,
    },
    Mvc {
        weights: &'a [f32],
    },
    Green {
        rest: &'a [[f64; 3]],
        tris: &'a [[u32; 3]],
        phi: &'a [f32],
        psi: &'a [f32],
        exterior: &'a [u8],
        ext_face: &'a [u32],
        ext_bary: &'a [[f64; 3]],
        ext_offset: &'a [[f64; 3]],
    },
}

/// Transport and warning options for [`deform`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub transport: Transport,
    pub update_rest: bool,
    pub folds: Policy,
    pub gap: f32,
    pub allow_unbound: bool,
}

/// Summary metrics returned by [`deform`].
#[derive(Debug, Serialize)]
pub struct CageDeformReport {
    pub moved: usize,
    pub unbound_ids: Vec<u64>,
    pub missing_ids: Vec<u64>,
    pub folds: MeshFolds,
    pub unclosed: Vec<Unclosed>,
    pub warnings: Vec<String>,
}

fn validate_blend_weights(weights: Option<&[f64]>, expected_len: usize) -> Result<(), String> {
    if let Some(ws) = weights {
        if ws.len() != expected_len {
            return Err(format!(
                "weights length {} does not match mesh vertex count {expected_len}",
                ws.len()
            ));
        }
        if !ws.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err("weights must be finite and in [0, 1]".into());
        }
    }
    Ok(())
}

fn reject_active_unbound(
    mesh_keys: &[u64],
    bound_map: &HashMap<u64, usize>,
    blend_weights: Option<&[f64]>,
) -> Result<(), String> {
    let Some(ws) = blend_weights else {
        return Ok(());
    };
    let active_unbound: Vec<u64> = mesh_keys
        .iter()
        .enumerate()
        .filter(|&(idx, id)| ws[idx] > 0.0 && !bound_map.contains_key(id))
        .map(|(_, &id)| id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !active_unbound.is_empty() {
        let preview = &active_unbound[..active_unbound.len().min(8)];
        return Err(format!(
            "cage_deform received positive weight for {} unbound point ID(s) (first {preview:?})",
            active_unbound.len()
        ));
    }
    Ok(())
}

struct Evaluation {
    positions: Vec<[f64; 3]>,
    frames: Option<Vec<DMat3>>,
}

fn eval_binding(binding: &CageBinding<'_>, cage_curr: &[[f64; 3]], n_bound: usize) -> Result<Evaluation, String> {
    let positions = match binding {
        CageBinding::Surface(surface) => {
            let placement = surface.evaluate(cage_curr, n_bound)?;
            return Ok(Evaluation {
                positions: placement.positions,
                frames: Some(placement.rotations),
            });
        }
        CageBinding::Tet {
            rest,
            tet_verts,
            weights,
            exterior,
            offset,
            mode,
        } => eval_tet(rest, cage_curr, tet_verts, weights, exterior, offset, *mode),
        CageBinding::Mvc { weights } => eval_mvc(cage_curr, weights, n_bound),
        CageBinding::Green {
            rest,
            tris,
            phi,
            psi,
            exterior,
            ext_face,
            ext_bary,
            ext_offset,
        } => eval_green(
            rest, cage_curr, tris, phi, psi, exterior, ext_face, ext_bary, ext_offset,
        ),
    }?;
    Ok(Evaluation {
        positions,
        frames: None,
    })
}

struct TetNormalContext<'a> {
    mesh_keys: &'a [u64],
    bound_map: &'a HashMap<u64, usize>,
    rest: &'a [[f64; 3]],
    cage_curr: &'a [[f64; 3]],
    tet_verts: &'a [[u32; 4]],
    blend_weights: Option<&'a [f64]>,
}

fn rotate_tet_curve_normals(original: &Mesh, out: &mut Mesh, ctx: &TetNormalContext<'_>) {
    let vert_count = original.positions.len();
    for name in ["curve_normal", "outline_normal"] {
        let Some(orig_attr) = original.attributes.get(name) else {
            continue;
        };
        if orig_attr.level != Level::Point || orig_attr.width != 3 {
            continue;
        }
        let Values::F32(orig_vals) = &orig_attr.values else {
            continue;
        };
        if orig_vals.len() != vert_count * 3 {
            continue;
        }
        let mut rotated = orig_vals.to_vec();
        for (idx, chunk) in rotated.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let weight = ctx.blend_weights.map_or(1.0, |ws| ws[idx]);
            if weight <= 0.0 {
                continue;
            }
            let Some(&row) = ctx.bound_map.get(&ctx.mesh_keys[idx]) else {
                continue;
            };
            let tv = ctx.tet_verts[row];
            let edges = |pts: &[[f64; 3]]| {
                let [v0, v1, v2, v3] = tv.map(|node| DVec3::from(pts[node as usize]));
                DMat3::from_cols(v1 - v0, v2 - v0, v3 - v0)
            };
            let dm = edges(ctx.rest);
            if dm.determinant().abs() <= 1e-18 {
                continue;
            }
            let ds = edges(ctx.cage_curr);
            let rot = polar_rotation(ds * dm.inverse());
            let quat = DQuat::from_mat3(&rot).normalize();
            let blended = if weight < 1.0 {
                DQuat::IDENTITY.slerp(if quat.w < 0.0 { -quat } else { quat }, weight)
            } else {
                quat
            };
            let vec = Vec3::from(*chunk).as_dvec3();
            *chunk = (blended * vec).try_normalize().unwrap_or(vec).as_vec3().to_array();
        }
        if let Some(out_attr) = out.attributes.get_mut(name)
            && let Values::F32(out_vals) = &mut out_attr.values
        {
            *out_vals = rotated.into();
        }
    }
}

fn unmatched(mesh_keys: &[u64], point_ids: &[u64], bound_map: &HashMap<u64, usize>) -> (Vec<u64>, Vec<u64>) {
    let mesh_set: BTreeSet<u64> = mesh_keys.iter().copied().collect();
    let unbound_ids: Vec<u64> = mesh_set
        .iter()
        .copied()
        .filter(|id| !bound_map.contains_key(id))
        .collect();
    let missing_ids: Vec<u64> = point_ids
        .iter()
        .copied()
        .filter(|id| !mesh_set.contains(id))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    (unbound_ids, missing_ids)
}

/// Evaluates `binding` at `cage_curr` and transports displacements onto `mesh` with frozen-vertex preservation.
pub fn deform(
    mesh: &Mesh,
    point_ids: &[u64],
    binding: &CageBinding<'_>,
    cage_curr: &[[f64; 3]],
    blend_weights: Option<&[f64]>,
    opts: Options,
) -> Result<(Mesh, CageDeformReport), String> {
    validate_blend_weights(blend_weights, mesh.positions.len())?;
    let bound_map: HashMap<u64, usize> = point_ids.iter().copied().enumerate().map(|(i, id)| (id, i)).collect();
    let mesh_keys = mesh.point_keys();
    let (unbound_ids, missing_ids) = unmatched(&mesh_keys, point_ids, &bound_map);
    if matches!(binding, CageBinding::Surface(_))
        && (point_ids.is_empty()
            || bound_map.len() != point_ids.len()
            || !missing_ids.is_empty()
            || (!opts.allow_unbound && !unbound_ids.is_empty()))
    {
        return Err("surface binding point_id must cover the selected target points exactly once".into());
    }
    reject_active_unbound(&mesh_keys, &bound_map, blend_weights)?;

    let Evaluation {
        positions: deformed,
        frames,
    } = eval_binding(binding, cage_curr, point_ids.len())?;
    let mut moved_ids = BTreeSet::new();
    let mut frozen = Vec::with_capacity(mesh_keys.len());
    let mut displacements = Vec::with_capacity(mesh_keys.len());
    let mut rotations = Vec::new();
    for (idx, (&id, &pos)) in mesh_keys.iter().zip(mesh.positions.iter()).enumerate() {
        let weight = blend_weights.map_or(1., |ws| ws[idx]);
        let active = bound_map.get(&id).filter(|_| weight > 0.);
        frozen.push(active.is_none());
        let shift = active.map_or(DVec3::ZERO, |&row| {
            moved_ids.insert(id);
            (DVec3::from(deformed[row]) - Vec3::from(pos).as_dvec3()) * weight
        });
        displacements.push(shift.as_vec3().to_array());
        if let Some(frames) = &frames {
            rotations.push(active.map_or(DMat3::IDENTITY, |&row| {
                let q = DQuat::from_mat3(&frames[row]).normalize();
                DMat3::from_quat(DQuat::IDENTITY.slerp(q, weight))
            }));
        }
    }

    // Strip `rest` before displacement when `update_rest=false` so `displace_mesh_arrays` skips rest projection.
    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mut report) = if rotations.is_empty() {
        displace_mesh_arrays(
            &working,
            &displacements,
            opts.transport,
            opts.folds,
            opts.gap,
            FIELD_TOOLS,
        )
    } else {
        displace_mesh_frames(
            &working,
            &displacements,
            &rotations,
            opts.transport,
            opts.folds,
            opts.gap,
            FIELD_TOOLS,
        )
    }
    .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &displacements, opts.update_rest);
    if working.indices.is_empty()
        && opts.transport != Transport::None
        && let CageBinding::Tet { rest, tet_verts, .. } = binding
    {
        rotate_tet_curve_normals(
            mesh,
            &mut out,
            &TetNormalContext {
                mesh_keys: &mesh_keys,
                bound_map: &bound_map,
                rest,
                cage_curr,
                tet_verts,
                blend_weights,
            },
        );
    }
    restore_frozen_vertices(&mut out, mesh, &frozen);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }
    if blend_weights.is_none() && !opts.allow_unbound && !unbound_ids.is_empty() {
        report.warnings.push(format!(
            "cage_deform left {} unbound target point ID(s) unmoved",
            unbound_ids.len()
        ));
    }
    Ok((
        out,
        CageDeformReport {
            moved: moved_ids.len(),
            unbound_ids,
            missing_ids,
            folds: report.folds,
            unclosed: report.unclosed,
            warnings: report.warnings,
        },
    ))
}
