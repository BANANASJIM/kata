//! Cage deformation orchestration: ID mapping, weight blending, frozen restoration, and surface transport.

use std::collections::{BTreeSet, HashMap};

use glam::{DVec3, Vec3};
use kata_kernel::field::{Transport, Unclosed, displace_mesh_arrays};
use kata_kernel::fold::{MeshFolds, Policy};
use kata_lib::cage::{ExteriorMode, eval_green, eval_mvc, eval_tet};
use kata_model::Mesh;
use serde::Serialize;

use crate::FIELD_TOOLS;
use crate::clearance::{restore_frozen_vertices, shift_isolated_vertices};

/// Cage evaluation inputs for one binding method.
pub enum CageBinding<'a> {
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

fn eval_binding(binding: &CageBinding<'_>, cage_curr: &[[f64; 3]], n_bound: usize) -> Result<Vec<[f64; 3]>, String> {
    match binding {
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
    }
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
    reject_active_unbound(&mesh_keys, &bound_map, blend_weights)?;

    let deformed = eval_binding(binding, cage_curr, point_ids.len())?;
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

    let mut frozen = vec![false; mesh_keys.len()];
    let mut moved_ids = BTreeSet::new();
    let displacements: Vec<[f32; 3]> = mesh_keys
        .iter()
        .zip(mesh.positions.iter())
        .enumerate()
        .map(|(idx, (&id, &pos))| {
            let w = blend_weights.map_or(1.0, |ws| ws[idx]);
            if w == 0.0 {
                frozen[idx] = true;
                return [0.0; 3];
            }
            bound_map.get(&id).map_or_else(
                || {
                    frozen[idx] = true;
                    [0.0; 3]
                },
                |&row| {
                    moved_ids.insert(id);
                    ((DVec3::from(deformed[row]) - Vec3::from(pos).as_dvec3()) * w)
                        .as_vec3()
                        .to_array()
                },
            )
        })
        .collect();
    let moved = moved_ids.len();

    // Strip `rest` before displacement when `update_rest=false` so `displace_mesh_arrays` skips rest projection.
    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mut report) = displace_mesh_arrays(
        &working,
        &displacements,
        opts.transport,
        opts.folds,
        opts.gap,
        FIELD_TOOLS,
    )
    .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &displacements, opts.update_rest);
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
            moved,
            unbound_ids,
            missing_ids,
            folds: report.folds,
            unclosed: report.unclosed,
            warnings: report.warnings,
        },
    ))
}
