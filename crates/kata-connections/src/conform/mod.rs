//! Surface-conforming mesh deformation with ARAP, Poisson, and harmonic falloff.

mod audit;
mod rotations;
mod solver;
mod support;
#[cfg(test)]
mod tests;

use crate::{components, harmonic, labels};
use audit::{MoveSummary, assemble_report, audit_conformed, shift_isolated_vertices};
use glam::DVec3;
use kata_kernel::field::{Tools, Transport, Unclosed, displace_mesh_arrays};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::{MeshFolds, Policy};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_model::Mesh;
use rotations::contact_surface_normals;
use serde::{Deserialize, Serialize};
use solver::{ShellSolveInputs, solve_shell};
use support::SupportSurface;

const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

/// Deformation falloff model away from the conformed contact vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Falloff {
    #[default]
    Arap,
    Poisson,
    Harmonic,
}

/// Solver and transport options for [`conform`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub falloff: Falloff,
    pub falloff_m: Option<f64>,
    pub iterations: usize,
    pub enforce_clearance: bool,
    pub transport: Transport,
    pub update_rest: bool,
    pub folds: Policy,
    pub gap: f32,
}

/// Audit summary returned by [`conform`].
#[derive(Debug, Serialize)]
pub struct ConformReport {
    pub falloff: Falloff,
    pub contact_points: usize,
    pub moved: usize,
    pub peak_move_m: f64,
    pub max_contact_error_m: f64,
    pub mean_contact_error_m: f64,
    pub clearance_rounds: usize,
    pub clearance_pins: usize,
    pub penetrating: usize,
    pub support_crossings: usize,
    pub support_crossing_face_ids: Vec<[u64; 2]>,
    pub self_crossings: usize,
    pub self_crossing_face_ids: Vec<[u64; 2]>,
    pub min_gap_m: Option<f64>,
    pub unbound_component_ids: Vec<u64>,
    pub folds: MeshFolds,
    pub unclosed: Vec<Unclosed>,
    pub warnings: Vec<String>,
}

fn resolve_contacts(
    mesh: &Mesh,
    twins: &[u32],
    shell_of: &[Option<usize>],
    contact_ids: Option<&[u64]>,
) -> Result<(Vec<bool>, usize), String> {
    let mut is_contact = vec![false; twins.len()];
    let mut count = 0_usize;
    if let Some(ids) = contact_ids {
        if ids.is_empty() {
            return Err("contact point selection is empty".into());
        }
        let lookup = rows_by_id(mesh);
        for &id in ids {
            let rows = lookup
                .get(&id)
                .ok_or_else(|| format!("unknown contact point ID {id}"))?;
            let canon = twins[rows[0]] as usize;
            if shell_of[canon].is_none() {
                return Err(format!("contact point ID {id} is unused on the surface"));
            }
            if !std::mem::replace(&mut is_contact[canon], true) {
                count += 1;
            }
        }
    } else {
        for (canon, slot) in shell_of.iter().enumerate() {
            if slot.is_some() && twins[canon] as usize == canon {
                is_contact[canon] = true;
                count += 1;
            }
        }
    }
    Ok((is_contact, count))
}

fn validate_inputs(mesh: &Mesh, offsets: &[f64], opts: Options) -> Result<(), String> {
    if let Some(fm) = opts.falloff_m
        && (!fm.is_finite() || fm <= 0.0)
    {
        return Err("falloff_m must be finite and positive".into());
    }
    if !opts.gap.is_finite() || opts.gap < 0.0 {
        return Err("gap must be finite and non-negative".into());
    }
    if offsets.len() != mesh.positions.len() {
        return Err(format!(
            "offsets has {} entries; mesh has {} vertices",
            offsets.len(),
            mesh.positions.len()
        ));
    }
    if offsets.iter().any(|o| !o.is_finite()) {
        return Err("offset_m must be finite".into());
    }
    Ok(())
}

/// Conforms `mesh` onto `support` (or its `support_region`) with smooth falloff and optional clearance enforcement.
pub fn conform(
    mesh: &Mesh,
    support: &Mesh,
    contact_ids: Option<&[u64]>,
    support_region: Option<&str>,
    offsets: &[f64],
    opts: Options,
) -> Result<(Mesh, ConformReport), String> {
    validate_inputs(mesh, offsets, opts)?;
    let support_surface = SupportSurface::new(support, support_region)?;
    let lookup = rows_by_id(mesh);
    let (twins, _) = labels(&[], mesh, &lookup)?;
    let shells = components(mesh, &twins);
    let mut shell_of = vec![None; twins.len()];
    for (s, rows) in shells.iter().enumerate() {
        for &global in rows {
            shell_of[global] = Some(s);
        }
    }
    let (is_contact, contact_points) = resolve_contacts(mesh, &twins, &shell_of, contact_ids)?;
    let graphs = harmonic::build_graphs(mesh, &twins, &shells, &shell_of);
    let orig_normals = contact_surface_normals(mesh, &twins, &is_contact);
    let keys = mesh.point_keys();

    let mut canon_shifts = vec![DVec3::ZERO; twins.len()];
    let mut unbound_component_ids = Vec::new();
    let mut clearance_rounds = 0_usize;
    let mut clearance_pins = 0_usize;

    for (shell_idx, rows) in shells.iter().enumerate() {
        if !rows.iter().any(|&g| is_contact[g]) {
            unbound_component_ids.push(keys[rows[0]]);
            continue;
        }
        let solved = solve_shell(&ShellSolveInputs {
            mesh,
            rows,
            graph: &graphs[shell_idx],
            is_contact_global: &is_contact,
            offsets,
            orig_normals_global: &orig_normals,
            support: &support_surface,
            opts,
        });
        clearance_rounds += solved.clearance_rounds;
        clearance_pins += solved.clearance_pins;
        for (&global, delta) in rows.iter().zip(solved.displacements) {
            canon_shifts[global] = delta;
        }
    }

    let mut moved = 0_usize;
    let mut peak_move_m = 0.0_f64;
    for &global in shells.iter().flatten() {
        let delta = canon_shifts[global];
        if !delta.is_finite() {
            return Err(format!("non-finite conform displacement at point ID {}", keys[global]));
        }
        let len = delta.length();
        if len > 0.0 {
            moved += 1;
            peak_move_m = peak_move_m.max(len);
        }
    }

    let shifts: Vec<[f32; 3]> = twins
        .iter()
        .map(|&t| canon_shifts[t as usize].as_vec3().to_array())
        .collect();
    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report) = displace_mesh_arrays(&working, &shifts, opts.transport, opts.folds, opts.gap, TOOLS)
        .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &shifts, opts.update_rest);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }

    let audit = audit_conformed(&out, &shells, &is_contact, offsets, &support_surface);
    let summary = MoveSummary {
        contact_points,
        moved,
        peak_move_m,
        clearance_rounds,
        clearance_pins,
        unbound_component_ids,
    };
    Ok((out, assemble_report(opts, summary, mesh_report, audit)))
}
