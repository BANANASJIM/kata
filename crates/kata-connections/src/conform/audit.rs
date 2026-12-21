use super::support::SupportSurface;
use super::{ConformReport, Options};
use glam::{DVec3, Vec3};
use kata_kernel::field::{MeshReport, referenced};
use kata_lib::distance::gap as surface_gap;
use kata_lib::intersect::{intersecting_faces, self_intersecting_faces, surface as intersect_surface};
use kata_model::{Level, Mesh, Values};
use std::collections::BTreeSet;

const PENETRATION_EPS: f64 = 1e-5;

pub(super) struct AuditStats {
    max_contact_error_m: f64,
    mean_contact_error_m: f64,
    penetrating: usize,
    support_crossing_face_ids: Vec<[u64; 2]>,
    self_crossing_face_ids: Vec<[u64; 2]>,
    min_gap_m: Option<f64>,
}

pub(super) struct MoveSummary {
    pub(super) contact_points: usize,
    pub(super) moved: usize,
    pub(super) peak_move_m: f64,
    pub(super) clearance_rounds: usize,
    pub(super) clearance_pins: usize,
    pub(super) unbound_component_ids: Vec<u64>,
}

pub(super) fn shift_isolated_vertices(out: &mut Mesh, mesh: &Mesh, displacements: &[[f32; 3]], update_rest: bool) {
    let used = referenced(mesh);
    if used.iter().all(|&u| u) {
        return;
    }
    let mut positions = out.positions.to_vec();
    let mut moved_any = false;
    let nonzero = |d: [f32; 3]| d.iter().any(|&c| c.to_bits() != 0);
    for (v, &is_used) in used.iter().enumerate() {
        if !is_used && nonzero(displacements[v]) {
            positions[v] = (Vec3::from(positions[v]) + Vec3::from(displacements[v])).to_array();
            moved_any = true;
        }
    }
    if !moved_any {
        return;
    }
    out.positions = positions.into();
    if update_rest
        && let Some(attr) = out.attributes.get_mut("rest")
        && attr.level == Level::Point
        && attr.width == 3
        && let Values::F32(values) = &mut attr.values
    {
        let mut next = values.to_vec();
        for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if !used[v] && nonzero(displacements[v]) {
                *chunk = (Vec3::from(*chunk) + Vec3::from(displacements[v])).to_array();
            }
        }
        *values = next.into();
    }
}

pub(super) fn audit_conformed(
    out: &Mesh,
    shells: &[Vec<usize>],
    is_contact: &[bool],
    offsets: &[f64],
    support: &SupportSurface<'_>,
) -> AuditStats {
    let mut max_err = 0.0_f64;
    let mut sum_err = 0.0_f64;
    let mut contact_count = 0_u32;
    let mut penetrating = 0_usize;

    for &global in shells.iter().flatten() {
        let point = Vec3::from(out.positions[global]).as_dvec3();
        if is_contact[global] {
            let (hit, face_n) = support.projector.oriented(out.positions[global]);
            let foot = Vec3::from(hit.point).as_dvec3();
            let n_smooth = support.smooth_normal_at(&hit, face_n);
            let actual = hit
                .signed_distance
                .map_or_else(|| (point - foot).dot(n_smooth), f64::from);
            let err = (actual - offsets[global]).abs();
            max_err = max_err.max(err);
            sum_err += err;
            contact_count += 1;
        }
        if let Some((signed, _, _)) = support.signed_clearance(point)
            && signed < -PENETRATION_EPS
        {
            penetrating += 1;
        }
    }
    let mean_err = if contact_count > 0 {
        sum_err / f64::from(contact_count)
    } else {
        0.0
    };

    let out_surf = intersect_surface(&out.positions, &out.indices);
    let sup_surf = intersect_surface(&support.mesh.positions, &support.selected_tris);
    let out_polys = out.triangle_polygons();
    let out_face_ids = out.face_keys();
    let sup_polys = support.mesh.triangle_polygons();
    let sup_face_ids = support.mesh.face_keys();

    let mut sup_crossings = BTreeSet::new();
    let mut self_crossings = BTreeSet::new();
    if let Some(a) = &out_surf {
        if let Some(b) = &sup_surf {
            let hits = intersecting_faces(a, b, 0.0);
            for [ti, tj] in hits.crossing {
                let fa = out_face_ids[out_polys[ti as usize] as usize];
                let orig_sup = support
                    .selected_face_map
                    .as_ref()
                    .map_or(tj, |faces| faces[tj as usize]);
                let fb = sup_face_ids[sup_polys[orig_sup as usize] as usize];
                sup_crossings.insert([fa, fb]);
            }
        }
        let self_hits = self_intersecting_faces(a, 0.0);
        for [ti, tj] in self_hits.crossing {
            let fa = out_face_ids[out_polys[ti as usize] as usize];
            let fb = out_face_ids[out_polys[tj as usize] as usize];
            if fa != fb {
                self_crossings.insert([fa.min(fb), fa.max(fb)]);
            }
        }
    }

    let min_gap_m = if sup_crossings.is_empty() && !out.indices.is_empty() {
        let a_pts: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let b_pts: Vec<DVec3> = support
            .mesh
            .positions
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3())
            .collect();
        surface_gap(&a_pts, &out.indices, &b_pts, &support.selected_tris)
    } else {
        None
    };

    AuditStats {
        max_contact_error_m: max_err,
        mean_contact_error_m: mean_err,
        penetrating,
        support_crossing_face_ids: sup_crossings.into_iter().collect(),
        self_crossing_face_ids: self_crossings.into_iter().collect(),
        min_gap_m,
    }
}

pub(super) fn assemble_report(
    opts: Options,
    summary: MoveSummary,
    mesh_report: MeshReport,
    audit: AuditStats,
) -> ConformReport {
    let mut warnings = mesh_report.warnings;
    if !summary.unbound_component_ids.is_empty() {
        warnings.push(format!(
            "surface_conform left {} disconnected component(s) without contacts",
            summary.unbound_component_ids.len()
        ));
    }
    if audit.penetrating > 0 {
        warnings.push(format!(
            "surface_conform left {} vertex(es) behind support",
            audit.penetrating
        ));
    }
    if !audit.support_crossing_face_ids.is_empty() {
        warnings.push(format!(
            "surface_conform has {} face pair(s) crossing support",
            audit.support_crossing_face_ids.len()
        ));
    }
    if !audit.self_crossing_face_ids.is_empty() {
        warnings.push(format!(
            "surface_conform has {} self-crossing face pair(s)",
            audit.self_crossing_face_ids.len()
        ));
    }
    ConformReport {
        falloff: opts.falloff,
        contact_points: summary.contact_points,
        moved: summary.moved,
        peak_move_m: summary.peak_move_m,
        max_contact_error_m: audit.max_contact_error_m,
        mean_contact_error_m: audit.mean_contact_error_m,
        clearance_rounds: summary.clearance_rounds,
        clearance_pins: summary.clearance_pins,
        penetrating: audit.penetrating,
        support_crossings: audit.support_crossing_face_ids.len(),
        support_crossing_face_ids: audit.support_crossing_face_ids,
        self_crossings: audit.self_crossing_face_ids.len(),
        self_crossing_face_ids: audit.self_crossing_face_ids,
        min_gap_m: audit.min_gap_m,
        unbound_component_ids: summary.unbound_component_ids,
        folds: mesh_report.folds,
        unclosed: mesh_report.unclosed,
        warnings,
    }
}
