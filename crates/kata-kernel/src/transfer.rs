//! Same-topology deformation transfer via per-triangle deformation gradients and Poisson normal equations.

use std::collections::{BTreeMap, VecDeque};

use glam::{DMat3, DVec3, Vec3};
use serde::Serialize;

use crate::field::Similarity;
use kata_lib::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_lib::linalg::polar_rotation;

const DEG_REL_TOL: f64 = 1e-12;
const DEG_ABS_TOL: f64 = 1e-14;
const STATIC_REL_TOL: f64 = 1e-7;
const CONTACT_CLOSE_RATIO: f64 = 0.25;
const CONTACT_ZERO_RATIO: f64 = 1e-5;
const CONTACT_REST_EPS: f64 = 1e-12;

/// Solver options for [`transfer_morphs`].
#[derive(Clone, Copy, Debug)]
pub struct TransferOptions {
    pub regularization: f64,
    pub zero_threshold: f64,
}

impl Default for TransferOptions {
    fn default() -> Self {
        Self {
            regularization: 1e-6,
            zero_threshold: 1e-7,
        }
    }
}

/// Summary diagnostics returned by [`transfer_morphs`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct TransferReport {
    pub morph_count: usize,
    pub max_residual: f64,
    pub degenerate_triangles: usize,
    pub anchor_count: usize,
    pub max_contact_gap: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

struct PreparedTriangle {
    verts: [usize; 3],
    area_t: f64,
    n_s: DVec3,
    v_s_inv: DMat3,
    rot: DMat3,
    grad_t: [DVec3; 3],
}

struct FloatingComponent {
    vertices: Vec<usize>,
    similarity_linear: DMat3,
}

struct ActiveContact {
    a: usize,
    b: usize,
    desired_rel_delta: DVec3,
    target_gap: DVec3,
}

struct TargetSystem {
    n_verts: usize,
    triangles: Vec<PreparedTriangle>,
    degenerate_triangles: usize,
    base_edges: Vec<(usize, usize, f64)>,
    reg_diag: Vec<f64>,
    active: Vec<bool>,
    real_pinned: Vec<bool>,
    v_max: Vec<f64>,
    free_verts: Vec<usize>,
    base_lap: FreeLaplacian,
    floating: Vec<FloatingComponent>,
    anchor_count: usize,
}

fn validate_inputs(
    source_positions: &[[f32; 3]],
    target_positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    source_morphs: &[&[[f32; 3]]],
    anchor_rows: Option<&[usize]>,
    contact_pairs: &[[usize; 2]],
    opts: TransferOptions,
) -> Result<(), String> {
    let n = source_positions.len();
    if n == 0 || triangles.is_empty() {
        return Err("transfer_morphs requires non-empty vertices and triangles".into());
    }
    if target_positions.len() != n {
        return Err(format!(
            "source has {n} vertices but target has {}; transfer_morphs requires identical topology",
            target_positions.len()
        ));
    }
    if !opts.regularization.is_finite() || opts.regularization < 0.0 {
        return Err(format!(
            "regularization must be finite and non-negative, got {}",
            opts.regularization
        ));
    }
    if !opts.zero_threshold.is_finite() || opts.zero_threshold < 0.0 {
        return Err(format!(
            "zero_threshold must be finite and non-negative, got {}",
            opts.zero_threshold
        ));
    }
    if source_positions.iter().any(|&p| !Vec3::from(p).is_finite()) {
        return Err("source_positions contains non-finite coordinates".into());
    }
    if target_positions.iter().any(|&p| !Vec3::from(p).is_finite()) {
        return Err("target_positions contains non-finite coordinates".into());
    }
    if let Some(&bad) = triangles.as_flattened().iter().find(|&&idx| idx as usize >= n) {
        return Err(format!("triangle vertex index {bad} out of range for {n} vertices"));
    }
    for (idx, morph) in source_morphs.iter().enumerate() {
        if morph.len() != n {
            return Err(format!("source morph {idx} has {} rows; expected {n}", morph.len()));
        }
        if morph.iter().any(|&d| !Vec3::from(d).is_finite()) {
            return Err(format!("source morph {idx} contains non-finite deltas"));
        }
    }
    if let Some(anchors) = anchor_rows
        && let Some(&bad) = anchors.iter().find(|&&row| row >= n)
    {
        return Err(format!("anchor index {bad} out of range for {n} vertices"));
    }
    for (idx, &[a, b]) in contact_pairs.iter().enumerate() {
        if a >= n || b >= n {
            return Err(format!("contact_pairs[{idx}] ({a}, {b}) out of range for {n} vertices"));
        }
        if a == b {
            return Err(format!("contact_pairs[{idx}] endpoints must be distinct, got {a}"));
        }
    }
    Ok(())
}

/// Per-morph transferred vertex deltas `(M, V, 3)`.
pub type TransferredMorphs = Vec<Vec<[f32; 3]>>;

struct PreparedMesh {
    triangles: Vec<PreparedTriangle>,
    degenerate_triangles: usize,
    base_edges: Vec<(usize, usize, f64)>,
    vertex_area: Vec<f64>,
    active: Vec<bool>,
}

fn prepare_triangles(source: &[DVec3], target: &[DVec3], triangles: &[[u32; 3]]) -> PreparedMesh {
    let n_verts = source.len();
    let mut prepared = Vec::with_capacity(triangles.len());
    let mut degenerate_triangles = 0_usize;
    let mut edge_weights: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut vertex_area = vec![0.0_f64; n_verts];
    let mut active = vec![false; n_verts];

    for &[ia, ib, ic] in triangles {
        let (v0, v1, v2) = (ia as usize, ib as usize, ic as usize);
        let e1_s = source[v1] - source[v0];
        let e2_s = source[v2] - source[v0];
        let cross_s = e1_s.cross(e2_s);
        let area2_s = cross_s.length();
        let scale_s = e1_s.length_squared().max(e2_s.length_squared());

        let e1_t = target[v1] - target[v0];
        let e2_t = target[v2] - target[v0];
        let cross_t = e1_t.cross(e2_t);
        let area2_t = cross_t.length();
        let scale_t = e1_t.length_squared().max(e2_t.length_squared());

        if area2_s <= DEG_REL_TOL * scale_s
            || area2_s <= DEG_ABS_TOL
            || area2_t <= DEG_REL_TOL * scale_t
            || area2_t <= DEG_ABS_TOL
        {
            degenerate_triangles += 1;
            continue;
        }

        let n_s = cross_s / area2_s;
        let n_t = cross_t / area2_t;
        let tri_area = 0.5 * area2_t;
        let v_s = DMat3::from_cols(e1_s, e2_s, n_s);
        let v_s_inv = v_s.inverse();

        // Scale the virtual normal by sqrt(2 * area) so uniform scaling gives f_st = s * R
        // and axis-aligned stretch gives symmetric f_st with zero spurious in-plane twist.
        let len_s = area2_s.sqrt();
        let len_t = area2_t.sqrt();
        let src_frame = DMat3::from_cols(e1_s, e2_s, n_s * len_s);
        let dst_frame = DMat3::from_cols(e1_t, e2_t, n_t * len_t);
        let rot = polar_rotation(dst_frame * src_frame.inverse());

        let grad_t = [
            n_t.cross(target[v2] - target[v1]) / area2_t,
            n_t.cross(target[v0] - target[v2]) / area2_t,
            n_t.cross(target[v1] - target[v0]) / area2_t,
        ];

        let tri_verts = [v0, v1, v2];
        for (la, lb) in [(0, 1), (1, 2), (2, 0)] {
            let (u, v) = (tri_verts[la], tri_verts[lb]);
            let key = if u < v { (u, v) } else { (v, u) };
            let weight = -tri_area * grad_t[la].dot(grad_t[lb]);
            *edge_weights.entry(key).or_insert(0.0) += weight;
        }

        let third_area = tri_area / 3.0;
        for vert in [v0, v1, v2] {
            vertex_area[vert] += third_area;
            active[vert] = true;
        }

        prepared.push(PreparedTriangle {
            verts: [v0, v1, v2],
            area_t: tri_area,
            n_s,
            v_s_inv,
            rot,
            grad_t,
        });
    }

    let base_edges: Vec<(usize, usize, f64)> = edge_weights.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    PreparedMesh {
        triangles: prepared,
        degenerate_triangles,
        base_edges,
        vertex_area,
        active,
    }
}

fn active_components(n: usize, triangles: &[PreparedTriangle], active: &[bool]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for tri in triangles {
        let [i, j, k] = tri.verts;
        adj[i].extend([j, k]);
        adj[j].extend([i, k]);
        adj[k].extend([i, j]);
    }
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n {
        if !active[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

fn build_target_system(
    source: &[DVec3],
    target: &[DVec3],
    triangles: &[[u32; 3]],
    source_morphs: &[&[[f32; 3]]],
    anchor_rows: Option<&[usize]>,
    regularization: f64,
) -> TargetSystem {
    let n = source.len();
    let PreparedMesh {
        triangles: prepared,
        degenerate_triangles,
        base_edges,
        vertex_area,
        active,
    } = prepare_triangles(source, target, triangles);

    let mut v_max = vec![0.0_f64; n];
    let mut global_max = 0.0_f64;
    for morph in source_morphs {
        for (v, &d) in morph.iter().enumerate() {
            let mag = Vec3::from(d).as_dvec3().length();
            if mag > v_max[v] {
                v_max[v] = mag;
            }
            if mag > global_max {
                global_max = mag;
            }
        }
    }

    let mut real_pinned: Vec<bool> = active.iter().map(|&used| !used).collect();
    if let Some(anchors) = anchor_rows {
        for &row in anchors {
            real_pinned[row] = true;
        }
    } else if global_max > 0.0 {
        let static_eps = STATIC_REL_TOL * global_max;
        for (v, &mag) in v_max.iter().enumerate() {
            if mag <= static_eps {
                real_pinned[v] = true;
            }
        }
    }

    let mut base_pinned = real_pinned.clone();
    let components = active_components(n, &prepared, &active);
    let mut floating = Vec::new();
    for comp in components {
        if comp.iter().any(|&v| real_pinned[v]) {
            continue;
        }
        // Gauge-pin one deterministic vertex for well-conditioned PCG, then restore
        // the component's similarity-transformed mean translation after the solve.
        let gauge = comp
            .iter()
            .copied()
            .min_by(|&a, &b| v_max[a].total_cmp(&v_max[b]).then_with(|| a.cmp(&b)))
            .expect("component is non-empty");
        base_pinned[gauge] = true;
        floating.push(fit_floating_component(comp, source, target));
    }

    let anchor_count = (0..n).filter(|&v| active[v] && real_pinned[v]).count();
    let total_area: f64 = vertex_area.iter().sum();
    let inv_total_area = if total_area > 0.0 { total_area.recip() } else { 0.0 };
    let reg_diag: Vec<f64> = vertex_area
        .iter()
        .map(|&a| regularization * a * inv_total_area)
        .collect();

    let mut free_of = vec![None; n];
    let mut free_verts = Vec::with_capacity(n);
    for (v, &is_pinned) in base_pinned.iter().enumerate() {
        if !is_pinned {
            free_of[v] = Some(free_verts.len());
            free_verts.push(v);
        }
    }
    let shift: Vec<f64> = free_verts.iter().map(|&v| reg_diag[v]).collect();
    let shift_opt = (regularization > 0.0).then_some(shift.as_slice());
    let base_lap = FreeLaplacian::build_signed(&base_edges, &free_of, free_verts.len(), shift_opt);

    TargetSystem {
        n_verts: n,
        triangles: prepared,
        degenerate_triangles,
        base_edges,
        reg_diag,
        active,
        real_pinned,
        v_max,
        free_verts,
        base_lap,
        floating,
        anchor_count,
    }
}

fn fit_floating_component(vertices: Vec<usize>, source: &[DVec3], target: &[DVec3]) -> FloatingComponent {
    let samples: Vec<(Vec3, Vec3)> = vertices
        .iter()
        .map(|&v| {
            let s = source[v].as_vec3();
            let t = target[v].as_vec3();
            (s, t - s)
        })
        .collect();
    let similarity_linear = Similarity::fit(&samples).map_or(DMat3::IDENTITY, |sim| sim.matrix());
    FloatingComponent {
        vertices,
        similarity_linear,
    }
}

fn assemble_rhs(system: &TargetSystem, source: &[DVec3], morph: &[[f32; 3]], rhs: &mut [DVec3]) {
    rhs.fill(DVec3::ZERO);
    for tri in &system.triangles {
        let [i, j, k] = tri.verts;
        let di = source[i] + Vec3::from(morph[i]).as_dvec3();
        let dj = source[j] + Vec3::from(morph[j]).as_dvec3();
        let dk = source[k] + Vec3::from(morph[k]).as_dvec3();
        let de1 = dj - di;
        let de2 = dk - di;
        let dn = de1.cross(de2).try_normalize().unwrap_or(tri.n_s);

        let j_s = DMat3::from_cols(de1, de2, dn) * tri.v_s_inv;
        let delta_j = tri.rot * (j_s - DMat3::IDENTITY) * tri.rot.transpose();

        for (local, &v) in tri.verts.iter().enumerate() {
            rhs[v] += (delta_j * tri.grad_t[local]) * tri.area_t;
        }
    }
}

fn collect_active_contacts(
    source: &[DVec3],
    target: &[DVec3],
    morph: &[[f32; 3]],
    contact_pairs: &[[usize; 2]],
) -> Vec<ActiveContact> {
    let mut active = Vec::new();
    for &[a, b] in contact_pairs {
        let g_s = source[b] - source[a];
        let d0 = g_s.length();
        if d0 <= CONTACT_REST_EPS {
            continue;
        }
        let dg_s = (source[b] + Vec3::from(morph[b]).as_dvec3()) - (source[a] + Vec3::from(morph[a]).as_dvec3());
        let d1 = dg_s.length();
        if d1 >= CONTACT_CLOSE_RATIO * d0 {
            continue;
        }
        let g_t = target[b] - target[a];
        let target_gap = if d1 <= CONTACT_ZERO_RATIO * d0 {
            DVec3::ZERO
        } else {
            g_t * (d1 / d0)
        };
        active.push(ActiveContact {
            a,
            b,
            desired_rel_delta: target_gap - g_t,
            target_gap,
        });
    }
    active
}

struct ContactClusters {
    root_of: Vec<usize>,
    offset: Vec<DVec3>,
    fixed_root: Vec<Option<DVec3>>,
    members: Vec<Vec<usize>>,
    applied: Vec<usize>,
}

fn build_contact_clusters(system: &TargetSystem, contacts: &[ActiveContact]) -> ContactClusters {
    let n = system.n_verts;
    let mut root_of: Vec<usize> = (0..n).collect();
    let mut offset = vec![DVec3::ZERO; n];
    let mut fixed_root: Vec<Option<DVec3>> = system.real_pinned.iter().map(|&p| p.then_some(DVec3::ZERO)).collect();
    let mut members: Vec<Vec<usize>> = (0..n).map(|u| vec![u]).collect();
    let mut applied = Vec::with_capacity(contacts.len());

    for (idx, c) in contacts.iter().enumerate() {
        let ra = root_of[c.a];
        let rb = root_of[c.b];
        if ra == rb {
            continue;
        }
        // Never merge two distinct real-pinned clusters so explicit anchors stay strictly fixed at 0.
        if fixed_root[ra].is_some() && fixed_root[rb].is_some() {
            continue;
        }
        // Enforce x[b] - x[a] = desired_rel_delta while preserving each member's internal cluster offset.
        let shift = (offset[c.a] + c.desired_rel_delta) - offset[c.b];
        let moved_members = std::mem::take(&mut members[rb]);
        for u in moved_members {
            root_of[u] = ra;
            offset[u] += shift;
            members[ra].push(u);
        }
        if let Some(val_b) = fixed_root[rb].take() {
            fixed_root[ra] = Some(val_b - shift);
        }
        applied.push(idx);
    }

    ContactClusters {
        root_of,
        offset,
        fixed_root,
        members,
        applied,
    }
}

fn gauge_merged_components(
    system: &TargetSystem,
    source: &[DVec3],
    target: &[DVec3],
    clusters: &mut ContactClusters,
) -> Vec<FloatingComponent> {
    let n = system.n_verts;
    let mut super_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v, _) in &system.base_edges {
        let ru = clusters.root_of[u];
        let rv = clusters.root_of[v];
        if ru != rv {
            super_adj[ru].push(rv);
            super_adj[rv].push(ru);
        }
    }
    let mut active_root = vec![false; n];
    for (u, &used) in system.active.iter().enumerate() {
        if used {
            active_root[clusters.root_of[u]] = true;
        }
    }

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut floating = Vec::new();
    for start in 0..n {
        if !active_root[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp_roots = Vec::new();
        while let Some(r) = queue.pop_front() {
            comp_roots.push(r);
            for &nbr in &super_adj[r] {
                if active_root[nbr] && !visited[nbr] {
                    visited[nbr] = true;
                    queue.push_back(nbr);
                }
            }
        }
        if comp_roots.iter().any(|&r| clusters.fixed_root[r].is_some()) {
            continue;
        }
        let gauge_root = comp_roots
            .iter()
            .copied()
            .min_by(|&a, &b| system.v_max[a].total_cmp(&system.v_max[b]).then_with(|| a.cmp(&b)))
            .expect("component is non-empty");
        clusters.fixed_root[gauge_root] = Some(DVec3::ZERO);

        let mut comp_verts: Vec<usize> = comp_roots
            .iter()
            .flat_map(|&r| clusters.members[r].iter().copied())
            .filter(|&v| system.active[v])
            .collect();
        comp_verts.sort_unstable();
        floating.push(fit_floating_component(comp_verts, source, target));
    }
    floating
}

fn solve_with_contacts(
    system: &TargetSystem,
    source: &[DVec3],
    target: &[DVec3],
    rhs_all: &[DVec3],
    contacts: &[ActiveContact],
) -> (Vec<DVec3>, f64, Vec<FloatingComponent>, Vec<usize>) {
    let n = system.n_verts;
    let mut clusters = build_contact_clusters(system, contacts);
    let floating = gauge_merged_components(system, source, target, &mut clusters);

    let mut super_free_of = vec![None; n];
    let mut super_free_roots = Vec::new();
    for r in 0..n {
        if clusters.root_of[r] == r && clusters.fixed_root[r].is_none() {
            super_free_of[r] = Some(super_free_roots.len());
            super_free_roots.push(r);
        }
    }
    let n_free = super_free_roots.len();
    let mut super_edges: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut super_reg = vec![0.0_f64; n_free];
    let mut super_rhs = vec![DVec3::ZERO; n_free];

    for u in 0..n {
        let r = clusters.root_of[u];
        if let Some(fi) = super_free_of[r] {
            super_rhs[fi] += rhs_all[u] - clusters.offset[u] * system.reg_diag[u];
            super_reg[fi] += system.reg_diag[u];
        }
    }

    let mut boundary_vals = vec![DVec3::ZERO; n];
    for r in 0..n {
        if let Some(val) = clusters.fixed_root[r] {
            boundary_vals[r] = val;
        }
    }

    for &(u, v, w) in &system.base_edges {
        let ru = clusters.root_of[u];
        let rv = clusters.root_of[v];
        if ru == rv {
            continue;
        }
        let key = if ru < rv { (ru, rv) } else { (rv, ru) };
        *super_edges.entry(key).or_insert(0.0) += w;
        let diff_c = clusters.offset[u] - clusters.offset[v];
        if let Some(fu) = super_free_of[ru] {
            super_rhs[fu] -= diff_c * w;
        }
        if let Some(fv) = super_free_of[rv] {
            super_rhs[fv] += diff_c * w;
        }
    }

    let contracted_edges: Vec<(usize, usize, f64)> = super_edges.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    let lap = FreeLaplacian::build_signed(&contracted_edges, &super_free_of, n_free, Some(&super_reg));
    let boundary_rhs = lap.rhs_from_boundary(&boundary_vals);
    for (slot, b) in super_rhs.iter_mut().zip(boundary_rhs) {
        *slot += b;
    }

    let mut sol_free = vec![DVec3::ZERO; n_free];
    let mut scratch = Vec3PcgScratch::new(n_free);
    let stats = lap.solve_pcg_vec3(&super_rhs, &mut sol_free, &mut scratch);

    let mut x = vec![DVec3::ZERO; n];
    for u in 0..n {
        let r = clusters.root_of[u];
        let xr = super_free_of[r].map_or_else(|| clusters.fixed_root[r].unwrap_or(DVec3::ZERO), |fi| sol_free[fi]);
        x[u] = xr + clusters.offset[u];
    }
    (x, stats.rel_residual, floating, clusters.applied)
}

fn restore_floating_means(floating: &[FloatingComponent], morph: &[[f32; 3]], x: &mut [DVec3]) {
    for comp in floating {
        #[allow(clippy::cast_precision_loss)]
        let inv_len = (comp.vertices.len() as f64).recip();
        let mean_src = comp
            .vertices
            .iter()
            .map(|&v| Vec3::from(morph[v]).as_dvec3())
            .sum::<DVec3>()
            * inv_len;
        let mean_sol = comp.vertices.iter().map(|&v| x[v]).sum::<DVec3>() * inv_len;
        let shift = comp.similarity_linear * mean_src - mean_sol;
        for &v in &comp.vertices {
            x[v] += shift;
        }
    }
}

/// Transfer same-topology vertex morph deltas from `source_positions` onto `target_positions`.
///
/// Precomputes the target Poisson system once across all morphs. Optional `anchor_rows` pin
/// specific vertices to zero displacement; when omitted, globally static vertices are anchored
/// automatically per connected component. Optional `contact_pairs` enforce proportional gap
/// closure on morphs that close the paired vertices.
pub fn transfer_morphs(
    source_positions: &[[f32; 3]],
    target_positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    source_morphs: &[&[[f32; 3]]],
    anchor_rows: Option<&[usize]>,
    contact_pairs: &[[usize; 2]],
    opts: TransferOptions,
) -> Result<(TransferredMorphs, TransferReport), String> {
    validate_inputs(
        source_positions,
        target_positions,
        triangles,
        source_morphs,
        anchor_rows,
        contact_pairs,
        opts,
    )?;

    let source: Vec<DVec3> = source_positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let target: Vec<DVec3> = target_positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let system = build_target_system(
        &source,
        &target,
        triangles,
        source_morphs,
        anchor_rows,
        opts.regularization,
    );

    let mut report = TransferReport {
        morph_count: source_morphs.len(),
        degenerate_triangles: system.degenerate_triangles,
        anchor_count: system.anchor_count,
        ..TransferReport::default()
    };
    if system.triangles.is_empty() {
        return Err("all triangles are degenerate in source or target".into());
    }
    if source_morphs.is_empty() {
        return Ok((Vec::new(), report));
    }

    let n_free = system.free_verts.len();
    let mut rhs_all = vec![DVec3::ZERO; system.n_verts];
    let mut rhs_free = vec![DVec3::ZERO; n_free];
    let mut sol_free = vec![DVec3::ZERO; n_free];
    let mut scratch = Vec3PcgScratch::new(n_free);
    let mut results = Vec::with_capacity(source_morphs.len());

    for morph in source_morphs {
        if morph.iter().all(|&d| Vec3::from(d) == Vec3::ZERO) {
            results.push(vec![[0.0; 3]; system.n_verts]);
            continue;
        }
        assemble_rhs(&system, &source, morph, &mut rhs_all);
        let active_contacts = collect_active_contacts(&source, &target, morph, contact_pairs);

        let (mut x, residual, contact_floating, applied_contacts) = if active_contacts.is_empty() {
            for (fi, &v) in system.free_verts.iter().enumerate() {
                rhs_free[fi] = rhs_all[v];
            }
            let stats = system.base_lap.solve_pcg_vec3(&rhs_free, &mut sol_free, &mut scratch);
            let mut full = vec![DVec3::ZERO; system.n_verts];
            for (fi, &v) in system.free_verts.iter().enumerate() {
                full[v] = sol_free[fi];
            }
            (full, stats.rel_residual, None, Vec::new())
        } else {
            let (full, res, floating, applied) =
                solve_with_contacts(&system, &source, &target, &rhs_all, &active_contacts);
            (full, res, Some(floating), applied)
        };

        let floating = contact_floating.as_deref().unwrap_or(&system.floating);
        restore_floating_means(floating, morph, &mut x);

        for idx in applied_contacts {
            let c = &active_contacts[idx];
            let actual_gap = (target[c.b] + x[c.b]) - (target[c.a] + x[c.a]);
            let gap_err = (actual_gap - c.target_gap).length();
            if gap_err > report.max_contact_gap {
                report.max_contact_gap = gap_err;
            }
        }
        if residual > report.max_residual {
            report.max_residual = residual;
        }

        let out_morph: Vec<[f32; 3]> = x
            .into_iter()
            .map(|d| {
                if d.length() <= opts.zero_threshold {
                    [0.0; 3]
                } else {
                    d.as_vec3().to_array()
                }
            })
            .collect();
        results.push(out_morph);
    }

    if report.degenerate_triangles > 0 {
        report.warnings.push(format!(
            "skipped {} degenerate triangle(s) during deformation transfer",
            report.degenerate_triangles
        ));
    }
    Ok((results, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn grid_mesh(nx: usize, ny: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pts = Vec::with_capacity(nx * ny);
        for r in 0..ny {
            for c in 0..nx {
                #[allow(clippy::cast_precision_loss)]
                let x = c as f32 / (nx - 1) as f32 - 0.5;
                #[allow(clippy::cast_precision_loss)]
                let y = r as f32 / (ny - 1) as f32 - 0.5;
                let z = 0.15 * y.mul_add(-y, x.mul_add(-x, 1.0));
                pts.push([x, y, z]);
            }
        }
        let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        for r in 0..(ny - 1) {
            for c in 0..(nx - 1) {
                let a = u32::try_from(r * nx + c).expect("u32");
                let b = a + 1;
                let d = a + u32::try_from(nx).expect("u32");
                let e = d + 1;
                tris.push([a, b, e]);
                tris.push([a, e, d]);
            }
        }
        (pts, tris)
    }

    fn dome_morph(pts: &[[f32; 3]]) -> Vec<[f32; 3]> {
        pts.iter()
            .map(|&[x, y, _]| {
                let r2 = y.mul_add(y, x * x);
                if r2 >= 0.16 {
                    [0.0; 3]
                } else {
                    let w = (1.0 - r2 / 0.16).powi(2);
                    [0.02 * w * x, 0.04 * w, 0.08 * w]
                }
            })
            .collect()
    }

    #[test]
    fn identity_transfer_reproduces_exact_source_morphs() {
        let (pts, tris) = grid_mesh(9, 9);
        let morph = dome_morph(&pts);
        let (out, report) = transfer_morphs(&pts, &pts, &tris, &[&morph], None, &[], TransferOptions::default())
            .expect("identity transfer");
        assert_eq!(report.morph_count, 1);
        assert_eq!(report.degenerate_triangles, 0);
        assert!(report.max_residual < 1e-8, "res = {}", report.max_residual);
        let max_err = out[0]
            .iter()
            .zip(&morph)
            .map(|(&a, &b)| Vec3::from(a).distance(Vec3::from(b)))
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "max_err = {max_err}");
    }

    #[test]
    fn uniform_scale_and_rotation_equivariance() {
        let (src, tris) = grid_mesh(9, 9);
        let morph = dome_morph(&src);
        let rot = Quat::from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 0.95);
        let scale = 2.25_f32;
        let shift = Vec3::new(1.5, -0.7, 0.4);
        let dst: Vec<[f32; 3]> = src
            .iter()
            .map(|&p| (rot * (Vec3::from(p) * scale) + shift).to_array())
            .collect();

        let (out, report) = transfer_morphs(&src, &dst, &tris, &[&morph], None, &[], TransferOptions::default())
            .expect("similarity transfer");
        assert!(report.max_residual < 1e-8);
        let max_err = out[0]
            .iter()
            .zip(&morph)
            .map(|(&got, &m)| {
                let expected = rot * (Vec3::from(m) * scale);
                Vec3::from(got).distance(expected)
            })
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "max_err = {max_err}");
    }

    #[test]
    fn floating_component_without_static_vertices_preserves_rotation_and_translation() {
        let (src, tris) = grid_mesh(5, 5);
        let morph: Vec<[f32; 3]> = src
            .iter()
            .map(|&[x, y, z]| {
                [
                    0.05_f32.mul_add(x, 0.1),
                    0.02_f32.mul_add(y, -0.05),
                    0.03_f32.mul_add(z, 0.08),
                ]
            })
            .collect();
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_3);
        let scale = 1.5_f32;
        let dst: Vec<[f32; 3]> = src
            .iter()
            .map(|&p| (rot * (Vec3::from(p) * scale)).to_array())
            .collect();

        let (out, report) = transfer_morphs(&src, &dst, &tris, &[&morph], None, &[], TransferOptions::default())
            .expect("floating transfer");
        assert!(report.max_residual < 1e-8);
        let max_err = out[0]
            .iter()
            .zip(&morph)
            .map(|(&got, &m)| Vec3::from(got).distance(rot * (Vec3::from(m) * scale)))
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "max_err = {max_err}");
    }

    #[test]
    fn contact_pairs_close_enlarged_target_gap_without_affecting_opening_morph() {
        // Two strips separated by a horizontal slit along y = 0.
        let mut src = Vec::new();
        let mut dst = Vec::new();
        let mut tris = Vec::new();
        let cols = 5_usize;
        // Upper strip rows 0..3 (row 0 is slit upper edge at y = +0.05 on src, +0.12 on dst)
        for r in 0..3_usize {
            for c in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let x = c as f32 * 0.1;
                #[allow(clippy::cast_precision_loss)]
                let y_s = (r as f32).mul_add(0.1, 0.05);
                #[allow(clippy::cast_precision_loss)]
                let y_t = (r as f32).mul_add(0.1, 0.12);
                src.push([x, y_s, 0.0]);
                dst.push([x, y_t, 0.0]);
            }
        }
        // Lower strip rows 0..3 (row 0 is slit lower edge at y = -0.05 on src, -0.12 on dst)
        let base_lo = src.len();
        for r in 0..3_usize {
            for c in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let x = c as f32 * 0.1;
                #[allow(clippy::cast_precision_loss)]
                let y_s = (r as f32).mul_add(-0.1, -0.05);
                #[allow(clippy::cast_precision_loss)]
                let y_t = (r as f32).mul_add(-0.1, -0.12);
                src.push([x, y_s, 0.0]);
                dst.push([x, y_t, 0.0]);
            }
        }
        for offset in [0_usize, base_lo] {
            for r in 0..2_usize {
                for c in 0..(cols - 1) {
                    let a = u32::try_from(offset + r * cols + c).expect("u32");
                    let b = a + 1;
                    let d = a + u32::try_from(cols).expect("u32");
                    let e = d + 1;
                    tris.push([a, b, e]);
                    tris.push([a, e, d]);
                }
            }
        }

        // Outer edges pinned; inner slit edges close completely on morph 0 and open wider on morph 1.
        let mut anchors = Vec::new();
        for c in 0..cols {
            anchors.push(2 * cols + c);
            anchors.push(base_lo + 2 * cols + c);
        }
        let pairs: Vec<[usize; 2]> = (0..cols).map(|c| [c, base_lo + c]).collect();

        let mut close_morph = vec![[0.0_f32; 3]; src.len()];
        let mut open_morph = vec![[0.0_f32; 3]; src.len()];
        for r in 0..2_usize {
            #[allow(clippy::cast_precision_loss)]
            let w = 0.5_f32.mul_add(-(r as f32), 1.0);
            for c in 0..cols {
                close_morph[r * cols + c] = [0.0, -0.05 * w, 0.0];
                close_morph[base_lo + r * cols + c] = [0.0, 0.05 * w, 0.0];
                open_morph[r * cols + c] = [0.0, 0.03 * w, 0.0];
                open_morph[base_lo + r * cols + c] = [0.0, -0.03 * w, 0.0];
            }
        }

        let (out, report) = transfer_morphs(
            &src,
            &dst,
            &tris,
            &[&close_morph, &open_morph],
            Some(&anchors),
            &pairs,
            TransferOptions::default(),
        )
        .expect("contact transfer");

        assert!(report.max_contact_gap < 1e-6, "gap = {}", report.max_contact_gap);
        for &[u, l] in &pairs {
            let p_u = Vec3::from(dst[u]) + Vec3::from(out[0][u]);
            let p_l = Vec3::from(dst[l]) + Vec3::from(out[0][l]);
            assert!(p_u.distance(p_l) < 1e-5, "closing pair gap = {}", p_u.distance(p_l));
            // Opening morph must remain open (wider than target rest gap 0.24).
            let o_u = Vec3::from(dst[u]) + Vec3::from(out[1][u]);
            let o_l = Vec3::from(dst[l]) + Vec3::from(out[1][l]);
            assert!(o_u.distance(o_l) > 0.25, "opening gap = {}", o_u.distance(o_l));
        }
    }

    #[test]
    fn skips_degenerate_triangles_and_batches_many_morphs() {
        let (mut pts, mut tris) = grid_mesh(6, 6);
        // Append one degenerate zero-area triangle reusing existing vertices.
        tris.push([0, 0, 1]);
        let base_morph = dome_morph(&pts);
        let morphs: Vec<Vec<[f32; 3]>> = (1..=64)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let s = k as f32 / 64.0;
                base_morph.iter().map(|&[x, y, z]| [x * s, y * s, z * s]).collect()
            })
            .collect();
        let refs: Vec<&[[f32; 3]]> = morphs.iter().map(Vec::as_slice).collect();
        // Anisotropically stretch target.
        let dst: Vec<[f32; 3]> = pts.iter().map(|&[x, y, z]| [x * 1.4, y * 0.8, z * 1.1]).collect();
        let (out, report) =
            transfer_morphs(&pts, &dst, &tris, &refs, None, &[], TransferOptions::default()).expect("batch");
        assert_eq!(out.len(), 64);
        assert_eq!(report.morph_count, 64);
        assert_eq!(report.degenerate_triangles, 1);
        assert!(report.max_residual < 1e-8);
        // Linear scaling of source morphs must scale transferred morphs linearly.
        for (a, b) in out[0].iter().zip(&out[63]) {
            let err = (Vec3::from(*a) * 64.0).distance(Vec3::from(*b));
            assert!(err < 1e-4, "linearity err = {err}");
        }
        pts.clear();
        assert!(transfer_morphs(&pts, &dst, &tris, &refs, None, &[], TransferOptions::default()).is_err());
    }

    #[test]
    fn zero_rest_gap_in_source_does_not_snap_parted_target_gap_shut() {
        // Two disconnected triangles that touch at vertices (0, 3) in source (d0 == 0)
        // but are parted by 0.1 in target. An unrelated morph on vertex 2 must leave target gap intact.
        let src = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let dst = vec![
            [0.0, 0.05, 0.0],
            [1.0, 0.05, 0.0],
            [0.0, 1.05, 0.0],
            [0.0, -0.05, 0.0],
            [-1.0, -0.05, 0.0],
            [0.0, -1.05, 0.0],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let morph = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.2],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let (out, _) = transfer_morphs(
            &src,
            &dst,
            &tris,
            &[&morph],
            Some(&[1, 4]),
            &[[0, 3]],
            TransferOptions::default(),
        )
        .expect("transfer");
        let p0 = Vec3::from(dst[0]) + Vec3::from(out[0][0]);
        let p3 = Vec3::from(dst[3]) + Vec3::from(out[0][3]);
        assert!(
            (p0.distance(p3) - 0.1).abs() < 1e-5,
            "gap changed to {}",
            p0.distance(p3)
        );
    }

    #[test]
    fn floating_disconnected_shells_close_via_contact_pairs_without_drift() {
        // Two completely disconnected floating triangles (no anchors, all vertices moving).
        let src = vec![
            [0.0, 0.05, 0.0],
            [1.0, 0.05, 0.0],
            [0.5, 0.55, 0.0],
            [0.0, -0.05, 0.0],
            [1.0, -0.05, 0.0],
            [0.5, -0.55, 0.0],
        ];
        // Target has a wider 0.24 gap between the two shells.
        let dst = vec![
            [0.0, 0.12, 0.0],
            [1.0, 0.12, 0.0],
            [0.5, 0.62, 0.0],
            [0.0, -0.12, 0.0],
            [1.0, -0.12, 0.0],
            [0.5, -0.62, 0.0],
        ];
        let tris = vec![[0, 1, 2], [3, 5, 4]];
        // Every vertex moves: upper shell translates down by -0.05 + global +0.02 Z, lower moves up +0.05 + 0.02 Z.
        let morph = vec![
            [0.0, -0.05, 0.02],
            [0.0, -0.05, 0.02],
            [0.0, -0.05, 0.02],
            [0.0, 0.05, 0.02],
            [0.0, 0.05, 0.02],
            [0.0, 0.05, 0.02],
        ];
        let pairs = [[0, 3], [1, 4]];

        // Case 1: Both shells floating (no explicit anchors).
        let (out_float, report_float) =
            transfer_morphs(&src, &dst, &tris, &[&morph], None, &pairs, TransferOptions::default())
                .expect("both floating");
        assert!(report_float.max_contact_gap < 1e-5);
        for [u, l] in pairs {
            let pu = Vec3::from(dst[u]) + Vec3::from(out_float[0][u]);
            let pl = Vec3::from(dst[l]) + Vec3::from(out_float[0][l]);
            assert!(pu.distance(pl) < 1e-5, "floating pair gap = {}", pu.distance(pl));
        }
        // Shared Z translation is preserved uniformly across the merged floating pair.
        let z_shift = out_float[0][0][2];
        assert!(z_shift > 0.015, "expected positive shared Z shift, got {z_shift}");
        for delta in &out_float[0] {
            assert!((delta[2] - z_shift).abs() < 1e-5);
        }

        // Case 2: Upper shell real-pinned at vertex 2, lower shell completely floating.
        let (out_mixed, report_mixed) = transfer_morphs(
            &src,
            &dst,
            &tris,
            &[&morph],
            Some(&[2]),
            &pairs,
            TransferOptions::default(),
        )
        .expect("mixed pinned+floating");
        assert!(report_mixed.max_contact_gap < 1e-5);
        assert_eq!(out_mixed[0][2], [0.0, 0.0, 0.0]);
        for [u, l] in pairs {
            let pu = Vec3::from(dst[u]) + Vec3::from(out_mixed[0][u]);
            let pl = Vec3::from(dst[l]) + Vec3::from(out_mixed[0][l]);
            assert!(pu.distance(pl) < 1e-5, "mixed pair gap = {}", pu.distance(pl));
        }
    }

    #[test]
    fn conflicting_contact_between_two_real_anchors_keeps_both_anchors_fixed() {
        let src = vec![
            [0.0, 0.05, 0.0],
            [1.0, 0.05, 0.0],
            [0.5, 0.55, 0.0],
            [0.0, -0.05, 0.0],
            [1.0, -0.05, 0.0],
            [0.5, -0.55, 0.0],
        ];
        let dst = vec![
            [0.0, 0.12, 0.0],
            [1.0, 0.12, 0.0],
            [0.5, 0.62, 0.0],
            [0.0, -0.12, 0.0],
            [1.0, -0.12, 0.0],
            [0.5, -0.62, 0.0],
        ];
        let tris = vec![[0, 1, 2], [3, 5, 4]];
        let morph = vec![
            [0.0, -0.05, 0.0],
            [0.0, -0.05, 0.0],
            [0.0, -0.05, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.05, 0.0],
        ];
        // Explicitly pin BOTH vertices 0 and 3 while also passing [0, 3] as a contact pair.
        let (out, _) = transfer_morphs(
            &src,
            &dst,
            &tris,
            &[&morph],
            Some(&[0, 3]),
            &[[0, 3], [1, 4]],
            TransferOptions::default(),
        )
        .expect("conflicting anchors");
        assert_eq!(out[0][0], [0.0, 0.0, 0.0]);
        assert_eq!(out[0][3], [0.0, 0.0, 0.0]);
        // Non-conflicting contact pair [1, 4] still closes cleanly.
        let p1 = Vec3::from(dst[1]) + Vec3::from(out[0][1]);
        let p4 = Vec3::from(dst[4]) + Vec3::from(out[0][4]);
        assert!(p1.distance(p4) < 1e-5, "gap = {}", p1.distance(p4));
    }
}
