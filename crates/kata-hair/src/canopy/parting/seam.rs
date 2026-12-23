//! The authored parting line and how the guide banks relate to it.

use glam::DVec3;
use kata_lib::curve::CurveGraph;
use kata_model::Mesh;

use crate::station::SampledStation;

const MIN_LEN: f64 = 1e-9;
/// Bank roots closer to `root_seam` than this share of `seam_depth_m` leave the crown shoulders no width to roll over.
const ROOT_CLEARANCE_DEPTH_FRAC: f64 = 0.25;
const MIN_ROOT_CLEARANCE_M: f64 = 1e-3;

pub struct PartingPolyline {
    pts: Vec<DVec3>,
    normals: Option<Vec<DVec3>>,
    pub tau: Vec<f64>,
    pub total_len: f64,
}

impl PartingPolyline {
    pub fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let graph = CurveGraph::from_mesh(mesh).map_err(|e| format!("invalid root_seam curve: {e}"))?;
        let chains = graph
            .unbranched_chains()
            .map_err(|e| format!("root_seam must be a single unbranched curve: {e}"))?;
        if chains.len() != 1 || chains[0].vertices.len() < 2 {
            return Err(format!(
                "root_seam must be a single open curve with at least 2 points; got {} chain(s)",
                chains.len()
            ));
        }
        let verts = &chains[0].vertices;
        let pts: Vec<DVec3> = verts.iter().map(|&v| graph.positions[v]).collect();
        let normals = if graph.has_normals {
            Some(verts.iter().map(|&v| graph.normals[v]).collect())
        } else {
            None
        };
        let mut s = Vec::with_capacity(pts.len());
        s.push(0.0_f64);
        for pair in pts.windows(2) {
            s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
        }
        let total_len = s[s.len() - 1];
        if !total_len.is_finite() || total_len <= 1e-6 {
            return Err("root_seam curve must have non-zero arc length".into());
        }
        let tau = s.into_iter().map(|v| (v / total_len).clamp(0.0, 1.0)).collect();
        Ok(Self {
            pts,
            normals,
            tau,
            total_len,
        })
    }

    pub fn sample(&self, t_raw: f64) -> (DVec3, DVec3, Option<DVec3>) {
        let t = t_raw.clamp(0.0, 1.0);
        let n = self.pts.len();
        let mut lo = 0_usize;
        for i in 0..(n - 1) {
            if self.tau[i + 1] >= t || i + 1 == n - 1 {
                lo = i;
                break;
            }
        }
        let hi = (lo + 1).min(n - 1);
        let dt = self.tau[hi] - self.tau[lo];
        let alpha = if dt > MIN_LEN {
            ((t - self.tau[lo]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = self.pts[lo].lerp(self.pts[hi], alpha);
        let tan = (self.pts[hi] - self.pts[lo])
            .try_normalize()
            .unwrap_or_else(|| (self.pts[n - 1] - self.pts[0]).try_normalize().unwrap_or(DVec3::Z));
        let nrm = self
            .normals
            .as_ref()
            .map(|ns| ns[lo].lerp(ns[hi], alpha).try_normalize().unwrap_or(ns[lo]));
        (pos, tan, nrm)
    }

    pub fn project(&self, p: DVec3) -> (f64, DVec3, DVec3) {
        let mut best_d2 = f64::INFINITY;
        let mut best_tau = 0.0_f64;
        let mut best_pos = self.pts[0];
        let mut best_dir = (self.pts[1] - self.pts[0]).try_normalize().unwrap_or(DVec3::Z);
        for i in 0..(self.pts.len() - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let ab = b - a;
            let len_sq = ab.length_squared();
            let alpha = if len_sq > 1e-20 {
                ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = a + ab * alpha;
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_tau = (self.tau[i + 1] - self.tau[i]).mul_add(alpha, self.tau[i]);
                best_pos = q;
                best_dir = ab.try_normalize().unwrap_or(best_dir);
            }
        }
        (best_tau, best_pos, best_dir)
    }
}

pub struct PartingLayout {
    pub polyline: PartingPolyline,
    pub n_right: usize,
    pub n_left: usize,
    pub right_taus: Vec<f64>,
    pub left_taus: Vec<f64>,
}

/// Sideways distance from each root to the seam.
///
/// Height along `seam_normal_at` is ignored, because a root straight above or below the seam still collapses.
pub fn root_clearances(
    polyline: &PartingPolyline,
    stations_0: &[SampledStation],
    seam_normal_at: impl Fn(f64) -> DVec3,
) -> Vec<f64> {
    stations_0
        .iter()
        .map(|st| {
            let (tau, nearest, _) = polyline.project(st.pos);
            (st.pos - nearest).reject_from(seam_normal_at(tau)).length()
        })
        .collect()
}

/// Reports bank roots so close to `root_seam` that both shoulder rings of the recessed parting fold into a slot.
pub fn root_clearance_warning(clearances: &[f64], strand_ids: &[i32], seam_depth_m: f64) -> Option<String> {
    if seam_depth_m <= 0.0 {
        return None;
    }
    let required = (ROOT_CLEARANCE_DEPTH_FRAC * seam_depth_m).max(MIN_ROOT_CLEARANCE_M);
    let mut strands = Vec::new();
    let mut min_clearance = f64::INFINITY;
    for (&clearance, &strand) in clearances.iter().zip(strand_ids) {
        if clearance < required {
            strands.push(strand);
            min_clearance = min_clearance.min(clearance);
        }
    }
    if strands.is_empty() {
        return None;
    }
    strands.sort_unstable();
    Some(format!(
        "parted crown shoulders collapse into a vertical slot: bank guide roots of strands {strands:?} sit as close as \
         {:.2} mm sideways to root_seam, below the {:.2} mm needed for seam_depth_m {seam_depth_m}; move those roots \
         away from root_seam",
        min_clearance * 1e3,
        required * 1e3,
    ))
}
