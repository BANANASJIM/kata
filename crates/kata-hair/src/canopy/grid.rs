//! Curve parameters at which the shell emits its rings.

use crate::sweep::SweepContext;

/// Builds the strictly increasing canopy station grid covering `0.0`, curve stations, seam detach levels,
/// and lock-start stations right after each detach level.
pub fn build_canopy_u_grid(
    ctx: &SweepContext<'_>,
    ordered_root_segs: &[usize],
    seam_pairs: &[(usize, usize)],
    seam_split_u: &[f64],
    strand_split_u: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let segments = &ctx.segments;
    let graph_u_norm = &ctx.u_norm;
    let mut distinct_seams: Vec<f64> = Vec::new();
    let mut snapped_seams = seam_split_u.to_vec();
    let mut sorted_raw = if seam_split_u.is_empty() {
        strand_split_u.to_vec()
    } else {
        seam_split_u.to_vec()
    };
    sorted_raw.sort_by(f64::total_cmp);
    for u in sorted_raw {
        if distinct_seams.last().is_none_or(|&prev| (u - prev).abs() > 1e-3) {
            distinct_seams.push(u);
        }
    }
    for s in &mut snapped_seams {
        if let Some(&nearest) = distinct_seams
            .iter()
            .min_by(|a, b| (*a - *s).abs().total_cmp(&(*b - *s).abs()))
        {
            *s = nearest;
        }
    }
    let max_seam_u = distinct_seams.last().copied().unwrap_or(0.3);

    // Collect mandatory stations: 0.0, each distinct seam level u_s, and an immediate lock-start u_after > u_s.
    let mut mandatory: Vec<f64> = vec![0.0];
    for (li, &u_s) in distinct_seams.iter().enumerate() {
        mandatory.push(u_s);
        let next_seam = distinct_seams.get(li + 1).copied().unwrap_or(1.0);
        let mut min_next_vert = next_seam;
        if seam_pairs.is_empty() {
            for &seg_idx in ordered_root_segs {
                let seg = &segments[seg_idx];
                let u_end = graph_u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
                min_next_vert = min_next_vert.min(u_end);
                if let Some(&v_next) = seg.vertices.iter().find(|&&v| graph_u_norm[v] > u_s + 2e-3) {
                    min_next_vert = min_next_vert.min(graph_u_norm[v_next]);
                }
            }
        } else {
            for (&pair, &su) in seam_pairs.iter().zip(&snapped_seams) {
                if (su - u_s).abs() > 1e-9 {
                    continue;
                }
                for si in <[usize; 2]>::from(pair) {
                    let seg = &segments[ordered_root_segs[si]];
                    let u_end = graph_u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
                    min_next_vert = min_next_vert.min(u_end);
                    // Skip intermediate curve vertices within 2e-3 of u_s so detachment never creates a micro-sliver.
                    if let Some(&v_next) = seg.vertices.iter().find(|&&v| graph_u_norm[v] > u_s + 2e-3) {
                        min_next_vert = min_next_vert.min(graph_u_norm[v_next]);
                    }
                }
            }
        }
        let u_after = (min_next_vert - u_s).mul_add(0.40, u_s);
        mandatory.push(u_after);
    }
    mandatory.sort_by(f64::total_cmp);

    // Include intermediate curve vertex stations strictly inside (0, max_seam_u) far from mandatory levels.
    let mut grid = mandatory;
    for &seg_idx in ordered_root_segs {
        for &v in &segments[seg_idx].vertices {
            let u = graph_u_norm[v];
            if u > 2e-3 && u < max_seam_u - 2e-3 && grid.iter().all(|&g| (g - u).abs() > 2e-3) {
                grid.push(u);
            }
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-7);
    (grid, snapped_seams)
}
