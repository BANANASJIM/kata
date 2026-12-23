//! Order of the strands around the shell and the seams between neighbors.

use kata_model::{Mesh, Values};

use super::parting::seam::{PartingLayout, PartingPolyline};
use crate::builder::majority_i32;
use crate::spec::CanopySpec;
use crate::station::{SampledStation, sample_segment};
use crate::sweep::SweepContext;

/// Root strands as indices into guide order, sorted along the shell's transverse axis.
pub struct StrandOrder {
    pub strands: Vec<usize>,
    /// The guides ran against the transverse axis, so authored seam order is reversed.
    pub reversed: bool,
    pub parting: Option<PartingLayout>,
}

/// Orders strands around `root_seam` when given, else left to right as the guides are.
pub fn order_strands(
    ctx: &SweepContext<'_>,
    spec: &CanopySpec,
    root_segs: &[usize],
    root_seam: Option<&Mesh>,
    probe_u: f64,
) -> Result<StrandOrder, String> {
    if let Some(seam_mesh) = root_seam {
        let polyline = PartingPolyline::from_mesh(seam_mesh)?;
        let (right, left) = resolve_parting_banks(ctx, spec, root_segs, probe_u, &polyline)?;
        return Ok(StrandOrder {
            strands: right.iter().chain(&left).map(|&(i, _)| i).collect(),
            reversed: false,
            parting: Some(PartingLayout {
                polyline,
                n_right: right.len(),
                n_left: left.len(),
                right_taus: right.iter().map(|&(_, t)| t).collect(),
                left_taus: left.iter().map(|&(_, t)| t).collect(),
            }),
        });
    }
    // Ensure left-to-right strand ordering along local `+s` so canopy outward normals and signed volume stay positive.
    let n_strands = root_segs.len();
    let probes: Vec<SampledStation> = root_segs.iter().map(|&si| sample_segment(ctx, si, probe_u)).collect();
    let n_raw_seams = if spec.wrap { n_strands } else { n_strands - 1 };
    let mut orient_dot = 0.0_f64;
    for s in 0..n_raw_seams {
        let nxt = (s + 1) % n_strands;
        let diff = probes[nxt].pos - probes[s].pos;
        orient_dot += diff.dot(probes[s].s);
    }
    let reversed = orient_dot < 0.0;
    let mut strands: Vec<usize> = (0..n_strands).collect();
    if reversed {
        strands.reverse();
    }
    Ok(StrandOrder {
        strands,
        reversed,
        parting: None,
    })
}

/// Welded neighbor pairs `(left, right)` in shell order.
pub fn seam_pairs(n_strands: usize, wrap: bool, parting: Option<&PartingLayout>) -> Vec<(usize, usize)> {
    if wrap {
        return (0..n_strands).map(|i| (i, (i + 1) % n_strands)).collect();
    }
    // The two banks of an open parting meet only at the crown.
    let bank_break = parting.map(|layout| layout.n_right);
    (1..n_strands)
        .filter(|&i| Some(i) != bank_break)
        .map(|i| (i - 1, i))
        .collect()
}

type BankOrder = Vec<(usize, f64)>;

/// Reads an integer guide column as one majority label per root strand.
fn bank_column(ctx: &SweepContext<'_>, root_segs: &[usize], name: &str) -> Result<Vec<i32>, String> {
    let point = ctx.graph.extra_point_attrs.get(name).map(|a| (a.width, &a.values));
    let edge = ctx.graph.extra_edge_attrs.get(name).map(|a| (a.width, &a.values));
    let Some((width, values)) = point.or(edge) else {
        return Err(format!("bank attribute {name:?} not found in point or edge attributes"));
    };
    if width != 1 {
        return Err(format!("bank attribute {name:?} must be a scalar integer column"));
    }
    let Values::I32(labels) = values else {
        return Err(format!("bank attribute {name:?} must have integer (i32) values"));
    };
    Ok(root_segs
        .iter()
        .map(|&si| {
            let seg = &ctx.segments[si];
            let rows = if point.is_some() {
                &seg.vertices
            } else {
                &seg.edge_indices
            };
            majority_i32(rows.iter().map(|&row| labels[row]))
        })
        .collect())
}

/// Classifies root strands into two opposing banks around `polyline`, returning `(right_order, left_order)` indices.
#[allow(clippy::cast_precision_loss)]
fn resolve_parting_banks(
    ctx: &SweepContext<'_>,
    spec: &CanopySpec,
    root_segs: &[usize],
    probe_u: f64,
    polyline: &PartingPolyline,
) -> Result<(BankOrder, BankOrder), String> {
    let n_strands = root_segs.len();
    let mut taus = Vec::with_capacity(n_strands);
    let mut side_dots = Vec::with_capacity(n_strands);
    for &si in root_segs {
        let st0 = sample_segment(ctx, si, 0.0);
        let stp = sample_segment(ctx, si, probe_u);
        let (tau_i, q_i, t_seam_i) = polyline.project(st0.pos);
        let side_axis = t_seam_i.cross(st0.r).try_normalize().unwrap_or(st0.t);
        let flow = (stp.pos - q_i).try_normalize().unwrap_or(st0.t) + st0.t;
        taus.push(tau_i);
        side_dots.push(flow.dot(side_axis));
    }

    let by_side = || -> Vec<i32> { side_dots.iter().map(|&d| i32::from(d < 0.0)).collect() };
    let raw_labels: Vec<i32> = if let Some(explicit) = &spec.bank_per_strand {
        if explicit.len() != n_strands {
            return Err(format!(
                "bank sequence length {} must match root strand count {n_strands}",
                explicit.len()
            ));
        }
        explicit.clone()
    } else if let Some(attr_name) = &spec.bank_attr {
        bank_column(ctx, root_segs, attr_name)?
    } else {
        bank_column(ctx, root_segs, "curve_group")
            .ok()
            .filter(|labels| distinct(labels).len() == 2)
            .unwrap_or_else(by_side)
    };

    let labels = distinct(&raw_labels);
    if labels.len() != 2 {
        return Err(format!(
            "hair_canopy(root_seam=...) requires guides on both banks (2 distinct bank labels), got {} group(s)",
            labels.len()
        ));
    }
    let (group_a, group_b): (Vec<usize>, Vec<usize>) = (0..n_strands).partition(|&i| raw_labels[i] == labels[0]);
    let mean_side = |group: &[usize]| group.iter().map(|&i| side_dots[i]).sum::<f64>() / (group.len() as f64);
    let (mut right, mut left) = if mean_side(&group_a) >= mean_side(&group_b) {
        (group_a, group_b)
    } else {
        (group_b, group_a)
    };
    right.sort_by(|&a, &b| taus[a].total_cmp(&taus[b]).then_with(|| a.cmp(&b)));
    left.sort_by(|&a, &b| taus[b].total_cmp(&taus[a]).then_with(|| a.cmp(&b)));
    let with_tau = |group: Vec<usize>| group.into_iter().map(|i| (i, taus[i])).collect();
    Ok((with_tau(right), with_tau(left)))
}

fn distinct(labels: &[i32]) -> Vec<i32> {
    let mut unique = labels.to_vec();
    unique.sort_unstable();
    unique.dedup();
    unique
}
