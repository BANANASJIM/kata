//! Order of the strands around the shell and the seams between neighbors.

use kata_model::{Mesh, Values};

use super::parting::curve::PartingCurve;
use super::parting::seam::PartingLayout;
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
        let curve = PartingCurve::from_mesh(seam_mesh)?;
        let left = left_bank(ctx, spec, root_segs, probe_u, &curve)?;
        let roots = root_segs.iter().map(|&segment| sample_segment(ctx, segment, 0.0));
        let layout = PartingLayout::new(&curve, left.into_iter().zip(roots).collect(), spec.wrap)?;
        return Ok(StrandOrder {
            strands: layout.strands(),
            reversed: false,
            parting: Some(layout),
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

/// Which root strands lie on the left of the two opposing banks around `curve`.
#[allow(clippy::cast_precision_loss)]
fn left_bank(
    ctx: &SweepContext<'_>,
    spec: &CanopySpec,
    root_segs: &[usize],
    probe_u: f64,
    curve: &PartingCurve,
) -> Result<Vec<bool>, String> {
    let n_strands = root_segs.len();
    let side_dots: Vec<f64> = root_segs
        .iter()
        .map(|&segment| {
            let root = sample_segment(ctx, segment, 0.0);
            let probe = sample_segment(ctx, segment, probe_u);
            let seam = curve.sample(curve.project(root.pos));
            let side_axis = seam.tangent.cross(root.r).try_normalize().unwrap_or(root.t);
            let flow = (probe.pos - seam.pos).try_normalize().unwrap_or(root.t) + root.t;
            flow.dot(side_axis)
        })
        .collect();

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
    let mean_side = |label: i32| {
        let sides = raw_labels.iter().zip(&side_dots).filter(|&(&own, _)| own == label);
        sides.clone().map(|(_, side)| side).sum::<f64>() / sides.count() as f64
    };
    let right = if mean_side(labels[0]) >= mean_side(labels[1]) {
        labels[0]
    } else {
        labels[1]
    };
    Ok(raw_labels.into_iter().map(|label| label != right).collect())
}

fn distinct(labels: &[i32]) -> Vec<i32> {
    let mut unique = labels.to_vec();
    unique.sort_unstable();
    unique.dedup();
    unique
}
