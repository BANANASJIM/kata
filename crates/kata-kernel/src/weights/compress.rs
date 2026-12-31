use kata_gpu::compute::{self as gpu, Program};
use kata_lib::mesh::cut_pairs;
use kata_model::{Mesh, Sets, SkinRows};
use std::{collections::BTreeMap, sync::OnceLock};

type Slot = [u32; 2];

pub struct Compression {
    pub rows: Vec<Packed>,
    pub seam_groups_welded: usize,
    pub seam_vertices_welded: usize,
    pub undecided: Vec<Undecided>,
}

/// A point on a border that meets another one, where nothing tells a cut from two surfaces that only touch.
pub struct Undecided {
    pub point: usize,
    /// The part of its weight that is on other joints than that of the point it meets.
    pub apart: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Packed {
    pub joints: [u32; 4],
    pub weights: [f32; 4],
    pub dropped: f32,
    pub mass: f32,
    padding: [u32; 2],
}

/// Copies whose weights differ by no more than this share get one row unasked. It moves neither side by more than half of
/// that share, so it does no harm where two surfaces only touch, and importers round the copies of a seam by less.
const SAME_WEIGHTS: f32 = 0.01;

/// The part of its weight that one point has on other joints than another. All of it, if the other has none.
fn weights_apart(joints: &SkinRows<u16>, weights: &SkinRows<f32>, [a, b]: [usize; 2]) -> f32 {
    let mut shares: BTreeMap<u16, f32> = BTreeMap::new();
    for (i, sign) in [(a, 1.), (b, -1.)] {
        let mass = weights[i].iter().sum::<f32>().max(f32::MIN_POSITIVE);
        for (&joint, &weight) in joints[i].iter().zip(&weights[i]) {
            *shares.entry(joint).or_default() += sign * weight / mass;
        }
    }
    let more = |sign: f32| shares.values().map(|share| (sign * share).max(0.)).sum::<f32>();
    more(1.).max(more(-1.))
}

/// The copies that cuts made of each point, and the points where that is left open. `cut` says of each point whether it is
/// on a cut. Without it only copies with the same weights count.
fn cut_copies(
    mesh: &Mesh,
    joints: &SkinRows<u16>,
    weights: &SkinRows<f32>,
    cut: Option<&[bool]>,
) -> (Vec<Vec<usize>>, Vec<Undecided>) {
    let mut copies = Sets::new(joints.len());
    let mut undecided: BTreeMap<usize, f32> = BTreeMap::new();
    for pair in cut_pairs(&mesh.positions, &mesh.indices) {
        let pair = pair.map(|i| i as usize);
        let apart = weights_apart(joints, weights, pair);
        match cut.map(|cut| pair.map(|i| cut[i])) {
            Some([true, true]) => copies.join(pair[0], pair[1]),
            Some([false, false]) => {}
            None if apart <= SAME_WEIGHTS => copies.join(pair[0], pair[1]),
            _ => {
                for i in pair {
                    let most = undecided.entry(i).or_default();
                    *most = most.max(apart);
                }
            }
        }
    }
    let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (i, leader) in copies.roots().into_iter().enumerate() {
        groups.entry(leader).or_default().push(i);
    }
    (
        groups.into_values().filter(|group| group.len() > 1).collect(),
        undecided
            .into_iter()
            .map(|(point, apart)| Undecided { point, apart })
            .collect(),
    )
}

fn prune(row: &mut [Slot], min_weight: f32) {
    let mut mass = 0.;
    let mut best = (0, 0.);
    for run in row.chunk_by_mut(|a, b| a[0] == b[0]) {
        let total: f32 = run.iter().map(|slot| f32::from_bits(slot[1])).sum();
        mass += total;
        // IDs are ascending, so the first maximum also wins the all-pruned tie.
        if total > best.1 {
            best = (run[0][0], total);
        }
        run[0][1] = total.to_bits();
        for slot in &mut run[1..] {
            slot[1] = 0;
        }
    }
    for slot in row {
        if slot[0] != best.0 && f32::from_bits(slot[1]) < min_weight * mass {
            slot[1] = 0;
        }
    }
}

fn prepare(slots: &mut Vec<Slot>, width: usize, groups: &[Vec<usize>], min_weight: f32) -> Vec<[u32; 2]> {
    let mut ranges: Vec<_> = (0..slots.len())
        .step_by(width)
        .map(|start| [gpu::index(start), gpu::index(start + width)])
        .collect();
    for group in groups {
        let begin = slots.len();
        for &i in group {
            slots.extend_from_within(i * width..(i + 1) * width);
            ranges[i] = [0, 0];
        }
        // Canonical summation order even when the input vertices are permuted.
        slots[begin..].sort_unstable();
        ranges[group[0]] = [gpu::index(begin), gpu::index(slots.len())];
    }
    for &[begin, end] in &ranges {
        let row = &mut slots[begin as usize..end as usize];
        if row.len() == width {
            row.sort_by_key(|slot| slot[0]);
        }
        if min_weight > 0. {
            prune(row, min_weight);
        }
    }
    ranges
}

fn finish(
    mut rows: Vec<Packed>,
    groups: &[Vec<usize>],
    joints: &SkinRows<u16>,
    weights: &SkinRows<f32>,
    min_weight: f32,
) -> Compression {
    let measure = |i: usize, row: &mut Packed| {
        row.mass = weights[i].iter().sum();
        row.dropped = joints[i]
            .iter()
            .zip(&weights[i])
            .filter_map(|(&joint, &weight)| {
                let kept = row
                    .joints
                    .iter()
                    .zip(row.weights)
                    .any(|(&j, w)| j == u32::from(joint) && w > 0.);
                (!kept).then_some(weight)
            })
            .sum();
    };
    for group in groups {
        let shared = rows[group[0]];
        for &i in group {
            rows[i] = shared;
            if min_weight == 0. {
                measure(i, &mut rows[i]);
            }
        }
    }
    if min_weight > 0. {
        for (i, row) in rows.iter_mut().enumerate() {
            measure(i, row);
        }
    }
    Compression {
        rows,
        seam_groups_welded: groups.len(),
        seam_vertices_welded: groups.iter().map(Vec::len).sum(),
        undecided: Vec::new(),
    }
}

pub fn compress(mesh: &Mesh, limit: usize, min_weight: f32, cut: Option<&[bool]>) -> Result<Compression, String> {
    super::check_limit(limit).map_err(|e| e.to_string())?;
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Err("skin_compress needs an existing skin".into());
    };
    if let Some(i) = weights.values.iter().position(|w| !w.is_finite() || *w < 0.) {
        return Err(format!(
            "vertex {} slot {} needs a finite nonnegative weight",
            i / weights.width,
            i % weights.width
        ));
    }
    if joints.is_empty() {
        return Err("skin_compress needs vertices".into());
    }
    if cut.is_some_and(|cut| cut.len() != joints.len()) {
        return Err("skin_compress needs to know of each point whether it is on a cut".into());
    }
    let (groups, undecided) = cut_copies(mesh, joints, weights, cut);
    let mut slots = crate::lbs::entries(joints, weights);
    let ranges = prepare(&mut slots, joints.width, &groups, min_weight);
    let ctx = gpu::context()?;
    let out = ctx.array::<Packed>(joints.len())?;
    ctx.run(
        &[program()?.bind(
            "compress",
            joints.len(),
            &[
                (0, &ctx.upload(&slots)?),
                (1, &out),
                (2, &ctx.upload(&[gpu::index(limit)])?),
                (5, &ctx.upload(&ranges)?),
            ],
        )],
        1,
    );
    Ok(Compression {
        undecided,
        ..finish(ctx.read(&out)?, &groups, joints, weights, min_weight)
    })
}

fn program() -> Result<&'static Program, String> {
    static CACHE: OnceLock<Program> = OnceLock::new();
    Program::shared(&CACHE, source, &["compress", "loss"])
}

fn source() -> String {
    gpu::wgsl(&[crate::lbs::INFLUENCE, include_str!("compress.wgsl")])
}

pub fn discarded(source: &Mesh, fitted: &Mesh) -> Result<Vec<f32>, String> {
    let n = source.positions.len();
    if n == 0 {
        return Err("discarded needs non-empty meshes".into());
    }
    if fitted.positions.len() != n {
        return Err(format!(
            "fitted mesh vertex count ({}) must match source ({n})",
            fitted.positions.len()
        ));
    }
    let entries = |mesh: &Mesh, label: &str| -> Result<Vec<[u32; 2]>, String> {
        let (Some(j), Some(w)) = (&mesh.joints, &mesh.weights) else {
            return Err(format!("{label} mesh is missing skin"));
        };
        if j.width == 0 || j.width != w.width || j.len() != n || w.len() != n || j.values.len() != w.values.len() {
            return Err(format!(
                "{label} skin dimensions ({}x{} joints, {}x{} weights) must match {n} vertices",
                j.len(),
                j.width,
                w.len(),
                w.width
            ));
        }
        Ok(crate::lbs::entries(j, w))
    };
    let src_entries = entries(source, "source")?;
    let fit_entries = entries(fitted, "fitted")?;
    let ctx = gpu::context()?;
    let out = ctx.array::<f32>(n)?;
    ctx.run(
        &[program()?.bind(
            "loss",
            n,
            &[
                (0, &ctx.upload(&src_entries)?),
                (3, &ctx.upload(&fit_entries)?),
                (4, &out),
            ],
        )],
        1,
    );
    ctx.read(&out)
}

#[cfg(test)]
mod tests {
    use kata_model::Mesh;

    // Substitute the existing CPU packer for only the dispatch.
    fn reference(rows: Vec<Vec<(u16, f32)>>, groups: &[Vec<usize>], min_weight: f32) -> super::Compression {
        let (joints, weights) = kata_model::skin_columns(rows, 1);
        let mut slots = crate::lbs::entries(&joints, &weights);
        let packed = super::prepare(&mut slots, joints.width, groups, min_weight)
            .into_iter()
            .map(|[begin, end]| {
                let row = &slots[begin as usize..end as usize];
                let pairs = row
                    .iter()
                    .map(|&[j, w]| (u16::try_from(j).expect("ID"), f32::from_bits(w)));
                let result = crate::weights::pack_row(pairs, 4).expect("pack");
                super::Packed {
                    joints: result.joints.map(u32::from),
                    weights: result.weights,
                    mass: row.iter().map(|s| f32::from_bits(s[1])).sum(),
                    dropped: result.dropped,
                    padding: [0; 2],
                }
            })
            .collect();
        super::finish(packed, groups, &joints, &weights, min_weight)
    }

    #[test]
    fn pooled_tie_is_identical_but_loss_tracks_each_input() {
        let a = vec![(0, 0.3), (1, 0.25), (2, 0.2), (3, 0.126), (4, 0.124)];
        let b = vec![(0, 0.3), (1, 0.25), (2, 0.2), (3, 0.124), (4, 0.126)];
        let input = vec![a, b.clone(), b];
        let separate = reference(input.clone(), &[], 0.);
        assert_eq!(separate.rows[0].joints[3], 3);
        assert_eq!(separate.rows[1].joints[3], 4);
        let result = reference(input, &[vec![0, 1]], 0.);
        assert_eq!((result.seam_groups_welded, result.seam_vertices_welded), (1, 2));
        let rows = &result.rows;
        assert_eq!(rows[0].joints, [0, 1, 2, 3]);
        assert_eq!(rows[0].joints, rows[1].joints);
        assert_eq!(rows[0].weights.map(f32::to_bits), rows[1].weights.map(f32::to_bits));
        assert!((rows[0].weights[3] - 0.125 / 0.875).abs() < f32::EPSILON);
        assert_eq!(rows[0].dropped.to_bits(), 0.124f32.to_bits());
        assert_eq!(rows[1].dropped.to_bits(), 0.126f32.to_bits());
        assert_eq!(rows[2].joints, separate.rows[2].joints);
        assert_eq!(
            rows[2].weights.map(f32::to_bits),
            separate.rows[2].weights.map(f32::to_bits)
        );
    }

    #[test]
    fn pooled_sums_are_invariant_to_vertex_order() {
        // Adding either small term directly to 1.0 would round it away.
        let mut input = vec![
            vec![(5, 1.), (3, 1.)],
            vec![(5, f32::EPSILON / 2.)],
            vec![(5, f32::EPSILON / 2.)],
        ];
        let groups = [vec![0, 1, 2]];
        let a = reference(input.clone(), &groups, 0.).rows[0];
        input.reverse();
        let b = reference(input, &groups, 0.).rows[0];
        assert_eq!(a.joints, [5, 3, 0, 0]);
        assert_eq!(a.joints, b.joints);
        assert_eq!(a.weights.map(f32::to_bits), b.weights.map(f32::to_bits));
    }

    #[test]
    fn prune_uses_merged_shares_including_the_cutoff_and_keeps_one_maximum() {
        let result = reference(
            vec![
                vec![(3, 0.025), (0, 0.01), (3, 0.025), (2, 0.94)],
                vec![(3, 2.), (0, 1.), (3, 3.), (2, 94.)],
                vec![(1, 0.)],
            ],
            &[],
            0.05,
        );
        for row in &result.rows[..2] {
            assert_eq!(row.joints, [2, 3, 0, 0]);
            assert!((row.weights[1] - 5. / 99.).abs() < f32::EPSILON);
        }
        assert_eq!(result.rows[0].dropped.to_bits(), 0.01f32.to_bits());
        assert_eq!(result.rows[1].dropped.to_bits(), 1f32.to_bits());
        assert_eq!(result.rows[2].weights, [0.; 4]);

        let result = reference(vec![vec![(8, 4.), (1, 2.), (3, 4.)]], &[], 0.5);
        assert_eq!(result.rows[0].joints, [3, 0, 0, 0]);
        assert_eq!(result.rows[0].weights, [1., 0., 0., 0.]);
        assert_eq!(result.rows[0].dropped.to_bits(), 6f32.to_bits());
    }

    #[test]
    fn pooling_preserves_original_masses_when_the_joint_set_widens() {
        let input = vec![vec![(3, 1.)], vec![(2, 9.)], vec![(0, 0.1)]];
        let result = reference(input, &[vec![0, 1, 2]], 0.05);
        for (row, mass) in result.rows.iter().zip([1f32, 9., 0.1]) {
            assert_eq!(row.joints, [2, 3, 0, 0]);
            assert_eq!(row.weights, [0.9, 0.1, 0., 0.]);
            assert_eq!(row.mass.to_bits(), mass.to_bits());
        }
        assert_eq!(result.rows[2].dropped.to_bits(), 0.1f32.to_bits());
    }

    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }

    #[test]
    fn discarded_rejects_empty_mismatched_and_unskinned_meshes() {
        let empty = Mesh::default();
        assert!(super::discarded(&empty, &empty).is_err());

        let (j2, w2) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 2], 1);
        let (j3, w3) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        let two = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            joints: Some(j2),
            weights: Some(w2),
            ..Mesh::default()
        };
        let three = Mesh {
            positions: vec![[0.0; 3]; 3].into(),
            joints: Some(j3.clone()),
            weights: Some(w3.clone()),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &three).is_err());

        let unskinned = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &unskinned).is_err());

        let mismatched_skin = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            joints: Some(j3),
            weights: Some(w3),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &mismatched_skin).is_err());
    }
}
