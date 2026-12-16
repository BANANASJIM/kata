use glam::Vec3;
use kata_kernel::field::displace_mesh;
use kata_lib::mesh::vertex_normals;
use kata_model::{Column, Mesh};

type Rows = Column<[f32; 3]>;

fn difference(target: &Rows, base: &Rows) -> Rows {
    target
        .iter()
        .zip(base.iter())
        .map(|(&t, &b)| (Vec3::from(t) - Vec3::from(b)).to_array())
        .collect()
}

fn sum(base: &Rows, delta: &Rows) -> Rows {
    base.iter()
        .zip(delta.iter())
        .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
        .collect()
}

// The held positions are authoritative. Use their displacement for transport
// without reconstructing frozen coordinates through a second f32 addition.
pub(super) fn transport(source: &Mesh, out: &mut Mesh) {
    let shift = |i: usize, _: Vec3| Vec3::from(out.positions[i]) - Vec3::from(source.positions[i]);
    let Some(carried) = displace_mesh(source, &shift) else {
        out.normals.clone_from(&source.normals);
        return;
    };
    let generated = vertex_normals(&source.positions, &source.indices);
    let original = source.normals.as_ref().unwrap_or(&generated);
    let smooth = *original == generated;
    out.normals = if smooth {
        Some(vertex_normals(&out.positions, &out.indices))
    } else {
        carried.normals.clone()
    };
    let base = out.normals.as_ref().expect("generated or transported base");
    out.morphs = carried.morphs;
    for ((_, old), (_, target)) in source.morphs.iter().zip(&mut out.morphs) {
        if let (Some(before), Some(after)) = (&old.normals, &mut target.normals) {
            let rest_target = vertex_normals(&sum(&source.positions, &old.positions), &source.indices);
            if *before == difference(&rest_target, original) {
                let current = vertex_normals(&sum(&out.positions, &target.positions), &out.indices);
                *after = difference(&current, base);
            } else if smooth && let Some(old_base) = &carried.normals {
                // Preserve each authored target while switching its base to welded smooth normals.
                *after = sum(after, &difference(old_base, base));
            }
        }
    }
}
