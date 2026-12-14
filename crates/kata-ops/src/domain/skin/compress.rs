use crate::spec::{CHARACTER, LIMIT, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};
use kata_kernel::{Pose, gpu, skin_points, skinning, weights};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Ty, interpolated_percentile};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "skin_compress",
    "Create a four-slot skin for a runtime. Sum repeated joints before keeping the strongest limit (ties by \
     joint index), normalize retained weights and pad unused slots with zero. Zero rows stay zero. The receipt \
     lists point_ids, original mass, dropped mass before normalization and pose_errors with errors_m by vertex, \
     p95_m, max_m and worst_point_id. Poses include drivers and morphs.",
    &[
        CHARACTER,
        PATH,
        param(
            "poses",
            "One or more poses for measuring compression against the source skin.",
        )
        .of(Ty::List(&Ty::Object("Pose"))),
        LIMIT,
    ],
    &["{path}/joints", "{path}/weights", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

fn measure(tree: &PartTree, id: &SemanticPath, mesh: &Mesh, ids: &[u64], poses: &[Pose]) -> Result<Vec<Value>, Error> {
    let points: Vec<_> = (0..ids.len())
        .map(|i| [gpu::index(i), u32::MAX, u32::MAX, u32::MAX])
        .collect();
    let mut errors = Vec::new();
    for pose in poses {
        let mut frame = crate::pose(tree, pose, None)?;
        let matrices = skinning(&frame);
        let sample = frame.parts.get_mut(id).expect("posed part");
        let before = skin_points(sample, &matrices);
        sample.joints.clone_from(&mesh.joints);
        sample.weights.clone_from(&mesh.weights);
        let after = skin_points(sample, &matrices);
        let values = super::report::measure(&before, &after, &points).map_err(input)?;
        let distances: Vec<_> = values.iter().map(|row| f64::from(row[0])).collect();
        let (worst, max) = distances
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("nonempty skin");
        errors.push(json!({
            "name": pose.name, "errors_m": distances, "p95_m": interpolated_percentile(&distances, 95.),
            "max_m": max, "worst_point_id": ids[worst]
        }));
    }
    Ok(errors)
}

pub fn run_compress(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let limit = args.json("limit")?;
    let poses: Vec<Pose> = args.json("poses")?;
    if poses.is_empty() {
        return Err(input("supply at least one pose to measure compression"));
    }
    let source = part(tree, path)?;
    let rows = weights::compress(source, limit).map_err(input)?;
    let mut mesh = source.clone();
    mesh.joints = Some(
        rows.iter()
            .map(|row| row.joints.map(|j| u16::try_from(j).expect("skin joint")))
            .collect(),
    );
    mesh.weights = Some(rows.iter().map(|row| row.weights).collect());
    let ids = source.point_keys();
    let errors = measure(tree, &parse(path)?, &mesh, &ids, &poses)?;
    let params = json!({"path":path,"poses":poses,"limit":limit});
    let gpu = &gpu::context().map_err(input)?.name;
    super::samples::finish(tree, path, SPEC.name, mesh, params, |mut r| {
        let dropped: Vec<_> = rows.iter().map(|row| row.dropped).collect();
        let affected = dropped.iter().filter(|&&w| w > 0.).count();
        if affected > 0 {
            let peak = dropped.iter().copied().fold(0., f32::max);
            r.losses
                .push(format!("discarded weight at {affected} vertices (maximum {peak})"));
        }
        let empty = rows.iter().filter(|row| row.mass == 0.).count();
        if empty > 0 {
            r.warnings.push(format!("{empty} vertices remain unweighted"));
        }
        r.with("gpu", gpu)
            .with("point_ids", ids)
            .with("dropped", dropped)
            .with("mass", rows.iter().map(|row| row.mass).collect::<Vec<_>>())
            .with("pose_errors", errors)
    })
}
