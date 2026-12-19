use glam::Quat;
use kata_kernel::world_matrices;
use kata_model::Skeleton;
use kata_rig::{prune, remap};
const TOLERANCE: f32 = 1e-5;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|&name| name.to_owned()).collect()
}

fn rig() -> Skeleton {
    let parents = [-1, 0, 1, 2, 0];
    let translations = [
        [0.0, 1.0, 0.0],
        [0.0, 0.2, 0.0],
        [0.1, 0.3, 0.0],
        [0.0, 0.25, 0.0],
        [0.2, 0.0, 0.0],
    ];
    let turn = Quat::from_rotation_z(0.4).to_array();
    let rotations = [
        [0.0, 0.0, 0.0, 1.0],
        turn,
        [0.0, 0.0, 0.0, 1.0],
        turn,
        [0.0, 0.0, 0.0, 1.0],
    ];
    let skeleton = Skeleton {
        names: names(&["root", "a", "b", "c", "d"]).into(),
        parents: parents.into(),
        translations: translations.into(),
        rotations: rotations.into(),
        scales: [[1.0; 3]; 5].into(),
        bind_reference: None,
        inverse_binds: [[[0.0; 4]; 4]; 5].into(),
    };
    let inverse_binds = world_matrices(&skeleton)
        .iter()
        .map(|rows| kata_kernel::rows(kata_kernel::matrix(rows).inverse()))
        .collect();
    Skeleton {
        inverse_binds,
        ..skeleton
    }
}

#[test]
fn prune_keeps_world_frames_and_maps_to_nearest_surviving_ancestor() {
    let s = rig();
    let target = prune(&s, &names(&["root", "c"])).expect("pruned");
    let (ids, weights) =
        remap(&s, &target, &s.names, None, &[[0, 1, 2, 3]].into(), &[[0.25; 4]].into()).expect("remapped");
    assert_eq!(ids[0][0], 0);
    assert!((weights[0][0] - 0.75).abs() < TOLERANCE);
    assert!(
        kata_kernel::matrix(&world_matrices(&s)[3])
            .abs_diff_eq(kata_kernel::matrix(&world_matrices(&target)[1]), TOLERANCE)
    );
}
