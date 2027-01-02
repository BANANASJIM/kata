use super::ClearanceReport;
use kata_kernel::fold::MeshFolds;
use kata_lib::intersect::{Surface, intersecting_faces, self_intersecting_faces, surface};
use kata_model::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Stable polygon IDs in the same order as the affected triangles and their kinds.
#[derive(Debug, Default, Serialize)]
pub struct FoldReport {
    pub inverted: usize,
    pub collapsed: usize,
    pub triangles: usize,
    pub faces: BTreeMap<String, Vec<u64>>,
    pub kinds: BTreeMap<String, Vec<&'static str>>,
}

impl FoldReport {
    pub(super) fn from_triangles(mesh: &Mesh, folds: MeshFolds) -> Self {
        let mut report = Self {
            inverted: folds.inverted,
            collapsed: folds.collapsed,
            triangles: folds.triangles,
            kinds: folds.kinds,
            faces: BTreeMap::new(),
        };
        if !folds.faces.is_empty() {
            let ids = mesh.face_keys();
            let polygons = mesh.triangle_polygons();
            for (name, rows) in folds.faces {
                report
                    .faces
                    .insert(name, rows.into_iter().map(|i| ids[polygons[i] as usize]).collect());
            }
        }
        report
    }
}

fn self_pairs(surface: &Surface, polygons: &[u32]) -> BTreeSet<[u32; 2]> {
    self_intersecting_faces(surface, 0.0)
        .crossing
        .into_iter()
        .map(|pair| {
            let [a, b] = pair.map(|t| polygons[t as usize]);
            [a.min(b), a.max(b)]
        })
        .collect()
}

impl ClearanceReport {
    pub(super) fn audit_faces(&mut self, before: &Mesh, after: &Mesh, obstacles: &[&Mesh]) {
        let Some(result) = surface(&after.positions, &after.indices) else {
            return;
        };
        let polygons = after.triangle_polygons();
        for obstacle in obstacles {
            let Some(other) = surface(&obstacle.positions, &obstacle.indices) else {
                continue;
            };
            let hits = intersecting_faces(&result, &other, 0.0);
            let faces = obstacle.triangle_polygons();
            self.crossing_pairs_after += hits
                .crossing
                .into_iter()
                .map(|[a, b]| [polygons[a as usize], faces[b as usize]])
                .collect::<BTreeSet<_>>()
                .len();
        }
        if self.crossing_pairs_after > 0 {
            self.warnings.push(format!(
                "resolve_clearance left {} crossing face pairs with obstacles. Inspect mesh.intersecting_faces \
                 with touch=0 and refine or lift the crossing faces.",
                self.crossing_pairs_after
            ));
        }
        let current = self_pairs(&result, &polygons);
        self.self_crossing_pairs_after = current.len();
        if self.moved_points == 0 {
            self.self_crossing_pairs_before = current.len();
        } else if let Some(original) = surface(&before.positions, &before.indices) {
            let previous = self_pairs(&original, &polygons);
            self.self_crossing_pairs_before = previous.len();
            self.self_crossing_pairs_introduced = current.difference(&previous).count();
        }
        if !current.is_empty() {
            self.warnings.push(format!(
                "resolve_clearance introduced {} self-crossing face pairs ({} remain). topology.cage_topology(after, \
                 start=before) lists them under changes, the shallow ones as touching. Adjust the fold spacing or \
                 max_shift_m.",
                self.self_crossing_pairs_introduced,
                current.len()
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_ids_remain_paired_with_each_kind_on_rest_and_morphs() {
        let mesh = Mesh {
            polygon_sizes: Some(vec![4, 3].into()),
            face_ids: Some(vec![u64::MAX, 42].into()),
            ..Mesh::default()
        };
        let rows = MeshFolds {
            faces: BTreeMap::from([("rest".into(), vec![0, 1, 2]), ("bend".into(), vec![1, 2])]),
            kinds: BTreeMap::from([
                ("rest".into(), vec!["inverted", "collapsed", "inverted"]),
                ("bend".into(), vec!["collapsed", "inverted"]),
            ]),
            inverted: 3,
            collapsed: 2,
            triangles: 6,
        };
        let folds = FoldReport::from_triangles(&mesh, rows);
        assert_eq!(folds.faces["rest"], [u64::MAX, u64::MAX, 42]);
        assert_eq!(folds.kinds["rest"], ["inverted", "collapsed", "inverted"]);
        assert_eq!(folds.faces["bend"], [u64::MAX, 42]);
        assert_eq!(folds.kinds["bend"], ["collapsed", "inverted"]);
    }
}
