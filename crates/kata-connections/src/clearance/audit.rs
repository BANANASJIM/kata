use super::ClearanceReport;
use kata_lib::intersect::{Surface, intersecting_faces, self_intersecting_faces, surface};
use kata_model::Mesh;
use std::collections::BTreeSet;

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
                "resolve_clearance introduced {} self-crossing face pairs ({} remain). Inspect \
                 mesh.intersecting_faces_diff with touch=0 and adjust the fold spacing or max_shift_m.",
                self.self_crossing_pairs_introduced,
                current.len()
            ));
        }
    }
}
