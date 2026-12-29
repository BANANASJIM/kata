//! Sample the linear combinations a viewer applies, including moving eyelids.
use std::collections::{BTreeMap, BTreeSet};

use kata_kernel::{morphed, skin_points, skinning};
use kata_lib::intersect::{Surface, intersecting_faces_detailed, surface};
use kata_model::{Level, MM_PER_M, Mesh, PartTree, SemanticPath, Values, protocol::protocol};

use crate::{Error, Kind, Manifest, entry};

fn region(mesh: &Mesh, name: &str) -> Vec<u32> {
    let Some(column) = mesh.column(Level::Face, name) else {
        return Vec::new();
    };
    let Values::I32(mask) = &column.values else {
        return Vec::new();
    };
    (0..)
        .zip(mesh.triangle_polygons())
        .filter(|&(_, polygon)| mask[polygon as usize] != 0)
        .map(|(index, _)| index)
        .collect()
}

fn triangles_aabb(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for tri in triangles {
        for &v in tri {
            let p = positions[v as usize];
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
    }
    (lo, hi)
}

fn overlaps_aabb(positions: &[[f32; 3]], tri: [u32; 3], lo: [f32; 3], hi: [f32; 3]) -> bool {
    let mut t_lo = [f32::INFINITY; 3];
    let mut t_hi = [f32::NEG_INFINITY; 3];
    for v in tri {
        let p = positions[v as usize];
        for axis in 0..3 {
            t_lo[axis] = t_lo[axis].min(p[axis]);
            t_hi[axis] = t_hi[axis].max(p[axis]);
        }
    }
    (0..3).all(|axis| t_hi[axis] >= lo[axis] && t_lo[axis] <= hi[axis])
}

struct IrisPart<'a> {
    side: &'a str,
    path: &'a SemanticPath,
    rows: BTreeSet<u32>,
    triangles: Vec<[u32; 3]>,
}

struct ScleraRegion<'a> {
    side: &'a str,
    triangles: Vec<[u32; 3]>,
}

struct GazeTargets<'a> {
    irises: Vec<IrisPart<'a>>,
    scleras: BTreeMap<&'a SemanticPath, Vec<ScleraRegion<'a>>>,
    lid_parts: BTreeSet<&'a SemanticPath>,
    active_parts: BTreeSet<&'a SemanticPath>,
    target_paths: BTreeSet<&'a SemanticPath>,
}

impl<'a> GazeTargets<'a> {
    fn collect(tree: &'a PartTree, lids: &[SemanticPath]) -> Self {
        let mut irises = Vec::new();
        let mut scleras: BTreeMap<&'a SemanticPath, Vec<ScleraRegion<'a>>> = BTreeMap::new();
        let mut lid_parts = BTreeSet::new();
        let mut active_parts = BTreeSet::new();

        for (path, mesh) in &tree.parts {
            for side in protocol().skeleton.sides.keys() {
                let iris_rows = region(mesh, &format!("region/eye.{side}.iris"));
                if !iris_rows.is_empty() {
                    let triangles = iris_rows.iter().map(|&i| mesh.indices[i as usize]).collect();
                    irises.push(IrisPart {
                        side: side.as_str(),
                        path,
                        rows: iris_rows.into_iter().collect(),
                        triangles,
                    });
                    active_parts.insert(path);
                }
                let white = region(mesh, &format!("region/eye.{side}.sclera"));
                if !white.is_empty() {
                    let triangles = white.iter().map(|&i| mesh.indices[i as usize]).collect();
                    scleras.entry(path).or_default().push(ScleraRegion {
                        side: side.as_str(),
                        triangles,
                    });
                    active_parts.insert(path);
                }
            }
            if lids.contains(path) {
                lid_parts.insert(path);
                active_parts.insert(path);
            }
        }
        let target_paths = scleras.keys().copied().chain(lid_parts.iter().copied()).collect();
        Self {
            irises,
            scleras,
            lid_parts,
            active_parts,
            target_paths,
        }
    }
}

struct PosedIris<'a> {
    side: &'a str,
    path: &'a SemanticPath,
    rows: &'a BTreeSet<u32>,
    surface: Surface,
    lo: [f32; 3],
    hi: [f32; 3],
}

fn count_crossings(iris: &PosedIris<'_>, positions: &[[f32; 3]], local_tris: &[[u32; 3]]) -> (usize, f64) {
    if local_tris.is_empty() {
        return (0, 0.0);
    }
    let Some(target) = surface(positions, local_tris) else {
        return (0, 0.0);
    };
    let hits = intersecting_faces_detailed(&iris.surface, &target, 0.0);
    if hits.crossing.is_empty() {
        (0, 0.0)
    } else {
        (hits.crossing.len(), hits.max_penetration_m)
    }
}

fn part_crossings(
    tree: &PartTree,
    targets: &GazeTargets<'_>,
    posed_irises: &[PosedIris<'_>],
    path: &SemanticPath,
    positions: &[[f32; 3]],
) -> (usize, f64) {
    let mut crossings = 0_usize;
    let mut max_depth = 0.0_f64;

    if let Some(regions) = targets.scleras.get(path) {
        for sclera in regions {
            for iris in posed_irises.iter().filter(|iris| iris.side == sclera.side) {
                let local: Vec<[u32; 3]> = sclera
                    .triangles
                    .iter()
                    .copied()
                    .filter(|&tri| overlaps_aabb(positions, tri, iris.lo, iris.hi))
                    .collect();
                let (c, d) = count_crossings(iris, positions, &local);
                crossings += c;
                max_depth = max_depth.max(d);
            }
        }
    }

    if targets.lid_parts.contains(path) {
        let mesh = &tree.parts[path];
        for iris in posed_irises {
            let same_part = iris.path == path;
            let local: Vec<[u32; 3]> = (0_u32..)
                .zip(mesh.indices.iter().copied())
                .filter(|&(row, tri)| {
                    (!same_part || !iris.rows.contains(&row)) && overlaps_aabb(positions, tri, iris.lo, iris.hi)
                })
                .map(|(_, tri)| tri)
                .collect();
            let (c, d) = count_crossings(iris, positions, &local);
            crossings += c;
            max_depth = max_depth.max(d);
        }
    }

    (crossings, max_depth)
}

pub fn check(
    tree: &PartTree,
    [up, down, left, right]: [&str; 4],
    lids: &[SemanticPath],
    manifest: &mut Manifest,
) -> Result<(), Error> {
    let targets = GazeTargets::collect(tree, lids);
    if targets.irises.is_empty() || targets.target_paths.is_empty() {
        return Ok(());
    }

    let rest = skinning(tree);
    let mut worst_depth = 0.0_f64;
    let mut worst_crossings = 0_usize;
    let mut note = String::new();
    let present = |name: &&str| tree.mapping.expressions.contains_key(*name);

    for x in [left, right].into_iter().filter(present).map(Some).chain([None]) {
        for y in [up, down].into_iter().filter(present).map(Some).chain([None]) {
            let names: Vec<_> = [x, y].into_iter().flatten().collect();
            if names.is_empty() {
                continue;
            }
            let binds: Vec<_> = names
                .iter()
                .flat_map(|&name| tree.mapping.expressions[name].iter().cloned())
                .map(|mut bind| {
                    bind.weight *= 0.5;
                    bind
                })
                .collect();

            let mut posed = BTreeMap::new();
            for &path in &targets.active_parts {
                let positions = skin_points(&morphed(path, &tree.parts[path], &binds)?, &rest)?;
                posed.insert(path, positions);
            }

            let posed_irises: Vec<PosedIris<'_>> = targets
                .irises
                .iter()
                .filter_map(|iris| {
                    let positions = &posed[iris.path];
                    let surf = surface(positions, &iris.triangles)?;
                    let (lo, hi) = triangles_aabb(positions, &iris.triangles);
                    Some(PosedIris {
                        side: iris.side,
                        path: iris.path,
                        rows: &iris.rows,
                        surface: surf,
                        lo,
                        hi,
                    })
                })
                .collect();

            for &path in &targets.target_paths {
                let (crossings, max_depth) = part_crossings(tree, &targets, &posed_irises, path, &posed[path]);
                let worse = max_depth
                    .total_cmp(&worst_depth)
                    .then_with(|| crossings.cmp(&worst_crossings))
                    .is_gt();
                if crossings > 0 && worse {
                    worst_depth = max_depth;
                    worst_crossings = crossings;
                    let noun = if crossings == 1 { "crossing" } else { "crossings" };
                    note = format!(
                        "iris clips {path} at {} (w = 0.5), {crossings} {noun}, signed clearance -{:.4} mm",
                        names.join(" + "),
                        max_depth * f64::from(MM_PER_M),
                    );
                }
            }
        }
    }

    if worst_crossings > 0 {
        entry(manifest, Kind::Suspect, "lookAt mid-gaze clearance", note);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use kata_model::{Attribute, Carry, Morph, MorphBind};

    use super::*;

    fn face_region_attr(mask: Vec<i32>) -> Attribute {
        Attribute {
            level: Level::Face,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(mask.into()),
            edges: None,
        }
    }

    fn quad_mesh(positions: Vec<[f32; 3]>, quads: &[[u32; 4]]) -> Mesh {
        let mut indices = Vec::with_capacity(quads.len() * 2);
        for &[a, b, c, d] in quads {
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(vec![4; quads.len()].into()),
            ..Mesh::default()
        }
    }

    /// Face with an open eye window surrounded by a rolled inner eyelid wall whose normals face the iris.
    fn open_socket_with_rolled_lid() -> Mesh {
        let outer = [
            [-0.030, -0.025, 0.010],
            [0.030, -0.025, 0.010],
            [0.030, 0.025, 0.010],
            [-0.030, 0.025, 0.010],
        ];
        let rim = [
            [-0.012, -0.008, 0.010],
            [0.012, -0.008, 0.010],
            [0.012, 0.008, 0.010],
            [-0.012, 0.008, 0.010],
        ];
        let wall_back = [
            [-0.012, -0.008, 0.004],
            [0.012, -0.008, 0.004],
            [0.012, 0.008, 0.004],
            [-0.012, 0.008, 0.004],
        ];
        let mut positions = Vec::new();
        positions.extend_from_slice(&outer);
        positions.extend_from_slice(&rim);
        positions.extend_from_slice(&wall_back);
        let mut quads = Vec::new();
        for i in 0..4_u32 {
            let n = (i + 1) % 4;
            quads.push([i, n, 4 + n, 4 + i]);
            quads.push([4 + i, 4 + n, 8 + n, 8 + i]);
        }
        quad_mesh(positions, &quads)
    }

    fn iris_quad(z: f32, half_w: f32, half_h: f32, morph_name: &str, delta: [f32; 3]) -> Mesh {
        let mut mesh = quad_mesh(
            vec![
                [-half_w, -half_h, z],
                [half_w, -half_h, z],
                [half_w, half_h, z],
                [-half_w, half_h, z],
            ],
            &[[0, 1, 2, 3]],
        );
        mesh.attributes
            .insert("region/eye.L.iris".into(), face_region_attr(vec![1]));
        mesh.morphs.push((
            morph_name.into(),
            Morph {
                positions: vec![delta; 4].into(),
                normals: None,
            },
        ));
        mesh
    }

    #[test]
    fn open_socket_with_rolled_inner_lid_wall_has_zero_false_positives() {
        let head_path: SemanticPath = "head.face".parse().expect("path");
        let iris_path: SemanticPath = "eye.iris".parse().expect("path");
        let iris = iris_quad(0.006, 0.007, 0.004, "look_down", [0.0, -0.001, 0.0]);
        let mut tree = PartTree::default();
        tree.parts.insert(head_path.clone(), open_socket_with_rolled_lid());
        tree.parts.insert(iris_path.clone(), iris);
        tree.mapping.expressions.insert(
            "eye.look_down".into(),
            vec![MorphBind {
                part: iris_path,
                morph: "look_down".into(),
                weight: 1.0,
            }],
        );

        let mut manifest = Manifest::new();
        check(
            &tree,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[head_path],
            &mut manifest,
        )
        .expect("check");
        assert!(manifest.is_empty(), "unexpected suspect entries: {manifest:?}");
    }

    #[test]
    fn true_mid_gaze_lid_and_sclera_crossings_emit_suspect_entries() {
        let head_path: SemanticPath = "head.face".parse().expect("path");
        let iris_path: SemanticPath = "eye.iris".parse().expect("path");
        let iris_lid = iris_quad(0.006, 0.007, 0.004, "look_down", [0.0, -0.012, 0.0]);
        let mut lid_tree = PartTree::default();
        lid_tree.parts.insert(head_path.clone(), open_socket_with_rolled_lid());
        lid_tree.parts.insert(iris_path.clone(), iris_lid);
        lid_tree.mapping.expressions.insert(
            "eye.look_down".into(),
            vec![MorphBind {
                part: iris_path.clone(),
                morph: "look_down".into(),
                weight: 1.0,
            }],
        );

        let mut lid_manifest = Manifest::new();
        check(
            &lid_tree,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[head_path],
            &mut lid_manifest,
        )
        .expect("lid check");
        assert_eq!(lid_manifest.len(), 1, "{lid_manifest:?}");
        assert!(matches!(lid_manifest[0].kind, Kind::Suspect));
        assert_eq!(lid_manifest[0].subject, "lookAt mid-gaze clearance");
        assert!(
            lid_manifest[0]
                .note
                .contains("iris clips head.face at eye.look_down (w = 0.5)")
        );
        assert!(lid_manifest[0].note.contains("crossing"));
        assert!(lid_manifest[0].note.contains("clearance -"));

        let sclera_path: SemanticPath = "eye.sclera".parse().expect("path");
        let mut sclera = quad_mesh(
            vec![
                [-0.012, -0.010, 0.003],
                [0.012, -0.010, 0.003],
                [0.012, 0.010, 0.003],
                [-0.012, 0.010, 0.003],
            ],
            &[[0, 1, 2, 3]],
        );
        sclera
            .attributes
            .insert("region/eye.L.sclera".into(), face_region_attr(vec![1]));
        let mut iris_sclera = quad_mesh(
            vec![
                [-0.006, -0.004, 0.005],
                [0.006, -0.004, 0.005],
                [0.006, 0.004, 0.005],
                [-0.006, 0.004, 0.005],
            ],
            &[[0, 1, 2, 3]],
        );
        iris_sclera
            .attributes
            .insert("region/eye.L.iris".into(), face_region_attr(vec![1]));
        iris_sclera.morphs.push((
            "look_up".into(),
            Morph {
                positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.008], [0.0, 0.0, -0.008]].into(),
                normals: None,
            },
        ));
        let mut sclera_tree = PartTree::default();
        sclera_tree.parts.insert(sclera_path, sclera);
        sclera_tree.parts.insert(iris_path.clone(), iris_sclera);
        sclera_tree.mapping.expressions.insert(
            "eye.look_up".into(),
            vec![MorphBind {
                part: iris_path,
                morph: "look_up".into(),
                weight: 1.0,
            }],
        );

        let mut sclera_manifest = Manifest::new();
        check(
            &sclera_tree,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[],
            &mut sclera_manifest,
        )
        .expect("sclera check");
        assert_eq!(sclera_manifest.len(), 1, "{sclera_manifest:?}");
        assert!(matches!(sclera_manifest[0].kind, Kind::Suspect));
        assert!(
            sclera_manifest[0]
                .note
                .contains("iris clips eye.sclera at eye.look_up (w = 0.5)")
        );
        assert!(sclera_manifest[0].note.contains("crossing"));
        assert!(sclera_manifest[0].note.contains("clearance -"));
    }
}
