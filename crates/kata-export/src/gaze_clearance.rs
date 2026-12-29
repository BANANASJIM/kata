//! Sample the linear combinations a viewer applies, including moving eyelids.
use std::collections::{BTreeMap, BTreeSet};

use kata_kernel::{morphed, skin_points, skinning};
use kata_lib::intersect::{Surface, intersecting_faces_detailed, surface};
use kata_lib::project::Projector;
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
    vertices: BTreeSet<u32>,
    triangles: Vec<[u32; 3]>,
}

struct ScleraRegion<'a> {
    side: &'a str,
    rows: Vec<u32>,
    triangles: Vec<[u32; 3]>,
}

struct GazeTargets<'a> {
    irises: Vec<IrisPart<'a>>,
    scleras: BTreeMap<&'a SemanticPath, Vec<ScleraRegion<'a>>>,
    lid_parts: BTreeSet<&'a SemanticPath>,
    excluded_lid_rows: BTreeMap<&'a SemanticPath, BTreeSet<u32>>,
    active_parts: BTreeSet<&'a SemanticPath>,
    target_paths: BTreeSet<&'a SemanticPath>,
}

impl<'a> GazeTargets<'a> {
    fn collect(tree: &'a PartTree, lids: &[SemanticPath]) -> Self {
        let mut irises = Vec::new();
        let mut scleras: BTreeMap<&'a SemanticPath, Vec<ScleraRegion<'a>>> = BTreeMap::new();
        let mut lid_parts = BTreeSet::new();
        let mut excluded_lid_rows: BTreeMap<&'a SemanticPath, BTreeSet<u32>> = BTreeMap::new();
        let mut active_parts = BTreeSet::new();

        for (path, mesh) in &tree.parts {
            for side in protocol().skeleton.sides.keys() {
                let iris_rows = region(mesh, &format!("region/eye.{side}.iris"));
                if !iris_rows.is_empty() {
                    let vertices = mesh.face_vertices(&iris_rows);
                    let triangles = iris_rows.iter().map(|&i| mesh.indices[i as usize]).collect();
                    excluded_lid_rows.entry(path).or_default().extend(&iris_rows);
                    irises.push(IrisPart {
                        side: side.as_str(),
                        path,
                        vertices,
                        triangles,
                    });
                    active_parts.insert(path);
                }
                let white = region(mesh, &format!("region/eye.{side}.sclera"));
                if !white.is_empty() {
                    let triangles = white.iter().map(|&i| mesh.indices[i as usize]).collect();
                    excluded_lid_rows.entry(path).or_default().extend(&white);
                    scleras.entry(path).or_default().push(ScleraRegion {
                        side: side.as_str(),
                        rows: white,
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
            excluded_lid_rows,
            active_parts,
            target_paths,
        }
    }
}

struct PosedIris<'a> {
    side: &'a str,
    samples: Vec<[f32; 3]>,
    surface: Surface,
    lo: [f32; 3],
    hi: [f32; 3],
}

#[derive(Default)]
struct WorstClip {
    breach_m: f64,
    crossings: usize,
    note: String,
}

impl WorstClip {
    fn update(&mut self, breach_m: f64, crossings: usize, note: impl FnOnce() -> String) {
        if breach_m <= 0.0 && crossings == 0 {
            return;
        }
        let worse = breach_m
            .total_cmp(&self.breach_m)
            .then_with(|| crossings.cmp(&self.crossings))
            .is_gt();
        if worse {
            self.breach_m = breach_m;
            self.crossings = crossings;
            self.note = note();
        }
    }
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

fn check_sclera(
    mesh: &Mesh,
    regions: &[ScleraRegion<'_>],
    posed_irises: &[PosedIris<'_>],
    path: &SemanticPath,
    positions: &[[f32; 3]],
    pose_label: &str,
    worst: &mut WorstClip,
) -> Result<(), Error> {
    let polygons = mesh.triangle_polygons();
    let mut signed_gap = 0.0_f64;
    let mut crossings = 0_usize;
    let mut cross_depth = 0.0_f64;

    for sclera in regions {
        let matching: Vec<_> = posed_irises.iter().filter(|iris| iris.side == sclera.side).collect();
        if matching.is_empty() {
            continue;
        }
        let projector =
            Projector::from_triangles(positions, sclera.triangles.clone(), Some(sclera.rows.clone().into()))
                .map_err(Error::Input)?
                .with_sides(&polygons);
        let samples: Vec<[f32; 3]> = matching.iter().flat_map(|iris| iris.samples.iter().copied()).collect();
        let gap = projector
            .closest_to_all(&samples)
            .iter()
            .filter_map(|hit| hit.signed_distance)
            .fold(0.0_f32, f32::min);
        signed_gap = signed_gap.min(f64::from(gap));

        for iris in matching {
            let local: Vec<[u32; 3]> = sclera
                .triangles
                .iter()
                .copied()
                .filter(|&tri| overlaps_aabb(positions, tri, iris.lo, iris.hi))
                .collect();
            let (c, d) = count_crossings(iris, positions, &local);
            crossings += c;
            cross_depth = cross_depth.max(d);
        }
    }

    let signed_breach = (-signed_gap).max(0.0);
    let breach = signed_breach.max(cross_depth);
    if breach > 0.0 || crossings > 0 {
        worst.update(breach, crossings, || {
            let noun = if crossings == 1 { "crossing" } else { "crossings" };
            let mm = f64::from(MM_PER_M);
            if signed_gap < 0.0 && signed_breach >= cross_depth {
                if crossings > 0 {
                    format!(
                        "iris clips {path} at {pose_label} (w = 0.5), {crossings} {noun}, signed clearance {:.4} mm",
                        signed_gap * mm,
                    )
                } else {
                    format!(
                        "iris clips {path} at {pose_label} (w = 0.5), signed clearance {:.4} mm",
                        signed_gap * mm,
                    )
                }
            } else {
                format!(
                    "iris clips {path} at {pose_label} (w = 0.5), {crossings} {noun}, crossing clearance -{:.4} mm",
                    cross_depth * mm,
                )
            }
        });
    }
    Ok(())
}

fn check_lids(
    mesh: &Mesh,
    excluded: Option<&BTreeSet<u32>>,
    posed_irises: &[PosedIris<'_>],
    path: &SemanticPath,
    positions: &[[f32; 3]],
    pose_label: &str,
    worst: &mut WorstClip,
) {
    let mut crossings = 0_usize;
    let mut max_depth = 0.0_f64;

    for iris in posed_irises {
        let local: Vec<[u32; 3]> = (0_u32..)
            .zip(mesh.indices.iter().copied())
            .filter(|&(row, tri)| {
                excluded.is_none_or(|rows| !rows.contains(&row)) && overlaps_aabb(positions, tri, iris.lo, iris.hi)
            })
            .map(|(_, tri)| tri)
            .collect();
        let (c, d) = count_crossings(iris, positions, &local);
        crossings += c;
        max_depth = max_depth.max(d);
    }

    if crossings > 0 {
        worst.update(max_depth, crossings, || {
            let noun = if crossings == 1 { "crossing" } else { "crossings" };
            format!(
                "iris clips {path} at {pose_label} (w = 0.5), {crossings} {noun}, crossing clearance -{:.4} mm",
                max_depth * f64::from(MM_PER_M),
            )
        });
    }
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
    let mut worst = WorstClip::default();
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
                    let samples = iris.vertices.iter().map(|&v| positions[v as usize]).collect();
                    Some(PosedIris {
                        side: iris.side,
                        samples,
                        surface: surf,
                        lo,
                        hi,
                    })
                })
                .collect();

            let pose_label = names.join(" + ");
            for &path in &targets.target_paths {
                let mesh = &tree.parts[path];
                let positions = &posed[path];
                if let Some(regions) = targets.scleras.get(path) {
                    check_sclera(mesh, regions, &posed_irises, path, positions, &pose_label, &mut worst)?;
                }
                if targets.lid_parts.contains(path) {
                    check_lids(
                        mesh,
                        targets.excluded_lid_rows.get(path),
                        &posed_irises,
                        path,
                        positions,
                        &pose_label,
                        &mut worst,
                    );
                }
            }
        }
    }

    if !worst.note.is_empty() {
        entry(manifest, Kind::Suspect, "lookAt mid-gaze clearance", worst.note);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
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

    fn sclera_patch(z: f32) -> Mesh {
        let mut sclera = quad_mesh(
            vec![
                [-0.012, -0.010, z],
                [0.012, -0.010, z],
                [0.012, 0.010, z],
                [-0.012, 0.010, z],
            ],
            &[[0, 1, 2, 3]],
        );
        sclera
            .attributes
            .insert("region/eye.L.sclera".into(), face_region_attr(vec![1]));
        sclera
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
        assert!(lid_manifest[0].note.contains("crossing clearance -"));
        assert!(!lid_manifest[0].note.contains("signed clearance"));

        let sclera_path: SemanticPath = "eye.sclera".parse().expect("path");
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
        sclera_tree.parts.insert(sclera_path, sclera_patch(0.003));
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
        assert!(sclera_manifest[0].note.contains("signed clearance -2.0000 mm"));
    }

    fn grid_dome(radius: f32, span_deg: f32, n: u16) -> Mesh {
        let mut positions = Vec::new();
        for j in 0..=n {
            let lat = (-span_deg + 2.0 * span_deg * f32::from(j) / f32::from(n)).to_radians();
            for i in 0..=n {
                let lon = (-span_deg + 2.0 * span_deg * f32::from(i) / f32::from(n)).to_radians();
                positions.push([
                    radius * lon.sin() * lat.cos(),
                    radius * lat.sin(),
                    radius * lon.cos() * lat.cos(),
                ]);
            }
        }
        let mut quads = Vec::new();
        let stride = u32::from(n) + 1;
        for j in 0..u32::from(n) {
            for i in 0..u32::from(n) {
                let a = j * stride + i;
                quads.push([a, a + 1, a + stride + 1, a + stride]);
            }
        }
        quad_mesh(positions, &quads)
    }

    #[test]
    fn full_non_intersecting_iris_burial_behind_sclera_emits_suspect_entry() {
        // 1. Planar burial: iris starts in front of sclera (z=0.005 vs 0.003) and moves completely
        // behind sclera (z=0.001 at w=0.5) with zero triangle crossings.
        let sclera_path: SemanticPath = "eye.sclera".parse().expect("path");
        let iris_path: SemanticPath = "eye.iris".parse().expect("path");
        let iris = iris_quad(0.005, 0.005, 0.004, "look_down", [0.0, 0.0, -0.008]);
        let mut tree = PartTree::default();
        tree.parts.insert(sclera_path.clone(), sclera_patch(0.003));
        tree.parts.insert(iris_path.clone(), iris);
        tree.mapping.expressions.insert(
            "eye.look_down".into(),
            vec![MorphBind {
                part: iris_path.clone(),
                morph: "look_down".into(),
                weight: 1.0,
            }],
        );

        let mut manifest = Manifest::new();
        check(
            &tree,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[],
            &mut manifest,
        )
        .expect("burial check");
        assert_eq!(manifest.len(), 1, "{manifest:?}");
        assert!(matches!(manifest[0].kind, Kind::Suspect));
        assert_eq!(
            manifest[0].note,
            "iris clips eye.sclera at eye.look_down (w = 0.5), signed clearance -2.0000 mm"
        );

        // 2. Concentric spherical chord shortening: a curved sclera dome (R = 0.012) with a concentric
        // iris (R = 0.0124) rotated 25 deg on yaw and pitch linearly shortens at diagonal w = 0.5,
        // burying the entire iris behind the dome without intersecting any sclera triangle.
        let mut dome_sclera = grid_dome(0.0120, 45.0, 12);
        let sclera_quads = dome_sclera.indices.len() / 2;
        dome_sclera
            .attributes
            .insert("region/eye.L.sclera".into(), face_region_attr(vec![1; sclera_quads]));

        let mut dome_iris = grid_dome(0.0124, 12.0, 4);
        let iris_quads = dome_iris.indices.len() / 2;
        dome_iris
            .attributes
            .insert("region/eye.L.iris".into(), face_region_attr(vec![1; iris_quads]));
        let turn_left = glam::Quat::from_rotation_y(25.0_f32.to_radians());
        let turn_up = glam::Quat::from_rotation_x(-25.0_f32.to_radians());
        let morph_from = |q: glam::Quat| Morph {
            positions: dome_iris
                .positions
                .iter()
                .map(|&p| (q * Vec3::from(p) - Vec3::from(p)).to_array())
                .collect(),
            normals: None,
        };
        dome_iris.morphs.push(("look_left".into(), morph_from(turn_left)));
        dome_iris.morphs.push(("look_up".into(), morph_from(turn_up)));

        let mut dome_tree = PartTree::default();
        dome_tree.parts.insert(sclera_path, dome_sclera);
        dome_tree.parts.insert(iris_path.clone(), dome_iris);
        for (expr, morph) in [("eye.look_left", "look_left"), ("eye.look_up", "look_up")] {
            dome_tree.mapping.expressions.insert(
                expr.into(),
                vec![MorphBind {
                    part: iris_path.clone(),
                    morph: morph.into(),
                    weight: 1.0,
                }],
            );
        }

        let mut dome_manifest = Manifest::new();
        check(
            &dome_tree,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[],
            &mut dome_manifest,
        )
        .expect("dome check");
        assert_eq!(dome_manifest.len(), 1, "{dome_manifest:?}");
        assert!(matches!(dome_manifest[0].kind, Kind::Suspect));
        assert!(
            dome_manifest[0]
                .note
                .contains("iris clips eye.sclera at eye.look_left + eye.look_up (w = 0.5)"),
            "{}",
            dome_manifest[0].note
        );
        assert!(
            dome_manifest[0].note.contains("signed clearance -") && !dome_manifest[0].note.contains("crossing"),
            "{}",
            dome_manifest[0].note
        );
    }

    #[test]
    fn combined_lids_and_sclera_part_does_not_double_count_crossings() {
        let head_path: SemanticPath = "head.face".parse().expect("path");
        let sclera_path: SemanticPath = "eye.sclera".parse().expect("path");
        let iris_path: SemanticPath = "eye.iris".parse().expect("path");

        // Iris clears the rolled lid wall but tilts through the sclera at w = 0.5.
        let mut iris = quad_mesh(
            vec![
                [-0.006, -0.004, 0.006],
                [0.006, -0.004, 0.006],
                [0.006, 0.004, 0.006],
                [-0.006, 0.004, 0.006],
            ],
            &[[0, 1, 2, 3]],
        );
        iris.attributes
            .insert("region/eye.L.iris".into(), face_region_attr(vec![1]));
        iris.morphs.push((
            "look_up".into(),
            Morph {
                positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.010], [0.0, 0.0, -0.010]].into(),
                normals: None,
            },
        ));

        let head = open_socket_with_rolled_lid();
        let sclera = sclera_patch(0.003);

        // Separate parts baseline.
        let mut separate = PartTree::default();
        separate.parts.insert(head_path.clone(), head.clone());
        separate.parts.insert(sclera_path, sclera.clone());
        separate.parts.insert(iris_path.clone(), iris.clone());
        separate.mapping.expressions.insert(
            "eye.look_up".into(),
            vec![MorphBind {
                part: iris_path.clone(),
                morph: "look_up".into(),
                weight: 1.0,
            }],
        );
        let mut sep_manifest = Manifest::new();
        check(
            &separate,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[head_path],
            &mut sep_manifest,
        )
        .expect("separate check");
        assert_eq!(sep_manifest.len(), 1, "{sep_manifest:?}");

        // Combined part carrying both lids and sclera in one mesh.
        let n_head = u32::try_from(head.positions.len()).expect("small mesh");
        let mut positions = head.positions.to_vec();
        positions.extend_from_slice(&sclera.positions);
        let mut indices = head.indices.to_vec();
        indices.extend(sclera.indices.iter().map(|tri| tri.map(|v| v + n_head)));
        let head_polys = head.indices.len() / 2;
        let sclera_polys = sclera.indices.len() / 2;
        let mut mask = vec![0_i32; head_polys];
        mask.extend(std::iter::repeat_n(1_i32, sclera_polys));
        let mut combined_mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(vec![4; head_polys + sclera_polys].into()),
            ..Mesh::default()
        };
        combined_mesh
            .attributes
            .insert("region/eye.L.sclera".into(), face_region_attr(mask));

        let combined_path: SemanticPath = "head.combined".parse().expect("path");
        let mut combined = PartTree::default();
        combined.parts.insert(combined_path.clone(), combined_mesh);
        combined.parts.insert(iris_path.clone(), iris);
        combined.mapping.expressions.insert(
            "eye.look_up".into(),
            vec![MorphBind {
                part: iris_path,
                morph: "look_up".into(),
                weight: 1.0,
            }],
        );
        let mut comb_manifest = Manifest::new();
        check(
            &combined,
            ["eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"],
            &[combined_path],
            &mut comb_manifest,
        )
        .expect("combined check");
        assert_eq!(comb_manifest.len(), 1, "{comb_manifest:?}");

        // Crossing count and clearance must be identical (zero double-counting of sclera triangles).
        let sep_suffix = sep_manifest[0]
            .note
            .strip_prefix("iris clips eye.sclera ")
            .expect("separate sclera note");
        let comb_suffix = comb_manifest[0]
            .note
            .strip_prefix("iris clips head.combined ")
            .expect("combined note");
        assert_eq!(comb_suffix, sep_suffix);
    }
}
