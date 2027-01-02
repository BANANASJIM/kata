#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
mod bevel;
mod bridge;
mod floor;
pub mod guide;
mod inset;
mod inspect;
mod plan;
mod rotate;
mod row;
pub mod slide;
mod strip;
pub mod subdivide_region;
mod symmetry;
mod trace;
use kata_model::{Mesh, Polygon};
use plan::{Edge, Plan};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default, Deserialize, Serialize)]
pub struct Cage {
    positions: Vec<[f32; 3]>,
    point_ids: Vec<u64>,
    corner_points: Vec<u32>,
    #[serde(skip_serializing)]
    corner_groups: Vec<u32>,
    face_sizes: Vec<u32>,
    face_ids: Vec<u64>,
    #[serde(default, skip_serializing)]
    pub(super) face_regions: BTreeMap<String, Vec<bool>>,
}

#[derive(Serialize)]
struct Sources {
    offsets: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl Sources {
    fn new(rows: Vec<Vec<(u32, f32)>>) -> Self {
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for row in rows {
            for (i, w) in row {
                indices.push(i);
                weights.push(w);
            }
            offsets.push(indices.len());
        }
        Self {
            offsets,
            indices,
            weights,
        }
    }
}

#[derive(Serialize)]
pub struct Stencil {
    #[serde(flatten)]
    cage: Cage,
    point_sources: Sources,
    point_origins: Vec<Vec<u64>>,
    edge_origins: Vec<(plan::Key, BTreeSet<plan::Key>)>,
    corner_sources: Sources,
    face_parents: Vec<Vec<u32>>,
    new_region: Option<(String, usize)>,
}

fn fan(face: &[u32]) -> impl Iterator<Item = [u32; 3]> {
    face[1..].windows(2).map(|p| [face[0], p[0], p[1]])
}

impl Cage {
    fn parse_mesh(&self) -> Result<Mesh, String> {
        if self.point_ids.len() != self.positions.len() {
            return Err("point_ids and positions must have the same length".into());
        }
        if self.face_ids.len() != self.face_sizes.len() {
            return Err("face_ids and face_sizes must have the same length".into());
        }
        if self.point_ids.iter().collect::<BTreeSet<_>>().len() != self.point_ids.len() {
            return Err("cage points need unique stable IDs".into());
        }
        if !self.positions.iter().flatten().all(|v| v.is_finite()) {
            return Err("cage positions must be finite".into());
        }
        let mut indices = Vec::new();
        let mut rest = self.corner_points.as_slice();
        for (face_idx, &size) in self.face_sizes.iter().enumerate() {
            if size < 3 || size as usize > rest.len() {
                return Err("invalid polygon size".into());
            }
            let (face, tail) = rest.split_at(size as usize);
            rest = tail;
            if face.iter().any(|&v| v as usize >= self.positions.len()) {
                return Err(format!("polygon {face_idx} references an unknown point"));
            }
            if face.iter().collect::<BTreeSet<_>>().len() != face.len() {
                return Err(format!("polygon {face_idx} repeats a control point"));
            }
            indices.extend(fan(face));
        }
        if !rest.is_empty() {
            return Err("extra corners".into());
        }
        let mesh = Mesh {
            positions: self.positions.clone().into(),
            point_ids: Some(self.point_ids.clone().into()),
            indices: indices.into(),
            polygon_sizes: Some(self.face_sizes.clone().into()),
            face_ids: Some(self.face_ids.clone().into()),
            ..Mesh::default()
        };
        mesh.validate()?;
        Ok(mesh)
    }

    fn validated(&self) -> Result<Vec<Polygon>, String> {
        let mesh = self.parse_mesh()?;
        crate::subd::validate_cage(&mesh)?;
        Ok(mesh.polygons())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validated().map(drop)
    }

    pub fn metrics(&self) -> Result<Value, String> {
        let mesh = self.parse_mesh()?;
        Ok(inspect::metrics(&Plan::new(self, mesh.polygons(), "")))
    }

    pub fn trace(&self, edge: Edge, mode: &str) -> Result<Value, String> {
        let mesh = self.parse_mesh()?;
        trace::trace_loop(&Plan::new(self, mesh.polygons(), ""), edge, mode)
    }

    pub fn subdivide_region(&self, spec: &subdivide_region::SubdivideRegionSpec) -> Result<(Stencil, Value), String> {
        subdivide_region::subdivide_region(self, spec)
    }

    pub fn edge_slide(&self, spec: &slide::EdgeSlideSpec) -> Result<(Stencil, Value), String> {
        slide::edge_slide(self, spec)
    }

    pub fn edit(&self, name: &str, params: &Value) -> Result<(Stencil, Value), String> {
        let faces = self.validated()?;
        if self.corner_groups.len() != self.corner_points.len() {
            return Err("need one group per corner".into());
        }
        let action: Action = serde_json::from_value(serde_json::json!({(name):params})).map_err(|e| e.to_string())?;
        let mut p = Plan::new(self, faces, name);
        let before = inspect::metrics(&p);
        apply_action(&mut p, action)?;
        let (stencil, mut report) = p.finish()?;
        report["before"] = before;
        report["after"] = stencil.cage.metrics()?;
        Ok((stencil, report))
    }
}

fn dispatch_mirror<A, B>(p: &mut Plan<'_>, mirror: bool, single: A, mirrored: B) -> Result<(), String>
where
    A: FnOnce(&mut Plan<'_>) -> Result<(), String>,
    B: FnOnce(&mut Plan<'_>) -> Result<(), String>,
{
    p.mirror_snap = mirror;
    if mirror { mirrored(p) } else { single(p) }
}

#[allow(clippy::too_many_lines)]
fn apply_action(p: &mut Plan<'_>, action: Action) -> Result<(), String> {
    match action {
        Action::RingInsert { edge, fraction, mirror } => dispatch_mirror(
            p,
            mirror,
            |p| strip::insert(p, &[edge], fraction, &[]),
            |p| strip::insert_mirrored(p, &[edge], fraction, &[]),
        ),
        Action::RingRemove {
            vertices,
            closed,
            mirror,
        } => dispatch_mirror(
            p,
            mirror,
            |p| strip::remove(p, &vertices, closed),
            |p| strip::remove_mirrored(p, &vertices, closed),
        ),
        Action::Resample {
            vertices,
            closed,
            count,
            transition,
            all_quad,
            mirror,
        } => dispatch_mirror(
            p,
            mirror,
            |p| row::resample(p, &vertices, count, closed, transition, all_quad),
            |p| row::resample_mirrored(p, &vertices, count, closed, transition, all_quad),
        ),
        Action::Densify { edges, stops, mirror } => dispatch_mirror(
            p,
            mirror,
            |p| strip::insert(p, &edges, 0.5, &stops),
            |p| strip::insert_mirrored(p, &edges, 0.5, &stops),
        ),
        Action::Reroute { edge, to, mirror } => dispatch_mirror(
            p,
            mirror,
            |p| rotate::reroute(p, edge, to),
            |p| rotate::reroute_mirrored(p, edge, to),
        ),
        Action::PoleMove { pole, toward, mirror } => dispatch_mirror(
            p,
            mirror,
            |p| rotate::move_pole(p, pole, toward),
            |p| rotate::move_pole_mirrored(p, pole, toward),
        ),
        Action::RollIn {
            vertices,
            offsets,
            region,
            close,
            mirror,
        } => {
            p.region = region;
            dispatch_mirror(
                p,
                mirror,
                |p| strip::roll(p, &vertices, &offsets, close),
                |p| strip::roll_mirrored(p, &vertices, &offsets, close),
            )
        }
        Action::PatchReplace {
            polygons,
            positions,
            faces,
            all_quad,
            mirror,
        } => dispatch_mirror(
            p,
            mirror,
            |p| bridge::replace(p, &polygons, &positions, &faces, all_quad),
            |p| bridge::replace_mirrored(p, &polygons, &positions, &faces, all_quad),
        ),
        Action::SurfaceLayer {
            polygons,
            offset,
            region,
            mirror,
        } => {
            p.region = Some(region);
            dispatch_mirror(
                p,
                mirror,
                |p| bridge::layer(p, &polygons, offset),
                |p| bridge::layer_mirrored(p, &polygons, offset),
            )
        }
        Action::Inset {
            polygons,
            thickness_m,
            depth_m,
            boundary,
            mirror,
        } => dispatch_mirror(
            p,
            mirror,
            |p| inset::inset(p, &polygons, thickness_m, depth_m, boundary),
            |p| inset::inset_mirrored(p, &polygons, thickness_m, depth_m, boundary),
        ),
        Action::Bevel {
            vertices,
            width_m,
            closed,
            segments,
            mirror,
        } => dispatch_mirror(
            p,
            mirror,
            |p| bevel::bevel(p, &vertices, width_m, closed, segments),
            |p| bevel::bevel_mirrored(p, &vertices, width_m, closed, segments),
        ),
        Action::Crease { sharpness, mirror } => {
            if mirror {
                symmetry::require_x_symmetry(p)?;
            }
            crate::subd::crease::check(f64::from(sharpness))
        }
    }
}

const fn default_true() -> bool {
    true
}

const fn default_one() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    RingInsert {
        edge: Edge,
        fraction: f32,
        #[serde(default)]
        mirror: bool,
    },
    RingRemove {
        vertices: Vec<u32>,
        closed: bool,
        #[serde(default)]
        mirror: bool,
    },
    Resample {
        vertices: Vec<u32>,
        closed: bool,
        count: usize,
        transition: Option<usize>,
        #[serde(default)]
        all_quad: bool,
        #[serde(default)]
        mirror: bool,
    },
    Densify {
        edges: Vec<Edge>,
        stops: Vec<usize>,
        #[serde(default)]
        mirror: bool,
    },
    Reroute {
        edge: Edge,
        to: u32,
        #[serde(default)]
        mirror: bool,
    },
    PoleMove {
        pole: u32,
        toward: u32,
        #[serde(default)]
        mirror: bool,
    },
    RollIn {
        vertices: Vec<u32>,
        offsets: Vec<Vec<[f32; 3]>>,
        region: Option<String>,
        close: bool,
        #[serde(default)]
        mirror: bool,
    },
    PatchReplace {
        polygons: Vec<usize>,
        positions: Vec<[f32; 3]>,
        faces: Vec<Vec<u32>>,
        #[serde(default = "default_true")]
        all_quad: bool,
        #[serde(default)]
        mirror: bool,
    },
    SurfaceLayer {
        polygons: Vec<usize>,
        offset: [f32; 3],
        region: String,
        #[serde(default)]
        mirror: bool,
    },
    Inset {
        polygons: Vec<usize>,
        thickness_m: f32,
        #[serde(default)]
        depth_m: f32,
        #[serde(default = "default_true")]
        boundary: bool,
        #[serde(default)]
        mirror: bool,
    },
    Bevel {
        vertices: Vec<u32>,
        width_m: f32,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_one")]
        segments: usize,
        #[serde(default)]
        mirror: bool,
    },
    Crease {
        sharpness: f32,
        #[serde(default)]
        mirror: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_cage(n: usize) -> Cage {
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for y in 0..n {
            for x in 0..n {
                positions.push([x as f32, y as f32, 0.0]);
                point_ids.push((100 + y * n + x) as u64);
            }
        }
        let mut corner_points = Vec::new();
        let mut face_sizes = Vec::new();
        let mut face_ids = Vec::new();
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i = (y * n + x) as u32;
                corner_points.extend([i, i + 1, i + n as u32 + 1, i + n as u32]);
                face_sizes.push(4);
                face_ids.push((700 + y * (n - 1) + x) as u64);
            }
        }
        let corner_groups = corner_points.clone();
        Cage {
            positions,
            point_ids,
            corner_points,
            corner_groups,
            face_sizes,
            face_ids,
            face_regions: BTreeMap::new(),
        }
    }

    #[test]
    fn metrics_reports_defects_without_throwing() {
        let mut cage = grid_cage(3);
        let ok = cage.metrics().expect("valid grid metrics");
        assert_eq!(ok["valid"], true);
        assert_eq!(ok["quad_count"], 4);
        assert_eq!(ok["tri_count"], 0);
        assert_eq!(ok["ngon_count"], 0);
        assert_eq!(ok["max_valence"], 4);

        // Flip one face and verify metrics does not throw.
        cage.corner_points[12..16].reverse();
        let flipped = cage.metrics().expect("flipped metrics");
        assert_eq!(flipped["valid"], false);
        assert_eq!(flipped["flipped_faces"], serde_json::json!([703]));
        assert_eq!(flipped["non_manifold_edges"], serde_json::json!([]));
    }

    #[test]
    fn trace_loop_and_ring_on_grid() {
        let cage = grid_cage(4);
        let loop_res = cage.trace([5, 6], "loop").expect("trace loop");
        assert_eq!(loop_res["closed"], false);
        assert_eq!(loop_res["point_ids"], serde_json::json!([104, 105, 106, 107]));

        let ring_res = cage.trace([1, 5], "ring").expect("trace ring");
        assert_eq!(ring_res["closed"], false);
        assert_eq!(ring_res["face_ids"].as_array().expect("faces").len(), 3);
        assert_eq!(ring_res["edges"].as_array().expect("edges").len(), 4);

        assert!(cage.trace([0, 5], "loop").is_err());
        assert!(cage.trace([0, 1], "bad").is_err());
    }

    fn tube_cage(n: usize, rings: usize) -> Cage {
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for z in 0..rings {
            for i in 0..n {
                let angle = (i as f32) * std::f32::consts::TAU / (n as f32);
                positions.push([angle.cos(), angle.sin(), z as f32]);
                point_ids.push((100 + z * n + i) as u64);
            }
        }
        let mut corner_points = Vec::new();
        let mut face_sizes = Vec::new();
        let mut face_ids = Vec::new();
        for z in 0..(rings - 1) {
            for i in 0..n {
                let j = (i + 1) % n;
                let a = (z * n + i) as u32;
                let b = (z * n + j) as u32;
                let c = ((z + 1) * n + j) as u32;
                let d = ((z + 1) * n + i) as u32;
                corner_points.extend([a, b, c, d]);
                face_sizes.push(4);
                face_ids.push((700 + z * n + i) as u64);
            }
        }
        let corner_groups = corner_points.clone();
        Cage {
            positions,
            point_ids,
            corner_points,
            corner_groups,
            face_sizes,
            face_ids,
            face_regions: BTreeMap::new(),
        }
    }

    #[test]
    fn inset_bowtie_and_open_boundary_stay_manifold_all_quad() {
        let cage = grid_cage(3);
        let (_, report) = cage
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0, 3], "thickness_m": 0.2, "depth_m": 0.0, "boundary": true}),
            )
            .expect("bowtie inset");
        assert_eq!(report["after"]["valid"], true);
        assert_eq!(report["after"]["tri_count"], 0);
        assert_eq!(report["after"]["ngon_count"], 0);
        assert_eq!(report["after"]["quad_count"], 12);
        assert_eq!(report["inner_vertices"].as_array().expect("inner_vertices").len(), 8);

        let (stencil, open_rep) = cage
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0, 2], "thickness_m": 0.2, "depth_m": 0.0, "boundary": false}),
            )
            .expect("open boundary inset");
        assert_eq!(open_rep["after"]["valid"], true);
        assert_eq!(open_rep["after"]["tri_count"], 0);
        assert_eq!(open_rep["after"]["ngon_count"], 0);
        assert_eq!(open_rep["border_faces"].as_array().expect("border_faces").len(), 2);
        // Every point on the x=0 midline remains bit-exact at 0.0.
        let midline_count = stencil.cage.positions.iter().filter(|p| p[0] == 0.0).count();
        assert_eq!(midline_count, 3);
    }

    #[test]
    fn bevel_closed_boundary_and_interior_kite_are_all_quad() {
        let tube = tube_cage(8, 4);
        let loop_verts: Vec<u32> = (8..16).collect();
        for segments in [1usize, 2] {
            let (_, rep) = tube
                .edit(
                    "bevel",
                    &serde_json::json!({"vertices": loop_verts, "width_m": 0.2, "closed": true, "segments": segments}),
                )
                .expect("closed bevel");
            assert_eq!(rep["after"]["valid"], true);
            assert_eq!(rep["after"]["tri_count"], 0);
            assert_eq!(rep["after"]["ngon_count"], 0);
            assert_eq!(rep["bevel_faces"].as_array().expect("bevel_faces").len(), 8 * segments);
        }

        let grid = grid_cage(5);
        // Interior 2-edge chain: vertices 6 -> 11 -> 16 (column 1, rows 1..=3).
        assert!(
            grid.edit(
                "bevel",
                &serde_json::json!({"vertices": [6, 11, 16], "width_m": 0.2, "closed": false, "segments": 1}),
            )
            .is_err()
        );
        let (_, rep2) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [6, 11, 16], "width_m": 0.2, "closed": false, "segments": 2}),
            )
            .expect("interior bevel segments=2");
        assert_eq!(rep2["after"]["valid"], true);
        assert_eq!(rep2["after"]["tri_count"], 0);
        assert_eq!(rep2["after"]["ngon_count"], 0);
        assert_eq!(rep2["after"]["non_manifold_edges"], serde_json::json!([]));
        assert_eq!(rep2["after"]["flipped_faces"], serde_json::json!([]));

        // Single interior edge: vertices 6 -> 11.
        let (_, rep1) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [6, 11], "width_m": 0.2, "closed": false, "segments": 2}),
            )
            .expect("single interior edge bevel");
        assert_eq!(rep1["after"]["valid"], true);
        assert_eq!(rep1["after"]["tri_count"], 0);
        assert_eq!(rep1["after"]["ngon_count"], 0);
    }

    #[test]
    fn mirrored_crease_and_inset_succeed_on_coincident_sealed_lip_cage() {
        // Two symmetric sheets (upper y >= 0, lower y <= 0) whose inner rims are coincident along y = 0
        // (both at x = 0 and at x = +/- 0.01), joining at shared mouth corners (+/- 0.02, 0, 0).
        // Deliberately store lower -X vertices before upper -X vertices to prove topology (not index order) pairs them.
        let positions = vec![
            // Upper outer row (y = +0.01): 0..5
            [-0.02, 0.01, 0.0], // 0: u_out_R2
            [-0.01, 0.01, 0.0], // 1: u_out_R1
            [0.0, 0.01, 0.0],   // 2: u_out_M
            [0.01, 0.01, 0.0],  // 3: u_out_L1
            [0.02, 0.01, 0.0],  // 4: u_out_L2
            // Shared corners: 5, 6
            [-0.02, 0.0, 0.0], // 5: corner_R
            [0.02, 0.0, 0.0],  // 6: corner_L
            // Coincident rim vertices (y = 0) with scrambled index order on -X:
            [0.01, 0.0, 0.0],  // 7: u_rim_L1 (coincident with 10)
            [0.0, 0.0, 0.0],   // 8: u_rim_M  (coincident with 11)
            [-0.01, 0.0, 0.0], // 9: l_rim_R1 (coincident with 12) -- LOWER before UPPER on -X!
            [0.01, 0.0, 0.0],  // 10: l_rim_L1 (coincident with 7)
            [0.0, 0.0, 0.0],   // 11: l_rim_M  (coincident with 8)
            [-0.01, 0.0, 0.0], // 12: u_rim_R1 (coincident with 9)
            // Lower outer row (y = -0.01): 13..18
            [-0.02, -0.01, 0.0], // 13: l_out_R2
            [-0.01, -0.01, 0.0], // 14: l_out_R1
            [0.0, -0.01, 0.0],   // 15: l_out_M
            [0.01, -0.01, 0.0],  // 16: l_out_L1
            [0.02, -0.01, 0.0],  // 17: l_out_L2
            // Outer cheek columns closing the mouth corners into manifold fans: 18..24
            [-0.03, 0.01, 0.0],  // 18: cheek_top_R
            [-0.03, 0.0, 0.0],   // 19: cheek_mid_R
            [-0.03, -0.01, 0.0], // 20: cheek_bot_R
            [0.03, 0.01, 0.0],   // 21: cheek_top_L
            [0.03, 0.0, 0.0],    // 22: cheek_mid_L
            [0.03, -0.01, 0.0],  // 23: cheek_bot_L
        ];
        let faces = vec![
            // Upper strip (4 quads, CCW in +Z)
            vec![5, 12, 1, 0],
            vec![12, 8, 2, 1],
            vec![8, 7, 3, 2],
            vec![7, 6, 4, 3],
            // Lower strip (4 quads, CCW in +Z)
            vec![13, 14, 9, 5],
            vec![14, 15, 11, 9],
            vec![15, 16, 10, 11],
            vec![16, 17, 6, 10],
            // Outer cheeks around shared mouth corners 5 and 6 (4 quads, CCW in +Z)
            vec![18, 19, 5, 0],
            vec![19, 20, 13, 5],
            vec![6, 22, 21, 4],
            vec![17, 23, 22, 6],
        ];
        let n_pts = positions.len();
        let n_faces = faces.len();
        let corner_points: Vec<u32> = faces.iter().flatten().copied().collect();
        let corner_groups = corner_points.clone();
        let cage = Cage {
            positions,
            point_ids: (100..100 + n_pts as u64).collect(),
            corner_points,
            corner_groups,
            face_sizes: vec![4; n_faces],
            face_ids: (700..700 + n_faces as u64).collect(),
            face_regions: BTreeMap::new(),
        };

        let polygons = cage.validated().expect("polygons");
        let plan = Plan::new(&cage, polygons, "crease");
        let sym = symmetry::require_x_symmetry(&plan).expect("coincident lips are symmetric");
        // Midline coincident vertices map strictly to themselves.
        assert_eq!(sym.mirror_vert[8], 8);
        assert_eq!(sym.mirror_vert[11], 11);
        // Off-midline coincident vertices map upper <-> upper and lower <-> lower despite reversed index order.
        assert_eq!(sym.mirror_vert[7], 12);
        assert_eq!(sym.mirror_vert[12], 7);
        assert_eq!(sym.mirror_vert[10], 9);
        assert_eq!(sym.mirror_vert[9], 10);

        let (_, crease_rep) = cage
            .edit("crease", &serde_json::json!({"sharpness": 2.0, "mirror": true}))
            .expect("mirrored crease on coincident-lip cage");
        assert_eq!(crease_rep["after"]["valid"], true);

        let (_, inset_rep) = cage
            .edit(
                "inset",
                &serde_json::json!({"polygons": [3], "thickness_m": 0.002, "depth_m": 0.0, "boundary": true, "mirror": true}),
            )
            .expect("mirrored inset on coincident-lip cage");
        assert_eq!(inset_rep["after"]["valid"], true);
        assert_eq!(inset_rep["after"]["quad_count"], 20);

        // Truly asymmetric cage (shift one upper outer vertex) must still be refused.
        let mut asym = cage;
        asym.positions[4][0] += 0.002;
        assert!(
            asym.edit("crease", &serde_json::json!({"sharpness": 2.0, "mirror": true}))
                .is_err()
        );
    }

    #[test]
    fn bevel_clamp_reporting_normal_oversized_and_kite_floor() {
        let grid = grid_cage(5);

        // Normal width on boundary-to-boundary interior chain: no clamping, finite max_width_m ~ 0.9.
        let (_, normal) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [2, 7, 12, 17, 22], "width_m": 0.2, "closed": false, "segments": 1}),
            )
            .expect("normal bevel");
        assert_eq!(normal["clamped_vertices"], 0);
        let max_w = normal["max_width_m"].as_f64().expect("finite max_width_m");
        assert!(max_w.is_finite() && max_w >= 0.2);
        assert!((max_w - 0.9).abs() < 1e-5, "expected ~0.9, got {max_w}");
        assert!(normal.get("warnings").is_none());

        // Exact max_width_m should not trigger false positive clamping from rounding.
        let (_, at_limit) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [2, 7, 12, 17, 22], "width_m": 0.9, "closed": false, "segments": 1}),
            )
            .expect("at-limit bevel");
        assert_eq!(at_limit["clamped_vertices"], 0);
        assert!(at_limit.get("warnings").is_none());

        // Oversized width: clamped_vertices > 0, max_width_m ~ 0.9, actionable clamp warning.
        let (_, oversized) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [2, 7, 12, 17, 22], "width_m": 10.0, "closed": false, "segments": 1}),
            )
            .expect("oversized bevel");
        assert_eq!(oversized["clamped_vertices"], 10);
        let over_max = oversized["max_width_m"].as_f64().expect("finite max_width_m");
        assert!(over_max < 10.0);
        assert!((over_max - 0.9).abs() < 1e-5, "expected ~0.9, got {over_max}");
        let warnings = oversized["warnings"].as_array().expect("clamp warning");
        assert_eq!(warnings.len(), 1);
        let msg = warnings[0].as_str().expect("warning string");
        assert!(
            msg.contains("clamped") && msg.contains("0.900000"),
            "unexpected warning: {msg}"
        );

        // Interior segments=2 with small width_m hitting MIN_KITE_FRAC must NOT report clamping.
        for (chain, expected_max) in [(&[6u32, 11, 16][..], 0.9), (&[6u32, 11][..], 0.6)] {
            let (_, small_kite) = grid
                .edit(
                    "bevel",
                    &serde_json::json!({"vertices": chain, "width_m": 0.05, "closed": false, "segments": 2}),
                )
                .expect("small interior kite bevel");
            assert_eq!(small_kite["clamped_vertices"], 0);
            let kite_max = small_kite["max_width_m"].as_f64().expect("finite max_width_m");
            assert!(
                (kite_max - expected_max).abs() < 1e-5,
                "expected ~{expected_max}, got {kite_max}"
            );
            assert!(small_kite.get("warnings").is_none());
        }

        // Interior single-edge segments=2 with oversized width_m reports DOUBLE_KITE_MAX_FRAC limit (0.6).
        let (_, over_kite) = grid
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [6, 11], "width_m": 10.0, "closed": false, "segments": 2}),
            )
            .expect("oversized single interior kite bevel");
        assert_eq!(over_kite["clamped_vertices"], 6);
        let over_kite_max = over_kite["max_width_m"].as_f64().expect("finite max_width_m");
        assert!((over_kite_max - 0.6).abs() < 1e-5, "expected ~0.6, got {over_kite_max}");
        let kite_warn = over_kite["warnings"].as_array().expect("kite clamp warning")[0]
            .as_str()
            .expect("warning string");
        assert!(
            kite_warn.contains("clamped") && kite_warn.contains("0.600000"),
            "unexpected warning: {kite_warn}"
        );
    }

    #[test]
    fn bevel_mirrored_aggregates_clamped_vertices_across_both_sides() {
        // Centered X-symmetric 5x3 unit grid: x in [-2..=2], y in [0..=2].
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for y in 0..3usize {
            for x in 0..5usize {
                positions.push([x as f32 - 2.0, y as f32, 0.0]);
                point_ids.push((100 + y * 5 + x) as u64);
            }
        }
        let mut corner_points = Vec::new();
        let mut face_sizes = Vec::new();
        let mut face_ids = Vec::new();
        for y in 0..2usize {
            for x in 0..4usize {
                let i = (y * 5 + x) as u32;
                corner_points.extend([i, i + 1, i + 6, i + 5]);
                face_sizes.push(4);
                face_ids.push((700 + y * 4 + x) as u64);
            }
        }
        let corner_groups = corner_points.clone();
        let cage = Cage {
            positions,
            point_ids,
            corner_points,
            corner_groups,
            face_sizes,
            face_ids,
            face_regions: BTreeMap::new(),
        };

        // Chain along x = +1 (indices 3, 8, 13); mirror along x = -1 (indices 1, 6, 11) is disjoint.
        let (_, one_side) = cage
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [3, 8, 13], "width_m": 10.0, "closed": false, "segments": 1, "mirror": false}),
            )
            .expect("single-side oversized bevel");
        assert_eq!(one_side["clamped_vertices"], 6);

        let (_, mirrored) = cage
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [3, 8, 13], "width_m": 10.0, "closed": false, "segments": 1, "mirror": true}),
            )
            .expect("mirrored oversized bevel");
        assert_eq!(mirrored["clamped_vertices"], 12);
        let max_w = mirrored["max_width_m"].as_f64().expect("finite max_width_m");
        assert!((max_w - 0.9).abs() < 1e-5, "expected ~0.9, got {max_w}");
        let warnings = mirrored["warnings"].as_array().expect("mirrored clamp warning");
        assert_eq!(warnings.len(), 1);
        let msg = warnings[0].as_str().expect("warning string");
        assert!(
            msg.contains("12 vertex(es)") && msg.contains("clamped") && msg.contains("0.900000"),
            "unexpected warning: {msg}"
        );

        let (_, mirrored_ok) = cage
            .edit(
                "bevel",
                &serde_json::json!({"vertices": [3, 8, 13], "width_m": 0.2, "closed": false, "segments": 1, "mirror": true}),
            )
            .expect("mirrored normal bevel");
        assert_eq!(mirrored_ok["clamped_vertices"], 0);
        assert!(mirrored_ok.get("warnings").is_none());
    }

    #[test]
    fn inset_clamp_reporting_normal_oversized_and_pure_extrude() {
        let unit_quad = grid_cage(2);

        // Normal inset: no clamping, finite max_thickness_m ~ 0.45 >= thickness_m.
        let (_, normal) = unit_quad
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0], "thickness_m": 0.2, "depth_m": 0.0, "boundary": true}),
            )
            .expect("normal inset");
        assert_eq!(normal["clamped_vertices"], 0);
        let max_t = normal["max_thickness_m"].as_f64().expect("finite max_thickness_m");
        assert!(max_t.is_finite() && max_t >= 0.2);
        assert!((max_t - 0.45).abs() < 1e-5, "expected ~0.45, got {max_t}");
        assert!(normal.get("warnings").is_none());

        // Exact limit should not falsely report clamping.
        let (_, at_limit) = unit_quad
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0], "thickness_m": 0.45, "depth_m": 0.0, "boundary": true}),
            )
            .expect("at-limit inset");
        assert_eq!(at_limit["clamped_vertices"], 0);
        assert!(at_limit.get("warnings").is_none());

        // Oversized inset: clamped_vertices == 4, max_thickness_m ~ 0.45 < thickness_m, warning emitted.
        let (_, oversized) = unit_quad
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0], "thickness_m": 10.0, "depth_m": 0.0, "boundary": true}),
            )
            .expect("oversized inset");
        assert_eq!(oversized["clamped_vertices"], 4);
        let over_max = oversized["max_thickness_m"].as_f64().expect("finite max_thickness_m");
        assert!(over_max < 10.0);
        assert!((over_max - 0.45).abs() < 1e-5, "expected ~0.45, got {over_max}");
        let warnings = oversized["warnings"].as_array().expect("inset clamp warning");
        assert_eq!(warnings.len(), 1);
        let msg = warnings[0].as_str().expect("warning string");
        assert!(
            msg.contains("clamped") && msg.contains("0.450000"),
            "unexpected warning: {msg}"
        );

        // Pure extrude (thickness_m == 0.0): no clamping, max_thickness_m == null, no warning.
        let (_, extrude) = unit_quad
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0], "thickness_m": 0.0, "depth_m": 0.1, "boundary": true}),
            )
            .expect("pure extrude inset");
        assert_eq!(extrude["clamped_vertices"], 0);
        assert!(extrude["max_thickness_m"].is_null());
        assert!(extrude.get("warnings").is_none());

        // OneRimOpen sliding sectors (boundary=false on grid_cage(3)) report ~0.9 limit.
        let grid = grid_cage(3);
        let (_, open_over) = grid
            .edit(
                "inset",
                &serde_json::json!({"polygons": [0, 2], "thickness_m": 2.0, "depth_m": 0.0, "boundary": false}),
            )
            .expect("oversized open-boundary inset");
        assert_eq!(open_over["clamped_vertices"], 3);
        let open_max = open_over["max_thickness_m"].as_f64().expect("finite max_thickness_m");
        assert!((open_max - 0.9).abs() < 1e-5, "expected ~0.9, got {open_max}");
        let open_warn = open_over["warnings"].as_array().expect("open clamp warning")[0]
            .as_str()
            .expect("warning string");
        assert!(
            open_warn.contains("clamped") && open_warn.contains("0.900000"),
            "unexpected warning: {open_warn}"
        );
    }
}
