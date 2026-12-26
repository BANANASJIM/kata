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
}
