//! Corner charts for shells whose front, reversed lining, and rim correspond to a source surface.

use super::{Resampled, Stencil, resample};
use glam::{DVec2, DVec3};
use kata_model::{Attribute, Carry, Column, Level, Mesh, Polygon, Values, insert_column};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

type Uv = [f32; 2];
type Station = [u64; 2];

const ATLAS_GUTTER: f64 = 0.1;

fn uv_column(uvs: Vec<Uv>) -> Attribute {
    Attribute {
        level: Level::Corner,
        carry: Carry::LinearInIsland,
        width: 2,
        values: Values::F32(uvs.into_iter().flatten().collect()),
        edges: None,
    }
}

fn bounds(coords: impl IntoIterator<Item = DVec2>) -> (DVec2, DVec2) {
    coords.into_iter().fold(
        (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY)),
        |(min, max), p| (min.min(p), max.max(p)),
    )
}

fn orientation(uvs: &[DVec2], sign: f64) -> bool {
    uvs[1..]
        .windows(2)
        .all(|pair| sign * (pair[0] - uvs[0]).perp_dot(pair[1] - uvs[0]) > 0.)
}

#[allow(clippy::cast_precision_loss)]
fn orient(mut uvs: Vec<DVec2>) -> Vec<DVec2> {
    if orientation(&uvs, -1.) {
        return uvs;
    }
    if orientation(&uvs, 1.) {
        for p in &mut uvs {
            p.x = -p.x;
        }
        return uvs;
    }
    let n = uvs.len() as f64;
    for (i, point) in uvs.iter_mut().enumerate() {
        *point = DVec2::from_angle(-TAU * i as f64 / n);
    }
    uvs
}

fn separates(a: [DVec2; 3], b: [DVec2; 3], sign: f64) -> bool {
    (0..3).any(|i| {
        let p = a[i];
        let edge = a[(i + 1) % 3] - p;
        b.iter().all(|q| sign * edge.perp_dot(*q - p) <= 0.)
    })
}

// A source layout can be copied as a wall only if its triangles have consistent
// orientation and disjoint interiors. Touching edges are normal within a chart.
fn wall_layout(source: &Mesh, uvs: &[Uv]) -> Option<bool> {
    let uv = |v: u32| DVec2::from_array(uvs[v as usize].map(f64::from));
    let [a, b, c] = source.indices.first()?.map(uv);
    let sign = (b - a).perp_dot(c - a).signum();
    let mut boxes = Vec::with_capacity(source.indices.len());
    for tri in source.indices.iter() {
        let points @ [a, b, c] = tri.map(uv);
        let area = sign * (b - a).perp_dot(c - a);
        if !area.is_finite() || area <= 0. {
            return None;
        }
        let (min, max) = bounds(points);
        boxes.push((min, max, points));
    }
    boxes.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
    for (i, &(min, max, a)) in boxes.iter().enumerate() {
        for &(other_min, other_max, b) in boxes[i + 1..].iter().take_while(|entry| entry.0.x < max.x) {
            if min.y < other_max.y && other_min.y < max.y && !separates(a, b, sign) && !separates(b, a, sign) {
                return None;
            }
        }
    }
    Some(sign > 0.)
}

struct RimQuad {
    ends: [Station; 2],
    length: f64,
    depths: [f64; 2],
}

impl RimQuad {
    fn new(corners: [u32; 4], ids: &[u64], positions: &[[f32; 3]]) -> Self {
        let [a, b, inner_b, inner_a] = corners.map(|p| p as usize);
        let pos = |i: usize| DVec3::from_array(positions[i].map(f64::from));
        Self {
            ends: [[ids[a], ids[inner_a]], [ids[b], ids[inner_b]]],
            length: pos(a).distance(pos(b)),
            depths: [pos(a).distance(pos(inner_a)), pos(b).distance(pos(inner_b))],
        }
    }

    fn chart(&self, start: f64) -> [DVec2; 4] {
        let end = start + self.length;
        let [a, b] = self.depths;
        [[start, 0.], [end, 0.], [end, -b], [start, -a]].map(DVec2::from_array)
    }
}

fn rim_runs(quads: &[RimQuad]) -> Vec<Vec<usize>> {
    let mut starts = BTreeMap::<Station, Vec<usize>>::new();
    let mut ends = BTreeMap::<Station, usize>::new();
    for (i, quad) in quads.iter().enumerate() {
        starts.entry(quad.ends[0]).or_default().push(i);
        *ends.entry(quad.ends[1]).or_default() += 1;
    }
    let joins = |station: Station| ends.get(&station) == Some(&1) && starts.get(&station).is_some_and(|s| s.len() == 1);
    let mut used = vec![false; quads.len()];
    let mut runs = Vec::new();
    // Open runs get their natural start. Remaining loops cut at their first polygon.
    let order = (0..quads.len())
        .filter(|&i| !joins(quads[i].ends[0]))
        .chain(0..quads.len());
    for mut i in order {
        if used[i] {
            continue;
        }
        let mut run = Vec::new();
        while !used[i] {
            used[i] = true;
            run.push(i);
            let end = quads[i].ends[1];
            if !joins(end) {
                break;
            }
            i = starts[&end][0];
        }
        runs.push(run);
    }
    runs
}

struct Charts {
    uv0: Vec<Vec<DVec2>>,
    uv1: Vec<Vec<DVec2>>,
    islands: Vec<Vec<usize>>,
}

impl Charts {
    fn new(polygons: usize) -> Self {
        Self {
            uv0: vec![Vec::new(); polygons],
            uv1: vec![Vec::new(); polygons],
            islands: Vec::new(),
        }
    }

    fn add_walls(
        &mut self,
        polygons: &[Polygon],
        front_end: usize,
        rim_start: usize,
        primary: (&[Uv], Option<bool>),
        source_atlas: Option<(&[Uv], bool)>,
        stencil: &Stencil,
    ) {
        let source_row = |corner: u32| stencil.rows[corner as usize][0].0 as usize;
        let source_coords = |poly: &Polygon, uv: &[Uv]| {
            poly.corners
                .iter()
                .map(|&corner| DVec2::from_array(uv[source_row(corner)].map(f64::from)))
                .collect::<Vec<_>>()
        };
        let (source_uv, primary_flip) = primary;
        let (min, max) = bounds(source_uv.iter().map(|p| DVec2::from_array(p.map(f64::from))));
        let shift = max.x - min.x + 1.;
        let mut next = max.x + 1.;
        let mut wall_atlas = [Vec::new(), Vec::new()];
        for (i, poly) in polygons[..rim_start].iter().enumerate() {
            let lining = poly.triangles.start >= front_end;
            let uv = source_coords(poly, source_uv);
            self.uv0[i] = if lining {
                match primary_flip {
                    Some(false) => uv.into_iter().map(|p| DVec2::new(next + (max.x - p.x), p.y)).collect(),
                    Some(true) => uv.into_iter().map(|p| p + DVec2::new(shift, 0.)).collect(),
                    None => {
                        let mut island = orient(uv);
                        let (lo, hi) = bounds(island.iter().copied());
                        for p in &mut island {
                            p.x = next + (p.x - lo.x);
                        }
                        next += hi.x - lo.x + 1.;
                        island
                    }
                }
            } else {
                uv
            };
            if let Some((uv, flip)) = source_atlas {
                let mut coords = source_coords(poly, uv);
                if lining != flip {
                    for p in &mut coords {
                        p.x = -p.x;
                    }
                }
                self.uv1[i] = coords;
                wall_atlas[usize::from(lining)].push(i);
            } else {
                self.uv1[i] = orient(self.uv0[i].clone());
                self.islands.push(vec![i]);
            }
        }
        self.islands
            .extend(wall_atlas.into_iter().filter(|wall| !wall.is_empty()));
    }

    fn add_rims(&mut self, polygons: &[Polygon], rim: &[RimQuad], from: usize, ids: &[u64]) -> Result<(), String> {
        if rim.iter().any(|q| q.length == 0. || q.depths.contains(&0.)) {
            return Err("shell rim needs nonzero edge lengths and thickness".into());
        }
        let (_, max) = bounds(self.uv0.iter().flatten().copied());
        let mut offset = max.x + 1.;
        for run in rim_runs(rim) {
            let mut next = 0.;
            let mut island = Vec::new();
            for i in run {
                let chart = rim[i].chart(next);
                let [[a, inner_a], [b, inner_b]] = rim[i].ends;
                let vertices = [a, b, inner_b, inner_a];
                let start = from + i * 2;
                let first = polygons.partition_point(|p| p.triangles.start < start);
                for (face, poly) in (first..)
                    .zip(&polygons[first..])
                    .take_while(|(_, p)| p.triangles.start < start + 2)
                {
                    for &corner in &poly.corners {
                        let k = vertices
                            .iter()
                            .position(|id| *id == ids[corner as usize])
                            .expect("rim corner");
                        self.uv0[face].push(chart[k] + DVec2::new(offset, 0.));
                        self.uv1[face].push(chart[k]);
                    }
                    island.push(face);
                }
                next += rim[i].length;
            }
            self.islands.push(island);
            offset += next + 1.;
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    fn add_connectors(&mut self, polygons: &[Polygon], first: usize) {
        let (_, max) = bounds(self.uv0.iter().flatten().copied());
        for (i, poly) in (first..).zip(&polygons[first..]) {
            let uv = orient(vec![DVec2::ZERO; poly.corners.len()]);
            self.uv0[i] = uv
                .iter()
                .map(|p| p + DVec2::new(3.0_f64.mul_add((i - first) as f64, max.x + 2.), 0.))
                .collect();
            self.uv1[i] = uv;
            self.islands.push(vec![i]);
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn pack(&mut self) {
        let width = (self.islands.len() as f64).sqrt().ceil() as usize;
        let cell = 1. / width as f64;
        let content = 2.0_f64.mul_add(-ATLAS_GUTTER, 1.);
        for (i, island) in self.islands.iter().enumerate() {
            let (min, max) = bounds(island.iter().flat_map(|&face| self.uv1[face].iter().copied()));
            let origin = DVec2::new((i % width) as f64, (i / width) as f64) * cell;
            for &face in island {
                for p in &mut self.uv1[face] {
                    *p = origin + cell * (ATLAS_GUTTER + content * (*p - min) / (max - min));
                }
            }
        }
    }
}

/// Resample a shell and generate texture corners using its ordered triangle ranges.
///
/// The first source-sized range is the front, followed by its reversed lining.
/// Consecutive rim quads occupy the next range, before any added lining connectors.
pub fn resample_shell(
    source: &Mesh,
    mut stencil: Stencil,
    rim_end: usize,
    normals: impl FnOnce(&[[f32; 3]], &[[u32; 3]]) -> Column<[f32; 3]>,
) -> Result<Resampled, String> {
    let parts = stencil.placement.as_ref().expect("shell placement");
    let normals = normals(&parts.positions, &stencil.indices);
    let atlas = source.column(Level::Corner, "uv1").and_then(|attr| match &attr.values {
        Values::F32(values) if attr.width == 2 => Some(values.as_chunks().0),
        _ => None,
    });
    let Some(source_uv) = source.uvs.as_deref().or(atlas) else {
        let mut sampled = resample(source, &stencil)?;
        sampled.mesh.normals = Some(normals);
        return Ok(sampled);
    };
    let layout = Mesh {
        indices: stencil.indices.clone(),
        polygon_sizes: stencil.polygon_sizes.clone(),
        ..Mesh::default()
    };
    let polygons = layout.polygons();
    let front_end = source.indices.len();
    let rim_start = polygons.partition_point(|p| p.triangles.start < 2 * front_end);
    let mut charts = Charts::new(polygons.len());
    let primary_flip = wall_layout(source, source_uv);
    let layout = source
        .uvs
        .as_ref()
        .and(atlas)
        .and_then(|uv| wall_layout(source, uv).map(|flip| (uv, flip)))
        .or_else(|| primary_flip.map(|flip| (source_uv, flip)));
    charts.add_walls(
        &polygons,
        front_end,
        rim_start,
        (source_uv, primary_flip),
        layout,
        &stencil,
    );
    let rims = stencil.indices[2 * front_end..rim_end]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[[a, b, c], [_, _, d]]| RimQuad::new([a, b, c, d], &parts.point_ids, &parts.positions))
        .collect::<Vec<_>>();
    charts.add_rims(&polygons, &rims, 2 * front_end, &parts.point_ids)?;
    let rim_end = polygons.partition_point(|p| p.triangles.start < rim_end);
    charts.add_connectors(&polygons, rim_end);
    charts.pack();
    split_and_resample(source, &mut stencil, &polygons, &charts, normals.to_vec())
}

fn split_and_resample(
    source: &Mesh,
    stencil: &mut Stencil,
    polygons: &[Polygon],
    charts: &Charts,
    mut normals: Vec<[f32; 3]>,
) -> Result<Resampled, String> {
    let placement = stencil.placement.as_mut().expect("shell placement");
    let mut positions = placement.positions.to_vec();
    let mut point_ids = placement.point_ids.to_vec();
    let mut indices = stencil.indices.to_vec();
    let mut uv0 = vec![[0.; 2]; positions.len()];
    let mut uv1 = uv0.clone();
    let mut assigned = vec![false; positions.len()];
    let mut rows = BTreeMap::new();
    for (face, poly) in polygons.iter().enumerate() {
        let corners = poly
            .corners
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let a = charts.uv0[face][k].as_vec2().to_array();
                let b = charts.uv1[face][k].as_vec2().to_array();
                let i = v as usize;
                let row = *rows
                    .entry((v, a.map(f32::to_bits), b.map(f32::to_bits)))
                    .or_insert_with(|| {
                        if std::mem::replace(&mut assigned[i], true) {
                            let row = positions.len();
                            positions.push(positions[i]);
                            normals.push(normals[i]);
                            point_ids.push(point_ids[i]);
                            stencil.rows.push(stencil.rows[i].clone());
                            uv0.push(a);
                            uv1.push(b);
                            row
                        } else {
                            uv0[i] = a;
                            uv1[i] = b;
                            i
                        }
                    });
                u32::try_from(row).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (tri, pair) in indices[poly.triangles.clone()].iter_mut().zip(corners[1..].windows(2)) {
            *tri = [corners[0], pair[0], pair[1]];
        }
    }
    placement.positions = positions.into();
    placement.point_ids = point_ids.into();
    stencil.indices = indices.into();
    let mut sampled = resample(source, stencil)?;
    sampled.mesh.uvs = Some(uv0.into());
    sampled.mesh.normals = Some(normals.into());
    insert_column(&mut sampled.mesh.attributes, "uv1", uv_column(uv1));
    Ok(sampled)
}
