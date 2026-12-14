use super::{Profile, Span};
use crate::tissue::contact::prism;
use glam::DVec3;
use kata_lib::subd::{Smoothing, fair};
use kata_model::{Mesh, element_id};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Discretization {
    layers: u32,
    rigid: String,
    support: String,
    fat: String,
    materials: BTreeMap<String, serde_json::Map<String, Value>>,
    skin: Value,
    solver: Value,
}

pub struct Piece {
    pub cage: Mesh,
    pub system: Value,
    pub pins: Value,
    pub missing: Vec<String>,
    pub shared_rigid: Value,
}

struct Grid {
    sides: usize,
    rows: usize,
    layers: usize,
}

impl Grid {
    const fn id(&self, r: usize, layer: usize, k: usize) -> usize {
        if layer == 0 {
            self.sides * self.rows * (self.layers + 1) + r
        } else {
            ((self.layers + 1 - layer) * self.rows + r) * self.sides + k % self.sides
        }
    }

    fn samples(&self, p: &Profile) -> Result<Vec<DVec3>, String> {
        let rays = p
            .axis
            .rays(u32::try_from(self.sides).map_err(|_| "sides overflow")?, 0.)?;
        let mut nodes = vec![DVec3::ZERO; self.id(self.rows, 0, 0)];
        for (i, ring) in p.rings.iter().enumerate() {
            let center = p.axis.center(ring.t, ring.offset_m)?;
            nodes[self.id(i, 0, 0)] = center;
            for (j, (&r, dir)) in ring.core_m.iter().zip(&rays).enumerate() {
                for k in 1..=self.layers {
                    let scale = ratio(k, self.layers);
                    nodes[self.id(i, k, j)] = center + dir * (scale * r);
                }
                nodes[self.id(i, self.layers + 1, j)] = center + dir * (r + ring.fat_m);
            }
        }
        Ok(nodes)
    }

    fn cage(&self, nodes: &[DVec3], profile: &Profile) -> Mesh {
        let n = self.rows * self.sides;
        let positions: Vec<_> = nodes[..n].iter().map(|p| p.as_vec3().to_array()).collect();
        let mut indices = vec![];
        let mut ids = Vec::with_capacity(n);
        let mut faces = Vec::new();
        for (i, ring) in profile.rings.iter().enumerate() {
            for j in 0..self.sides {
                ids.push(element_id(&[ring.t.to_bits(), j as u64, self.sides as u64]));
                if i + 1 < self.rows {
                    let pt = |r, k| u32::try_from(self.id(r, self.layers + 1, k)).expect("skin fits u32");
                    let q = [pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)];
                    indices.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                }
            }
        }
        for pair in indices.as_chunks::<2>().0 {
            faces.push(element_id(
                &[pair[0][0], pair[0][1], pair[0][2], pair[1][2]].map(|i| ids[i as usize]),
            ));
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(vec![4; faces.len()].into()),
            face_ids: Some(faces.into()),
            point_ids: Some(ids.into()),
            ..Mesh::default()
        }
    }

    fn cells(&self, row: usize, k: usize, j: usize) -> impl Iterator<Item = [usize; 4]> {
        let triangles = |i| {
            let a = self.id(i, k - 1, j);
            let b = self.id(i, k, j);
            let c = self.id(i, k, j + 1);
            let d = self.id(i, k - 1, j + 1);
            [[a, b, c], [a, c, d]]
        };
        triangles(row)
            .into_iter()
            .zip(triangles(row + 1))
            .take(if k == 1 { 1 } else { 2 })
            .flat_map(|(a, b)| prism(a, b))
    }
}

fn ratio(a: usize, b: usize) -> f64 {
    let count = |n| f64::from(u32::try_from(n).expect("layer count fits u32"));
    count(a) / count(b)
}

fn label<'a>(p: &'a Profile, d: &'a Discretization, spans: &'a [Span], k: usize) -> (&'a str, &'a str) {
    let layers = d.layers as usize;
    if k > layers {
        return (&d.fat, &d.fat);
    }
    let r = f64::midpoint(ratio(k - 1, layers), ratio(k, layers));
    spans
        .iter()
        .filter(|s| s.range[0] <= r && r < s.range[1])
        .map(|s| (s.name.as_str(), p.materials[&s.name].as_str()))
        .min_by_key(|(_, m)| *m != d.rigid)
        .unwrap_or((&d.support, &d.support))
}

fn grid(p: &Profile, d: &Discretization) -> Result<Grid, String> {
    let sides = p.rings.first().map_or(0, |r| r.core_m.len());
    let rows = p.rings.len();
    if sides < 3
        || rows < 2
        || d.layers == 0
        || p.sectors.len() != rows - 1
        || p.rings.windows(2).any(|w| w[0].t >= w[1].t)
        || p.rings
            .iter()
            .any(|r| r.core_m.len() != sides || r.core_m.iter().any(|v| *v <= 0.) || r.fat_m <= 0.)
        || p.sectors.iter().any(|row| row.len() != sides)
    {
        return Err("check increasing rings, positive core and fat, sectors per interval, and layers".into());
    }
    if d.fat == d.support
        || d.rigid == d.fat
        || d.rigid == d.support
        || p.materials.contains_key(&d.fat)
        || p.materials.contains_key(&d.support)
    {
        return Err("use distinct rigid, support and fat keys and reserve support and fat block names".into());
    }
    for s in p.sectors.iter().flatten().flatten() {
        let [a, b] = s.range;
        if a < 0. || b > 1. || a >= b || !p.materials.contains_key(&s.name) {
            return Err(format!("invalid span or unknown material for {}", s.name));
        }
    }
    Ok(Grid {
        sides,
        rows,
        layers: d.layers as usize,
    })
}

pub fn build(p: &Profile, d: &Discretization) -> Result<Piece, String> {
    let g = grid(p, d)?;
    let nodes = g.samples(p)?;
    let cage = g.cage(&nodes, p);
    let mut fixed = BTreeMap::new();
    let mut shared = BTreeMap::<usize, BTreeSet<&str>>::new();
    let mut groups = BTreeMap::<&str, (&str, Vec<[usize; 4]>)>::new();
    for (i, row) in p.sectors.iter().enumerate() {
        for (j, sector) in row.iter().enumerate() {
            for k in 1..=g.layers + 1 {
                let (name, material) = label(p, d, sector, k);
                let (_, cells) = groups.entry(name).or_insert((material, vec![]));
                for cell in g.cells(i, k, j) {
                    if material == d.rigid {
                        for id in cell {
                            let owner = *fixed.entry(id).or_insert(name);
                            if owner != name {
                                shared.entry(id).or_default().extend([owner, name]);
                            }
                        }
                    }
                    cells.push(cell);
                }
            }
        }
    }
    let missing = p
        .materials
        .keys()
        .filter(|s| !groups.contains_key(s.as_str()))
        .cloned()
        .collect();
    let mut pins = BTreeMap::<_, Vec<_>>::new();
    for (id, name) in fixed {
        pins.entry(name).or_default().push((id, nodes[id].to_array()));
    }
    let mut blocks = BTreeMap::new();
    let mut rigid_faces = BTreeMap::new();
    let axis = p.axis.basis()?.0;
    for (name, (material, cells)) in groups {
        let mut block = d
            .materials
            .get(material)
            .ok_or_else(|| format!("missing material {material}"))?
            .clone();
        if material == d.rigid {
            rigid_faces.insert(name, super::super::audit::boundary(cells.iter().copied())?);
        }
        block.insert("cells".into(), json!(cells));
        block.insert("fiber".into(), json!(axis.to_array()));
        blocks.insert(name, block);
    }
    let system = json!({"nodes":nodes.into_iter().map(|v| v.to_array()).collect::<Vec<_>>(),
        "blocks":blocks,"patches":{},"skin":d.skin,"solver":d.solver,"rigid_faces":rigid_faces});
    Ok(Piece {
        cage,
        system,
        pins: json!(pins),
        missing,
        shared_rigid: json!(shared),
    })
}

// Project the fairing step back onto the material rays. Stations, protected
// points, joint coordinates and prescribed fat thickness keep their meaning.
pub(super) fn smooth(p: &mut Profile, request: &Smoothing, level: u32) -> Result<(), String> {
    let g = Grid {
        sides: p.rings[0].core_m.len(),
        rows: p.rings.len(),
        layers: 0,
    };
    let cage = g.cage(&g.samples(p)?, p);
    let (result, _) = fair(&cage, request, level)?;
    let count = u32::try_from(g.sides).map_err(|_| "sides overflow")?;
    let rays = p.axis.rays(count, 0.)?;
    let (axis, side) = p.axis.basis()?;
    let deltas: Vec<_> = result
        .positions
        .iter()
        .zip(cage.positions.iter())
        .map(|(&a, &b)| DVec3::from(a.map(f64::from)) - DVec3::from(b.map(f64::from)))
        .collect();
    for (ring, row) in p.rings.iter_mut().zip(deltas.chunks_exact(g.sides)) {
        // A fixed ray also fixes its origin. A fully mobile ring can follow
        // the smooth centerline instead of inheriting polygonal kinks.
        let center = if row.contains(&DVec3::ZERO) {
            DVec3::ZERO
        } else {
            row.iter().sum::<DVec3>() / f64::from(count)
        };
        ring.offset_m[0] += center.dot(side);
        ring.offset_m[1] += center.dot(axis.cross(side));
        for ((r, delta), ray) in ring.core_m.iter_mut().zip(row).zip(&rays) {
            *r += (*delta - center).dot(*ray);
            if *r <= 0. {
                return Err(format!("fairing exhausted the core at station {}", ring.t));
            }
        }
    }
    Ok(())
}
