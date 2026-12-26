//! Keep the affine constraints of a fit in the original bind frame. Targets and guide samples stay external.
use super::{Cage, DMat3, DVec3, Mesh, Settings, Slide, Topology, boundary, double, polar_rotation};
use kata_model::MM_PER_M;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize, Deserialize)]
struct Group {
    points: Vec<(u64, [f64; 3])>,
    direction: Option<[f64; 3]>,
    normal: Option<[f64; 3]>,
}

#[derive(Serialize, Deserialize)]
struct BoundaryLock {
    mode: boundary::Mode,
    points: Vec<(u64, [f64; 3])>,
    center: [f64; 3],
    normal: Option<[f64; 3]>,
}

#[derive(Serialize, Deserialize)]
pub struct Constraints {
    groups: BTreeMap<String, Group>,
    separate: Option<super::separation::Separation>,
    curves: BTreeMap<String, BTreeSet<u64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    boundary_locks: BTreeMap<String, BoundaryLock>,
}

impl Slide {
    pub(super) fn axis(&self) -> Result<DVec3, String> {
        match (self.direction, self.normal) {
            (Some(v), None) | (None, Some(v)) => DVec3::from(v)
                .try_normalize()
                .ok_or_else(|| "give a nonzero slide vector".into()),
            _ => Err("slide needs exactly one of direction (line) or normal (plane)".into()),
        }
    }
}

impl Settings {
    pub fn constraints(&self, mesh: &Mesh) -> Result<Constraints, String> {
        let cage = Cage::new(mesh)?;
        let keys = mesh.point_keys();
        let fixed: BTreeSet<_> = cage.controls(&self.fixed)?.into_iter().collect();
        let points = |indices: BTreeSet<usize>| {
            indices
                .into_iter()
                .map(|i| {
                    let v = cage.first[i];
                    (keys[v], double(mesh.positions[v]).to_array())
                })
                .collect()
        };
        let mut groups = BTreeMap::new();
        if !fixed.is_empty() {
            groups.insert(
                "fixed".into(),
                Group {
                    points: points(fixed.clone()),
                    direction: None,
                    normal: None,
                },
            );
        }
        for (i, slide) in self.slides.iter().enumerate() {
            let axis = slide.axis()?.to_array();
            let selected = cage
                .controls(&slide.vertices)?
                .into_iter()
                .filter(|v| !fixed.contains(v))
                .collect();
            groups.insert(
                format!("slides.{i}"),
                Group {
                    points: points(selected),
                    direction: slide.direction.map(|_| axis),
                    normal: slide.normal.map(|_| axis),
                },
            );
        }
        let mut curves = BTreeMap::new();
        for (name, curve) in &self.curves {
            let ids = cage
                .controls(curve.chain.as_deref().unwrap_or_default())?
                .into_iter()
                .map(|v| keys[cage.first[v]])
                .collect();
            curves.insert(name.clone(), ids);
        }
        let mut boundary_locks = BTreeMap::new();
        if !self.boundary_locks.is_empty() {
            let topology = Topology::new(&cage.base(Vec::new(), false))?;
            for (name, spec) in &self.boundary_locks {
                let controls = spec
                    .controls(&cage, &topology)
                    .map_err(|why| format!("boundary_locks[{name:?}]: {why}"))?;
                let origin = boundary::center(&cage.positions, &controls);
                let normal = if spec.mode == boundary::Mode::Planar {
                    Some(
                        boundary::plane(&cage.positions, &controls, origin)
                            .map_err(|why| format!("boundary_locks[{name:?}]: {why}"))?
                            .to_array(),
                    )
                } else {
                    None
                };
                let pts = controls
                    .iter()
                    .map(|&i| {
                        let v = cage.first[i];
                        (keys[v], double(mesh.positions[v]).to_array())
                    })
                    .collect();
                boundary_locks.insert(
                    name.clone(),
                    BoundaryLock {
                        mode: spec.mode,
                        points: pts,
                        center: origin.to_array(),
                        normal,
                    },
                );
            }
        }
        Ok(Constraints {
            groups,
            curves,
            separate: self.separate.clone(),
            boundary_locks,
        })
    }
}

impl Group {
    fn residual(&self, offset: DVec3) -> DVec3 {
        match (self.normal, self.direction) {
            (Some(axis), _) => offset.project_onto_normalized(axis.into()),
            (_, Some(axis)) => offset.reject_from_normalized(axis.into()),
            _ => offset,
        }
    }
}

impl Constraints {
    pub(in crate::subd) fn guide(
        pins: &BTreeMap<u64, [f32; 3]>,
        chain: &[(u64, f64)],
        plane: Option<([f64; 3], [f64; 3])>,
    ) -> Self {
        let mut groups = BTreeMap::new();
        if !pins.is_empty() {
            groups.insert(
                "pins".into(),
                Group {
                    points: pins.iter().map(|(&id, &p)| (id, double(p).to_array())).collect(),
                    direction: None,
                    normal: None,
                },
            );
        }
        if let Some((origin, normal)) = plane {
            groups.insert(
                "plane".into(),
                Group {
                    points: chain.iter().map(|&(id, _)| (id, origin)).collect(),
                    direction: None,
                    normal: Some(normal),
                },
            );
        }
        Self {
            groups,
            separate: None,
            curves: BTreeMap::new(),
            boundary_locks: BTreeMap::new(),
        }
    }

    /// Whether nothing has to stay in place.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty() && self.separate.is_none() && self.boundary_locks.is_empty()
    }

    #[must_use]
    pub fn check(&self, mesh: &Mesh) -> Value {
        let mut positions = BTreeMap::<u64, Vec<usize>>::new();
        for (v, &id) in mesh.point_keys().iter().enumerate() {
            positions.entry(id).or_default().push(v);
        }
        let mut groups = json!({});
        let mut ok = true;
        for (name, group) in &self.groups {
            let mut missing = Vec::new();
            let mut violated = 0;
            let mut worst = Value::Null;
            let mut max = None;
            for &(id, origin) in &group.points {
                let Some(vertices) = positions.get(&id) else {
                    missing.push(id);
                    continue;
                };
                let mut failed = false;
                for &v in vertices {
                    let point = double(mesh.positions[v]);
                    let error = group.residual(point - DVec3::from(origin));
                    let distance = error.length();
                    let rounding = f64::from(f32::EPSILON) * point.length().max(DVec3::from(origin).length());
                    failed |= distance > rounding;
                    if max.is_none_or(|m| distance > m) {
                        let curves: Vec<_> = self
                            .curves
                            .iter()
                            .filter(|(_, ids)| ids.contains(&id))
                            .map(|(n, _)| n)
                            .collect();
                        max = Some(distance);
                        worst = json!({"point_id":id,"vertex":v,"curves":curves,
                            "residual_mm":(error * f64::from(MM_PER_M)).to_array(),"rounding_m":rounding});
                    }
                }
                violated += usize::from(failed);
            }
            ok &= missing.is_empty() && violated == 0;
            groups[name] = json!({"points":group.points.len(),"normal":group.normal,"direction":group.direction,
                "violated":violated,"missing_ids":missing,"max_mm":max.map(|m| m*f64::from(MM_PER_M)),"worst":worst});
        }
        if let Some(rule) = &self.separate {
            let check = rule.check(mesh).unwrap_or_else(|reason| json!({"unknown":reason}));
            ok &= check["violated"] == 0;
            groups["separate"] = check;
        }
        for (name, lock) in &self.boundary_locks {
            let (lock_ok, entry) = self.check_boundary_lock(lock, mesh, &positions);
            ok &= lock_ok;
            groups[format!("boundary_locks.{name}")] = entry;
        }
        json!({"satisfied":ok,"groups":groups,"target":"unknown","guide_distances":"unknown"})
    }

    fn check_boundary_lock(
        &self,
        lock: &BoundaryLock,
        mesh: &Mesh,
        positions: &BTreeMap<u64, Vec<usize>>,
    ) -> (bool, Value) {
        struct Present {
            id: u64,
            origin: DVec3,
            coords: Vec<(usize, DVec3)>,
        }

        let mut missing = Vec::new();
        let mut present = Vec::new();
        for &(id, origin) in &lock.points {
            let Some(vertices) = positions.get(&id) else {
                missing.push(id);
                continue;
            };
            let coords = vertices.iter().map(|&v| (v, double(mesh.positions[v]))).collect();
            present.push(Present {
                id,
                origin: DVec3::from(origin),
                coords,
            });
        }
        let rigid_frame = if lock.mode == boundary::Mode::Rigid && !present.is_empty() {
            let rest_center = DVec3::from(lock.center);
            let cur_center = present.iter().map(|p| p.coords[0].1).sum::<DVec3>() / present.len() as f64;
            let across = present.iter().fold(DMat3::ZERO, |m, item| {
                let q = item.coords[0].1 - cur_center;
                let p = item.origin - rest_center;
                m + DMat3::from_cols(q * p.x, q * p.y, q * p.z)
            });
            Some((cur_center, rest_center, polar_rotation(across)))
        } else {
            None
        };
        let mut violated = 0;
        let mut worst = Value::Null;
        let mut max = None;
        let center = DVec3::from(lock.center);
        for item in &present {
            let mut failed = false;
            for &(v, point) in &item.coords {
                let error = match lock.mode {
                    boundary::Mode::Fixed => point - item.origin,
                    boundary::Mode::Planar => {
                        (point - center).project_onto_normalized(DVec3::from(lock.normal.expect("planar normal")))
                    }
                    boundary::Mode::Rigid => {
                        let (to, from, turn) = rigid_frame.expect("nonempty rigid lock");
                        point - (to + turn * (item.origin - from))
                    }
                };
                let distance = error.length();
                let scale = point.length().max(item.origin.length()).max(1.0);
                let factor = if lock.mode == boundary::Mode::Rigid { 8.0 } else { 1.0 };
                let rounding = f64::from(f32::EPSILON) * scale * factor;
                failed |= distance > rounding;
                if max.is_none_or(|m| distance > m) {
                    let curves: Vec<_> = self
                        .curves
                        .iter()
                        .filter(|(_, ids)| ids.contains(&item.id))
                        .map(|(n, _)| n)
                        .collect();
                    max = Some(distance);
                    worst = json!({
                        "point_id": item.id,
                        "vertex": v,
                        "curves": curves,
                        "residual_mm": (error * f64::from(MM_PER_M)).to_array(),
                        "rounding_m": rounding,
                    });
                }
            }
            violated += usize::from(failed);
        }
        let ok = missing.is_empty() && violated == 0;
        let entry = json!({
            "mode": lock.mode,
            "points": lock.points.len(),
            "normal": lock.normal,
            "direction": Value::Null,
            "violated": violated,
            "missing_ids": missing,
            "max_mm": max.map(|m| m * f64::from(MM_PER_M)),
            "worst": worst,
        });
        (ok, entry)
    }
}
