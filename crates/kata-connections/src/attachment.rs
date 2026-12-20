use crate::{Amount, Connections, Inherit, Kind, Rows, Sample, selected_rows};
use glam::Vec3;
use kata_kernel::{field::referenced, surface};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub(super) id: String,
    pub(super) support: String,
    pub(super) kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) weight: Option<Amount>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) morphs: Option<Inherit>,
    pub(super) points: Vec<(u64, Sample)>,
}

impl Attachment {
    pub(super) fn inherits(&self, name: &str) -> bool {
        self.morphs
            .as_ref()
            .zip(self.points.first())
            .is_some_and(|(m, &(id, _))| m.share(name, id).is_some())
    }

    pub(super) fn rest_share(&self, id: u64) -> f32 {
        self.weight.as_ref().map_or(1., |w| w.at(id))
    }

    pub(super) fn morph_share(&self, name: &str, id: u64) -> Option<f32> {
        self.morphs.as_ref().and_then(|m| m.share(name, id))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    id: String,
    point_ids: Vec<u64>,
    support: String,
    pub(super) support_ids: Option<Vec<[u64; 3]>>,
    pub(super) bary: Option<Vec<[f32; 3]>>,
    positions_m: Option<Vec<[f32; 3]>>,
    #[serde(default)]
    keep_offset: bool,
    weight: Option<Value>,
    morphs: Option<Value>,
    kind: Option<Kind>,
}

impl Target {
    fn locations(&mut self, rows: &[usize], output: &Mesh) -> Result<(Vec<[f32; 3]>, bool), String> {
        let keep = self.bary.is_none() || self.keep_offset;
        let use_offset = keep || self.positions_m.is_some();
        let positions = if let Some(positions) = self.positions_m.take() {
            if keep
                || self.support_ids.is_none()
                || positions.len() != rows.len()
                || !positions.iter().flatten().all(|p| p.is_finite())
            {
                return Err(
                    "positions_m needs support_ids, bary and one finite XYZ per point. Omit keep_offset".into(),
                );
            }
            positions
        } else {
            rows.iter().map(|&i| output.positions[i]).collect()
        };
        Ok((positions, use_offset))
    }
}

fn selection(ids: &[u64]) -> Result<HashSet<u64>, String> {
    let set: HashSet<_> = ids.iter().copied().collect();
    if ids.is_empty() || set.len() != ids.len() {
        return Err("select one or more distinct driven point IDs".into());
    }
    Ok(set)
}

impl Connections {
    pub(super) fn capture<'a>(
        mesh: &Mesh,
        rows: &Rows,
        targets: Vec<Value>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Self, String> {
        let mut links = Self::default();
        for value in targets {
            let target = Target::deserialize(value).map_err(|e| e.to_string())?;
            links.name_free(&target.id)?;
            let support = resolve(&target.support)?;
            links.bind(target, mesh, rows, support)?;
        }
        Ok(links)
    }

    fn bind(&mut self, mut target: Target, mesh: &Mesh, lookup: &Rows, support: &Mesh) -> Result<(), String> {
        if target.id.trim().is_empty() {
            return Err("give a nonempty connection id".into());
        }
        let ids = &target.point_ids;
        let selected = selection(ids)?;
        for g in &self.groups {
            if let Some((id, _)) = g.points.iter().find(|(id, _)| selected.contains(id)) {
                return Err(format!("overlapping point ID {id} on connection {}", g.id));
            }
        }
        let rows = selected_rows(&referenced(mesh), lookup, ids)?;
        let (positions, use_offset) = target.locations(&rows, mesh)?;
        let samples = target.samples(support, &positions)?;
        let ids = target.point_ids;
        let kind = target.kind.unwrap_or_default();
        let weight = target
            .weight
            .as_ref()
            .map(|w| Amount::parse(w, &ids))
            .transpose()?
            .filter(|w| *w != Amount::One(1.));
        let morphs = match target.morphs {
            None | Some(Value::Bool(false)) => None,
            Some(value) => Some(Inherit::parse(&value, &ids)?),
        };
        if kind == Kind::Slide && morphs.is_some() {
            return Err(format!(
                "connection {} slides, and a sliding point does not inherit its support's morphs: set morphs to false, or use kind stick or pivot",
                target.id
            ));
        }
        let mut points = Vec::with_capacity(ids.len());
        for (((id, mut sample), row), position) in ids.into_iter().zip(samples).zip(rows).zip(positions) {
            let base = Vec3::from(mesh.positions[row]);
            let point = if use_offset {
                Vec3::from(position)
            } else {
                sample.distance = 0.;
                surface::frame(support, sample.anchor)?.0
            };
            sample.shift = (point - base).to_array();
            if kind == Kind::Slide {
                sample.landed = Some(crate::slide::capture_reference(
                    &sample,
                    point.as_dvec3(),
                    base.as_dvec3(),
                ));
            }
            points.push((id, sample));
        }
        self.groups.push(Attachment {
            id: target.id,
            support: target.support,
            kind,
            weight,
            morphs,
            points,
        });
        Ok(())
    }
}
