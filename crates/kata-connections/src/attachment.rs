use crate::amount::{Morphs, Weight};
use crate::{Amount, Connections, Found, Inherit, Kind, Places, Rows, Sample, selected_rows};
use glam::Vec3;
use kata_kernel::{field::referenced, surface};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};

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

    /// Finds each captured triangle on the support as it is now, by the stable IDs of its points, and returns how
    /// many points stand on one that is no longer a face.
    pub(super) fn find(&mut self, support: &Mesh, places: &Places) -> Result<usize, String> {
        let mut gone = BTreeSet::new();
        for (_, sample) in &mut self.points {
            for (row, &key) in sample.rows.iter_mut().zip(&sample.keys) {
                match places.row(key) {
                    Some(found) => *row = found,
                    None => {
                        gone.insert(key);
                    }
                }
            }
        }
        let (id, name) = (&self.id, &self.support);
        if !gone.is_empty() {
            let some: Vec<_> = gone.iter().take(8).collect();
            return Err(format!(
                "connection {id}: {} points that it stands on are no longer in {name}, such as {some:?}. Follow {name} \
                 as it was before the step that removed them, or bind to it as it is now",
                gone.len()
            ));
        }
        let (mut turned, mut cut, mut agreed) = (false, 0, 0.);
        for (point_id, sample) in &mut self.points {
            let found = places.find(sample.keys);
            match found {
                Found::Face(..) => {}
                Found::Cut => {
                    cut += 1;
                    agreed += places.agrees(support, sample.keys, sample.rows);
                }
                Found::Turned => turned = true,
            }
            if let Some(landed) = &mut sample.landed {
                landed.stand(support, &found, sample.rows).ok_or_else(|| {
                    format!(
                        "connection {}: no triangle on {} touches the captured corners of sliding point {point_id}. Bind again on the current support",
                        self.id, self.support
                    )
                })?;
            }
        }
        if turned || agreed < 0. {
            return Err(crate::mirrored(id, name));
        }
        Ok(cut)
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
    weight: Option<Weight>,
    morphs: Option<Morphs>,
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
        targets: Vec<Target>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Self, String> {
        let mut links = Self::default();
        for target in targets {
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
            .map(|w| w.bind(&ids))
            .transpose()?
            .filter(|w| *w != Amount::One(1.));
        let morphs = match target.morphs {
            None | Some(Morphs::All(false)) => None,
            Some(value) => Some(value.bind(&ids)?),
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
                surface::frame_of(sample.rest.map(Vec3::from), sample.anchor.barycentric)?.0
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
