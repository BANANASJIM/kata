//! Resolve only the explicit points and group representatives. Never guess a generator from a part name.
mod handles;
mod influence;
mod parameters;

use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat3, Mat4, Vec2, Vec3};
use kata_kernel::{
    field::Field,
    spec::{controls, point, resolve},
};
use kata_model::{Anchor, Mesh, SemanticPath};
use kata_view::Crossing;
use serde_json::{Value, json};

use super::{Frame, Index};
use crate::{Error, reshape};

struct Probe {
    name: String,
    unit: String,
    step: f64,
    field: Field,
    offsets: BTreeMap<SemanticPath, Vec<Vec3>>,
}

pub(super) struct Inspector<'a> {
    frame: &'a Frame,
    index: &'a Index<'a>,
    skin: Vec<Mat4>,
    delta: Option<[f32; 2]>,
    probes: Vec<Probe>,
    parameters: parameters::Probes,
}

fn mix_skin(mesh: &Mesh, vertices: [u32; 3], skin: &[Mat4]) -> [Mat3; 3] {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return [Mat3::IDENTITY; 3];
    };
    vertices.map(|v| {
        joints[v as usize]
            .into_iter()
            .zip(weights[v as usize])
            .fold(Mat3::ZERO, |sum, (j, w)| sum + Mat3::from_mat4(skin[j as usize]) * w)
    })
}

fn nearby(mesh: &Mesh, at: Vec3) -> Vec<Value> {
    let mut landmarks: Vec<_> = mesh
        .landmarks
        .iter()
        .map(|(name, &anchor)| {
            let distance = point(mesh, &mesh.positions, anchor).distance(at);
            (name, distance)
        })
        .collect();
    landmarks.sort_by(|a, b| a.1.total_cmp(&b.1));
    landmarks
        .into_iter()
        .take(3)
        .map(|(name, distance)| json!({"name":name,"distance_m":distance}))
        .collect()
}

impl<'a> Inspector<'a> {
    pub(super) fn new(frame: &'a Frame, index: &'a Index, delta: Option<[f32; 2]>) -> Result<Self, Error> {
        let tree = &frame.tree;
        let mapping = frame.overrides.mapping.as_ref().unwrap_or(&tree.mapping);
        let posed = frame
            .pose
            .as_ref()
            .map(|p| crate::pose(tree, p, Some(mapping)))
            .transpose()?;
        let skin = kata_kernel::skinning(posed.as_ref().unwrap_or(tree));
        let set = reshape::control_set(None)?;
        let mut probes = Vec::new();
        for (name, control) in &set.controls {
            let step = match control.unit.as_str() {
                "m" => 0.001,
                "deg" => 1.,
                _ => 0.01,
            };
            let (spec, _) = controls(&set.controls, &BTreeMap::from([(name.clone(), step)]))?;
            // Unannotated meshes need no standard landmarks or skeleton.
            if let Ok(field) = resolve(tree, &spec, &mapping.bones, set.tolerance) {
                probes.push(Probe {
                    name: name.clone(),
                    unit: control.unit.clone(),
                    step,
                    field,
                    offsets: BTreeMap::new(),
                });
            }
        }
        Ok(Self {
            frame,
            index,
            skin,
            delta,
            probes,
            parameters: parameters::Probes::new(frame)?,
        })
    }

    fn response(&mut self, path: &SemanticPath, anchor: Anchor, weights: [Mat3; 3], at: Vec3) -> Vec<Value> {
        let mesh = &self.frame.tree.parts[path];
        let mut ranked = Vec::new();
        for probe in &mut self.probes {
            let offsets = probe
                .offsets
                .entry(path.clone())
                .or_insert_with(|| probe.field.sample(path, mesh, reshape::TOOLS).unwrap_or_default());
            if offsets.is_empty() {
                continue;
            }
            let shift: Vec3 = mesh.indices[anchor.face as usize]
                .into_iter()
                .zip(anchor.barycentric)
                .zip(weights)
                .map(|((v, w), skin)| skin * offsets[v as usize] * w)
                .sum();
            if shift.length() > 1e-8 {
                let [a, b] = self.frame.render.project(&[at.to_array(), (at + shift).to_array()])[..] else {
                    unreachable!()
                };
                ranked.push((
                    shift.length(),
                    json!({"controls":{(&probe.name):probe.step},"unit":probe.unit,
                    "delta_px":[b[0]-a[0],b[1]-a[1]],"depth_m":b[2]-a[2]}),
                ));
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked.into_iter().map(|(_, v)| v).collect()
    }

    pub(super) fn control_span(&self, element: super::Element, faces: &BTreeSet<u32>) -> Option<[usize; 2]> {
        let mesh = &self.frame.tree.parts[element.path];
        let source = mesh.top().filter(|s| s.op == "hair_layout")?;
        let chart = handles::chart(element, &source.params["style"])?;
        let mut span = [usize::MAX, 0];
        for &face in faces {
            for vertex in mesh.indices[face as usize] {
                let vertex = vertex as usize;
                let row = (vertex - chart.origin(vertex)?) / chart.columns;
                span[0] = span[0].min(row / chart.steps);
                span[1] = span[1].max(row.div_ceil(chart.steps));
            }
        }
        Some(span)
    }

    pub(super) fn sample(&mut self, pixel: [u32; 2], crossing: Option<Crossing>) -> Value {
        let image = &self.frame.render;
        let offset = pixel[1] as usize * image.size[0] as usize + pixel[0] as usize;
        let (part, anchor, xyz, depth) = if let Some(hit) = crossing {
            (hit.part, hit.anchor, hit.point, hit.depth)
        } else if let Some(hit) = image.surface_hit(pixel) {
            (
                image.id[offset][0].cast_unsigned() as usize,
                hit.anchor,
                hit.point,
                image.depth[offset],
            )
        } else {
            return Value::Null;
        };
        let mut result = self.describe(part, anchor, xyz, depth);
        result["pixel"] = json!(pixel);
        if let Some(hit) = crossing {
            result["front_facing"] = json!(hit.front);
        } else {
            result["normal"] = json!(image.normal[offset]);
        }
        result
    }

    pub(super) fn describe(&mut self, part: usize, anchor: Anchor, xyz: [f32; 3], depth: f32) -> Value {
        let image = &self.frame.render;
        let tree = &self.frame.tree;
        let element = self.index.element(part, anchor.face as usize);
        let path = element.path;
        let mesh = &tree.parts[path];
        let vertices = mesh.indices[anchor.face as usize];
        let bind = point(mesh, &mesh.positions, anchor);
        let uv = mesh.uvs.as_ref().map(|uv| {
            vertices
                .into_iter()
                .zip(anchor.barycentric)
                .map(|(v, w)| Vec2::from(uv[v as usize]) * w)
                .sum::<Vec2>()
                .to_array()
        });
        let weights = mix_skin(mesh, vertices, &self.skin).map(|w| w * self.frame.overrides.registration.scale);
        let controls = self.response(path, anchor, weights, xyz.into());
        let (polygon, face_id, point_ids) = image.element_ids(part, anchor.face).expect("rendered triangle");
        let mut result = json!({"path":path,"regions":element.regions,"anchor":anchor,"vertices":vertices,
            "polygon":polygon,"face_id":face_id,"point_ids":point_ids,
            "point":xyz, "depth_m":depth, "bind_point":bind.to_array(), "uv":uv,"material":mesh.material,
            "landmarks":nearby(mesh,bind),"deform":controls});
        let source = self.frame.sources.get(path);
        let grab = self.delta.filter(|_| source.is_none()).and_then(|[dx, dy]| {
            let scale = image.camera.pixel(depth);
            let shift = (Vec3::from(image.camera.right) * dx - Vec3::from(image.camera.up) * dy) * scale;
            let skin = weights
                .into_iter()
                .zip(anchor.barycentric)
                .fold(Mat3::ZERO, |m, (a, w)| m + a * w);
            if skin.determinant().abs() < 1e-8 {
                result["warning"] = json!("singular blended skin transform, use bind-space handles");
                return None;
            }
            let grab = skin.inverse() * shift;
            result["sculpt"] =
                json!({"path":path,"brush":{"grab":grab.to_array()},"selection":{"faces":[anchor.face]}});
            Some(grab)
        });
        let (cage, support) = if let Some(source) = source {
            let cage = &source.cage;
            let basis = &source.basis;
            let parent = basis.parents[polygon as usize];
            let support = basis.support(vertices, anchor.barycentric);
            let ids = cage.point_keys();
            let controls: Vec<_> = support
                .iter()
                .map(|&(v, w)| json!({"vertex":v,"point_id":ids[v],"weight":w}))
                .collect();
            result["level"] = json!(basis.level);
            result["cage"] = json!({"polygon":parent,"face_id":cage.face_keys()[parent],"controls":controls});
            result["recipe"] = json!(cage.recipe.iter().rev().map(|step| &step.op).collect::<Vec<_>>());
            (cage, support)
        } else {
            handles::describe(tree, element, anchor, uv, grab, &mut result);
            (
                mesh,
                vertices
                    .into_iter()
                    .zip(anchor.barycentric)
                    .map(|(v, w)| (v as usize, f64::from(w)))
                    .collect(),
            )
        };
        if let Some(station) = influence::station(cage, source.map(|s| &s.basis), polygon, anchor) {
            result["station"] = station;
        }
        result["steps"] = influence::steps(cage, &support);
        result["parameters"] = json!(self.parameters.describe(path, element.regions, &support));
        if !self.frame.overrides.review_regions.is_empty() {
            let regions: Vec<_> = self
                .frame
                .overrides
                .review_regions
                .iter()
                .filter(|(_, region)| {
                    region.contains(xyz)
                        && kata_view::selected_faces(path, &mesh.regions, mesh.indices.len(), &region.select)
                            [anchor.face as usize]
                })
                .map(|(name, _)| name)
                .collect();
            result["review_regions"] = json!(regions);
        }
        if let Some(edit) = result.get("hair_edit") {
            result["hair_response"] = match influence::hair(tree, mesh, anchor, &edit["batch"]) {
                Ok(delta) => json!({"bind_delta_m":delta.to_array(),"distance_m":delta.length()}),
                Err(reason) => json!({"unknown":reason}),
            };
        }
        result
    }
}
