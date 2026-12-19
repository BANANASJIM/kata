//! Hair ribbons from guides and rail sheets, with shared skinning chains.
pub mod sheet;

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use glam::{Quat, Vec3};
use kata_kernel::skeleton::append_chains;
use kata_kernel::surface::{attachments, offset};
use kata_kernel::weights::{INFLUENCES, pack_row};
use kata_lib::panels::sheet_normals;
use kata_lib::polyline::arc_lengths;
use kata_lib::project::Projector;
use kata_lib::strip::{Profile, Strip};
use kata_model::{Attribute, Column, HAIR_FLOW, Mesh, SemanticPath, Skeleton};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub head: Option<String>,
    pub material: Option<String>,
    pub guides: BTreeMap<SemanticPath, Guide>,
    #[serde(default)]
    pub chains: BTreeMap<SemanticPath, Chain>,
    #[serde(default)]
    pub surface: Option<Surface>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    pub part: SemanticPath,
    #[serde(default)]
    pub region: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Guide {
    pub points: Vec<[f32; 3]>,
    pub width: Profile,
    #[serde(default)]
    pub thickness: Profile,
    #[serde(default)]
    pub twist: Profile,
    #[serde(default = "default_across")]
    pub across: [f32; 3],
    #[serde(default = "default_sides")]
    pub sides: u16,
    pub section: Option<Vec<[f32; 2]>>,
}

const fn default_across() -> [f32; 3] {
    kata_model::LEFT
}

const fn default_sides() -> u16 {
    8
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chain {
    pub guides: Vec<SemanticPath>,
    pub joints: Vec<String>,
}

struct Curve {
    points: Vec<Vec3>,
    lengths: Vec<f32>,
}

impl Curve {
    fn new(guide: &Guide) -> Result<Self, String> {
        let points: Vec<_> = guide.points.iter().copied().map(Vec3::from).collect();
        if points.len() < 2 {
            return Err("need at least two guide points".into());
        }
        if let Some(i) = points.windows(2).position(|edge| edge[0].distance(edge[1]) == 0.0) {
            return Err(format!("points {i} and {} coincide; give a direction", i + 1));
        }
        let mut lengths = arc_lengths(&points, Vec3::distance);
        let total = lengths[points.len() - 1];
        for length in &mut lengths {
            *length /= total;
        }
        Ok(Self { points, lengths })
    }

    fn sample(&self, v: f32) -> Vec3 {
        let i = self.lengths.partition_point(|&t| t <= v).min(self.points.len() - 1);
        let a = self.lengths[i - 1];
        self.points[i - 1].lerp(self.points[i], (v - a) / (self.lengths[i] - a))
    }

    fn tangent(&self, i: usize) -> Vec3 {
        let start = self.points[i.saturating_sub(1)];
        let end = self.points[(i + 1).min(self.points.len() - 1)];
        (end - start)
            .try_normalize()
            .unwrap_or_else(|| (end - self.points[i]).normalize())
    }
}

#[derive(Default)]
struct Cards {
    strip: Strip,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl Cards {
    fn add(&mut self, guide: &Guide, curve: &Curve, drivers: &[u16]) -> Result<(), String> {
        let count = curve.points.len();
        let width = guide.width.values("width", count)?;
        let thickness = guide.thickness.values("thickness", count)?;
        let twist = guide.twist.values("twist", count)?;
        let solid = guide.section.is_none() && thickness.iter().any(|&t| t != 0.0);
        if solid && guide.sides < 3 {
            return Err("a thick section needs at least three sides".into());
        }
        let mut tangent = curve.tangent(0);
        let mut side = Vec3::from(guide.across)
            .reject_from_normalized(tangent)
            .try_normalize()
            .unwrap_or_else(|| tangent.any_orthonormal_vector());
        let mut row = Vec::new();
        for (i, &point) in curve.points.iter().enumerate() {
            let next = curve.tangent(i);
            side = Quat::from_rotation_arc(tangent, next) * side;
            tangent = next;
            let across = Quat::from_axis_angle(tangent, twist[i].to_radians()) * side;
            let x = across * (width[i] * 0.5);
            row.clear();
            let y = tangent.cross(across) * (thickness[i] * 0.5);
            if let Some(profile) = &guide.section {
                row.extend(profile.iter().map(|&[u, v]| (point + x * u + y * v).to_array()));
            } else if solid {
                for j in 0..guide.sides {
                    let (sin, cos) = (TAU * f32::from(j) / f32::from(guide.sides)).sin_cos();
                    row.push((point - x * cos + y * sin).to_array());
                }
                row.push(row[0]);
            } else {
                row.extend([(point - x).to_array(), (point + x).to_array()]);
            }
            let v = curve.lengths[i];
            self.strip.row(&row, v, i == 0)?;
            if !drivers.is_empty() {
                let last = u16::try_from(drivers.len() - 1).map_err(|e| e.to_string())?;
                let position = v * f32::from(last);
                let a = (0..last).take_while(|&k| f32::from(k + 1) <= position).count();
                let fraction = position.fract();
                let weights = pack_row(
                    [
                        (drivers[a], 1.0 - fraction),
                        (drivers[(a + 1).min(usize::from(last))], fraction),
                    ],
                    INFLUENCES,
                )
                .map_err(|e| e.to_string())?;
                self.joints.resize(self.strip.positions.len(), weights.joints);
                self.weights.resize(self.strip.positions.len(), weights.weights);
            }
        }
        Ok(())
    }
}

fn bind<'a>(
    skeleton: &mut Skeleton,
    head: u16,
    path: &(impl std::fmt::Display + ?Sized),
    chains: &'a BTreeMap<SemanticPath, Chain>,
    curves: &BTreeMap<&SemanticPath, Curve>,
) -> Result<BTreeMap<&'a SemanticPath, Column<u16>>, String> {
    let mut layout = Vec::new();
    for (name, chain) in chains {
        let first = chain
            .guides
            .first()
            .ok_or_else(|| format!("chain {name} needs a guide"))?;
        let curve = curves
            .get(first)
            .ok_or_else(|| format!("chain {name}: no guide {first}"))?;
        let count =
            u16::try_from(chain.joints.len()).map_err(|_| format!("chain {name}: joint indices must fit u16"))?;
        layout.push(
            (0..count)
                .zip(&chain.joints)
                .map(|(i, joint)| {
                    let position = curve.sample(f32::from(i) / f32::from(count));
                    (format!("{path}.{name}.{joint}"), position.to_array())
                })
                .collect(),
        );
    }
    let mut drivers = BTreeMap::new();
    for ((name, chain), ids) in chains.iter().zip(append_chains(skeleton, Some(head), &layout)?) {
        for guide in &chain.guides {
            if !curves.contains_key(guide) {
                return Err(format!("chain {name}: no guide {guide}"));
            }
            if drivers.insert(guide, ids.clone()).is_some() {
                return Err(format!("guide {guide} listed twice; name one chain"));
            }
        }
    }
    Ok(drivers)
}

pub fn cards(
    path: &(impl std::fmt::Display + ?Sized),
    group: &Group,
    skeleton: Option<&Skeleton>,
    surface: Option<&Mesh>,
) -> Result<(Mesh, Option<Skeleton>), String> {
    if group.guides.is_empty() {
        return Err("give at least one named guide".into());
    }
    let head = group
        .head
        .as_ref()
        .map(|name| {
            let i = skeleton
                .and_then(|s| s.index(name))
                .ok_or_else(|| format!("no head joint {name}; name a joint in the skeleton"))?;
            u16::try_from(i).map_err(|e| e.to_string())
        })
        .transpose()?;
    let curves = group
        .guides
        .iter()
        .map(|(name, guide)| Ok((name, Curve::new(guide).map_err(|e| format!("{name}: {e}"))?)))
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    let mut skeleton = skeleton.cloned();
    let drivers = if group.chains.is_empty() {
        BTreeMap::new()
    } else {
        let (Some(head), Some(rig)) = (head, skeleton.as_mut()) else {
            return Err("chains need a head joint".into());
        };
        bind(rig, head, path, &group.chains, &curves)?
    };
    let projector = surface
        .zip(group.surface.as_ref())
        .map(|(mesh, spec)| Projector::new(mesh, spec.region.as_deref()).map(|projector| (mesh, projector)))
        .transpose()
        .map_err(|e| format!("surface: {e}"))?;
    let mut cards = Cards::default();
    let mut regions = BTreeMap::new();
    let (mut anchors, mut offsets) = (Vec::new(), Vec::new());
    for (name, guide) in &group.guides {
        let start = cards.strip.indices.len();
        let first = cards.strip.positions.len();
        let ids = drivers.get(name).map_or(head.as_slice(), AsRef::as_ref);
        cards
            .add(guide, &curves[name], ids)
            .map_err(|e| format!("{name}: {e}"))?;
        if let Some((mesh, projector)) = &projector {
            let anchor = projector.closest(guide.points[0]).anchor;
            for &p in &cards.strip.positions[first..] {
                anchors.push(anchor);
                offsets.push(offset(mesh, anchor, p.into())?);
            }
        }
        let positions = &cards.strip.positions;
        let mut faces = cards.strip.indices.split_off(start);
        faces.retain(|face| {
            let [a, b, c] = face.map(|i| Vec3::from(positions[i as usize]));
            (b - a).cross(c - a).length_squared() > 0.0
        });
        if faces.is_empty() {
            return Err(format!("{name}: no nondegenerate faces"));
        }
        cards.strip.indices.extend(faces);
        regions.insert(
            name.to_string(),
            (start..cards.strip.indices.len())
                .map(u32::try_from)
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{e}"))?,
        );
    }
    let (normals, _) = sheet_normals(&cards.strip.positions, &cards.strip.indices);
    let mut mesh = Mesh {
        positions: cards.strip.positions.into(),
        indices: cards.strip.indices.into(),
        normals: Some(normals.into()),
        uvs: Some(cards.strip.uvs.into()),
        regions,
        material: group.material.clone(),
        joints: head.map(|_| cards.joints.into()),
        weights: head.map(|_| cards.weights.into()),
        ..Mesh::default()
    };
    mesh.attributes.insert(
        HAIR_FLOW.into(),
        Attribute::floats(2, [0.0, 1.0].repeat(mesh.positions.len())),
    );
    if projector.is_some() {
        mesh.attributes.extend(attachments(&anchors, &offsets));
    }
    Ok((mesh, skeleton))
}
