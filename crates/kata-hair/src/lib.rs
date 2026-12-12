use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

use glam::{Mat4, Quat, Vec3};
use kata_kernel::skin::blend;
use kata_kernel::strip::{Profile, Strip};
use kata_model::{Column, Mesh, SemanticPath, Skeleton, Source};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub head: Option<String>,
    pub guides: BTreeMap<SemanticPath, Guide>,
    #[serde(default)]
    pub chains: BTreeMap<SemanticPath, Chain>,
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
    pub across: Option<[f32; 3]>,
    #[serde(default = "default_sides")]
    pub sides: u16,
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
        let mut lengths = vec![0.0];
        for (i, edge) in points.windows(2).enumerate() {
            let length = edge[0].distance(edge[1]);
            if length == 0.0 {
                return Err(format!("points {i} and {} coincide; give a direction", i + 1));
            }
            lengths.push(lengths[i] + length);
        }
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
        let solid = thickness.iter().any(|&t| t != 0.0);
        if solid && guide.sides < 3 {
            return Err("a thick section needs at least three sides".into());
        }
        let mut tangent = curve.tangent(0);
        let mut side = Vec3::from(guide.across.unwrap_or(Vec3::X.to_array()))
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
            if solid {
                let y = tangent.cross(across) * (thickness[i] * 0.5);
                for j in 0..guide.sides {
                    let (sin, cos) = (TAU * f32::from(j) / f32::from(guide.sides)).sin_cos();
                    row.push((point - x * cos + y * sin).to_array());
                }
                row.push(row[0]);
            } else {
                row.extend([(point - x).to_array(), (point + x).to_array()]);
            }
            let v = curve.lengths[i];
            self.strip.row(&row, v, i == 0, solid)?;
            if !drivers.is_empty() {
                let last = u16::try_from(drivers.len() - 1).map_err(|e| e.to_string())?;
                let position = v * f32::from(last);
                let a = (0..last).take_while(|&k| f32::from(k + 1) <= position).count();
                let fraction = position.fract();
                let weights = blend([
                    (drivers[a], 1.0 - fraction),
                    (drivers[(a + 1).min(usize::from(last))], fraction),
                ])?;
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
    path: &SemanticPath,
    chains: &'a BTreeMap<SemanticPath, Chain>,
    curves: &BTreeMap<&SemanticPath, Curve>,
) -> Result<BTreeMap<&'a SemanticPath, Column<u16>>, String> {
    let mut drivers = BTreeMap::new();
    let mut taken: BTreeSet<_> = skeleton.names.iter().cloned().collect();
    let mut names = skeleton.names.to_vec();
    let mut parents = skeleton.parents.to_vec();
    let mut translations = skeleton.translations.to_vec();
    let mut rotations = skeleton.rotations.to_vec();
    let mut scales = skeleton.scales.to_vec();
    let mut binds = skeleton.inverse_binds.to_vec();
    let head_bind = Mat4::from_cols_array_2d(&binds[usize::from(head)]).transpose();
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
        let mut last = Vec3::ZERO;
        let mut ids = vec![head];
        for (i, joint) in (0..count).zip(&chain.joints) {
            let id = u16::try_from(names.len()).map_err(|_| "joint indices must fit u16")?;
            let point = head_bind.transform_point3(curve.sample(f32::from(i) / f32::from(count)));
            let joint = format!("{path}.{name}.{joint}");
            if !taken.insert(joint.clone()) {
                return Err(format!(
                    "joint {joint} already exists; choose a unique chain or joint name"
                ));
            }
            names.push(joint);
            parents.push(i32::from(ids[usize::from(i)]));
            translations.push((point - last).to_array());
            rotations.push(Quat::IDENTITY.to_array());
            scales.push(Vec3::ONE.to_array());
            binds.push(
                (Mat4::from_translation(-point) * head_bind)
                    .transpose()
                    .to_cols_array_2d(),
            );
            ids.push(id);
            last = point;
        }
        let ids: Column<_> = ids.into();
        for guide in &chain.guides {
            if !curves.contains_key(guide) {
                return Err(format!("chain {name}: no guide {guide}"));
            }
            if drivers.insert(guide, ids.clone()).is_some() {
                return Err(format!("guide {guide} listed twice; name one chain"));
            }
        }
    }
    *skeleton = Skeleton {
        names: names.into(),
        parents: parents.into(),
        translations: translations.into(),
        rotations: rotations.into(),
        scales: scales.into(),
        inverse_binds: binds.into(),
    };
    Ok(drivers)
}

pub fn cards(
    path: &SemanticPath,
    group: &Group,
    skeleton: Option<&Skeleton>,
) -> Result<(Mesh, Option<Skeleton>), String> {
    if group.guides.is_empty() {
        return Err("give at least one named guide".into());
    }
    let head = group
        .head
        .as_ref()
        .map(|name| {
            let i = skeleton
                .and_then(|s| s.names.iter().position(|n| n == name))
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
    let mut cards = Cards::default();
    let mut regions = BTreeMap::new();
    for (name, guide) in &group.guides {
        let start = cards.strip.indices.len();
        let ids = drivers.get(name).map_or(head.as_slice(), AsRef::as_ref);
        cards
            .add(guide, &curves[name], ids)
            .map_err(|e| format!("{name}: {e}"))?;
        regions.insert(
            name.to_string(),
            (start..cards.strip.indices.len())
                .map(u32::try_from)
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{e}"))?,
        );
    }
    Ok((
        Mesh {
            regions,
            joints: head.map(|_| cards.joints.into()),
            weights: head.map(|_| cards.weights.into()),
            source: Some(
                Source {
                    op: "hair_cards".into(),
                    params: json!({"path":path,"group":group}),
                }
                .into(),
            ),
            ..cards.strip.finish()
        },
        skeleton,
    ))
}
