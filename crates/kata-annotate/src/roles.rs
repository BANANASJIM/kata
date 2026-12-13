use std::collections::BTreeMap;

use kata_model::source::SourceMap;
use kata_model::standard::Standard;
use kata_model::within;
use kata_model::{Column, Mesh, PartTree, SemanticPath, Skeleton};

use crate::joints::Joints;
use crate::names::Matcher;
use crate::report::Status;

pub struct Classified {
    pub from: SemanticPath,
    pub role: Option<String>,
    pub side: Option<String>,
    pub slot: Option<String>,
    pub status: Status,
    pub confidence: f32,
    pub evidence: Vec<String>,
    pub regions: BTreeMap<String, Column<u32>>,
}

impl Classified {
    pub fn path(&self, standard: &Standard) -> String {
        let Some(role) = &self.role else {
            return format!(
                "{}.{}",
                standard.skeleton.unmapped,
                self.from.as_str().replace('.', "_")
            );
        };
        if self.status == Status::Authored {
            return self.from.to_string();
        }
        let sided = standard.parts.get(role).is_some_and(|kind| kind.sided);
        [
            Some(role.as_str()),
            self.side.as_deref().filter(|_| sided),
            self.slot.as_deref(),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(".")
    }
}

pub struct Context<'a> {
    pub standard: &'a Standard,
    pub map: &'a SourceMap,
    pub matcher: &'a Matcher,
    pub joints: Option<&'a Joints>,
    pub midline: f32,
}

fn dominant(mesh: &Mesh) -> Option<Vec<usize>> {
    let (joints, weights) = (mesh.joints.as_ref()?, mesh.weights.as_ref()?);
    Some(
        joints
            .iter()
            .zip(weights.iter())
            .map(|(joints, weights)| {
                let best = (0..4).fold(0, |best, slot| if weights[slot] > weights[best] { slot } else { best });
                usize::from(joints[best])
            })
            .collect(),
    )
}

fn shares(classes: &[Option<String>], dominant: &[usize]) -> BTreeMap<String, f32> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for &joint in dominant {
        if let Some(class) = classes.get(joint).cloned().flatten() {
            *counts.entry(class).or_default() += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let total = dominant.len().max(1) as f32;
    #[allow(clippy::cast_precision_loss)]
    counts
        .into_iter()
        .map(|(class, count)| (class, count as f32 / total))
        .collect()
}

fn share_of(shares: &BTreeMap<String, f32>, classes: &[String]) -> f32 {
    classes.iter().filter_map(|class| shares.get(class)).sum()
}

fn authored_role<'a>(path: &SemanticPath, standard: &'a Standard) -> Option<&'a str> {
    standard
        .parts
        .iter()
        .filter(|(role, kind)| {
            let Some(rest) = path.as_str().strip_prefix(role.as_str()) else {
                return false;
            };
            let mut segments = rest.split('.').skip(1).peekable();
            if kind.sided {
                segments.next_if(|segment| standard.skeleton.sides.contains_key(*segment));
            }
            segments.next_if(|segment| kind.slots.iter().any(|slot| slot == segment));
            segments.next_if(|segment| segment.chars().all(|c| c.is_ascii_digit()));
            within(path.as_str(), role) && segments.next().is_none()
        })
        .max_by_key(|(role, _)| role.len())
        .map(|(role, _)| role.as_str())
}

fn describe(shares: &BTreeMap<String, f32>) -> String {
    let mut sorted: Vec<_> = shares.iter().collect();
    sorted.sort_by(|a, b| b.1.total_cmp(a.1));
    let parts: Vec<String> = sorted
        .iter()
        .take(3)
        .map(|(class, share)| format!("{class} {share:.2}"))
        .collect();
    if parts.is_empty() {
        "unskinned".into()
    } else {
        format!("skin: {}", parts.join(", "))
    }
}

impl Context<'_> {
    pub fn classify(&self, tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Classified {
        let standard = self.standard;
        let inference = &standard.inference;
        let dominant = dominant(mesh);
        let shares = match (self.joints, &dominant) {
            (Some(joints), Some(dominant)) => shares(&joints.classes, dominant),
            _ => BTreeMap::new(),
        };
        let skinned = !shares.is_empty();
        let mut evidence = vec![describe(&shares)];
        let mut found = Classified {
            from: path.clone(),
            role: None,
            side: None,
            slot: None,
            status: Status::Missing,
            confidence: 0.0,
            evidence: Vec::new(),
            regions: BTreeMap::new(),
        };
        if let Some(role) = authored_role(path, standard) {
            found.role = Some(role.to_owned());
            found.status = Status::Authored;
            found.confidence = 1.0;
            evidence.insert(0, "the path is already a standard semantic path".into());
        } else {
            let names = [mesh.material.as_deref(), Some(path.as_str())];
            let tokens: Vec<String> = names
                .iter()
                .flatten()
                .flat_map(|name| self.matcher.tokens(name))
                .collect();
            let rule = self
                .map
                .parts
                .iter()
                .filter(|rule| standard.parts.contains_key(&rule.role))
                .filter(|rule| rule.tokens.iter().any(|token| matches(token, &tokens)))
                .fold(None, |best: Option<&kata_model::source::PartRule>, rule| match best {
                    Some(best) if best.weight >= rule.weight => Some(best),
                    _ => Some(rule),
                });
            if let Some(rule) = rule {
                let matched = rule
                    .tokens
                    .iter()
                    .find(|token| matches(token, &tokens))
                    .cloned()
                    .unwrap_or_default();
                let accepted = share_of(&shares, &standard.parts[&rule.role].accepts);
                if skinned && accepted < inference.name_rejected_below {
                    evidence.insert(
                        0,
                        format!(
                            "name token {matched} suggests {} but only {accepted:.2} of its vertices follow joints a {} \
                             follows",
                            rule.role, rule.role
                        ),
                    );
                } else {
                    found.role = Some(rule.role.clone());
                    found.slot.clone_from(&rule.slot);
                    found.status = Status::Inferred;
                    found.confidence = rule.weight;
                    evidence.insert(0, format!("{} name token {matched}", self.map.name));
                }
            }
            if found.role.is_none() {
                let best = standard
                    .parts
                    .iter()
                    .filter(|(_, kind)| !kind.classes.is_empty())
                    .map(|(role, kind)| (role, share_of(&shares, &kind.classes)))
                    .fold(None, |best: Option<(&String, f32)>, (role, share)| match best {
                        Some(best) if best.1 >= share => Some(best),
                        _ => Some((role, share)),
                    });
                if let Some((role, share)) = best.filter(|(_, share)| *share >= inference.skin_role_min) {
                    found.role = Some(role.clone());
                    found.status = Status::Inferred;
                    found.confidence = share;
                    evidence.insert(0, format!("{share:.2} of its vertices follow {role} joints"));
                }
            }
            if let Some(role) = &found.role
                && found.slot.is_none()
            {
                found.slot = self.slot(role, &tokens);
            }
        }
        found.evidence = evidence;
        if let Some(role) = found.role.clone() {
            self.place(tree, &mut found, mesh, dominant.as_deref(), &role);
        }
        found
    }

    fn slot(&self, role: &str, tokens: &[String]) -> Option<String> {
        let allowed = &self.standard.parts.get(role)?.slots;
        self.map.slots.get(role)?.iter().find_map(|(slot, words)| {
            (allowed.contains(slot) && words.iter().any(|word| matches(word, tokens))).then(|| slot.clone())
        })
    }

    fn place(&self, tree: &PartTree, found: &mut Classified, mesh: &Mesh, dominant: Option<&[usize]>, role: &str) {
        let kind = &self.standard.parts[role];
        if kind.sided && found.status != Status::Authored {
            self.sides(found, mesh);
        }
        if let (true, Some(dominant), Some(joints), Some(skeleton)) =
            (kind.regions, dominant, self.joints, &tree.skeleton)
        {
            found.regions.extend(regions(
                self.standard,
                skeleton,
                joints,
                &self.standard.regions,
                mesh,
                dominant,
            ));
        }
        found.regions.retain(|name, _| !mesh.regions.contains_key(name));
    }
}

impl Context<'_> {
    fn sides(&self, found: &mut Classified, mesh: &Mesh) {
        let sides = &self.standard.skeleton.sides;
        let mut faces: BTreeMap<&str, Vec<u32>> = sides.keys().map(|side| (side.as_str(), Vec::new())).collect();
        for face in 0..mesh.indices.len() {
            let offset = centroid(mesh, face)[0] - self.midline;
            let side = sides
                .iter()
                .find(|(_, sign)| offset * **sign > 0.0)
                .or_else(|| sides.iter().max_by(|a, b| a.1.total_cmp(b.1)))
                .map(|(side, _)| side.as_str());
            if let Some(side) = side {
                faces
                    .entry(side)
                    .or_default()
                    .push(u32::try_from(face).expect("face counts fit u32"));
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let total = mesh.indices.len().max(1) as f32;
        #[allow(clippy::cast_precision_loss)]
        let whole = faces
            .iter()
            .find(|(_, list)| list.len() as f32 / total >= self.standard.inference.one_side);
        if let Some((side, _)) = whole {
            found.side = Some((*side).to_owned());
            return;
        }
        for (side, list) in faces {
            let name = Classified {
                side: Some(side.to_owned()),
                status: Status::Inferred,
                from: found.from.clone(),
                role: found.role.clone(),
                slot: found.slot.clone(),
                confidence: 0.0,
                evidence: Vec::new(),
                regions: BTreeMap::new(),
            }
            .path(self.standard);
            found.regions.insert(name, list.into());
        }
    }
}

fn matches(rule: &str, tokens: &[String]) -> bool {
    rule.split('+').all(|part| tokens.iter().any(|token| token == part))
}

fn centroid(mesh: &Mesh, face: usize) -> [f32; 3] {
    let corners = mesh.indices[face].map(|vertex| mesh.positions[vertex as usize]);
    std::array::from_fn(|axis| (corners[0][axis] + corners[1][axis] + corners[2][axis]) / 3.0)
}

fn regions(
    standard: &Standard,
    skeleton: &Skeleton,
    joints: &Joints,
    groups: &BTreeMap<String, Vec<String>>,
    mesh: &Mesh,
    dominant: &[usize],
) -> BTreeMap<String, Column<u32>> {
    let group_of: BTreeMap<&str, &str> = groups
        .iter()
        .flat_map(|(group, members)| members.iter().map(move |member| (member.as_str(), group.as_str())))
        .collect();
    let humanoid = |joint: usize| -> Option<&str> {
        std::iter::once(joint)
            .chain(std::iter::successors(
                usize::try_from(skeleton.parents[joint]).ok(),
                |&up| usize::try_from(skeleton.parents[up]).ok(),
            ))
            .find_map(|joint| {
                let name = joints.standard[joint].as_deref()?;
                standard.joint(name).and_then(|_| group_of.get(name).copied())
            })
    };
    let vertex_group: Vec<Option<&str>> = dominant.iter().map(|&joint| humanoid(joint)).collect();
    let mut faces: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    for (face, corners) in mesh.indices.iter().enumerate() {
        let [a, b, c] = corners.map(|vertex| vertex_group[vertex as usize]);
        let majority = if a == b || a == c {
            a
        } else if b == c {
            b
        } else {
            None
        };
        if let Some(group) = majority {
            faces
                .entry(group)
                .or_default()
                .push(u32::try_from(face).expect("face counts fit u32"));
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let total = mesh.indices.len().max(1) as f32;
    faces
        .into_iter()
        .filter(|(_, faces)| {
            #[allow(clippy::cast_precision_loss)]
            let share = faces.len() as f32 / total;
            share >= standard.inference.region_min_faces
        })
        .map(|(group, faces)| (group.to_owned(), faces.into()))
        .collect()
}
