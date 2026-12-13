use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Anchor, Mapping, Mesh, PartTree, SemanticPath};

use crate::{Aliases, Evidence, Geometry};

pub type Point = [f64; 3];
pub type Got<T> = Result<T, Vec<String>>;

pub struct Surface<'a> {
    pub path: &'a SemanticPath,
    pub label: String,
    pub faces: Vec<usize>,
}

impl Surface<'_> {
    pub fn vertices(&self, mesh: &Mesh) -> Vec<usize> {
        let set: BTreeSet<usize> = self
            .faces
            .iter()
            .flat_map(|&face| mesh.indices[face].map(|v| v as usize))
            .collect();
        set.into_iter().collect()
    }
}

pub struct Subject<'a> {
    pub tree: &'a PartTree,
    pub geometry: &'a Geometry,
    pub sign: [f64; 3],
    positions: BTreeMap<&'a SemanticPath, Vec<Point>>,
    joints: BTreeMap<String, (usize, String)>,
    unresolved: BTreeMap<String, String>,
    world: Vec<Point>,
    owner: Vec<Option<String>>,
    pub kinds: BTreeMap<String, Vec<Surface<'a>>>,
}

pub fn glob(pattern: &str, text: &str) -> bool {
    let Some((head, rest)) = pattern.split_once('*') else {
        return pattern == text;
    };
    text.strip_prefix(head).is_some_and(|tail| {
        (0..=tail.len())
            .filter(|&at| tail.is_char_boundary(at))
            .any(|at| glob(rest, &tail[at..]))
    })
}

pub fn merge<A, B>(a: Got<A>, b: Got<B>) -> Got<(A, B)> {
    match (a, b) {
        (Ok(a), Ok(b)) => Ok((a, b)),
        (Err(mut a), Err(b)) => {
            a.extend(b);
            Err(a)
        }
        (Err(missing), _) | (_, Err(missing)) => Err(missing),
    }
}

fn wide(point: [f32; 3]) -> Point {
    point.map(f64::from)
}

fn sign(value: f64) -> f64 {
    if value < 0.0 { -1.0 } else { 1.0 }
}

fn role(mesh: &Mesh) -> Option<&str> {
    mesh.source.as_ref()?.params.get("role")?.as_str()
}

type Resolved = (BTreeMap<String, (usize, String)>, BTreeMap<String, String>);

fn resolve(tree: &PartTree, geometry: &Geometry, aliases: &Aliases, mapping: Option<&Mapping>) -> Resolved {
    let method = &geometry.method;
    let mut wanted: Vec<&String> = geometry
        .joints
        .humanoid
        .iter()
        .chain(&geometry.joints.fingers)
        .collect();
    let segments = &method.segments;
    for list in [
        &segments.ground,
        &segments.foot,
        &segments.hand,
        &segments.torso,
        &segments.hips,
    ] {
        wanted.extend(list.iter().filter(|name| !name.contains('*')));
    }
    wanted.extend(method.frame.left.iter().chain(method.frame.front.iter().flatten()));
    wanted.push(&method.crown.joint);
    let names: Vec<&str> = tree
        .skeleton
        .as_ref()
        .map_or_default(|skeleton| skeleton.names.iter().map(String::as_str).collect());
    let mut joints = BTreeMap::new();
    let mut unresolved = BTreeMap::new();
    for standard in wanted {
        if joints.contains_key(standard) || unresolved.contains_key(standard) {
            continue;
        }
        let keys: Vec<&str> = std::iter::once(standard.as_str())
            .chain(aliases.joints.names.get(standard).map(String::as_str))
            .collect();
        let mapped = mapping.and_then(|mapping| keys.iter().find_map(|key| mapping.bones.get(*key)));
        let found = mapped.map_or_else(
            || {
                keys.iter()
                    .find_map(|key| names.iter().position(|name| name == key))
                    .ok_or_else(|| format!("joint {standard}"))
            },
            |joint| {
                names
                    .iter()
                    .position(|name| name == joint)
                    .ok_or_else(|| format!("joint {standard}: the mapping names {joint}, which the skeleton lacks"))
            },
        );
        match found {
            Ok(index) => {
                joints.insert(standard.clone(), (index, names[index].to_owned()));
            }
            Err(reason) => {
                unresolved.insert(standard.clone(), reason);
            }
        }
    }
    (joints, unresolved)
}

impl<'a> Subject<'a> {
    pub fn new(tree: &'a PartTree, geometry: &'a Geometry, aliases: &Aliases, mapping: Option<&Mapping>) -> Self {
        let method = &geometry.method;
        let (joints, unresolved) = resolve(tree, geometry, aliases, mapping);
        let raw: Vec<Point> = tree.skeleton.as_ref().map_or_default(|skeleton| {
            kata_kernel::world_matrices(skeleton)
                .iter()
                .map(|m| [m[0][3], m[1][3], m[2][3]].map(f64::from))
                .collect()
        });
        let at = |name: &str| joints.get(name).map(|(index, _)| raw[*index]);
        let frame = &method.frame;
        let mut flip = [1.0; 3];
        if let (Some(left), Some(right)) = (at(&frame.left[0]), at(&frame.left[1])) {
            flip[0] = sign(left[0] - right[0]);
        }
        if let Some([back, ahead]) = frame
            .front
            .iter()
            .find_map(|[back, ahead]| Some([at(back)?, at(ahead)?]))
        {
            flip[2] = sign(ahead[2] - back[2]);
        }
        let turn = |point: Point| [point[0] * flip[0], point[1], point[2] * flip[2]];
        let world: Vec<Point> = raw.iter().copied().map(turn).collect();
        let by_index: BTreeMap<usize, &String> = joints.iter().rev().map(|(name, (index, _))| (*index, name)).collect();
        let parents: Vec<i32> = tree
            .skeleton
            .as_ref()
            .map_or_default(|skeleton| skeleton.parents.to_vec());
        let owner = (0..world.len())
            .map(|start| {
                let mut at = i32::try_from(start).ok();
                while let Some(index) = at.and_then(|i| usize::try_from(i).ok()) {
                    if let Some(name) = by_index.get(&index) {
                        return Some((*name).clone());
                    }
                    at = parents.get(index).copied();
                }
                None
            })
            .collect();
        let evaluated = kata_kernel::evaluate(tree);
        let positions = tree
            .parts
            .keys()
            .map(|path| (path, evaluated[path].iter().map(|&p| turn(wide(p))).collect()))
            .collect();
        Self {
            tree,
            geometry,
            sign: flip,
            positions,
            joints,
            unresolved,
            world,
            owner,
            kinds: surfaces(tree, geometry, aliases),
        }
    }

    pub fn points(&self, path: &SemanticPath) -> &[Point] {
        &self.positions[path]
    }

    pub fn has(&self, name: &str) -> bool {
        self.joints.contains_key(name)
    }

    pub fn joints<const N: usize>(&self, names: [&str; N], evidence: &mut Evidence) -> Got<[Point; N]> {
        let mut missing = Vec::new();
        let mut out = [[0.0; 3]; N];
        for (slot, name) in out.iter_mut().zip(names) {
            match self.joints.get(name) {
                Some((index, joint)) => {
                    *slot = self.world[*index];
                    evidence.joints.insert(name.to_owned(), joint.clone());
                }
                None => missing.push(
                    self.unresolved
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| format!("joint {name}")),
                ),
            }
        }
        if missing.is_empty() { Ok(out) } else { Err(missing) }
    }

    pub fn joint(&self, name: &str, evidence: &mut Evidence) -> Got<Point> {
        self.joints([name], evidence).map(|[point]| point)
    }

    pub fn surfaces(&self, kind: &str) -> &[Surface<'a>] {
        self.kinds.get(kind).map_or(&[], Vec::as_slice)
    }

    pub fn kind_points(&self, kind: &str, evidence: &mut Evidence) -> Got<Vec<Point>> {
        let surfaces = self.surfaces(kind);
        if surfaces.is_empty() {
            return Err(vec![format!("{kind} surface")]);
        }
        let mut out = Vec::new();
        for surface in surfaces {
            evidence.parts.push(surface.label.clone());
            let points = self.points(surface.path);
            out.extend(
                surface
                    .vertices(&self.tree.parts[surface.path])
                    .into_iter()
                    .map(|v| points[v]),
            );
        }
        Ok(out)
    }

    fn dominant(mesh: &Mesh, vertex: usize) -> Option<usize> {
        let (joints, weights) = (mesh.joints.as_ref()?, mesh.weights.as_ref()?);
        let weights = weights[vertex];
        let slot = (0..weights.len()).fold(0, |best, slot| if weights[slot] > weights[best] { slot } else { best });
        (weights[slot] > 0.0).then(|| usize::from(joints[vertex][slot]))
    }

    pub fn segment_of(&self, mesh: &Mesh, vertex: usize) -> Option<&str> {
        self.owner.get(Self::dominant(mesh, vertex)?)?.as_deref()
    }

    pub fn joint_of(&self, mesh: &Mesh, vertex: usize) -> Option<&str> {
        let dominant = Self::dominant(mesh, vertex)?;
        self.joints
            .iter()
            .find(|(_, (index, _))| *index == dominant)
            .map(|(name, _)| name.as_str())
    }

    pub fn skinned(&self, segment: &[String], kind: Option<&str>, evidence: &mut Evidence) -> Vec<Point> {
        let paths: Vec<(&SemanticPath, Vec<usize>)> = kind.map_or_else(
            || {
                self.tree
                    .parts
                    .iter()
                    .map(|(path, mesh)| {
                        let all = Surface {
                            path,
                            label: String::new(),
                            faces: (0..mesh.indices.len()).collect(),
                        };
                        (path, all.vertices(mesh))
                    })
                    .collect()
            },
            |kind| {
                self.surfaces(kind)
                    .iter()
                    .map(|s| (s.path, s.vertices(&self.tree.parts[s.path])))
                    .collect()
            },
        );
        let mut out = Vec::new();
        for (path, vertices) in paths {
            let mesh = &self.tree.parts[path];
            let points = self.points(path);
            let before = out.len();
            out.extend(
                vertices
                    .into_iter()
                    .filter(|&v| {
                        self.segment_of(mesh, v)
                            .is_some_and(|owner| segment.iter().any(|pattern| glob(pattern, owner)))
                    })
                    .map(|v| points[v]),
            );
            if out.len() > before && !evidence.parts.contains(&path.to_string()) {
                evidence.parts.push(path.to_string());
            }
        }
        out
    }

    pub fn anchor_vertex(mesh: &Mesh, anchor: &Anchor) -> Option<usize> {
        let corners = mesh.indices.get(anchor.face as usize)?;
        let b = anchor.barycentric;
        let slot = (0..3).fold(0, |best, slot| if b[slot] > b[best] { slot } else { best });
        Some(corners[slot] as usize)
    }

    pub fn back(&self, point: Point) -> Point {
        [point[0] * self.sign[0], point[1], point[2] * self.sign[2]]
    }
}

fn surfaces<'a>(tree: &'a PartTree, geometry: &Geometry, aliases: &Aliases) -> BTreeMap<String, Vec<Surface<'a>>> {
    let mut kinds: BTreeMap<String, Vec<Surface<'a>>> = BTreeMap::new();
    let mut whole: BTreeMap<&SemanticPath, &str> = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        let lower = path.as_str().to_lowercase();
        let named = |key: &Option<String>| {
            key.as_ref().is_none_or(|key| {
                aliases
                    .parts
                    .names
                    .get(key)
                    .is_some_and(|fragments| fragments.iter().any(|f| lower.contains(&f.to_lowercase())))
            })
        };
        let rule = geometry.parts.iter().find(|rule| {
            rule.paths.iter().any(|pattern| glob(pattern, path.as_str()))
                || role(mesh).is_some_and(|role| rule.roles.iter().any(|r| r == role) && named(&rule.names))
        });
        if let Some(rule) = rule {
            whole.insert(path, &rule.kind);
            kinds.entry(rule.kind.clone()).or_default().push(Surface {
                path,
                label: path.to_string(),
                faces: (0..mesh.indices.len()).collect(),
            });
        }
    }
    for rule in &geometry.parts {
        for (path, mesh) in &tree.parts {
            if whole.get(path) == Some(&rule.kind.as_str()) {
                continue;
            }
            let found: Vec<&String> = rule.regions.iter().filter(|r| mesh.regions.contains_key(*r)).collect();
            if found.is_empty() {
                continue;
            }
            let faces: BTreeSet<usize> = found
                .iter()
                .flat_map(|region| mesh.regions[*region].iter().map(|&f| f as usize))
                .filter(|&f| f < mesh.indices.len())
                .collect();
            let regions: Vec<&str> = found.iter().map(|r| r.as_str()).collect();
            kinds.entry(rule.kind.clone()).or_default().push(Surface {
                path,
                label: format!("{path}:{}", regions.join("+")),
                faces: faces.into_iter().collect(),
            });
        }
    }
    kinds
}
