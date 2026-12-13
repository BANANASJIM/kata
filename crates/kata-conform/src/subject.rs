use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Anchor, Mapping, Mesh, PartTree, SemanticPath};

use crate::{Evidence, Geometry};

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
    kinds: BTreeMap<String, Vec<Surface<'a>>>,
    pub unlabelled: Vec<String>,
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

fn globbed(patterns: &[String], text: &str) -> bool {
    patterns.iter().any(|pattern| glob(pattern, text))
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

fn sign(value: f64) -> f64 {
    if value < 0.0 { -1.0 } else { 1.0 }
}

type Resolved = (BTreeMap<String, (usize, String)>, BTreeMap<String, String>);

fn wanted(geometry: &Geometry) -> BTreeSet<&String> {
    let method = &geometry.method;
    geometry
        .metrics
        .values()
        .flat_map(|metric| &metric.joints)
        .chain(method.segments.values().flatten())
        .chain(&method.ground)
        .chain(&method.frame.left)
        .chain(method.frame.front.iter().flatten())
        .chain(std::iter::once(&method.crown.joint))
        .filter(|name| !name.contains('*'))
        .collect()
}

fn resolve(names: &[&str], geometry: &Geometry, mapping: Option<&Mapping>) -> Resolved {
    let mut joints = BTreeMap::new();
    let mut unresolved = BTreeMap::new();
    for standard in wanted(geometry) {
        let found = mapping.and_then(|mapping| mapping.bones.get(standard)).map_or_else(
            || {
                names
                    .iter()
                    .position(|name| name == standard)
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

fn secondary(names: &[&str], patterns: &[String], mapping: Option<&Mapping>) -> BTreeSet<usize> {
    let mapped = mapping.into_iter().flat_map(|mapping| {
        mapping
            .bones
            .iter()
            .filter(|(standard, _)| globbed(patterns, standard))
            .filter_map(|(_, joint)| names.iter().position(|name| name == joint))
    });
    names
        .iter()
        .enumerate()
        .filter(|(_, name)| globbed(patterns, name))
        .map(|(index, _)| index)
        .chain(mapped)
        .collect()
}

impl<'a> Subject<'a> {
    pub fn new(tree: &'a PartTree, geometry: &'a Geometry, mapping: Option<&Mapping>) -> Self {
        let method = &geometry.method;
        let names: Vec<&str> = tree
            .skeleton
            .as_ref()
            .map_or_default(|skeleton| skeleton.names.iter().map(String::as_str).collect());
        let (joints, unresolved) = resolve(&names, geometry, mapping);
        let springs = secondary(&names, &method.secondary, mapping);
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
                let mut at = Some(start);
                while let Some(index) = at {
                    if springs.contains(&index) {
                        return None;
                    }
                    if let Some(name) = by_index.get(&index) {
                        return Some((*name).clone());
                    }
                    at = parents.get(index).and_then(|&parent| usize::try_from(parent).ok());
                }
                None
            })
            .collect();
        let evaluated = kata_kernel::evaluate(tree);
        let positions = tree
            .parts
            .keys()
            .map(|path| (path, evaluated[path].iter().map(|&p| turn(p.map(f64::from))).collect()))
            .collect();
        let unlabelled = tree
            .parts
            .keys()
            .filter(|path| !globbed(&geometry.paths, path.as_str()))
            .map(ToString::to_string)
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
            kinds: surfaces(tree, geometry),
            unlabelled,
        }
    }

    pub fn points(&self, path: &SemanticPath) -> &[Point] {
        &self.positions[path]
    }

    pub fn has(&self, name: &str) -> bool {
        self.joints.contains_key(name)
    }

    pub fn joint_list(&self, names: &[String], evidence: &mut Evidence) -> Got<Vec<Point>> {
        let mut missing = Vec::new();
        let mut out = Vec::new();
        for name in names {
            match self.joints.get(name) {
                Some((index, joint)) => {
                    out.push(self.world[*index]);
                    evidence.joints.insert(name.clone(), joint.clone());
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

    pub fn joints<const N: usize>(&self, names: &[String], evidence: &mut Evidence) -> Got<[Point; N]> {
        let points = self.joint_list(names, evidence)?;
        points
            .try_into()
            .map_err(|_| vec![format!("{N} joints in the metric's joints, not {}", names.len())])
    }

    pub fn joint(&self, name: &str, evidence: &mut Evidence) -> Got<Point> {
        self.joints::<1>(&[name.to_owned()], evidence).map(|[point]| point)
    }

    pub fn surfaces(&self, kind: &str) -> &[Surface<'a>] {
        self.kinds.get(kind).map_or(&[], Vec::as_slice)
    }

    pub fn absent(&self, kind: &str) -> String {
        if self.unlabelled.is_empty() {
            format!("{kind} surface")
        } else {
            format!(
                "{kind} surface: unlabelled or absent; parts outside the standard paths: {}",
                self.unlabelled.join(", ")
            )
        }
    }

    pub fn kind_points(&self, kind: &str, evidence: &mut Evidence) -> Got<Vec<Point>> {
        let surfaces = self.surfaces(kind);
        if surfaces.is_empty() {
            return Err(vec![self.absent(kind)]);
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

    pub fn owner_of(&self, mesh: &Mesh, vertex: usize) -> Option<&str> {
        let (joints, weights) = (mesh.joints.as_ref()?, mesh.weights.as_ref()?);
        let weights = weights[vertex];
        let slot = (0..weights.len()).fold(0, |best, slot| if weights[slot] > weights[best] { slot } else { best });
        if weights[slot] <= 0.0 {
            return None;
        }
        self.owner.get(usize::from(joints[vertex][slot]))?.as_deref()
    }

    pub fn owned(&self, owners: &[String], kind: Option<&str>, evidence: &mut Evidence) -> Vec<Point> {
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
                    .filter(|&v| self.owner_of(mesh, v).is_some_and(|owner| globbed(owners, owner)))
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

fn surfaces<'a>(tree: &'a PartTree, geometry: &Geometry) -> BTreeMap<String, Vec<Surface<'a>>> {
    let mut kinds: BTreeMap<String, Vec<Surface<'a>>> = BTreeMap::new();
    let mut whole: BTreeMap<&SemanticPath, &str> = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        if let Some(rule) = geometry.parts.iter().find(|rule| globbed(&rule.paths, path.as_str())) {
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
