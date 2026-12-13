use std::collections::BTreeMap;

use glam::Vec3;
use kata_kernel::world_matrices;
use kata_lib::mesh::boundary_loops;
use kata_model::standard::{FaceRules, Standard};
use kata_model::{Anchor, Mesh, PartTree, SemanticPath};

use crate::report::{Item, Status};

pub type Found = BTreeMap<SemanticPath, BTreeMap<String, Anchor>>;
type Names<'a> = (&'a [String; 2], &'a [String; 2]);
pub type Group<'a> = (SemanticPath, &'a Mesh, BTreeMap<String, Vec<u32>>);

fn anchor(mesh: &Mesh, vertex: u32) -> Option<Anchor> {
    let face = mesh.indices.iter().position(|face| face.contains(&vertex))?;
    let mut barycentric = [0.0; 3];
    barycentric[mesh.indices[face].iter().position(|&corner| corner == vertex)?] = 1.0;
    Some(Anchor {
        face: u32::try_from(face).expect("face counts fit u32"),
        barycentric,
    })
}

fn point(mesh: &Mesh, vertex: u32) -> Vec3 {
    Vec3::from(mesh.positions[vertex as usize])
}

pub struct Landmarks<'a> {
    pub standard: &'a Standard,
    pub joints: BTreeMap<String, Vec3>,
    pub found: Found,
    pub items: Vec<Item>,
    centroids: BTreeMap<String, Vec<Vec3>>,
}

impl<'a> Landmarks<'a> {
    pub fn new(tree: &PartTree, bones: &BTreeMap<String, String>, standard: &'a Standard) -> Self {
        let joints = tree.skeleton.as_ref().map_or_else(BTreeMap::new, |skeleton| {
            let worlds = world_matrices(skeleton);
            bones
                .iter()
                .filter(|(name, _)| standard.joint(name).is_some())
                .filter_map(|(name, joint)| {
                    let at = skeleton.names.iter().position(|known| known == joint)?;
                    let world = worlds[at];
                    Some((name.clone(), Vec3::new(world[0][3], world[1][3], world[2][3])))
                })
                .collect()
        });
        Self {
            standard,
            joints,
            found: Found::new(),
            items: Vec::new(),
            centroids: BTreeMap::new(),
        }
    }

    fn put(&mut self, path: &SemanticPath, mesh: &Mesh, name: &str, vertex: u32, confidence: f32, evidence: String) {
        let label = format!("{path}/{name}");
        if mesh.landmarks.contains_key(name) {
            self.items
                .push(Item::new(label, Status::Authored, 1.0, "the part already has it"));
            return;
        }
        let Some(anchor) = anchor(mesh, vertex) else {
            return;
        };
        self.found
            .entry(path.clone())
            .or_default()
            .insert(name.to_owned(), anchor);
        self.items
            .push(Item::new(label, Status::Inferred, confidence, evidence));
    }

    fn missing(&mut self, role: &str, name: &str, why: impl Into<String>) {
        self.items
            .push(Item::new(format!("{role}/{name}"), Status::Missing, 0.0, why));
    }

    pub fn role(&mut self, role: &str, parts: &[Group]) {
        let Some(kind) = self.standard.parts.get(role) else {
            return;
        };
        let radius = self.standard.inference.joint_landmark_radius;
        for (name, joint) in &kind.landmarks.joints {
            let Some(&target) = self.joints.get(joint) else {
                self.missing(role, name, format!("joint {joint} is not mapped"));
                continue;
            };
            let best = parts
                .iter()
                .flat_map(|(path, mesh, _)| {
                    (0..mesh.positions.len()).map(move |vertex| {
                        let vertex = u32::try_from(vertex).expect("vertex counts fit u32");
                        (path, *mesh, vertex, point(mesh, vertex).distance(target))
                    })
                })
                .min_by(|a, b| a.3.total_cmp(&b.3));
            match best.filter(|(_, _, _, distance)| *distance <= radius) {
                Some((path, mesh, vertex, distance)) => self.put(
                    &path.clone(),
                    mesh,
                    name,
                    vertex,
                    1.0 - distance / radius,
                    format!("surface point nearest joint {joint}, {distance:.3} m away"),
                ),
                None => self.missing(role, name, format!("no vertex within {radius} m of joint {joint}")),
            }
        }
        for (name, scope) in &kind.landmarks.top {
            let best = parts
                .iter()
                .flat_map(|(path, mesh, regions)| {
                    let vertices: Vec<u32> = if scope == "part" {
                        (0..mesh.positions.len())
                            .map(|v| u32::try_from(v).expect("fits"))
                            .collect()
                    } else {
                        regions
                            .get(scope)
                            .into_iter()
                            .flatten()
                            .flat_map(|&face| mesh.indices[face as usize])
                            .collect()
                    };
                    vertices.into_iter().map(move |vertex| (path, *mesh, vertex))
                })
                .max_by(|a, b| point(a.1, a.2).y.total_cmp(&point(b.1, b.2).y));
            match best {
                Some((path, mesh, vertex)) => {
                    let evidence = format!("highest vertex of {scope}");
                    self.put(&path.clone(), mesh, name, vertex, 1.0, evidence);
                }
                None => self.missing(role, name, format!("no {scope} surface to take the top of")),
            }
        }
        if let Some(name) = &kind.landmarks.centers {
            for (path, mesh, regions) in parts {
                self.centers(path, mesh, regions, name);
            }
        }
        if kind.landmarks.face {
            self.face(role, parts);
        }
    }

    fn centers(&mut self, path: &SemanticPath, mesh: &Mesh, regions: &BTreeMap<String, Vec<u32>>, name: &str) {
        let sides: Vec<(String, Vec<u32>)> = regions
            .iter()
            .filter_map(|(region, faces)| {
                let side = region
                    .split('.')
                    .find(|segment| self.standard.skeleton.sides.contains_key(*segment))?;
                Some((format!("{name}.{side}"), faces.clone()))
            })
            .collect();
        let own = path
            .as_str()
            .split('.')
            .find(|segment| self.standard.skeleton.sides.contains_key(*segment))
            .map(str::to_owned);
        let groups = if sides.is_empty() {
            let faces = (0..mesh.indices.len())
                .map(|f| u32::try_from(f).expect("fits"))
                .collect();
            vec![(name.to_owned(), faces)]
        } else {
            sides
        };
        for (label, faces) in groups {
            let side = label
                .rsplit('.')
                .next()
                .filter(|side| self.standard.skeleton.sides.contains_key(*side))
                .map(str::to_owned)
                .or_else(|| own.clone());
            let vertices: Vec<u32> = faces.iter().flat_map(|&face| mesh.indices[face as usize]).collect();
            if vertices.is_empty() {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let middle = vertices.iter().map(|&v| point(mesh, v)).sum::<Vec3>() / vertices.len() as f32;
            if let Some(side) = side {
                self.centroids.entry(side).or_default().push(middle);
            }
            let nearest = vertices.iter().copied().min_by(|&a, &b| {
                point(mesh, a)
                    .distance(middle)
                    .total_cmp(&point(mesh, b).distance(middle))
            });
            if let Some(vertex) = nearest {
                self.put(path, mesh, &label, vertex, 1.0, "vertex nearest the centroid".into());
            }
        }
    }

    fn frame(&self, first: &str, second: &str) -> Option<(Vec3, Vec3)> {
        if let (Some(&left), Some(&right)) = (self.joints.get(first), self.joints.get(second)) {
            return Some((left, right));
        }
        let center = |joint: &str| {
            let side = joint
                .split('.')
                .find(|segment| self.standard.skeleton.sides.contains_key(*segment))?;
            let points = self.centroids.get(side)?;
            #[allow(clippy::cast_precision_loss)]
            let mean = points.iter().sum::<Vec3>() / points.len() as f32;
            Some(mean)
        };
        Some((center(first)?, center(second)?))
    }

    fn face(&mut self, role: &str, parts: &[Group]) {
        let rules = &self.standard.inference.face;
        let wanted = [&rules.eye.name, &rules.mouth.name, &rules.nose.name];
        let [first, second] = &rules.frame;
        let Some((left, right)) = self.frame(first, second) else {
            for feature in wanted {
                self.missing(
                    role,
                    feature,
                    format!("{first} and {second} are not both mapped and no part gives eye centers, so the face has no frame"),
                );
            }
            return;
        };
        let frame = Frame {
            center: (left + right) / 2.0,
            span: (left - right).length(),
        };
        let mut eyes: BTreeMap<String, (usize, Vec<u32>)> = BTreeMap::new();
        let mut mouth: Option<(usize, Vec<u32>, f32)> = None;
        let mut nose: Option<(usize, u32, f32)> = None;
        for (at, (_, mesh, _)) in parts.iter().enumerate() {
            for chain in boundary_loops(&mesh.positions, &mesh.indices) {
                let shape = frame.shape(mesh, &chain);
                if let Some(side) = shape
                    .eye(&rules.eye, frame.span)
                    .and_then(|sign| self.standard.side_named(sign))
                {
                    if eyes.get(side).is_none_or(|(_, kept)| kept.len() < chain.len()) {
                        eyes.insert(side.to_owned(), (at, chain));
                    }
                } else if shape.mouth(&rules.mouth, frame.span)
                    && mouth.as_ref().is_none_or(|kept| kept.2 < shape.width)
                {
                    mouth = Some((at, chain, shape.width));
                }
            }
            if let Some(vertex) = frame.nose(mesh, rules) {
                let front = point(mesh, vertex).z;
                if nose.is_none_or(|kept| kept.2 < front) {
                    nose = Some((at, vertex, front));
                }
            }
        }
        let [eye, mouth_name, nose_name] = wanted;
        for (side, (at, chain)) in &eyes {
            let (path, mesh, _) = &parts[*at];
            let away = |vertex: &u32| (point(mesh, *vertex).x - frame.center.x).abs();
            let names = (&rules.eye.corners, &rules.eye.edges);
            self.opening(path, mesh, &format!("{eye}.{side}"), chain, away, names);
        }
        if let Some((at, chain, _)) = &mouth {
            let (path, mesh, _) = &parts[*at];
            let x = |vertex: &u32| point(mesh, *vertex).x;
            self.opening(
                path,
                mesh,
                mouth_name,
                chain,
                x,
                (&rules.mouth.corners, &rules.mouth.edges),
            );
        }
        if let Some((at, vertex, _)) = nose {
            let (path, mesh, _) = &parts[at];
            self.put(
                path,
                mesh,
                nose_name,
                vertex,
                1.0,
                "frontmost vertex on the midline below the eyes".into(),
            );
        }
        let sides = self
            .standard
            .skeleton
            .sides
            .keys()
            .filter(|side| !eyes.contains_key(*side))
            .cloned();
        let lost: Vec<String> = sides
            .map(|side| format!("{eye}.{side}"))
            .chain(mouth.is_none().then(|| mouth_name.clone()))
            .chain(nose.is_none().then(|| nose_name.clone()))
            .collect();
        for feature in lost {
            self.missing(
                role,
                &feature,
                format!("no {feature} opening or point fits the face frame"),
            );
        }
    }

    fn opening(
        &mut self,
        path: &SemanticPath,
        mesh: &Mesh,
        prefix: &str,
        chain: &[u32],
        along: impl Fn(&u32) -> f32,
        names: Names,
    ) {
        let order = |a: &&u32, b: &&u32| along(a).total_cmp(&along(b));
        let (Some(&low), Some(&high)) = (chain.iter().min_by(order), chain.iter().max_by(order)) else {
            return;
        };
        self.chains(path, mesh, prefix, chain, [low, high], names);
    }

    fn chains(&mut self, path: &SemanticPath, mesh: &Mesh, prefix: &str, chain: &[u32], ends: [u32; 2], names: Names) {
        let (names, edges) = names;
        let at = |vertex: u32| chain.iter().position(|&v| v == vertex).expect("ends lie on the chain");
        let (start, end) = (at(ends[0]), at(ends[1]));
        let count = chain.len();
        let forward: Vec<u32> = (0..=(end + count - start) % count)
            .map(|step| chain[(start + step) % count])
            .collect();
        let backward: Vec<u32> = (0..=(start + count - end) % count)
            .map(|step| chain[(start + count - step) % count])
            .collect();
        let height = |run: &[u32]| {
            #[allow(clippy::cast_precision_loss)]
            let mean = run.iter().map(|&v| point(mesh, v).y).sum::<f32>() / run.len().max(1) as f32;
            mean
        };
        let (upper, lower) = if height(&forward) >= height(&backward) {
            (forward, backward)
        } else {
            (backward, forward)
        };
        for (name, vertex) in names.iter().zip(ends) {
            self.put(
                path,
                mesh,
                &format!("{prefix}.{name}"),
                vertex,
                1.0,
                format!("corner of the {prefix} opening"),
            );
        }
        for (lid, run) in [(&edges[0], upper), (&edges[1], lower)] {
            for (step, &vertex) in run.iter().enumerate() {
                let evidence = format!("{lid} edge of the {prefix} opening, from {} to {}", names[0], names[1]);
                self.put(path, mesh, &format!("{prefix}.{lid}.{step:02}"), vertex, 1.0, evidence);
            }
        }
    }
}

struct Frame {
    center: Vec3,
    span: f32,
}

struct Shape {
    dx: f32,
    dy: f32,
    width: f32,
    height: f32,
}

impl Frame {
    fn shape(&self, mesh: &Mesh, chain: &[u32]) -> Shape {
        let points: Vec<Vec3> = chain.iter().map(|&v| point(mesh, v)).collect();
        #[allow(clippy::cast_precision_loss)]
        let middle = points.iter().sum::<Vec3>() / points.len().max(1) as f32;
        let low = points.iter().fold(Vec3::INFINITY, |low, p| low.min(*p));
        let high = points.iter().fold(Vec3::NEG_INFINITY, |high, p| high.max(*p));
        Shape {
            dx: middle.x - self.center.x,
            dy: middle.y - self.center.y,
            width: high.x - low.x,
            height: high.y - low.y,
        }
    }

    fn nose(&self, mesh: &Mesh, rules: &FaceRules) -> Option<u32> {
        let rule = &rules.nose;
        (0..mesh.positions.len())
            .map(|v| u32::try_from(v).expect("vertex counts fit u32"))
            .filter(|&v| {
                let p = point(mesh, v);
                let below = (self.center.y - p.y) / self.span;
                (rule.below[0]..=rule.below[1]).contains(&below)
                    && (p.x - self.center.x).abs() <= rule.apart * self.span
                    && p.z > self.center.z
            })
            .max_by(|&a, &b| point(mesh, a).z.total_cmp(&point(mesh, b).z))
    }
}

impl Shape {
    fn eye(&self, rule: &kata_model::standard::EyeRule, span: f32) -> Option<f32> {
        let inside = |range: [f32; 2], value: f32| (range[0] * span..=range[1] * span).contains(&value);
        (self.dy.abs() <= rule.rise * span
            && inside(rule.apart, self.dx.abs())
            && inside(rule.width, self.width)
            && inside(rule.height, self.height))
        .then_some(self.dx)
    }

    fn mouth(&self, rule: &kata_model::standard::MouthRule, span: f32) -> bool {
        (rule.below[0] * span..=rule.below[1] * span).contains(&-self.dy)
            && self.dx.abs() <= rule.apart * span
            && (rule.width[0] * span..=rule.width[1] * span).contains(&self.width)
    }
}
