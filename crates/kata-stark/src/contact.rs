//! Stark filters whole collision meshes. Partition only along changes of triangle exclusions,
//! leaving each self-contact surface intact so its shared vertices remain neighbours.
use kata_physics::Problem;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub struct Contact {
    pub surfaces: Vec<(u32, Vec<[u32; 3]>)>,
    pub pairs: Vec<[u32; 2]>,
    pub friction: Vec<f64>,
}

impl Contact {
    fn add(&mut self, body: u32, faces: Vec<[u32; 3]>) -> u32 {
        let id = u32::try_from(self.surfaces.len()).expect("surface count");
        self.surfaces.push((body, faces));
        id
    }

    fn pair(&mut self, a: u32, b: u32, friction: f64) {
        self.pairs.push([a.min(b), a.max(b)]);
        self.friction.push(friction);
    }

    pub fn build(problem: &Problem) -> Self {
        let mut out = Self::default();
        let mut masks = BTreeMap::<_, BTreeSet<_>>::new();
        for &[a, b, i, j] in &problem.contact.exclusions {
            masks.entry((a, i)).or_default().insert((b, j));
            masks.entry((b, j)).or_default().insert((a, i));
        }
        let mut groups = BTreeMap::new();
        let active: BTreeSet<_> = problem.pairs.iter().flatten().copied().collect();
        for body in active {
            let faces = problem.bodies[body as usize].contact_faces();
            let mut partition = BTreeMap::new();
            for (i, &triangle) in (0u32..).zip(faces) {
                let mask = masks.get(&(body, i));
                let (_, tris) = partition.entry(mask).or_insert((i, Vec::new()));
                tris.push(triangle);
            }
            let patches: Vec<_> = partition
                .into_iter()
                .map(|(mask, (i, tris))| (i, mask, out.add(body, tris)))
                .collect();
            groups.insert(body, patches);
        }
        for (index, &[a, b]) in problem.pairs.iter().enumerate() {
            let mu = problem.pair_friction.get(index).copied().unwrap_or_default();
            if a == b {
                let id = if groups[&a].len() == 1 {
                    groups[&a][0].2
                } else {
                    out.add(a, problem.bodies[a as usize].contact_faces().to_vec())
                };
                out.pair(id, id, mu);
                continue;
            }
            for &(_, mask, left) in &groups[&a] {
                for &(j, _, right) in &groups[&b] {
                    if !mask.is_some_and(|m| m.contains(&(b, j))) {
                        out.pair(left, right, mu);
                    }
                }
            }
        }
        out
    }
}
