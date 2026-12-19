mod external;
use super::{Assembly, Collider, Draft, Vec3, guide::Guide};
pub use external::{Fit, Fitted};
use kata_stark::{Body, Kind, Request, SeamGroup};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

#[derive(Deserialize)]
struct Settings {
    stark: kata_stark::Config,
    near_m: f32,
}
static SETTINGS: LazyLock<Settings> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../assets/soft_solve.json")).expect("soft solve config")
});

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cloth {
    pub steps: u32,
    iterations: u32,
    tolerance_n: f64,
    gravity: [f32; 3],
    pub(super) density: f32,
    pub(super) stretch: f32,
    pub(super) shear: f32,
    pub(super) bend: f32,
    pub(super) guide: f32,
    self_gap: Option<f32>,
    stitch: f32,
}

impl Default for Cloth {
    fn default() -> Self {
        Self {
            steps: 24,
            iterations: 8,
            tolerance_n: 1e-5,
            gravity: [0., -9.81, 0.],
            density: 0.22,
            stretch: 165.,
            shear: 52.,
            bend: 0.32,
            guide: 85.,
            self_gap: None,
            stitch: 1000.,
        }
    }
}

pub(super) struct Domain<'a> {
    pub active: &'a [bool],
    pub colliders: &'a [Collider<'a>],
}

fn index(i: usize) -> u32 {
    u32::try_from(i).expect("mesh index")
}

fn surface(x: &[Vec3], triangles: Vec<[u32; 3]>, fixed: Vec<u32>, kind: Kind) -> Body {
    let rest: Vec<_> = x.iter().map(|p| p.as_dvec3().to_array()).collect();
    Body {
        kind,
        start: rest.clone(),
        target: rest.clone(),
        rest,
        triangles,
        surface_points: index(x.len()),
        fixed,
        thickness_m: 0.,
        moduli: [0.; 2],
        bending_nm: 0.,
        tets: vec![],
        shape: vec![],
        volume: vec![],
        guide_n_m: 0.,
        loads: vec![],
        tri_rest: vec![],
        segments: vec![],
        hinges: vec![],
    }
}

#[derive(Default)]
struct Constraints {
    seams: Vec<SeamGroup>,
    targets: Vec<Vec3>,
    density: Vec<f32>,
}

impl Constraints {
    fn pull(&mut self, point: u32, target: Vec3, stiffness: f32) {
        // A pull stays compliant. Disable the attachment's automatic stiffening.
        self.seams.push(SeamGroup {
            body_a: 0,
            body_b: 1,
            pairs: vec![[point, index(self.targets.len())]],
            stiffness: stiffness.into(),
            tolerance: f64::MAX,
        });
        self.targets.push(target);
    }
}

impl Cloth {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.density <= 0.
            || self.iterations == 0
            || self.tolerance_n <= 0.
            || [
                self.stretch,
                self.shear,
                self.bend,
                self.guide,
                self.stitch,
                self.self_gap.unwrap_or_default(),
            ]
            .iter()
            .any(|&v| v < 0.)
        {
            return Err("use positive density and iterations, nonnegative stiffness and gaps".into());
        }
        Ok(())
    }

    fn membrane(&self, x: &[Vec3], faces: Vec<[u32; 3]>, fixed: Vec<u32>) -> Body {
        let mut b = surface(x, faces, fixed, Kind::Membrane);
        b.moduli = [self.shear.into(), self.stretch.into()];
        b.bending_nm = self.bend.into();
        b.thickness_m = 0.5 * f64::from(self.self_gap.unwrap_or_default());
        b
    }

    fn settle(
        &self,
        x: &mut [Vec3],
        mut b: Body,
        colliders: &[Collider],
        friction: f32,
        constraints: Constraints,
    ) -> Result<(f32, String), String> {
        let config = &SETTINGS.stark;
        let mut pairs = Vec::new();
        if self.self_gap.is_some_and(|v| v > 0.) {
            pairs.push([0, 0]);
        }
        let mut bodies = vec![];
        if !constraints.targets.is_empty() {
            let targets = &constraints.targets;
            bodies.push(surface(
                targets,
                vec![],
                (0..index(targets.len())).collect(),
                Kind::Pinned,
            ));
        }
        for c in colliders {
            let xyz: Vec<_> = c.mesh.positions.iter().copied().map(Vec3::from).collect();
            let faces = c.faces().to_vec();
            b.thickness_m = b.thickness_m.max(SETTINGS.near_m.into());
            let mut pinned = surface(&xyz, faces, (0..index(xyz.len())).collect(), Kind::Pinned);
            pinned.thickness_m = f64::from(c.rule.clearance).max(SETTINGS.near_m.into());
            for p in &mut b.start {
                let v = glam::DVec3::from(*p).as_vec3();
                *p = (v + c.shift_to(v, c.rule.clearance.max(SETTINGS.near_m * 2.)))
                    .as_dvec3()
                    .to_array();
            }
            b.target.clone_from(&b.start);
            pairs.push([0, index(bodies.len() + 1)]);
            bodies.push(pinned);
        }
        let mut total_area = 0.;
        let mut masses = vec![0.; x.len()];
        for (f, tri) in b.triangles.iter().enumerate() {
            let [origin, second, third] = tri.map(|i| glam::DVec3::from(b.rest[i as usize]));
            let area = b
                .tri_rest
                .get(f)
                .map_or_else(|| (second - origin).cross(third - origin).length() * 0.5, |t| t.area);
            total_area += area;
            let density = constraints.density.get(f).copied().unwrap_or(self.density);
            for &i in tri {
                masses[i as usize] += area * f64::from(density) / 3.;
            }
        }
        b.guide_n_m = f64::from(self.guide) * total_area / f64::from(b.surface_points);
        b.loads = masses
            .iter()
            .enumerate()
            .map(|(i, &mass)| (index(i), (Vec3::from(self.gravity).as_dvec3() * mass).to_array()))
            .collect();
        let fixed = b.fixed.clone();
        bodies.insert(0, b);
        let request = Request {
            bodies,
            seams: constraints.seams,
            pair_friction: vec![friction.into(); pairs.len()],
            pairs,
            iterations: self.steps.saturating_mul(self.iterations),
            tolerance_n: self.tolerance_n,
        };
        let reply = kata_stark::solve(&request, config).map_err(|e| e.to_string())?;
        let mut peak = 0_f32;
        for (p, &result) in x.iter_mut().zip(&reply.positions[0]) {
            let v = glam::DVec3::from(result).as_vec3();
            peak = peak.max(v.distance(*p));
            *p = v;
        }
        for i in fixed {
            x[i as usize] = glam::DVec3::from(request.bodies[0].target[i as usize]).as_vec3();
        }
        // Directed legacy surfaces include the supporting plane beyond an open boundary.
        for collider in colliders {
            for point in &mut *x {
                *point += collider.shift(*point);
            }
        }
        Ok((peak, "stark".into()))
    }
}

impl Assembly {
    fn stitches(&self, draft: &Draft, sheet: &mut super::Sheet, points: &[u32], basting: bool) {
        if basting {
            let mut foot = std::collections::BTreeMap::new();
            for (id, tracks) in &self.tracks {
                let k = draft.interfaces[id].machine.as_ref().expect("compiled machine").foot;
                for track in tracks {
                    for pair in track.vertices.windows(2) {
                        foot.insert(super::edge_key(points[pair[0]], points[pair[1]]), k);
                    }
                }
            }
            for hinge in &mut sheet.hinges {
                let [a, b, _, _] = hinge.verts;
                if let Some(&k) = foot.get(&super::edge_key(a, b)) {
                    hinge.stiffness += f64::from(k);
                }
            }
        }
        for construction in self.construction.values() {
            for &[i, j] in &construction.stitches {
                let rest = Vec3::from(self.strip.positions[i]).distance(self.strip.positions[j].into());
                if rest > 0. && points[i] != points[j] {
                    sheet.segments.push(kata_stark::Segment {
                        a: points[i],
                        b: points[j],
                        rest_m: rest.into(),
                        stiffness_n_m: f64::from(draft.solve.stitch * rest),
                        tension_only: true,
                    });
                }
            }
        }
    }

    pub(super) fn relax(
        &self,
        draft: &Draft,
        x: &mut [Vec3],
        guides: &[Guide],
        domain: &Domain,
        basting: bool,
    ) -> Result<(f32, String), String> {
        let mut settings = draft.solve.clone();
        if basting {
            settings.steps = draft.sew.as_ref().expect("basting").steps;
        }
        if settings.steps == 0 {
            return Ok((0., "placement".into()));
        }
        let mut fixed = vec![false; x.len()];
        for (i, &j) in self.leader.iter().enumerate() {
            fixed[j] |= self.pinned[i] || !domain.active[i];
            fixed[i] |= i != j;
        }
        let points: Vec<_> = self.leader.iter().map(|&i| index(i)).collect();
        let faces = self
            .strip
            .indices
            .iter()
            .map(|tri| tri.map(|i| points[i as usize]))
            .collect();
        let mut sheet = self.cloth(draft, &points, None)?;
        let mut constraints = Constraints {
            density: vec![settings.density; self.strip.indices.len()],
            ..Constraints::default()
        };
        if basting {
            for [a, b] in draft.seams.values() {
                constraints.seams.push(SeamGroup {
                    body_a: 0,
                    body_b: 0,
                    pairs: self.pairs(a, b).map(|(i, j)| [points[i], points[j]]).collect(),
                    stiffness: SETTINGS.stark.pin_stiffness_n_m,
                    tolerance: SETTINGS.stark.pin_tolerance_m,
                });
            }
        }
        self.stitches(draft, &mut sheet, &points, basting);
        let mut friction = 0_f32;
        for (id, cut) in &draft.panels {
            let f = cut.material(draft)?;
            friction = friction.max(f.friction);
            constraints.density[self.faces[id].clone()].fill(f.density);
            for pull in &cut.pulls {
                if pull.stiffness <= 0. || pull.uv.iter().any(|v| !(0. ..=1.).contains(v)) {
                    return Err(format!("{id}: use positive pull stiffness and UV in [0,1]"));
                }
                let i = self.leader[self.nearest(id, pull.uv)];
                constraints.pull(index(i), pull.to.into(), pull.stiffness);
            }
            if draft.panels.len() == 1 {
                settings.guide = cut.guide.unwrap_or(settings.guide);
                settings.shear = f.shear;
            }
        }
        for h in &mut sheet.hinges {
            let [a, b, _, _] = h.verts.map(|i| i as usize);
            let angle = guides[a].angle.midpoint(guides[b].angle);
            let edge = (self.rest[a] - self.rest[b]).normalize_or_zero().perp();
            if edge.x == 0. || edge.y == 0. {
                h.rest_angle += f64::from(angle.dot(edge * edge));
            }
        }
        let mut b = settings.membrane(
            x,
            faces,
            fixed
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| f.then_some(index(i)))
                .collect(),
        );
        b.bending_nm = 0.;
        b.tri_rest = sheet.tri_rest;
        b.segments = sheet.segments;
        b.hinges = sheet.hinges;
        let result = settings.settle(x, b, domain.colliders, friction, constraints)?;
        for (i, &j) in self.leader.iter().enumerate() {
            x[i] = x[j];
        }
        Ok(result)
    }
}
