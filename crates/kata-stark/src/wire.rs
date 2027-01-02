//! The byte layout read by `cpp/protocol.cpp`: little-endian, counts as u32.
use crate::COMMIT;
use kata_physics::{AttachmentKind, BackendMeta, Body, Config, Error, Kind, Problem, Reply};
use std::path::Path;

const MAGIC: u32 = 0x4B53_544B;
const VERSION: u32 = 10;

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend(v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).expect("counts fit in u32"));
    }
    fn text(&mut self, path: &Path) {
        let s = path.to_string_lossy();
        self.len(s.len());
        self.0.extend(s.as_bytes());
    }
    fn points(&mut self, points: &[[f64; 3]]) {
        for v in points.iter().flatten() {
            self.f64(*v);
        }
    }
    fn indices<const N: usize>(&mut self, cells: &[[u32; N]]) {
        self.len(cells.len());
        for i in cells.iter().flatten() {
            self.u32(*i);
        }
    }
    fn u32s(&mut self, values: &[u32]) {
        self.len(values.len());
        for &v in values {
            self.u32(v);
        }
    }
    fn f64s(&mut self, values: &[f64]) {
        self.len(values.len());
        for &v in values {
            self.f64(v);
        }
    }
}

fn encode_body(w: &mut Writer, b: &Body) {
    w.u8(match b.kind {
        Kind::Pinned => 0,
        Kind::Soft => 1,
    });
    w.len(b.rest.len());
    w.points(&b.rest);
    w.points(&b.start);
    w.points(&b.target);
    w.indices(&b.triangles);
    w.u32(b.surface_points);
    w.f64(b.thickness_m);
    w.f64(b.volume_density);
    w.f64(b.surface_density);
    w.f64(b.solid_moduli[0]);
    w.f64(b.solid_moduli[1]);
    w.f64(b.membrane_moduli[0]);
    w.f64(b.membrane_moduli[1]);
    w.f64(b.bending_nm);
    w.f64s(&b.bending_scale);
    w.indices(&b.tets);
    for v in b.shape.iter().flatten().chain(&b.volume) {
        w.f64(*v);
    }
    w.len(b.cell_moduli.len());
    for &[mu, kappa] in &b.cell_moduli {
        w.f64(mu);
        w.f64(kappa);
    }
    w.len(b.pin_groups.len());
    for g in &b.pin_groups {
        w.u32s(&g.points);
        w.len(g.targets.len());
        w.points(&g.targets);
        w.f64(g.stiffness_n_m);
        w.f64(g.tolerance_m);
    }
    w.f64(b.guide_n_m);
    w.f64(b.proximal_n_m);
    w.len(b.loads.len());
    for (i, f) in &b.loads {
        w.u32(*i);
        w.points(&[*f]);
    }
    w.len(b.tri_rest.len());
    for t in &b.tri_rest {
        for v in t.dm_inv {
            w.f64(v);
        }
        w.f64(t.area);
    }
    w.len(b.segments.len());
    for s in &b.segments {
        w.u32(s.a);
        w.u32(s.b);
        w.f64(s.rest_m);
        w.f64(s.stiffness_n_m);
        w.u8(s.tension_only.into());
    }
    w.len(b.hinges.len());
    for h in &b.hinges {
        for i in h.verts {
            w.u32(i);
        }
        w.f64(h.rest_angle);
        w.f64(h.edge_over_height);
        w.f64(h.stiffness);
    }
}

pub fn encode(problem: &Problem, config: &Config, energies: &Path, output: &Path) -> Vec<u8> {
    let mut w = Writer(vec![]);
    w.u32(MAGIC);
    w.u32(VERSION);
    w.f64(problem.tolerance_n);
    w.u32(problem.iterations);
    w.u32(config.threads);
    w.u32(config.attempts);
    w.u32(config.halvings);
    w.f64(config.step_reach_m);
    w.points(&[problem.gravity]);
    w.f64(problem.contact.min_stiffness);
    w.f64(problem.contact.max_stiffness);
    w.f64(problem.contact.friction_stick_slide_threshold);
    w.u8(problem.contact.triangle_point_enabled.into());
    w.u8(problem.contact.edge_edge_enabled.into());
    w.text(energies);
    w.text(output);
    w.len(problem.bodies.len());
    for b in &problem.bodies {
        encode_body(&mut w, b);
    }
    let contact = crate::contact::Contact::build(problem);
    w.len(contact.surfaces.len());
    for (body, faces) in contact.surfaces {
        w.u32(body);
        w.indices(&faces);
    }
    w.indices(&contact.pairs);
    w.f64s(&contact.friction);
    w.len(problem.attachments.len());
    for a in &problem.attachments {
        w.u32(a.body_a);
        w.u32(a.body_b);
        match &a.kind {
            AttachmentKind::PointPoint => w.u8(0),
            AttachmentKind::PointEdge => w.u8(1),
            AttachmentKind::PointTriangle => w.u8(2),
            AttachmentKind::Slide { gaps_m, transition_m } => {
                w.u8(3);
                w.f64s(gaps_m);
                w.f64(*transition_m);
            }
        }
        w.u32s(&a.points_a);
        w.u32s(&a.targets_b);
        w.f64s(&a.bary_b);
        w.f64(a.stiffness_n_m);
        w.f64(a.tolerance_m);
    }
    w.len(problem.links.len());
    for l in &problem.links {
        w.u32(l.body_a);
        w.u32(l.node_a);
        w.u32(l.body_b);
        w.u32(l.node_b);
        w.f64(l.rest_m);
        w.f64(l.stiffness_n_m);
        w.u8(l.tension_only.into());
    }
    w.0
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or_else(|| Error::Failed("Stark's reply ended early".into()))?;
        self.0 = rest;
        Ok(*head)
    }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, Error> {
        if self.0.len() < n {
            return Err(Error::Failed("Stark's reply ended early".into()));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head.to_vec())
    }
    fn u32(&mut self) -> Result<u32, Error> {
        self.take().map(u32::from_le_bytes)
    }
    fn f64(&mut self) -> Result<f64, Error> {
        self.take().map(f64::from_le_bytes)
    }
}

pub struct Attempt {
    pub reply: Reply,
    pub stalled: bool,
    pub slide_faces: Vec<u32>,
}

pub fn decode(bytes: &[u8], problem: &Problem) -> Result<Attempt, Error> {
    let mut r = Reader(bytes);
    if r.u32()? != MAGIC {
        return Err(Error::Failed("Stark's reply is not a kata-stark reply".into()));
    }
    let n = r.u32()? as usize;
    let commit = String::from_utf8_lossy(&r.bytes(n)?).into_owned();
    if commit != COMMIT {
        return Err(Error::Unavailable(format!(
            "the Stark helper was built from Stark {commit}, but Kata expects {COMMIT}; rebuild it or point KATA_STARK at a matching one"
        )));
    }
    let converged = r.take::<1>()?[0] == 1;
    let finite = r.take::<1>()?[0] == 1;
    let stalled = r.take::<1>()?[0] == 1;
    let newton_steps = r.u32()?;
    let retries = r.u32()?;
    let residual_n = r.f64()?;
    let seconds = r.f64()?;
    let mut positions = vec![];
    for body in 0..r.u32()? as usize {
        let n = r.u32()? as usize;
        if problem.bodies.get(body).is_none_or(|b| b.rest.len() != n) {
            return Err(Error::Failed("Stark's reply does not match the request".into()));
        }
        let mut points = Vec::with_capacity(n);
        for _ in 0..n {
            points.push([r.f64()?, r.f64()?, r.f64()?]);
        }
        if !finite || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Failed(
                "Stark's forces or positions became non-finite (NaN or infinite); \
                 check for parts touching at the start, flattened cells or extreme materials"
                    .into(),
            ));
        }
        positions.push(points);
    }
    if positions.len() != problem.bodies.len() {
        return Err(Error::Failed("Stark's reply does not match the request".into()));
    }
    if !residual_n.is_finite() || (converged && residual_n > problem.tolerance_n) {
        return Err(Error::Failed(format!(
            "Stark's reply is inconsistent: residual {residual_n} N with converged {converged} against tolerance {} N",
            problem.tolerance_n
        )));
    }
    let reply = Reply {
        backend: BackendMeta {
            name: "stark",
            version: COMMIT,
        },
        converged,
        newton_steps,
        retries,
        bisections: 0,
        target_fraction: 1.,
        residual_n,
        seconds,
        positions,
    };
    let mut slide_faces = vec![];
    for group in &problem.attachments {
        if let AttachmentKind::Slide { gaps_m, .. } = &group.kind {
            for _ in gaps_m {
                let face = r.u32()?;
                if face as usize >= problem.bodies[group.body_b as usize].triangles.len() {
                    return Err(Error::Failed("invalid slide face in Stark reply".into()));
                }
                slide_faces.push(face);
            }
        }
    }
    Ok(Attempt {
        reply,
        stalled,
        slide_faces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_physics::{AttachmentGroup, AttachmentKind, ContactParams, CrossLink, PinGroup};

    fn sample_body(kind: Kind, n: usize) -> Body {
        Body {
            kind,
            tri_rest: vec![],
            segments: vec![],
            hinges: vec![],
            rest: vec![[0.; 3]; n],
            start: vec![[0.; 3]; n],
            target: vec![[0.; 3]; n],
            triangles: vec![],
            contact_triangles: vec![],
            surface_points: u32::try_from(n).expect("small"),
            thickness_m: 0.,
            volume_density: 0.,
            surface_density: 0.,
            solid_moduli: [0., 0.],
            membrane_moduli: [0., 0.],
            bending_nm: 0.,
            bending_scale: vec![],
            tets: vec![],
            shape: vec![],
            volume: vec![],
            cell_moduli: vec![],
            pin_groups: vec![],
            guide_n_m: 0.,
            proximal_n_m: 0.,
            loads: vec![],
        }
    }

    fn reply(finite: bool, x: f64) -> Vec<u8> {
        let mut w = Writer(vec![]);
        w.u32(MAGIC);
        w.len(COMMIT.len());
        w.0.extend(COMMIT.as_bytes());
        w.u8(1);
        w.u8(u8::from(finite));
        w.u8(0);
        w.u32(3);
        w.u32(0);
        w.f64(0.);
        w.f64(0.);
        w.u32(1);
        w.u32(1);
        w.points(&[[x, 0., 0.]]);
        w.0
    }

    #[test]
    fn a_non_finite_reply_is_a_failure() {
        let problem = Problem {
            tolerance_n: 1.,
            iterations: 1,
            gravity: [0., -9.81, 0.],
            contact: ContactParams::default(),
            bodies: vec![sample_body(Kind::Soft, 1)],
            pairs: vec![],
            pair_friction: vec![],
            attachments: vec![],
            links: vec![],
        };
        assert!(decode(&reply(true, 1.), &problem).is_ok());
        assert!(matches!(decode(&reply(false, 1.), &problem), Err(Error::Failed(_))));
        assert!(matches!(
            decode(&reply(true, f64::NAN), &problem),
            Err(Error::Failed(_))
        ));
    }

    #[test]
    fn contact_exclusions_preserve_self_contact_and_all_other_triangle_pairs() {
        let mut body = sample_body(Kind::Soft, 4);
        body.triangles = vec![[0, 1, 2], [0, 2, 3]];
        body.membrane_moduli = [1., 1.];
        body.thickness_m = 0.001;
        let mut problem = Problem {
            tolerance_n: 1e-6,
            iterations: 20,
            gravity: [0.; 3],
            contact: ContactParams {
                exclusions: vec![[0, 1, 0, 1]],
                ..ContactParams::default()
            },
            bodies: vec![body.clone(), body],
            pairs: vec![[0, 0], [0, 1]],
            pair_friction: vec![0., 0.2],
            attachments: vec![],
            links: vec![],
        };
        assert!(problem.validate().is_ok());
        let required = problem.required_capabilities();
        assert!(required.contact_pair_exclusions);
        assert!(!required.contact_primitive_filter);
        let mut primitive_only = kata_physics::Capabilities::all();
        primitive_only.contact_pair_exclusions = false;
        assert!(!primitive_only.satisfies(&required));
        assert_eq!(primitive_only.missing(&required), ["contact_pair_exclusions"]);
        let contact = crate::contact::Contact::build(&problem);
        assert_eq!(contact.pairs.len(), 4);
        for (&[a, b], &mu) in contact.pairs.iter().zip(&contact.friction) {
            let left = &contact.surfaces[a as usize];
            let right = &contact.surfaces[b as usize];
            if a == b {
                assert_eq!(left.1, problem.bodies[0].triangles);
                assert_eq!(mu.to_bits(), 0_f64.to_bits());
            } else {
                assert_eq!([left.0, right.0], [0, 1]);
                assert_ne!([left.1[0], right.1[0]], [[0, 1, 2], [0, 2, 3]]);
                assert_eq!(mu.to_bits(), 0.2_f64.to_bits());
            }
        }
        problem.contact.exclusions.push([0, 1, 0, 2]);
        assert!(problem.validate().is_err());
    }

    #[test]
    fn wire_validates_and_encodes_primitives() {
        let mut a = sample_body(Kind::Soft, 3);
        a.triangles = vec![[0, 1, 2]];
        a.contact_triangles = vec![[0, 1, 2]];
        a.membrane_moduli = [1., 1.];
        a.surface_density = 0.25;
        a.proximal_n_m = 5.0;
        a.pin_groups.push(PinGroup {
            points: vec![0],
            targets: vec![[0., 0., 0.]],
            stiffness_n_m: 100.,
            tolerance_m: 0.,
        });
        let mut b = sample_body(Kind::Pinned, 3);
        b.triangles = vec![[0, 1, 2]];
        let problem = Problem {
            tolerance_n: 1e-6,
            iterations: 20,
            gravity: [0., -9.81, 0.],
            contact: ContactParams {
                exclusions: vec![],
                min_stiffness: 1e5,
                max_stiffness: 1e18,
                friction_stick_slide_threshold: 0.05,
                triangle_point_enabled: true,
                edge_edge_enabled: false,
            },
            bodies: vec![a, b],
            pairs: vec![[0, 1]],
            pair_friction: vec![0.2],
            attachments: vec![AttachmentGroup {
                body_a: 0,
                body_b: 1,
                kind: AttachmentKind::PointTriangle,
                points_a: vec![1],
                targets_b: vec![0, 1, 2],
                bary_b: vec![0.2, 0.3, 0.5],
                stiffness_n_m: 1e5,
                tolerance_m: 1e-4,
            }],
            links: vec![CrossLink {
                body_a: 0,
                node_a: 2,
                body_b: 1,
                node_b: 0,
                rest_m: 0.05,
                stiffness_n_m: 200.,
                tension_only: true,
            }],
        };
        assert!(problem.validate().is_ok());
        let cfg = Config {
            threads: 1,
            attempts: 5,
            halvings: 5,
            timeout_s: 10.,
            drain_s: 1.,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 1,
            max_bisections: 0,
        };
        let encoded = encode(&problem, &cfg, Path::new("/tmp/cg"), Path::new("/tmp/out"));
        assert_eq!(&encoded[..4], &MAGIC.to_le_bytes());
        assert_eq!(&encoded[4..8], &VERSION.to_le_bytes());

        // Validation catches bad barycentric sum, pinned density, and invalid contact stiffness bounds.
        let mut bad_bary = problem.clone();
        bad_bary.attachments[0].bary_b = vec![0.5, 0.5, 0.5];
        assert!(bad_bary.validate().is_err());

        let mut bad_density = problem.clone();
        bad_density.bodies[1].surface_density = 1.0;
        assert!(bad_density.validate().is_err());

        let mut bad_contact = problem.clone();
        bad_contact.contact.max_stiffness = 1e4;
        assert!(bad_contact.validate().is_err());

        let mut zero_min_k = problem.clone();
        zero_min_k.contact.min_stiffness = 0.0;
        assert!(zero_min_k.validate().is_err());

        let mut zero_thresh = problem.clone();
        zero_thresh.contact.friction_stick_slide_threshold = 0.0;
        assert!(zero_thresh.validate().is_err());

        let mut empty_contact = problem;
        empty_contact.bodies[1].triangles.clear();
        assert!(empty_contact.validate().is_err());
    }
}
