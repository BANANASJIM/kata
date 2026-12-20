//! The byte layout read by `cpp/protocol.cpp`: little-endian, counts as u32.
use crate::{COMMIT, Config, Error, Kind, Reply, Request};
use std::path::Path;

const MAGIC: u32 = 0x4B53_544B;
const VERSION: u32 = 5;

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
}

pub fn encode(request: &Request, config: &Config, codegen: &Path, output: &Path) -> Vec<u8> {
    let mut w = Writer(vec![]);
    w.u32(MAGIC);
    w.u32(VERSION);
    w.f64(request.tolerance_n);
    w.u32(request.iterations);
    w.u32(config.threads);
    w.u32(config.attempts);
    w.u32(config.halvings);
    w.f64(config.pin_stiffness_n_m);
    w.f64(config.pin_tolerance_m);
    w.f64(config.step_reach_m);
    w.text(codegen);
    w.text(output);
    w.len(request.bodies.len());
    for b in &request.bodies {
        w.u8(match b.kind {
            Kind::Pinned => 0,
            Kind::Solid => 1,
            Kind::Membrane => 2,
        });
        w.len(b.rest.len());
        w.points(&b.rest);
        w.points(&b.start);
        w.points(&b.target);
        w.indices(&b.triangles);
        w.u32(b.surface_points);
        w.f64(b.thickness_m);
        w.f64(b.moduli[0]);
        w.f64(b.moduli[1]);
        w.f64(b.surface_moduli[0]);
        w.f64(b.surface_moduli[1]);
        w.f64(b.bending_nm);
        w.indices(&b.tets);
        for v in b.shape.iter().flatten().chain(&b.volume) {
            w.f64(*v);
        }
        w.len(b.cell_moduli.len());
        for &[mu, kappa] in &b.cell_moduli {
            w.f64(mu);
            w.f64(kappa);
        }
        w.len(b.fixed.len());
        for i in &b.fixed {
            w.u32(*i);
        }
        w.f64(b.guide_n_m);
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
    w.indices(&request.pairs);
    w.len(request.seams.len());
    for s in &request.seams {
        w.u32(s.body_a);
        w.u32(s.body_b);
        w.indices(&s.pairs);
        w.f64(s.stiffness);
        w.f64(s.tolerance);
    }
    w.len(request.pair_friction.len());
    for &mu in &request.pair_friction {
        w.f64(mu);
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

pub fn decode(bytes: &[u8], request: &Request) -> Result<Reply, Error> {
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
    let newton_steps = r.u32()?;
    let retries = r.u32()?;
    let residual_n = r.f64()?;
    let seconds = r.f64()?;
    let mut positions = vec![];
    for body in 0..r.u32()? as usize {
        let n = r.u32()? as usize;
        if request.bodies.get(body).is_none_or(|b| b.rest.len() != n) {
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
    if positions.len() != request.bodies.len() {
        return Err(Error::Failed("Stark's reply does not match the request".into()));
    }
    if !residual_n.is_finite() || (converged && residual_n > request.tolerance_n) {
        return Err(Error::Failed(format!(
            "Stark's reply is inconsistent: residual {residual_n} N with converged {converged} against tolerance {} N",
            request.tolerance_n
        )));
    }
    Ok(Reply {
        converged,
        newton_steps,
        retries,
        residual_n,
        seconds,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Kind};

    fn reply(finite: bool, x: f64) -> Vec<u8> {
        let mut w = Writer(vec![]);
        w.u32(MAGIC);
        w.len(COMMIT.len());
        w.0.extend(COMMIT.as_bytes());
        w.u8(1);
        w.u8(u8::from(finite));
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
        let body = Body {
            kind: Kind::Membrane,
            tri_rest: vec![],
            segments: vec![],
            hinges: vec![],
            rest: vec![[0.; 3]],
            start: vec![[0.; 3]],
            target: vec![[0.; 3]],
            triangles: vec![],
            surface_points: 1,
            thickness_m: 0.,
            moduli: [1., 1.],
            surface_moduli: [0., 0.],
            bending_nm: 0.,
            tets: vec![],
            shape: vec![],
            volume: vec![],
            cell_moduli: vec![],
            fixed: vec![],
            guide_n_m: 0.,
            loads: vec![],
        };
        let request = Request {
            tolerance_n: 1.,
            iterations: 1,
            bodies: vec![body],
            pairs: vec![],
            pair_friction: vec![],
            seams: vec![],
        };
        assert!(decode(&reply(true, 1.), &request).is_ok());
        assert!(matches!(decode(&reply(false, 1.), &request), Err(Error::Failed(_))));
        assert!(matches!(
            decode(&reply(true, f64::NAN), &request),
            Err(Error::Failed(_))
        ));
    }
}
