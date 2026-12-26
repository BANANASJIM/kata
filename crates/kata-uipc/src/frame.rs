//! v1: little-endian u32 frame length, u32 JSON length, u32 Adler-32, UTF-8 header, packed arrays.
//! Offsets are bytes from the first payload byte. Counts are scalars, independent of row width.
use kata_physics::{BackendMeta, Body, Config, Error, Problem, Reply};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read, Write};

const VERSION: u32 = 1;
const LIMIT: usize = 512 * 1024 * 1024;

pub struct Request {
    pub header: Vec<u8>,
    pub data: Vec<u8>,
}

// RFC 1950, matching Python zlib without adding a crate. 5552 is the largest
// block whose running sums fit u32 before modular reduction.
fn checksum(header: &[u8], data: &[u8]) -> u32 {
    let (mut a, mut b) = (1_u32, 0_u32);
    for block in header.chunks(5552).chain(data.chunks(5552)) {
        for &byte in block {
            a += u32::from(byte);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

fn length(n: usize) -> Result<u32, Error> {
    if n > LIMIT {
        return Err(Error::Failed(format!("uipc frame exceeds {LIMIT} bytes")));
    }
    Ok(u32::try_from(n).expect("frame limit fits u32"))
}

#[derive(Default)]
struct Payload(Vec<u8>);

impl Payload {
    fn array<const N: usize, const W: usize>(
        &mut self,
        dtype: &str,
        values: impl ExactSizeIterator<Item = [[u8; N]; W]>,
    ) -> Result<Value, Error> {
        let offset = self.0.len();
        let count = values.len().saturating_mul(W);
        let end = offset.saturating_add(count.saturating_mul(N));
        length(end)?;
        self.0.reserve(end - offset);
        for bytes in values {
            self.0.extend_from_slice(bytes.as_flattened());
        }
        Ok(json!({"offset": offset, "count": count, "dtype": dtype}))
    }

    fn floats(&mut self, v: &[f64]) -> Result<Value, Error> {
        self.array("<f8", v.iter().copied().map(|x| [x.to_le_bytes()]))
    }

    fn indices(&mut self, v: &[u32]) -> Result<Value, Error> {
        self.array("<u4", v.iter().copied().map(|x| [x.to_le_bytes()]))
    }

    fn body(&mut self, b: &Body) -> Result<Value, Error> {
        let mut pins = Vec::with_capacity(b.pin_groups.len());
        for g in &b.pin_groups {
            pins.push(json!({
                "points": self.indices(&g.points)?,
                "targets": self.floats(g.targets.as_flattened())?,
                "stiffness_n_m": g.stiffness_n_m, "tolerance_m": g.tolerance_m,
            }));
        }
        // Active shape matrices, panel metrics and explicit hinges are rejected before transport.
        Ok(json!({
            "kind": b.kind, "pin_groups": pins,
            "rest": self.floats(b.rest.as_flattened())?,
            "start": self.floats(b.start.as_flattened())?,
            "target": self.floats(b.target.as_flattened())?,
            "triangles": self.indices(b.triangles.as_flattened())?,
            "contact_triangles": self.indices(b.contact_triangles.as_flattened())?,
            "tets": self.indices(b.tets.as_flattened())?,
            "volume": self.floats(&b.volume)?,
            "cell_moduli": self.floats(b.cell_moduli.as_flattened())?,
            "bending_scale": self.floats(&b.bending_scale)?,
            "segments": self.array("<u4", b.segments.iter().map(|s| [s.a, s.b].map(u32::to_le_bytes)))?,
            "segment_params": self.array("<f8", b.segments.iter().map(|s| [s.stiffness_n_m, s.rest_m].map(f64::to_le_bytes)))?,
            "load_nodes": self.array("<u4", b.loads.iter().map(|(i, _)| [i.to_le_bytes()]))?,
            "forces": self.array("<f8", b.loads.iter().map(|(_, f)| f.map(f64::to_le_bytes)))?,
            "surface_points": b.surface_points, "thickness_m": b.thickness_m,
            "volume_density": b.volume_density, "surface_density": b.surface_density,
            "solid_moduli": b.solid_moduli, "membrane_moduli": b.membrane_moduli,
            "bending_nm": b.bending_nm, "guide_n_m": b.guide_n_m, "proximal_n_m": b.proximal_n_m,
        }))
    }
}

impl Request {
    pub fn encode(p: &Problem, config: &Config) -> Result<Self, Error> {
        let mut data = Payload::default();
        let bodies = p.bodies.iter().map(|b| data.body(b)).collect::<Result<Vec<_>, _>>()?;
        let mut attachments = Vec::with_capacity(p.attachments.len());
        for a in &p.attachments {
            attachments.push(json!({
                "body_a": a.body_a, "body_b": a.body_b, "kind": a.kind,
                "points_a": data.indices(&a.points_a)?,
                "targets_b": data.indices(&a.targets_b)?,
                "bary_b": data.floats(&a.bary_b)?,
                "stiffness_n_m": a.stiffness_n_m, "tolerance_m": a.tolerance_m,
            }));
        }
        let header = json!({
            "version": VERSION, "config": config,
            "problem": {
                "tolerance_n": p.tolerance_n, "iterations": p.iterations, "gravity": p.gravity,
                "contact": p.contact, "bodies": bodies, "attachments": attachments,
                "links": data.array("<u4", p.links.iter().map(|l| [l.body_a, l.node_a, l.body_b, l.node_b].map(u32::to_le_bytes)))?,
                "link_params": data.array("<f8", p.links.iter().map(|l| [l.stiffness_n_m, l.rest_m].map(f64::to_le_bytes)))?,
                "pairs": data.indices(p.pairs.as_flattened())?,
                "pair_friction": data.floats(&p.pair_friction)?,
            }
        });
        let mut prefix = vec![0; 12];
        serde_json::to_writer(&mut prefix, &header).map_err(|e| Error::Failed(e.to_string()))?;
        let total = length(prefix.len() - 4 + data.0.len())?;
        let size = length(prefix.len() - 12)?;
        let check = checksum(&prefix[12..], &data.0);
        prefix[..4].copy_from_slice(&total.to_le_bytes());
        prefix[4..8].copy_from_slice(&size.to_le_bytes());
        prefix[8..12].copy_from_slice(&check.to_le_bytes());
        Ok(Self {
            header: prefix,
            data: data.0,
        })
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(&self.header)?;
        out.write_all(&self.data)?;
        out.flush()
    }
}

pub fn read(mut input: impl Read) -> io::Result<Vec<u8>> {
    let mut len = [0; 4];
    input.read_exact(&mut len)?;
    let size = u32::from_le_bytes(len) as usize;
    if !(9..=LIMIT).contains(&size) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid uipc frame length {size}"),
        ));
    }
    let mut bytes = vec![0; size];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Array {
    offset: usize,
    count: usize,
    dtype: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultData {
    converged: bool,
    newton_steps: u32,
    retries: u32,
    bisections: u32,
    target_fraction: f64,
    residual_n: f64,
    seconds: f64,
    positions: Vec<Array>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    version: u32,
    reply: Option<ResultData>,
    error: Option<String>,
}

pub fn decode(bytes: &[u8], problem: &Problem, meta: BackendMeta) -> Result<Reply, Error> {
    let invalid = || Error::Failed("invalid uipc response framing".into());
    let (size, rest) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
    let (check, rest) = rest.split_first_chunk::<4>().ok_or_else(invalid)?;
    let (header, data) = rest
        .split_at_checked(u32::from_le_bytes(*size) as usize)
        .ok_or_else(invalid)?;
    if u32::from_le_bytes(*check) != checksum(header, data) {
        return Err(Error::Failed("corrupt uipc reply checksum".into()));
    }
    let response: Response =
        serde_json::from_slice(header).map_err(|e| Error::Failed(format!("invalid uipc response header: {e}")))?;
    if response.version != VERSION {
        return Err(Error::Failed(format!("unsupported uipc version {}", response.version)));
    }
    let payload = match (response.reply, response.error) {
        (Some(reply), None) => reply,
        (None, Some(message)) if data.is_empty() => return Err(Error::Failed(format!("uipc solve failed: {message}"))),
        _ => return Err(invalid()),
    };
    if payload.positions.len() != problem.bodies.len()
        || !(0.0 < payload.target_fraction && payload.target_fraction <= 1.0)
        || (payload.converged && payload.target_fraction < 1.0)
        || payload.residual_n < 0.0
        || payload.seconds < 0.0
    {
        return Err(invalid());
    }
    let mut offset = 0;
    let mut positions = Vec::with_capacity(problem.bodies.len());
    for (array, body) in payload.positions.iter().zip(&problem.bodies) {
        if array.dtype != "<f8" || array.offset != offset || array.count != body.rest.len() * 3 {
            return Err(invalid());
        }
        let end = offset + size_of_val(body.rest.as_slice());
        let raw = data.get(offset..end).ok_or_else(invalid)?;
        let mut points = vec![[0.; 3]; body.rest.len()];
        for (x, chunk) in points.as_flattened_mut().iter_mut().zip(raw.as_chunks::<8>().0) {
            *x = f64::from_le_bytes(*chunk);
            if !x.is_finite() {
                return Err(Error::Failed("non-finite uipc position".into()));
            }
        }
        positions.push(points);
        offset = end;
    }
    if offset != data.len() {
        return Err(invalid());
    }
    Ok(Reply {
        backend: meta,
        converged: payload.converged,
        newton_steps: payload.newton_steps,
        retries: payload.retries,
        bisections: payload.bisections,
        target_fraction: payload.target_fraction,
        residual_n: payload.residual_n,
        seconds: payload.seconds,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Uipc,
        tests::{sample_config, sample_tet_problem},
    };
    use kata_physics::Solver;

    fn response(header: &Value, data: &[u8]) -> Vec<u8> {
        let bytes = serde_json::to_vec(header).expect("header");
        let mut result = length(bytes.len()).expect("fits").to_le_bytes().to_vec();
        result.extend(checksum(&bytes, data).to_le_bytes());
        result.extend(bytes);
        result.extend(data);
        result
    }

    #[test]
    fn lengths_bound_reads_before_allocation_and_reject_short_frames() {
        assert!(length(LIMIT).is_ok());
        assert!(length(LIMIT + 1).is_err());
        for n in [0u32, 4, u32::MAX] {
            assert_eq!(
                read(&n.to_le_bytes()[..]).expect_err("invalid size").kind(),
                io::ErrorKind::InvalidData
            );
        }
        let mut wire = vec![];
        Request::encode(&sample_tet_problem(), &sample_config())
            .expect("encode")
            .write(&mut wire)
            .expect("write");
        for cut in [0, 1, 3, 4, 7, 8, wire.len() - 1] {
            assert_eq!(
                read(&wire[..cut]).expect_err("truncated").kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
        let mut input = wire.as_slice();
        let bytes = read(&mut input).expect("read");
        assert_eq!(input, [] as [u8; 0]);
        let (size, bytes) = bytes.split_first_chunk::<4>().expect("header length");
        let (json, data) = bytes[4..].split_at(u32::from_le_bytes(*size) as usize);
        let header: Value = serde_json::from_slice(json).expect("header");
        assert_eq!(header["version"], VERSION);
        let b = &header["problem"]["bodies"][0];
        assert_eq!(b["contact_triangles"]["count"], 0);
        assert_eq!(b["rest"]["count"], 12);
        assert_eq!(b["tets"]["dtype"], "<u4");
        let offset = b["tets"]["offset"].as_u64().expect("offset");
        let offset = usize::try_from(offset).expect("fits");
        assert_eq!(
            &data[offset..offset + 16],
            [0, 1, 2, 3].map(u32::to_le_bytes).as_flattened()
        );
    }

    #[test]
    fn invalid_descriptors_nonfinite_positions_and_trailing_bytes_are_rejected() {
        let problem = sample_tet_problem();
        let parse = |h: &Value, data: &[u8]| decode(&response(h, data), &problem, Uipc.meta());
        let good = json!({"version":VERSION, "reply":{
            "converged":false,"newton_steps":3,"retries":0,"residual_n":0.1,"seconds":0.5,
            "bisections":2, "target_fraction":0.25, "positions":[{"offset":0,"count":12,"dtype":"<f8"}]
        }});
        let mut data = [0u8; 96];
        let mut corrupt = response(&good, &data);
        *corrupt.last_mut().expect("payload") ^= 1;
        assert!(decode(&corrupt, &problem, Uipc.meta()).is_err());
        let reply = parse(&good, &data).expect("partial progress");
        assert_eq!(reply.bisections, 2);
        assert_eq!(reply.target_fraction.to_bits(), 0.25_f64.to_bits());
        for (key, value) in [("offset", json!(1)), ("count", json!(11)), ("dtype", json!(">f8"))] {
            let mut bad = good.clone();
            bad["reply"]["positions"][0][key] = value;
            assert!(parse(&bad, &data).is_err());
        }
        let mut bad = good.clone();
        bad["version"] = json!(VERSION + 1);
        assert!(parse(&bad, &data).is_err());
        assert!(parse(&good, &data[..95]).is_err());
        assert!(parse(&good, &[0; 97]).is_err());
        data[..8].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(parse(&good, &data).is_err());
        for raw in [&[][..], &[1, 0, 0, 0, b'{'], &[255; 8]] {
            assert!(decode(raw, &problem, Uipc.meta()).is_err());
        }
        assert!(
            matches!(parse(&json!({"version":VERSION,"error":"oops"}),&[]),Err(Error::Failed(m)) if m.contains("oops"))
        );
    }
}
