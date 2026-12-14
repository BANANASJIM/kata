//! A rest shading field: a broad face proxy blended with the real normals at the nose and eye sockets.
#![allow(clippy::suboptimal_flops, clippy::many_single_char_names)]

use glam::DVec3;
use kata_model::{Attribute, Mesh, OpSpec, PartTree, SHADING_NORMAL, SemanticPath, Step, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::recipe::{self, edit::checkpoint};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Edit, Error, Out, Receipt, bundled, input, part, typed, with_part};

const DEFAULTS: &str = include_str!("../../../../../assets/shading/normals.json");
const EPS: f64 = 1e-7;

pub(super) const SPEC: OpSpec = op(
    "shading_normals",
    "Write _KATA_SHADING_NORMAL on a part: a broad face proxy blended with the real normals, more at the nose \
     and eye sockets, which the toon renderer reads instead of the surface normals. Geometry and picking \
     normals stay untouched. The frame (midline, chin, bridge depth, chin-to-eye height) comes from the eye \
     corner and nose.tip landmarks of face, so edits to face replay this step.",
    &[
        CHARACTER,
        PATH,
        param("face", "part with eye.L/R.inner/outer and nose.tip landmarks that sets the frame")
            .of(Ty::Str)
            .or("'head.face'")
            .keyword(),
        param(
            "settings",
            "Override default_shading()['normals']: roundness, detail, nose, orbit weights and the field shape constants.",
        )
        .of(Ty::Object("ShadingNormals"))
        .optional()
        .keyword(),
    ],
    &["<path>/attributes.*", "<path>/recipe"],
)
.returns(kata_model::EDIT_TY)
.errors(&["unknown_part", "invalid_input", "bundled_data"]);

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Jaw {
    start: f64,
    span: f64,
    wrap: f64,
    chin_z: f64,
    chin_span: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Broad {
    slope: f64,
    pivot: f64,
    front: f64,
    floor: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Nasal {
    x: f64,
    y: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Socket {
    x: f64,
    y: f64,
    wx: f64,
    wy: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Fade {
    from: f64,
    span: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    roundness: f64,
    detail: f64,
    nose: f64,
    orbit: f64,
    jaw: Jaw,
    broad: Broad,
    nasal: Nasal,
    socket: Socket,
    fade: Fade,
}

pub(super) fn defaults() -> Result<Value, Error> {
    bundled("shading normals", DEFAULTS)
}

fn ramp(t: f64) -> f64 {
    let u = t.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

/// Midline X, chin Y, bridge Z at eye height, and the chin-to-eye height E, in metres.
struct Frame {
    origin: DVec3,
    e: f64,
}

fn point(face: &Mesh, name: &str) -> Result<DVec3, Error> {
    let anchor = face
        .landmarks
        .get(name)
        .ok_or_else(|| input(format!("add the {name} landmark to the face first")))?;
    Ok(face.indices[anchor.face as usize]
        .iter()
        .zip(anchor.barycentric)
        .map(|(&v, w)| DVec3::from(face.positions[v as usize].map(f64::from)) * f64::from(w))
        .sum())
}

fn vertex(face: &Mesh, name: &str) -> Result<u32, Error> {
    let anchor = face
        .landmarks
        .get(name)
        .ok_or_else(|| input(format!("add the {name} landmark to the face first")))?;
    let i = anchor
        .barycentric
        .iter()
        .position(|&w| w >= 1.)
        .ok_or_else(|| input(format!("{name} must be a vertex landmark")))?;
    Ok(face.indices[anchor.face as usize][i])
}

/// Front depth on a vertical cut at x; triangles parallel to the ray are skipped.
fn meridian(face: &Mesh, x: f64, height: f64) -> f64 {
    let at = |v: u32| DVec3::from(face.positions[v as usize].map(f64::from));
    face.indices
        .iter()
        .filter_map(|tri| {
            let [a, b, c] = tri.map(at);
            if a.x.min(b.x).min(c.x) > x || a.x.max(b.x).max(c.x) < x {
                return None;
            }
            let (e, f) = (b - a, c - a);
            let det = e.x * f.y - e.y * f.x;
            let (dx, dy) = (x - a.x, height - a.y);
            let (u, w) = ((dx * f.y - dy * f.x) / det, (dy * e.x - dx * e.y) / det);
            (u >= -EPS && w >= -EPS && u + w <= 1. + EPS).then_some(a.z + u * e.z + w * f.z)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

fn frame(face: &Mesh) -> Result<Frame, Error> {
    let loops = kata_lib::mesh::boundary_loops(&face.positions, &face.indices);
    let at = |v: u32| DVec3::from(face.positions[v as usize].map(f64::from));
    let mut centers = Vec::new();
    for side in ["L", "R"] {
        let (inner, outer) = (
            vertex(face, &format!("eye.{side}.inner"))?,
            vertex(face, &format!("eye.{side}.outer"))?,
        );
        let mut rings = loops.iter().filter(|l| l.contains(&inner) && l.contains(&outer));
        let ring = rings
            .next()
            .filter(|_| rings.next().is_none() && inner != outer)
            .ok_or_else(|| {
                input(format!(
                    "expected the two eye.{side} corners on a single open boundary of the face"
                ))
            })?;
        let (low, high) = ring.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &v| {
            (l.min(at(v)), h.max(at(v)))
        });
        centers.push((low + high) / 2.);
    }
    let center = (centers[0] + centers[1]) / 2.;
    let chin = face
        .positions
        .iter()
        .map(|p| f64::from(p[1]))
        .fold(f64::INFINITY, f64::min);
    let e = center.y - chin;
    if !(e.is_finite() && e > 0.) {
        return Err(input("the eyes must lie above the lowest point of the face"));
    }
    Ok(Frame {
        origin: DVec3::new(center.x, chin, meridian(face, center.x, center.y)),
        e,
    })
}

fn normals(mesh: &Mesh, frame: &Frame, tip: f64, s: &Settings) -> Vec<[f32; 3]> {
    let real = kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices);
    let (jaw, broad) = (&s.jaw, &s.broad);
    mesh.positions
        .iter()
        .zip(real.iter())
        .map(|(p, n)| {
            let local = (DVec3::from(p.map(f64::from)) - frame.origin) / frame.e;
            let (x, y, z) = (local.x, local.y, local.z);
            let wrap = ramp((jaw.start - y) / jaw.span);
            let nx = x * (1. + jaw.wrap * wrap);
            let ny = broad.slope * (y - broad.pivot) - wrap * ramp((-z + jaw.chin_z) / jaw.chin_span);
            let nz = (broad.front + z).max(broad.floor);
            let flat = DVec3::new(nx * s.roundness, ny, nz).normalize();
            let nasal = (-((x / s.nasal.x).powi(2) + ((y - tip) / s.nasal.y).powi(2))).exp();
            let socket =
                (-(((x.abs() - s.socket.x) / s.socket.wx).powi(2) + ((y - s.socket.y) / s.socket.wy).powi(2))).exp();
            let weight = s.detail + (s.nose - s.detail) * nasal + (s.orbit - s.detail) * socket;
            let weight = 1. - ramp((z - s.fade.from) / s.fade.span) * (1. - weight);
            let result = flat + weight * (DVec3::from(n.map(f64::from)) - flat);
            (result / result.length().max(1e-12)).as_vec3().to_array()
        })
        .collect()
}

pub fn shading_normals(
    tree: &PartTree,
    path: &str,
    face: &str,
    overrides: Option<Map<String, Value>>,
) -> Result<Edit, Error> {
    let mut merged = defaults()?;
    let given = overrides.map(Value::Object);
    if let Some(given) = &given {
        recipe::replay::merge(&mut merged, given);
    }
    let settings: Settings = typed("settings", &merged)?;
    let source = part(tree, face)?;
    let frame = frame(source)?;
    let tip = (point(source, "nose.tip")?.y - frame.origin.y) / frame.e;
    let old = part(tree, path)?;
    let mut mesh = old.clone();
    mesh.attributes.insert(
        SHADING_NORMAL.into(),
        Attribute::floats(3, normals(old, &frame, tip, &settings).as_flattened()),
    );
    checkpoint(&mut mesh.recipe, old);
    recipe::append(&mut mesh, SPEC.name, json!({"path":path,"face":face,"settings":given}));
    let after = with_part(tree, path, mesh)?;
    Ok(Receipt::new(SPEC.name, tree, &after).into_edit(after))
}

pub(super) fn run(args: &Args<'_>) -> Result<Out, Error> {
    shading_normals(
        args.character("character")?,
        args.str("path")?,
        args.str("face")?,
        args.json_opt("settings")?,
    )
    .map(Out::edit)
}

pub(super) fn reads(step: &Step) -> Vec<SemanticPath> {
    recipe::replay::named(step, "/face")
}
