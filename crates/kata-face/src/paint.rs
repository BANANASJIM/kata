//! Bake rest-space ink to planar UVs. The original vertices, skin and morphs carry the result.
use std::io::Cursor;

use glam::{Vec2, Vec3};
use image::{ImageFormat, Pixel, Rgba, RgbaImage};
use kata_kernel::spec::mark_points;
use kata_model::{Column, Image, Mesh, bounds};
use serde::{Deserialize, Serialize};

use crate::Error;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Paint {
    size: [u32; 2],
    base: [u8; 4],
    #[serde(default)]
    strokes: Vec<Stroke>,
    #[serde(default)]
    irises: Vec<Iris>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stroke {
    name: String,
    curves: Vec<String>,
    points: Vec<[f32; 3]>,
    color: [u8; 4],
    #[serde(default)]
    feather: f32,
    #[serde(default)]
    chord: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Iris {
    regions: Vec<String>,
    radius: [f32; 2],
    #[serde(default)]
    offset: [f32; 2],
    rim: [u8; 3],
    rim_width: f32,
    color: [u8; 3],
    glow: [u8; 3],
    pupil: [f32; 2],
    power: f32,
    rays: u16,
    #[serde(default)]
    glints: Vec<Glint>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Glint {
    at: [f32; 2],
    radius: [f32; 2],
    color: [u8; 4],
}

fn rgb(c: [u8; 3]) -> Vec3 {
    Vec3::from(c.map(f32::from))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn byte(v: f32) -> u8 {
    v.round() as u8
}

fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (2_f32.mul_add(-t, 3.))
}

fn blend(pixel: &mut Rgba<u8>, [r, g, b, a]: [u8; 4], weight: f32) {
    pixel.blend(&Rgba([r, g, b, byte(f32::from(a) * weight)]));
}

impl Iris {
    // Superellipse pupil, radial fibers and a lit lower arc. All lengths relative to iris radii.
    fn shade(&self, p: Vec2) -> Rgba<u8> {
        let radius = p.length();
        let rim = rgb(self.rim);
        let glow = rgb(self.glow);
        let iris = rgb(self.color);
        let mut color = rim.lerp(iris, smooth(0.5 - p.y));
        let ring = (1. - self.rim_width - radius) / self.rim_width;
        let light = smooth(-p.y) * (p.x.mul_add(-p.x, 1.));
        let angle = p.y.atan2(p.x);
        let phase = angle * f32::from(self.rays);
        let ray = if self.rays == 0 {
            0.
        } else {
            (phase + (phase * 0.5).sin()).cos() * smooth(-p.y + self.rim_width)
        };
        color = color.lerp(glow, ((1. - light) * ray).mul_add(self.rim_width, light));
        color = color.lerp(glow, smooth(1. - ring.abs()) * smooth(-p.y * 2.));
        color = color.lerp(rim, smooth(1. - (1. - radius) / self.rim_width));
        let q = (p / Vec2::from(self.pupil)).abs().powf(self.power);
        let edge = (q.x + q.y).powf(self.power.recip()) - 1.;
        color = color.lerp(glow, smooth(1. - (edge / self.rim_width).abs()) * 0.5);
        color = color.lerp(rim * 0.5, smooth(-edge / self.rim_width));
        let mut pixel = Rgba(color.extend(255.).to_array().map(byte));
        for glint in &self.glints {
            let d = ((p - Vec2::from(glint.at)) / Vec2::from(glint.radius)).length();
            blend(
                &mut pixel,
                glint.color,
                smooth((1. - d) / self.rim_width).max(smooth(2. - d) * self.rim_width),
            );
        }
        pixel
    }
}

// A chain may contain repeated marks, uneven spacing, and sections that double back at a seam.
fn trace(mesh: &Mesh, curve: &str, stroke: &Stroke) -> Result<Vec<Vec3>, Error> {
    let mut rail = mark_points(mesh, &mesh.positions, curve)?;
    let points = &stroke.points;
    if stroke.chord && rail.len() > 2 {
        rail = vec![rail[0], rail[rail.len() - 1]];
    }
    let origin = rail[0].x;
    let span = rail.last().expect("nonempty rail").x - origin;
    if rail.len() > 1 && span == 0. {
        return Err(Error(format!("{curve}: need distinct X endpoints or a single mark")));
    }
    let scale = if rail.len() == 1 { 1. } else { span };
    rail.sort_by(|a, b| a.x.total_cmp(&b.x));
    rail.dedup_by(|a, b| a.x.total_cmp(&b.x).is_eq());
    let locate = |[t, y, r]: [f32; 3]| {
        let x = t.mul_add(scale, origin);
        let index = rail.partition_point(|p| p.x < x);
        let a = rail[index.saturating_sub(1)];
        let b = rail[index.min(rail.len() - 1)];
        let height = if index == 0 || index == rail.len() {
            a.y
        } else {
            a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x)
        };
        Vec3::new(x, y + height, r)
    };
    let mut path = Vec::new();
    for pair in points.windows(2) {
        let [a, b] = [Vec3::from(pair[0]), Vec3::from(pair[1])];
        path.push(locate(pair[0]));
        let mut cuts = rail
            .iter()
            .map(|p| ((p.x - origin) / scale - a.x) / (b.x - a.x))
            .filter(|&t| t > 0. && t < 1.)
            .collect::<Vec<_>>();
        cuts.sort_by(f32::total_cmp);
        path.extend(cuts.into_iter().map(|t| locate(a.lerp(b, t).to_array())));
    }
    path.push(locate(*points.last().expect("stroke has points")));
    if path.len() == 1 {
        path.push(path[0]);
    }
    Ok(path)
}

struct Canvas {
    image: RgbaImage,
    origin: Vec2,
    pitch: Vec2,
}

impl Canvas {
    // Only visit texels inside each mark's bounding box.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn fill(&mut self, low: Vec2, high: Vec2, paint: impl Fn(Vec2, &mut Rgba<u8>)) {
        let a = ((low - self.origin) / self.pitch).floor();
        let b = ((high - self.origin) / self.pitch).ceil();
        let (w, h) = self.image.dimensions();
        for y in b.y as u32..=(a.y as u32).min(h - 1) {
            for x in a.x as u32..=(b.x as u32).min(w - 1) {
                let at = self.origin + Vec2::new(x as f32, y as f32) * self.pitch;
                paint(at, self.image.get_pixel_mut(x, y));
            }
        }
    }

    fn stroke(&mut self, mesh: &Mesh, stroke: &Stroke) -> Result<(), Error> {
        if stroke.points.is_empty() || stroke.curves.is_empty() {
            return Err(Error(format!("{}: give curves and at least one point", stroke.name)));
        }
        let aa = self.pitch.abs().max_element();
        for curve in &stroke.curves {
            let path = trace(mesh, curve, stroke)?;
            let [lo, hi] = bounds(path.iter().map(Vec3::to_array)).map(|p| Vec3::from(p).truncate());
            let pad = Vec2::splat(path.iter().map(|p| p.z).fold(0., f32::max) + aa);
            self.fill(lo - pad, hi + pad, |p, pixel| {
                let mut alpha = 0_f32;
                for segment in path.windows(2) {
                    let a = segment[0];
                    let d = segment[1] - a;
                    let v = p - a.truncate();
                    let ab = d.truncate();
                    let t = if ab == Vec2::ZERO {
                        0.
                    } else {
                        (v.dot(ab) / ab.length_squared()).clamp(0., 1.)
                    };
                    let radius = d.z.mul_add(t, a.z);
                    let blur = (radius * stroke.feather).max(aa);
                    alpha = alpha.max(smooth(aa.mul_add(0.5, radius - (v - ab * t).length()) / blur));
                }
                blend(pixel, stroke.color, alpha);
            });
        }
        Ok(())
    }

    fn iris(&mut self, mesh: &Mesh, iris: &Iris) -> Result<(), Error> {
        if iris.regions.is_empty()
            || iris.rim_width <= 0.
            || iris.power <= 0.
            || iris
                .radius
                .into_iter()
                .chain(iris.pupil)
                .chain(iris.glints.iter().flat_map(|g| g.radius))
                .any(|v| v <= 0.)
        {
            return Err(Error(
                "give iris regions and positive radii, rim_width and power".into(),
            ));
        }
        for name in &iris.regions {
            let faces = mesh
                .regions
                .get(name)
                .ok_or_else(|| Error(format!("no iris region {name}")))?;
            let [lo, hi] = bounds(
                mesh.face_vertices(faces)
                    .into_iter()
                    .map(|i| mesh.positions[i as usize]),
            )
            .map(|p| Vec3::from(p).truncate());
            let center = (lo + hi) * 0.5 + Vec2::from(iris.offset);
            let radius = (hi - lo) * 0.5 * Vec2::from(iris.radius);
            if radius.min_element() <= 0. {
                return Err(Error(format!("{name}: need a region with XY area")));
            }
            self.fill(center - radius, center + radius, |p, pixel| {
                let q = (p - center) / radius;
                if q.length_squared() <= 1. {
                    *pixel = iris.shade(q);
                }
            });
        }
        Ok(())
    }
}

#[allow(clippy::cast_precision_loss)]
pub fn bake(mesh: &Mesh, paint: &Paint) -> Result<(Column<[f32; 2]>, Image), Error> {
    let [w, h] = paint.size;
    let [lo, hi] = bounds(mesh.positions.iter().copied()).map(|p| Vec3::from(p).truncate());
    if w < 2 || h < 2 || (hi - lo).min_element() <= 0. {
        return Err(Error(
            "need a part with XY area and at least two texels per axis".into(),
        ));
    }
    let size = Vec2::new(w as f32, h as f32);
    let count = (w as usize).saturating_mul(h as usize);
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|e| Error(format!("cannot allocate {w} × {h} paint: {e}")))?;
    pixels.resize(count, paint.base);
    let mut canvas = Canvas {
        image: RgbaImage::from_raw(w, h, pixels.into_flattened()).expect("one RGBA per texel"),
        origin: Vec2::new(lo.x, hi.y),
        pitch: (hi - lo) * Vec2::new(1., -1.) / (size - 1.),
    };
    for iris in &paint.irises {
        canvas.iris(mesh, iris)?;
    }
    for stroke in &paint.strokes {
        canvas.stroke(mesh, stroke)?;
    }
    let uvs = mesh
        .positions
        .iter()
        .map(|&p| {
            let at = (Vec3::from(p).truncate() - canvas.origin) / canvas.pitch;
            ((at + 0.5) / size).to_array()
        })
        .collect();
    let mut png = Cursor::new(Vec::new());
    canvas
        .image
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|e| Error(e.to_string()))?;
    Ok((
        uvs,
        Image {
            mime_type: "image/png".into(),
            data: png.into_inner().into(),
        },
    ))
}
