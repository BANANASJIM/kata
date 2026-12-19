use crate::{Output, ReviewSettings, Tile, review::ramp};
use glam::Vec3;
use kata_model::MM_PER_M;

fn tile(image: &Output, settings: &ReviewSettings, color: impl Fn(usize) -> Option<[u8; 3]>) -> Tile {
    let colors: Vec<_> = image
        .id
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let [r, g, b] = if id[0] < 0 { None } else { color(i) }.unwrap_or(settings.panel);
            [r, g, b, u8::MAX]
        })
        .collect();
    Tile::new(image.size, &colors)
}

pub fn heat(image: &Output, settings: &ReviewSettings, scale: f32, distance: impl Fn([f32; 3]) -> f32) -> Tile {
    tile(image, settings, |i| {
        Some(ramp(&settings.ramp, distance(image.pixel_point(i)) / scale))
    })
}

#[must_use]
pub fn zebra(image: &Output, settings: &ReviewSettings) -> Tile {
    let [_, up, incoming] = image.camera.basis();
    tile(image, settings, |i| {
        let n = Vec3::from(image.normal[i]);
        let wave = (incoming.reflect(n).dot(up) * settings.zebra_cycles * std::f32::consts::TAU).cos();
        Some(if wave > 0. {
            settings.overlay.both
        } else {
            settings.panel
        })
    })
}

/// Screen-space normal divergence in inverse millimeters. Reject stencils across depth jumps.
#[must_use]
pub fn curvature(image: &Output, settings: &ReviewSettings) -> Tile {
    let [w, h] = image.size;
    let [right, up, _] = image.camera.basis();
    tile(image, settings, |i| {
        let [x, y] = image.pixel(i);
        if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
            return None;
        }
        let normal = |j: usize| {
            let jump = (image.depth[i] - image.depth[j]).abs() * MM_PER_M;
            (image.id[j][0] == image.id[i][0] && jump < settings.max_jump_mm).then(|| Vec3::from(image.normal[j]))
        };
        let dx = normal(i + 1)? - normal(i - 1)?;
        let dy = normal(i - w as usize)? - normal(i + w as usize)?;
        let span = 2. * image.scale(image.depth[i]) * MM_PER_M;
        Some(ramp(
            &settings.ramp,
            (dx.dot(right) + dy.dot(up)) / span / settings.curvature_per_mm,
        ))
    })
}
