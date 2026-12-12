use crate::shade::unit;
use crate::{Channel, Error, Render};

impl Render {
    pub fn png(&self, channel: Channel) -> Result<Vec<u8>, Error> {
        let (kind, depth, bytes) = match channel {
            Channel::Color => (
                png::ColorType::Rgba,
                png::BitDepth::Eight,
                self.color.as_flattened().to_vec(),
            ),
            Channel::Normal => (png::ColorType::Rgba, png::BitDepth::Eight, self.normal_bytes()),
            Channel::Id => (png::ColorType::Rgba, png::BitDepth::Eight, self.id_bytes()),
            Channel::Depth => (
                png::ColorType::GrayscaleAlpha,
                png::BitDepth::Sixteen,
                self.depth_bytes(),
            ),
        };
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, self.size[0], self.size[1]);
        encoder.set_color(kind);
        encoder.set_depth(depth);
        encoder.write_header()?.write_image_data(&bytes)?;
        Ok(out)
    }

    fn normal_bytes(&self) -> Vec<u8> {
        self.normal
            .iter()
            .zip(&self.id)
            .flat_map(|(normal, id)| {
                let [x, y, z] = normal.map(|value| unit(value.mul_add(0.5, 0.5)));
                [x, y, z, coverage(*id)]
            })
            .collect()
    }

    fn id_bytes(&self) -> Vec<u8> {
        self.id
            .iter()
            .flat_map(|id| {
                let hash = id[0].cast_unsigned().wrapping_add(1).wrapping_mul(0x9E37_79B1)
                    ^ id[1].cast_unsigned().wrapping_mul(0x85EB_CA6B);
                let [_, r, g, b] = hash.to_be_bytes();
                [r, g, b, coverage(*id)].map(|channel| channel & coverage(*id))
            })
            .collect()
    }

    fn depth_bytes(&self) -> Vec<u8> {
        let near = self.depth.iter().copied().fold(f32::INFINITY, f32::min);
        let far = self
            .depth
            .iter()
            .copied()
            .filter(|depth| depth.is_finite())
            .fold(near, f32::max);
        let span = (far - near).max(f32::EPSILON);
        self.depth
            .iter()
            .flat_map(|&depth| {
                let [value, alpha] = if depth.is_finite() {
                    [u16::MAX - wide((depth - near) / span), u16::MAX]
                } else {
                    [0, 0]
                };
                [value, alpha].map(u16::to_be_bytes).into_iter().flatten()
            })
            .collect()
    }
}

const fn coverage(id: [i32; 2]) -> u8 {
    if id[0] < 0 { 0 } else { u8::MAX }
}

fn wide(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    }
}
