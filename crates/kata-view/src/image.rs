use crate::{Channel, Error, Render};

const HIT: [u8; 2] = u16::MAX.to_be_bytes();

impl Render {
    pub fn png(&self, channel: Channel) -> Result<Vec<u8>, Error> {
        let (kind, depth, bytes) = match channel {
            Channel::Color => (
                png::ColorType::Rgba,
                png::BitDepth::Eight,
                self.color.as_flattened().to_vec(),
            ),
            Channel::Normal => (png::ColorType::Rgba, png::BitDepth::Eight, self.normal_bytes()),
            Channel::Id => (png::ColorType::Rgba, png::BitDepth::Sixteen, self.id_bytes()),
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
                let [x, y, z] = normal.map(|value| quantize(value.mul_add(0.5, 0.5)).to_be_bytes()[0]);
                [x, y, z, if id[0] < 0 { 0 } else { u8::MAX }]
            })
            .collect()
    }

    fn id_bytes(&self) -> Vec<u8> {
        self.id
            .iter()
            .flat_map(|&[part, face]| {
                if part < 0 {
                    return [u8::MAX, u8::MAX, 0, 0, 0, 0, 0, 0];
                }
                let part = u16::try_from(part).expect("part indices fit in 16 bits").to_be_bytes();
                let [high_a, high_b, low_a, low_b] = face.cast_unsigned().to_be_bytes();
                [part[0], part[1], low_a, low_b, high_a, high_b, HIT[0], HIT[1]]
            })
            .collect()
    }

    fn depth_bytes(&self) -> Vec<u8> {
        let (near, far) = (self.camera.near, self.camera.far);
        let span = far - near;
        self.depth
            .iter()
            .flat_map(|&depth| {
                let [value, alpha] = if depth.is_finite() {
                    [quantize((depth - near) / span), u16::MAX]
                } else {
                    [0, 0]
                };
                [value, alpha].map(u16::to_be_bytes).into_iter().flatten()
            })
            .collect()
    }
}

fn quantize(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    }
}
