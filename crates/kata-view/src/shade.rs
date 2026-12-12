use glam::Vec3;
use kata_model::{Mesh, PartTree};

use crate::recipe::{Camera, Shading, Toon};

pub struct Shader {
    surfaces: Vec<Surface>,
    light: Vec3,
    ambient: f32,
}

struct Surface {
    base: Vec3,
    toon: Option<Toon>,
}

impl Shader {
    pub fn new<'a>(
        tree: &PartTree,
        meshes: impl Iterator<Item = &'a Mesh>,
        camera: &Camera,
        shading: &Shading,
    ) -> Self {
        let [right, up, back] = [camera.right, camera.up, camera.forward.map(|value| -value)].map(Vec3::from);
        let [x, y, z] = shading.light;
        Self {
            surfaces: meshes.map(|mesh| surface(tree, mesh, shading)).collect(),
            light: (right * x + up * y + back * z).normalize(),
            ambient: shading.ambient,
        }
    }

    pub fn color(&self, part: usize, normal: Vec3) -> [u8; 4] {
        let surface = &self.surfaces[part];
        let facing = normal.dot(self.light);
        let lit = surface.toon.as_ref().map_or_else(
            || surface.base * (1.0 - self.ambient).mul_add(facing.max(0.0), self.ambient),
            |toon| {
                let (low, high) = (toon.toony - 1.0, 1.0 - toon.toony);
                let step = ((facing + toon.shift - low) / (high - low)).clamp(0.0, 1.0);
                Vec3::from(toon.shade).lerp(surface.base, step)
            },
        );
        let [r, g, b] = lit.to_array().map(srgb);
        [r, g, b, u8::MAX]
    }
}

fn surface(tree: &PartTree, mesh: &Mesh, shading: &Shading) -> Surface {
    let material = mesh.material.as_ref().and_then(|name| tree.materials.get(name));
    let base = material
        .and_then(|material| material.pbr_metallic_roughness.as_ref())
        .and_then(|pbr| pbr.base_color_factor)
        .map_or(shading.base, |[r, g, b, _]| [r, g, b]);
    let toon = material.and_then(|material| material.mtoon.as_ref()).map(|mtoon| Toon {
        shade: mtoon.shade_color_factor.unwrap_or(shading.toon.shade),
        shift: mtoon.shading_shift_factor.unwrap_or(shading.toon.shift),
        toony: mtoon.shading_toony_factor.unwrap_or(shading.toon.toony),
    });
    Surface {
        base: base.into(),
        toon,
    }
}

pub fn srgb(linear: f32) -> u8 {
    let linear = linear.clamp(0.0, 1.0);
    let encoded = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055_f32.mul_add(linear.powf(1.0 / 2.4), -0.055)
    };
    unit(encoded)
}

pub fn unit(value: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (value.clamp(0.0, 1.0) * f32::from(u8::MAX)).round() as u8
    }
}
