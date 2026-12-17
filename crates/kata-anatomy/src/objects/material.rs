use glam::DVec3;
use kata_model::{Attribute, Level, Mesh};
use serde::{Deserialize, Serialize};

const REST: &str = "soft_rest_m";
const BULK: &str = "soft_moduli_pa";
const SHEET: &str = "soft_moduli_n_m";

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Material {
    Solid { mu_pa: f32, kappa_pa: f32 },
    Membrane { tension_n_m: f32, area_n_m: f32 },
    Rigid,
}

fn column<'a>(mesh: &'a Mesh, key: &str, level: Level, width: usize) -> Result<&'a [f32], String> {
    mesh.attributes
        .get(key)
        .filter(|a| a.level == level && a.width == width)
        .and_then(Attribute::as_floats)
        .ok_or_else(|| format!("expected {key} on {level:?} of width {width}, set the material with soft_body"))
}

pub(super) fn rest(mesh: &Mesh) -> Result<Vec<DVec3>, String> {
    Ok(column(mesh, REST, Level::Point, 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| glam::Vec3::from_slice(p).as_dvec3())
        .collect())
}

impl Material {
    const fn pair(self) -> Option<(&'static str, [f32; 2])> {
        match self {
            Self::Solid { mu_pa, kappa_pa } => Some((BULK, [mu_pa, kappa_pa])),
            Self::Membrane { tension_n_m, area_n_m } => Some((SHEET, [tension_n_m, area_n_m])),
            Self::Rigid => None,
        }
    }

    fn check(self) -> Result<Self, String> {
        if let Some((key, [a, b])) = self.pair()
            && !(a > 0. && b > 0.)
        {
            return Err(format!("{key} needs two positive moduli"));
        }
        Ok(self)
    }

    pub fn read(mesh: &Mesh) -> Result<Self, String> {
        let has = |k: &str| mesh.attributes.contains_key(k);
        match (has(BULK), has(SHEET), has(REST)) {
            (false, false, false) => Ok(Self::Rigid),
            (true, false, true) => {
                let v = column(mesh, BULK, Level::Part, 2)?;
                Self::Solid {
                    mu_pa: v[0],
                    kappa_pa: v[1],
                }
                .check()
            }
            (false, true, true) => {
                let v = column(mesh, SHEET, Level::Part, 2)?;
                Self::Membrane {
                    tension_n_m: v[0],
                    area_n_m: v[1],
                }
                .check()
            }
            _ => Err("incomplete or conflicting soft material, set it again with soft_body".into()),
        }
    }

    pub fn apply(self, mesh: &mut Mesh, reset: bool) -> Result<(), String> {
        self.check()?;
        mesh.attributes.remove(BULK);
        mesh.attributes.remove(SHEET);
        if let Some((key, pair)) = self.pair() {
            if reset || !mesh.attributes.contains_key(REST) {
                mesh.attributes.insert(
                    REST.into(),
                    Attribute::floats(3, mesh.positions.as_flattened().to_vec()),
                );
            }
            column(mesh, REST, Level::Point, 3)?;
            let mut property = Attribute::floats(2, pair.to_vec());
            property.level = Level::Part;
            mesh.attributes.insert(key.into(), property);
        } else {
            mesh.attributes.remove(REST);
        }
        Ok(())
    }
}
