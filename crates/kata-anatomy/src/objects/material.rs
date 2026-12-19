use glam::DVec3;
use kata_model::{Attribute, Level, Mesh};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write;

pub(super) const REST: &str = "soft_rest_m";
const BULK: &str = "soft_moduli_pa";
const SHEET: &str = "soft_moduli_n_m";
const DIGEST_BYTES: usize = 8;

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

/// A short fingerprint of the stored rest shape, so a later step can tell that it changed.
pub(super) fn rest_digest(mesh: &Mesh, body: &super::Body) -> Option<String> {
    let rows = column(mesh, REST, Level::Point, 3).ok()?;
    let mut hash = Sha256::new();
    for v in rows {
        hash.update(v.to_le_bytes());
    }
    for t in &body.tri_rest {
        for n in t.dm_inv {
            hash.update(n.to_le_bytes());
        }
        hash.update(t.area.to_le_bytes());
    }
    if !body.segments.is_empty() || !body.hinges.is_empty() {
        hash.update(body.segments.len().to_le_bytes());
        for s in &body.segments {
            hash.update(s.a.to_le_bytes());
            hash.update(s.b.to_le_bytes());
            hash.update(s.rest_m.to_le_bytes());
            hash.update([u8::from(s.tension_only)]);
        }
        hash.update(body.hinges.len().to_le_bytes());
        for h in &body.hinges {
            for i in h.verts {
                hash.update(i.to_le_bytes());
            }
            hash.update(h.rest_angle.to_le_bytes());
            hash.update(h.edge_over_height.to_le_bytes());
        }
    }
    Some(
        hash.finalize()[..DIGEST_BYTES]
            .iter()
            .fold(String::new(), |mut hex, b| {
                let _ = write!(hex, "{b:02x}");
                hex
            }),
    )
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

    pub fn check(self) -> Result<Self, String> {
        let moduli = match self {
            Self::Solid { mu_pa, kappa_pa } => [("mu_pa", mu_pa), ("kappa_pa", kappa_pa)],
            Self::Membrane { tension_n_m, area_n_m } => [("tension_n_m", tension_n_m), ("area_n_m", area_n_m)],
            Self::Rigid => return Ok(self),
        };
        for (key, value) in moduli {
            if value <= 0. || !value.is_finite() {
                return Err(format!("{key} must be positive and finite, got {value}"));
            }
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

    pub fn apply(self, mesh: &mut Mesh, reset: bool) -> Result<&'static str, String> {
        self.check()?;
        mesh.attributes.remove(BULK);
        mesh.attributes.remove(SHEET);
        let had_rest = mesh.attributes.contains_key(REST);
        if let Some((key, pair)) = self.pair() {
            if reset || !had_rest {
                mesh.attributes.insert(
                    REST.into(),
                    Attribute::floats(3, mesh.positions.as_flattened().to_vec()),
                );
            }
            column(mesh, REST, Level::Point, 3)?;
            let mut property = Attribute::floats(2, pair.to_vec());
            property.level = Level::Part;
            mesh.attributes.insert(key.into(), property);
            Ok(if !had_rest {
                "captured"
            } else if reset {
                "reset"
            } else {
                "kept"
            })
        } else {
            mesh.attributes.remove(REST);
            Ok(if had_rest { "removed" } else { "absent" })
        }
    }
}
