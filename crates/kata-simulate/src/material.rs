use glam::DVec3;
use kata_model::{Attribute, Level, Mesh};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write;

pub const REST: &str = "rest";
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
        .ok_or_else(|| format!("expected {key} on {level:?} of width {width}, set the material with soften"))
}

/// The same rest fingerprint as a solve without extra constitutive layers or volume.
#[must_use]
pub fn surface_rest_digest(mesh: &Mesh) -> Option<String> {
    rest_digest(mesh, &super::Body::default(), None)
}

/// A short fingerprint of the stored rest shape, so a later step can tell that it changed.
pub fn rest_digest(mesh: &Mesh, body: &super::Body, volume: Option<&super::BodyVolume>) -> Option<String> {
    let rows = column(mesh, REST, Level::Point, 3).ok()?;
    let mut hash = Sha256::new();
    for v in rows {
        hash.update(v.to_le_bytes());
    }
    if let Some(vol) = volume {
        hash.update(vol.cells.len().to_le_bytes());
        for cell in &vol.cells {
            for idx in cell {
                hash.update(idx.to_le_bytes());
            }
        }
        hash.update(vol.interior_rest.len().to_le_bytes());
        for pt in &vol.interior_rest {
            for coord in pt {
                hash.update(coord.to_le_bytes());
            }
        }
    }
    for t in &body.tri_rest {
        for n in t.dm_inv {
            hash.update(n.to_le_bytes());
        }
        hash.update(t.area.to_le_bytes());
    }
    if !body.segments.is_empty() || !body.hinges.is_empty() {
        let hash_node = |hash: &mut Sha256, node: super::NodeRef| match node {
            super::NodeRef::Surface(id) => {
                hash.update([0u8]);
                hash.update(id.to_le_bytes());
            }
            super::NodeRef::Interior(super::InteriorRef { interior }) => {
                hash.update([1u8]);
                hash.update(interior.to_le_bytes());
            }
        };
        hash.update(body.segments.len().to_le_bytes());
        for s in &body.segments {
            hash_node(&mut hash, s.a);
            hash_node(&mut hash, s.b);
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

pub fn rest(mesh: &Mesh) -> Result<Vec<DVec3>, String> {
    Ok(column(mesh, REST, Level::Point, 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| glam::Vec3::from_slice(p).as_dvec3())
        .collect())
}

impl Material {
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
            // A cut can carry rest positions before it has a material.
            (false, false, _) => Ok(Self::Rigid),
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
            _ => Err("incomplete or conflicting soft material, set it again with soften".into()),
        }
    }
}
