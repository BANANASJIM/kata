use super::{Axis, Profile, Ring, Span};
use glam::DVec2;
use kata_lib::section::{Plane, section};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::TAU};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    axis: Axis,
    stations: Vec<f64>,
    sides: u32,
    harmonics: u32,
    fat_m: Vec<f64>,
    pub sources: Vec<Registration>,
    fair: Option<Fairing>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fairing {
    settings: kata_lib::subd::Smoothing,
    level: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registration {
    axis: Axis,
    pub parts: BTreeMap<String, String>,
}

#[derive(Serialize)]
pub struct Measurement {
    profile: Profile,
    radial_error_m: Vec<Vec<f64>>,
    multiple_hits: Vec<usize>,
    empty_sectors: Vec<[usize; 2]>,
}

fn cuts(mesh: &Mesh, axis: Axis, t: f64, center: [f64; 2], count: u32, offset: f64) -> Result<Vec<Vec<f32>>, String> {
    let plane = Plane {
        origin: axis.center(t, center)?.as_vec3().to_array(),
        normal: axis.basis()?.0.as_vec3().to_array(),
        region: None,
        rays: axis
            .rays(count, offset)?
            .iter()
            .map(|r| r.as_vec3().to_array())
            .collect(),
    };
    Ok(section(mesh, &plane)?.radii)
}

// Truncate angular modes so the fit stores proportions, not the source tessellation.
fn low_pass(radius: &[f64], count: u32, terms: u32) -> Vec<f64> {
    let step = TAU / f64::from(count);
    (0..count)
        .map(|i| {
            (0..count)
                .zip(radius)
                .map(|(j, r)| {
                    let a = step * (f64::from(j) - f64::from(i));
                    r * 2.0f64.mul_add((1..=terms).map(|k| (f64::from(k) * a).cos()).sum(), 1.)
                })
                .sum::<f64>()
                / f64::from(count)
        })
        .collect()
}

// The joint line can run close to the anterior skin. Center the radial chart
// on the enclosed area, keeping the actual frame and pivots unchanged.
fn centroid(radii: impl Iterator<Item = f64>, sides: u32, offset: f64) -> Result<[f64; 2], String> {
    let ring: Vec<_> = (0..sides)
        .zip(radii)
        .map(|(i, r)| {
            let angle = TAU * (f64::from(i) + offset) / f64::from(sides);
            DVec2::from_angle(angle) * r
        })
        .collect();
    let mut sum = DVec2::ZERO;
    let mut area = 0.;
    for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        let cross = a.perp_dot(b);
        area += cross;
        sum += (a + b) * cross;
    }
    if area <= 0. {
        return Err("no enclosed cross-section".into());
    }
    Ok((sum / (3. * area)).to_array())
}

fn outer(spans: &[Span]) -> f64 {
    spans.iter().map(|s| s.range[1]).fold(0., f64::max)
}

fn interiors(spec: &Fit, meshes: &BTreeMap<String, &Mesh>, t: f64, center: [f64; 2]) -> Result<Vec<Vec<Span>>, String> {
    let mut sectors: Vec<Vec<Span>> = (0..spec.sides).map(|_| Vec::new()).collect();
    for src in &spec.sources {
        for name in src.parts.keys() {
            let mesh = meshes.get(name).ok_or_else(|| format!("missing source {name}"))?;
            let radii = cuts(mesh, src.axis, t, center, spec.sides, 0.5)?;
            for (sector, hits) in sectors.iter_mut().zip(radii) {
                // From infinity, successive crossings enter then leave a solid.
                let mut edges = hits.into_iter().rev();
                while let Some(end) = edges.next() {
                    let start = edges.next().unwrap_or(0.);
                    if start < end {
                        sector.push(Span {
                            name: name.clone(),
                            range: [start.into(), end.into()],
                        });
                    }
                }
            }
        }
    }
    Ok(sectors)
}

fn regions(
    spec: &Fit,
    meshes: &BTreeMap<String, &Mesh>,
    empty_sectors: &mut Vec<[usize; 2]>,
) -> Result<Vec<Vec<Vec<Span>>>, String> {
    let Fit { stations, sides, .. } = spec;
    let mut sectors = Vec::new();
    for (row, span) in stations.windows(2).enumerate() {
        let t = f64::midpoint(span[0], span[1]);
        let raw = interiors(spec, meshes, t, [0.; 2])?;
        let offset = centroid(raw.iter().map(|r| outer(r)), *sides, 0.5)?;
        let mut group = interiors(spec, meshes, t, offset)?;
        for spans in &mut group {
            let radius = outer(spans);
            for s in spans {
                s.range = s.range.map(|v| v / radius);
            }
        }
        empty_sectors.extend(
            group
                .iter()
                .enumerate()
                .filter(|(_, s)| s.is_empty())
                .map(|(i, _)| [row, i]),
        );
        sectors.push(group);
    }
    Ok(sectors)
}

fn skin_radii(target: &Mesh, axis: Axis, t: f64, offset_m: [f64; 2], sides: u32) -> Result<(Vec<f64>, usize), String> {
    let samples = cuts(target, axis, t, offset_m, sides, 0.)?;
    let multiple = samples.iter().filter(|hits| hits.len() > 1).count();
    let radii = samples
        .iter()
        .enumerate()
        .map(|(i, hits)| {
            hits.first().map(|&r| f64::from(r)).ok_or_else(|| {
                format!("missing skin at station {t}, ray {i}. Select a covered interval or supply a marked completion")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((radii, multiple))
}

pub fn fit(target: &Mesh, meshes: &BTreeMap<String, &Mesh>, spec: &Fit) -> Result<Measurement, String> {
    let Fit {
        axis,
        stations,
        sides,
        harmonics,
        fat_m,
        sources,
        fair,
    } = spec;
    if *sides < 3
        || *harmonics > (sides - 1) / 2
        || stations.len() < 2
        || stations.len() != fat_m.len()
        || stations.windows(2).any(|t| t[1] <= t[0])
    {
        return Err("give increasing stations, one fat_m each, sides >= 3 and harmonics < sides/2".into());
    }
    let mut materials = BTreeMap::new();
    for source in sources {
        for (name, material) in &source.parts {
            if materials.insert(name.clone(), material.clone()).is_some() {
                return Err(format!("duplicate tissue source {name}"));
            }
        }
    }
    let mut rings = Vec::new();
    let mut radial_error_m = Vec::new();
    let mut multiple_hits = Vec::new();
    for (&t, &fat) in stations.iter().zip(fat_m) {
        let samples = cuts(target, *axis, t, [0.; 2], *sides, 0.)?;
        let offset_m = centroid(
            samples
                .iter()
                .map(|h| f64::from(h.first().copied().unwrap_or_default())),
            *sides,
            0.,
        )?;
        let (radii, hits) = skin_radii(target, *axis, t, offset_m, *sides)?;
        multiple_hits.push(hits);
        let filtered = low_pass(&radii, *sides, *harmonics);
        if fat <= 0. || filtered.iter().any(|v| *v <= fat) {
            return Err(format!(
                "station {t} needs positive fat thinner than the local skin radius"
            ));
        }
        radial_error_m.push(filtered.iter().zip(radii).map(|(a, b)| a - b).collect());
        rings.push(Ring {
            t,
            offset_m,
            core_m: filtered.into_iter().map(|v| v - fat).collect(),
            fat_m: fat,
        });
    }
    let mut empty_sectors = Vec::new();
    let sectors = regions(spec, meshes, &mut empty_sectors)?;
    let mut profile = Profile {
        axis: *axis,
        rings,
        sectors,
        materials,
    };
    if let Some(request) = fair {
        super::mesh::smooth(&mut profile, &request.settings, request.level)?;
        for (i, ring) in profile.rings.iter().enumerate() {
            let (radii, hits) = skin_radii(target, *axis, ring.t, ring.offset_m, *sides)?;
            multiple_hits[i] = hits;
            radial_error_m[i] = ring.core_m.iter().zip(radii).map(|(r, v)| r + ring.fat_m - v).collect();
        }
    }
    Ok(Measurement {
        profile,
        radial_error_m,
        multiple_hits,
        empty_sectors,
    })
}
