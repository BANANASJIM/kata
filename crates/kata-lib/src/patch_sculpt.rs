//! Arc-length ridge deformation on an ordered rectangular grid.

use crate::curve::rmf::polyline_tangents;
use glam::{DQuat, DVec3, Vec3};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Left,
    Right,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalMode {
    Row,
    Surface,
}

#[derive(Deserialize)]
pub struct Options {
    pub window: [f64; 4],
    pub radii: [f64; 2],
    pub peak: [f64; 2],
    pub edge: Option<Edge>,
    pub height: f64,
    pub slide: f64,
    pub twist_deg: f64,
    pub normal_mode: NormalMode,
    pub domain: [f64; 2],
    pub pin_edges: bool,
}

pub struct Edit {
    pub shifts: Vec<[f32; 3]>,
    pub rotations: Vec<[f64; 4]>,
}

impl Options {
    fn validate(&self) -> Result<(), String> {
        let [rise_start, rise_end, fall_start, fall_end] = self.window;
        let [start, end] = self.domain;
        if !(0. <= rise_start
            && rise_start < rise_end
            && rise_end <= fall_start
            && fall_start < fall_end
            && fall_end <= 1.)
        {
            return Err("window requires 0 <= a < b <= c < d <= 1".into());
        }
        if !(0. <= start && start < end && end <= 1.) {
            return Err("domain requires 0 <= start < end <= 1".into());
        }
        if !self.radii.iter().all(|r| r.is_finite() && *r > 0.) {
            return Err("radii must be finite and positive".into());
        }
        if self.edge.is_some() && self.pin_edges {
            return Err("edge mode requires pin_edges=False".into());
        }
        if self.edge.is_none()
            && !self
                .peak
                .iter()
                .all(|u| (0. ..=1.).contains(u) && (!self.pin_edges || (0. < *u && *u < 1.)))
        {
            return Err("peak must lie in [0, 1], strictly inside when pin_edges=True".into());
        }
        if ![self.height, self.slide, self.twist_deg].iter().all(|x| x.is_finite()) {
            return Err("height, slide and twist_deg must be finite".into());
        }
        Ok(())
    }
}

fn quintic(t: f64) -> f64 {
    let x = t.clamp(0., 1.);
    x * x * x * x.mul_add(x.mul_add(6., -15.), 10.)
}

fn stations(points: &[DVec3]) -> Result<Vec<f64>, String> {
    let mut out = vec![0.; points.len()];
    for (i, pair) in points.windows(2).enumerate() {
        let length = pair[0].distance(pair[1]);
        if !length.is_finite() || length == 0. {
            return Err("patch arc length requires distinct finite consecutive positions".into());
        }
        out[i + 1] = out[i] + length;
    }
    let length = out[out.len() - 1];
    for s in &mut out {
        *s /= length;
    }
    Ok(out)
}

fn sample(row: &[DVec3], u: &[f64], crest: f64) -> DVec3 {
    let right = u.partition_point(|s| *s < crest).clamp(1, u.len() - 1);
    let left = right - 1;
    row[left].lerp(row[right], (crest - u[left]) / (u[right] - u[left]))
}

fn polygon_normals(points: &[DVec3], cols: usize, winding: f64) -> Vec<DVec3> {
    let mut normals = vec![DVec3::ZERO; points.len()];
    for row in 0..points.len() / cols - 1 {
        for col in 0..cols - 1 {
            let first = row * cols + col;
            let indices = [first, first + 1, first + cols + 1, first + cols];
            let [a, b, c, d] = indices.map(|j| points[j]);
            let area = (c - a).cross(d - b) * winding;
            for j in indices {
                normals[j] += area;
            }
        }
    }
    normals
}

struct Row<'a> {
    points: &'a [DVec3],
    normals: &'a [DVec3],
    external: &'a [bool],
    tangent: DVec3,
    t: f64,
    winding: f64,
}

fn edit_row(row: &Row<'_>, opts: &Options, pin_sides: [bool; 2], edit: &mut Edit) -> Result<(), String> {
    let Row {
        points,
        normals,
        external,
        tangent,
        t,
        winding,
    } = *row;
    let across = stations(points)?;
    let [first, last] = [points[0], points[points.len() - 1]];
    let chord = last - first;
    let side = (chord - tangent * chord.dot(tangent))
        .try_normalize()
        .ok_or("patch row has no side perpendicular to its tangent")?;
    let row_normal = side.cross(tangent) * winding;
    let crest = match opts.edge {
        Some(Edge::Left) => 0.,
        Some(Edge::Right) => 1.,
        None => opts.peak[0].mul_add(1. - t, opts.peak[1] * t),
    };
    let pivot = sample(points, &across, crest);
    let [rise_start, rise_end, fall_start, fall_end] = opts.window;
    let envelope =
        quintic((t - rise_start) / (rise_end - rise_start)) * quintic((fall_end - t) / (fall_end - fall_start));
    let gates = [crest.min(opts.radii[0]), (1. - crest).min(opts.radii[1])];
    for (i, &station) in across.iter().enumerate() {
        let radius = opts.radii[usize::from(station > crest)];
        let mut weight = envelope * (1. - quintic((station - crest).abs() / radius));
        for (k, distance) in [station, 1. - station].into_iter().enumerate() {
            if pin_sides[k] {
                let width = if gates[k] == 0. { opts.radii[k] } else { gates[k] };
                weight *= quintic(distance / width);
            }
        }
        if external[i] {
            weight = 0.;
        }
        let rotation = DQuat::from_axis_angle(tangent, weight * opts.twist_deg.to_radians());
        let normal = match opts.normal_mode {
            NormalMode::Row => row_normal,
            NormalMode::Surface if weight != 0. && opts.height != 0. => normals[i]
                .try_normalize()
                .ok_or("patch point has no geometric normal")?,
            NormalMode::Surface => DVec3::ZERO,
        };
        let arm = points[i] - pivot;
        let shift = rotation * arm - arm + weight * (opts.slide * side + opts.height * normal);
        edit.shifts.push(shift.as_vec3().to_array());
        edit.rotations.push(rotation.to_array());
    }
    Ok(())
}

/// Compute point offsets and local roll references, in grid order, without changing the cage.
pub fn offsets(
    positions: &[[f32; 3]],
    cols: usize,
    external: &[bool],
    forward: bool,
    opts: &Options,
) -> Result<Edit, String> {
    opts.validate()?;
    if cols < 2
        || positions.len() / cols < 2
        || !positions.len().is_multiple_of(cols)
        || external.len() != positions.len()
    {
        return Err("patch positions and external mask must form the same rectangular grid".into());
    }
    let points: Vec<_> = positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let centers: Vec<_> = points
        .chunks_exact(cols)
        .map(|row| row[0].midpoint(row[cols - 1]))
        .collect();
    let s = stations(&centers)?;
    let tangents = polyline_tangents(&centers);
    let winding = if forward { 1. } else { -1. };
    let normals = polygon_normals(&points, cols, winding);
    let pin_sides = [0, cols - 1].map(|col| opts.pin_edges || external.chunks_exact(cols).all(|row| row[col]));
    let mut edit = Edit {
        shifts: Vec::with_capacity(points.len()),
        rotations: Vec::with_capacity(points.len()),
    };
    for (r, (s, tangent)) in s.into_iter().zip(tangents).enumerate() {
        let range = r * cols..(r + 1) * cols;
        // The entry gate Q(s / s_next) is zero on the shared row and one at every following grid station.
        let t = opts.domain[0].mul_add(1. - s, opts.domain[1] * s);
        let row = Row {
            points: &points[range.clone()],
            normals: &normals[range.clone()],
            external: &external[range],
            tangent,
            t,
            winding,
        };
        edit_row(&row, opts, pin_sides, &mut edit).map_err(|error| format!("patch row {r}: {error}"))?;
    }
    Ok(edit)
}
