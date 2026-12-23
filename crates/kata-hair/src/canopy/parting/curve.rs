//! The authored parting line as one smooth curve.

use glam::DVec3;
use kata_lib::curve::CurveGraph;
use kata_lib::curve::rmf::{polyline_tangents, sample_catmull_rom_polyline};
use kata_model::Mesh;

/// Spline samples per authored span; dense enough that linear interpolation between them shows no corner.
const SAMPLES_PER_SPAN: usize = 32;
/// Ridge spans per authored span, so a denser `root_seam` gives a finer crown.
const RIDGE_SPANS_PER_SPAN: usize = 2;

/// Point, unit tangent and authored normal of the seam at one parameter.
pub struct SeamPoint {
    pub pos: DVec3,
    pub tangent: DVec3,
    pub normal: Option<DVec3>,
}

/// Catmull-Rom curve through the points of `root_seam`, sampled at even arc length.
pub struct PartingCurve {
    points: Vec<DVec3>,
    tangents: Vec<DVec3>,
    normals: Option<Vec<DVec3>>,
    pub length: f64,
    /// Number of ridge spans the crown gets.
    pub ridge_spans: usize,
}

impl PartingCurve {
    pub fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let graph = CurveGraph::from_mesh(mesh).map_err(|e| format!("invalid root_seam curve: {e}"))?;
        let chains = graph
            .unbranched_chains()
            .map_err(|e| format!("root_seam must be a single unbranched curve: {e}"))?;
        if chains.len() != 1 || chains[0].vertices.len() < 2 {
            return Err(format!(
                "root_seam must be a single open curve with at least 2 points; got {} chain(s)",
                chains.len()
            ));
        }
        let vertices = &chains[0].vertices;
        let authored: Vec<DVec3> = vertices.iter().map(|&v| graph.positions[v]).collect();
        let spans = authored.len() - 1;
        let (points, _, sources) = sample_catmull_rom_polyline(&authored, SAMPLES_PER_SPAN * spans + 1);
        let normals = graph.has_normals.then(|| {
            sources
                .iter()
                .map(|&(span, alpha)| {
                    let [a, b] = [span, span + 1].map(|i| graph.normals[vertices[i]]);
                    a.lerp(b, alpha).try_normalize().unwrap_or(a)
                })
                .collect()
        });
        let curve = Self::new(points, normals, RIDGE_SPANS_PER_SPAN * spans);
        if !curve.length.is_finite() || curve.length <= 1e-6 {
            return Err("root_seam curve must have non-zero arc length".into());
        }
        Ok(curve)
    }

    fn new(points: Vec<DVec3>, normals: Option<Vec<DVec3>>, ridge_spans: usize) -> Self {
        Self {
            tangents: polyline_tangents(&points),
            length: points.windows(2).map(|pair| pair[0].distance(pair[1])).sum(),
            points,
            normals,
            ridge_spans,
        }
    }

    /// The part of the curve between two parameters.
    #[allow(clippy::cast_precision_loss)]
    pub fn trimmed(&self, [from, to]: [f64; 2]) -> Self {
        let last = self.points.len() - 1;
        let samples: Vec<SeamPoint> = (0..=last)
            .map(|i| self.sample((to - from).mul_add(i as f64 / last as f64, from)))
            .collect();
        Self::new(
            samples.iter().map(|sample| sample.pos).collect(),
            samples.iter().map(|sample| sample.normal).collect(),
            self.ridge_spans,
        )
    }

    /// The curve at `tau` in `[0, 1]`, clamped to its ends.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn sample(&self, tau: f64) -> SeamPoint {
        let last = self.points.len() - 1;
        let at = tau.clamp(0.0, 1.0) * last as f64;
        let lo = (at as usize).min(last - 1);
        let alpha = at - lo as f64;
        let mix = |column: &[DVec3]| column[lo].lerp(column[lo + 1], alpha);
        let mix_unit = |column: &[DVec3]| mix(column).try_normalize().unwrap_or(column[lo]);
        SeamPoint {
            pos: mix(&self.points),
            tangent: mix_unit(&self.tangents),
            normal: self.normals.as_ref().map(|normals| mix_unit(normals)),
        }
    }

    /// Parameter of the curve point nearest to `p`.
    #[allow(clippy::cast_precision_loss)]
    pub fn project(&self, p: DVec3) -> f64 {
        let mut best = (f64::INFINITY, 0.0);
        for (i, pair) in self.points.windows(2).enumerate() {
            let edge = pair[1] - pair[0];
            let alpha = ((p - pair[0]).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
            let distance = p.distance_squared(pair[0] + edge * alpha);
            if distance < best.0 {
                best = (distance, i as f64 + alpha);
            }
        }
        best.1 / (self.points.len() - 1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_between_samples_have_unit_length() {
        let points = vec![DVec3::ZERO, DVec3::Z, 2.0 * DVec3::Z];
        // The second pair cancels out halfway.
        let curve = PartingCurve::new(points, Some(vec![DVec3::X, DVec3::Y, -DVec3::Y]), 2);
        for i in 0..=8 {
            let normal = curve.sample(f64::from(i) / 8.0).normal.expect("normal");
            assert!((normal.length() - 1.0).abs() < 1e-12, "{i}: {normal}");
        }
    }
}
