//! Local registration controls for a pair of segments with a common pivot.
use super::Controls;
use crate::spec::{op, param};
use crate::{Args, Error, Out, input};
use glam::DVec3;
use kata_model::{MM_PER_M, OpSpec, Ty};
use serde::Deserialize;
use serde_json::json;
use std::f64::consts::TAU;

pub const SPEC: OpSpec = op(
    "anatomy_chain",
    "Build an editable local fit for anatomy_register, anatomy_basis or anatomy_estimate. \
     Each segment has bulge and bias controls for transverse centre and radius changes. \
     Both vanish at its ends. The second segment names a shared pivot displacement. \
     Coefficients are in mm. Reuse names across chains to tie their values. Pure query.",
    &[
        param(
            "chains",
            "Each chain has names (two segment labels), points_m (start, pivot, end), \
            radii_m (two positive sampling radii), forward (depth guide), and optional mirror \
            (reverse the side direction only). Side is the segment direction crossed with forward. \
            For pivot controls use the start-to-end direction.",
        )
        .of(Ty::List(&Ty::Object("AnatomyChain"))),
        param("intervals", "Equal intervals per segment, at least three.")
            .of(Ty::Int)
            .unit("count")
            .keyword(),
        param("sides", "Sites around each centre, at least three.")
            .of(Ty::Int)
            .unit("count")
            .keyword(),
        param("support_m", "Positive Wendland C2 support radius.")
            .of(Ty::Float)
            .unit("m")
            .keyword(),
        param("probe_m", "Positive derivative probe for registration.")
            .of(Ty::Float)
            .unit("m")
            .keyword(),
    ],
    &[],
)
.returns(Ty::Object("AnatomyFit"))
.errors(&["invalid_input"]);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chain {
    names: [String; 2],
    points_m: [[f64; 3]; 3],
    radii_m: [f64; 2],
    forward: [f64; 3],
    #[serde(default)]
    mirror: bool,
}

impl Chain {
    fn axes(&self, vector: DVec3) -> Result<[DVec3; 2], Error> {
        let side = vector
            .cross(self.forward.into())
            .try_normalize()
            .ok_or_else(|| input("each segment and the start-to-end axis must be nonzero and transverse to forward"))?;
        Ok([if self.mirror { -side } else { side }, side.cross(vector).normalize()])
    }
}

#[derive(Default)]
struct Sites {
    points: Vec<[f64; 3]>,
    controls: Controls,
}

impl Sites {
    fn offset(&mut self, name: String, delta: DVec3) {
        if delta != DVec3::ZERO {
            self.controls
                .entry(name)
                .or_default()
                .push((self.points.len(), (delta / f64::from(MM_PER_M)).to_array()));
        }
    }

    fn chain(&mut self, chain: &Chain, intervals: u32, circle: &[[f64; 2]]) -> Result<(), Error> {
        if chain.radii_m.iter().any(|&r| r <= 0.) || chain.names.iter().any(String::is_empty) {
            return Err(input("supply two segment names and positive radii_m"));
        }
        let points = chain.points_m.map(DVec3::from);
        let joint = &chain.names[1];
        let pivot = chain.axes(points[2] - points[0])?;
        for (i, segment) in chain.names.iter().enumerate() {
            let (a, b) = (points[i], points[i + 1]);
            let frame = chain.axes(b - a)?;
            // The two segments share a single ring at the pivot.
            for station in u32::from(i != 0)..=intervals {
                let t = f64::from(station) / f64::from(intervals);
                let center = a.lerp(b, t);
                let u = if i == 0 { t } else { 1. - t };
                let shift = u * u * u.mul_add(-2., 3.);
                let bulge = (4. * t * (1. - t)).powi(2);
                for r in circle {
                    for (d, axis) in ["side", "depth"].into_iter().enumerate() {
                        self.offset(format!("{joint}.pivot.{axis}"), pivot[d] * shift);
                        for (mode, w) in [("bulge", bulge), ("bias", bulge * t.mul_add(2., -1.))] {
                            let delta = frame[d] * w;
                            self.offset(format!("{segment}.{mode}.{axis}"), delta);
                            self.offset(format!("{segment}.{mode}.radius_{axis}"), delta * r[d]);
                        }
                    }
                    let radial = frame[0] * r[0] + frame[1] * r[1];
                    self.points.push((center + radial * chain.radii_m[i]).to_array());
                }
            }
        }
        Ok(())
    }
}

pub fn run_chain(args: &Args<'_>) -> Result<Out, Error> {
    let chains: Vec<Chain> = args.json("chains")?;
    let intervals: u32 = args.json("intervals")?;
    let sides: u32 = args.json("sides")?;
    let support: f64 = args.json("support_m")?;
    let probe: f64 = args.json("probe_m")?;
    if chains.is_empty() || intervals < 3 || sides < 3 {
        return Err(input("provide a chain with at least three intervals and three sides"));
    }
    if support <= 0. || probe <= 0. {
        return Err(input("support_m and probe_m must be positive"));
    }
    let mut circle = vec![[0., 0.]];
    for i in 0..sides {
        let (y, x) = (TAU * f64::from(i) / f64::from(sides)).sin_cos();
        circle.push([x, y]);
    }
    let mut model = Sites::default();
    for chain in &chains {
        model.chain(chain, intervals, &circle)?;
    }
    let pairs: Vec<_> = model.points.iter().map(|p| json!({"source":p,"target":p})).collect();
    Ok(Out::json(
        &json!({"pairs":pairs,"controls":model.controls,"support_m":support,"probe_m":probe}),
    ))
}
