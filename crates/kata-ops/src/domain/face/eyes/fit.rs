//! Fit one opening in the front camera and keep unobserved dimensions at their prior.
use glam::DVec2;
use kata_lib::subd::curve;
use kata_model::{JSON_TY, OpSpec, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

use super::data::{Contour, Glint, Recess, data};
use super::opening::{MIN_CHAIN, SIDES};
use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

const TRACE: Ty = Ty::List(&Ty::Tuple(&[Ty::Float, Ty::Float]));
const BOX: Ty = Ty::Tuple(&[Ty::Float; 4]);

pub(in crate::domain::face) const FIT: OpSpec = op(
    "eye_fit",
    "Measure one eye in a frontal drawing, X right and Y down. Trace both lids from nose to temple. \
     Boxes are [left, top, right, bottom] including hidden edges. Returns {trace, frame, t}: trace holds the \
     opening outline (contour, +Y up, X outward from the opening center), iris, pupil and glint boxes as center \
     [out, up] and size in opening widths, and depth from a calibrated profile, whatever the construction. \
     With prior it also returns {design, observed, inherited}: the prior with what was measured, for eye_rig or \
     eye_layers. There the pupil center takes priority over the iris.",
    &[
        param("upper", "Upper skin rim including both corners.")
            .of(TRACE)
            .unit("px"),
        param("lower", "Lower rim sharing the corners of upper.")
            .of(TRACE)
            .unit("px"),
        param("iris", "Full iris box.").of(BOX).unit("px").optional().keyword(),
        param("pupil", "Pupil box.").of(BOX).unit("px").optional().keyword(),
        param(
            "glints",
            "Glint boxes, [] for none. Light offsets keep screen handedness on both eyes.",
        )
        .of(Ty::List(&BOX))
        .unit("px")
        .optional()
        .keyword(),
        param(
            "profile",
            "Side view signed pixel recesses, positive backward. Give socket_px with width_px (one frontal \
             opening width at profile scale), corner_px (outer relative to inner) with spacing_px (frontal \
             opening center separation at profile scale), or both pairs. Instead of corner_px, rim_px \
             gives upper and lower lists of profile X (nose left), one per front point, with width_px.",
        )
        .of(Ty::Object("EyeProfile"))
        .unit("px")
        .optional()
        .keyword(),
        param(
            "prior",
            "A design to fill with the measurements, such as a preset's design from data('eye_presets'). None \
             returns only the trace.",
        )
        .of(Ty::Object("EyeDesign"))
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "bundled_data"])
.examples(&[
    "start = kata.data('eye_presets')['eyes/start']['design']\nfit = kata.eye_fit(upper, lower, iris=iris_box, prior=start)\n\
     edit = kata.eye_layers(character, design=fit['design'])",
]);

impl Contour {
    pub(super) fn validate(&self) -> Result<(), Error> {
        self.validate_trace(self)
    }

    fn validate_trace(&self, source: &Self) -> Result<(), Error> {
        let (a, b) = (&self.upper, &self.lower);
        for lid in [a, b] {
            if lid.len() < MIN_CHAIN || !lid.iter().flatten().all(|x| x.is_finite()) {
                return Err(input("trace each lid with both corners and an interior point"));
            }
            if lid.windows(2).any(|p| p[0] == p[1]) {
                return Err(input("adjacent points on a lid must be distinct"));
            }
        }
        for (corner, i, j) in [("inner", 0, 0), ("outer", a.len() - 1, b.len() - 1)] {
            if a[i] != b[j] {
                return Err(input(format!(
                    "{corner} corner differs: upper {:?}, lower {:?}. Give both lids the same corners, inner to outer.",
                    source.upper[i], source.lower[j]
                )));
            }
        }
        if a[0][0] >= a[a.len() - 1][0] {
            return Err(input("trace both lids from the inner corner to the outer corner"));
        }
        if let Some(r) = &self.recess {
            if r.upper.len() != a.len()
                || r.lower.len() != b.len()
                || !r.upper.iter().chain(&r.lower).all(|x| x.is_finite())
            {
                return Err(input("give one finite profile coordinate per front point on each lid"));
            }
            if r.upper[0] != 0. || r.lower[0] != 0. || r.upper.last() != r.lower.last() {
                return Err(input("lid recesses must start at zero and agree at the outer corner"));
            }
        }
        let integral = |lid: &[[f64; 2]]| {
            lid.windows(2)
                .map(|p| (p[1][0] - p[0][0]) * (p[1][1] + p[0][1]))
                .sum::<f64>()
        };
        if integral(a) <= integral(b) {
            return Err(input("trace an open eye with the upper lid above the lower"));
        }
        Ok(())
    }
}

struct Frame {
    center: DVec2,
    width: f64,
    sign: f64,
}

impl Frame {
    fn fit(trace: &Contour) -> Result<(Self, Contour), Error> {
        let upper = &trace.upper;
        if upper.len() < MIN_CHAIN {
            return Err(input("trace the upper lid with both corners and an interior point"));
        }
        let sign = (upper[upper.len() - 1][0] - upper[0][0]).signum();
        let points = upper.iter().chain(&trace.lower).copied().map(DVec2::from);
        let lo = points.clone().fold(DVec2::INFINITY, DVec2::min);
        let hi = points.fold(DVec2::NEG_INFINITY, DVec2::max);
        let width = hi.x - lo.x;
        if width <= 0. {
            return Err(input("eye opening needs a positive width"));
        }
        let frame = Self {
            center: (lo + hi) / 2.,
            width,
            sign,
        };
        let mut local = trace.clone();
        for p in local.upper.iter_mut().chain(&mut local.lower) {
            *p = frame.local(DVec2::from(*p)).to_array();
        }
        local.validate_trace(trace)?;
        Ok((frame, local))
    }

    fn local(&self, pixel: DVec2) -> DVec2 {
        (pixel - self.center) * DVec2::new(self.sign, -1.) / self.width
    }
}

fn bounds([left, top, right, bottom]: [f64; 4]) -> Result<(DVec2, DVec2), Error> {
    let lo = DVec2::new(left, top);
    let size = DVec2::new(right, bottom) - lo;
    if !size.is_finite() || size.min_element() <= 0. {
        return Err(input("expected a nonempty [left, top, right, bottom] pixel box"));
    }
    Ok((lo + size / 2., size))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    #[serde(rename = "socket_px")]
    socket: Option<f64>,
    #[serde(rename = "width_px")]
    width: Option<f64>,
    #[serde(rename = "corner_px")]
    corner: Option<f64>,
    #[serde(rename = "spacing_px")]
    spacing: Option<f64>,
    rim_px: Option<Recess>,
}

impl Profile {
    fn apply(self, patch: &mut Value) -> Result<(), Error> {
        if let Some(mut rim) = self.rim_px {
            if self.corner.is_some() || self.spacing.is_some() {
                return Err(input("rim_px replaces the corner_px and spacing_px pair"));
            }
            let width = self
                .width
                .filter(|w| *w > 0. && w.is_finite())
                .ok_or_else(|| input("rim_px needs positive width_px calibration"))?;
            let origin = *rim.upper.first().ok_or_else(|| input("rim_px needs both lid traces"))?;
            for x in rim.upper.iter_mut().chain(&mut rim.lower) {
                *x = (*x - origin) / width;
            }
            patch["contour"]["recess"] = json!(rim);
            if self.socket.is_none() {
                return Ok(());
            }
        } else if self.socket.is_none() && self.corner.is_none() {
            return Err(input("give socket_px, corner_px or rim_px for a profile"));
        }
        for (name, depth, scale) in [
            ("socket_depth", self.socket, self.width),
            ("corner_recess", self.corner, self.spacing),
        ] {
            match (depth, scale) {
                (None, None) => {}
                (Some(d), Some(s)) if s > 0. && (d / s).is_finite() => patch[name] = json!(d / s),
                _ => return Err(input(format!("give {name} a depth and positive pixel calibration"))),
            }
        }
        Ok(())
    }
}

fn chord(points: &[[f64; 2]]) -> Result<Vec<f64>, Error> {
    let xyz: Vec<_> = points.iter().map(|&[x, y]| [x, y, 0.]).collect();
    curve::chord(&xyz, false).map_err(input)
}

/// A measured box as center [out, up] and size in opening widths.
fn measured(frame: &Frame, rect: [f64; 4]) -> Result<(DVec2, DVec2, Value), Error> {
    let (at, size) = bounds(rect)?;
    let local = json!({"center": frame.local(at).to_array(), "size": (size / frame.width).to_array()});
    Ok((at, size, local))
}

pub(in crate::domain::face) fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let (frame, contour) = Frame::fit(&Contour {
        recess: None,
        upper: args.json("upper")?,
        lower: args.json("lower")?,
    })?;
    let t = json!({"upper": chord(&contour.upper)?, "lower": chord(&contour.lower)?});
    let mut patch = json!({"contour": contour});
    if let Some(profile) = args.json_opt::<Profile>("profile")? {
        profile.apply(&mut patch)?;
    }
    let mut trace = json!({
        "contour": patch["contour"],
        "depth": {"socket": patch.get("socket_depth"), "corner": patch.get("corner_recess")},
    });
    let mut boxes = Vec::new();
    for part in ["iris", "pupil"] {
        if let Some(rect) = args.json_opt(part)? {
            let (at, size, local) = measured(&frame, rect)?;
            trace[part] = local;
            boxes.push((part, at, size));
        }
    }
    let glints = args
        .json_opt::<Vec<[f64; 4]>>("glints")?
        .map(|rects| {
            rects
                .into_iter()
                .map(|rect| measured(&frame, rect))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    if let Some(glints) = &glints {
        trace["glints"] = json!(glints.iter().map(|(_, _, local)| local).collect::<Vec<_>>());
    }
    let side = SIDES
        .iter()
        .find(|(_, sign)| *sign == frame.sign)
        .expect("opening side")
        .0;
    let mut out = json!({
        "trace": trace, "t": t,
        "frame": {"side": side, "center_px": frame.center.to_array(), "width_px": frame.width},
    });
    let Some(prior) = args.json_opt::<Value>("prior")? else {
        return Ok(Out::json(&out));
    };
    let data = data()?;
    let prior = data.construct(Some(&prior))?;
    let mut center = frame.center + DVec2::new(frame.sign * prior.iris_out, -prior.iris_up) * frame.width;
    let mut diameter = DVec2::new(prior.iris_width, prior.iris_height) * frame.width;
    let mut source = "prior";
    for (part, at, size) in boxes {
        if part == "iris" {
            diameter = size;
        }
        center = at;
        source = part;
        patch[format!("{part}_width")] = json!(size.x / frame.width);
        patch[format!("{part}_height")] = json!(size.y / frame.width);
        let local = frame.local(at);
        patch["iris_out"] = json!(local.x);
        patch["iris_up"] = json!(local.y);
    }
    if let Some(glints) = glints {
        let lights: Vec<_> = glints
            .into_iter()
            .map(|(pos, size, _)| {
                let p = (pos - center) * DVec2::new(2., -2.) / diameter;
                let r = size / diameter;
                Glint {
                    x: p.x,
                    y: p.y,
                    rx: r.x,
                    ry: r.y,
                }
            })
            .collect();
        patch["glints"] = json!(lights);
    }
    let mut design = json!(prior);
    crate::recipe::replay::merge(&mut design, &patch);
    let resolved = json!(data.resolve(Some(&design))?);
    let (observed, inherited): (Vec<_>, Vec<_>) = resolved
        .as_object()
        .expect("eye design")
        .keys()
        .partition(|name| patch.get(name).is_some());
    out["observed"] = json!(observed);
    out["inherited"] = json!(inherited);
    out["design"] = resolved;
    out["frame"]["iris_center_px"] = json!(center.to_array());
    out["frame"]["center_source"] = json!(source);
    Ok(Out::json(&out))
}
