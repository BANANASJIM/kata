use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{MM_PER_M, PartTree, SemanticPath};
use kata_view::{Backend, Camera, LightingChoice, Recipe, Shape, Target};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::video::Orbit;
use crate::core::view::axes;
use crate::render::Registration;
use crate::review::{Bundle, Groups};
use crate::{Args, Error, Overrides, input, typed};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Role {
    Reference,
    Baseline,
    Candidate,
}

impl Role {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Baseline => "baseline",
            Self::Candidate => "candidate",
        }
    }
}

pub(super) use crate::review::Region;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(super) enum Sampling {
    Area(u32),
    Visible { view: usize },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    pub views: Vec<[f32; 2]>,
    pub size: [u32; 2],
    #[serde(default)]
    backend: Backend,
    lighting: Option<LightingChoice>,
    pub parts: Vec<String>,
    pub regions: BTreeMap<String, Region>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subdivision: BTreeMap<Role, crate::core::subdivision::Levels>,
    pub registration: BTreeMap<Role, Registration>,
    at: [f32; 3],
    radius: f32,
    padding_m: f32,
    pub samples: Sampling,
    pub scale_mm: f32,
    pub layers: Option<Groups>,
}

fn angles(value: &Value) -> Result<Vec<[f32; 2]>, Error> {
    let mut orbit = Orbit::default();
    if value.is_array() {
        orbit.views = Some(typed("plan.views", value)?);
    } else if value != "sphere" {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Rings {
            steps: u32,
            pitches: Vec<f32>,
        }
        let rings: Rings = typed("plan.views: give 'sphere', {steps,pitches} or [[yaw,pitch],...]", value)?;
        orbit.steps = rings.steps;
        orbit.pitches = rings.pitches;
    }
    orbit.angles()
}

#[allow(clippy::cast_possible_truncation)]
fn heads(inputs: &[(Role, PartTree)]) -> Result<Value, Error> {
    let standard = crate::measure::anatomy_standard(None)?;
    let mut registrations = json!({});
    let mut reference = None;
    for (role, tree) in inputs {
        let anatomy = crate::measure::extract(tree, "head", None, &kata_anatomy::Hints::default(), &standard)?;
        let frame = anatomy
            .scale
            .known()
            .ok_or_else(|| input(format!("cannot register {} head, supply scale and offset", role.name())))?;
        let origin = Vec3::from(frame.origin.map(|v| v as f32));
        let (at, e) = *reference.get_or_insert((origin, frame.e));
        let scale = (e / frame.e) as f32;
        registrations[role.name()] = json!({"scale":scale,"offset":(at-origin*scale).to_array()});
    }
    Ok(registrations)
}

fn frame(raw: &mut serde_json::Map<String, Value>, inputs: &[(Role, PartTree)]) -> Result<(), Error> {
    let parts: Vec<String> = typed("plan.parts", &raw["parts"])?;
    let framed = match raw.remove("framing") {
        None => &inputs[..1],
        Some(v) if v == "union" => inputs,
        _ => return Err(input("framing must be 'union' or omitted")),
    };
    if ["at", "radius", "padding_m"].iter().all(|k| raw.contains_key(*k)) {
        return Ok(());
    }
    let mut positions = Vec::new();
    for (role, tree) in framed {
        let transform: Registration = typed("registration", &raw["registration"][role.name()])?;
        positions.extend(transform.positions(tree));
    }
    let mut points = positions
        .iter()
        .filter(|(path, _)| parts.iter().any(|p| kata_view::selects(p, path)))
        .flat_map(|(_, vertices)| vertices.iter().copied());
    if points.clone().next().is_none() {
        return Err(input(
            "plan.parts selects no reference geometry, include the reference part paths",
        ));
    }
    let [lo, hi] = kata_model::bounds(&mut points).map(Vec3::from);
    let at = Vec3::from(typed::<[f32; 3]>(
        "plan.at",
        raw.entry("at").or_insert_with(|| json!(((lo + hi) * 0.5).to_array())),
    )?);
    let reach = (lo - at).abs().max((hi - at).abs()).length();
    let radius = raw
        .entry("radius")
        .or_insert(json!(reach * (1. + crate::recipe("front")?.margin)));
    let radius: f32 = typed("plan.radius", radius)?;
    raw.entry("padding_m").or_insert(json!((reach - radius).max(0.)));
    Ok(())
}

impl Plan {
    pub fn resolve(args: &Args<'_>, defaults: &Bundle, inputs: &mut [(Role, PartTree)]) -> Result<Self, Error> {
        let mut raw = args
            .json_opt::<serde_json::Map<String, Value>>("plan")?
            .unwrap_or_default();
        for key in ["views", "parts", "regions", "samples"] {
            raw.entry(key).or_insert_with(|| defaults.study[key].clone());
        }
        raw.entry("scale_mm").or_insert(json!(defaults.settings.scale_mm));
        raw.entry("size").or_insert(json!(defaults.size));
        for (arg, key) in [
            ("scale", "scale_mm"),
            ("size", "size"),
            ("backend", "backend"),
            ("layers", "layers"),
        ] {
            if let Some(v) = args.json_opt::<Value>(arg)? {
                raw.insert(key.to_owned(), v);
            }
        }
        let tuning = kata_lib::subd::Settings::default();
        if let Some(regions) = raw["regions"].as_object_mut() {
            for (name, region) in regions {
                let r = region
                    .as_object_mut()
                    .ok_or_else(|| input(format!("give regions.{name} as {{select:[...]}}")))?;
                let feature = kata_lib::subd::is_feature(name);
                r.entry("tolerance_mm")
                    .or_insert(json!(tuning.tolerance(feature) * f64::from(MM_PER_M)));
            }
        }
        raw["views"] = json!(angles(&raw["views"])?);
        if raw.get("registration").is_some_and(|v| v == "head") {
            raw["registration"] = heads(inputs)?;
        }
        let mut registrations: BTreeMap<Role, Registration> = if raw.get("registration").is_some() {
            typed("plan.registration", &raw["registration"])?
        } else {
            BTreeMap::new()
        };
        for &(role, _) in inputs.iter() {
            registrations.entry(role).or_default();
        }
        raw.insert("registration".into(), json!(registrations));
        if let Some(raw_levels) = raw.get("subdivision") {
            let levels: BTreeMap<Role, crate::core::subdivision::Levels> = typed("plan.subdivision", raw_levels)?;
            for (role, tree) in inputs.iter_mut() {
                if let Some(parts) = levels.get(role) {
                    crate::core::subdivision::apply(tree, parts)?;
                }
            }
        }
        frame(&mut raw, inputs)?;
        let plan: Self = typed("plan", &Value::Object(raw))?;
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.views.is_empty()
            || self
                .views
                .iter()
                .any(|[yaw, pitch]| !yaw.is_finite() || !(-90.0..=90.).contains(pitch))
        {
            return Err(input("give at least one finite view, pitch between -90 and 90 degrees"));
        }
        if self.size.contains(&0)
            || self.radius <= 0.
            || self.scale_mm <= 0.
            || matches!(self.samples, Sampling::Area(0))
            || self.padding_m < 0.
        {
            return Err(input(
                "use positive size, radius, scale_mm, samples and nonnegative padding_m",
            ));
        }
        if let Sampling::Visible { view } = self.samples
            && view >= self.views.len()
        {
            return Err(input("samples.view must index a plan view"));
        }
        if self.registration.values().any(|r| r.scale <= 0.) {
            return Err(input("registration.scale must be positive"));
        }
        if self.regions.is_empty()
            || self.regions.values().any(|r| {
                r.select.is_empty()
                    || r.tolerance_mm <= 0.
                    || r.bounds.is_some_and(|[a, b]| (0..3).any(|i| a[i] > b[i]))
            })
        {
            return Err(input(
                "give regions with nonempty select, positive tolerance_mm and ordered bounds",
            ));
        }
        Ok(())
    }

    pub fn includes(&self, path: &SemanticPath) -> bool {
        self.parts.iter().any(|p| kata_view::selects(p, path))
    }

    pub fn options(&self, role: Role) -> Overrides {
        Overrides {
            size: Some(self.size),
            backend: Some(self.backend),
            lighting: self.lighting.clone(),
            registration: self.registration[&role],
            include: Some(self.parts.clone()),
            ..Overrides::default()
        }
    }

    pub fn recipe(&self, view: usize, shading: Option<String>) -> Result<Recipe, Error> {
        let &[yaw, pitch] = self
            .views
            .get(view)
            .ok_or_else(|| input(format!("view {view} outside 0..{}", self.views.len())))?;
        let (direction, up) = axes(yaw, pitch);
        let at = (Vec3::from(self.at) + Vec3::from(direction) * self.padding_m).to_array();
        Ok(Recipe {
            direction,
            up,
            margin: 0.,
            clear: true,
            target: Target::Point {
                at,
                radius: self.radius,
            },
            shading,
            ..crate::recipe("front")?
        })
    }

    /// The camera every role shares in a view, whatever each has in front of it.
    pub fn camera(&self, view: usize) -> Result<Camera, Error> {
        let recipe = self.recipe(view, None)?;
        let center = Vec3::from(self.at) + Vec3::from(recipe.direction) * self.padding_m;
        let shape = Shape::Sphere {
            center,
            radius: self.radius,
        };
        let [width, height] = self.size;
        Ok(Camera::fit(&recipe, shape, self.size, [0, 0, width, height])?)
    }
}
