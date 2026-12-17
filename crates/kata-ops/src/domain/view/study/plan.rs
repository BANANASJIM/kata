use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{MM_PER_M, PartTree, SemanticPath};
use kata_view::{Backend, Camera, LightingChoice, ShadingChoice};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::video::Orbit;
use crate::core::view::{Subject, View, cameras, points};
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
    pub views: Vec<Camera>,
    pub size: [u32; 2],
    #[serde(default)]
    backend: Backend,
    lighting: Option<LightingChoice>,
    shading: Option<ShadingChoice>,
    pub parts: Vec<String>,
    pub regions: BTreeMap<String, Region>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subdivision: BTreeMap<Role, crate::core::subdivision::Levels>,
    pub registration: BTreeMap<Role, Registration>,
    pub samples: Sampling,
    pub scale_mm: f32,
    pub layers: Option<Groups>,
}

fn views(value: &Value) -> Result<Vec<View>, Error> {
    if let Value::Array(views) = value {
        return views.iter().map(View::read).collect();
    }
    let orbit: Orbit = if value == "sphere" {
        Orbit::default()
    } else {
        typed(
            "plan.views: give 'sphere', {steps, pitches} or a list of cameras",
            value,
        )?
    };
    Ok(orbit.sides()?.into_iter().map(View::side).collect())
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

/// What `[yaw, pitch]` frames: the selected parts of the reference, or of every input.
fn subject(raw: &serde_json::Map<String, Value>, inputs: &[(Role, PartTree)]) -> Result<Subject, Error> {
    let parts: Vec<String> = typed("plan.parts", &raw["parts"])?;
    let mut held = Vec::new();
    for (role, tree) in inputs {
        let transform: Registration = typed("registration", &raw["registration"][role.name()])?;
        held.extend(points(&transform.positions(tree), |path| {
            parts.iter().any(|p| kata_view::selects(p, path))
        }));
    }
    if held.is_empty() {
        return Err(input(
            "plan.parts selects no reference geometry, include the reference part paths",
        ));
    }
    Subject::part(&held, held.clone())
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
            ("views", "views"),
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
        let framed = match raw.remove("framing") {
            None => &inputs[..1],
            Some(v) if v == "union" => &inputs[..],
            _ => return Err(input("framing must be 'union' or omitted")),
        };
        let size = typed("plan.size", &raw["size"])?;
        raw["views"] = json!(cameras(&views(&raw["views"])?, || subject(&raw, framed), size)?);
        let plan: Self = typed("plan", &Value::Object(raw))?;
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.views.is_empty() {
            return Err(input("give at least one view"));
        }
        if self.size.contains(&0) || self.scale_mm <= 0. || matches!(self.samples, Sampling::Area(0)) {
            return Err(input("use positive size, scale_mm and samples"));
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
            shading: self.shading.clone(),
            registration: self.registration[&role],
            include: Some(self.parts.clone()),
            ..Overrides::default()
        }
    }

    /// The camera every role shares in a view, whatever each has in front of it.
    pub fn camera(&self, view: usize) -> Result<Camera, Error> {
        let camera = self.views.get(view).copied();
        camera.ok_or_else(|| input(format!("view {view} outside 0..{}", self.views.len())))
    }
}
