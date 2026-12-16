//! Reading a view: a name, angles, or any camera fields over another view.
use glam::{Quat, Vec3};
use kata_view::{Projection, Recipe, Target};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::core::render::Bundle;
use crate::{Error, Problem, RECIPES, bundled, parse, typed};

const CALL: &str = r#"kata.render(character, {"direction": [30, -10], "at": [0, 1.4, 0.1], "radius": 0.1})"#;

pub fn recipe(name: &str) -> Result<Recipe, Error> {
    let mut bundle: Bundle = bundled("bundled recipes", RECIPES)?;
    bundle.recipes.remove(name).ok_or_else(|| {
        let known: Vec<_> = bundle.recipes.keys().map(String::as_str).collect();
        let message = format!(
            "no recipe {name}; bundled: {}; or give [yaw, pitch] in degrees or a recipe value",
            known.join(", ")
        );
        Error::unknown("unknown_name", name, known, message)
    })
}

/// The direction toward the camera and its up, for yaw from +Z toward +X and pitch above the horizon.
#[must_use]
pub fn axes(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3]) {
    // Rotate up as well, including at the poles.
    let rotation = Quat::from_rotation_y(yaw.to_radians()) * Quat::from_rotation_x(-pitch.to_radians());
    ((rotation * Vec3::Z).to_array(), (rotation * Vec3::Y).to_array())
}

/// A direction toward the camera as [x, y, z], or as [yaw, pitch] in degrees, which also gives up.
pub fn sight(direction: &[f32]) -> Result<([f32; 3], Option<[f32; 3]>), Error> {
    match *direction {
        [yaw, pitch] if (-90.0..=90.0).contains(&pitch) => {
            let (direction, up) = axes(yaw, pitch);
            Ok((direction, Some(up)))
        }
        [x, y, z] => Ok(([x, y, z], None)),
        _ => Err(Error::Input(
            "direction: give [yaw, pitch] in degrees with pitch from -90 to 90, or [x, y, z] toward the camera".into(),
        )),
    }
}

/// The up that keeps +Y upright, or that of the pole when looking straight down or up.
fn upright([x, y, z]: [f32; 3]) -> [f32; 3] {
    if x == 0. && z == 0. {
        axes(0., y.signum() * 90.).1
    } else {
        [0., 1., 0.]
    }
}

/// Frame a part or a point over what the view framed. A point without a radius keeps the scale.
pub fn aim(view: &mut Recipe, part: Option<&str>, at: Option<[f32; 3]>, radius: Option<f32>) -> Result<(), Error> {
    if part.is_some() && (at.is_some() || radius.is_some()) {
        return Err(Error::Input("give part or at, not both; zoom enlarges a part".into()));
    }
    if let Some(part) = part {
        view.frame(Target::Part(parse(part)?));
    }
    view.at = at.or(view.at);
    if let Some(radius) = radius {
        let center = match view.target {
            Target::Point { at, .. } => view.at.or(Some(at)),
            _ => view.at,
        };
        let at = center.ok_or_else(|| Error::Input("radius needs at, the point to look at; zoom needs none".into()))?;
        view.frame(Target::Point { at, radius });
    }
    Ok(())
}

/// Every problem of one view, gathered so one error can list them all.
#[derive(Default)]
struct Problems(Vec<String>);

impl Problems {
    fn keep<T>(&mut self, result: Result<T, Error>) -> Option<T> {
        result.map_err(|error| self.0.push(error.to_string())).ok()
    }

    fn take<T: DeserializeOwned>(&mut self, fields: &mut Map<String, Value>, key: &str) -> Option<T> {
        let value = fields.remove(key)?;
        self.keep(typed(key, &value))
    }

    fn require(&mut self, ok: bool, message: &str) {
        if !ok {
            self.0.push(message.to_owned());
        }
    }

    fn finish(self, view: Recipe, given: &Value) -> Result<Recipe, Error> {
        if self.0.is_empty() {
            return Ok(view);
        }
        Err(Error::Problem(Box::new(Problem {
            code: "invalid_input",
            message: format!("view: {}. A valid call: {CALL}", self.0.join("; ")),
            target: Some("view".into()),
            actual: Some(given.clone()),
            suggestion: Some(CALL.into()),
            ..Problem::default()
        })))
    }
}

/// A view from a bundled name, [yaw, pitch], or fields over a `base` view, which is the bundled default when left out.
pub fn recipe_arg(given: &Value) -> Result<Recipe, Error> {
    let mut fields = match given {
        Value::String(name) => return recipe(name),
        Value::Object(fields) => fields.clone(),
        angles => Map::from_iter([("direction".to_owned(), angles.clone())]),
    };
    let mut view = match fields.remove("base") {
        Some(base) => recipe_arg(&base)?,
        None => bundled::<Bundle>("bundled recipes", RECIPES)?.default,
    };
    let mut problems = Problems::default();
    // A near plane placed by hand asks for its cut.
    view.clear &= !fields.contains_key("near");
    let direction: Option<Vec<f32>> = problems.take(&mut fields, "direction");
    let turn: Option<[f32; 2]> = problems.take(&mut fields, "turn");
    let zoom: Option<f32> = problems.take(&mut fields, "zoom");
    let part: Option<String> = problems.take(&mut fields, "part");
    let at: Option<[f32; 3]> = problems.take(&mut fields, "at");
    let radius: Option<f32> = problems.take(&mut fields, "radius");

    if let Some((direction, up)) = direction.and_then(|direction| problems.keep(sight(&direction))) {
        view.direction = direction;
        view.up = up.unwrap_or_else(|| upright(direction));
    }
    if let Some(target) = problems.take(&mut fields, "target") {
        problems.require(
            part.is_none() && radius.is_none(),
            "give target, or part, or at with radius",
        );
        view.frame(target);
    }
    let highlight = std::mem::take(&mut view.highlight);
    let mut merged = json!(view);
    let mut known = None;
    for (key, value) in fields {
        let before = merged.clone();
        merged[&key] = value;
        if let Err(error) = typed::<Recipe>(&key, &merged) {
            let message = error.to_string();
            let (problem, names) = message.split_once(", expected one of ").unwrap_or((&message, ""));
            problems.0.push(problem.to_owned());
            known = (!names.is_empty()).then(|| names.to_owned()).or(known);
            merged = before;
        }
    }
    view = typed("view", &merged)?;
    if view.highlight.is_empty() {
        view.highlight = highlight;
    }
    problems.keep(aim(&mut view, part.as_deref(), at, radius));
    if let Some([yaw, pitch]) = turn
        && let Ok([forward, right, up]) = view.axes()
    {
        let rotation = Quat::from_rotation_y(yaw.to_radians()) * Quat::from_axis_angle(right, -pitch.to_radians());
        view.direction = (rotation * -forward).to_array();
        view.up = (rotation * up).to_array();
    }
    view.zoom *= zoom.unwrap_or(1.);
    problems.keep(view.axes().map_err(Error::from));
    problems.require(view.zoom > 0., "zoom: give a factor above 0");
    problems.require(view.margin > -1., "margin: give a fraction above -1");
    problems.require(view.near >= 0., "near: give meters from the camera, not below 0");
    if let Projection::Perspective { fov } = view.projection {
        problems.require(
            0. < fov && fov < 180.,
            "projection: give a fov between 0 and 180 degrees",
        );
    }
    if let Target::Point { radius, .. } = view.target {
        problems.require(radius > 0., "radius: give meters above 0");
    }
    if let Some(names) = known {
        problems
            .0
            .push(format!("fields: `base`, `turn`, `part`, `radius`, {names}"));
    }
    problems.finish(view, given)
}
