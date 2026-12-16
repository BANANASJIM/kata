//! Reading a view: a name, angles, or any camera fields over another view.
use glam::{Quat, Vec3};
use kata_view::{Projection, Recipe, Target};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::core::render::Bundle;
use crate::{Error, Problem, RECIPES, bundled, parse, typed};

const CALL: &str = r#"kata.render(character, {"direction": [30, -10], "at": [0, 1.4, 0.1], "radius": 0.1})"#;

const PROJECTION: &str =
    r#"projection: give "orthographic" or {"perspective": {"fov": 30}}, fov in degrees between 0 and 180"#;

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
fn aim(view: &mut Recipe, part: Option<&str>, at: Option<[f32; 3]>, radius: Option<f32>) -> Result<(), Error> {
    if part.is_some() && at.is_some() {
        return Err(Error::Input("give part or at, not both".into()));
    }
    if part.is_some() && radius.is_some() {
        return Err(Error::Input(
            "radius frames a point, not a part; enlarge a part with zoom".into(),
        ));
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

/// Every problem of one view and its bases, gathered so one error can list them all.
#[derive(Default)]
struct Problems(Vec<Error>);

impl Problems {
    fn keep<T>(&mut self, result: Result<T, Error>) -> Option<T> {
        result.map_err(|error| self.0.push(error)).ok()
    }

    fn take<T: DeserializeOwned>(&mut self, fields: &mut Map<String, Value>, key: &str) -> Option<T> {
        let value = fields.remove(key)?;
        self.keep(typed(key, &value))
    }

    fn require(&mut self, ok: bool, message: &str) {
        if !ok {
            self.0.push(Error::Input(message.to_owned()));
        }
    }

    fn finish(mut self, view: Recipe, given: &Value) -> Result<Recipe, Error> {
        match self.0.as_slice() {
            [] => return Ok(view),
            [Error::Problem(one)] if one.code == "unknown_name" => return Err(self.0.remove(0)),
            _ => (),
        }
        let mut listed: Vec<String> = Vec::new();
        for message in self.0.iter().map(ToString::to_string) {
            // A view repeats what its base has wrong.
            if !listed.contains(&message) {
                listed.push(message);
            }
        }
        Err(Error::Problem(Box::new(Problem {
            code: "invalid_input",
            message: format!("view: {}. A valid call: {CALL}", listed.join("; ")),
            target: Some("view".into()),
            actual: Some(given.clone()),
            suggestion: Some(CALL.into()),
            ..Problem::default()
        })))
    }
}

/// A view from a bundled name, [yaw, pitch], or fields over a `base` view, which is the bundled default when left out.
pub fn recipe_arg(given: &Value) -> Result<Recipe, Error> {
    let default = bundled::<Bundle>("bundled recipes", RECIPES)?.default;
    let mut problems = Problems::default();
    let view = read(given, default, &mut problems);
    problems.finish(view, given)
}

/// A view with part, at and radius given beside it. They frame anew over the view. A zoom named in a partial view is
/// for the new frame, while one in a whole recipe went with the old.
pub fn framed(given: &Value, part: Option<&str>, at: Option<[f32; 3]>, radius: Option<f32>) -> Result<Recipe, Error> {
    let mut over = Map::new();
    for (key, value) in [("part", json!(part)), ("at", json!(at)), ("radius", json!(radius))] {
        if !value.is_null() {
            over.insert(key.into(), value);
        }
    }
    if over.is_empty() {
        return recipe_arg(given);
    }
    let mut base = given.clone();
    if typed::<Recipe>("recipe", given).is_err()
        && let Some(zoom) = base.as_object_mut().and_then(|fields| fields.remove("zoom"))
    {
        over.insert("zoom".into(), zoom);
    }
    over.insert("base".into(), base);
    recipe_arg(&Value::Object(over))
}

fn read(given: &Value, default: Recipe, problems: &mut Problems) -> Recipe {
    let mut fields = match given {
        Value::String(name) => return problems.keep(recipe(name)).unwrap_or(default),
        Value::Object(fields) => fields.clone(),
        angles => Map::from_iter([("direction".to_owned(), angles.clone())]),
    };
    let mut view = match fields.remove("base") {
        Some(base) => read(&base, default, problems),
        None => default,
    };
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
    if let Some(projection) = fields.remove("projection") {
        match typed("projection", &projection) {
            Ok(Projection::Perspective { fov }) if !(0. < fov && fov < 180.) => problems.require(false, PROJECTION),
            Ok(projection) => view.projection = projection,
            Err(_) => problems.require(false, PROJECTION),
        }
    }
    if let Some(target) = problems.take(&mut fields, "target") {
        problems.require(
            part.is_none() && radius.is_none(),
            "give target, or part, or at with radius",
        );
        view.frame(target);
    }
    view = replace(view, fields, problems);
    problems.keep(aim(&mut view, part.as_deref(), at, radius));
    if let Some([yaw, pitch]) = turn
        && let Ok([forward, right, up]) = view.axes()
    {
        let rotation = Quat::from_rotation_y(yaw.to_radians()) * Quat::from_axis_angle(right, -pitch.to_radians());
        view.direction = (rotation * -forward).to_array();
        view.up = (rotation * up).to_array();
    }
    let zoom = zoom.unwrap_or(1.);
    view.zoom *= zoom;
    problems.keep(view.axes().map_err(Error::from));
    problems.require(zoom > 0., "zoom: give a factor above 0");
    problems.require(view.margin > -1., "margin: give a fraction above -1");
    problems.require(view.near >= 0., "near: give meters from the camera, not below 0");
    if let Target::Point { radius, .. } = view.target {
        problems.require(radius > 0., "radius: give meters above 0");
    }
    view
}

/// Put the remaining fields over the view, each on its own, so one bad field does not hide another.
fn replace(mut view: Recipe, fields: Map<String, Value>, problems: &mut Problems) -> Recipe {
    let mut known = None;
    for (key, value) in fields {
        // Marks stay out of a recipe's JSON.
        let marks = std::mem::take(&mut view.highlight);
        let mut merged = json!(view);
        merged[&key] = value;
        match typed::<Recipe>(&key, &merged) {
            Ok(changed) => view = changed,
            Err(error) => {
                let message = error.to_string();
                let (problem, names) = message.split_once(", expected one of ").unwrap_or((&message, ""));
                problems.0.push(Error::Input(problem.to_owned()));
                known = (!names.is_empty()).then(|| names.to_owned()).or(known);
            }
        }
        if key != "highlight" {
            view.highlight = marks;
        }
    }
    if let Some(names) = known {
        let fields = format!("fields: `base`, `turn`, `part`, `radius`, {names}");
        problems.0.push(Error::Input(fields));
    }
    view
}
