use super::{Geometry, Mesh, Part, Parts, from_python, input, lookup, to_python};
use kata_anatomy::cover;
use kata_connections::{Attachment, placement::Policy};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    #[serde(default)]
    connections: Vec<Value>,
    #[serde(default)]
    policy: Policy,
    cover: Option<cover::Settings>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    connections: Vec<Attachment>,
    policy: Policy,
    cover: Option<(cover::Settings, cover::Binding)>,
}

fn support<'a>(parts: &'a Parts, name: &str) -> Result<&'a Mesh, String> {
    parts.get(name).map(|p| &p.0).ok_or_else(|| {
        let given = parts.keys().map(String::as_str).collect::<Vec<_>>().join(", ");
        format!("no support {name}, which the bind names; give it as {name}=..., the supports given are: {given}")
    })
}

fn surfaces<'a>(parts: &'a Parts, settings: &cover::Settings) -> PyResult<Vec<&'a Mesh>> {
    settings
        .supports
        .iter()
        .map(|name| support(parts, name).map_err(input))
        .collect()
}

#[pyfunction]
pub(super) fn kernel_connect_bind<'py>(
    py: Python<'py>,
    driven: Geometry,
    supports: Parts,
    spec: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let Spec {
        connections,
        policy,
        cover,
    } = from_python(spec, "spec")?;
    let connections = policy
        .bind(
            &driven.0,
            &lookup(&driven.0),
            connections,
            |name| support(&supports, name),
            cover.is_some(),
        )
        .map_err(input)?;
    let cover = if let Some(settings) = cover {
        let mut binding = settings
            .bind(&driven.0, &surfaces(&supports, &settings)?)
            .map_err(input)?;
        binding.origin = None;
        Some((settings, binding))
    } else {
        None
    };
    to_python(
        py,
        &Binding {
            connections,
            policy,
            cover,
        },
    )
}

#[pyfunction(signature=(driven, supports, binding, cover=None, *, respect_stiffness=true))]
pub(super) fn kernel_connect_follow<'py>(
    py: Python<'py>,
    driven: Geometry,
    supports: Parts,
    binding: &Bound<'py, PyAny>,
    cover: Option<&Bound<'py, PyAny>>,
    respect_stiffness: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let mut saved: Binding = from_python(binding, "binding")?;
    if let Some(cover) = cover {
        let changes: serde_json::Map<String, Value> = from_python(cover, "cover")?;
        let (settings, _) = saved.cover.as_mut().ok_or_else(|| input("binding has no cover"))?;
        let mut merged = serde_json::json!(settings);
        for (key, value) in changes {
            match key.as_str() {
                "fat_m" | "patches" | "fixed" | "smooth" | "details" => merged[key] = value,
                _ => return Err(input(format!("cannot override cover.{key}"))),
            }
        }
        *settings = serde_json::from_value(merged).map_err(input)?;
    }
    let coverage = if let Some((settings, capture)) = &saved.cover {
        let (positions, report) = settings
            .solve(&driven.0, &surfaces(&supports, settings)?, capture)
            .map_err(input)?;
        Some((positions, capture.point_ids(), report))
    } else {
        None
    };
    let (out, mut report) = driven
        .deform(respect_stiffness, |mesh| {
            saved.policy.follow(
                saved.connections,
                mesh,
                &lookup(mesh),
                |name| support(&supports, name),
                coverage.as_ref().map(|(p, s, _)| (p.as_slice(), s)),
            )
        })
        .map_err(input)?;
    if let Some((_, _, notes)) = coverage {
        let mut warnings: Vec<Value> = report["warnings"].as_array().cloned().unwrap_or_default();
        if notes["bound"] == 0 {
            warnings.push("No eligible cover points. Check selection, reach and winding.".into());
        }
        for (name, counts) in notes["cut"].as_object().into_iter().flatten() {
            let [cut, points]: [usize; 2] = serde_json::from_value(counts.clone()).map_err(input)?;
            warnings.push(kata_connections::cut_since("cover", name, cut, points).into());
        }
        let conflicts = notes["conflicts"].as_array().expect("conflict IDs").len();
        if conflicts > 0 {
            warnings
                .push(format!("{conflicts} cover conflicts. Inspect lost anchors, fixed points and clearance.").into());
        }
        report["warnings"] = Value::from(warnings);
        report["cover"] = notes;
    }
    Ok((Part(out), to_python(py, &report)?))
}
