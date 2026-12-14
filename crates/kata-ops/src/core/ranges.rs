//! Advisory intervals on measured geometry, separate from control travel limits.
use std::collections::BTreeMap;

use kata_kernel::spec::{Measure, measure};
use kata_model::{JSON_TY, OpSpec, Param, PartTree, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::measure::{anatomy_standard, conform, extract, face_rig};
use crate::spec::{CHARACTER, op, param};
use crate::{Error, input};

pub const GUIDE: Param = param(
    "guide",
    "JSON object (file in CLI) with optional name, style (anatomy distribution), profile (conform body), measures \
     (extra deform measures), rig (face_rig), and bands keyed by returned measure ID: {unit, best: [low, high], \
     source, optional sample: [p10,p50,p90] and n}. Best overrides the statistical interval. See range_guide",
)
.of(Ty::Object("RangeGuide"))
.optional();

pub const RANGES: OpSpec = op(
    "range_guide",
    "Locate current head anatomy, body proportions (with profile), neutral face and deform measures in preferred \
     intervals. None uses pooled anatomy. Position is 0 at low, 1 at high and continues outside. Drift is signed \
     distance from the nearest boundary when outside. Unknown means missing evidence, unrated means no interval",
    &[CHARACTER, GUIDE],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "bundled_data"])
.examples(&["report = kata.range_guide(character, {'profile': 'female'})\nprint(report['outside'])"]);

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Guide {
    name: String,
    profile: Option<String>,
    style: Option<String>,
    bands: BTreeMap<String, Band>,
    measures: BTreeMap<String, Measure>,
    rig: Option<kata_face::Rig>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Band {
    unit: String,
    best: [f64; 2],
    source: String,
    sample: Option<[f64; 3]>,
    n: Option<u32>,
}

#[derive(Default, Serialize)]
struct Report {
    items: BTreeMap<String, Value>,
    outside: Vec<String>,
    unknown: Vec<String>,
    unrated: Vec<String>,
}

impl Report {
    fn add(
        &mut self,
        guide: &Guide,
        key: String,
        unit: &str,
        value: Option<f64>,
        fallback: Option<&Band>,
    ) -> Result<(), Error> {
        let band = guide.bands.get(&key).or(fallback);
        let value = value.filter(|v| v.is_finite());
        let mut item = json!({"unit": unit, "value": value, "band": band});
        if let Some(band) = band {
            let [low, high] = band.best;
            if band.unit != unit || low > high || band.sample.is_some_and(|s| !s.is_sorted()) {
                return Err(input(format!(
                    "{key}: give unit {unit} and ordered best and sample intervals"
                )));
            }
        }
        item["status"] = json!(match (value, band) {
            (None, _) => {
                self.unknown.push(key.clone());
                "unknown"
            }
            (_, None) => {
                self.unrated.push(key.clone());
                "unrated"
            }
            (Some(v), Some(band)) => {
                let [low, high] = band.best;
                item["position"] = json!((high > low).then(|| (v - low) / (high - low)));
                item["drift"] = json!(v - v.clamp(low, high));
                if (low..=high).contains(&v) {
                    "within"
                } else {
                    self.outside.push(key.clone());
                    if v < low { "below" } else { "above" }
                }
            }
        });
        self.items.insert(key, item);
        Ok(())
    }

    fn anatomy(&mut self, tree: &PartTree, guide: &Guide) -> Result<(), Error> {
        let standard = anatomy_standard(None)?;
        let head = &standard.targets["head"];
        let bands = &head.bands;
        let dist = match &guide.style {
            None => &bands.pooled,
            Some(style) => bands
                .styles
                .get(style)
                .ok_or_else(|| input(format!("unknown anatomy style {style}, see anatomy_standard")))?,
        };
        let found = extract(tree, "head", None, &kata_anatomy::Hints::default(), &standard).ok();
        for (name, spec) in &head.metrics {
            let value = found
                .as_ref()
                .and_then(|r| r.metrics.get(name)?.known())
                .map(|m| m.value);
            let band = dist.metrics.get(name).map(|&sample| Band {
                unit: spec.unit.clone(),
                best: [sample[0], sample[2]],
                source: format!("anatomy P10-P90, {}", guide.style.as_deref().unwrap_or("pooled")),
                sample: Some(sample),
                n: Some(dist.n),
            });
            self.add(guide, name.clone(), &spec.unit, value, band.as_ref())?;
        }
        if let Some(profile) = &guide.profile {
            for item in conform(tree, profile, None)?
                .items
                .into_iter()
                .filter(|i| i.family == "proportion")
            {
                let unit = serde_json::from_value::<String>(json!(item.unit)).map_err(input)?;
                let band = item.band[0].zip(item.band[1]).map(|bounds| Band {
                    unit: unit.clone(),
                    best: bounds.into(),
                    source: format!("conform {profile}"),
                    sample: None,
                    n: None,
                });
                self.add(guide, format!("body.{}", item.id), &unit, item.value, band.as_ref())?;
            }
        }
        Ok(())
    }

    fn features(&mut self, tree: &PartTree, guide: &Guide) -> Result<(), Error> {
        let rig = face_rig(guide.rig.clone())?;
        let positions = kata_kernel::evaluate(tree);
        let mut starts = BTreeMap::new();
        for name in &rig.measured {
            let Some(feature) = rig.features.get(name) else {
                return Err(input(format!("rig lacks measured feature {name}")));
            };
            let mut local = rig.clone();
            local
                .features
                .retain(|k, _| k == name || Some(k) == feature.frame.as_ref());
            local.measured = vec![name.clone()];
            local.spans.clear();
            let result = kata_face::measure(&local, tree, &positions).ok();
            let m = result.as_ref().map(|found| &found.features[name]);
            if let Some(m) = m {
                starts.insert(name.clone(), glam::Vec3::from(m.start));
            }
            for (field, value) in [
                ("width", m.map(|x| x.width)),
                ("height", m.map(|x| x.height)),
                ("tilt", m.map(|x| x.tilt)),
                ("opening", m.and_then(|x| x.opening)),
            ] {
                if field == "opening" && feature.marks.len() < 2 {
                    continue;
                }
                self.add(
                    guide,
                    format!("face.{name}.{field}"),
                    if field == "tilt" { "deg" } else { "m" },
                    value.map(f64::from),
                    None,
                )?;
            }
        }
        for (name, [a, b]) in &rig.spans {
            let value = starts.get(a).zip(starts.get(b)).map(|(a, b)| f64::from(a.distance(*b)));
            self.add(guide, format!("face.{name}"), "m", value, None)?;
        }
        Ok(())
    }
}

pub fn ranges(tree: &PartTree, guide: &Guide) -> Result<Value, Error> {
    let mut report = Report::default();
    report.anatomy(tree, guide)?;
    report.features(tree, guide)?;
    let set = crate::reshape::control_set(None)?;
    for (prefix, measures) in [("deform", &set.measures), ("extra", &guide.measures)] {
        for (name, spec) in measures {
            let value = measure(tree, &tree.mapping.bones, spec).ok().map(f64::from);
            let unit = if matches!(spec, Measure::Tilt(_)) { "deg" } else { "m" };
            report.add(guide, format!("{prefix}.{name}"), unit, value, None)?;
        }
    }
    if let Some(key) = guide.bands.keys().find(|k| !report.items.contains_key(*k)) {
        return Err(input(format!(
            "no measure {key}, call range_guide without bands to list available measures"
        )));
    }
    let mut data = json!(report);
    data["name"] = json!(guide.name);
    Ok(data)
}

pub(crate) fn run_range_guide(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let guide = args.json_opt("guide")?.unwrap_or_default();
    crate::ranges::ranges(args.character("character")?, &guide).map(|data| crate::Out::json(&data))
}
