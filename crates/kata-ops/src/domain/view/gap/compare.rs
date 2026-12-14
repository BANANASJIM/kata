use std::collections::BTreeMap;

use kata_anatomy::{CurveKind, Standard};
use kata_model::PartTree;
use serde_json::{Value, json};

use super::field::{self, Fields, KEYS};
use super::section::{self, ROLES};
use super::settings::{Settings, Window};
use super::shell::Shell;
use crate::{Error, input};

/// Shells on shared rays and sections: reference, candidate and optionally the baseline round.
pub(super) struct Gap<'a> {
    pub settings: &'a Settings,
    pub trees: Vec<&'a PartTree>,
    pub shells: Vec<Shell>,
    pub fields: Vec<Fields>,
}

fn count(flags: impl Iterator<Item = bool>) -> usize {
    flags.filter(|&f| f).count()
}

impl<'a> Gap<'a> {
    pub fn new(settings: &'a Settings, trees: Vec<&'a PartTree>, shells: Vec<Shell>) -> Result<Self, Error> {
        let fields = field::fields(&shells);
        if !fields[0][0].iter().any(|z| z.is_finite()) {
            return Err(input(
                "no shared frontal skin; check part selection, facing, winding and anatomy hints",
            ));
        }
        Ok(Self {
            settings,
            trees,
            shells,
            fields,
        })
    }

    /// What every role shows at one pixel, with its source triangle.
    pub fn probe(&self, index: usize) -> Value {
        let grid = self.settings.grid;
        let [x, t] = grid.center(index);
        let mut result = json!({"pixel": [index % grid.width, index / grid.width], "x": x, "t": t});
        for (i, role) in ROLES.iter().enumerate().take(self.shells.len()) {
            let mut item = json!({"anchor": self.shells[i].anchor(self.trees[i], index)});
            for (key, values) in KEYS.iter().zip(&self.fields[i]) {
                item[key] = json!(values[index]);
            }
            result[role] = item;
        }
        result["delta"] = json!(
            KEYS.iter()
                .enumerate()
                .map(|(k, key)| ((*key).to_owned(), self.fields[1][k][index] - self.fields[0][k][index]))
                .collect::<BTreeMap<_, _>>()
        );
        result
    }

    fn regions(&self) -> Value {
        let grid = self.settings.grid;
        let centres: Vec<[f64; 2]> = (0..grid.len()).map(|i| grid.center(i)).collect();
        let mut windows: Vec<(String, &Window, Option<f64>)> = Vec::new();
        for (name, window) in &self.settings.windows {
            windows.push((name.clone(), window, None));
            if self.settings.sided.contains(name) {
                windows.push((format!("{name}.L"), window, Some(1.0)));
                windows.push((format!("{name}.R"), window, Some(-1.0)));
            }
        }
        let mut regions = serde_json::Map::new();
        for (name, window, side) in &windows {
            let mask = field::mask(&centres, window, *side);
            let mut region = serde_json::Map::new();
            for (k, key) in KEYS.iter().enumerate() {
                let values: Vec<&Vec<f64>> = self.fields.iter().map(|f| &f[k]).collect();
                region.insert((*key).to_owned(), field::stats(&values, &mask));
            }
            let valid = |s: &Shell, i: usize| mask[i] && s.valid[i];
            region.insert(
                "valid_pixels".into(),
                json!(
                    ROLES
                        .iter()
                        .zip(&self.shells)
                        .map(|(role, s)| ((*role).to_owned(), count((0..mask.len()).map(|i| valid(s, i)))))
                        .collect::<BTreeMap<_, _>>()
                ),
            );
            if let [reference, candidate, baseline] = &self.shells[..] {
                let rays = |keep: &dyn Fn(usize) -> bool| count((0..mask.len()).filter(|&i| mask[i]).map(keep));
                region.insert(
                    "lost_rays".into(),
                    json!(rays(&|i| reference.valid[i]
                        && baseline.valid[i]
                        && !candidate.valid[i])),
                );
                region.insert(
                    "gained_rays".into(),
                    json!(rays(&|i| reference.valid[i]
                        && !baseline.valid[i]
                        && candidate.valid[i])),
                );
            }
            regions.insert(name.clone(), Value::Object(region));
        }
        Value::Object(regions)
    }

    pub fn report(&self, standard: &Standard, points: &[[f64; 2]]) -> Result<Value, Error> {
        let Some(CurveKind::Profile(profile)) = standard.targets["head"].curves.get("profile").map(|c| &c.kind) else {
            return Err(input("the anatomy standard has no head profile"));
        };
        let grid = self.settings.grid;
        let patch = 2 * self.settings.hotspots.radius + 1;
        let readings = points
            .iter()
            .map(|&[x, t]| {
                grid.cell(x, t)
                    .map(|i| self.probe(i))
                    .ok_or_else(|| input(format!("outside the face grid: x={x}, t={t}; see report grid")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({
            "units": {
                "positions": "E in point, source units in position",
                "patch_delta": format!("mean signed delta over {patch}x{patch} px around pixel, minimum {} valid samples", self.settings.hotspots.min_samples),
                "curve": "reference and delta in %E at t in E, slope_deg at the centre of each window of stations. Null marks missing stations.",
                "landmark": "XYZ in E, delta in %E. Rim extrema can slide along the boundary.",
                "z": "%E, positive towards viewer",
                "openings": "%E. Centre averages the two rim crossings at the cut.",
                "normal": "broad normal error, deg",
                "ripple": "normal midpoint deviation, deg",
                "turn": "normal swing, deg",
                "delta": "candidate minus reference, landmark XYZ and curve displacements in %E",
                "change_mae": "candidate MAE minus baseline MAE on common support",
            },
            "grid": {"width": grid.width, "height": grid.height, "pixels_per_e": grid.pixels_per_e, "top_t": grid.top,
                "left_x": -super::grid::float(grid.width) / (2.0 * grid.pixels_per_e)},
            "registration": ROLES.iter().zip(&self.shells).map(|(r, s)| ((*r).to_owned(), s.registration())).collect::<BTreeMap<_, _>>(),
            "windows": self.settings.windows,
            "regions": self.regions(),
            "landmarks": section::landmarks(&self.shells),
            "openings": section::openings(&self.shells, self.settings),
            "curves": section::curves(&self.shells, self.settings, [profile.from, profile.to]),
            "hotspots": self.hotspots(),
            "probes": readings,
        }))
    }
}
