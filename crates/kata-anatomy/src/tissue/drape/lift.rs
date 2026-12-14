//! Combine lift profiles at material sites before the membrane solve.
use super::{BTreeMap, Drape, Write, floats, ids};

pub(super) struct Lift {
    pub values: BTreeMap<String, f64>,
    weights: Vec<f64>,
    terms: Vec<[usize; 2]>,
    ends: Vec<usize>,
}

impl Lift {
    pub fn send(&self, out: &mut impl Write) -> std::io::Result<()> {
        ids(out, [self.ends.len(), self.terms.len(), self.weights.len()])?;
        ids(out, self.ends.iter().copied())?;
        ids(out, self.terms.iter().flatten().copied())?;
        floats(out, self.weights.iter().copied())
    }
}

pub(super) fn resolve(drape: &Drape, names: &[String]) -> Result<Lift, String> {
    let mut values = BTreeMap::new();
    let mut weights = Vec::new();
    let mut columns = BTreeMap::<_, Vec<_>>::new();
    for (index, (name, band)) in drape.bands.iter().enumerate() {
        let count = band.path.len();
        let start = weights.len();
        let gains = band.lift_weights.clone().unwrap_or_else(|| vec![1.; count]);
        weights.extend(gains.iter().map(|w| w * band.lift_m));
        if !band.anchor {
            columns.insert(name, vec![(index, gains)]);
        }
        for (profile, row) in &band.profiles {
            if drape.bands.contains_key(profile) {
                return Err(format!("profile {profile} conflicts with a band name"));
            }
            if band.anchor || row.len() != count {
                return Err(format!("{name} needs one {profile} gain per site on a non-anchor band"));
            }
            let value = *drape.values_m.get(profile).unwrap_or(&0.);
            values.insert(profile.clone(), value);
            for (lift, gain) in weights[start..].iter_mut().zip(row) {
                *lift += value * gain;
            }
            columns.entry(profile).or_default().push((index, row.clone()));
        }
    }
    if let Some(name) = drape.values_m.keys().find(|key| !values.contains_key(*key)) {
        return Err(format!("unknown lift profile {name}"));
    }
    // The prefix contains the actual offsets. Each requested derivative needs only its participating bands.
    let mut terms = Vec::new();
    let mut ends = Vec::new();
    for name in names {
        let column = columns
            .get(name)
            .ok_or_else(|| format!("expected a support band with lift or a profile, got {name}"))?;
        for (index, row) in column {
            terms.push([*index, weights.len()]);
            weights.extend(row);
        }
        ends.push(terms.len());
    }
    Ok(Lift {
        values,
        weights,
        terms,
        ends,
    })
}
