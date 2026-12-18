//! How much of a support's motion a connection passes on, at rest and in each inherited morph.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// One share for every point, or one per stable point ID as (ID, share) pairs sorted by ID.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Amount {
    One(f32),
    Each(Vec<(u64, f32)>),
}

/// The support morphs a connection rebuilds on the driven part.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Inherit {
    All(bool),
    Named(BTreeMap<String, Amount>),
}

/// Where a follow evaluates the supports: at rest, or with one named morph applied.
#[derive(Clone, Copy)]
pub enum Channel<'a> {
    Rest,
    Morph(&'a str),
}

fn share(value: f64) -> Result<f32, String> {
    #[allow(clippy::cast_possible_truncation)]
    let share = value as f32;
    if (0.0..=1.).contains(&share) {
        Ok(share)
    } else {
        Err(format!("follow amounts lie in [0, 1], got {value}"))
    }
}

impl Amount {
    /// A number, or a list with one number per selected point ID.
    pub fn parse(value: &Value, ids: &[u64]) -> Result<Self, String> {
        if let Some(w) = value.as_f64() {
            return share(w).map(Self::One);
        }
        let list = value
            .as_array()
            .filter(|list| list.len() == ids.len())
            .ok_or("give one follow amount, or a list with one amount per point ID")?;
        let mut each = ids
            .iter()
            .zip(list)
            .map(|(&id, w)| Ok((id, share(w.as_f64().ok_or("follow amounts are numbers")?)?)))
            .collect::<Result<Vec<_>, String>>()?;
        each.sort_unstable_by_key(|&(id, _)| id);
        Ok(Self::Each(each))
    }

    #[must_use]
    pub fn at(&self, id: u64) -> f32 {
        match self {
            Self::One(w) => *w,
            Self::Each(each) => each[each.binary_search_by_key(&id, |&(i, _)| i).expect("a share per point")].1,
        }
    }

    pub(crate) fn keep(&mut self, ids: &[u64]) {
        if let Self::Each(each) = self {
            each.retain(|(id, _)| ids.contains(id));
        }
    }
}

impl Inherit {
    /// `true` for every support morph, a list of names, or names with their follow amounts.
    pub fn parse(value: &Value, ids: &[u64]) -> Result<Self, String> {
        match value {
            Value::Bool(true) => Ok(Self::All(true)),
            Value::Array(names) => names
                .iter()
                .map(|n| Ok((n.as_str().ok_or("morph names are strings")?.to_owned(), Amount::One(1.))))
                .collect::<Result<_, String>>()
                .map(Self::Named),
            Value::Object(named) => named
                .iter()
                .map(|(name, w)| Ok((name.clone(), Amount::parse(w, ids)?)))
                .collect::<Result<_, String>>()
                .map(Self::Named),
            _ => Err("morphs is true, a list of support morph names, or names with follow amounts".into()),
        }
    }

    /// This connection's share of the named morph, if it inherits it.
    #[must_use]
    pub fn share(&self, name: &str, id: u64) -> Option<f32> {
        match self {
            Self::All(all) => all.then_some(1.),
            Self::Named(named) => named.get(name).map(|w| w.at(id)),
        }
    }

    /// The names it inherits from a support that has `available`.
    pub fn names<'a>(&'a self, available: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
        match self {
            Self::All(_) => available.collect(),
            Self::Named(named) => named.keys().map(String::as_str).collect(),
        }
    }

    pub(crate) fn keep(&mut self, ids: &[u64]) {
        if let Self::Named(named) = self {
            for w in named.values_mut() {
                w.keep(ids);
            }
        }
    }
}
