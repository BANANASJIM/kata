//! How much of a support's motion a connection passes on, at rest and in each inherited morph.
use serde::de::{
    Error, MapAccess, SeqAccess, Visitor,
    value::{MapAccessDeserializer, SeqAccessDeserializer},
};
use serde::{Deserialize, Serialize};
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

// Dispatch on the input shape directly. Untagged enums buffer the input and lose
// the failing point index or morph name when none of their variants match.
#[derive(Deserialize)]
#[serde(try_from = "f32")]
pub struct Share(f32);

impl TryFrom<f32> for Share {
    type Error = String;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        if (0.0..=1.).contains(&value) {
            Ok(Self(value))
        } else {
            Err(format!("follow amounts lie in [0, 1], got {value}"))
        }
    }
}

pub enum Weight {
    One(Share),
    Each(Vec<Share>),
}

impl<'de> Deserialize<'de> for Weight {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;

        impl<'de> Visitor<'de> for Read {
            type Value = Weight;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a follow amount in [0, 1] or one per point ID")
            }

            #[allow(clippy::cast_possible_truncation)]
            fn visit_f64<E: Error>(self, value: f64) -> Result<Weight, E> {
                Share::try_from(value as f32).map(Weight::One).map_err(E::custom)
            }

            #[allow(clippy::cast_precision_loss)]
            fn visit_u64<E: Error>(self, value: u64) -> Result<Weight, E> {
                self.visit_f64(value as f64)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, values: A) -> Result<Weight, A::Error> {
                Vec::deserialize(SeqAccessDeserializer::new(values)).map(Weight::Each)
            }
        }
        de.deserialize_any(Read)
    }
}

impl Weight {
    pub(super) fn bind(self, ids: &[u64]) -> Result<Amount, String> {
        match self {
            Self::One(share) => Ok(Amount::One(share.0)),
            Self::Each(list) => {
                if list.len() != ids.len() {
                    return Err("give one follow amount, or a list with one amount per point ID".into());
                }
                let mut each: Vec<_> = ids.iter().copied().zip(list.into_iter().map(|s| s.0)).collect();
                each.sort_unstable_by_key(|&(id, _)| id);
                Ok(Amount::Each(each))
            }
        }
    }
}

impl Amount {
    #[must_use]
    pub fn at(&self, id: u64) -> f32 {
        match self {
            Self::One(w) => *w,
            Self::Each(each) => each[each.binary_search_by_key(&id, |&(i, _)| i).expect("a share per point")].1,
        }
    }
}

pub enum Morphs {
    All(bool),
    Named(BTreeMap<String, Weight>),
}

impl<'de> Deserialize<'de> for Morphs {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;

        impl<'de> Visitor<'de> for Read {
            type Value = Morphs;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a boolean, a list of support morph names, or names with follow amounts")
            }

            fn visit_bool<E: Error>(self, value: bool) -> Result<Morphs, E> {
                Ok(Morphs::All(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, values: A) -> Result<Morphs, A::Error> {
                let names = Vec::<String>::deserialize(SeqAccessDeserializer::new(values))?;
                Ok(Morphs::Named(
                    names.into_iter().map(|n| (n, Weight::One(Share(1.)))).collect(),
                ))
            }

            fn visit_map<A: MapAccess<'de>>(self, values: A) -> Result<Morphs, A::Error> {
                BTreeMap::deserialize(MapAccessDeserializer::new(values)).map(Morphs::Named)
            }
        }
        de.deserialize_any(Read)
    }
}

impl Morphs {
    pub(super) fn bind(self, ids: &[u64]) -> Result<Inherit, String> {
        match self {
            Self::All(all) => Ok(Inherit::All(all)),
            Self::Named(named) => named
                .into_iter()
                .map(|(name, w)| Ok((name, w.bind(ids)?)))
                .collect::<Result<_, String>>()
                .map(Inherit::Named),
        }
    }
}

impl Inherit {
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
}
