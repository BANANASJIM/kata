use std::collections::BTreeMap;

use kata_model::source::SourceMap;
use kata_model::standard::Standard;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::Error;

#[must_use]
pub fn normalize(name: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for c in name.nfkc().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            if gap && !out.is_empty() {
                out.push('_');
            }
            gap = false;
            out.push(c);
        } else {
            gap = true;
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Lower,
    Upper,
    Digit,
    Other,
    Gap,
}

fn kind(c: char) -> Kind {
    if c.is_ascii_lowercase() {
        Kind::Lower
    } else if c.is_ascii_uppercase() {
        Kind::Upper
    } else if c.is_ascii_digit() {
        Kind::Digit
    } else if c.is_alphanumeric() {
        Kind::Other
    } else {
        Kind::Gap
    }
}

fn group(kind: Kind) -> Kind {
    if kind == Kind::Upper { Kind::Lower } else { kind }
}

#[must_use]
pub fn tokens(name: &str, sides: &[&str]) -> Vec<String> {
    let chars: Vec<char> = name.nfkc().collect();
    let mut words: Vec<String> = Vec::new();
    let mut word = String::new();
    for (at, &c) in chars.iter().enumerate() {
        let here = kind(c);
        let before = at.checked_sub(1).map(|at| kind(chars[at]));
        let after = chars.get(at + 1).map(|&c| kind(c));
        let split = match (before, here) {
            (None | Some(Kind::Gap), _) | (_, Kind::Gap) | (Some(Kind::Lower), Kind::Upper) => true,
            (Some(Kind::Upper), Kind::Upper) => after == Some(Kind::Lower),
            (Some(previous), current) => group(previous) != group(current),
        };
        if split && !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
        if here != Kind::Gap {
            word.extend(c.to_lowercase());
        }
    }
    words.push(word);
    words
        .into_iter()
        .filter(|word| !word.is_empty() && !word.chars().all(|c| c.is_ascii_digit()))
        .map(|word| {
            sides
                .iter()
                .filter(|side| !side.is_ascii())
                .find_map(|side| word.strip_prefix(side).filter(|rest| !rest.is_empty()))
                .map_or_else(|| word.clone(), str::to_owned)
        })
        .collect()
}

pub struct Matcher {
    pub name: String,
    joints: Vec<(String, Vec<Regex>)>,
    strip: Vec<Regex>,
    extract: Vec<Regex>,
    morph_extract: Vec<Regex>,
    expressions: Vec<(String, Vec<Regex>)>,
    pub sides: Vec<String>,
}

fn compile(pattern: &str) -> Result<Regex, Error> {
    Regex::new(&format!("^(?:{pattern})$")).map_err(|error| Error::Data(format!("pattern {pattern}: {error}")))
}

fn search(pattern: &str) -> Result<Regex, Error> {
    Regex::new(&format!("(?i){pattern}")).map_err(|error| Error::Data(format!("pattern {pattern}: {error}")))
}

fn side_pattern(tokens: &[String]) -> String {
    let escaped: Vec<String> = tokens.iter().map(|token| regex::escape(token)).collect();
    format!("(?:{})", escaped.join("|"))
}

impl Matcher {
    pub fn new(map: &SourceMap, standard: &Standard) -> Result<Self, Error> {
        let expand = |key: &str, aliases: &[String]| -> Result<Vec<(String, Vec<Regex>)>, Error> {
            if !key.contains("{S}") {
                let tokens = key
                    .split('.')
                    .find(|segment| standard.skeleton.sides.contains_key(*segment))
                    .and_then(|segment| map.sides.get(segment));
                let regexes = aliases
                    .iter()
                    .map(|alias| {
                        tokens.map_or_else(
                            || compile(alias),
                            |tokens| compile(&alias.replace("{s}", &side_pattern(tokens))),
                        )
                    })
                    .collect::<Result<_, _>>()?;
                return Ok(vec![(key.to_owned(), regexes)]);
            }
            map.sides
                .iter()
                .map(|(side, tokens)| {
                    let pattern = side_pattern(tokens);
                    let regexes = aliases
                        .iter()
                        .map(|alias| compile(&alias.replace("{s}", &pattern)))
                        .collect::<Result<_, _>>()?;
                    Ok((key.replace("{S}", side), regexes))
                })
                .collect()
        };
        let mut joints = Vec::new();
        for (key, aliases) in &map.joints {
            joints.extend(expand(key, aliases)?);
        }
        let mut expressions = Vec::new();
        for (key, aliases) in &map.expressions {
            expressions.extend(expand(key, aliases)?);
        }
        Ok(Self {
            name: map.name.clone(),
            joints,
            strip: map
                .normalize
                .strip
                .iter()
                .map(|p| search(p))
                .collect::<Result<_, _>>()?,
            extract: map
                .normalize
                .extract
                .iter()
                .map(|p| search(p))
                .collect::<Result<_, _>>()?,
            morph_extract: map
                .normalize
                .morphs
                .iter()
                .map(|p| search(p))
                .collect::<Result<_, _>>()?,
            expressions,
            sides: map.sides.values().flatten().cloned().collect(),
        })
    }

    pub fn aliases(&self, joint: &str) -> &[Regex] {
        self.joints
            .iter()
            .find(|(name, _)| name == joint)
            .map_or(&[], |(_, regexes)| regexes)
    }

    pub fn expressions(&self) -> &[(String, Vec<Regex>)] {
        &self.expressions
    }

    #[must_use]
    pub fn forms(&self, name: &str) -> Vec<String> {
        let normal = normalize(name);
        let mut forms = vec![normal.clone()];
        for strip in &self.strip {
            let stripped = strip.replace_all(&normal, "").into_owned();
            if !stripped.is_empty() && !forms.contains(&stripped) {
                forms.push(stripped);
            }
        }
        forms
    }

    #[must_use]
    pub fn meaningful<'a>(&self, name: &'a str) -> std::borrow::Cow<'a, str> {
        self.extract
            .iter()
            .find_map(|regex| regex.captures(name)?.get(1))
            .map_or(std::borrow::Cow::Borrowed(name), |found| {
                std::borrow::Cow::Owned(found.as_str().to_owned())
            })
    }

    #[must_use]
    pub fn morph(&self, name: &str) -> String {
        let normal = normalize(name);
        self.morph_extract
            .iter()
            .find_map(|regex| Some(regex.captures(&normal)?.get(1)?.as_str().to_owned()))
            .unwrap_or(normal)
    }

    #[must_use]
    pub fn tokens(&self, name: &str) -> Vec<String> {
        let sides: Vec<&str> = self.sides.iter().map(String::as_str).collect();
        tokens(&self.meaningful(name), &sides)
    }
}

#[must_use]
pub fn leaf(name: &str, taken: &BTreeMap<String, String>, space: &str) -> String {
    let base = kata_model::SemanticPath::from_name(&name.replace('.', "_"))
        .map_or_else(|_| "unnamed".to_owned(), String::from);
    let mut candidate = format!("{space}.{base}");
    let mut suffix = 2;
    while taken.contains_key(&candidate) {
        candidate = format!("{space}.{base}_{suffix}");
        suffix += 1;
    }
    candidate
}
