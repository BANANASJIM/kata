use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Number of items shown before summarizing the rest in messages and receipts.
pub const SHOWN: usize = 6;

/// The known name closest to `name`: one containing it or contained in it first, then the fewest edits.
/// None when even the closest needs edits to more than a third of `name`.
pub fn closest<'a>(name: &str, known: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let distance = |candidate: &str| {
        let related = candidate.contains(name) || name.contains(candidate);
        (!related, strsim::levenshtein(name, candidate))
    };
    let best = known
        .into_iter()
        .filter(|_| !name.is_empty())
        .min_by_key(|candidate| distance(candidate))?;
    let (unrelated, edits) = distance(best);
    (!unrelated || edits <= name.chars().count() / 3).then_some(best)
}

impl crate::PartTree {
    #[must_use]
    pub fn missing_part(&self, path: &str) -> String {
        let mut names: Vec<_> = self.parts.keys().map(SemanticPath::as_str).collect();
        if names.len() <= SHOWN {
            return format!("no part {path}; parts: {}", names.join(", "));
        }
        names.sort_by_cached_key(|name| (!name.contains(path), strsim::levenshtein(path, name)));
        format!(
            "no part {path}. Nearby names: {}. Call character.parts() for all {} parts",
            names[..SHOWN].join(", "),
            names.len()
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SemanticPath(Arc<str>);

#[derive(Debug, thiserror::Error)]
#[error(
    "invalid semantic path {input:?}: {reason}; use dot-separated segments of letters, digits and _, like hair.bangs.left"
)]
pub struct PathError {
    input: String,
    reason: String,
}

impl SemanticPath {
    pub fn from_name(name: &str) -> Result<Self, PathError> {
        let mapped: String = name
            .chars()
            .map(|c| if is_segment_char(c) || c == '.' { c } else { '_' })
            .collect();
        mapped
            .split('.')
            .map(|segment| {
                segment
                    .split('_')
                    .filter(|word| !word.is_empty())
                    .collect::<Vec<_>>()
                    .join("_")
            })
            .filter(|segment| !segment.is_empty())
            .collect::<Vec<_>>()
            .join(".")
            .parse()
            .map_err(|_| PathError {
                input: name.into(),
                reason: "the name has no letters or digits".into(),
            })
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn is_within(&self, prefix: &Self) -> bool {
        within(&self.0, &prefix.0)
    }
}

#[must_use]
pub fn within(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

fn is_segment_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl FromStr for SemanticPath {
    type Err = PathError;

    fn from_str(input: &str) -> Result<Self, PathError> {
        let error = |reason: String| PathError {
            input: input.into(),
            reason,
        };
        for (index, segment) in input.split('.').enumerate() {
            if segment.is_empty() {
                return Err(error(format!("segment {index} is empty")));
            }
            if let Some(c) = segment.chars().find(|&c| !is_segment_char(c)) {
                return Err(error(format!("segment {index} contains {c:?}")));
            }
        }
        Ok(Self(input.into()))
    }
}

impl TryFrom<String> for SemanticPath {
    type Error = PathError;

    fn try_from(input: String) -> Result<Self, PathError> {
        input.parse()
    }
}

impl From<SemanticPath> for String {
    fn from(path: SemanticPath) -> Self {
        path.0.as_ref().into()
    }
}

impl fmt::Display for SemanticPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[must_use]
pub fn glob(pattern: &str, text: &str) -> bool {
    let Some((head, rest)) = pattern.split_once('*') else {
        return pattern == text;
    };
    text.strip_prefix(head).is_some_and(|tail| {
        (0..=tail.len())
            .filter(|&at| tail.is_char_boundary(at))
            .any(|at| glob(rest, &tail[at..]))
    })
}

#[cfg(test)]
mod tests {
    use super::SemanticPath;

    #[test]
    fn parses_and_names() {
        assert_eq!(
            "hair.bangs.L".parse::<SemanticPath>().map(String::from).ok(),
            Some("hair.bangs.L".into())
        );
        assert_eq!(
            SemanticPath::from_name("02 Hair | Low tail.L").map(String::from).ok(),
            Some("02_Hair_Low_tail.L".into())
        );
        let error = "hair..bangs"
            .parse::<SemanticPath>()
            .expect_err("empty segment")
            .to_string();
        assert!(error.contains("segment 1 is empty"), "{error}");
        assert!("hair.bang s".parse::<SemanticPath>().is_err());
    }

    #[test]
    fn prefix_matches_whole_segments() {
        let [path, hair, hairpin] = ["hair.bangs", "hair", "hairpin"].map(|s| s.parse::<SemanticPath>().expect(s));
        assert!(path.is_within(&hair) && path.is_within(&path) && !hairpin.is_within(&hair));
    }
}
