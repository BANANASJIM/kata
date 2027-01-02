//! Keeps private paths out of the record: what is left of a path is its last name.
use std::path::Path;

use serde_json::Value;

const SLASHES: [char; 2] = ['/', '\\'];

/// Where a path inside a text can no longer go on.
fn length(text: &str) -> usize {
    let stops = ["\"", "'", "`", "\n", ": ", ", ", " /"];
    stops
        .iter()
        .filter_map(|stop| text.find(stop))
        .min()
        .unwrap_or(text.len())
}

/// The bytes before the first folder name, when an absolute path on this machine starts here.
fn head(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.len() > 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && matches!(bytes[2], b'/' | b'\\') {
        return Some(3);
    }
    let slashes = text.bytes().take_while(|byte| *byte == b'/').count();
    let first = text[slashes..].split(['/', ' ', '"', '\'', ':', ',']).next()?;
    // Part names and glTF pointers also use slashes; only real folders make a path.
    (slashes > 0 && !first.is_empty() && Path::new("/").join(first).is_dir()).then_some(slashes)
}

fn last(path: &str) -> &str {
    let path = path.trim_end_matches(SLASHES);
    let cut = path.rfind(SLASHES).map_or(0, |cut| cut + 1);
    // The folder every home is in holds user names.
    let home = kata_system::files::home_dir();
    let homes = home
        .as_deref()
        .and_then(Path::parent)
        .filter(|homes| homes.parent().is_some());
    let folder = Path::new(&path[..cut]);
    if homes == Some(folder) || [Path::new("/home"), Path::new("/Users")].contains(&folder) {
        return "~";
    }
    &path[cut..]
}

pub fn text(given: &str) -> String {
    let mut clean = String::with_capacity(given.len());
    let mut rest = given;
    let mut before = None;
    while let Some(next) = rest.chars().next() {
        let starts = before.is_none_or(|one: char| !one.is_alphanumeric() && !"/\\._-~".contains(one));
        if starts && head(rest).is_some() {
            let (path, after) = rest.split_at(length(rest));
            clean.push_str(last(path));
            before = path.chars().next_back();
            rest = after;
        } else {
            clean.push(next);
            before = Some(next);
            rest = &rest[next.len_utf8()..];
        }
    }
    clean
}

pub fn value(given: Value) -> Value {
    match given {
        Value::String(one) => Value::String(text(&one)),
        Value::Array(items) => items.into_iter().map(value).collect(),
        Value::Object(map) => map.into_iter().map(|(key, one)| (text(&key), value(one))).collect(),
        other => other,
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::text;

    #[test]
    fn paths_lose_their_folders() {
        for (given, left) in [
            ("/tmp/secret/x.glb", "x.glb"),
            ("/home/someone", "~"),
            ("/home/someone/", "~"),
            ("/home/someone/a b/x.glb: not found", "x.glb: not found"),
            ("see /tmp/one/x and /tmp/two/y", "see x and y"),
            ("file:///tmp/secret/a.png", "file:a.png"),
            ("no file '/tmp/secret/a.png' here", "no file 'a.png' here"),
            ("C:\\Users\\someone\\x.glb", "x.glb"),
        ] {
            assert_eq!(text(given), left, "{given}");
        }
    }

    #[test]
    fn other_slashes_stay() {
        for given in [
            "/meshes/0/primitives",
            "hair.front/positions",
            "https://example.com/tmp/x",
            "in/out",
            "1 / 2",
            "/",
        ] {
            assert_eq!(text(given), given);
        }
    }
}
