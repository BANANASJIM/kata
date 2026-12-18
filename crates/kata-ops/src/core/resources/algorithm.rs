//! Algorithm assets: an agent's code kept as a versioned file in the local index. Kata checks its content
//! hash before it runs it; a step names it by id and version and pins the hash.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::asset::sha256;
use crate::{Error, input};

pub const KIND: &str = "algorithm";

/// An algorithm asset as the index gives it.
pub struct Located {
    pub version: u32,
    pub file: PathBuf,
    pub sha256: String,
    pub requires: BTreeMap<String, String>,
    pub license: Option<String>,
    pub author: Option<String>,
    pub source: Option<String>,
    pub public: Option<bool>,
    pub uses: Vec<super::Uses>,
}

/// The algorithm asset `id` at `version`, or at its latest version when none is given.
pub fn locate(id: &str, version: Option<u32>) -> Result<Located, Error> {
    let (index, entries) = super::read(None)?;
    let of_id: Vec<_> = entries
        .resources
        .iter()
        .filter(|e| e.id.as_deref() == Some(id) && e.kind == KIND)
        .collect();
    let version = version
        .or_else(|| of_id.iter().filter_map(|e| e.version).max())
        .ok_or_else(|| input(format!("{} has no algorithm asset {id}", index.display())))?;
    let found: Vec<_> = of_id.iter().filter(|e| e.version == Some(version)).collect();
    let entry = match found.as_slice() {
        [entry] => *entry,
        [] => {
            let known: Vec<String> = of_id
                .iter()
                .filter_map(|e| Some(format!("{id}@{}", e.version?)))
                .collect();
            return Err(input(format!(
                "{} has no algorithm asset {id}@{version}; it has {}",
                index.display(),
                if known.is_empty() {
                    "no version of it".into()
                } else {
                    known.join(", ")
                }
            )));
        }
        _ => {
            return Err(input(format!(
                "{} lists algorithm asset {id}@{version} {} times. Give each content its own version",
                index.display(),
                found.len()
            )));
        }
    };
    let digest = entry.sha256.as_deref().ok_or_else(|| {
        input(format!(
            "algorithm asset {id}@{version} in {} has no sha256",
            index.display()
        ))
    })?;
    Ok(Located {
        version,
        file: index.parent().unwrap_or_else(|| Path::new(".")).join(&entry.path),
        sha256: digest.to_ascii_lowercase(),
        requires: entry.requires.clone(),
        license: entry.license().map(str::to_owned),
        author: entry.author().map(str::to_owned),
        source: entry.source().map(str::to_owned),
        public: entry.public,
        uses: entry.uses.clone(),
    })
}

/// The bytes of the file of `located`, when they are the content `pinned`; else why they cannot be run.
pub fn check(id: &str, located: &Located, pinned: &str) -> Result<Vec<u8>, String> {
    let name = format!("{id}@{}", located.version);
    if located.sha256 != pinned {
        return Err(format!(
            "the index gives algorithm asset {name} SHA-256 {}, but this step was made with {pinned}. Restore the entry, \
             or register the new content as another version and revise the step to it",
            located.sha256
        ));
    }
    let bytes = std::fs::read(&located.file)
        .map_err(|e| format!("algorithm asset {name}: cannot read {}: {e}", located.file.display()))?;
    if sha256(&bytes) != pinned {
        return Err(format!(
            "algorithm asset {name}: {} no longer has SHA-256 {pinned}. Restore the file, or register the new content \
             as another version",
            located.file.display()
        ));
    }
    Ok(bytes)
}
