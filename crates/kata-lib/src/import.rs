use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::ImageFormat;
use kata_model::{AlphaMode, Image, PartTree, PathError, Report, SemanticPath};

use crate::{fbx, gltf, pmx};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
    #[error("{0}")]
    Path(#[from] PathError),
    #[error("{0}")]
    Input(String),
}

pub const MMD_UNIT_METERS: f32 = 0.08;

pub(crate) const NO_METAL: f32 = 0.0;
pub(crate) const FULL_ROUGH: f32 = 1.0;

pub(crate) fn translucent(alpha: f64) -> Option<AlphaMode> {
    (alpha < 1.0).then_some(AlphaMode::Blend)
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub mmd_unit_meters: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mmd_unit_meters: MMD_UNIT_METERS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Gltf,
    Fbx,
    Pmx,
}

const FBX_BINARY: &[u8] = b"Kaydara FBX Binary";
const FBX_ASCII: &[u8] = b"; FBX ";
const FBX_ASCII_HEADER: &[u8] = b"FBXHeaderExtension";
const PMX_MAGIC: &[u8] = b"PMX ";
const PMD_MAGIC: &[u8] = b"Pmd";
const GLB_MAGIC: &[u8] = b"glTF";
const SNIFF_WINDOW: usize = 1024;

pub(crate) fn sniff(bytes: &[u8]) -> Result<Format, Error> {
    let head = &bytes[..bytes.len().min(SNIFF_WINDOW)];
    let trimmed = head.trim_ascii_start();
    if bytes.starts_with(PMX_MAGIC) {
        Ok(Format::Pmx)
    } else if bytes.starts_with(FBX_BINARY)
        || trimmed.starts_with(FBX_ASCII)
        || head
            .windows(FBX_ASCII_HEADER.len())
            .any(|window| window == FBX_ASCII_HEADER)
    {
        Ok(Format::Fbx)
    } else if bytes.starts_with(GLB_MAGIC) || trimmed.starts_with(b"{") {
        Ok(Format::Gltf)
    } else if bytes.starts_with(PMD_MAGIC) {
        Err(Error::Input(
            "this is a PMD file (the MMD format before PMX); convert it to PMX 2.0 first".into(),
        ))
    } else {
        Err(Error::Input(
            "unrecognized file: Kata reads glTF/GLB/VRM, FBX (binary or ASCII) and PMX 2.0/2.1".into(),
        ))
    }
}

pub fn read(bytes: &[u8], base: Option<&Path>, options: Options) -> Result<(PartTree, Report), Error> {
    match sniff(bytes)? {
        Format::Gltf => Ok(gltf::read(bytes, base)?),
        Format::Fbx => fbx::read(bytes, base),
        Format::Pmx => pmx::read(bytes, base, options),
    }
}

pub(crate) fn check_joints(format: &str, count: usize) -> Result<(), Error> {
    if count > usize::from(u16::MAX) + 1 {
        return Err(input(format, format!("{count} joints; Kata addresses at most 65536")));
    }
    Ok(())
}

pub(crate) fn input(format: &str, message: impl std::fmt::Display) -> Error {
    Error::Input(format!("{format}: {message}"))
}

pub(crate) fn unique_path(
    tree: &PartTree,
    name: &str,
    fallback: &str,
    report: &mut Report,
) -> Result<SemanticPath, Error> {
    let path = gltf::part_path(name, report).or_else(|_| {
        report.defaults.push(format!(
            "name {name:?} has no letters or digits; named the part {fallback}"
        ));
        fallback.parse()
    })?;
    Ok(uniquify(tree, &path, '_', report)?)
}

pub(crate) fn uniquify(
    tree: &PartTree,
    path: &SemanticPath,
    separator: char,
    report: &mut Report,
) -> Result<SemanticPath, PathError> {
    let mut unique = path.clone();
    for suffix in 1.. {
        if !tree.parts.contains_key(&unique) {
            break;
        }
        unique = format!("{path}{separator}{suffix}").parse()?;
    }
    if unique != *path {
        report
            .defaults
            .push(format!("part path {path} is taken; named this part {unique}"));
    }
    Ok(unique)
}

#[derive(Default)]
pub(crate) struct Names {
    taken: HashSet<String>,
    next: HashMap<String, usize>,
}

impl Names {
    pub(crate) fn unique(&mut self, name: &str, kind: &str, index: usize, report: &mut Report) -> String {
        let base = if name.is_empty() {
            let named = format!("{kind}{index}");
            report
                .defaults
                .push(format!("{kind} {index} has no name; named {named}"));
            named
        } else {
            name.to_owned()
        };
        let mut unique = base.clone();
        let counter = self.next.entry(base.clone()).or_insert(1);
        while self.taken.contains(&unique) {
            unique = format!("{base}.{counter}");
            *counter += 1;
        }
        if unique != base {
            report.defaults.push(format!(
                "two {kind}s are named {base:?}; named {kind} {index} {unique:?}"
            ));
        }
        self.taken.insert(unique.clone());
        unique
    }
}

const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG_MAGIC: &[u8] = b"\xff\xd8\xff";
const BMP_MAGIC: &[u8] = b"BM";

fn image_from(data: &[u8]) -> Result<(Image, Option<&'static str>), String> {
    let kept = |mime_type: &str| Image {
        mime_type: mime_type.into(),
        data: data.into(),
    };
    if data.starts_with(PNG_MAGIC) {
        return Ok((kept("image/png"), None));
    }
    if data.starts_with(JPEG_MAGIC) {
        return Ok((kept("image/jpeg"), None));
    }
    let (format, name) = if data.starts_with(BMP_MAGIC) {
        (ImageFormat::Bmp, "BMP")
    } else {
        (ImageFormat::Tga, "TGA")
    };
    let decoded = image::load_from_memory_with_format(data, format)
        .map_err(|_| "not PNG, JPEG, BMP or TGA, the formats Kata reads".to_owned())?;
    let mut png = Cursor::new(Vec::new());
    decoded
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|error| error.to_string())?;
    Ok((
        Image {
            mime_type: "image/png".into(),
            data: png.into_inner().into(),
        },
        Some(name),
    ))
}

#[derive(Default)]
pub(crate) struct Textures {
    failed: BTreeMap<String, String>,
    converted: BTreeMap<&'static str, usize>,
}

impl Textures {
    pub(crate) fn add(
        &mut self,
        tree: &mut PartTree,
        key: &str,
        loaded: Result<(Image, Option<&'static str>), String>,
    ) -> bool {
        match loaded {
            Ok((image, from)) => {
                if let Some(from) = from {
                    *self.converted.entry(from).or_default() += 1;
                }
                tree.images.insert(key.to_owned(), image);
                true
            }
            Err(reason) => {
                self.failed.insert(key.to_owned(), reason);
                false
            }
        }
    }

    pub(crate) fn load_bytes(&mut self, tree: &mut PartTree, key: &str, data: &[u8]) -> bool {
        self.add(tree, key, image_from(data))
    }

    pub(crate) fn load_file(
        &mut self,
        tree: &mut PartTree,
        key: &str,
        base: Option<&Path>,
        candidates: &[&str],
    ) -> bool {
        let mut reasons = Vec::new();
        let mut data = None;
        for candidate in candidates.iter().filter(|candidate| !candidate.is_empty()) {
            match read_image(base, candidate) {
                Ok(found) => {
                    data = Some(found);
                    break;
                }
                Err(reason) => reasons.push(reason),
            }
        }
        let loaded = data
            .ok_or_else(|| {
                reasons
                    .iter()
                    .find(|reason| reason.as_str() != MISSING)
                    .or_else(|| reasons.first())
                    .cloned()
                    .unwrap_or_else(|| MISSING.to_owned())
            })
            .and_then(|data| image_from(&data));
        self.add(tree, key, loaded)
    }

    pub(crate) fn report(self, report: &mut Report) {
        for (key, reason) in self.failed {
            report.losses.push(format!("dropped texture {key:?}: {reason}"));
        }
        for (from, count) in self.converted {
            report
                .defaults
                .push(format!("converted {count} {from} textures to PNG"));
        }
    }
}

const OUTSIDE: &str = "outside the model folder";
const MISSING: &str = "not found beside the file";

fn locate(base: &Path, relative: &str) -> Result<PathBuf, String> {
    let parts: Vec<&str> = relative
        .split(['/', '\\'])
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.iter().any(|part| *part == ".." || part.contains(':')) {
        return Err(OUTSIDE.into());
    }
    let root = if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    };
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let mut found = root.clone();
    for part in parts {
        let exact = found.join(part);
        found = if exact.exists() {
            exact
        } else {
            std::fs::read_dir(&found)
                .map_err(|_| MISSING.to_owned())?
                .flatten()
                .find(|entry| entry.file_name().to_string_lossy().to_lowercase() == part.to_lowercase())
                .ok_or_else(|| MISSING.to_owned())?
                .path()
        };
    }
    let canonical = found.canonicalize().map_err(|_| MISSING.to_owned())?;
    if !canonical.starts_with(&root) {
        return Err(OUTSIDE.into());
    }
    if canonical.is_file() {
        Ok(canonical)
    } else {
        Err(MISSING.into())
    }
}

fn read_image(base: Option<&Path>, relative: &str) -> Result<Vec<u8>, String> {
    let base = base.ok_or("no directory to look in (the file came from stdin)")?;
    std::fs::read(locate(base, relative)?).map_err(|error| error.to_string())
}

pub(crate) const INFLUENCES: usize = 4;
const WEIGHT_SUM_TOLERANCE: f32 = 1e-3;

pub(crate) struct Skinned {
    pub joints: [u16; INFLUENCES],
    pub weights: [f32; INFLUENCES],
    pub dropped: f32,
    pub renormalized: bool,
}

pub(crate) fn strongest(mut influences: Vec<(u16, f32)>) -> Option<Skinned> {
    influences.retain(|&(_, weight)| weight > 0.0);
    influences.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f32 = influences.iter().map(|&(_, weight)| weight).sum();
    let kept: f32 = influences.iter().take(INFLUENCES).map(|&(_, weight)| weight).sum();
    if kept <= 0.0 {
        return None;
    }
    let mut skinned = Skinned {
        joints: [0; INFLUENCES],
        weights: [0.0; INFLUENCES],
        dropped: (total - kept) / total,
        renormalized: (total - 1.0).abs() > WEIGHT_SUM_TOLERANCE,
    };
    for (slot, &(joint, weight)) in influences.iter().take(INFLUENCES).enumerate() {
        skinned.joints[slot] = joint;
        skinned.weights[slot] = weight / kept;
    }
    Some(skinned)
}

#[derive(Default)]
pub(crate) struct SkinTally {
    pub unweighted: usize,
    pub clipped: usize,
    pub renormalized: usize,
    pub dropped: f32,
}

impl SkinTally {
    pub(crate) fn push(&mut self, skinned: Option<Skinned>) -> ([u16; INFLUENCES], [f32; INFLUENCES]) {
        let Some(skinned) = skinned else {
            self.unweighted += 1;
            return ([0; INFLUENCES], [1.0, 0.0, 0.0, 0.0]);
        };
        self.renormalized += usize::from(skinned.renormalized);
        if skinned.dropped > 0.0 {
            self.clipped += 1;
            self.dropped += skinned.dropped;
        }
        (skinned.joints, skinned.weights)
    }

    pub(crate) fn report(&self, owner: &str, report: &mut Report) {
        if self.unweighted > 0 {
            report.defaults.push(format!(
                "{owner}: {} vertices have no skin weight; bound them to joint 0 with weight 1",
                self.unweighted
            ));
        }
        if self.renormalized > 0 {
            report.losses.push(format!(
                "{owner}: {} vertices had weights that did not sum to 1 (or weight on missing bones); renormalized",
                self.renormalized
            ));
        }
        if self.clipped > 0 {
            #[allow(clippy::cast_precision_loss)]
            let mean_over = self.clipped as f32;
            report.losses.push(format!(
                "{owner}: {} vertices have more than {INFLUENCES} influences; kept the strongest {INFLUENCES} and \
                 renormalized (mean dropped weight {:.4})",
                self.clipped,
                self.dropped / mean_over
            ));
        }
    }
}

pub(crate) fn count_loss(report: &mut Report, count: usize, what: &str) {
    if count > 0 {
        report.losses.push(format!("dropped {count} {what}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_duplicates_get_distinct_deterministic_names() {
        let mut names = Names::default();
        let mut report = Report::default();
        let count = 50_000;
        let all: Vec<String> = (0..count)
            .map(|index| names.unique("a", "morph", index, &mut report))
            .collect();
        assert_eq!(all[..3], ["a", "a.1", "a.2"]);
        assert_eq!(all[count - 1], format!("a.{}", count - 1));
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), count);
    }
}
