//! Folders, and files that other processes read.
use etcetera::base_strategy::{BaseStrategy, choose_native_strategy};
use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
};

pub use tempfile::TempDir;

/// Where Kata keeps what it can make again. None if the user has no home folder.
#[must_use]
pub fn cache_dir() -> Option<PathBuf> {
    Some(choose_native_strategy().ok()?.cache_dir().join("kata"))
}

#[must_use]
pub fn home_dir() -> Option<PathBuf> {
    env::home_dir()
}

/// A new folder inside `parent`, removed when it is dropped.
pub fn temporary_folder(parent: &Path) -> io::Result<TempDir> {
    tempfile::tempdir_in(parent)
}

/// Writes under a temporary name first, so a reader sees the whole file or none.
pub fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(path))?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(())
}
