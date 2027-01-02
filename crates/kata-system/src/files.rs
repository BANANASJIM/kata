//! Folders, and files that other processes read.
use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
};

pub use tempfile::TempDir;

#[must_use]
pub fn home_dir() -> Option<PathBuf> {
    env::home_dir()
}

/// A new folder, removed when it is dropped.
pub fn temporary_folder() -> io::Result<TempDir> {
    tempfile::tempdir()
}

/// Writes under a temporary name first, so a reader sees the whole file or none.
pub fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(path))?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(())
}
