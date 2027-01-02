//! What programs and libraries are called on this system, and where they are.
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
};

/// The library that an NVIDIA driver installs.
pub const CUDA: &str = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };

/// How the name of a library ends that a program compiles and loads itself. macOS has `.so` for these too.
pub const LOADED_LIBRARY: &str = if cfg!(windows) { ".dll" } else { ".so" };

/// A program by its name or its path, without the ending that Windows adds.
pub fn find(name: impl AsRef<OsStr>) -> Option<PathBuf> {
    which::which(name).ok()
}

/// Python in the folder of an environment, or else the first on the search path.
#[must_use]
pub fn python(environment: Option<&Path>) -> Option<PathBuf> {
    let folder = if cfg!(windows) { "" } else { "bin" };
    // Windows puts a `python3` on the search path that only opens its store.
    let names = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    environment
        .and_then(|root| find(root.join(folder).join("python")))
        .or_else(|| names.into_iter().find_map(find))
}
