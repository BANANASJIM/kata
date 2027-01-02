//! What a Vulkan driver needs from the system before it is loaded.

/// Mesa crashes while it looks for adapters if the folder for its shared memory cannot be written, so this says it first.
#[cfg(target_os = "linux")]
pub fn check() -> Result<(), String> {
    let named = std::env::var_os("XDG_RUNTIME_DIR").filter(|value| !value.is_empty());
    writable(named.unwrap_or_else(|| "/tmp".into()).as_ref())
}

#[cfg(not(target_os = "linux"))]
pub const fn check() -> Result<(), String> {
    Ok(())
}

#[cfg(target_os = "linux")]
fn writable(folder: &std::path::Path) -> Result<(), String> {
    tempfile::tempfile_in(folder).map(drop).map_err(|err| {
        format!(
            "{} is not writable ({err}); set XDG_RUNTIME_DIR to a writable directory for Vulkan initialization",
            folder.display()
        )
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::writable;
    use std::path::Path;

    #[test]
    fn a_folder_that_cannot_be_written_is_named() {
        let folder = tempfile::tempdir().expect("a folder");
        assert!(writable(folder.path()).is_ok());
        let refused = writable(Path::new("/nonexistent/kata")).expect_err("missing");
        assert!(refused.contains("/nonexistent/kata is not writable"), "{refused}");
        assert!(refused.contains("set XDG_RUNTIME_DIR"), "{refused}");
    }
}
