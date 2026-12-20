//! `SymX` writes shared libraries in place. Publish the complete set only after a successful helper run.
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
};

const STAMP: &str = env!("KATA_STARK_ENERGIES_STAMP");

fn libraries(dir: &Path) -> io::Result<String> {
    let mut names = vec![];
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        if name.as_encoded_bytes().ends_with(b".so") {
            names.push(name.to_string_lossy().into_owned());
        }
    }
    names.sort_unstable();
    Ok(names.join("\n"))
}

pub fn begin(dir: &Path) -> io::Result<Option<File>> {
    let manifest = dir.join(".libraries");
    let warm = || -> io::Result<bool> {
        let present = libraries(dir)?;
        Ok(!present.is_empty()
            && fs::read_to_string(&manifest)
                .is_ok_and(|saved| saved.split_once('\n') == Some((STAMP, present.as_str()))))
    };
    if warm()? {
        return Ok(None);
    }
    let file = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&manifest)?;
    file.lock()?;
    if warm()? {
        return Ok(None);
    }
    // A linker creates the last .so before it finishes writing it. Invalidate the old list first.
    file.set_len(0)?;
    Ok(Some(file))
}

pub fn finish(dir: &Path, mut file: File) -> io::Result<()> {
    write!(file, "{STAMP}\n{}", libraries(dir)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_energies_lock_an_otherwise_complete_cache() -> io::Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let manifest = dir.join(".libraries");
        fs::write(dir.join("energy.so"), "compiled")?;
        fs::write(&manifest, "previous-stamp\nenergy.so")?;

        let guard = begin(dir)?.expect("changed energy definitions");
        assert!(matches!(
            File::open(&manifest)?.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        ));
        finish(dir, guard)?;
        assert_eq!(fs::read_to_string(manifest)?, format!("{STAMP}\nenergy.so"));
        assert!(begin(dir)?.is_none());
        Ok(())
    }

    #[test]
    fn partial_rebuild_stays_cold_until_published() -> io::Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let library = dir.join("energy.so");
        let guard = begin(dir)?.expect("empty cache");
        fs::write(dir.join("unchanged.so"), "compiled")?;
        fs::write(&library, "compiled")?;
        finish(dir, guard)?;
        assert!(begin(dir)?.is_none());

        fs::remove_file(&library)?;
        let guard = begin(dir)?.expect("missing library");
        fs::write(&library, "incomplete")?;
        drop(guard);
        let guard = begin(dir)?.expect("failed build");
        fs::write(&library, "compiled")?;
        finish(dir, guard)?;
        assert!(begin(dir)?.is_none());
        Ok(())
    }
}
