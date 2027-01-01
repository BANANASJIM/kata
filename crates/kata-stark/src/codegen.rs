//! `SymX` writes shared libraries in place. Hold a shared lock on warm runs and an exclusive lock
//! on cold builds, publishing the manifest only after a successful helper run.
use std::{
    fs::{self, File},
    io::{self, Seek, Write},
    path::Path,
};

pub const STAMP: &str = env!("KATA_STARK_ENERGIES_STAMP");
// SymX uses .so for all Unix builds, including macOS.
const LIBRARY_SUFFIX: &str = if cfg!(windows) { ".dll" } else { ".so" };

#[derive(Debug)]
pub enum Guard {
    Warm(#[expect(dead_code, reason = "holds shared flock until drop")] File),
    Cold(File),
}

fn libraries(dir: &Path) -> io::Result<String> {
    let mut names = vec![];
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.as_encoded_bytes().ends_with(LIBRARY_SUFFIX.as_bytes()) && entry.metadata()?.len() != 0 {
            names.push(name.to_string_lossy().into_owned());
        }
    }
    names.sort_unstable();
    Ok(names.join("\n"))
}

pub fn begin(dir: &Path) -> io::Result<Guard> {
    let manifest = dir.join(".libraries");
    let is_warm = |file: &File| -> io::Result<bool> {
        let present = libraries(dir)?;
        // A second handle cannot read through a Windows exclusive lock.
        Ok(!present.is_empty()
            && io::read_to_string(file).is_ok_and(|saved| saved.split_once('\n') == Some((STAMP, present.as_str()))))
    };
    loop {
        if let Ok(shared) = File::open(&manifest) {
            shared.lock_shared()?;
            if is_warm(&shared)? {
                return Ok(Guard::Warm(shared));
            }
        }
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&manifest)?;
        file.lock()?;
        if !is_warm(&file)? {
            // A linker creates its output before it finishes writing it. Invalidate the old list first.
            file.set_len(0)?;
            return Ok(Guard::Cold(file));
        }
        // Another process finished while we waited. Drop the exclusive lock before taking a shared one.
    }
}

pub fn finish(dir: &Path, guard: Guard) -> io::Result<()> {
    if let Guard::Cold(mut file) = guard {
        file.rewind()?;
        write!(file, "{STAMP}\n{}", libraries(dir)?)?;
        file.sync_all()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_energies_lock_exclusively_and_warm_runs_share_lock() -> io::Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let manifest = dir.join(".libraries");
        let energy = format!("energy{LIBRARY_SUFFIX}");
        fs::write(dir.join(&energy), "compiled")?;
        fs::write(dir.join("energy.cpp"), "source")?;
        fs::write(&manifest, format!("previous-stamp\n{energy}"))?;

        let guard = begin(dir)?;
        assert!(matches!(guard, Guard::Cold(_)));
        assert!(matches!(
            File::open(&manifest)?.try_lock_shared(),
            Err(fs::TryLockError::WouldBlock)
        ));
        finish(dir, guard)?;
        assert_eq!(fs::read_to_string(&manifest)?, format!("{STAMP}\n{energy}"));

        // Two warm runs hold LOCK_SH concurrently while blocking LOCK_EX.
        let warm_a = begin(dir)?;
        let warm_b = begin(dir)?;
        assert!(matches!(warm_a, Guard::Warm(_)));
        assert!(matches!(warm_b, Guard::Warm(_)));
        assert!(matches!(
            File::open(&manifest)?.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        ));
        finish(dir, warm_a)?;
        finish(dir, warm_b)?;
        Ok(())
    }

    #[test]
    fn partial_rebuild_stays_cold_until_published() -> io::Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let library = dir.join(format!("energy{LIBRARY_SUFFIX}"));
        let guard = begin(dir)?;
        assert!(matches!(guard, Guard::Cold(_)));
        fs::write(dir.join(format!("unchanged{LIBRARY_SUFFIX}")), "compiled")?;
        fs::write(&library, "compiled")?;
        finish(dir, guard)?;
        let warm = begin(dir)?;
        assert!(matches!(warm, Guard::Warm(_)));
        finish(dir, warm)?;

        fs::write(&library, "")?;
        let guard = begin(dir)?;
        assert!(matches!(guard, Guard::Cold(_)));
        fs::write(&library, "compiled")?;
        finish(dir, guard)?;

        fs::remove_file(&library)?;
        let guard = begin(dir)?;
        assert!(matches!(guard, Guard::Cold(_)));
        fs::write(&library, "incomplete")?;
        drop(guard);
        let guard = begin(dir)?;
        assert!(matches!(guard, Guard::Cold(_)));
        fs::write(&library, "compiled")?;
        finish(dir, guard)?;
        let warm = begin(dir)?;
        assert!(matches!(warm, Guard::Warm(_)));
        finish(dir, warm)?;
        Ok(())
    }
}
