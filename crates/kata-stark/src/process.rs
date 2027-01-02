//! Finding and running the helper program.
use crate::{COMMIT, codegen};
use kata_physics::{Config, Error};
use kata_system::{files, process, programs};
use std::{env, ffi::OsString, fs, path::PathBuf, time::Duration};

const TAIL_LINES: usize = 20;
/// The helper never writes back, so a failed solve leaves the caller's start as it was.
const UNCHANGED: &str = "The start is unchanged: retry from the same start with a smaller step.";

/// The program to run, or why there is none.
pub fn helper() -> Result<PathBuf, String> {
    find(env::var_os("KATA_STARK").or_else(|| option_env!("KATA_STARK_HELPER").map(Into::into)))
}

fn find(helper: Option<OsString>) -> Result<PathBuf, String> {
    let helper = helper.ok_or(
        "this Kata was built without it. Build Kata again with its `stark` feature, which is on unless \
         --no-default-features is given, on a system where Stark compiles, or set KATA_STARK to a built kata-stark",
    )?;
    programs::find(&helper).ok_or_else(|| {
        format!(
            "the Stark helper {} is missing; rebuild Kata (pixi run develop) or set KATA_STARK to a built kata-stark",
            helper.display()
        )
    })
}

pub struct Run {
    helper: PathBuf,
    pub codegen: PathBuf,
    pub output: PathBuf,
    _scratch: files::TempDir,
}

impl Run {
    pub fn prepare() -> Result<Self, Error> {
        let helper = helper().map_err(Error::Unavailable)?;
        compiler()?;
        let cache = files::cache_dir()
            .ok_or_else(|| Error::Unavailable("no home folder to keep Stark's compiled energy cache in".into()))?
            .join("stark")
            .join(format!("{COMMIT}-{}", &codegen::STAMP[..16]));
        let codegen = cache.join("codegen");
        fs::create_dir_all(&codegen)
            .map_err(|e| Error::Unavailable(format!("cannot create {}: {e}", codegen.display())))?;
        let scratch = files::temporary_folder(&cache)
            .map_err(|e| Error::Unavailable(format!("cannot create a run folder in {}: {e}", cache.display())))?;
        Ok(Self {
            helper,
            codegen,
            output: scratch.path().to_path_buf(),
            _scratch: scratch,
        })
    }

    pub fn execute(&self, request: &[u8], config: &Config) -> Result<Vec<u8>, Error> {
        config.validate()?;
        let cache_error = |e| Error::Unavailable(format!("Stark code cache {}: {e}", self.codegen.display()));
        let guard = codegen::begin(&self.codegen).map_err(cache_error)?;
        let output = process::run(
            &self.helper,
            &[],
            request,
            Duration::from_secs_f64(config.timeout_s),
            Duration::from_secs_f64(config.drain_s),
        )
        .map_err(|e| Error::Unavailable(format!("cannot run {}: {e}", self.helper.display())))?;
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        let status = output.status.ok_or_else(|| {
            Error::Failed(format!(
                "Stark ran longer than {} s and was stopped. {UNCHANGED} Last output:\n{}",
                config.timeout_s,
                tail(&log)
            ))
        })?;
        if !status.success() {
            // Request errors precede Newton. Keep the repair hint separate from Stark's startup log.
            if let Some(reason) = log.lines().rev().find_map(|line| line.strip_prefix("kata-stark: ")) {
                return Err(Error::Invalid(reason.into()));
            }
            let first =
                known_cause(&log).map_or_else(|| format!("Stark stopped ({status})."), |c| format!("{c} ({status})."));
            return Err(Error::Failed(format!(
                "{first} {UNCHANGED} Last output:\n{}",
                tail(&log)
            )));
        }
        codegen::finish(&self.codegen, guard).map_err(cache_error)?;
        Ok(output.stdout)
    }
}

/// Stark failures with a known cause and remedy, by what Stark prints before it exits.
const CAUSES: &[(&str, &str)] = &[(
    "max recursion reached in Octree",
    "Stark's collision octree overflowed: the contact surfaces are too dense, or have duplicate points or \
     near-zero-area faces. Simplify dense contact surfaces and clean duplicate or degenerate faces",
)];

fn known_cause(log: &str) -> Option<&'static str> {
    CAUSES
        .iter()
        .find(|(seen, _)| log.contains(seen))
        .map(|(_, cause)| *cause)
}

fn tail(log: &str) -> String {
    let lines: Vec<&str> = log.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(TAIL_LINES)..].join("\n")
}

// SymX, inside Stark, compiles its energy code with this compiler on first use and caches the result.
fn compiler() -> Result<(), Error> {
    let named = env::var_os("CXX");
    if named.into_iter().any(|c| programs::find(c).is_some())
        || ["g++", "clang++", "c++"]
            .into_iter()
            .any(|c| programs::find(c).is_some())
    {
        return Ok(());
    }
    Err(Error::Unavailable(
        "no C++ compiler found: Stark compiles its energy code on first use (cached per Stark version). \
         Install g++ or set CXX"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_helper_is_told_from_a_kata_built_without_it() {
        assert!(find(None).is_err_and(|why| why.contains("built without it") && why.contains("`stark` feature")));
        assert!(find(Some("/no/kata-stark".into())).is_err_and(|why| why.contains("/no/kata-stark is missing")));
    }

    #[test]
    fn a_time_limit_that_is_not_a_time_is_refused() {
        let dir = files::temporary_folder(&env::temp_dir()).expect("temporary folder");
        let run = Run {
            helper: dir.path().into(),
            codegen: dir.path().into(),
            output: dir.path().into(),
            _scratch: dir,
        };
        for (timeout_s, drain_s) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1.0, -0.1),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
        ] {
            let bad = Config {
                threads: 1,
                attempts: 1,
                halvings: 1,
                timeout_s,
                drain_s,
                pin_stiffness_n_m: 1.,
                pin_tolerance_m: 1.,
                step_reach_m: 1.,
                continuation_steps: 1,
                max_bisections: 0,
            };
            assert!(matches!(run.execute(b"", &bad), Err(Error::Failed(_))));
        }
    }
}
