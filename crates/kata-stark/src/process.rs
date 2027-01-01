//! Finding, starting and watching the helper program.
use crate::{COMMIT, codegen};
use kata_physics::{Config, Error};
#[cfg(unix)]
use rustix::process::{Pid, Signal, kill_process_group};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

const TAIL_LINES: usize = 20;
/// The helper never writes back, so a failed solve leaves the caller's start as it was.
const UNCHANGED: &str = "The start is unchanged: retry from the same start with a smaller step.";

pub struct Run {
    helper: PathBuf,
    pub codegen: PathBuf,
    pub output: PathBuf,
    _scratch: tempfile::TempDir,
}

impl Run {
    pub fn prepare() -> Result<Self, Error> {
        let helper = env::var_os("KATA_STARK").map_or_else(|| PathBuf::from(env!("KATA_STARK_HELPER")), PathBuf::from);
        if !helper.is_file() {
            return Err(Error::Unavailable(format!(
                "the Stark helper {} is missing; rebuild Kata (pixi run develop) or set KATA_STARK to a built kata-stark",
                helper.display()
            )));
        }
        // On Windows SymX discovers the Visual Studio toolchain via vswhere.
        #[cfg(unix)]
        compiler()?;
        let cache = cache_home()?
            .join("kata")
            .join("stark")
            .join(format!("{COMMIT}-{}", &codegen::STAMP[..16]));
        let codegen = cache.join("codegen");
        fs::create_dir_all(&codegen)
            .map_err(|e| Error::Unavailable(format!("cannot create {}: {e}", codegen.display())))?;
        let scratch = tempfile::Builder::new()
            .prefix("run-")
            .tempdir_in(&cache)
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
        // SymX starts compilers. Use a Unix process group or the Windows job owned by the helper.
        let mut command = Command::new(&self.helper);
        #[cfg(unix)]
        command.process_group(0);
        #[cfg(windows)]
        if matches!(guard, codegen::Guard::Cold(_)) {
            command.arg("--rebuild");
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Unavailable(format!("cannot start {}: {e}", self.helper.display())))?;
        #[cfg(unix)]
        let group = Pid::from_child(&child);
        let mut stdin = child.stdin.take().expect("stdin is piped");
        let request = request.to_vec();
        // A helper that exits early closes its stdin; its exit status says why.
        thread::spawn(move || stdin.write_all(&request));
        let stdout = Drain::start(child.stdout.take().expect("stdout is piped"));
        let stderr = Drain::start(child.stderr.take().expect("stderr is piped"));
        let finished = wait(&mut child, Duration::from_secs_f64(config.timeout_s));
        // Anything the helper left running would hold the pipes open. Linux does not hand out a process group ID
        // while the group still has members, so this reaches only the helper's own group.
        #[cfg(unix)]
        let _ = kill_process_group(group, Signal::KILL);
        let grace = Duration::from_secs_f64(config.drain_s);
        let stdout = stdout.finish(grace);
        let log = String::from_utf8_lossy(&stderr.finish(grace)).into_owned();
        let status = finished.ok_or_else(|| {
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
        Ok(stdout)
    }
}

/// Reads a pipe on its own thread; what arrived is available even if the pipe never closes.
struct Drain {
    bytes: Arc<Mutex<Vec<u8>>>,
    closed: mpsc::Receiver<()>,
}

impl Drain {
    fn start(mut stream: impl Read + Send + 'static) -> Self {
        let bytes = Arc::new(Mutex::new(vec![]));
        let (done, closed) = mpsc::channel();
        let sink = Arc::clone(&bytes);
        thread::spawn(move || {
            let mut chunk = vec![0; 1 << 16];
            while let Ok(n @ 1..) = stream.read(&mut chunk) {
                sink.lock().expect("drain lock").extend_from_slice(&chunk[..n]);
            }
            let _ = done.send(());
        });
        Self { bytes, closed }
    }

    fn finish(self, grace: Duration) -> Vec<u8> {
        let _ = self.closed.recv_timeout(grace);
        std::mem::take(&mut *self.bytes.lock().expect("drain lock"))
    }
}

fn wait(child: &mut Child, limit: Duration) -> Option<std::process::ExitStatus> {
    let begin = Instant::now();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Some(status);
        }
        if begin.elapsed() > limit {
            #[cfg(unix)]
            let _ = kill_process_group(Pid::from_child(child), Signal::KILL);
            // The Windows helper owns a kill-on-close job covering its compiler processes.
            #[cfg(windows)]
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        thread::sleep(Duration::from_millis(20));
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

fn cache_home() -> Result<PathBuf, Error> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| Path::new(&home).join(".cache")));
    #[cfg(windows)]
    let cache = cache.or_else(|| env::var_os("LOCALAPPDATA").map(PathBuf::from));
    cache.ok_or_else(|| Error::Unavailable("set XDG_CACHE_HOME or HOME for Stark's compiled energy cache".into()))
}

// SymX, inside Stark, compiles its energy code with this compiler on first use and caches the result.
#[cfg(unix)]
fn compiler() -> Result<(), Error> {
    let named = env::var_os("CXX").into_iter().map(PathBuf::from);
    let usual = ["g++", "clang++", "c++"].into_iter().map(PathBuf::from);
    let path: Vec<PathBuf> = env::var_os("PATH").map_or_else(Vec::new, |p| env::split_paths(&p).collect());
    let found = |c: &Path| c.is_file() || path.iter().any(|dir| dir.join(c).is_file());
    if named.chain(usual).any(|c| found(&c)) {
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

    fn config() -> Config {
        Config {
            threads: 1,
            attempts: 1,
            halvings: 1,
            timeout_s: 0.3,
            drain_s: 2.,
            pin_stiffness_n_m: 1.,
            pin_tolerance_m: 1.,
            step_reach_m: 1.,
            continuation_steps: 1,
            max_bisections: 0,
        }
    }

    fn test_run(helper: PathBuf) -> Run {
        let dir = tempfile::tempdir().expect("temporary folder");
        Run {
            helper,
            codegen: dir.path().into(),
            output: dir.path().into(),
            _scratch: dir,
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_timeout_stops_what_the_helper_started() {
        let dir = tempfile::tempdir().expect("temporary folder");
        let helper = dir.path().join("helper");
        fs::write(&helper, "#!/bin/sh\nsleep 30 &\nsleep 30\n").expect("write helper");
        Command::new("chmod").arg("+x").arg(&helper).status().expect("chmod");
        let run = test_run(helper);
        let config = config();
        let begin = Instant::now();
        assert!(matches!(run.execute(b"", &config), Err(Error::Failed(m)) if m.contains("longer than")));
        assert!(begin.elapsed() < Duration::from_secs(2));
    }

    #[cfg(windows)]
    #[test]
    fn a_timeout_stops_the_helper_waiting_for_a_binary_request() -> std::io::Result<()> {
        let mut child = Command::new(env!("KATA_STARK_HELPER")).stdin(Stdio::piped()).spawn()?;
        // In text mode Ctrl-Z would signal EOF. The binary reader must keep waiting for the rest.
        child.stdin.as_mut().expect("piped").write_all(&[0x1a])?;
        let begin = Instant::now();
        assert!(wait(&mut child, Duration::from_secs_f64(config().timeout_s)).is_none());
        assert!(child.try_wait()?.is_some());
        assert!(begin.elapsed() < Duration::from_secs(2));
        Ok(())
    }

    #[test]
    fn invalid_time_limits_fail_before_launch() {
        let run = test_run(PathBuf::new());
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
                timeout_s,
                drain_s,
                ..config()
            };
            assert!(matches!(run.execute(b"", &bad), Err(Error::Failed(_))));
        }
    }
}
