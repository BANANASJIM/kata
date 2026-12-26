//! Persistent Python/CUDA worker process management and binary IPC.
use crate::frame::{self, Request};
use kata_physics::{BackendMeta, Config, Error, Problem, Reply};
use std::{
    collections::VecDeque,
    env,
    io::Read,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

const WORKER_SCRIPT: &str = include_str!("../worker/uipc_worker.py");
const PROBE_SCRIPT: &str = "\
import ctypes, sys, uipc
assert uipc.build_info()['cuda_backend'] and uipc.build_info()['version'] == sys.argv[1]
lib = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
assert lib.cuInit(0) == 0
count = ctypes.c_int(0)
assert lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
";
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const STDERR_TAIL_LINES: usize = 40;
static POOL: Mutex<Option<Worker>> = Mutex::new(None);

/// Interpreter used by the persistent worker, independent of later environment changes.
#[must_use]
pub fn worker_python() -> Option<PathBuf> {
    POOL.lock().ok()?.as_ref().map(|worker| worker.python.clone())
}

/// Resolves the Python interpreter that hosts `pyuipc` (checked in order:
/// `KATA_UIPC_PYTHON`, active `CONDA_PREFIX`, then `python3`/`python` on `PATH`).
#[must_use]
fn resolve_python() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("KATA_UIPC_PYTHON")
        && !explicit.is_empty()
    {
        let path = PathBuf::from(explicit);
        if path.components().count() > 1 {
            return std::path::absolute(path).ok();
        }
        return env::split_paths(&env::var_os("PATH")?)
            .map(|dir| dir.join(&path))
            .find(|candidate| candidate.is_file());
    }
    if let Some(prefix) = env::var_os("CONDA_PREFIX") {
        let bin = if cfg!(windows) {
            PathBuf::from(prefix).join("python.exe")
        } else {
            PathBuf::from(prefix).join("bin").join("python")
        };
        if bin.is_file() {
            return Some(bin);
        }
    }
    let path_var = env::var_os("PATH")?;
    let candidates: &[&str] = if cfg!(windows) {
        &["python.exe", "python3.exe"]
    } else {
        &["python3", "python"]
    };
    for dir in env::split_paths(&path_var) {
        for name in candidates {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Fast cached probe checking whether `pyuipc` and at least one CUDA device are reachable.
pub fn probe_available() -> bool {
    static CACHE: Mutex<Option<(PathBuf, bool)>> = Mutex::new(None);
    let Some(python) = resolve_python() else {
        return false;
    };
    let mut guard = CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((cached_path, cached_ok)) = guard.as_ref()
        && *cached_path == python
    {
        return *cached_ok;
    }
    let ok = run_probe(&python);
    *guard = Some((python, ok));
    ok
}

pub fn run_probe(python: &Path) -> bool {
    let Ok(mut child) = Command::new(python)
        .args(["-c", PROBE_SCRIPT, crate::VERSION])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if start.elapsed() < PROBE_TIMEOUT => thread::sleep(Duration::from_millis(20)),
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

struct Worker {
    python: PathBuf,
    child: Child,
    requests: mpsc::Sender<Request>,
    replies: mpsc::Receiver<std::io::Result<Vec<u8>>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl Worker {
    fn spawn(python: PathBuf, script: &str) -> Result<Self, Error> {
        let mut child = Command::new(&python)
            .args(["-u", "-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Unavailable(format!("cannot start uipc worker with {}: {e}", python.display())))?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stdin pipe unavailable".into()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stdout pipe unavailable".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stderr pipe unavailable".into()))?;

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        spawn_stderr_drain(stderr, Arc::clone(&stderr_tail));
        // Include blocked pipe writes in the same deadline as the solve and reply.
        let (requests, incoming) = mpsc::channel::<Request>();
        let (outgoing, replies) = mpsc::channel();
        thread::spawn(move || {
            for request in incoming {
                let result = request.write(&mut stdin).and_then(|()| frame::read(&mut stdout));
                if outgoing.send(result).is_err() {
                    break;
                }
            }
        });

        Ok(Self {
            python,
            child,
            requests,
            replies,
            stderr_tail,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn stderr_summary(&self) -> String {
        let Ok(guard) = self.stderr_tail.lock() else {
            return String::new();
        };
        guard.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    fn exchange(&self, frame: Request, timeout: Duration) -> Result<Vec<u8>, Error> {
        self.requests
            .send(frame)
            .map_err(|_| Error::Failed("uipc worker exited".into()))?;
        match self.replies.recv_timeout(timeout) {
            Ok(Ok(bytes)) => Ok(bytes),
            Ok(Err(err)) => Err(Error::Failed(format!("uipc worker I/O failed: {err}"))),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(Error::Failed(format!(
                "uipc worker timed out after {:.1} s",
                timeout.as_secs_f64()
            ))),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(Error::Failed("uipc worker exited unexpectedly".into())),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_stderr_drain(mut stderr: impl Read + Send + 'static, tail: Arc<Mutex<VecDeque<String>>>) {
    thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut pending = String::new();
        while let Ok(n @ 1..) = stderr.read(&mut buf) {
            pending.push_str(&String::from_utf8_lossy(&buf[..n]));
            while let Some(pos) = pending.find('\n') {
                let line = pending[..pos].trim().to_owned();
                pending.drain(..=pos);
                if !line.is_empty()
                    && let Ok(mut guard) = tail.lock()
                {
                    if guard.len() == STDERR_TAIL_LINES {
                        guard.pop_front();
                    }
                    guard.push_back(line);
                }
            }
        }
    });
}

/// Runs a solve on the single persistent CUDA worker, restarting automatically after a crash or timeout.
pub fn solve_persistent(problem: &Problem, config: &Config, meta: BackendMeta) -> Result<Reply, Error> {
    let python = resolve_python()
        .ok_or_else(|| Error::Unavailable("no Python interpreter found for kata-uipc (set KATA_UIPC_PYTHON)".into()))?;
    let mut guard = match POOL.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut recovered = poisoned.into_inner();
            *recovered = None;
            recovered
        }
    };
    run(&mut guard, &python, WORKER_SCRIPT, problem, config, meta)
}

fn run(
    guard: &mut Option<Worker>,
    python: &Path,
    script: &str,
    problem: &Problem,
    config: &Config,
    meta: BackendMeta,
) -> Result<Reply, Error> {
    let frame = Request::encode(problem, config)?;
    let timeout = Duration::try_from_secs_f64(config.timeout_s)
        .map_err(|e| Error::Failed(format!("invalid uipc timeout_s {}: {e}", config.timeout_s)))?;

    let needs_spawn = guard
        .as_mut()
        .is_none_or(|worker| worker.python != python || !worker.is_alive());
    if needs_spawn {
        *guard = None;
        *guard = Some(Worker::spawn(python.to_owned(), script)?);
    }

    let worker = guard
        .as_mut()
        .ok_or_else(|| Error::Failed("uipc worker failed to initialize".into()))?;
    let result = worker
        .exchange(frame, timeout)
        .and_then(|raw| frame::decode(&raw, problem, meta));
    if let Err(err) = result {
        let msg = format!(
            "{err} [worker Python: {}]\n{}",
            worker.python.display(),
            worker.stderr_summary()
        );
        *guard = None;
        return Err(Error::Failed(msg));
    }
    result
}

#[cfg(test)]
mod tests;
