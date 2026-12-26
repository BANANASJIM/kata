//! Persistent Python/CUDA worker process management and framed JSON IPC.
use kata_physics::{BackendMeta, Config, Error, Problem, Reply};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    env,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

const WORKER_SCRIPT: &str = include_str!("../worker/uipc_worker.py");
const PROBE_SCRIPT: &str = "\
import ctypes, sys, uipc
lib = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
assert lib.cuInit(0) == 0
count = ctypes.c_int(0)
assert lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
";
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const STDERR_TAIL_LINES: usize = 40;
const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;

#[derive(Serialize)]
struct WorkerRequest<'a> {
    problem: &'a Problem,
    config: &'a Config,
}

#[derive(Deserialize)]
struct WorkerReplyPayload {
    converged: bool,
    newton_steps: u32,
    retries: u32,
    residual_n: f64,
    seconds: f64,
    positions: Vec<Vec<[f64; 3]>>,
}

#[derive(Deserialize)]
struct WorkerResponse {
    ok: bool,
    reply: Option<WorkerReplyPayload>,
    error: Option<String>,
}

/// Resolves the Python interpreter that hosts `pyuipc` (checked in order:
/// `KATA_UIPC_PYTHON`, active `CONDA_PREFIX`, then `python3`/`python` on `PATH`).
pub fn resolve_python() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("KATA_UIPC_PYTHON")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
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
    if let Ok(guard) = CACHE.lock()
        && let Some((cached_path, cached_ok)) = guard.as_ref()
        && *cached_path == python
    {
        return *cached_ok;
    }
    let ok = run_probe(&python);
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some((python, ok));
    }
    ok
}

pub fn run_probe(python: &Path) -> bool {
    let Ok(mut child) = Command::new(python)
        .args(["-c", PROBE_SCRIPT])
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

pub fn encode_frame(problem: &Problem, config: &Config) -> Result<Vec<u8>, Error> {
    let payload = serde_json::to_vec(&WorkerRequest { problem, config })
        .map_err(|e| Error::Failed(format!("failed to serialize uipc request: {e}")))?;
    let len =
        u32::try_from(payload.len()).map_err(|_| Error::Failed("uipc request exceeds 4 GiB frame limit".into()))?;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

pub fn decode_response(bytes: &[u8], problem: &Problem, meta: BackendMeta) -> Result<Reply, Error> {
    let response: WorkerResponse =
        serde_json::from_slice(bytes).map_err(|e| Error::Failed(format!("invalid uipc worker reply JSON: {e}")))?;
    if !response.ok {
        let msg = response
            .error
            .unwrap_or_else(|| "uipc worker returned an unspecified error".into());
        return Err(Error::Failed(format!("uipc solve failed: {msg}")));
    }
    let payload = response
        .reply
        .ok_or_else(|| Error::Failed("uipc worker reply missing payload".into()))?;
    if payload.positions.len() != problem.bodies.len() {
        return Err(Error::Failed(format!(
            "uipc reply body count {} does not match request {}",
            payload.positions.len(),
            problem.bodies.len()
        )));
    }
    for (idx, (solved, body)) in payload.positions.iter().zip(&problem.bodies).enumerate() {
        if solved.len() != body.rest.len() {
            return Err(Error::Failed(format!(
                "uipc reply body {idx} point count {} does not match request {}",
                solved.len(),
                body.rest.len()
            )));
        }
        if solved.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Failed(format!("uipc reply body {idx} has non-finite positions")));
        }
    }
    if !payload.residual_n.is_finite() || !payload.seconds.is_finite() {
        return Err(Error::Failed("uipc reply has non-finite residual or timing".into()));
    }
    Ok(Reply {
        backend: meta,
        converged: payload.converged,
        newton_steps: payload.newton_steps,
        retries: payload.retries,
        bisections: 0,
        target_fraction: 1.,
        residual_n: payload.residual_n,
        seconds: payload.seconds,
        positions: payload.positions,
    })
}

struct Worker {
    python: PathBuf,
    child: Child,
    stdin: ChildStdin,
    replies: mpsc::Receiver<Result<Vec<u8>, String>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl Worker {
    fn spawn(python: PathBuf) -> Result<Self, Error> {
        let mut child = Command::new(&python)
            .args(["-u", "-c", WORKER_SCRIPT])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Unavailable(format!("cannot start uipc worker with {}: {e}", python.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stdin pipe unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stdout pipe unavailable".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| Error::Failed("uipc worker stderr pipe unavailable".into()))?;

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        spawn_stderr_drain(stderr, Arc::clone(&stderr_tail));
        let replies = spawn_frame_reader(stdout);

        Ok(Self {
            python,
            child,
            stdin,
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

    fn exchange(&mut self, frame: &[u8], timeout: Duration) -> Result<Vec<u8>, Error> {
        self.stdin
            .write_all(frame)
            .and_then(|()| self.stdin.flush())
            .map_err(|e| {
                let tail = self.stderr_summary();
                Error::Failed(format!("failed sending request to uipc worker: {e}\n{tail}"))
            })?;
        match self.replies.recv_timeout(timeout) {
            Ok(Ok(bytes)) => Ok(bytes),
            Ok(Err(msg)) => {
                let tail = self.stderr_summary();
                Err(Error::Failed(format!("uipc worker terminated: {msg}\n{tail}")))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let tail = self.stderr_summary();
                Err(Error::Failed(format!(
                    "uipc worker timed out after {:.1} s\n{tail}",
                    timeout.as_secs_f64()
                )))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let tail = self.stderr_summary();
                Err(Error::Failed(format!("uipc worker exited unexpectedly\n{tail}")))
            }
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

fn spawn_frame_reader(mut stdout: ChildStdout) -> mpsc::Receiver<Result<Vec<u8>, String>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut header = [0u8; 4];
        loop {
            if let Err(err) = stdout.read_exact(&mut header) {
                let _ = tx.send(Err(format!("stdout read failed: {err}")));
                break;
            }
            let len = u32::from_le_bytes(header) as usize;
            if len > MAX_FRAME_BYTES {
                let _ = tx.send(Err(format!("reply frame exceeds maximum size ({len} bytes)")));
                break;
            }
            let mut body = vec![0u8; len];
            if let Err(err) = stdout.read_exact(&mut body) {
                let _ = tx.send(Err(format!("stdout payload read failed: {err}")));
                break;
            }
            if tx.send(Ok(body)).is_err() {
                break;
            }
        }
    });
    rx
}

/// Runs a solve on the single persistent CUDA worker, restarting automatically after a crash or timeout.
pub fn solve_persistent(problem: &Problem, config: &Config, meta: BackendMeta) -> Result<Reply, Error> {
    static POOL: Mutex<Option<Worker>> = Mutex::new(None);

    let python = resolve_python()
        .ok_or_else(|| Error::Unavailable("no Python interpreter found for kata-uipc (set KATA_UIPC_PYTHON)".into()))?;
    let frame = encode_frame(problem, config)?;
    let timeout = Duration::try_from_secs_f64(config.timeout_s)
        .map_err(|e| Error::Failed(format!("invalid uipc timeout_s {}: {e}", config.timeout_s)))?;

    let mut guard = match POOL.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut recovered = poisoned.into_inner();
            *recovered = None;
            recovered
        }
    };
    let needs_spawn = guard
        .as_mut()
        .is_none_or(|worker| worker.python != python || !worker.is_alive());
    if needs_spawn {
        *guard = Some(Worker::spawn(python)?);
    }

    let worker = guard
        .as_mut()
        .ok_or_else(|| Error::Failed("uipc worker failed to initialize".into()))?;
    let raw = match worker.exchange(&frame, timeout) {
        Ok(bytes) => bytes,
        Err(err) => {
            // Drop dead or timed-out worker so the next call gets a clean process.
            *guard = None;
            return Err(err);
        }
    };
    drop(guard);
    decode_response(&raw, problem, meta)
}
