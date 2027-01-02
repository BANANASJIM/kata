//! Starting programs and stopping them.
use process_wrap::std::{ChildWrapper, CommandWrap, KillOnDrop};
use std::{
    io::{self, Read, Write},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

pub struct Output {
    /// None if it ran out of time and was stopped.
    pub status: Option<ExitStatus>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

fn command(program: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// Starts a program to talk to while it runs. Ctrl-C in the terminal reaches it too. The caller stops it.
pub fn start(program: &Path, args: &[&str]) -> io::Result<Child> {
    command(program, args).spawn()
}

/// Runs a program with `input` until it ends, or for at most `limit`. In the end it is stopped with all it started, and
/// `grace` is how long its last output may take to arrive.
pub fn run(program: &Path, args: &[&str], input: &[u8], limit: Duration, grace: Duration) -> io::Result<Output> {
    let mut child = spawn_group(command(program, args))?;
    let mut stdin = child.stdin().take().expect("stdin is piped");
    let stdout = Drain::start(child.stdout().take().expect("stdout is piped"));
    let stderr = Drain::start(child.stderr().take().expect("stderr is piped"));
    let input = input.to_vec();
    // A program that exits early closes its stdin; its exit status says why.
    thread::spawn(move || stdin.write_all(&input));
    let begin = Instant::now();
    let status = loop {
        // The program itself. The group can hold what it started and left behind, which need not end.
        let status = child.inner_mut().inner_mut().try_wait()?;
        if status.is_some() || begin.elapsed() > limit {
            break status;
        }
        thread::sleep(Duration::from_millis(20));
    };
    // Stops what still runs. A program that it left running would hold the pipes open.
    drop(child);
    Ok(Output {
        status,
        stdout: stdout.finish(grace),
        stderr: stderr.finish(grace),
    })
}

fn spawn_group(command: Command) -> io::Result<Box<dyn ChildWrapper>> {
    let mut command = CommandWrap::from(command);
    #[cfg(unix)]
    command.wrap(process_wrap::std::ProcessGroup::leader());
    #[cfg(windows)]
    command.wrap(process_wrap::std::JobObject);
    command.wrap(KillOnDrop).spawn()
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

// The programs run here are this test binary itself, with the name of one of the ignored tests.
#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    const SLEEP: Duration = Duration::from_secs(30);

    fn own(test: &str, limit: Duration) -> Output {
        let program = env::current_exe().expect("the test binary");
        let args = ["--ignored", "--exact", "--nocapture", test];
        run(&program, &args, b"hello", limit, Duration::from_secs(2)).expect("runs")
    }

    #[expect(
        clippy::zombie_processes,
        reason = "the tests are whether it is stopped from outside"
    )]
    fn start_another() {
        // It inherits stdout, which stays open for as long as it runs.
        Command::new(env::current_exe().expect("the test binary"))
            .args(["--ignored", "--exact", "--nocapture", "process::tests::sleeps"])
            .spawn()
            .expect("starts");
    }

    #[test]
    #[ignore = "a program for the other tests"]
    fn echoes() {
        let text = io::read_to_string(io::stdin()).expect("text");
        io::stderr().write_all(text.as_bytes()).expect("stderr");
    }

    #[test]
    #[ignore = "a program for the other tests"]
    fn sleeps() {
        thread::sleep(SLEEP);
    }

    #[test]
    #[ignore = "a program for the other tests"]
    fn starts_another_and_sleeps() {
        start_another();
        io::stdout().write_all(b"started\n").expect("stdout");
        thread::sleep(SLEEP);
    }

    #[test]
    #[ignore = "a program for the other tests"]
    fn starts_another_and_ends() {
        start_another();
    }

    #[test]
    fn a_program_gets_its_input_and_returns_its_output() {
        let output = own("process::tests::echoes", SLEEP);
        assert!(output.status.is_some_and(|status| status.success()));
        assert!(String::from_utf8_lossy(&output.stderr).contains("hello"));
    }

    #[test]
    fn a_timeout_stops_what_the_program_started() {
        let begin = Instant::now();
        let output = own("process::tests::starts_another_and_sleeps", Duration::from_secs(3));
        assert!(output.status.is_none());
        assert!(String::from_utf8_lossy(&output.stdout).contains("started"));
        // Waiting for the pipe to close would take another two seconds.
        assert!(begin.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn what_a_program_left_running_is_stopped_and_not_waited_for() {
        let begin = Instant::now();
        let output = own("process::tests::starts_another_and_ends", SLEEP);
        assert!(output.status.is_some_and(|status| status.success()));
        assert!(begin.elapsed() < Duration::from_secs(5));
    }
}
