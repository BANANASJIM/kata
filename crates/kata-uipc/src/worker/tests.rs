use super::*;
use crate::{
    Uipc,
    tests::{sample_config, sample_tet_problem},
};
use kata_physics::Solver;
use std::time::Instant;

const ECHO: &str = r"
import sys
from worker.uipc_worker import _read_frame, _write_frame
def echo():
    request = _read_frame(sys.stdin.buffer)
    if request is None:
        return False
    positions = [b['rest'] for b in request['problem']['bodies']]
    _write_frame(sys.stdout.buffer, dict(converged=True, newton_steps=1, retries=0,
                 bisections=0, target_fraction=1, seconds=0, residual_n=0, positions=positions))
    return True
";

fn large_problem(n: u32) -> Problem {
    let mut p = sample_tet_problem();
    let b = &mut p.bodies[0];
    b.rest = (0..n)
        .map(|i| {
            let x = f64::from(i);
            [x.sin(), x.cos(), x.mul_add(0.1, 0.32)]
        })
        .collect();
    b.target.clone_from(&b.rest);
    b.start.clone_from(&b.rest);
    b.triangles = (2..n).map(|i| [i - 2, i - 1, i]).collect();
    b.surface_points = n;
    b.tets.clear();
    b.shape.clear();
    b.volume.clear();
    b.volume_density = 0.;
    b.solid_moduli = [0.; 2];
    b.membrane_moduli = [20., 40.];
    b.pin_groups.clear();
    p
}

#[test]
fn python_round_trip_preserves_bits_in_empty_and_large_position_arrays() {
    let python = resolve_python().expect("python");
    let mut pool = None;
    let script = format!("{ECHO}\nwhile echo(): pass");
    let mut problem = large_problem(20_000);
    problem.bodies[0].rest[0] = [-0., f64::from_bits(1), f64::MAX];
    problem.bodies.push(large_problem(0).bodies.remove(0));
    for _ in 0..2 {
        let reply = run(&mut pool, &python, &script, &problem, &sample_config(), Uipc.meta()).expect("echo");
        assert_eq!(reply.positions.len(), 2);
        assert_eq!(reply.positions[1], [] as [[f64; 3]; 0]);
        for (x, y) in reply.positions[0].iter().zip(&problem.bodies[0].rest) {
            assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
        }
    }
}

#[test]
fn blocked_write_crash_and_corrupt_reply_release_the_pool() {
    let python = resolve_python().expect("python");
    for (script, timeout) in [
        ("import time; time.sleep(30)", 0.1),
        ("import sys; sys.exit(2)", 5.),
        ("import sys; sys.stdout.buffer.write(b'xxxx')", 5.),
    ] {
        let mut pool = None;
        let config = Config {
            timeout_s: timeout,
            ..sample_config()
        };
        let err =
            run(&mut pool, &python, script, &large_problem(20_000), &config, Uipc.meta()).expect_err("failed exchange");
        assert!(err.to_string().contains(&python.display().to_string()));
        assert!(pool.is_none());
        run(
            &mut pool,
            &python,
            &format!("{ECHO}\necho()"),
            &sample_tet_problem(),
            &sample_config(),
            Uipc.meta(),
        )
        .expect("fresh process");
    }
}

const JSON_ECHO: &str = r"
import json, struct, sys
import numpy as np
def echo():
    size = sys.stdin.buffer.read(4)
    if not size:
        return False
    problem, config = json.loads(sys.stdin.buffer.read(struct.unpack('<I',size)[0]))
    positions = [np.asarray(b['rest']).tolist() for b in problem['bodies']]
    data = json.dumps(positions, separators=(',', ':')).encode()
    sys.stdout.buffer.write(struct.pack('<I',len(data)))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    return True
";

fn measure(problem: &Problem, binary: bool) -> (Duration, usize) {
    let python = resolve_python().expect("python");
    let echo = if binary { ECHO } else { JSON_ECHO };
    let script = format!(
        "{echo}\nimport tracemalloc\ntracemalloc.start()\necho()\nprint(tracemalloc.get_traced_memory()[1], file=sys.stderr)\ntracemalloc.stop()\nwhile echo(): pass"
    );
    let worker = Worker::spawn(python, &script).expect("spawn");
    let config = sample_config();
    let round_trip = || {
        let start = Instant::now();
        let request = if binary {
            Request::encode(problem, &config).expect("encode")
        } else {
            let data = serde_json::to_vec(&(problem, &config)).expect("json");
            let header = u32::try_from(data.len()).expect("fits").to_le_bytes().to_vec();
            Request { header, data }
        };
        let bytes = worker.exchange(request, Duration::from_secs(30)).expect("exchange");
        let positions: Vec<Vec<[f64; 3]>> = if binary {
            frame::decode(&bytes, problem, Uipc.meta()).expect("decode").positions
        } else {
            serde_json::from_slice(&bytes).expect("JSON positions")
        };
        let elapsed = start.elapsed();
        assert_eq!(positions[0].len(), problem.bodies[0].rest.len());
        elapsed
    };
    round_trip(); // Profile Python allocations separately from steady-state wall time.
    let mut times = [Duration::ZERO; 5];
    times.fill_with(round_trip);
    times.sort_unstable();
    (
        times[times.len() / 2],
        worker.stderr_summary().parse().expect("peak Python bytes"),
    )
}

#[test]
#[ignore = "release-mode IPC benchmark with Python and NumPy"]
fn benchmark_binary_round_trip() {
    for n in [20_000, 50_000] {
        let problem = large_problem(n);
        let (json, json_peak) = measure(&problem, false);
        let (binary, binary_peak) = measure(&problem, true);
        let speedup = json.div_duration_f64(binary);
        eprintln!(
            "{n} vertices, median of 5: JSON {json:?}, binary {binary:?}, {speedup:.1}x; Python peak bytes {json_peak} -> {binary_peak}"
        );
        assert!(binary_peak < json_peak);
        assert!(speedup >= 10.);
    }
}
