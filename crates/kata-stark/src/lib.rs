//! Quasi-static equilibrium of soft and pinned bodies, solved by Stark in a child process.
//!
//! Stark ends its process on many errors, so it runs as the `kata-stark` program and a failure there
//! becomes a [`kata_physics::Error`] here instead of taking the caller down.
mod codegen;
mod continuation;
mod process;
mod wire;

use kata_physics::{BackendMeta, Capabilities, Config, Error, Problem, Reply, Solver};

/// The Stark commit the helper was built from.
pub const COMMIT: &str = env!("KATA_STARK_COMMIT");

/// Stark backend implementing the solver-neutral [`Solver`] trait.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stark;

impl Solver for Stark {
    fn name(&self) -> &'static str {
        "stark"
    }

    fn meta(&self) -> BackendMeta {
        BackendMeta {
            name: self.name(),
            version: COMMIT,
        }
    }

    fn available(&self) -> bool {
        true
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::all()
    }

    fn solve(&self, problem: &Problem, config: &Config) -> Result<Reply, Error> {
        solve(problem, config)
    }
}

fn solve_once(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    let run = process::Run::prepare()?;
    let bytes = wire::encode(problem, config, &run.codegen, &run.output);
    let reply = run.execute(&bytes, config)?;
    wire::decode(&reply, problem)
}

pub fn solve(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    problem.validate()?;
    config.validate()?;
    let steps = config.continuation_steps;
    if steps == 1 {
        return solve_once(problem, config);
    }
    let mut current: Vec<Vec<[f64; 3]>> = problem.bodies.iter().map(|b| b.start.clone()).collect();
    let mut total_newton = 0_u32;
    let mut total_retries = 0_u32;
    let mut total_seconds = 0.0_f64;
    let mut last_reply = None;
    for step in 1..=steps {
        let t = f64::from(step) / f64::from(steps);
        let sub = continuation::step_problem(problem, &current, t);
        let reply = solve_once(&sub, config)?;
        total_newton = total_newton.saturating_add(reply.newton_steps);
        total_retries = total_retries.saturating_add(reply.retries);
        total_seconds += reply.seconds;
        current.clone_from(&reply.positions);
        last_reply = Some(reply);
    }
    let mut final_reply = last_reply.expect("steps >= 1");
    final_reply.newton_steps = total_newton;
    final_reply.retries = total_retries;
    final_reply.seconds = total_seconds;
    Ok(final_reply)
}
