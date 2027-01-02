//! Quasi-static equilibrium of soft and pinned bodies, solved by Stark in a child process.
//!
//! Stark ends its process on many errors, so it runs as the `kata-stark` program and a failure there
//! becomes a [`kata_physics::Error`] here instead of taking the caller down.
mod codegen;
mod contact;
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

    fn available(&self) -> Result<(), String> {
        process::helper().map(drop)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::all()
    }

    fn solve(&self, problem: &Problem, config: &Config) -> Result<Reply, Error> {
        solve(problem, config)
    }
}

fn solve_once(problem: &Problem, config: &Config) -> Result<wire::Attempt, Error> {
    let run = process::Run::prepare()?;
    let bytes = wire::encode(problem, config, &run.codegen, &run.output);
    let reply = run.execute(&bytes, config)?;
    wire::decode(&reply, problem)
}

pub fn solve(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    problem.validate()?;
    config.validate()?;
    if config.continuation_steps == 1 && config.max_bisections == 0 {
        return Ok(solve_once(problem, config)?.reply);
    }
    continuation::solve(problem, config)
}
