//! Single soft-body solver backend adapter; swapping the solver touches only this file.
use kata_physics::{BackendMeta, Config, Error, Problem, Reply, Solver};

pub fn meta() -> BackendMeta {
    kata_stark::Stark.meta()
}

pub fn solve(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    kata_stark::Stark.solve(problem, config)
}
