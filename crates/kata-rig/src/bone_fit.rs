//! Rigid bone-transform and sparse skin-weight decomposition (backed by `kata-dembones`).

pub use kata_dembones::{Input, Output, Params};

/// Fit rigid relative bone transforms and optional sparse skinning weights from rest geometry and deformed frames.
pub fn solve(input: &Input, params: &Params) -> Result<Output, String> {
    kata_dembones::solve(input, params)
}
