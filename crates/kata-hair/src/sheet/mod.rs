//! The one model of lobes that part from a common sheet, shared by canopy seams and forks.
//!
//! Every ring is `P = (1 - omega) * W + omega * N`: `W` is the shape while the lobe is part of the sheet, `N` the
//! lobe's own section on its guide, and `omega` the C1 opening of the seams beside it.

pub mod cleft;
pub mod opening;
pub mod ring;
pub mod row;
