//! Anime hair card sweeping and paired-rail lofting from unified edge-curve IR.

pub mod builder;
pub mod loft;
pub mod section;

mod blend;
mod cards;
mod cover;
mod cut;
mod diag;
mod findings;
mod fork;
mod report;
mod sheet;
mod spec;
mod station;
mod sweep;
mod taper;
mod uv;

pub use cards::cards;
pub use findings::Around;
pub use report::{CardsReport, Extreme, ForkRecord, SweepDiagnostics, Zone, ZoneFold};
pub use spec::CardsSpec;
