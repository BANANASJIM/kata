//! Anime hair card sweeping, continuous canopy detachment, and paired-rail lofting from unified edge-curve IR.

pub mod builder;
pub mod loft;
pub mod section;

mod blend;
mod canopy;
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

pub use canopy::canopy;
pub use cards::cards;
pub use findings::Around;
pub use report::{
    CanopyReport, CardsReport, Extreme, ForkRecord, PartingRecord, SeamRecord, SweepDiagnostics, Zone, ZoneFold,
};
pub use spec::{CanopySpec, CardsSpec};

/// A probe.
#[must_use]
pub fn probe(x: f64) -> f64 {
    let x = x.sin();
    x.mul_add(2.0, 1.0)
}
