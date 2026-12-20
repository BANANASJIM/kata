//! Direct structured `{open_pbr, kata_toon, draw}` material ingestion, path binding, ramp packing and coverage.

mod bind;
mod parse;
mod ramp;
mod types;

pub use bind::{base_factor, bind, coverage};
pub use parse::prepare;
pub use ramp::{ramp_bounds, rows};
pub use types::{
    BlendMode, ChannelType, CompareOp, Component, CoreSurface, Coverage, Defaulted, DrawState, Encoding, Interpolation,
    Loss, OutlineMode, Prepared, Sampling, Source, StencilKey, StencilOp, StructuredMaterial, TextureBinding,
};
