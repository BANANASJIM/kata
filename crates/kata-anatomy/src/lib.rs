//! Anatomy read from an annotated character (landmarks, curves, sections, volumes and metrics), and body
//! structure and soft tissue: skeleton and muscles under a skin, soft-body equilibrium, muscle shaping, covers and
//! proportions.
pub mod cover;
mod extract;
mod frame;
pub mod muscle;
pub mod objects;
mod openings;
pub mod proportion;
mod schema;
pub mod structure;
mod surface;

pub use extract::extract_parts;
use extract::{Point, first_max, frontmost};
pub use schema::{
    Band, Bands, Chin, Confidence, ContourDef, Curve, CurveDef, CurveKind, Distribution, End, Error, Eyes, Facing,
    Find, Found, Front, Hints, Landmark, LandmarkDef, Levels, Measure, Metric, MetricDef, Openings, Outline, Position,
    Positions, Report, Scale, Section, SectionDef, Shape, Side, Standard, Structure, SupportDef, SurfacePoint, Target,
    Unknown, VolumeDef,
};
