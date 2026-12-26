//! Anatomy read from an annotated character (landmarks, curves, sections, volumes and metrics), and body
//! structure: skeleton and muscles under a skin, muscle shaping, covers and proportions.
mod body_extract;
pub mod cover;
pub mod cuff;
mod extract;
mod frame;
pub mod muscle;
mod openings;
pub mod proportion;
mod schema;
pub mod structure;
mod surface;

pub use extract::extract_parts;
use extract::{Point, first_max, frontmost};
pub use schema::{
    Band, Bands, BodyEnd, BodySpec, Chin, Confidence, ContourDef, CuffRoleSpec, CuffSide, Curve, CurveDef, CurveKind,
    Distribution, End, Error, Eyes, Facing, Find, Found, Front, Hints, Landmark, LandmarkDef, Levels, LimbSectionSpec,
    Measure, Metric, MetricDef, Openings, Outline, Position, Positions, Report, Scale, Section, SectionDef, Shape,
    Side, Standard, Structure, SupportDef, SurfacePoint, Target, TorsoSectionMode, TorsoSectionSpec, Unknown,
    VolumeDef,
};
