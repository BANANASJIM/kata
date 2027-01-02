//! Reports returned next to the swept meshes.

use serde::Serialize;

use crate::section::TipMode;

/// An extreme value and its place; `column` is a section vertex index.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Extreme {
    pub value: f64,
    /// Index as in `face["curve_index"]`, or -1 when nothing qualified.
    pub strand: i32,
    pub segment: u32,
    /// Ring index within the strand, counted from its root.
    pub station: u32,
    pub curve_u: f64,
    pub column: u32,
}

/// An edge between two zones counts for the later one, so `Body` holds only folds between body faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Zone {
    #[default]
    Body,
    /// Fan from a parent ring to its children's merged ring.
    ForkStitch,
    /// The rings over which neighbors separate, below a fork, with the side walls of the cleft.
    Release,
    RootCap,
    Tip,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ZoneFold {
    pub zone: Zone,
    /// Largest angle between the normals of two faces that share an edge and its smooth groups.
    pub max_fold_deg: Extreme,
    pub min_ring_dihedral_deg: Extreme,
    pub degenerate_triangles: usize,
    /// Outer polygons with an inward triangle or opposing triangles across the diagonal.
    pub inverted_faces: usize,
    /// The first such polygon and its largest angle to the outward direction or across the diagonal in degrees.
    pub first_inverted: Option<Extreme>,
}

impl ZoneFold {
    pub(crate) const fn empty(zone: Zone) -> Self {
        Self {
            zone,
            max_fold_deg: Extreme::none(0.0),
            min_ring_dihedral_deg: Extreme::none(180.0),
            degenerate_triangles: 0,
            inverted_faces: 0,
            first_inverted: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SweepDiagnostics {
    /// Largest angle between consecutive guide segments; `station` is the guide vertex index within the segment.
    pub max_segment_turn_deg: Extreme,
    /// Movement of one column across one station interval, along the outward normal and the transverse axis.
    pub max_normal_step_m: Extreme,
    pub max_lateral_step_m: Extreme,
    pub zones: Vec<ZoneFold>,
    pub open_boundary_loops: usize,
    pub open_boundary_edges: usize,
    pub nonmanifold_edges: usize,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ForkRecord {
    pub strand: i32,
    pub parent_segment: u32,
    pub children: u32,
    pub junction_u: f64,
    pub release_end_u: f64,
    pub release_len_m: f64,
    /// Whether the shortest child is too short for the full `release_aspect`.
    pub release_clamped: bool,
    pub stitch_span_m: f64,
    pub max_fold_deg: Extreme,
    /// Largest column step of the children across one release interval.
    pub max_normal_step_m: Extreme,
}

/// Report returned by [`cards`](crate::cards).
#[derive(Clone, Debug, Serialize)]
pub struct CardsReport {
    pub strands: usize,
    pub segments: usize,
    pub splits: usize,
    pub section: String,
    pub tip: TipMode,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
    pub max_aspect_distortion: f64,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cover: Option<CoverReport>,
    pub diagnostics: SweepDiagnostics,
    pub forks: Vec<ForkRecord>,
}

/// How the strands lie under the layer that is to cover them.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CoverReport {
    /// How many were held against it.
    pub strands: usize,
    /// How many run under it somewhere, and how many lie outside it somewhere.
    pub under: usize,
    pub outside: usize,
}
