//! Surface of the parted crown: a recessed ridge along the seam and the columns that lead from it into the shell.

use glam::DVec3;

use super::seam::PartingLayout;
use crate::blend::{hermite, smoothstep01};
use crate::canopy::Shell;
use crate::canopy::rings::Station;
use crate::section::Wall;
use crate::sheet::ring::{Carry, LobePoints};

/// Heights of the two rows between ridge and first ring: valley fillet, then crown shoulder.
pub const CROWN_ROW_V: [f64; 2] = [0.28, 0.68];
/// Least wall thickness at the ridge, as a share of the local half thickness.
const MIN_RIDGE_WALL: f64 = 0.15;

/// The crown on the seam at one parameter.
pub struct RidgePoint {
    pub outer: DVec3,
    pub inner: DVec3,
    pub normal: DVec3,
    /// Height of the outer ridge above the seam.
    pub height: f64,
    /// The least wall thickness reduced the valley depth.
    pub depth_clamped: bool,
}

/// The crown as a surface over the way around the seam and the height from ridge to first ring.
pub struct CrownSurface<'a> {
    shell: &'a Shell<'a>,
    pub parting: &'a PartingLayout,
    /// Authored valley depth, else the mean root flute as a share of the crest.
    seam_depth_m: Option<f64>,
    root_flute: f64,
    /// Wall points of every strand's first two rings.
    rings: Vec<[LobePoints; 2]>,
}

/// One line of the crown from the ridge to the first ring, with the shell's own direction there.
pub struct Column {
    ridge: RidgePoint,
    leave: DVec3,
    base: DVec3,
    arrive: DVec3,
    /// From the inner to the outer wall at the first ring.
    wall: DVec3,
    pub tau: f64,
}

/// Point of a wall polyline at strip coordinate `u`.
fn along(points: &[DVec3], wall_u: &[f64], u: f64) -> DVec3 {
    let strip = (1..wall_u.len() - 1).take_while(|&k| wall_u[k] <= u).count();
    let share = (u - wall_u[strip]) / (wall_u[strip + 1] - wall_u[strip]);
    points[strip] * (1.0 - share) + points[strip + 1] * share
}

impl<'a> CrownSurface<'a> {
    pub fn new(
        shell: &'a Shell<'a>,
        parting: &'a PartingLayout,
        stations: [&Station; 2],
        seam_depth_m: Option<f64>,
        root_flute: f64,
    ) -> Self {
        Self {
            shell,
            parting,
            seam_depth_m,
            root_flute,
            rings: (0..shell.strands.len())
                .map(|i| stations.map(|station| shell.strand_points(&station.samples, i, station.u)))
                .collect(),
        }
    }

    pub fn ridge(&self, tau: f64) -> RidgePoint {
        let (seam, normal) = (self.parting.curve.sample(tau).pos, self.parting.normal(tau));
        let hth = self.parting.half_thickness(tau);
        let (crest, floor) = (self.shell.max_outer_y * hth, self.shell.min_inner_y * hth);
        let wanted = self.seam_depth_m.unwrap_or(self.root_flute * crest) * self.parting.valley(tau);
        let depth = if self.shell.ctx.section.closed {
            wanted.min(MIN_RIDGE_WALL.mul_add(-hth, crest - floor))
        } else {
            wanted
        };
        let height = crest - depth;
        RidgePoint {
            outer: seam + normal * height,
            inner: seam + normal * floor,
            normal,
            height,
            depth_clamped: depth < wanted,
        }
    }

    /// The column of strand `i` at strip coordinate `u`, counted from its left rim.
    pub fn column(&self, i: usize, u: f64) -> Column {
        let [low, high] = self.parting.bounds[i];
        let foot = self.parting.foot((high - low).mul_add(u, low));
        let [first, second] = &self.rings[i];
        let [outer_u, inner_u] = &self.shell.ctx.wall_u;
        let base = along(&first.outer, outer_u, u);
        let ridge = self.ridge(foot.tau);
        let reach = base.distance(ridge.outer);
        Column {
            leave: foot.away * reach,
            arrive: (along(&second.outer, outer_u, u) - base).normalize_or_zero() * reach,
            wall: if first.inner.is_empty() {
                DVec3::ZERO
            } else {
                base - along(&first.inner, inner_u, 1.0 - u)
            },
            base,
            ridge,
            tau: foot.tau,
        }
    }

    /// Morphs and root UV of a column whose first ring point carries `root`.
    pub fn carry(&self, column: &Column, root: &Carry, v: f64) -> Carry {
        self.parting.carry(column.tau).lerp(root, v)
    }
}

impl Column {
    /// Outer wall at height `v`: square to the seam's normal at the ridge, along the shell at the first ring.
    fn outer(&self, v: f64) -> DVec3 {
        hermite(self.ridge.outer, self.leave, self.base, self.arrive, v)
    }

    /// Offset from the outer to the inner wall at height `v`, which only closes at the free edge of an open crown.
    fn inward(&self, v: f64) -> DVec3 {
        let (ridge, base) = (self.ridge.outer - self.ridge.inner, self.wall);
        let normal = self.ridge.normal.lerp(base.normalize_or(self.ridge.normal), v);
        let thickness = (base.length() - ridge.length()).mul_add(smoothstep01(v), ridge.length());
        -normal.normalize_or(self.ridge.normal) * thickness
    }

    pub fn point(&self, v: f64, wall: Wall) -> DVec3 {
        match wall {
            Wall::Outer => self.outer(v),
            Wall::Inner => self.outer(v) + self.inward(v),
        }
    }
}
