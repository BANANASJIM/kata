//! Stitch sites live on material courses. Keep the cut metric independent
//! of the thread so excess length can buckle between needle holes.
use super::{Assembly, Boundary, Draft, Edge, Interface, Side, Vec3, arc, boundary, one};
use glam::Quat;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sewing {
    pub steps: u32,
    #[serde(default)]
    pub preview: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Elastic {
    pub ratio: f32,
    pub stiffness: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Machine {
    pitch: f32,
    #[serde(default = "one")]
    feed: f32,
    pub tension: f32,
    #[serde(default)]
    rows: Vec<f32>,
    pub elastic: Option<Elastic>,
    #[serde(default)]
    pub foot: f32,
    #[serde(default)]
    lift: f32,
    turn: Option<f32>,
    #[serde(default)]
    pub press: f32,
}

#[derive(Serialize)]
pub struct Stitch {
    pub ends: Edge,
    pub fed_m: f32,
}

#[derive(Serialize)]
pub struct Track {
    pub vertices: Vec<usize>,
    pub stitches: Vec<Stitch>,
    pub inset_m: f32,
}

pub(super) struct Hem {
    pub line: Vec<usize>,
    pub stride: isize,
    pub press: f32,
}

struct Courses {
    edge: Vec<usize>,
    stride: isize,
    depth: Vec<f32>,
}

impl Courses {
    fn new(a: &Assembly, side: &Interface) -> Result<Self, String> {
        let [e @ Boundary { panel, edge, .. }] = side.edges.as_slice() else {
            return Err("machine needs a single directed grid edge or range".into());
        };
        let chart = &a.layout[panel];
        let width = isize::try_from(chart.columns).expect("grid width");
        let (stride, count) = match edge {
            Side::Top => (width, chart.rows),
            Side::Bottom => (-width, chart.rows),
            Side::Left => (1, chart.columns),
            Side::Right => (-1, chart.columns),
        };
        let edge = boundary(&a.layout, e)?;
        let mut depth = vec![0.];
        let mut i = edge[0];
        for _ in 1..count {
            let j = i.wrapping_add_signed(stride);
            depth.push(depth[depth.len() - 1] + a.rest[i].distance(a.rest[j]));
            i = j;
        }
        Ok(Self { edge, stride, depth })
    }

    fn nearest(&self, target: f32) -> Result<usize, String> {
        let n = self.depth.len();
        if !(0. ..=self.depth[n - 1]).contains(&target) {
            return Err("thread row outside panel".into());
        }
        let i = self.depth.partition_point(|&d| d < target);
        Ok(if i > 0 && target < self.depth[i].midpoint(self.depth[i - 1]) {
            i - 1
        } else {
            i
        })
    }

    fn line(&self, row: usize) -> Vec<usize> {
        let offset = self.stride * isize::try_from(row).expect("grid row");
        self.edge.iter().map(|i| i.wrapping_add_signed(offset)).collect()
    }

    fn turn(&self, a: &mut Assembly, row: usize, angle: f32, press: f32) -> Result<(), String> {
        if row == 0 || row + 1 >= self.depth.len() || angle.abs() >= 180. {
            return Err("turn needs a resolved allowance, an inside course and an angle in (-180,180)".into());
        }
        let line = self.line(row);
        let positions = &mut a.strip.positions;
        for (k, &i) in line.iter().enumerate() {
            let p = Vec3::from(positions[i]);
            let tangent = Vec3::from(positions[line[(k + 1).min(line.len() - 1)]])
                - Vec3::from(positions[line[k.saturating_sub(1)]]);
            let axis = tangent.try_normalize().ok_or("collapsed allowance")?;
            let rotate = Quat::from_axis_angle(axis, angle.to_radians());
            let mut j = i;
            for _ in 0..row {
                j = j.wrapping_add_signed(-self.stride);
                positions[j] = (p + rotate * (Vec3::from(positions[j]) - p)).to_array();
            }
        }
        a.hems.push(Hem {
            line,
            stride: self.stride,
            press,
        });
        Ok(())
    }
}

fn segments(line: &[usize]) -> Vec<Edge> {
    line.windows(2).map(|p| [p[0], p[1]]).collect()
}

impl Machine {
    fn run(&self, a: &mut Assembly, side: &Interface, id: &super::Id) -> Result<(), String> {
        if self.pitch <= 0.
            || self.feed <= 0.
            || self.tension < 0.
            || self.foot < 0.
            || self.press < 0.
            || self
                .elastic
                .as_ref()
                .is_some_and(|e| e.ratio <= 0. || e.stiffness <= 0.)
            || self.press > 0. && self.turn.is_none()
        {
            return Err(
                "use positive pitch, feed and elastic values, nonnegative tension, foot and press, press requires turn"
                    .into(),
            );
        }
        let courses = Courses::new(a, side)?;
        let seam = if let Some(angle) = self.turn {
            let row = courses.nearest(side.allowance)?;
            courses.turn(a, row, angle, self.press)?;
            a.edges.insert(id.clone(), segments(&courses.line(row)));
            row
        } else {
            0
        };
        let rows = if self.rows.is_empty() { &[0.][..] } else { &self.rows };
        let mut tracks: Vec<Track> = vec![];
        for &offset in rows {
            let row = courses.nearest(courses.depth[seam] + offset)?;
            let inset_m = courses.depth[row];
            let line = courses.line(row);
            if tracks.iter().any(|t| t.vertices == line) {
                return Err("thread rows coincide, refine the panel".into());
            }
            let vertices = line;
            let lengths = arc(&a.rest, &segments(&vertices));
            let mut start = 0;
            let mut stitches = vec![];
            let mut target = self.pitch;
            for end in 1..vertices.len() {
                if end + 1 < vertices.len() && lengths[end].midpoint(lengths[end + 1]) < target {
                    continue;
                }
                let ends = [vertices[start], vertices[end]];
                let fed_m = (lengths[end] - lengths[start]) / self.feed;
                if fed_m <= 0. {
                    return Err("zero stitch length".into());
                }
                if self.lift != 0. && end > start + 1 {
                    let i = vertices[usize::midpoint(start, end)];
                    let [p, q] = ends.map(|v| Vec3::from(a.strip.positions[v]));
                    let here = Vec3::from(a.strip.positions[i]);
                    let step = if row + 1 == courses.depth.len() {
                        -courses.stride
                    } else {
                        courses.stride
                    };
                    let across = Vec3::from(a.strip.positions[i.wrapping_add_signed(step)]) - here;
                    let normal = across.cross(q - p).normalize_or_zero();
                    let lift = if stitches.len().is_multiple_of(2) {
                        self.lift
                    } else {
                        -self.lift
                    };
                    a.strip.positions[i] = (here + lift * normal).to_array();
                }
                stitches.push(Stitch { ends, fed_m });
                start = end;
                target += self.pitch;
            }
            tracks.push(Track {
                vertices,
                stitches,
                inset_m,
            });
        }
        a.tracks.insert(id.clone(), tracks);
        Ok(())
    }
}

impl Assembly {
    pub(super) fn sew(&mut self, draft: &Draft) -> Result<(), String> {
        for (id, side) in &draft.interfaces {
            if let Some(machine) = &side.machine {
                machine.run(self, side, id).map_err(|e| format!("machine {id}: {e}"))?;
            }
        }
        Ok(())
    }
}
