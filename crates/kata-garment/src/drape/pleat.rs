//! Fold the excess length of each course into a section, then sweep it
//! through the placed panel. Texture coordinates follow the unrolled cloth.
use super::{Assembly, Chart, Draft, Edge, Mesh, Strip, Vec2, Vec3, one};
use kata_kernel::resample::{Stencil, resample};
use kata_lib::polyline::arc_lengths;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Style {
    Knife,
    Box,
    Accordion,
    Gather,
    Ruffle,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pleat {
    kind: Style,
    count: u16,
    #[serde(default)]
    intervals: Vec<u16>,
    #[serde(default)]
    pub press: f32,
    pub release: Option<[f32; 2]>,
    #[serde(default)]
    heading: f32,
    #[serde(default)]
    stitch: f32,
    spacing: Option<f32>,
    #[serde(default)]
    reverse: bool,
    #[serde(default = "one")]
    pub memory: f32,
}

#[derive(Default, Serialize)]
pub struct Construction {
    pub creases: Vec<Vec<usize>>,
    pub stitches: Vec<Edge>,
    #[serde(skip)]
    pub returns: Vec<[usize; 4]>,
}

impl Construction {
    fn tack(&mut self, ties: &[Edge], base: usize, row: usize, c: &Chart) {
        let cols = c.columns;
        // Sample the two inter-layer gaps at each tacked return.
        for &pair in ties[1..].as_chunks::<2>().0 {
            let [[a, inner], [b, d]] = pair.map(|edge| edge.map(|i| base + i));
            let next = |i| if row + 1 == c.rows { i - cols } else { i + cols };
            self.returns.extend([[a, inner, b, next(a)], [b, d, inner, next(b)]]);
        }
        self.stitches.extend(ties.iter().map(|pair| pair.map(|v| v + base)));
    }
}

fn segment(arc: &[f32], fraction: f32) -> (usize, f32) {
    let length = fraction * arc[arc.len() - 1];
    let end = arc.partition_point(|&v| v < length).clamp(1, arc.len() - 1);
    let start = end - 1;
    (start, ((length - arc[start]) / (arc[end] - arc[start])).clamp(0., 1.))
}

struct Section {
    points: Vec<Vec2>,
    ridges: Vec<usize>,
    ties: Vec<Edge>,
}

impl Section {
    // A return runs backwards. Match the diagonal in space across the
    // folded layers so a twisted cell cannot cut through its neighbour.
    fn align_returns(&self, chart: &Chart, faces: &mut [[u32; 3]], first: usize) {
        for (k, pair) in self.points.windows(2).enumerate() {
            if pair[1].x >= pair[0].x {
                continue;
            }
            for row in 0..chart.rows - 1 {
                let i = 2 * (row * (chart.columns - 1) + first + k);
                let [top_left, bottom_left, top_right] = faces[i];
                let bottom_right = faces[i + 1][2];
                faces[i] = [top_right, top_left, bottom_right];
                // Keep the unused diagonal at the first and last corners,
                // as in Strip::row, for material mapping and yarn springs.
                faces[i + 1] = [bottom_right, top_left, bottom_left];
            }
        }
    }
}

// Tight return between two runs of fabric. Solve for depth so the sum
// of all five lengths equals the actual amount cut, including turn spacing.
fn knife(pitch: f32, length: f32, gap: f32) -> Result<Vec<Vec2>, String> {
    let path = |depth: f32| {
        let lo = (pitch - depth) * 0.5;
        let hi = pitch.midpoint(depth);
        [
            Vec2::ZERO,
            Vec2::new(lo, gap),
            Vec2::new(hi, gap),
            Vec2::new(lo, 0.),
            Vec2::new(hi, -gap),
            Vec2::new(pitch, 0.),
        ]
    };
    let span = |depth| path(depth).windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
    let (min, max) = (span(0.), span(pitch));
    if gap <= 0. || length <= min || length >= max {
        let reason = if gap <= 0. {
            "give positive spacing"
        } else if length <= min {
            "material too short, increase cut width"
        } else {
            "material too long, reduce cut width"
        };
        return Err(format!(
            "return fold: {reason} (pitch={pitch} m, available={length} m, spacing={gap} m, \
             need span(0)={min} m < available < span(pitch)={max} m)"
        ));
    }
    let (mut low, mut high) = (0_f32, pitch);
    for _ in 0..f32::MANTISSA_DIGITS {
        let mid = low.midpoint(high);
        if span(mid) < length {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(path(low.midpoint(high)).to_vec())
}

// All three overlapping runs need identical stations. Put unmatched
// subdivisions on the approach and exit, outside the return.
fn return_runs(steps: usize, paired: bool) -> Vec<usize> {
    const fn single(steps: usize) -> [usize; 5] {
        let overlap = (steps + 2) / 5;
        let outside = steps - 3 * overlap;
        [outside / 2, overlap, overlap, overlap, outside.div_ceil(2)]
    }

    if !paired {
        return single(steps).to_vec();
    }
    let mut runs = single(steps / 2).to_vec();
    runs.extend(single(steps.div_ceil(2)).into_iter().rev());
    runs
}

impl Pleat {
    const fn sharp(&self) -> bool {
        matches!(self.kind, Style::Knife | Style::Box | Style::Accordion)
    }

    fn section(&self, pitch: f32, length: f32, spacing: f32, steps: u16, fine: f32) -> Result<Section, String> {
        let mut ridges = vec![];
        let mut ties = vec![[0, usize::from(steps)]];
        let points = match self.kind {
            Style::Knife | Style::Box => {
                let paired = matches!(self.kind, Style::Box);
                let half = if paired { 0.5 } else { 1. };
                let base = knife(pitch * half, length * half, spacing)?;
                let mut knots = base.clone();
                if paired {
                    knots.extend(base[..5].iter().rev().map(|p| Vec2::new(pitch - p.x, p.y)));
                }
                let segments = knots.len() - 1;
                let count = usize::from(steps);
                if count < segments {
                    return Err(format!("give at least {segments} intervals per repeat"));
                }
                let mut samples = vec![Vec2::ZERO];
                let mut at = vec![0];
                for (pair, intervals) in knots.windows(2).zip(return_runs(count, paired)) {
                    let n = u16::try_from(intervals).expect("bounded by steps");
                    samples.extend((1..=n).map(|j| pair[0].lerp(pair[1], f32::from(j) / f32::from(n))));
                    at.push(samples.len() - 1);
                }
                ridges.extend([at[2], at[3]]);
                ties.extend([[at[1], at[3]], [at[2], at[4]]]);
                if paired {
                    ridges.extend([at[7], at[8]]);
                    ties.extend([[at[6], at[8]], [at[7], at[9]]]);
                }
                samples
            }
            Style::Accordion | Style::Gather | Style::Ruffle => {
                let sharp = matches!(self.kind, Style::Accordion);
                if steps < 2 || (!sharp && steps < 4) || !steps.is_multiple_of(2) {
                    return Err(
                        "use an even interval count per repeat, at least 2 for accordion or 4 for soft gathers".into(),
                    );
                }
                // Integrate unit tangents of a strip with equal material
                // intervals. Solve the angle, never stretch a sine-height mesh.
                let n = f32::from(steps);
                let mut slopes: Vec<_> = (0..steps / 2)
                    .map(|j| {
                        if sharp {
                            1.
                        } else {
                            // Blend tangent fields, then solve the angle against
                            // the same material arc. Three small gathers near
                            // the seam merge into one broad flute at the edge.
                            let phase = std::f32::consts::TAU * (f32::from(j) + 0.5) / n;
                            fine.mul_add((3. * phase).sin() - phase.sin(), phase.sin())
                        }
                    })
                    .collect();
                if fine > 0. {
                    if steps < 8 {
                        return Err("a ruffle heading needs at least eight intervals per repeat".into());
                    }
                    let peak = slopes.iter().map(|v| v.abs()).fold(0., f32::max);
                    for slope in &mut slopes {
                        *slope /= peak;
                    }
                }
                let (mut low, mut high) = (0_f32, std::f32::consts::FRAC_PI_2 * 1.5);
                if sharp {
                    high = std::f32::consts::FRAC_PI_2;
                }
                for _ in 0..f32::MANTISSA_DIGITS {
                    let angle = low.midpoint(high);
                    let width = slopes.iter().map(|s| (s * angle).cos()).sum::<f32>() * 2. * length / n;
                    if width > pitch {
                        low = angle;
                    } else {
                        high = angle;
                    }
                }
                let mut samples = vec![Vec2::ZERO];
                let mut pos = Vec2::ZERO;
                for slope in slopes.iter().copied().chain(slopes.iter().rev().map(|v| -v)) {
                    pos += Vec2::from_angle(slope * low) * (length / n);
                    samples.push(pos);
                }
                if (pos.x - pitch).abs() > pitch * 0.0001 {
                    return Err("give more intervals or reduce gather ratio".into());
                }
                *samples.last_mut().expect("end") = Vec2::new(pitch, 0.);
                ridges.push(usize::from(steps / 2));
                samples
            }
        };
        Ok(Section { points, ridges, ties })
    }

    fn validate(&self, c: &Chart) -> Result<(), String> {
        if self
            .release
            .is_some_and(|[start, end]| self.press <= 0. || start < 0. || end <= start)
        {
            return Err("release needs press and increasing nonnegative material distances".into());
        }
        if self.heading < 0. || (self.heading > 0. && !matches!(self.kind, Style::Ruffle)) {
            return Err("heading is a nonnegative transition length for ruffles".into());
        }
        let count = usize::from(self.count);
        let cols = c.columns;
        if c.rows < 2
            || count == 0
            || self.press < 0.
            || if self.intervals.is_empty() {
                !(cols - 1).is_multiple_of(count)
            } else {
                self.intervals.len() != count
                    || self.intervals.iter().map(|&n| usize::from(n)).sum::<usize>() != cols - 1
            }
            || self.stitch < 0.
            || !(0.0..=1.).contains(&self.memory)
        {
            return Err(
                "pleat needs a grid, positive count dividing column intervals or an intervals list of that length summing to columns - 1, nonnegative press and stitch and memory in 0..1".into(),
            );
        }
        Ok(())
    }

    fn ruffle_profile(&self, course: f32, down: f32) -> (f32, f32) {
        if self.heading > 0. {
            (course.sqrt(), (1. - down / self.heading).max(0.) * (1. - course))
        } else if matches!(self.kind, Style::Ruffle) {
            (course, 0.)
        } else {
            (1., 0.)
        }
    }

    fn form(
        &self,
        c: &Chart,
        strip: &mut Strip,
        rest: &mut [Vec2],
        normals: &[Vec3],
        face_start: usize,
    ) -> Result<Construction, String> {
        self.validate(c)?;
        let count = usize::from(self.count);
        let cols = c.columns;
        let uniform = u16::try_from((cols - 1) / count).expect("grid column count");
        let spacing = self.spacing.unwrap_or_default();
        let mut construction = Construction::default();
        let mut down = 0.;
        let mut prev = rest[c.start];
        for row in 0..c.rows {
            let start = c.start + row * cols;
            let guide: Vec<_> = strip.positions[start..start + cols]
                .iter()
                .copied()
                .map(Vec3::from)
                .collect();
            let cloth = rest[start..start + cols].to_vec();
            down += prev.distance(cloth[0]);
            prev = cloth[0];
            let flat = arc_lengths(&cloth, Vec2::distance);
            let placed = arc_lengths(&guide, Vec3::distance);
            let (release, fine) = self.ruffle_profile(strip.uvs[start][1], down);
            if [&flat, &placed].iter().any(|v| v.windows(2).any(|p| p[0] >= p[1])) {
                return Err(format!("zero width interval in pleat row {row}"));
            }
            let mut first = 0;
            for repeat in 0..self.count {
                let steps = self.intervals.get(usize::from(repeat)).copied().unwrap_or(uniform);
                let last = first + usize::from(steps);
                let pitch = placed[last] - placed[first];
                let available = flat[last] - flat[first];
                if !matches!(self.kind, Style::Knife | Style::Box) && available < pitch * (1. - 0.00001) {
                    return Err(format!("row {row}: cut more material than the placement width"));
                }
                let length = (available - pitch).mul_add(release, pitch);
                let section = self
                    .section(pitch, length, spacing, steps, fine)
                    .map_err(|e| format!("row {row}, repeat {repeat}: {e}"))?;
                if row == 0 && matches!(self.kind, Style::Knife | Style::Box) {
                    section.align_returns(c, &mut strip.indices[face_start..], first);
                }
                let distances = arc_lengths(&section.points, Vec2::distance);
                let base = start + first;
                let ridge = usize::from(repeat) * section.ridges.len();
                for (k, &index) in section.ridges.iter().enumerate() {
                    if row == 0 {
                        construction.creases.push(vec![]);
                    }
                    construction.creases[ridge + k].push(base + index);
                }
                if down <= self.stitch {
                    construction.tack(&section.ties, base, row, c);
                }
                for (k, &p) in section.points.iter().enumerate() {
                    let u =
                        (distances[k] / distances[usize::from(steps)]).mul_add(available, flat[first]) / flat[cols - 1];
                    let (left, alpha) = segment(&flat, u);
                    rest[base + k] = cloth[left].lerp(cloth[left + 1], alpha);
                    strip.uvs[base + k][0] = u;
                    let (j, mix) = segment(&placed, (placed[first] + p.x) / placed[cols - 1]);
                    if matches!(self.kind, Style::Ruffle) && row == 0 {
                        continue;
                    }
                    let normal = normals[start + j].lerp(normals[start + j + 1], mix).normalize_or_zero();
                    let height = if self.reverse { -p.y } else { p.y };
                    strip.positions[base + k] = (guide[j].lerp(guide[j + 1], mix) + height * normal).to_array();
                }
                first = last;
            }
        }
        Ok(construction)
    }
}

fn station_normals(positions: &[[f32; 3]], indices: &[[u32; 3]], groups: &[usize]) -> Vec<Vec3> {
    let sums = kata_model::area_sums(
        indices,
        groups.len(),
        |i| positions[i as usize].into(),
        |i| groups[i as usize],
    );
    groups.iter().map(|&i| sums[i].normalize_or_zero()).collect()
}

impl Draft {
    pub(super) fn form_pleats(&self, a: &mut Assembly) -> Result<(), String> {
        if self.panels.values().all(|cut| cut.pleat.is_none()) {
            return Ok(());
        }
        let normals = station_normals(&a.strip.positions, &a.strip.indices, &a.leader);
        for (id, cut) in &self.panels {
            if let Some(fold) = &cut.pleat {
                let built = fold
                    .form(&a.layout[id], &mut a.strip, &mut a.rest, &normals, a.faces[id].start)
                    .map_err(|e| format!("panel {id}: {e}"))?;
                a.construction.insert(id.clone(), built);
            }
        }
        Ok(())
    }

    // Split render corners on the higher-column side of each fold. Both
    // copies still refer to one station for sewing, strain and simulation.
    pub(super) fn crease_normals(&self, a: &Assembly, mesh: &mut Mesh, rest: &mut Vec<[f32; 3]>) -> Result<(), String> {
        let mut rows: Vec<_> = (0_u32..).take(rest.len()).collect();
        let mut groups = a.leader.clone();
        let mut indices = mesh.indices.to_vec();
        for (id, built) in &a.construction {
            if !self.panels[id].pleat.as_ref().is_some_and(Pleat::sharp) {
                continue;
            }
            let chart = &a.layout[id];
            let column = |i: usize| (i - chart.start) % chart.columns;
            let mut copies = BTreeMap::new();
            for &i in built.creases.iter().flatten() {
                copies.insert(i, u32::try_from(rows.len()).map_err(|e| e.to_string())?);
                groups.push(rows.len());
                rows.push(u32::try_from(i).expect("panel vertex"));
                rest.push(rest[i]);
            }
            for &face in mesh.regions[id.as_str()].iter() {
                let tri = &mut indices[face as usize];
                let left = tri.iter().map(|&v| column(v as usize)).min().expect("triangle");
                for v in tri {
                    if column(*v as usize) == left
                        && let Some(&copy) = copies.get(&(*v as usize))
                    {
                        *v = copy;
                    }
                }
            }
        }
        if rows.len() != mesh.positions.len() {
            *mesh = resample(mesh, &Stencil::select(mesh, &rows, indices.into()))?.mesh;
            mesh.normals = Some(
                station_normals(&mesh.positions, &mesh.indices, &groups)
                    .iter()
                    .map(Vec3::to_array)
                    .collect(),
            );
        }
        Ok(())
    }
}
