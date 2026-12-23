//! Rings of the shell: Hermite dome arcs between welded neighbors, native sections where a side is free.

use glam::DVec3;

use super::{Shell, ShellRing};
use crate::blend::{cosine_flute_weight, hermite_dome_point, sample_profile, smoothstep01};
use crate::builder::CardBuilder;
use crate::station::{SampledStation, avg_morphs, avg_root_uv, sample_segment};

const MIN_LEN: f64 = 1e-9;

/// All strand rings at one curve parameter.
pub struct Station {
    /// Ring index within every strand, counted from the first crown row.
    pub index: u32,
    pub u: f64,
    /// Which seams are still welded here.
    pub welded: Vec<bool>,
    pub samples: Vec<SampledStation>,
    /// Rings of the strands that have not been handed off.
    pub rings: Vec<Option<ShellRing>>,
    /// `(ease_end_u, left_half_width, right_half_width)` of locks that still ease away from the canopy spacing.
    pub detach_width: Vec<Option<(f64, f64, f64)>>,
}

/// Midpoint of the dome arc across one seam, with the shared points of a welded seam.
struct SeamMid {
    pos: DVec3,
    normal: DVec3,
    outer: Option<u64>,
    inner: Option<u64>,
}

/// What the rings at one station share.
struct StationState<'a> {
    u: f64,
    welded: &'a [bool],
    detaching: Vec<bool>,
    flute: Vec<f64>,
    mids: Vec<Option<SeamMid>>,
}

/// Emits shell rings station by station and remembers how far each freed side has eased.
pub struct RingSweep<'a> {
    shell: &'a Shell<'a>,
    side_extent: [f64; 2],
    x_mid: f64,
    x_half: f64,
    /// Per-strand `(left, right)` detachment easing `(u_start, u_end, hw_start)` so staggered detachments
    /// continue easing smoothly across subsequent half-welded canopy stations into `sweep_segment`.
    side_ease: Vec<[Option<(f64, f64, f64)>; 2]>,
}

impl<'a> RingSweep<'a> {
    pub fn new(shell: &'a Shell<'a>) -> Self {
        let vertices = &shell.ctx.section.vertices;
        let x_min = vertices.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
        let x_max = vertices.iter().map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
        Self {
            shell,
            side_extent: [0, shell.right_edge].map(|j| vertices[j].x.abs().max(1e-4)),
            x_mid: f64::midpoint(x_min, x_max),
            x_half: (0.5 * (x_max - x_min)).max(1e-6),
            side_ease: vec![[None, None]; shell.strands.len()],
        }
    }

    /// Emits the rings at `u` for every strand not yet handed off.
    pub fn station(
        &mut self,
        builder: &mut CardBuilder,
        u: f64,
        previous: Option<&Station>,
        handed_off: &[bool],
    ) -> Station {
        let shell = self.shell;
        let welded: Vec<bool> = shell.seams.iter().map(|seam| u <= seam.split_u + 1e-9).collect();
        let samples: Vec<SampledStation> = shell
            .strands
            .iter()
            .map(|strand| sample_segment(shell.ctx, strand.segment, u))
            .collect();
        let index = previous.map_or(shell.crown_rows, |station| station.index + 1);
        builder.begin_ring(index);
        let mut state = StationState {
            u,
            detaching: (0..welded.len())
                .map(|s| !welded[s] && previous.is_some_and(|station| station.welded[s]))
                .collect(),
            flute: shell
                .seams
                .iter()
                .map(|seam| {
                    let t = if seam.split_u > MIN_LEN {
                        (u / seam.split_u).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    sample_profile(&seam.flute, t)
                })
                .collect(),
            mids: Vec::with_capacity(welded.len()),
            welded: &welded,
        };
        for s in 0..welded.len() {
            let mid = (welded[s] || state.detaching[s]).then(|| self.seam_mid(builder, &state, &samples, s));
            state.mids.push(mid);
        }

        let mut rings = Vec::with_capacity(samples.len());
        let mut detach_width = Vec::with_capacity(samples.len());
        for (i, st) in samples.iter().enumerate() {
            if handed_off[i] {
                rings.push(None);
                detach_width.push(None);
                continue;
            }
            builder.set_active_root_uv(st.root_uv);
            let (outer, inner, ease) = if shell.strands[i].welded_sides(&welded) == [false, false] {
                self.lock_ring(builder, &state, st, i)
            } else {
                let (outer, inner) = self.shell_ring(builder, &state, st, i);
                (outer, inner, None)
            };
            rings.push(Some(ShellRing {
                outer,
                inner,
                s: st.s,
                t: st.t,
            }));
            detach_width.push(ease);
        }
        Station {
            index,
            u,
            welded,
            samples,
            rings,
            detach_width,
        }
    }

    /// Smooth Hermite-dome midpoint of a welded or just-detaching seam; a welded one gets its shared points.
    fn seam_mid(
        &self,
        builder: &mut CardBuilder,
        state: &StationState<'_>,
        samples: &[SampledStation],
        s: usize,
    ) -> SeamMid {
        let shell = self.shell;
        let (l, r) = (&samples[shell.seams[s].left], &samples[shell.seams[s].right]);
        let pos = hermite_dome_point(l.pos, l.r, r.pos, r.r, 0.5);
        let normal = (l.r + r.r).try_normalize().unwrap_or(l.r);
        let mut mid = SeamMid {
            pos,
            normal,
            outer: None,
            inner: None,
        };
        if state.welded[s] {
            let hth_mid = f64::midpoint(l.hth, r.hth);
            let m_mid = avg_morphs(&l.morphs, &r.morphs);
            let y_seam_out = shell.max_outer_y * (1.0 - state.flute[s]);
            builder.set_active_root_uv(avg_root_uv(l.root_uv, r.root_uv));
            mid.outer = Some(builder.alloc_point(pos + normal * (y_seam_out * hth_mid), state.u, &m_mid));
            if shell.ctx.section.closed {
                mid.inner = Some(builder.alloc_point(pos + normal * (shell.min_inner_y * hth_mid), state.u, &m_mid));
            }
        }
        mid
    }

    /// Starts or evaluates smooth, non-overlapping half-width easing on a free side whose seam detached.
    /// Returns `(eased_hw, ease_end_u)`.
    fn free_half_width(
        &mut self,
        state: &StationState<'_>,
        st: &SampledStation,
        strand: usize,
        side: usize,
    ) -> (f64, f64) {
        if let Some(s) = self.shell.strands[strand].seams[side]
            && state.detaching[s]
            && let Some(mid) = &state.mids[s]
        {
            let toward_seam = if side == 0 { -1.0 } else { 1.0 };
            let hw_canopy = (mid.pos - st.pos).dot(st.s * toward_seam);
            if hw_canopy > 1e-4 {
                let cap = (0.88 * hw_canopy / self.side_extent[side]).max(1e-4);
                let hw_start = if st.hw < cap {
                    (st.hw - cap).mul_add(0.25, cap).max(1e-4)
                } else {
                    cap
                };
                self.side_ease[strand][side] = Some((state.u, (state.u + 0.14).min(1.0), hw_start));
            }
        }
        if let Some((u0, u1, hw0)) = self.side_ease[strand][side]
            && state.u < u1
            && u1 > u0 + 1e-9
        {
            let s = smoothstep01((state.u - u0) / (u1 - u0));
            return ((st.hw - hw0).mul_add(s, hw0).max(1e-4), u1);
        }
        (st.hw, state.u)
    }

    /// Ring of a strand with at least one welded side.
    fn shell_ring(
        &mut self,
        builder: &mut CardBuilder,
        state: &StationState<'_>,
        st: &SampledStation,
        i: usize,
    ) -> (Vec<u64>, Vec<u64>) {
        let shell = self.shell;
        let section = &shell.ctx.section;
        let strand = &shell.strands[i];
        let rim_vertices = [0, shell.right_edge].map(|j| section.vertices[j]);
        let free_hw = [0, 1].map(|side| self.free_half_width(state, st, i, side).0);
        let welds = strand.seams.map(|seam| seam.filter(|&s| state.welded[s]));
        let depth = |side: usize| welds[side].or(welds[1 - side]).map_or(0.0, |s| state.flute[s]);
        let (d_left, d_right) = (depth(0), depth(1));
        let anchors = [0, 1].map(|side| {
            welds[side]
                .and_then(|s| state.mids[s].as_ref())
                .map_or((st.pos + st.s * (rim_vertices[side].x * free_hw[side]), st.r), |mid| {
                    (mid.pos, mid.normal)
                })
        });
        // Smoothly transition from C1 cosine crown flutes into the section's native profile near detachment.
        let t_u = if strand.split_u > MIN_LEN {
            (state.u / strand.split_u).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let sec_blend = smoothstep01((t_u - 0.55) / 0.45);

        // The dome arc point, its normal and the local groove depth below a section vertex.
        let dome = |x_norm: f64| -> (DVec3, DVec3, f64) {
            let (anchor, normal) = anchors[usize::from(x_norm >= 0.0)];
            let a = x_norm.abs();
            (
                hermite_dome_point(st.pos, st.r, anchor, normal, a),
                st.r.lerp(normal, a).try_normalize().unwrap_or(st.r),
                (d_right - d_left).mul_add(f64::midpoint(x_norm, 1.0), d_left),
            )
        };
        let rims = [0, 1].map(|side| {
            welds[side].map_or_else(
                || {
                    let pos = anchors[side].0 + st.r * (rim_vertices[side].y * st.hth);
                    let pid = builder.alloc_point(pos, state.u, &st.morphs);
                    (pid, pid)
                },
                |s| {
                    let mid = state.mids[s].as_ref().expect("welded seam midpoint");
                    (mid.outer.expect("welded outer point"), mid.inner.unwrap_or_default())
                },
            )
        });

        let x_norm = |x: f64| ((x - self.x_mid) / self.x_half).clamp(-1.0, 1.0);
        let mut outer = Vec::with_capacity(shell.right_edge + 1);
        outer.push(rims[0].0);
        for pv in &section.vertices[1..shell.right_edge] {
            let x = x_norm(pv.x);
            let (base, normal, d) = dome(x);
            let y_cos = shell.max_outer_y * d.mul_add(-(1.0 - cosine_flute_weight(x)), 1.0);
            let y_sec = (1.0 - d).mul_add(shell.max_outer_y - pv.y, pv.y);
            let y_eff = (y_sec - y_cos).mul_add(sec_blend, y_cos);
            outer.push(builder.alloc_point(base + normal * (y_eff * st.hth), state.u, &st.morphs));
        }
        outer.push(rims[1].0);

        let mut inner = Vec::new();
        if section.closed {
            inner.push(rims[1].1);
            for pv in &section.vertices[(shell.right_edge + 1)..] {
                let (base, normal, d) = dome(x_norm(pv.x));
                let y_eff = (1.0 - d).mul_add(shell.min_inner_y - pv.y, pv.y);
                inner.push(builder.alloc_point(base + normal * (y_eff * st.hth), state.u, &st.morphs));
            }
            inner.push(rims[0].1);
        }
        (outer, inner)
    }

    /// Fully detached lock-start ring: smoothly transitions lateral width from canopy spacing into the guide's
    /// own width without crossing the seam plane or creating an abrupt horizontal shelf.
    #[allow(clippy::type_complexity)]
    fn lock_ring(
        &mut self,
        builder: &mut CardBuilder,
        state: &StationState<'_>,
        st: &SampledStation,
        i: usize,
    ) -> (Vec<u64>, Vec<u64>, Option<(f64, f64, f64)>) {
        let section = &self.shell.ctx.section;
        let r_idx = self.shell.right_edge;
        let (hw_l, ease_end_l) = self.free_half_width(state, st, i, 0);
        let (hw_r, ease_end_r) = self.free_half_width(state, st, i, 1);
        let ease_end = ease_end_l.max(ease_end_r);
        let eases = ease_end > state.u + 1e-9 && ((hw_l - st.hw).abs() > 1e-5 || (hw_r - st.hw).abs() > 1e-5);
        let full_ring =
            builder.emit_ring_asymmetric(section, st.pos, st.s, st.r, hw_l, hw_r, st.hth, state.u, &st.morphs);
        let inner = if section.closed {
            let mut inner = full_ring[r_idx..].to_vec();
            inner.push(full_ring[0]);
            inner
        } else {
            Vec::new()
        };
        (
            full_ring[..=r_idx].to_vec(),
            inner,
            eases.then_some((ease_end, hw_l, hw_r)),
        )
    }
}
