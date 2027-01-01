"""Lay the torso and limbs on measured skin, and keep them under the clothes where there is none. Millimetres."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

import kata
from body_arch import neutral_arch
from body_clothed import settle
from body_legs import calf_prior, fair_boundary, lower_leg, quadratic_fit, thigh_band
from body_place import Marks, ring
from body_surface import averaging, clearance, coverage, cut_under, kept_plain, normals, protect, towards, without_rims
from kata.algorithms import mesh, skin, surface
from pose_branches import Array, moved, vertices, xyz
from pose_fit import prepare_corners
from pose_inspect import LIMIT, MEASURE
from take_ref import Reference, ease

SQUEEZE = 25  # beside clothes, which press into the skin: so far it counts less
CUT = 60  # from where the skin of a model ends under clothes: so far it counts less
COARSE = 7  # sides of triangles that would leave their flats and corners in our skin
ROOM = 0.18  # least space under the clothes


@dataclass(frozen=True)
class Smooth:
    """The smooth surface of a cage as weights on its controls."""

    quads: Array
    index: Array
    weight: Array
    offsets: Array
    row: Array
    mass: Array

    @classmethod
    def of(cls, g: kata.Geometry) -> "Smooth":
        view, report = surface.subd_evaluate(g, level=1, derivatives=True)
        j = report["jacobian"]
        index, weight = np.asarray(j["indices"]), np.asarray(j["weights"])[:, None]
        offsets = np.asarray(j["offsets"], int)
        row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        return cls(vertices(view), index, weight, offsets[:-1], row, np.bincount(index, weight.ravel())[:, None])

    def points(self, controls: Array) -> Array:
        """Places on the surface, or any other value of the controls carried to it."""
        return np.asarray(np.add.reduceat(self.weight * controls[self.index], self.offsets, axis=0))

    def to_controls(self, d: Array) -> Array:
        """What moves of the surface ask of each control, as a mean."""
        pulled = (self.weight * d[self.row]).T
        return np.asarray(np.stack([np.bincount(self.index, x) for x in pulled], 1) / self.mass)


def _distance(p: Array, others: Array) -> Array:
    """From each place to the nearest of the others."""
    square = (others * others).sum(1)
    near = [((a * a).sum(1)[:, None] + square - 2 * a @ others.T).min(1, initial=1e9) for a in np.array_split(p, 16)]
    return np.asarray(np.sqrt(np.maximum(0, np.concatenate(near))))


class _Body:
    """The placed start, its symmetry, and what the reference says about each of its points."""

    def __init__(self, g: kata.Geometry, ref: Reference, base: kata.Geometry, marks: Marks) -> None:
        self.g, self.ref, self.marks = g, ref, marks
        self.p, self.q = xyz(g), vertices(g)
        self.average = averaging(self.q, len(self.p))
        rows = {int(k): i for i, k in enumerate(base.point["id"])}
        self.other = np.arange(len(rows))
        for a, b in mesh.symmetry_map(base, tolerance_m=1e-6)["pairs"]:
            self.other[rows[a]], self.other[rows[b]] = rows[b], rows[a]
        self.right = xyz(base)[:, 0] < -1e-4
        self.neck = ring(g, "neck")
        state = coverage(ref, self.p)
        plain = kept_plain(self.p, marks["arch"][1], marks["neck"])
        bare = (state == MEASURE) & ~(plain & (state != MEASURE).any())
        self.sure = ease(_distance(self.p, self.p[~bare]) / SQUEEZE)
        self.turn = self.sure[self.other] > self.sure + 0.02  # that side shows the skin better
        self.measured = (state == MEASURE) | (state[self.other] == MEASURE)
        self.under = ((state == LIMIT) | (state[self.other] == LIMIT)) & ~self.measured
        self.gain = (self.measured & ~plain) * ease((marks["neck"][1] - self.p[:, 1]) / 10)
        self.gain *= np.maximum(self.sure, self.sure[self.other])
        if ref.skin is not None and ref.mesh.face["region/limit"].any():
            cut = cut_under(ref.skin, mesh.extract_faces(ref.mesh, region="limit")[0])
            far = ease(_distance(self.p, cut) / CUT)
            self.gain *= np.minimum(far, far[self.other])
        self.smooth = Smooth.of(g)

    def symmetric(self, a: Array) -> Array:
        """The left side on both sides, in place."""
        a[self.right] = a[self.other[self.right]] * [-1, 1, 1]
        a[self.other == np.arange(len(a)), 0] = 0
        return a

    def take(self, now: Array, wanted: Array, least: float) -> Array:
        """`wanted` made symmetric, where it folds nothing."""
        return protect(now, self.symmetric(wanted), self.q, least)


def _hidden(body: _Body) -> Array:
    """1 where only clothes are near, fading into the skin round it."""
    weight = body.under.astype(float)[:, None]
    for _ in range(5):
        weight = 0.45 * weight + 0.55 * body.average(weight)
    return np.asarray(weight)


def _onto_skin(body: _Body, anchor: Array, seen: kata.Geometry) -> tuple[Array, Array]:
    """`anchor` laid on the measured skin, the rest going along smoothly, and the surface points that have skin."""
    average, smooth, gain = body.average, body.smooth, body.gain[:, None]
    v = smooth.points(body.p)
    side = np.ones_like(v)
    side[smooth.points(body.turn[:, None])[:, 0] > 0.5, 0] = -1
    use = (v[:, 0] >= -1e-5) & (coverage(body.ref, v * side) == MEASURE)
    now = anchor.copy()
    for k in range(23):
        x = smooth.points(now)
        n = normals(x, smooth.quads)
        d = np.zeros_like(x)
        d[use] = towards(seen, x[use] * side[use], n[use] * side[use], 32 if k < 9 else 12) * side[use]
        step = body.symmetric(smooth.to_controls(d))
        shift = now - anchor + gain * (0.72 * step + 0.28 * average(step)) * 0.94
        ease_in = 0.028 if k > 6 else 0.18
        shift += (ease_in + (0.55 - ease_in) * (1 - gain)) * (average(shift) - shift)
        shift *= np.minimum(1, 30 / np.maximum(np.linalg.norm(shift, axis=1), 1e-9))[:, None]
        shift[body.neck, 1] = 0
        now = body.take(now, anchor + shift, 0.35)
    delta = now - anchor
    free = (1 - ease(gain / 0.84)) * 0.6
    for _ in range(45):
        delta += free * (average(delta) - delta)
    delta[body.neck, 1] = 0
    return body.symmetric(anchor + delta), use


def _back_inside(body: _Body, now: Array, shell: kata.Geometry, weight: Array, use: Array) -> Array:
    """Push in what the fit brought out through the clothes."""
    for _ in range(8):
        x = body.smooth.points(now)
        n = normals(x, body.smooth.quads)
        room = clearance(shell, x, n)
        bad = (room < ROOM) & ~use
        if not bad.any():
            break
        d = np.zeros_like(x)
        d[bad] = np.minimum(ROOM - room[bad], 2.4)[:, None] * n[bad]
        force = body.smooth.to_controls(d)
        force += force[body.other] * [-1, 1, 1]
        for _ in range(4):
            force = 0.44 * force + 0.56 * body.average(force)
        force[body.neck, 1] = 0
        now = body.take(now, now - 0.88 * weight * force, 0.4)
    return now


def _after_clothes(body: _Body, now: Array, start: kata.Geometry, checks: dict[str, Any]) -> Array:
    """Take the marks of clothes off the legs: the line of a hem, a calf as wide as its trousers, a swollen arch."""
    knee, ankle = ring(body.g, "knee.L"), ring(body.g, "ankle.L")
    station = lower_leg(body.p, knee, ankle)
    arch = body.marks["arch"][1]
    band = thigh_band(now, arch, knee, body.measured)
    if band.any():
        span = (arch - now[knee, 1].mean()) * 0.115
        now = body.take(now, fair_boundary(now, normals(now, body.q), band, span), 0.38)
    calf = (station > 0) & (station < 1) & body.under
    before = now
    if calf.any():
        now = body.take(now, calf_prior(now, xyz(start), knee, ankle, body.measured), 0.38)
    checks |= {
        "transition_points": int((band > 0).sum()),
        "covered_calf_points": int(calf.sum()),
        "calf_change_mm": float(np.linalg.norm(now - before, axis=1).max()),
    }
    top = now[ring(body.g, "pelvic_arch"), 1].min()
    height = body.marks["neck"][1]
    near = (abs(now[:, 0]) < 0.08 * height) & (abs(now[:, 1] - top) < 0.07 * height)
    before = now
    if np.any(near & ~body.measured):
        seen = body.smooth.points(now)
        trial = neutral_arch(now, seen, body.smooth.quads, top, now[knee, 1].mean(), height, measured=body.measured)
        now = body.take(now, trial, 0.38)
    checks["arch_change_mm"] = float(np.abs(now[:, 0] - before[:, 0]).max())
    return now


def solve(  # noqa: PLR0913
    g: kata.Geometry,
    ref: Reference,
    start: kata.Geometry,
    marks: Marks,
    hand: kata.Geometry,
    *,
    thickness: float,
) -> tuple[kata.Geometry, dict[str, Any]]:
    """The placed start `g` laid on the reference, its wrist fitted to `hand`, and what was done under clothes."""
    seen = ref.skin
    if seen is None:
        message = "Select measured skin as well as the outer limits."
        raise ValueError(message)
    triangles = xyz(seen)[seen.corner["point"].reshape(-1, 3)]
    if np.median(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)) > COARSE:
        seen, _ = surface.round_facets(seen)
    body = _Body(g, ref, start, marks)
    dressed = bool(ref.mesh.face["region/limit"].any())
    checks: dict[str, Any] = {}
    if dressed:
        shell = without_rims(mesh.extract_faces(ref.mesh, region="limit")[0])
        anchor = body.symmetric(settle(g, ref, (seen, shell), marks, np.where(body.turn, -1.0, 1.0), thickness))
        weight = _hidden(body)
        now, use = _onto_skin(body, anchor, seen)
        now = _back_inside(body, now, shell, weight, use)
    else:
        now, _ = _onto_skin(body, body.symmetric(body.p.copy()), seen)
    now = _polish(body, now, seen, dressed=dressed)
    if dressed:
        now = _after_clothes(body, now, start, checks)
    synced, _ = mesh.seam_sync(
        hand,
        moved(g, now),
        target_loop="wrist.L",
        position_blend=0.55,
        transition_rings=3,
        sync_normal=False,
        sync_outline_normal=False,
        sync_skin=False,
    )
    now = body.take(now, xyz(synced), 0.32)
    return moved(g, body.symmetric(prepare_corners(now, body.q))), checks


# ---- take out small waves


def _reach(body: _Body, hidden: Array, trunk: Array) -> tuple[Array, Array]:
    """How far round each point to look for the trend of the surface, and how much to follow it."""
    x, y, z = abs(body.p[:, 0]), body.p[:, 1], body.p[:, 2]
    ankle = body.marks["ankle"][1]
    wrist = np.linalg.norm(np.column_stack([x, y, z]) - body.marks["wrist"], axis=1)
    sigma = (10.0 + 4.0 * trunk + hidden * (3.0 + 5.0 * trunk)) * body.marks["neck"][1] / 1450.0
    sigma *= 0.57 + 0.43 * ease(wrist / 95)
    sigma *= 0.63 + 0.37 * ease((y - ankle) / 90)
    gain = ease((wrist - 5) / 23) * ease((y - ankle + 17) / 36)
    gain[body.neck] = 0
    return np.maximum(4, sigma), gain


def _trend(a: Array, b: Array, normal: Array, sigma: Array, rows: Array) -> Array:
    """How far the smooth trend round each of `rows` lies above it, by a quadratic fit in its tangent plane."""
    order = np.argsort(a[:, 1])
    heights = a[order, 1]
    t = np.cross(normal, np.eye(3)[np.abs(normal).argmin(1)])
    t /= np.maximum(1e-12, np.linalg.norm(t, axis=1))[:, None]
    u = np.cross(normal, t)
    out = np.zeros(len(a))
    for chunk in np.array_split(rows, min(28, len(rows))):
        low, high = np.searchsorted(heights, [a[chunk, 1].min() - 70, a[chunk, 1].max() + 70])
        pool = order[low:high]
        own, others = b[chunk], b[pool]
        far = (own * own).sum(1)[:, None] + (others * others).sum(1) - 2 * own @ others.T
        row, j = np.nonzero(far < (2.65 * sigma[chunk, None]) ** 2)
        i, j = chunk[row], pool[j]
        v = (b[j] - b[i]) / sigma[i, None]
        weight = np.exp(-0.5 * (v * v).sum(1)) * ease(((normal[i] * normal[j]).sum(1) - 0.48) / 0.45)
        dx, dy, dz = ((v * way[i]).sum(1) for way in (t, u, normal))
        out[chunk] = quadratic_fit(row, weight, dx, dy, dz, len(chunk), ridge=0.001) * sigma[chunk]
    return out


def _polish(body: _Body, a: Array, seen: kata.Geometry, *, dressed: bool) -> Array:
    """Take small waves out of the surface, as far as the measured skin stays within half a millimetre.

    Under clothes, what the placed start has as well is its form and no wave.
    """
    h, visible = body.marks["neck"][1], body.gain
    x, y, z = abs(body.p[:, 0]), body.p[:, 1], body.p[:, 2]
    hidden = 1 - visible
    for _ in range(5):
        hidden = 0.3 * hidden + 0.7 * body.average(hidden[:, None])[:, 0]
    trunk = ease((y - body.marks["arch"][1] + 50) / 85) * ease((h * 0.14 - x) / (0.055 * h))
    sigma, gain = _reach(body, hidden, trunk)
    rows = np.flatnonzero((gain > 0) & (body.p[:, 0] >= -1e-6))
    rows = rows[np.argsort(a[rows, 1])]
    own = _trend(a, body.p, normals(body.p, body.q), sigma, rows) * hidden if dressed else 0
    b = a.copy()
    for _ in range(3):
        normal = normals(b, body.q)
        cap = 0.65 + 2.3 * hidden
        step = np.clip(_trend(a, b, normal, sigma, rows) - own, -cap, cap) * gain * (0.75 + 0.18 * hidden)
        b = body.take(b, b + normal * step[:, None], 0.38)
    shoulder = ease((y / h - 0.80) / 0.075) * ease((x / h - 0.029) / 0.047)
    priority = np.maximum(hidden**2, 0.14 * shoulder)
    if dressed:
        priority = np.maximum(priority, trunk * ease((body.marks["neck"][2] - z + 25) / 42))
    return _as_far_as_skin_allows(body, a, b, priority, _close_enough(body, seen, a))


def _close_enough(body: _Body, seen: kata.Geometry, a: Array) -> Callable[[Array], bool]:
    """Whether 95 % of the skin is met, or about as well as by `a`. Over all and at the shoulders and the trunk: good
    legs must not hide those.
    """
    h = body.marks["neck"][1]
    sure = body.smooth.points(body.gain[:, None])[:, 0] > 0.98
    y = body.smooth.points(body.p[:, 1:2])[sure, 0]
    zones = [z for z in (y > 0, y > 0.88 * h, (y > 0.61 * h) & (y <= 0.88 * h)) if z.any()]

    def gaps(controls: Array) -> Array:
        if not zones:
            return np.zeros(0)
        distance = skin.closest_points(seen, body.smooth.points(controls)[sure] * 0.001)["distance"] * 1000
        return np.array([np.percentile(distance[z], 95) for z in zones])

    enough = np.maximum(0.48, 1.05 * gaps(a))
    return lambda controls: bool((gaps(controls) < enough).all())


def _as_far_as_skin_allows(body: _Body, a: Array, b: Array, priority: Array, close: Callable[[Array], bool]) -> Array:
    """The largest share of the way from `a` to `b` that `close` accepts. Hidden places go further than visible ones."""
    visible = body.gain
    for factor in (0.53, 0.32, 0.16, 0.065, 0.0):
        strength = priority + (1 - priority) * factor
        if factor < 0.1:
            strength *= 1 - 0.58 * ease((visible - 0.62) / 0.36) * ease((1 - priority) / 0.7)
        if not factor:
            strength *= 1 - 0.9 * ease((visible - 0.63) / 0.35)
        trial = body.symmetric(a + (b - a) * strength[:, None])
        if close(trial):
            return trial
    return a
