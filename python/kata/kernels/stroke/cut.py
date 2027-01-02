"""Strokes that lie on the skin, cut out of the skin itself.

The outline of such a stroke divides the triangles under it. Every point of the piece keeps its place on its triangle,
so it ends where the skin ends, folds where it folds, and goes with it into every state without looking for it again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import intersecting_faces, ray_hits, vertex_normals
from kata.kernels.stroke.band import Band, OnSkin
from kata.kernels.stroke.inward import Inward
from kata.kernels.stroke.line import (
    REST,
    XY,
    XYZ,
    Anchors,
    crown,
    dot,
    profile,
    unit,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.stroke.line import StrokeSpec


type Array = NDArray[np.float64]
# Steps over which what the skin does is evened out along a stroke, and how much a triangle has to face the viewer.
_EVEN = 2.0
_FACES = 0.02
# How far off the band skin still belongs to it where it is not drawn in front view, in widths and in steps.
_WINDOW = (1.0, 3.0)
# From where another skin hides one, in metres, and how far towards its middle a piece of a triangle is looked at.
_CLEAR = 2e-5
_INWARD = 0.1
# How near the outline of a stroke is on it.
_EDGE = 1e-3
# A gap is narrower than this share of a width, and what is behind it deeper than so many widths.
_GAP = 0.5
# A convex polygon boundary crosses a monotone side plane at most twice; more crossings indicate a non-convex clip.
_MAX_CONVEX_CROSSINGS = 2
_BEHIND = 2.0
# Pieces smaller than this are none, in square metres, and places closer than this on a triangle are one.
_SLIVER = 1e-13
_TIP_WIDTH = 1e-7
_SIGN_SNAP = 1e-12
_F32_SLIVER_EDGE = 1e-5
_F32_COLLAPSE_PASSES = 4
_MAX_MANIFOLD_EDGE = 2
_SAME = 1e6
_BEVEL_GUARD_PASSES = 12
_LIFT_GUARD_PASSES = 8
_LIFT_SMOOTH_PASSES = 2
# Crown stations in [-1, 1] placed where cos(pi*x) curves most; x = +/-0.5 is linear between +/-0.75 and +/-0.25.
_CROWN_STATIONS = np.array([-1.0, -0.75, -0.25, 0.0, 0.25, 0.75, 1.0], dtype=float)


def _has_bevel(stroke: StrokeSpec) -> bool:
    """Whether a laid stroke raises a non-flat beveled crown."""
    return stroke.bevel > 0.0 and stroke.depth is not None and bool(stroke.depth.any())


def _crown_profile(x: Array, stroke: StrokeSpec) -> Array:
    """Piecewise-linear crown matching `crown(x, bevel)` at `_CROWN_STATIONS` so slivers never spike."""
    if not _has_bevel(stroke):
        return crown(x, stroke.bevel)
    return np.asarray(np.interp(x, _CROWN_STATIONS, crown(_CROWN_STATIONS, stroke.bevel)), dtype=float)


def _safe_crowned_depth(
    points: Array,
    normals: Array,
    triangles: NDArray[np.intp],
    lift: float,
    depth: Array,
) -> Array:
    """Damp local crown slopes only on triangles whose normal would invert under beveled relief."""
    if not len(triangles) or not depth.any():
        return depth
    base = points + normals * lift
    base_n = np.cross(base[triangles[:, 1]] - base[triangles[:, 0]], base[triangles[:, 2]] - base[triangles[:, 0]])
    valid = np.linalg.norm(base_n, axis=1) > _SLIVER
    if not valid.any():
        return depth
    out = depth.copy()
    for _ in range(_BEVEL_GUARD_PASSES):
        lifted = points + normals * (lift + out)[:, None]
        cur_n = np.cross(
            lifted[triangles[:, 1]] - lifted[triangles[:, 0]], lifted[triangles[:, 2]] - lifted[triangles[:, 0]]
        )
        inverted = valid & ((base_n * cur_n).sum(axis=1) <= 0.0)
        if not inverted.any():
            break
        bad_tris = triangles[inverted]
        means = out[bad_tris].mean(axis=1, keepdims=True)
        out[bad_tris] = 0.5 * (out[bad_tris] + means)
    return out


def _pair_set(pairs: NDArray[np.uint32]) -> set[tuple[int, int]]:
    return {(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in pairs}


def _smooth_alpha(alpha: Array, triangles: NDArray[np.intp], passes: int) -> Array:
    """Spread lift-blending weights across mesh edges without reducing seeded vertices."""
    if not len(triangles) or not passes:
        return alpha
    a = np.concatenate(
        [triangles[:, 0], triangles[:, 1], triangles[:, 2], triangles[:, 1], triangles[:, 2], triangles[:, 0]]
    )
    b = np.concatenate(
        [triangles[:, 1], triangles[:, 2], triangles[:, 0], triangles[:, 0], triangles[:, 1], triangles[:, 2]]
    )
    deg = np.bincount(a, minlength=len(alpha)).astype(float)
    out = alpha.copy()
    for _ in range(passes):
        nbr_sum = np.bincount(a, weights=out[b], minlength=len(alpha))
        avg = np.divide(nbr_sum, deg, out=out.copy(), where=deg > 0)
        out = np.maximum(out, avg)
    return out


@dataclass(frozen=True)
class _LiftCheck:
    triangles: NDArray[np.intp]
    tris_u32: NDArray[np.uint32]
    base_n: Array
    valid: NDArray[np.bool_]
    base_pairs: set[tuple[int, int]]

    def issues(self, pos: Array) -> tuple[NDArray[np.bool_], set[tuple[int, int]], list[tuple[int, int]]]:
        tris = self.triangles
        cur_n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
        inv = self.valid & ((self.base_n * cur_n).sum(axis=1) <= 0.0)
        hits = intersecting_faces(pos.astype(np.float32), self.tris_u32, touch=0.0)["crossing"]
        hit_set = _pair_set(hits) if len(hits) else set()
        new_hits = [p for p in hit_set if p not in self.base_pairs]
        return inv, hit_set, new_hits


def _safe_lift(
    points: Array,
    normals: Array,
    out_dir: Array,
    triangles: NDArray[np.intp],
    *,
    relief_spec: tuple[float, Array, float],
) -> Array:
    """Raise a cut strip along surface normals, blending toward `out_dir` where concave creases would self-cross."""
    lift, depth, bevel = relief_spec
    nrm = unit(normals)
    relief = _safe_crowned_depth(points, nrm, triangles, lift, depth) if bevel > 0.0 else depth
    cand = np.asarray(points + nrm * (lift + relief)[:, None])
    if not len(triangles) or (lift == 0.0 and not depth.any()):
        return cand
    tris_u32 = triangles.astype(np.uint32)
    hits_initial = intersecting_faces(cand.astype(np.float32), tris_u32, touch=0.0)["crossing"]
    if not len(hits_initial):
        return cand
    base_n = np.cross(
        points[triangles[:, 1]] - points[triangles[:, 0]],
        points[triangles[:, 2]] - points[triangles[:, 0]],
    )
    valid = np.linalg.norm(base_n, axis=1) > _SLIVER
    base_hits = intersecting_faces(points.astype(np.float32), tris_u32, touch=0.0)["crossing"]
    check = _LiftCheck(triangles, tris_u32, base_n, valid, _pair_set(base_hits))
    inv, hit_set, new_hits = check.issues(cand)
    if not new_hits and len(hit_set) <= len(check.base_pairs):
        return cand
    best_pos, best_score = cand, (len(hit_set), int(inv.sum()))
    alpha = np.zeros(len(points), dtype=float)
    if len(base_hits):
        alpha[triangles[base_hits.ravel()]] = 1.0
    for _ in range(_LIFT_GUARD_PASSES):
        if inv.any():
            alpha[triangles[inv]] = 1.0
        if new_hits:
            alpha[triangles[np.array(new_hits, dtype=np.intp).ravel()]] = 1.0
        alpha = _smooth_alpha(alpha, triangles, _LIFT_SMOOTH_PASSES)
        mixed = (1.0 - alpha[:, None]) * nrm + alpha[:, None] * out_dir
        length = np.linalg.norm(mixed, axis=-1, keepdims=True)
        u = np.where(length > _SLIVER, np.divide(mixed, length, out=out_dir.copy(), where=length > _SLIVER), out_dir)
        rel = _safe_crowned_depth(points, u, triangles, lift, depth) if bevel > 0.0 else depth
        cand = np.asarray(points + u * (lift + rel)[:, None])
        inv, hit_set, new_hits = check.issues(cand)
        score = (len(hit_set), int(inv.sum()))
        if score < best_score:
            best_pos, best_score = cand, score
        if not new_hits and len(hit_set) <= len(check.base_pairs) and not inv.any():
            return cand
    rel = _safe_crowned_depth(points, out_dir, triangles, lift, depth) if bevel > 0.0 else depth
    fallback = np.asarray(points + out_dir * (lift + rel)[:, None])
    inv, hit_set, _ = check.issues(fallback)
    return fallback if (len(hit_set), int(inv.sum())) < best_score else best_pos


@dataclass(frozen=True)
class Cut:
    """A piece of the skin: its triangles, where its points are on the driver, and where they are in each state."""

    places: Anchors
    triangles: NDArray[np.int64]
    states: Mapping[str, Array]
    uv: Array
    normals: Array
    relative: Mapping[str, Array] = field(default_factory=dict)
    # How much of the stroke is on skin that is seen from where it faces, 0 to 1, and how many pieces it broke into.
    landed: float = 1.0
    pieces: int = 1
    clearance: float = 0.0
    driver_triangles: NDArray[np.intp] | None = None
    broken_at_fold: bool = False

    def follow(self, values: Array) -> Array:
        """What the driver's points carry, at each point."""
        return self.places.read(values)


@dataclass(frozen=True)
class _Soup:
    """Triangles of the skin, each corner a place on it, how far along the stroke it is and how far across, -1 to 1."""

    ids: NDArray[np.intp]
    weights: Array
    along: Array
    x: Array
    driver_tri: NDArray[np.intp]

    def welded(self) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """The first corner of each group that is one point, and the group of every corner.

        Two lips that touch share no points, so what lies on both stays two.
        """
        share = np.rint(self.weights.reshape(-1, 3) * _SAME).astype(np.int64)
        points = np.where(share > 0, self.ids.reshape(-1, 3).astype(np.int64), -1)
        order = np.argsort(points, axis=1, kind="stable")
        rows = [np.take_along_axis(values, order, axis=1) for values in (points, share)]
        key = np.c_[rows[0], rows[1], np.rint(self.along.reshape(-1) * _SAME).astype(np.int64)]
        _, first, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return first, group.reshape(-1, 3)

    def places(self) -> Anchors:
        """Where each corner is on the skin."""
        return Anchors(self.ids.reshape(-1, 3), self.weights.reshape(-1, 3))

    def within(self, distance: Array) -> _Soup:
        """What of the triangles lies where a distance, given at each corner, is 0 or more."""
        pieces, count = _clipped(np.repeat(np.eye(3)[None], len(distance), axis=0), np.full(len(distance), 3), distance)
        piece, fan = _fanned(pieces, count)
        return _Soup(
            self.ids[piece],
            np.einsum("nvk,nkc->nvc", fan, self.weights[piece]),
            np.einsum("nvk,nk->nv", fan, self.along[piece]),
            np.einsum("nvk,nk->nv", fan, self.x[piece]),
            self.driver_tri[piece],
        )


def _compact_mesh(
    first: NDArray[np.intp],
    triangles: NDArray[np.intp],
    driver_tri: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Drop index-degenerate triangles and compact referenced vertex indices."""
    nondeg = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    if nondeg.all():
        return first, triangles, driver_tri
    triangles = triangles[nondeg]
    used, remapped = np.unique(triangles, return_inverse=True)
    return first[used], remapped.reshape(-1, 3), driver_tri[nondeg]


def _ekey(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class _SliverTopology:
    """Live triangle-edge incidence for link-condition and boundary-pinch safe micro-edge collapses."""

    def __init__(self, n_verts: int, triangles: NDArray[np.intp]) -> None:
        self.parent = list(range(n_verts))
        self.tri_verts: list[list[int]] = [[int(t[0]), int(t[1]), int(t[2])] for t in triangles]
        self.alive: set[int] = set(range(len(triangles)))
        self.vert_tris: list[set[int]] = [set() for _ in range(n_verts)]
        self.edge_tris: dict[tuple[int, int], set[int]] = {}
        for ti, (a, b, c) in enumerate(self.tri_verts):
            self._add_tri(ti, a, b, c)

    def _add_tri(self, ti: int, a: int, b: int, c: int) -> None:
        self.tri_verts[ti] = [a, b, c]
        self.alive.add(ti)
        self.vert_tris[a].add(ti)
        self.vert_tris[b].add(ti)
        self.vert_tris[c].add(ti)
        for e in (_ekey(a, b), _ekey(b, c), _ekey(c, a)):
            self.edge_tris.setdefault(e, set()).add(ti)

    def _remove_tri(self, ti: int) -> None:
        self.alive.discard(ti)
        a, b, c = self.tri_verts[ti]
        self.vert_tris[a].discard(ti)
        self.vert_tris[b].discard(ti)
        self.vert_tris[c].discard(ti)
        for e in (_ekey(a, b), _ekey(b, c), _ekey(c, a)):
            tris = self.edge_tris.get(e)
            if tris is not None:
                tris.discard(ti)
                if not tris:
                    del self.edge_tris[e]

    def find(self, v: int) -> int:
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def _neighbors(self, v: int) -> set[int]:
        return {w for ti in self.vert_tris[v] for w in self.tri_verts[ti] if w != v}

    def is_boundary(self, v: int) -> bool:
        return any(len(self.edge_tris.get(_ekey(v, w), ())) == 1 for w in self._neighbors(v))

    def can_collapse(self, u: int, v: int) -> bool:
        shared = self.edge_tris.get(_ekey(u, v))
        if not shared or len(shared) > _MAX_MANIFOLD_EDGE:
            return False
        if len(shared) != 1 and self.is_boundary(u) and self.is_boundary(v):
            return False
        opp = {w for ti in shared for w in self.tri_verts[ti] if w not in (u, v)}
        return len(opp) == len(shared) and (self._neighbors(u) & self._neighbors(v)) == opp

    def collapse(self, keep: int, drop: int) -> None:
        for ti in list(self.edge_tris.get(_ekey(keep, drop), ())):
            self._remove_tri(ti)
        for ti in list(self.vert_tris[drop]):
            a, b, c = self.tri_verts[ti]
            self._remove_tri(ti)
            na = keep if a == drop else a
            nb = keep if b == drop else b
            nc = keep if c == drop else c
            if len({na, nb, nc}) == XYZ:
                self._add_tri(ti, na, nb, nc)
        self.parent[drop] = keep


def _choose_collapse_keep(topo: _SliverTopology, u: int, v: int, station_dist: Array) -> tuple[int, int]:
    u_bnd, v_bnd = topo.is_boundary(u), topo.is_boundary(v)
    if v_bnd and not u_bnd:
        return v, u
    if u_bnd and not v_bnd:
        return u, v
    if (float(station_dist[v]), v) < (float(station_dist[u]), u):
        return v, u
    return u, v


def _collapse_f32_pass(
    triangles: NDArray[np.intp],
    base: tuple[Array, Array],
    rest_pts: Array,
    station_dist: Array,
) -> NDArray[np.intp] | None:
    """Return a vertex merge map collapsing topology-safe micro-edges of float32-degenerate triangles, or None."""
    base_pts, base_nrm = base
    b32 = base_pts.astype(np.float32)
    r32 = rest_pts.astype(np.float32)
    bn = np.cross(b32[triangles[:, 1]] - b32[triangles[:, 0]], b32[triangles[:, 2]] - b32[triangles[:, 0]])
    rn = np.cross(r32[triangles[:, 1]] - r32[triangles[:, 0]], r32[triangles[:, 2]] - r32[triangles[:, 0]])
    skin_n = base_nrm[triangles[:, 0]] + base_nrm[triangles[:, 1]] + base_nrm[triangles[:, 2]]
    degen = ((bn.astype(np.float64) * skin_n).sum(axis=1) <= 0.0) | ((rn * rn).sum(axis=1) == 0.0)
    if not degen.any():
        return None
    topo = _SliverTopology(len(base_pts), triangles)
    merged = False
    for raw_ti in np.flatnonzero(degen):
        ti = int(raw_ti)
        if ti not in topo.alive:
            continue
        a, b, c = topo.tri_verts[ti]
        edges = sorted(
            (
                (float(np.linalg.norm(base_pts[b] - base_pts[a])), a, b),
                (float(np.linalg.norm(base_pts[c] - base_pts[b])), b, c),
                (float(np.linalg.norm(base_pts[a] - base_pts[c])), c, a),
            ),
            key=lambda item: item[0],
        )
        for elen, u, v in edges:
            if elen >= _F32_SLIVER_EDGE:
                break
            if not topo.can_collapse(u, v):
                continue
            keep, drop = _choose_collapse_keep(topo, u, v, station_dist)
            topo.collapse(keep, drop)
            merged = True
            break
    if not merged:
        return None
    return np.array([topo.find(i) for i in range(len(base_pts))], dtype=np.intp)


def _collapse_slivers_tracked(
    mesh: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]],
    base: tuple[Array, Array],
    rest_pts: Array,
    x: Array,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Collapse microscopic edges of triangles that quantize to zero or inverted float32 area without opening seams."""
    first, triangles, driver_tri = mesh
    base_pts, base_nrm = base
    station_dist = np.abs(x[:, None] - _CROWN_STATIONS[None, :]).min(axis=1)
    for _ in range(_F32_COLLAPSE_PASSES):
        if not len(triangles):
            break
        mapping = _collapse_f32_pass(triangles, (base_pts, base_nrm), rest_pts, station_dist)
        if mapping is None:
            break
        remapped = mapping[triangles]
        nondeg = (
            (remapped[:, 0] != remapped[:, 1]) & (remapped[:, 1] != remapped[:, 2]) & (remapped[:, 2] != remapped[:, 0])
        )
        remapped = remapped[nondeg]
        driver_tri = driver_tri[nondeg]
        if not len(remapped):
            return first[:0], remapped, driver_tri
        used, compact = np.unique(remapped, return_inverse=True)
        first = first[used]
        triangles = compact.reshape(-1, 3)
        base_pts = base_pts[used]
        base_nrm = base_nrm[used]
        rest_pts = rest_pts[used]
        station_dist = station_dist[used]
    return first, triangles, driver_tri


def _collapse_f32_slivers(
    first: NDArray[np.intp],
    triangles: NDArray[np.intp],
    base: tuple[Array, Array],
    rest_pts: Array,
    x: Array,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Collapse microscopic float32-degenerate edges without opening seams."""
    out_first, out_tris, _ = _collapse_slivers_tracked(
        (first, triangles, np.arange(len(triangles), dtype=np.intp)), base, rest_pts, x
    )
    return out_first, out_tris


class Laid(OnSkin):
    """A stroke cut out of the skin."""

    def build(self) -> Cut:
        """The skin under the stroke, a little above it."""
        stroke, surface = self.stroke, self.surface
        band = self.band(stroke.base)
        soup, landed, seen_full_pieces = self._cut(band)
        first, triangles, driver_tri = _compact_mesh(*soup.welded(), soup.driver_tri)
        soup_places = soup.places()
        places = Anchors(*(values[first] for values in (soup_places.points, soup_places.weights)))
        along, x = soup.along.reshape(-1)[first], soup.x.reshape(-1)[first]
        depth = profile(stroke.depth, along) * _crown_profile(x, stroke) * (1 - stroke.rear_share)
        if _has_bevel(stroke) and len(triangles):
            base_pts = places.read(surface.at(stroke.base))
            base_nrm = unit(places.read(surface.normals(stroke.base)))
            rest_skin = places.read(surface.at(REST))
            rest_nrm = unit(places.read(surface.normals(REST)))
            rest_preview = rest_skin + rest_nrm * (stroke.lift + depth)[:, None]
            first, triangles, driver_tri = _collapse_slivers_tracked(
                (first, triangles, driver_tri), (base_pts, base_nrm), rest_preview, x
            )
            places = Anchors(*(values[first] for values in (soup_places.points, soup_places.weights)))
            along, x = soup.along.reshape(-1)[first], soup.x.reshape(-1)[first]
            depth = profile(stroke.depth, along) * _crown_profile(x, stroke) * (1 - stroke.rear_share)

        band_out = unit(np.stack([np.interp(along, self.at, c) for c in band.out.T], axis=1))
        drawn = places.read(surface.at(stroke.base))
        flat = self._laid_out(drawn, along, x, band)
        inward = Inward.of(flat[:, :XY] / stroke.spacing, triangles, _rim(triangles, along, x))
        states = {}
        for name in (REST, *sorted(surface.states)):
            points = places.read(surface.at(name))
            if name != REST and np.array_equal(points, places.read(surface.positions)):
                continue
            slid = Anchors(np.arange(len(flat))[:, None], np.ones((len(flat), 1)))
            if name != stroke.base:
                slid = inward.at(self._share(flat, triangles, (drawn, points)))
            states[name] = _safe_lift(
                slid.read(points),
                slid.read(places.read(surface.normals(name))),
                unit(slid.read(band_out)),
                triangles,
                relief_spec=(stroke.lift, depth, stroke.bevel),
            )
        normals = (
            np.asarray(vertex_normals(states[REST].astype(np.float32), triangles.astype(np.uint32)), dtype=float)
            if stroke.normals == "geometry"
            else surface.transferred(states[REST], REST)
        )
        pieces = len(np.unique(_parts(len(first), triangles)[triangles[:, 0]]))
        return Cut(
            places,
            triangles,
            states,
            np.c_[along, (x + 1) / 2],
            normals,
            self.relative(),
            landed,
            pieces,
            driver_triangles=driver_tri,
            broken_at_fold=pieces > seen_full_pieces,
        )

    def _laid_out(self, points: Array, along: Array, x: Array, band: Band) -> Array:
        """Points of the skin by how far along the stroke they are, how far off its middle, and how far in front."""
        middle, out = (np.stack([np.interp(along, self.at, c) for c in v.T], axis=1) for v in (band.line, band.out))
        return np.asarray(np.c_[along * self.length, x * profile(self.width, along) / 2, dot(points - middle, out)])

    def _share(self, flat: Array, triangles: NDArray[np.int64], points: tuple[Array, Array]) -> Array:
        """How much nearer to the middle each point goes for a line no wider than drawn where a state stretches it.

        `flat` has the piece laid out: how far along it each point is, how far off its middle, and how deep.
        """
        edges = [flat[triangles[:, k], :XY] - flat[triangles[:, 0], :XY] for k in (1, 2)]
        area = np.abs(edges[0][:, 0] * edges[1][:, 1] - edges[0][:, 1] * edges[1][:, 0])
        sound = area > _SLIVER
        back = np.linalg.inv(np.stack(edges, axis=2)[sound])
        wide = []
        for at in points:
            corners = at[triangles[sound]]
            turn = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2) @ back
            ahead = np.linalg.norm(turn[..., 0], axis=1)
            wide.append(np.linalg.norm(np.cross(turn[..., 0], turn[..., 1]), axis=1) / np.maximum(ahead, _SLIVER))
        middle = flat[triangles[sound]].mean(axis=1)[:, 0]
        rows = self.at * self.length
        near = np.exp(-(((rows[:, None] - middle) / (_EVEN * self.stroke.spacing)) ** 2)) * area[sound]
        share = np.minimum(1.0, (near @ wide[0]) / np.maximum(near @ wide[1], np.finfo(float).tiny))
        return np.interp(flat[:, 0], rows, share)

    def _cut(self, band: Band) -> tuple[_Soup, float, int]:
        """The skin seen inside the band, with unoccluded walls and unfolding folds, seen share, and base pieces."""
        soup, seen, out_tri, window = self._inside(band)
        if not seen.any():
            message = "the stroke lies beside the skin or over an opening all the way; draw it on the skin"
            raise ValueError(message)
        first, group = soup.welded()
        nondeg = (group[:, 0] != group[:, 1]) & (group[:, 1] != group[:, 2]) & (group[:, 2] != group[:, 0])
        if not nondeg.all():
            soup = _Soup(
                soup.ids[nondeg],
                soup.weights[nondeg],
                soup.along[nondeg],
                soup.x[nondeg],
                soup.driver_tri[nondeg],
            )
            seen = seen[nondeg]
            out_tri = out_tri[nondeg]
            if not seen.any():
                message = "the stroke lies beside the skin or over an opening all the way; draw it on the skin"
                raise ValueError(message)
            first, group = soup.welded()
        points = soup.places().read(self.surface.at(self.stroke.base))[first]
        reach = float(self.width.max())
        flat = self._laid_out(points, soup.along.reshape(-1)[first], soup.x.reshape(-1)[first], band)
        seen[seen] = ~_through_a_gap(flat, group[seen], reach)
        landed = float(_areas(flat[group[seen]]).sum()) / float(np.trapezoid(2 * self.half, self.at) * self.length)
        seen_full_pieces = len(np.unique(_parts(len(first), group)[group[seen, 0]]))
        bridge = self._unoccluded_walls(soup, seen, out_tri, window) | self._unfolding(soup, seen, out_tri, window)
        if not bridge.any():
            found = _Soup(soup.ids[seen], soup.weights[seen], soup.along[seen], soup.x[seen], soup.driver_tri[seen])
            return found, min(landed, 1.0), seen_full_pieces
        allowed = seen | bridge
        sub_group = group[allowed]
        far = _spread(points, sub_group, np.unique(group[seen]), reach)
        near = far[sub_group]
        some = near.min(axis=1) < reach
        found_idx = np.flatnonzero(allowed)[some]
        found = _Soup(
            soup.ids[found_idx],
            soup.weights[found_idx],
            soup.along[found_idx],
            soup.x[found_idx],
            soup.driver_tri[found_idx],
        )
        return found.within(reach - near[some]), min(landed, 1.0), seen_full_pieces

    def _unoccluded_walls(
        self, soup: _Soup, seen: NDArray[np.bool_], out_tri: Array, window: float
    ) -> NDArray[np.bool_]:
        """Which unseen triangles are side-facing walls not occluded by skin in front of them."""
        walls = np.zeros(len(seen), dtype=bool)
        if seen.all():
            return walls
        unseen = np.flatnonzero(~seen)
        pts = self.surface.at(self.stroke.base)
        corners = pts[soup.ids[unseen, 0]]
        face_n = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        grazing = dot(face_n, out_tri[unseen])[:, 0] >= -_FACES
        if not grazing.any():
            return walls
        cand = unseen[grazing]
        spots = np.einsum("nvk,nkc->nvc", soup.weights[cand], pts[soup.ids[cand, 0]])
        vis = self._seen(spots, out_tri[cand], window, nudge=face_n[grazing])
        walls[cand[vis]] = True
        return walls

    def _unfolding(self, soup: _Soup, seen: NDArray[np.bool_], out_tri: Array, window: float) -> NDArray[np.bool_]:
        """Which unseen triangles turn front-facing and unoccluded in at least one other state."""
        unfolds = np.zeros(len(seen), dtype=bool)
        other_states = [s for s in (REST, *sorted(self.surface.states)) if s != self.stroke.base]
        if not other_states or seen.all():
            return unfolds
        unseen = np.flatnonzero(~seen)
        base_pts = self.surface.at(self.stroke.base)
        for state in other_states:
            remaining = np.flatnonzero(~unfolds[unseen])
            if not len(remaining):
                break
            pts_s = self.surface.at(state)
            if np.array_equal(pts_s, base_pts):
                continue
            rem_idx = unseen[remaining]
            corners = pts_s[soup.ids[rem_idx, 0]]
            face_n = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
            facing = dot(face_n, out_tri[rem_idx])[:, 0] > _FACES
            if not facing.any():
                continue
            cand = rem_idx[facing]
            spots_s = np.einsum("nvk,nkc->nvc", soup.weights[cand], pts_s[soup.ids[cand, 0]])
            vis = self._seen(spots_s, out_tri[cand], window, state=state)
            unfolds[cand[vis]] = True
        return unfolds

    def _candidates(
        self, band: Band, window: float, *, front: bool
    ) -> tuple[NDArray[np.intp], Array, Array, NDArray[np.intp], NDArray[np.intp]]:
        """Skin triangles whose AABBs overlap at least one cell along `band`."""
        points, corners = self.surface.at(self.stroke.base), self.surface.triangles
        grid = band.line[:, None] + band.across[:, None] * (self.half[:, None] * np.array([-1.0, 1.0]))[..., None]
        cells = np.concatenate([grid[:-1], grid[1:]], axis=1)
        slack = np.array([0.0, 0.0, np.inf]) if front else np.full(3, window)
        low, high = cells.min(axis=1) - slack, cells.max(axis=1) + slack
        shown = points[corners]
        near = ((shown.max(axis=1) >= low.min(axis=0)) & (shown.min(axis=1) <= high.max(axis=0))).all(axis=1)
        skin = np.flatnonzero(near)
        shown = shown[skin]
        faces = unit(np.cross(shown[:, 1] - shown[:, 0], shown[:, 2] - shown[:, 0]))
        row, triangle = np.nonzero(
            ((shown.max(axis=1) >= low[:, None]) & (shown.min(axis=1) <= high[:, None])).all(axis=2)
        )
        return skin, shown, faces, row, triangle

    def _inside(self, band: Band) -> tuple[_Soup, NDArray[np.bool_], Array, float]:
        """All skin inside the band, however deep, which triangles are seen, their outward vectors, and depth window."""
        front = self.front(self.stroke.base)
        window = _WINDOW[0] * float(self.width.max()) + _WINDOW[1] * self.stroke.spacing
        skin, shown, faces, row, triangle = self._candidates(band, window, front=front)
        out = unit(band.out[:-1] + band.out[1:])
        ahead = self.stroke.sign * np.cross(band.across, band.out)
        corner = shown[triangle]

        def from_row(at: NDArray[np.intp]) -> Array:
            return np.asarray(np.einsum("nkc,nc->nk", corner - band.line[at][:, None], ahead[at]))

        d0, d1 = from_row(row), -from_row(row + 1)
        pieces, count = np.repeat(np.eye(3)[None], len(row), axis=0), np.full(len(row), 3)
        for distance in (d0, d1):
            pieces, count = _clipped(pieces, count, distance)

        alive = count >= XYZ
        bucket = _PolyBucket(
            pieces[alive], count[alive], row[alive], triangle[alive], corner[alive], d0[alive], d1[alive]
        )
        evaluator = _BandEval(band, self.half)
        beveled = _has_bevel(self.stroke)
        fan, row_f, tri_f, cor_f, d0_f, d1_f = _clip_band_lateral(bucket, evaluator, beveled=beveled)

        spots = np.einsum("nvk,nkc->nvc", fan, cor_f)
        if beveled:
            # Keep microscopic beveled triangles into welding so post-weld compaction and sliver collapse close them
            # topologically instead of opening 3-edge interior pinholes.
            keep = np.ones(len(fan), dtype=bool)
        else:
            keep = np.linalg.norm(np.cross(spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]), axis=1) / 2 > _SLIVER
        if not front:
            keep &= np.abs(dot(spots.mean(axis=1) - band.line[row_f], out[row_f])[:, 0]) < window
        fan, row_f, tri_f, cor_f, d0_f, d1_f = (
            fan[keep],
            row_f[keep],
            tri_f[keep],
            cor_f[keep],
            d0_f[keep],
            d1_f[keep],
        )
        out_tri = out[row_f]
        window_eff = np.inf if front else window
        seen = dot(faces[tri_f], out_tri)[:, 0] > _FACES
        if seen.any():
            seen[seen] = self._seen(spots[keep][seen], out_tri[seen], window_eff)
        share, lat, hw = evaluator.lateral(fan, row_f, cor_f, d0_f, d1_f)
        d_left, d_right = np.maximum(lat + hw, 0.0), np.maximum(hw - lat, 0.0)
        span = np.maximum(d_left + d_right, np.finfo(float).tiny)
        over = np.divide(d_left, span, out=np.full_like(d_left, 0.5), where=hw > _TIP_WIDTH)
        i = row_f[:, None]
        along = self.at[i] + (self.at[i + 1] - self.at[i]) * np.clip(share, 0, 1)
        x = 2 * np.clip(over, 0, 1) - 1
        driver_tri = skin[tri_f]
        ids = np.broadcast_to(self.surface.triangles[driver_tri][:, None], fan.shape)
        return _Soup(ids, fan, along, x, driver_tri), seen, out_tri, window_eff

    def _seen(
        self,
        spots: Array,
        out: Array,
        window: float,
        state: str | None = None,
        *,
        nudge: Array | None = None,
    ) -> NDArray[np.bool_]:
        """Which triangles have no other skin in front of all of them, as a lip has over the inside of the mouth."""
        if not len(spots):
            return np.empty(0, dtype=bool)
        middle = spots.mean(axis=1, keepdims=True)
        looks = np.concatenate([middle, spots + (middle - spots) * _INWARD], axis=1)
        ways = np.repeat(out, looks.shape[1], axis=0)
        offset = ways * _CLEAR if nudge is None else (ways + np.repeat(nudge, looks.shape[1], axis=0)) * _CLEAR
        points = self.surface.at(self.stroke.base if state is None else state).astype(np.float32)
        hits = ray_hits(points, self.surface.triangles, looks.reshape(-1, XYZ) + offset, ways)
        hidden = np.zeros(len(ways), dtype=bool)
        hidden[hits["ray"][hits["distance"] < window]] = True
        return np.asarray(~hidden.reshape(len(spots), -1).all(axis=1))


def _parts(count: int, triangles: NDArray[np.intp]) -> NDArray[np.intp]:
    """One label per connected piece of a triangle mesh, for each point."""
    label = np.arange(count)
    while True:
        least = label.copy()
        np.minimum.at(least, triangles, label[triangles].min(axis=1, keepdims=True))
        if np.array_equal(least, label):
            return label
        label = least


def _through_a_gap(flat: Array, triangles: NDArray[np.intp], width: float) -> NDArray[np.bool_]:
    """Which triangles are of skin seen far behind the rest through a gap that a stroke this wide does not go into.

    So is the inside of a mouth between lips that do not quite meet.
    """
    of = _parts(len(flat), triangles)[triangles[:, 0]]
    corners = flat[triangles]
    area = _areas(corners)
    middle = corners.mean(axis=1)
    found = np.zeros(len(triangles), dtype=bool)
    for part in np.unique(of):
        own = of == part
        pairs, count = _edges(triangles[own])
        rim = pairs[count == 1]
        around = float(np.linalg.norm(flat[rim[:, 0], :XY] - flat[rim[:, 1], :XY], axis=1).sum())
        if own.all() or 2 * float(area[own].sum()) > _GAP * width * around:
            continue
        beside = np.linalg.norm(middle[own][:, None, :XY] - middle[~own][None, :, :XY], axis=2) < width
        front = np.where(beside, middle[~own][None, :, 2], -np.inf).max(axis=1)
        found[own] = float(np.median(front - middle[own][:, 2])) > _BEHIND * width
    return found


def _areas(corners: Array) -> Array:
    """How large some triangles are laid out flat."""
    edges = corners[:, 1:, :XY] - corners[:, :1, :XY]
    return np.asarray(np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) / 2)


def _edges(triangles: NDArray[np.intp]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every edge once, and how many triangles it is of."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def _spread(points: Array, triangles: NDArray[np.intp], start: NDArray[np.intp], reach: float) -> Array:
    """How far along the edges of some triangles each point is from the nearest of `start`, as far as `reach`."""
    far = np.full(len(points), np.inf)
    far[start] = 0
    a, b = (np.concatenate([triangles[:, i] for i in order]) for order in ((0, 1, 2, 1, 2, 0), (1, 2, 0, 0, 1, 2)))
    length = np.linalg.norm(points[a] - points[b], axis=1)
    while True:
        after = far.copy()
        np.minimum.at(after, b, np.where(far[a] < reach, far[a] + length, np.inf))
        if np.array_equal(after, far):
            return np.asarray(np.minimum(far, 2 * reach))
        far = after


def _rim(triangles: NDArray[np.int64], along: Array, x: Array) -> NDArray[np.intp]:
    """The edges of a piece that are not its outline, but where the skin ends."""
    pairs, count = _edges(triangles)
    pairs = pairs[count == 1]
    outline = [np.abs(value[pairs] - end) < _EDGE for value, end in ((along, 0), (along, 1), (x, -1), (x, 1))]
    return np.asarray(pairs[~np.any([one.all(axis=1) for one in outline], axis=0)])


def _assemble_clipped(
    pieces: Array,
    there_at: Array,
    inside: NDArray[np.bool_],
    crosses: NDArray[np.bool_],
    share: Array,
) -> tuple[Array, NDArray[np.intp], NDArray[np.bool_]]:
    """Emit surviving corners and edge-crossing vertices, flagging non-convex rows with >2 crossings."""
    size = pieces.shape[1]
    made = np.stack([pieces, pieces + (there_at - pieces) * share], axis=2).reshape(len(pieces), 2 * size, 3)
    stays = np.stack([inside, crosses], axis=2).reshape(len(pieces), 2 * size)
    order = np.argsort(~stays, axis=1, kind="stable")[:, : size + 1]
    overflow = crosses.sum(axis=1) > _MAX_CONVEX_CROSSINGS
    kept = np.where(overflow, 0, stays.sum(axis=1))
    return np.take_along_axis(made, order[..., None], axis=1), kept, overflow


def _clip_values(pieces: Array, count: NDArray[np.intp], here: Array) -> tuple[Array, NDArray[np.intp]]:
    """What of some convex pieces of triangles, as weights of their corners, lies where `here` is 0 or more."""
    size = pieces.shape[1]
    column = np.arange(size)
    after = np.where(column[None] + 1 < count[:, None], column[None] + 1, 0)
    there = np.take_along_axis(here, after, axis=1)
    there_at = np.take_along_axis(pieces, after[..., None], axis=1)
    valid = column[None] < count[:, None]
    inside, crosses = valid & (here >= 0), valid & ((here >= 0) != (there >= 0))
    share = np.divide(here, here - there, out=np.zeros_like(here), where=crosses)[..., None]
    out, kept, _ = _assemble_clipped(pieces, there_at, inside, crosses, share)
    return out, kept


def _quad_root_share(f0: Array, fm: Array, f1: Array, crosses: NDArray[np.bool_]) -> Array:
    """Exact root t in [0, 1] of the quadratic through (0, f0), (0.5, fm), (1, f1) on crossing edges."""
    a = 2.0 * (f0 - 2.0 * fm + f1)
    b = -3.0 * f0 + 4.0 * fm - f1
    c = f0
    disc = np.maximum(b * b - 4.0 * a * c, 0.0)
    root = np.where(f0 > 0.0, -1.0, 1.0) * np.sqrt(disc)
    same_sign = (b * root) >= 0.0
    nz = crosses & (f0 != 0.0) & (f1 != 0.0)
    t_cit = np.divide(2.0 * c, -b - root, out=np.zeros_like(f0), where=nz & same_sign & ((-b - root) != 0.0))
    t_std = np.divide(-b + root, 2.0 * a, out=np.zeros_like(f0), where=nz & ~same_sign & (a != 0.0))
    solved = np.clip(np.where(same_sign, t_cit, t_std), 0.0, 1.0)
    return np.asarray(np.where(f0 == 0.0, 0.0, np.where(f1 == 0.0, 1.0, solved)), dtype=float)


@dataclass(frozen=True)
class _PolyBucket:
    """Convex clipped polygon batch paired with per-cell row and skin triangle context."""

    pieces: Array
    count: NDArray[np.intp]
    row: NDArray[np.intp]
    tri: NDArray[np.intp]
    cor: Array
    d0: Array
    d1: Array

    def slice(self, mask: NDArray[np.bool_], pieces: Array, count: NDArray[np.intp]) -> _PolyBucket:
        return _PolyBucket(
            pieces[mask],
            count[mask],
            self.row[mask],
            self.tri[mask],
            self.cor[mask],
            self.d0[mask],
            self.d1[mask],
        )

    def trimmed(self) -> _PolyBucket:
        return _PolyBucket(
            self.pieces[:, : int(self.count.max())],
            self.count,
            self.row,
            self.tri,
            self.cor,
            self.d0,
            self.d1,
        )

    def empty(self) -> _PolyBucket:
        return self.slice(np.zeros(len(self.pieces), dtype=bool), self.pieces, self.count)

    def fan_triangles(self) -> _PolyBucket:
        """Fan every polygon into 3-vertex triangles so non-convex crossing count is at most 2."""
        idx, fan = _fanned(self.pieces, self.count)
        return _PolyBucket(
            fan,
            np.full(len(idx), XYZ, dtype=np.intp),
            self.row[idx],
            self.tri[idx],
            self.cor[idx],
            self.d0[idx],
            self.d1[idx],
        )


def _concat_buckets(buckets: list[_PolyBucket]) -> _PolyBucket:
    """Concatenate polygon buckets, padding vertex columns to the widest polygon."""
    max_v = max(b.pieces.shape[1] for b in buckets)
    padded = [
        b.pieces if b.pieces.shape[1] == max_v else np.pad(b.pieces, ((0, 0), (0, max_v - b.pieces.shape[1]), (0, 0)))
        for b in buckets
    ]
    return _PolyBucket(
        np.concatenate(padded),
        np.concatenate([b.count for b in buckets]),
        np.concatenate([b.row for b in buckets]),
        np.concatenate([b.tri for b in buckets]),
        np.concatenate([b.cor for b in buckets]),
        np.concatenate([b.d0 for b in buckets]),
        np.concatenate([b.d1 for b in buckets]),
    )


@dataclass(frozen=True)
class _BandEval:
    """Row-continuous lateral distance and exact bilinear cut evaluator along a band."""

    band: Band
    half: Array

    def _parts(
        self, w_poly: Array, r_idx: NDArray[np.intp], c_tri: Array, r_d0: Array, r_d1: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        pts = np.einsum("nvk,nkc->nvc", w_poly, c_tri)
        u0 = np.maximum(np.einsum("nvk,nk->nv", w_poly, r_d0), 0.0)
        u1 = np.maximum(np.einsum("nvk,nk->nv", w_poly, r_d1), 0.0)
        r1 = r_idx + 1
        l0 = np.einsum("nvc,nc->nv", pts - self.band.line[r_idx][:, None], self.band.across[r_idx])
        l1 = np.einsum("nvc,nc->nv", pts - self.band.line[r1][:, None], self.band.across[r1])
        return u0, u1, l0, l1, self.half[r_idx][:, None], self.half[r1][:, None]

    def lateral(
        self, w_poly: Array, r_idx: NDArray[np.intp], c_tri: Array, r_d0: Array, r_d1: Array
    ) -> tuple[Array, Array, Array]:
        u0, u1, l0, l1, h0, h1 = self._parts(w_poly, r_idx, c_tri, r_d0, r_d1)
        share = u0 / np.maximum(u0 + u1, np.finfo(float).tiny)
        return share, (1.0 - share) * l0 + share * l1, (1.0 - share) * h0 + share * h1

    def clip_cut(
        self, bucket: _PolyBucket, side_sign: float, cut_x: float
    ) -> tuple[Array, NDArray[np.intp], NDArray[np.bool_]]:
        """Clip `bucket` to `side_sign * (lat - cut_x * hw) >= 0` with exact roots and apex-safe signs."""
        pieces, count = bucket.pieces, bucket.count
        if not len(pieces):
            return pieces, count, np.zeros(0, dtype=bool)
        size = pieces.shape[1]
        column = np.arange(size)
        after = np.where(column[None] + 1 < count[:, None], column[None] + 1, 0)
        there_at = np.take_along_axis(pieces, after[..., None], axis=1)
        valid = column[None] < count[:, None]
        u0, u1, l0, l1, h0, h1 = self._parts(pieces, bucket.row, bucket.cor, bucket.d0, bucket.d1)
        g0 = side_sign * (l0 - cut_x * h0)
        g1 = side_sign * (l1 - cut_x * h1)
        denom = u0 + u1
        denom_scale = np.max(np.where(valid, denom, 0.0), axis=1, keepdims=True)
        apex0 = denom <= _SIGN_SNAP * denom_scale
        share0 = np.divide(u0, denom, out=np.full_like(u0, 0.5), where=~apex0)
        here = (1.0 - share0) * g0 + share0 * g1
        scale = np.max(np.abs(np.where(valid, here, 0.0)), axis=1, keepdims=True)
        here = np.where(np.abs(here) <= _SIGN_SNAP * scale, 0.0, here)
        there = np.take_along_axis(here, after, axis=1)
        inside, crosses = valid & (here >= 0.0), valid & ((here >= 0.0) != (there >= 0.0))

        # Regular edges (both endpoints have u0 + u1 > 0) solve the exact quadratic numerator.
        apex1 = np.take_along_axis(apex0, after, axis=1)
        regular = ~apex0 & ~apex1
        n0 = np.where(here == 0.0, 0.0, u1 * g0 + u0 * g1)
        n1 = np.take_along_axis(n0, after, axis=1)
        um0, um1, lm0, lm1, hm0, hm1 = self._parts(
            0.5 * (pieces + there_at), bucket.row, bucket.cor, bucket.d0, bucket.d1
        )
        nm = side_sign * (um1 * (lm0 - cut_x * hm0) + um0 * (lm1 - cut_x * hm1))
        t_reg = _quad_root_share(n0, nm, n1, crosses & regular)

        # Edges incident to a row-plane apex (u0 = u1 = 0) hold constant `share` on the open edge, hence linear root.
        share1 = np.take_along_axis(share0, after, axis=1)
        g0_next = np.take_along_axis(g0, after, axis=1)
        g1_next = np.take_along_axis(g1, after, axis=1)
        d0_a = (1.0 - share1) * g0 + share1 * g1
        t_a = np.where(
            here == 0.0,
            0.0,
            np.where(
                there == 0.0,
                1.0,
                np.divide(d0_a, d0_a - there, out=np.zeros_like(d0_a), where=(d0_a * there) < 0.0),
            ),
        )
        d1_b = (1.0 - share0) * g0_next + share0 * g1_next
        t_b = np.where(
            here == 0.0,
            0.0,
            np.where(
                there == 0.0,
                1.0,
                np.divide(here, here - d1_b, out=np.ones_like(here), where=(here * d1_b) < 0.0),
            ),
        )
        t_c = np.where(
            here == 0.0,
            0.0,
            np.where(
                there == 0.0,
                1.0,
                np.divide(here, here - there, out=np.zeros_like(here), where=crosses & apex0 & apex1 & (here != there)),
            ),
        )
        t_apex = np.where(apex0 & ~apex1, t_a, np.where(~apex0 & apex1, t_b, t_c))
        share = np.where(regular, t_reg, t_apex)[..., None]
        return _assemble_clipped(pieces, there_at, inside, crosses, share)


def _clip_bucket_side(cur: _PolyBucket, evaluator: _BandEval, side_sign: float, cut_x: float) -> _PolyBucket:
    """Clip a polygon bucket to one band side, fanning any non-convex overflow polygons into triangles."""
    trimmed = cur.trimmed()
    clipped, count, overflow = evaluator.clip_cut(trimmed, side_sign, cut_x)
    kept: list[_PolyBucket] = []
    ok = ~overflow & (count >= XYZ)
    if ok.any():
        kept.append(trimmed.slice(ok, clipped, count))
    if overflow.any():
        tris = trimmed.slice(overflow, trimmed.pieces, trimmed.count).fan_triangles()
        if len(tris.pieces):
            t_clip, t_cnt, _ = evaluator.clip_cut(tris, side_sign, cut_x)
            if (t_cnt >= XYZ).any():
                kept.append(tris.slice(t_cnt >= XYZ, t_clip, t_cnt))
    return _concat_buckets(kept) if kept else trimmed.empty()


def _clip_band_lateral(
    bucket: _PolyBucket, evaluator: _BandEval, *, beveled: bool
) -> tuple[Array, NDArray[np.intp], NDArray[np.intp], Array, Array, Array]:
    """Clip polygons to the band edges and, when beveled, split cleanly across `_CROWN_STATIONS`."""
    pieces, count = bucket.pieces, bucket.count
    if not beveled:
        # Clip lateral bounds using row-continuous distance so adjacent cells agree bit-for-bit on shared row dividers.
        for side_sign in (1.0, -1.0):
            _, lat, hw = evaluator.lateral(pieces, bucket.row, bucket.cor, bucket.d0, bucket.d1)
            pieces, count = _clip_values(pieces, count, hw + side_sign * lat)
        piece, fan = _fanned(pieces, count)
        return fan, bucket.row[piece], bucket.tri[piece], bucket.cor[piece], bucket.d0[piece], bucket.d1[piece]
    cur = bucket
    for side_sign in (1.0, -1.0):
        if not len(cur.pieces):
            break
        cur = _clip_bucket_side(cur, evaluator, side_sign, -side_sign)
    return _split_crown_bands(cur, evaluator)


def _split_bucket_at(cur: _PolyBucket, evaluator: _BandEval, station: float) -> tuple[list[_PolyBucket], _PolyBucket]:
    """Split a polygon bucket across one crown station, fanning any one- or two-sided overflow into triangles."""
    trimmed = cur.trimmed()
    lp, lcnt, l_over = evaluator.clip_cut(trimmed, -1.0, station)
    rp, rcnt, r_over = evaluator.clip_cut(trimmed, 1.0, station)
    bad = l_over | r_over
    left_parts: list[_PolyBucket] = []
    right_parts: list[_PolyBucket] = []
    good_l = ~bad & (lcnt >= XYZ)
    if good_l.any():
        left_parts.append(trimmed.slice(good_l, lp, lcnt))
    good_r = ~bad & (rcnt >= XYZ)
    if good_r.any():
        right_parts.append(trimmed.slice(good_r, rp, rcnt))
    if bad.any():
        tris = trimmed.slice(bad, trimmed.pieces, trimmed.count).fan_triangles()
        if len(tris.pieces):
            tlp, tlcnt, _ = evaluator.clip_cut(tris, -1.0, station)
            trp, trcnt, _ = evaluator.clip_cut(tris, 1.0, station)
            if (tlcnt >= XYZ).any():
                left_parts.append(tris.slice(tlcnt >= XYZ, tlp, tlcnt))
            if (trcnt >= XYZ).any():
                right_parts.append(tris.slice(trcnt >= XYZ, trp, trcnt))
    return left_parts, _concat_buckets(right_parts) if right_parts else trimmed.empty()


def _split_crown_bands(
    cur: _PolyBucket, evaluator: _BandEval
) -> tuple[Array, NDArray[np.intp], NDArray[np.intp], Array, Array, Array]:
    """Partition laterally-clipped polygons cleanly across transverse crown stations and fan to triangles."""
    finished: list[_PolyBucket] = []
    for cut_x in _CROWN_STATIONS[1:-1]:
        if not len(cur.pieces):
            break
        left_parts, cur = _split_bucket_at(cur, evaluator, float(cut_x))
        finished.extend(left_parts)
    if len(cur.pieces):
        finished.append(cur)
    if not finished:
        empty_f = np.empty((0, 3, 3), dtype=float)
        empty_i = np.empty(0, dtype=np.intp)
        return empty_f, empty_i, empty_i, empty_f, np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=float)
    fanned = [(*_fanned(b.pieces, b.count), b) for b in finished]
    return (
        np.concatenate([fan for _, fan, _ in fanned]),
        np.concatenate([b.row[idx] for idx, _, b in fanned]),
        np.concatenate([b.tri[idx] for idx, _, b in fanned]),
        np.concatenate([b.cor[idx] for idx, _, b in fanned]),
        np.concatenate([b.d0[idx] for idx, _, b in fanned]),
        np.concatenate([b.d1[idx] for idx, _, b in fanned]),
    )


def _clipped(pieces: Array, count: NDArray[np.intp], distance: Array) -> tuple[Array, NDArray[np.intp]]:
    """What of some convex pieces of triangles, as weights of their corners, lies where a distance is 0 or more."""
    return _clip_values(pieces, count, np.einsum("nvk,nk->nv", pieces, distance))


def _fanned(pieces: Array, count: NDArray[np.intp]) -> tuple[NDArray[np.intp], Array]:
    """Convex pieces as triangles from their first corner: which piece each is of, and the weights of its corners."""
    piece, second = np.nonzero(np.arange(1, pieces.shape[1])[None] < (count - 1)[:, None])
    return piece, np.stack([pieces[piece, 0], pieces[piece, second + 1], pieces[piece, second + 2]], axis=1)
