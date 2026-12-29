"""Strokes that lie on the skin, cut out of the skin itself.

The outline of such a stroke divides the triangles under it. Every point of the piece keeps its place on its triangle,
so it ends where the skin ends, folds where it folds, and goes with it into every state without looking for it again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import ray_hits, vertex_normals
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
_SAME = 1e6
_BEVEL_GUARD_PASSES = 12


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
        )


class Laid(OnSkin):
    """A stroke cut out of the skin."""

    def build(self) -> Cut:
        """The skin under the stroke, a little above it."""
        stroke, surface = self.stroke, self.surface
        band = self.band(stroke.base)
        soup, landed = self._cut(band)
        first, triangles = soup.welded()
        places = Anchors(*(values[first] for values in (soup.places().points, soup.places().weights)))
        along, x = soup.along.reshape(-1)[first], soup.x.reshape(-1)[first]
        depth = profile(stroke.depth, along) * crown(x, stroke.bevel) * (1 - stroke.rear_share)

        def raised(points: Array, normals: Array) -> Array:
            nrm = unit(normals)
            relief = _safe_crowned_depth(points, nrm, triangles, stroke.lift, depth) if stroke.bevel > 0.0 else depth
            return np.asarray(points + nrm * (stroke.lift + relief)[:, None])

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
            states[name] = raised(slid.read(points), slid.read(places.read(surface.normals(name))))
        normals = (
            np.asarray(vertex_normals(states[REST].astype(np.float32), triangles.astype(np.uint32)), dtype=float)
            if stroke.normals == "geometry"
            else surface.transferred(states[REST], REST)
        )
        pieces = len(np.unique(_parts(len(first), triangles)[triangles[:, 0]]))
        return Cut(places, triangles, states, np.c_[along, (x + 1) / 2], normals, self.relative(), landed, pieces)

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

    def _cut(self, band: Band) -> tuple[_Soup, float]:
        """The skin seen inside the band, with what folds or turns in from there, and how much of the band is seen."""
        soup, seen = self._inside(band)
        if not seen.any():
            message = "the stroke lies beside the skin or over an opening all the way; draw it on the skin"
            raise ValueError(message)
        first, group = soup.welded()
        points = soup.places().read(self.surface.at(self.stroke.base))[first]
        reach = float(self.width.max())
        flat = self._laid_out(points, soup.along.reshape(-1)[first], soup.x.reshape(-1)[first], band)
        seen[seen] = ~_through_a_gap(flat, group[seen], reach)
        landed = float(_areas(flat[group[seen]]).sum()) / float(np.trapezoid(2 * self.half, self.at) * self.length)
        far = _spread(points, group, np.unique(group[seen]), reach)
        near = far[group]
        some = near.min(axis=1) < reach
        found = _Soup(soup.ids[some], soup.weights[some], soup.along[some], soup.x[some])
        return found.within(reach - near[some]), min(landed, 1.0)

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

    def _inside(self, band: Band) -> tuple[_Soup, NDArray[np.bool_]]:
        """All skin inside the band, however deep, and which of its triangles are seen."""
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
        row, triangle, corner = row[alive], triangle[alive], corner[alive]
        pieces, count, d0, d1 = pieces[alive], count[alive], d0[alive], d1[alive]
        tiny = np.finfo(float).tiny

        def lateral(
            w_poly: Array, r_idx: NDArray[np.intp], c_tri: Array, r_d0: Array, r_d1: Array
        ) -> tuple[Array, Array, Array]:
            pts = np.einsum("nvk,nkc->nvc", w_poly, c_tri)
            u0 = np.maximum(np.einsum("nvk,nk->nv", w_poly, r_d0), 0.0)
            u1 = np.maximum(np.einsum("nvk,nk->nv", w_poly, r_d1), 0.0)
            share = u0 / np.maximum(u0 + u1, tiny)
            r1 = r_idx + 1
            l0 = np.einsum("nvc,nc->nv", pts - band.line[r_idx][:, None], band.across[r_idx])
            l1 = np.einsum("nvc,nc->nv", pts - band.line[r1][:, None], band.across[r1])
            lat = (1.0 - share) * l0 + share * l1
            hw = (1.0 - share) * self.half[r_idx][:, None] + share * self.half[r1][:, None]
            return share, lat, hw

        # Clip lateral bounds using row-continuous distance so adjacent cells agree bit-for-bit on shared row dividers.
        for side_sign in (1.0, -1.0):
            _, lat, hw = lateral(pieces, row, corner, d0, d1)
            pieces, count = _clip_values(pieces, count, hw + side_sign * lat)

        piece, fan = _fanned(pieces, count)
        spots = np.einsum("nvk,nkc->nvc", fan, corner[piece])
        keep = np.linalg.norm(np.cross(spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]), axis=1) / 2 > _SLIVER
        if not front:
            keep &= np.abs(dot(spots.mean(axis=1) - band.line[row[piece]], out[row[piece]])[:, 0]) < window
        piece, fan = piece[keep], fan[keep]
        seen = dot(faces[triangle[piece]], out[row[piece]])[:, 0] > _FACES
        if seen.any():
            seen[seen] = self._seen(spots[keep][seen], out[row[piece]][seen], np.inf if front else window)
        share, lat, hw = lateral(fan, row[piece], corner[piece], d0[piece], d1[piece])
        d_left, d_right = np.maximum(lat + hw, 0.0), np.maximum(hw - lat, 0.0)
        over = d_left / np.maximum(d_left + d_right, tiny)
        i = row[piece][:, None]
        along = self.at[i] + (self.at[i + 1] - self.at[i]) * np.clip(share, 0, 1)
        x = 2 * np.clip(over, 0, 1) - 1
        ids = np.broadcast_to(self.surface.triangles[skin[triangle[piece]]][:, None], fan.shape)
        return _Soup(ids, fan, along, x), seen

    def _seen(self, spots: Array, out: Array, window: float) -> NDArray[np.bool_]:
        """Which triangles have no other skin in front of all of them, as a lip has over the inside of the mouth."""
        if not len(spots):
            return np.empty(0, dtype=bool)
        middle = spots.mean(axis=1, keepdims=True)
        looks = np.concatenate([middle, spots + (middle - spots) * _INWARD], axis=1)
        ways = np.repeat(out, looks.shape[1], axis=0)
        points = self.surface.at(self.stroke.base).astype(np.float32)
        hits = ray_hits(points, self.surface.triangles, looks.reshape(-1, XYZ) + ways * _CLEAR, ways)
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
    # Each corner that stays, and after it the place where the edge from it crosses.
    made = np.stack([pieces, pieces + (there_at - pieces) * share], axis=2).reshape(len(pieces), 2 * size, 3)
    stays = np.stack([inside, crosses], axis=2).reshape(len(pieces), 2 * size)
    order = np.argsort(~stays, axis=1, kind="stable")[:, : size + 1]
    kept = np.where(crosses.sum(axis=1) > _MAX_CONVEX_CROSSINGS, 0, stays.sum(axis=1))
    return np.take_along_axis(made, order[..., None], axis=1), kept


def _clipped(pieces: Array, count: NDArray[np.intp], distance: Array) -> tuple[Array, NDArray[np.intp]]:
    """What of some convex pieces of triangles, as weights of their corners, lies where a distance is 0 or more."""
    return _clip_values(pieces, count, np.einsum("nvk,nk->nv", pieces, distance))


def _fanned(pieces: Array, count: NDArray[np.intp]) -> tuple[NDArray[np.intp], Array]:
    """Convex pieces as triangles from their first corner: which piece each is of, and the weights of its corners."""
    piece, second = np.nonzero(np.arange(1, pieces.shape[1])[None] < (count - 1)[:, None])
    return piece, np.stack([pieces[piece, 0], pieces[piece, second + 1], pieces[piece, second + 2]], axis=1)
