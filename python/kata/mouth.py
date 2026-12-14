"""Shape a neutral mouth and turn the lips into a closed seam. Coordinates are +Y up, +Z forward."""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

import kata

type Array = NDArray[np.float64]
type Indices = NDArray[np.intp]
type Trace = tuple[tuple[float, float], ...]

_MIN_TRACE = 2
_THIN_STROKE = 0.008
_WIDTH_GUIDE = (0.7, 1.3)


def _trace(points: ArrayLike) -> Trace:
    a = np.asarray(points, dtype=float)
    if a.shape[1:] != (2,) or len(a) < _MIN_TRACE or not np.isfinite(a).all() or (np.diff(a[:, 0]) <= 0).any():
        msg = "Give at least two finite (x, y) points in strictly increasing screen X order"
        raise ValueError(msg)
    return tuple((float(x), float(y)) for x, y in a)


@dataclass(frozen=True)
class Design:
    """Edit relative to the input opening. Positive up/forward move the entire mouth.

    width is a multiplier. right, up and forward use input widths. All other
    distances use output widths. line replaces the centerline relative to its
    midpoint. wrap replaces corner recession. None retains the input profile.
    The two rolls push out the lip crests independently of the contact line.
    """

    width: float = 1.0
    right: float = 0.0
    up: float = 0.0
    forward: float = 0.0
    line: Trace | None = None
    profile: Trace | None = None
    corners: float = 0.0
    wrap: float | None = None
    upper_roll: float = 0.0
    lower_roll: float = 0.0
    stroke: float = 0.026
    center_thin: float = 0.25
    inset: float = 0.03
    clearance: float | None = 0.015
    rounding: float = 0.0
    normal_blend: float = 0.0
    outline_fade: float = 0.0

    def __post_init__(self) -> None:
        if self.line is not None:
            line = _trace(self.line)
            if line[0][0] != 0 or line[-1][0] != 1:
                msg = "Use line samples from x=0 to 1, or use fit_front for pixels"
                raise ValueError(msg)
            object.__setattr__(self, "line", line)
        if self.profile is not None:
            profile = _trace(self.profile)
            if profile[0][1] or profile[-1][1]:
                msg = "End the side profile at zero displacement on both sides"
                raise ValueError(msg)
            object.__setattr__(self, "profile", profile)
        self._validate_dimensions()

    def _validate_dimensions(self) -> None:
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name in {"line", "profile"} or (name in {"wrap", "clearance"} and value is None):
                continue
            if not math.isfinite(value):
                msg = f"Use a finite mouth dimension for {name}"
                raise ValueError(msg)
        if self.width <= 0 or self.stroke < 0 or self.inset <= 0 or self.center_thin > 1:
            msg = "Use positive width and inset, nonnegative stroke and center_thin <= 1"
            raise ValueError(msg)
        if self.clearance is not None and self.clearance < 0:
            msg = "Use a nonnegative clearance or None"
            raise ValueError(msg)
        if not 0 <= self.normal_blend <= 1 or not 0 <= self.outline_fade <= 1:
            msg = "Use normal_blend and outline_fade between 0 and 1"
            raise ValueError(msg)

    def warnings(self) -> list[str]:
        hints = []
        if self.stroke * (1 - self.center_thin) < _THIN_STROKE:
            hints.append("Thin center. Check for a broken line at portrait scale.")
        if not _WIDTH_GUIDE[0] <= self.width <= _WIDTH_GUIDE[1]:
            hints.append("Large width change. Inspect the triangles just outside the corners.")
        if self.forward < 0 or self.wrap is not None:
            hints.append("Check the inner surfaces against the new profile with visible_pixels.")
        return hints


def fit_front(
    points: Sequence[Sequence[float]],
    *,
    source: tuple[float, float, float] | None = None,
    stroke_px: float | None = None,
    prior: Design = Design(),
) -> Design:
    """Trace the crease left to right in front pixels, Y down.

    Optionally give (center X, center Y, width) of the source mouth in the
    same orthographic frame. Use the height at midspan, not the box center.
    Without registration only the shape changes. Depth comes from the prior.
    """
    x, y = np.array(_trace(points)).T
    span = x[-1] - x[0]
    mid = (x[-1] + x[0]) / 2
    level = np.interp(mid, x, y)
    if source is not None:
        cx, cy, width = source
        if width <= 0 or not np.isfinite(source).all():
            msg = "Use a finite source center and a positive width in the sheet frame"
            raise ValueError(msg)
        prior = replace(
            prior, width=float(span / width), right=float((mid - cx) / width), up=float((cy - level) / width)
        )
    if stroke_px is not None:
        prior = replace(prior, stroke=float(stroke_px / span))
    return replace(prior, line=_trace(np.c_[(x - x[0]) / span, (level - y) / span]))


def fit_side(
    samples: Sequence[Sequence[float]],
    *,
    crease_y: float,
    width_px: float,
    prior: Design = Design(),
) -> Design:
    """Correct a left-facing orthographic profile from aligned silhouette samples.

    Trace (pixel Y, current X, wanted X) from top to bottom. Mark an unchanged
    point at each end. width_px is the finished front span at this scale.
    Supply the front design used to render the current profile as prior.
    """
    a = np.asarray(samples, dtype=float)
    if a.shape[1:] != (3,) or not np.isfinite(a).all() or not math.isfinite(width_px) or width_px <= 0:
        msg = "Provide finite (y, current x, wanted x) pixels and a positive front span"
        raise ValueError(msg)
    y, before, after = a[::-1].T
    profile = _trace(np.c_[crease_y - y, before - after] / width_px)
    return replace(prior, profile=profile)


@dataclass(frozen=True)
class Opening:
    """Two vertex chains from screen left to right, both including both corners."""

    upper: Indices
    lower: Indices

    @property
    def ring(self) -> Indices:
        return np.concatenate((self.upper, self.lower[-2:0:-1]))


def _skin(face: kata.Part) -> Indices:
    return np.asarray(np.delete(face.indices, face.regions.get("mouth_interior", []), axis=0), dtype=np.intp)


def _boundary(face: kata.Part, skin: Indices) -> Indices:
    xyz = face.positions
    # Region and seam edits can leave redundant or sparsely sampled marks.
    # Use them to select a cycle, never to reconstruct the ordering.
    marks = [w @ xyz[face.indices[tri]] for key, (tri, w) in face.landmarks.items() if key.startswith("mouth.")]
    # Welding joins UV splits but may also fuse touching lips. Retry
    # using only index connectivity in the latter case.
    index_xyz = np.zeros_like(xyz)
    index_xyz[:, 0] = np.arange(len(xyz))
    for positions in (xyz, index_xyz):
        loops = kata.boundary_loops(positions, skin.astype(np.uint32))
        if marks and loops:
            nearest = np.array([np.linalg.norm(xyz[r, None] - marks, axis=2).min(0) for r in loops])
            scores = (nearest < 0.05 * np.array([np.ptp(xyz[r, 0]) for r in loops])[:, None]).sum(1)
            if scores.max() and (scores == scores.max()).sum() == 1:
                return loops[int(scores.argmax())].astype(np.intp)
    msg = "Cannot identify a mouth boundary. Annotate the lip corners or supply ring= in cyclic order"
    raise ValueError(msg)


def opening(face: kata.Part, ring: ArrayLike | None = None) -> Opening:
    """Find the marked skin opening, or use an explicit cyclic loop on a different topology."""
    xyz, skin = face.positions, _skin(face)
    ids = _boundary(face, skin) if ring is None else np.asarray(ring)
    if (
        ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= len(xyz)
    ):
        msg = "Supply a cycle of vertex indices on this face"
        raise ValueError(msg)
    ids = np.roll(ids.astype(np.intp), -xyz[ids, 0].argmin())
    split = int(xyz[ids, 0].argmax())
    a, b = ids[: split + 1], np.r_[ids[0], ids[: split - 1 : -1]]
    if min(len(a), len(b)) < 3 or len(np.unique(ids)) != len(ids) or np.ptp(xyz[ids, 0]) == 0:  # noqa: PLR2004
        msg = "Expected two lip arcs with an interior point each. Supply a cycle without repeating the first vertex"
        raise ValueError(msg)

    def tissue(chain: Indices) -> float:
        # Neutral lips may overlap. Identify the upper arc by the skin it
        # supports, even if its vertices sit below the lower arc in projection.
        adjacent = skin[np.isin(skin, chain[1:-1]).any(1)]
        neighbors = np.setdiff1d(adjacent, ids)
        return float(xyz[neighbors if len(neighbors) else chain, 1].mean())

    return Opening(a, b) if tissue(a) >= tissue(b) else Opening(b, a)


def _axis(chain: Array) -> Array:
    # A turned-in edge can double back in X. In that case match by distance
    # along the arc, retaining every boundary edge in its original order.
    x = chain[:, 0]
    if np.all(np.diff(x) > 0):
        return x
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
    return np.asarray(x[0] + (x[-1] - x[0]) * (length / length[-1]))


def _sample(points: Array, x: Array) -> Array:
    axis = _axis(points)
    return np.column_stack([np.interp(x, axis, column) for column in points.T])


def _chart(xyz: Array, o: Opening) -> tuple[Array, Array]:
    # Locate split UV copies without allocating a face-size by lip-size matrix.
    _, group = np.unique(xyz, axis=0, return_inverse=True)
    x = np.empty(len(xyz))
    x[group] = xyz[:, 0]
    signs = np.zeros(len(x))
    for ids, side in ((o.upper, 1), (o.lower, -1)):
        x[group[ids]] = _axis(xyz[ids])
        signs[group[ids[1:-1]]] = side
    x, signs = x[group], signs[group]
    # Distinguish opposite sides of a fully closed source.
    signs[o.upper[1:-1]], signs[o.lower[1:-1]] = 1, -1
    return x, signs


def _fade(distance: Array) -> Array:
    t = np.minimum(distance, 1)
    return np.asarray(1 - t * t * (3 - 2 * t))


def _relax_skin(xyz: Array, result: Array, skin: Indices, ring: Indices) -> None:
    """Keep a sliver of the original projected area outside each pinned lip edge.

    A narrow triangle just beyond a corner can switch sides as the crease
    thickens. Project violated area constraints along their XY gradients.
    Weld the local chart for the solve so split UVs stay coincident.
    """
    affected = np.any(result != xyz, axis=1)
    affected[skin[np.isin(skin, ring).any(1)].ravel()] = True
    tris = skin[affected[skin].any(1)]
    if not len(tris):
        return
    ids, inverse = np.unique(tris, return_inverse=True)
    _, first, welded = np.unique(xyz[ids], axis=0, return_index=True, return_inverse=True)
    faces = welded[inverse.reshape(-1, 3)]
    xy = result[ids[first], :2]
    free = affected[ids[first]] & ~np.isin(welded[first], welded[np.isin(ids, ring)])

    def area(points: Array) -> Array:
        a, b, c = points[faces].transpose(1, 0, 2)
        return np.asarray((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))

    initial = area(xyz[ids[first], :2])
    for _ in range(8):
        residual = 0.2 * initial - area(xy)
        bad = residual * initial > 0
        if not bad.any():
            break
        active = faces[bad]
        points = xy[active]
        edge = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
        gradient = edge[:, :, ::-1] * [1, -1] * free[active, None]
        step = residual[bad] / np.maximum((gradient**2).sum((1, 2)), 1e-24)
        np.add.at(xy, active, step[:, None, None] * gradient)
    moving = free[welded]
    result[ids[moving], :2] = xy[welded[moving]]


def shape(face: kata.Part, design: Design = Design(), *, ring: ArrayLike | None = None) -> kata.Part:
    """Warp the skin locally, retaining the indexing, UVs and morph deltas."""
    o = opening(face, ring)
    xyz = face.positions.astype(float)
    upper, lower = xyz[o.upper], xyz[o.lower]
    width = upper[-1, 0] - upper[0, 0]
    span = width * design.width
    midpoint = np.array([(upper[0, 0] + upper[-1, 0]) / 2])
    center = (_sample(upper, midpoint) + _sample(lower, midpoint))[0] / 2
    x, sides = _chart(xyz, o)
    y, z = xyz[:, 1:].T
    top, bottom = _sample(upper, x), _sample(lower, x)
    ref = (top + bottom) / 2
    u = np.clip((x - center[0]) * 2 / width, -1, 1)
    # Compact support in the muzzle. Fade behind the rim too, so the same
    # projection on the back of the head never moves. Include UV seam copies.
    dy = (y - ref[:, 1]) / width
    dx = np.maximum(0, abs(x - center[0]) / width - 0.5)
    dz = np.maximum(0, ref[:, 2] - z) / width
    weight = _fade(np.sqrt((dx / 0.65) ** 2 + (dy / 0.55) ** 2 + (dz / 0.8) ** 2))
    on_rim = sides != 0
    sign = np.where(on_rim, sides, np.sign(dy))
    weight[on_rim], dy[on_rim] = 1, 0
    shift = np.zeros_like(xyz)
    shift[:, 0] = design.right * width + u * (span - width) / 2
    shift[:, 1] = design.up * width + design.corners * span * u**2
    if design.line is not None:
        tx, ty = np.array(design.line).T
        line = np.interp((u + 1) / 2, tx, ty) - np.interp(0.5, tx, ty)
        shift[:, 1] += center[1] + line * span - ref[:, 1]
    # Spend more samples on the rounded ends of a thick stroke. The
    # remapping fixes the corners and stays monotone for all stroke sizes.
    du = 0.45 * np.tanh(design.rounding) * u**3 * (1 - u**2) * _fade(abs(dy) / 0.32)
    shift[:, 0] += span * du / 2
    taper = np.sqrt(1 - u**14)
    stroke = design.stroke * span * taper * (1 - design.center_thin * np.exp(-((u / 0.4) ** 2)))
    shift[:, 1] += sign * (stroke - (top[:, 1] - bottom[:, 1])) * 0.5 * _fade(abs(dy) / 0.28)
    shift[:, 2] = design.forward * width
    if design.wrap is not None:
        shift[:, 2] += center[2] - design.wrap * span * (u + du) ** 2 - ref[:, 2]
    roll = np.where(dy > 0, design.upper_roll, design.lower_roll)
    t = abs(dy) / 0.12
    shift[:, 2] += span * roll * t * np.exp(1 - t) * (1 - u**2)
    result = xyz + shift * weight[:, None]
    if design.profile is not None:
        height, advance = np.array(design.profile).T
        level = (result[:, 1] - center[1] - design.up * width) / span
        # Bias the profile toward the midline. Keep the back of the head fixed.
        influence = _fade(np.hypot((x - center[0]) / width, dz))
        result[:, 2] += span * influence * np.interp(level, height, advance)
    _relax_skin(xyz, result, _skin(face), o.ring)
    reach = _fade(np.hypot((x - center[0]) / width, dy / 0.35)) * weight
    fade = _fade(np.sqrt((dx / 0.95) ** 2 + (dy / 0.84) ** 2 + dz**2))
    return _finish(face, result, design, reach, fade)


def _finish(face: kata.Part, result: Array, design: Design, reach: Array, fade: Array) -> kata.Part:
    if design.outline_fade:
        attrs = face.attributes
        old = attrs.get("_KATA_OUTLINE_WIDTH", np.ones((len(result), 1)))
        attrs["_KATA_OUTLINE_WIDTH"] = (old * (1 - design.outline_fade * np.minimum(fade * 4, 1)[:, None])).astype(
            np.float32
        )
        face = face.replace(attributes=attrs)
    if design.normal_blend and face.normals is not None:
        geometric = kata.vertex_normals(result.astype(np.float32), face.indices)
        mix = (design.normal_blend * reach)[:, None]
        normals = face.normals + mix * (geometric - face.normals)
        n = np.linalg.norm(normals, axis=1)
        active = (reach > 0) & (n > 0)
        normals[active] /= n[active, None]
        return face.replace(positions=result, normals=normals)
    return face.replace(positions=result)


def _zipper(outer: Array, inner: Array) -> Indices:
    """Advance one edge at a time. No extra vertices along the skin boundary."""
    a, b = 0, 0
    offset = len(outer)
    triangles = []
    while a + 1 < len(outer) or b + 1 < len(inner):
        if b + 1 == len(inner) or (a + 1 < len(outer) and outer[a + 1] <= inner[b + 1]):
            triangles.append((a, a + 1, b + offset))
            a += 1
        else:
            triangles.append((a, b + 1 + offset, b + offset))
            b += 1
    return np.array(triangles, dtype=np.intp)


def lining(
    face: kata.Part, *, inset: float = 0.03, material: str | None = None, ring: ArrayLike | None = None
) -> kata.Part:
    """Roll each lip into the same recessed seam. Retain separate drivers on the two sides."""
    o = opening(face, ring)
    xyz = face.positions.astype(float)
    a, b = xyz[o.upper], xyz[o.lower]
    width = a[-1, 0] - a[0, 0]
    if not math.isfinite(inset) or inset <= 0:
        msg = "Use a positive, finite inset in mouth widths"
        raise ValueError(msg)
    x = np.linspace(a[0, 0], a[-1, 0], max(len(a), len(b)))[1:-1]
    seam = (_sample(a, x) + _sample(b, x)) / 2
    seam[:, 2] -= width * inset
    strips: list[Array] = []
    drivers: list[Indices] = []
    triangles, uv = [], []
    offset = 0
    for ids, side in ((o.upper, 1), (o.lower, -1)):
        outside = xyz[ids]
        strips.extend((outside, seam))
        nearest = abs(outside[:, 0, None] - x).argmin(0)
        drivers.extend((ids, ids[nearest]))
        faces = _zipper(_axis(outside), x)
        triangles.append((faces[:, ::-1] if side == 1 else faces) + offset)
        offset += len(ids) + len(x)
        u = (np.r_[outside[:, 0], x] - a[0, 0]) / width
        uv.append(np.c_[u, np.r_[np.full(len(ids), 0.5 - 0.5 * side), np.full(len(x), 0.5)]])
    points, tris, follow = (
        np.vstack(strips).astype(np.float32),
        np.vstack(triangles).astype(np.uint32),
        np.concatenate(drivers),
    )
    morphs = {
        name: kata.Morph(morph.positions[follow])
        for name, morph in face.morphs.items()
        if np.any(morph.positions[follow])
    }
    # Keep the two inner rows bit-identical after skin evaluation, even
    # with imperfectly normalized inputs. Their morph drivers stay distinct.
    skin = follow.copy()
    skin[-len(x) :] = drivers[1]
    return kata.Part(
        points,
        tris,
        uvs=np.vstack(uv),
        normals=kata.vertex_normals(points, tris),
        joints=None if face.joints is None else face.joints[skin],
        weights=None if face.weights is None else face.weights[skin],
        morphs=morphs,
        material=material,
        attributes={"_KATA_OUTLINE_WIDTH": np.zeros((len(points), 1))},
    )


def recess(
    character: kata.Character, setback: float, *, path: str = "head.face", ring: ArrayLike | None = None
) -> kata.Character:
    """Seat the existing oral assembly as a unit behind the rim, without resizing it.

    setback is a minimum Z separation in mouth widths, sampled at interior
    vertices. The shift is one-sided. Inspect side views for protrusions.
    """
    names = [p for role in ("interior", "teeth", "tongue") for p in character.parts("mouth." + role)]
    if not names:
        return character
    face = character.part(path)
    o = opening(face, ring)
    points = np.vstack([character.part(name).positions for name in names]).astype(float)
    if not len(points):
        return character
    a, b = face.positions[o.upper].astype(float), face.positions[o.lower].astype(float)
    rear = np.minimum(_sample(a, points[:, 0])[:, 2], _sample(b, points[:, 0])[:, 2])
    delta = float((rear - points[:, 2]).min() - setback * np.ptp(a[:, 0]))
    if delta < 0:
        for name in names:
            part = character.part(name)
            character = character.with_part(name, part.replace(positions=part.positions + np.array([0, 0, delta])))
    return character


def build(
    character: kata.Character,
    design: Design = Design(),
    *,
    path: str = "head.face",
    ring: ArrayLike | None = None,
    material: str | None = None,
) -> kata.Character:
    """Replace the neutral lip shape and lining. Set clearance=None to leave the interior in place."""
    params = {"design": asdict(design), "face": path, "material": material}
    if ring is not None:
        params["ring"] = np.asarray(ring).tolist()
    face = shape(character.part(path), design, ring=ring)
    c = character.with_part(path, face)
    if design.clearance is not None:
        c = recess(c, design.inset + design.clearance, path=path, ring=ring)
    if material is None:
        material = "mouth.crease"
        taken = {c.part(n).material for n in c.parts() if n != "mouth.lining"} if material in c.materials else set()
        while material in taken:
            material += ".ink"
        pbr = {"baseColorFactor": [0.24, 0.095, 0.085, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0}
        c = c.with_material(material, {"pbrMetallicRoughness": pbr, "doubleSided": True})
    elif material not in c.materials:
        msg = f"Add the lining material {material!r} with with_material before building"
        raise ValueError(msg)
    strip = lining(face, ring=ring, inset=design.inset, material=material)
    strip = strip.replace(recipe={"op": "mouth.build", "params": params})
    mapping = c.mapping
    names = set(strip.morphs)
    for binds in mapping.get("expressions", {}).values():
        binds[:] = [v for v in binds if v["part"] != "mouth.lining"]
        binds.extend([{**v, "part": "mouth.lining"} for v in binds if v["part"] == path and v["morph"] in names])
    return c.with_part("mouth.lining", strip).with_mapping(mapping)


def measure(face: kata.Part, *, ring: ArrayLike | None = None) -> dict[str, Any]:
    """Read the actual outer band. Positive gap is stroke height, not evidence of a leak."""
    o = opening(face, ring)
    xyz = face.positions.astype(float)
    a, b = xyz[o.upper], xyz[o.lower]
    x = np.unique(np.r_[_axis(a), _axis(b), (a[0, 0] + a[-1, 0]) / 2])
    top, bottom = _sample(a, x), _sample(b, x)
    middle = np.searchsorted(x, (a[0, 0] + a[-1, 0]) / 2)
    center = (top[middle] + bottom[middle]) / 2
    width = a[-1, 0] - a[0, 0]
    gap = top[:, 1] - bottom[:, 1]
    return {
        "vertices": [len(a), len(b)],
        "width_mm": float(width * 1000),
        "center_mm": (center * 1000).tolist(),
        "corners_up_mm": ((a[[0, -1], 1] - center[1]) * 1000).tolist(),
        "wrap": float((center[2] - a[[0, -1], 2].mean()) / width),
        "stroke_mm": float(gap.max() * 1000),
        "overlap_mm": float(-gap.min() * 1000),
    }


def seal(character: kata.Character, *, path: str = "head.face", ring: ArrayLike | None = None) -> dict[str, int]:
    """Compare the lining to the actual skin edges before and after rest skinning.

    Count edges without exactly two incidents after welding exact positions.
    A T-junction counts even if it would pass a distance tolerance test.
    """
    face, strip = character.part(path), character.part("mouth.lining")
    rim = opening(face, ring).ring
    triangles = strip.indices

    def unmatched(skin: ArrayLike, lining: ArrayLike) -> int:
        _, ids = np.unique(np.vstack((lining, np.asarray(skin)[rim])), axis=0, return_inverse=True)
        edge = ids[-len(rim) :]
        t = ids[triangles]
        pairs = np.vstack((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]], np.c_[edge, np.roll(edge, -1)]))
        _, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
        return int(np.count_nonzero(counts != 2))  # noqa: PLR2004 - two faces meet at a manifold edge

    rest = kata.evaluate(character)
    return {
        "bind_unpaired": unmatched(face.positions, strip.positions),
        "rest_unpaired": unmatched(rest[path], rest["mouth.lining"]),
    }


def visible_pixels(image: kata.Render) -> dict[str, int]:
    """Count the frontmost samples per mouth part, including zeroes."""
    ids = image.channels["id"][..., 0]
    return {name: int((ids == i).sum()) for i, name in enumerate(image.parts) if name.startswith("mouth.")}


def crossings(character: kata.Character, *, path: str = "head.face") -> dict[str, list[list[int]]]:
    """Return pairs of triangle indices crossing at rest, even when the seam is closed.

    Test the complete face so triangle indices refer to the original part.
    Compare to the input to distinguish pre-existing intersections.
    """
    rest = kata.evaluate(character)
    face = character.part(path)
    result = kata.intersecting_faces(rest[path], face.indices, touch=0.0)
    pairs = {"face": result["crossing"].tolist()}
    if "mouth.lining" in rest:
        points = rest["mouth.lining"]
        indices = character.part("mouth.lining").indices
        pairs["lining"] = kata.intersecting_faces(points, indices, touch=0.0)["crossing"].tolist()
        result = kata.intersecting_faces(rest[path], face.indices, points, indices, touch=0.0)
        pairs["face_lining"] = result["crossing"].tolist()
    return pairs


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--material")
    args = parser.parse_args()
    design = Design(**json.loads(args.design.read_text())) if args.design else Design()
    source = kata.load(args.source)[0]
    result = build(source, design, material=args.material)
    result.save(args.output)
    report = {"design": asdict(design), "warnings": design.warnings(), "seal": seal(result)}
    report["crossings"] = {"before": crossings(source), "after": crossings(result)}
    for name, c in (("before", source), ("after", result)):
        report[name] = measure(c.part("head.face"))
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    _main()
