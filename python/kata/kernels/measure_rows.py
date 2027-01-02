"""Fit profiles to cross-sections on a collection of strips. Only measurements leave the reader."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, row_coverage, strands, strip_contacts, strip_topology
from kata.kernels.mesh.topology import connected_rows
from kata.kernels.stroke.line import read_at, share_along, unit

if TYPE_CHECKING:
    from kata.kernels.stroke.line import Array

# Sample inside both ends, where a transverse section still has measurable width.
_END = 0.002
_MIN_CUTS = 32
_MIN_SPAN = 1e-7
_PEAK_BAND = 0.12
_PAIR_SHARE = 0.45
_PAIR = 2
_MIN_SLICES = 3
_NEIGHBOUR_WIDTHS = 2
_SIMILAR_DIRECTION = 0.5
_MAX_BIAS = 0.4
_MIN_RISE = 0.02
_PROBES = np.linspace(-0.6, 0.6, 13)
_MAX_RISE = 0.36
# A sheet three or more widths long can still be a strip with a poorly fitted end.
_BROAD_AREA = 1 / 3
_FAN_TIPS = 4


@dataclass
class Strip:
    piece: int
    center: Array
    axis: Array
    width: Array
    height: Array
    bias: Array
    length: float
    branches: int
    child: bool = False
    root: str = ""
    repairs: list[dict[str, Any]] = field(default_factory=list)


def _starts(xyz: Array, tri: np.ndarray[Any, Any], extent: Array) -> np.ndarray[Any, Any]:
    angles = strip_topology.corner_angles(xyz, tri)
    high = extent >= extent.max() - np.ptp(extent) * _PEAK_BAND
    corners = np.flatnonzero(high & (angles < 3 * np.pi / 4))
    if len(corners):
        return corners
    return np.array([extent.argmax()])


def _sections(
    xyz: Array, tri: np.ndarray[Any, Any], count: int, direction: Array | None
) -> tuple[list[list[Array]], int]:
    mesh = {"positions": xyz.astype(np.float32), "indices": tri.astype(np.uint32)}
    field = native.tufted_fiedler(mesh)
    levels = 0.5 - 0.5 * np.cos(np.pi * np.linspace(_END, 1 - _END, max(3 * count, _MIN_CUTS)))
    cuts = native.marching_isolines(mesh, field.tolist(), levels.tolist())
    if direction is not None:
        extent = xyz @ direction
        ends = extent[[field.argmin(), field.argmax()]]
        # On a fork both spectral extremes may be tips. The highest point can be in the
        # middle of the sheet too. Measure distance from the narrow boundary at the start.
        if len(cuts) != len(levels) or extent.max() - ends.max() > _PEAK_BAND * np.ptp(extent):
            seeds = _starts(xyz, tri, extent)
            try:
                heat = native.heat_distance(mesh, xyz[seeds])
            except ValueError:
                heat = np.abs(field - field[seeds].mean())
            field = heat / heat.max()
            levels = np.linspace(_END, 1 - _END, len(levels))
            cuts = native.marching_isolines(mesh, field.tolist(), levels.tolist())
        elif ends[0] < ends[1]:
            cuts.reverse()
    extra = len(cuts) - len(levels)
    if extra == 0:
        return [[np.asarray(c) for c in cuts]], 0
    return _tracks(mesh, field, levels), extra


def _tracks(mesh: dict[str, Any], field: Array, levels: Array) -> list[list[Array]]:
    # The batch result is flat. At forks, follow one continuous run rather than jumping
    # from one branch to the next at the same level.
    tracks: list[list[Array]] = []
    active: list[int] = []
    for level in levels:
        lines = [np.asarray(c) for c in native.marching_isolines(mesh, field.tolist(), [level]) if len(c) > 1]
        costs = [
            (np.linalg.norm(tracks[i][-1].mean(0) - line.mean(0)), i, j) for i in active for j, line in enumerate(lines)
        ]
        used = set()
        joined = []
        for _, i, j in sorted(costs):
            if i not in joined and j not in used:
                tracks[i].append(lines[j])
                joined.append(i)
                used.add(j)
        for j, line in enumerate(lines):
            if j not in used:
                joined.append(len(tracks))
                tracks.append([line])
        active = joined
    return sorted(tracks, key=len, reverse=True)


def _section(cut: Array) -> tuple[Array, Array, float, Array, float]:
    # The projected extremes include open rims and also work for a closed tube.
    line = np.linalg.svd(cut - cut.mean(0), full_matrices=False)[2][0]
    along = cut @ line
    a, b = cut[along.argmin()], cut[along.argmax()]
    width = float(np.linalg.norm(b - a))
    mid = (a + b) / 2
    axis = unit(b - a)
    x = (cut - mid) @ axis
    lift = cut - mid - x[:, None] * axis
    peak = int(np.linalg.norm(lift, axis=1).argmax())
    return mid, axis, width, lift[peak], float(x[peak] / max(width, _MIN_SPAN))


def _strip(piece: int, cuts: list[Array], count: int, origin: Array | None, branches: int) -> Strip:
    if len(cuts) < _MIN_SLICES:
        message = "too few transverse sections"
        raise ValueError(message)
    mid, axes, width, relief, bias = (np.asarray(v, dtype=float) for v in zip(*map(_section, cuts), strict=True))
    if origin is not None and np.linalg.norm(mid[0] - origin) > np.linalg.norm(mid[-1] - origin):
        mid, axes, width, relief, bias = (m[::-1] for m in (mid, axes, width, relief, bias))
    flip = np.r_[1, np.cumprod(np.where((axes[1:] * axes[:-1]).sum(1) < 0, -1, 1))]
    axes = axes * flip[:, None]
    bias = bias * flip
    u = share_along(mid)
    length = float(np.linalg.norm(np.diff(mid, axis=0), axis=1).sum())
    at = np.linspace(0, 1, count)
    # Fit each station by local regression on many slices. The two ends are fitted as well.
    gap = u[None, :] - at[:, None]
    weight = np.exp(-0.5 * (gap * (count - 1) * 2) ** 2)
    one = (weight * gap).sum(1)
    two = (weight * gap**2).sum(1)
    w = weight * (two[:, None] - one[:, None] * gap)
    total = w.sum(1, keepdims=True)
    if np.any(total <= np.finfo(float).eps):
        message = "section spacing too irregular to fit a single strip"
        raise ValueError(message)
    w /= total
    center = w @ mid
    across = unit(w @ axes)
    span = np.maximum(w @ width, _MIN_SPAN)
    # Only the rise normal to the longitudinal section contributes to crest height.
    normal = unit(np.cross(np.gradient(mid, axis=0), axes))
    height = np.maximum(w @ np.abs(np.sum(normal * relief, axis=1)), 0.0)
    return Strip(piece, center, across, span, height, np.clip(w @ bias, -_MAX_BIAS, _MAX_BIAS), length, branches)


def _section_mesh(parts: list[Strip], origin: Array) -> row_coverage.Mesh:
    """Join the measured rims to the crest, keeping disconnected branches separate."""
    points = []
    faces = []
    offset = 0
    for part in parts:
        profile = _record([part], origin)["profiles"][0]
        chord = part.axis * np.asarray(profile["width_m"])[:, None]
        normal = unit(np.cross(np.gradient(part.center, axis=0), part.axis))
        normal[(normal * (part.center - origin)).sum(1) < 0] *= -1
        crest = part.center + chord * part.bias[:, None] + normal * np.asarray(profile["crest_m"])[:, None]
        points.append(np.stack([part.center - chord / 2, crest, part.center + chord / 2], axis=1).reshape(-1, 3))
        index = offset + 3 * np.arange(len(part.center) - 1)
        faces.append((index[:, None, None] + np.array([[0, 1, 3], [3, 1, 4], [1, 2, 4], [4, 2, 5]])).reshape(-1, 3))
        offset += len(part.center) * 3
    return np.vstack(points).astype(np.float32), np.vstack(faces).astype(np.uint32)


def _fit_runs(  # noqa: PLR0913
    i: int,
    cuts: list[list[Array]],
    unknown: dict[str, str],
    *,
    samples: int,
    count: int,
    origin: Array | None,
    extra: int,
    minimum: float,
    persistence: float,
) -> list[Strip]:
    candidates = []
    for j, track in enumerate(cuts):
        if j and len(track) < max(_MIN_SLICES, persistence * len(cuts[0])):
            unknown[f"{i}.{j}"] = f"Short branch with {len(track)} sections. Check persistence_ratio"
            continue
        label = f"{i}.{j}" if j else str(i)
        try:
            strip = _strip(i, track, samples if j == 0 else count, origin, extra)
        except (ValueError, np.linalg.LinAlgError) as error:
            unknown[label] = str(error)
            continue
        if strip.length < minimum:
            unknown[label] = "shorter than min_length_m"
        else:
            strip.child = j > 0 and extra != 0
            candidates.append(strip)
    return candidates


def repair_intervals(parts: list[Strip], faces: Array, vertices: Array, limit: float) -> None:
    # Each interval has four triangles and each station three points in _section_mesh.
    errors = faces.reshape(-1, 4).max(1)
    nodes = vertices.reshape(-1, 3).max(1)
    offset = 0
    for i, part in enumerate(parts):
        count = len(part.center) - 1
        stations = nodes[offset + i : offset + i + count + 1]
        worst = np.maximum(errors[offset : offset + count], np.maximum(stations[:-1], stations[1:]))
        chord = part.axis * part.width[:, None]
        along = np.diff(part.center, axis=0)
        # A rim doubling back on the centre line pinches the surface even when it stays near the source.
        folds = abs((along * np.diff(chord, axis=0)).sum(1)) / 2 > (along * along).sum(1)
        for j in np.flatnonzero((worst > limit) | folds):
            part.repairs.append({"interval": int(j), "maximum_m": float(worst[j]), "fold": bool(folds[j])})
        offset += count


def _reject(info: dict[str, Any], check: dict[str, float], runs: int, absolute: float) -> str:
    if info["method"] == "topology" or check["p90_m"] <= check["limit_m"] or check["maximum_m"] <= absolute:
        return ""
    if check["area_over_span_squared"] >= _BROAD_AREA:
        return "broad surface without continuous strip paths"
    if info["tips"] >= _FAN_TIPS and runs == 1:
        return "multiple tips collapsed into one path"
    return ""


def measure(  # noqa: PLR0913
    xyz: Array,
    tri: np.ndarray[Any, Any],
    origin: Array,
    *,
    count: int,
    minimum: float,
    faces: int,
    direction: Array | None = None,
    persistence: float = 0.15,
    spacing: float | None = None,
    max_deviation: float,
    max_deviation_m: float,
) -> tuple[list[Strip], strip_contacts.Borders, dict[str, Any]]:
    parts, paired, boundaries = _outer_parts(xyz, tri, origin)
    strips = []
    unknown = {}
    topology = {}
    errors = {}
    for i, part in parts.items():
        if len(part) < faces:
            unknown[str(i)] = "too few faces"
            continue
        ids, indices = np.unique(tri[part], return_inverse=True)
        points = xyz[ids].astype(float)
        samples = (
            count if spacing is None else max(count, 1 + int(np.ceil(np.linalg.norm(np.ptp(points, axis=0)) / spacing)))
        )
        try:
            cuts, info = strip_topology.sections(points, indices.reshape(-1, 3), samples, direction)
            wired = bool(cuts)
            topology[str(i)] = {**info, "method": "topology" if wired else "geometry"}
            extra = 0
            if not wired:
                cuts, extra = _sections(points, indices.reshape(-1, 3), samples, direction)
        except ValueError as error:
            unknown[str(i)] = str(error)
            continue
        candidates = _fit_runs(
            i,
            cuts,
            unknown,
            samples=samples,
            count=count,
            origin=origin if direction is None else None,
            extra=extra,
            minimum=minimum,
            persistence=persistence,
        )
        if not candidates:
            unknown.setdefault(str(i), "No continuous strip sections")
            continue
        source = (points.astype(np.float32), indices.reshape(-1, 3).astype(np.uint32))
        check, face_error, vertex_error = row_coverage.deviation(
            source, _section_mesh(candidates, origin), max_deviation, max_deviation_m
        )
        errors[str(i)] = check
        if why := _reject(topology[str(i)], check, len(candidates), max_deviation_m):
            unknown[str(i)] = (
                f"Piece {i}: {why}. 90th percentile deviation {check['p90_m'] * 1000:.2f} mm "
                f"exceeds {check['limit_m'] * 1000:.2f} mm"
            )
            continue
        repair_intervals(candidates, face_error, vertex_error, check["limit_m"])
        strips.extend(candidates)
    pairs = {str(key): value for key, value in paired.items()}
    owner = row_coverage.source_ids((xyz, tri), pairs)
    _seat(strips, xyz, tri, origin, owner)
    _roots(strips, (xyz, tri, owner), origin, direction, unknown)
    return (
        strips,
        boundaries,
        {
            "deviation": errors,
            "max_deviation": max_deviation,
            "max_deviation_m": max_deviation_m,
            "pieces": len(parts) + len(paired),
            "paired": len(paired),
            "inner_to_outer": pairs,
            "unresolved": unknown,
            "topology": topology,
        },
    )


def _seat(
    strips: list[Strip], xyz: Array, tri: np.ndarray[Any, Any], origin: Array, owner: np.ndarray[Any, Any]
) -> None:
    """Measure the crest and both slopes against the outermost surface at each station."""
    if not strips:
        return
    centers = np.vstack([s.center for s in strips])
    sides = np.vstack([s.axis for s in strips])
    widths = np.concatenate([s.width for s in strips])
    source = np.repeat([s.piece for s in strips], [len(s.width) for s in strips])
    along = unit(np.vstack([np.gradient(s.center, axis=0) for s in strips]))
    sides = unit(sides - (sides * along).sum(1)[:, None] * along)
    out = unit(np.cross(along, sides))
    out *= np.where((out * (centers - origin)).sum(1) < 0, -1.0, 1.0)[:, None]
    across = sides * widths[:, None]
    offsets = _PROBES
    probes = centers[:, None] + across[:, None] * offsets[None, :, None]
    above = widths * 0.6
    starts = probes + out[:, None] * above[:, None, None]
    hits = native.ray_hits(xyz, tri, starts.reshape(-1, 3), np.repeat(-out, len(offsets), axis=0))
    ids = hits["ray"]
    depth = np.full(starts.shape[:2], np.nan)
    who = np.full(starts.shape[:2], -1, dtype=int)
    depth.flat[ids] = above[ids // len(offsets)] - hits["distance"]
    who.flat[ids] = owner[hits["triangle_row"]]
    near = np.abs(depth) < widths[:, None] / 2
    own = (who == source[:, None]) & near
    first = 0
    for part in strips:
        sl = slice(first, first + len(part.center))
        _section_fit(part, out[sl], depth[sl], own[sl], near[sl])
        first += len(part.center)


def _section_fit(part: Strip, normal: Array, y: Array, shown: np.ndarray[Any, Any], near: np.ndarray[Any, Any]) -> None:
    # A measured height over its own chord includes the curvature of the whole support.
    # Fit the visible slopes in place, keeping their peak at the measured outside height.
    width = part.width
    mid = len(_PROBES) // 2
    centre = y[:, mid]
    active = shown[:, mid]
    half = mid // 2
    outer = shown[:, mid - half] & shown[:, mid + half] & active
    rise = centre - (y[:, mid - half] + y[:, mid + half]) / 2
    goal = np.clip(rise, width * _MIN_RISE, width * _MAX_RISE)
    part.height[outer] = np.minimum(part.height[outer], goal[outer])
    shift = np.where(active, centre - part.height, 0.0)
    covered = near[:, mid] & ~active
    shift[covered] = np.minimum(0, centre[covered] - part.height[covered] - width[covered] * 0.08)
    shift = np.clip(shift, -width * 0.2, width * _PEAK_BAND)
    part.center += normal * np.convolve(np.pad(shift, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")[:, None]
    # Include the projected footprint of oblique cuts when the same wall continues past the fitted rim.
    footprint = np.max(np.where(shown, np.abs(_PROBES), 0), axis=1)
    width *= np.maximum(1, footprint * 2)


def _roots(
    parts: list[Strip],
    surface: tuple[Array, np.ndarray[Any, Any], np.ndarray[Any, Any]],
    origin: Array,
    direction: Array | None,
    unknown: dict[str, str],
) -> None:
    if not parts:
        return
    xyz, tri, owner = surface
    roots = np.stack([p.center[0] for p in parts])
    reach = np.array([p.width.max() for p in parts])
    outside = unit(roots - origin)
    probe = roots + outside * np.array([p.height[0] for p in parts])[:, None]
    hits = native.ray_hits(xyz, tri, probe, outside, all_hits=True)
    pieces = np.array([p.piece for p in parts])
    external = owner[hits["triangle_row"]] != pieces[hits["ray"]]
    hidden = set(hits["ray"][external & (hits["distance"] > _MIN_SPAN)])
    distance = np.linalg.norm(roots[:, None] - roots[None, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    clustered = (distance < np.maximum(reach[:, None], reach[None, :])).any(1)
    if direction is not None:
        along = roots @ unit(direction)
        clustered |= along.max() - along < reach
    for k, part in enumerate(parts):
        if part.child and not clustered[k]:
            part.root = _under(parts, part, origin)
        if part.root:
            continue
        if k in hidden:
            part.root = "covered"
        elif clustered[k]:
            part.root = "start cluster"
        else:
            part.root = _under(parts, part, origin)
        if not part.root:
            part.root = "unresolved"
            unknown[f"{part.piece}.root{k}"] = "no upstream cover or start cluster, verify the narrow root"


def _under(parts: list[Strip], part: Strip, origin: Array) -> str:
    """Follow a fork upstream into a neighbour, narrowing the embedded part."""
    best = None
    distance = np.inf
    start = part.center[0]
    forward = unit(part.center[1] - start)
    for other in parts:
        if other is part:
            continue
        delta = other.center - start
        offset = np.linalg.norm(delta, axis=1)
        radius = np.minimum(np.maximum(other.width, part.width[0]), part.width.max())
        eligible = (delta @ forward < 0) & (offset < radius)
        if not eligible.any():
            continue
        index = int(np.argmin(np.where(eligible, offset, np.inf)))
        if offset[index] < distance:
            best = other, index
            distance = offset[index]
    if best is None:
        return ""
    parent, index = best
    base = parent.center[index]
    point = base + unit(base - origin) * parent.height[index] / 2
    # A fork starts under its neighbour, before the first independent section.
    part.center = np.vstack([point, part.center])
    part.axis = np.vstack([part.axis[0], part.axis])
    part.width = np.r_[part.width[0] * _MIN_RISE, part.width]
    part.height = np.r_[part.height[0] * _MIN_RISE, part.height]
    part.bias = np.r_[part.bias[0], part.bias]
    return f"under piece {parent.piece}"


def _outer_parts(
    xyz: Array, tri: np.ndarray[Any, Any], origin: Array
) -> tuple[dict[int, list[int]], dict[int, int], strip_contacts.Borders]:
    """Two walls of one strip often meet only at the UV seam. Compare shared boundary edges, not close points."""
    groups = list(connected_rows(len(xyz), tri.tolist()).values())
    remap = native.position_remap(xyz.astype(np.float32))
    seams: dict[tuple[int, ...], list[int]] = {}
    internal: dict[tuple[int, ...], list[int]] = {}
    lengths = []
    facing = []
    spans = []
    for i, rows in enumerate(groups):
        t = tri[rows]
        spans.append(float(np.linalg.norm(np.ptp(xyz[t].reshape(-1, 3), axis=0))))
        a, b, c = xyz[t].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        facing.append(float(np.sum(area * (a - origin))))
        edges = np.sort(np.stack([t, np.roll(t, 1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = np.sort(remap[unique[counts == 1]], axis=1)
        if not len(boundary):
            for edge in np.sort(remap[unique], axis=1):
                internal.setdefault(tuple(edge), []).append(i)
        lengths.append(len(boundary))
        for edge in boundary:
            seams.setdefault(tuple(edge), []).append(i)
    common: dict[tuple[int, int], int] = {}
    for pieces in seams.values():
        if len(pieces) == _PAIR and pieces[0] != pieces[1]:
            key = pieces[0], pieces[1]
            common[key] = common.get(key, 0) + 1
    paired = {}
    seen: set[int] = set()
    for (i, j), matches in sorted(common.items(), key=lambda x: -x[1]):
        if i in seen or j in seen or matches < _PAIR_SHARE * max(lengths[i], lengths[j]):
            continue
        outer, inner = (i, j) if facing[i] > facing[j] else (j, i)
        if spans[inner] > spans[outer] * (1 + _PEAK_BAND):
            outer, inner = inner, outer
        paired[inner] = outer
        seen.update((i, j))
    parts = {i: group for i, group in enumerate(groups) if i not in paired}
    return parts, paired, _borders(seams | internal, paired)


def _borders(edges: dict[tuple[int, ...], list[int]], paired: dict[int, int]) -> strip_contacts.Borders:
    borders: strip_contacts.Borders = {}
    for edge, indices in edges.items():
        outside = sorted({paired.get(i, i) for i in indices})
        if len(outside) == _PAIR:
            borders.setdefault(tuple(outside), []).append(edge)
    return borders


def _groups(parts: list[Strip]) -> list[list[int]]:
    """Join neighbouring runs that travel side by side, stopping at forks and crossings."""
    q = np.linspace(0, 1, 6)
    centers = np.stack([read_at(p.center, np.linspace(0, 1, len(p.center)), q) for p in parts])
    size = np.array([np.max(p.width) for p in parts])
    path = unit(centers[:, -1] - centers[:, 0])
    dist = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).mean(axis=2)
    # Fine outriders travel with a large neighbour even when their own widths are very small.
    scale = np.maximum(size, np.array([s.length for s in parts]) * _PEAK_BAND)
    cost = 2 * dist / (scale[:, None] + scale[None, :])
    choices = np.argwhere(np.triu((cost < _NEIGHBOUR_WIDTHS) & (path @ path.T > _SIMILAR_DIRECTION), k=1))
    groups = {i: [i] for i in range(len(parts))}
    owner = list(range(len(parts)))
    for i, j in sorted(choices, key=lambda pair: cost[tuple(pair)]):
        first, last = owner[i], owner[j]
        left, right = groups[first], groups[last]
        if first == last or i not in (left[0], left[-1]) or j not in (right[0], right[-1]):
            continue
        if left[-1] != i:
            left.reverse()
        if right[0] != j:
            right.reverse()
        for index in right:
            owner[index] = first
        left.extend(groups.pop(last))
    return list(groups.values())


def _record(group: list[Strip], origin: Array) -> dict[str, Any]:
    count = max(len(s.center) for s in group)
    for part in group:
        if len(part.center) != count:
            at = np.linspace(0, 1, len(part.center))
            u = np.linspace(0, 1, count)
            part.center = read_at(part.center, at, u)
            part.axis = unit(read_at(part.axis, at, u))
            part.width = read_at(part.width, at, u)
            part.height = read_at(part.height, at, u)
            part.bias = read_at(part.bias, at, u)
    centers = np.stack([s.center for s in group], axis=1)
    profiles = []
    order = []
    split = []
    for i, part in enumerate(group):
        axis = part.axis
        bias = part.bias
        if len(group) > 1:
            other = centers[:, min(i + 1, len(group) - 1)] - centers[:, max(0, i - 1)]
            if (axis * other).sum() < 0:
                axis = -axis
                bias = -bias
        width = part.width.copy()
        u = np.linspace(0, 1, len(width))
        floor = strands.ROW["minimum_width_share"] * width.max() * np.clip((1 - u) / strands.ROW["tip_span"], 0, 1)
        width = np.maximum(width, floor)
        if (part.child and part.root != "start cluster") or part.root == "unresolved" or part.root.startswith("under"):
            width[0] = min(width[0], width.max() * _MIN_RISE)
        width[-1] = 0
        profiles.append(
            {
                "width_m": width.tolist(),
                "crest_m": np.clip(part.height, width * _MIN_RISE, width * _MAX_RISE).tolist(),
                "across": axis.tolist(),
                "bias": bias.tolist(),
            }
        )
        if i:
            previous = group[i - 1]
            split.append(0.0)
            outside = (
                np.linalg.norm(part.center - origin, axis=1).mean()
                - np.linalg.norm(previous.center - origin, axis=1).mean()
            )
            order.append([i, i - 1] if outside > 0 else [i - 1, i])
    return {
        "start": centers[0].tolist(),
        "through": centers[1:-1].tolist(),
        "end": centers[-1].tolist(),
        "count": len(group),
        "profiles": profiles,
        "split_u": split,
        "over": order,
    }


def read(  # noqa: PLR0913
    xyz: Array,
    tri: np.ndarray[Any, Any],
    origin: Array,
    *,
    count: int,
    minimum: float,
    faces: int,
    direction: Array | None = None,
    persistence: float = 0.15,
    spacing: float | None = None,
    tuck: float,
    max_deviation: float,
    max_deviation_m: float,
) -> dict[str, Any]:
    parts, boundaries, report = measure(
        xyz,
        tri,
        origin,
        count=count,
        minimum=minimum,
        faces=faces,
        direction=direction,
        persistence=persistence,
        spacing=spacing,
        max_deviation=max_deviation,
        max_deviation_m=max_deviation_m,
    )
    widths: dict[str, float] = {}
    for p in parts:
        widths[str(p.piece)] = max(widths.get(str(p.piece), 0.0), float(p.width.max()))
    rows = {}
    inferred: list[str] = []
    prominent = []
    pieces = {}
    roots = {}
    repairs: dict[str, Any] = {}
    for index, indices in enumerate(_groups(parts) if parts else []):
        name = f"row{index}"
        group = [parts[i] for i in indices]
        for i, part in enumerate(group):
            if part.repairs:
                shift = int(part.root.startswith("under"))
                part.repairs.sort(key=lambda e: -e["maximum_m"])
                for issue in part.repairs:
                    j = issue.pop("interval") + shift
                    issue["u"] = [j / (len(part.center) - 1), (j + 1) / (len(part.center) - 1)]
                repairs[f"{name}/{i}"] = {"source": part.piece, "intervals": part.repairs}
        rows[name] = _record(group, origin)
        pieces[name] = [p.piece for p in group]
        roots.update({f"{name}/{i}": p.root for i, p in enumerate(group)})
        if len(group) == 1:
            prominent.append(name)
        inferred.extend(f"{name}/{i}" for i, p in enumerate(group) if p.branches)
    owner = row_coverage.source_ids((xyz, tri), report["inner_to_outer"])
    contacts = strip_contacts.settle(rows, pieces, boundaries, xyz, tri, owner, origin, tuck)
    repairs = dict(sorted(repairs.items(), key=lambda item: -max(e["maximum_m"] for e in item[1]["intervals"])))
    return {
        "tuck_m": tuck,
        **contacts,
        **report,
        "peak_width_m": widths,
        "rows": rows,
        "roots": roots,
        "repairs": repairs,
        "sources": pieces,
        "prominent": prominent,
        "inferred": inferred,
    }
