"""Position adjacent paths between two transverse lines, with one edge per shared interval."""

from __future__ import annotations

import itertools
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, strands
from kata.kernels.mesh.mirror import swap_side_name
from kata.kernels.mesh.topology import derive_part_ids
from kata.kernels.normals import smoothstep
from kata.kernels.stroke.line import knots, profile, read_at, spline, turned, unit

if TYPE_CHECKING:
    from collections.abc import Mapping

    from kata.kernels.stroke.line import Array

# Rear grooves span 0.4 to 2.5 mm on 200 mm heads. At a typical 25 mm span a gentle crest rises about 1 mm.
_RELIEF = strands.ROW["height_per_width"]
# Interpolate through the measured low and high ends of that range across a run.
_ACCENTS = np.array(strands.ROW["relief"])
_MIN_INTERVALS = 16
_DEFAULT_RELEASE = strands.CONFIG["taper"]["full_share"]
_MAX_SLOPE = 0.3
_TURN = 0.25
# Two strips back to back have no way round.
_OPEN_ONLY = 2


def order(rows: Mapping[str, Any]) -> dict[str, int]:
    graph: dict[str, set[str]] = {name: set() for name in rows}
    for name, row in rows.items():
        graph.update({f"{name}/{i}": set() for i in range(row["count"])})
    for name, row in rows.items():
        over = row.get("over", ())
        if isinstance(over, str):
            indices = list(range(row["count"]))
            if over == "previous":
                indices.reverse()
            over = itertools.pairwise(indices)
        for above, below in over:
            a, b = [f"{name}/{k}" if isinstance(k, int) else k for k in (above, below)]
            if a not in graph or b not in graph:
                message = f"{name}.over needs row names or strip indices from 0 to {row['count'] - 1}, got {a} over {b}"
                raise ValueError(message)
            graph[a].add(b)
    levels: dict[str, int] = {}
    try:
        for key in TopologicalSorter(graph).static_order():
            levels[key] = max((1 + levels[under] for under in graph[key]), default=0)
    except CycleError as error:
        message = f"over forms a cycle {' -> '.join(error.args[1])}. Remove one ordering"
        raise ValueError(message) from None
    return levels


def _sample(values: Any, count: int) -> Array:
    data = np.atleast_1d(np.asarray(values, dtype=float))
    if not data.size:
        message = "Give a value or a nonempty profile"
        raise ValueError(message)
    return profile(data, np.linspace(0, 1, count))


def _across(line: Array, at: Array) -> Array:
    if len(line) == 1:
        return np.repeat(line, len(at), axis=0)
    return spline(line, knots(line), at)


def _on(mesh: Mapping[str, Any], xyz: Array) -> tuple[Array, Array]:
    points, faces = mesh["positions"], mesh["indices"]
    hit = native.closest_points(mesh, xyz.reshape(-1, 3), np.arange(len(faces)))
    indices = faces[hit["triangle"]]

    def lift(values: Array) -> Array:
        return np.asarray(np.einsum("ij,ijk->ik", hit["barycentric"], values[indices]), dtype=float).reshape(xyz.shape)

    return lift(points), unit(lift(native.vertex_normals(points, faces).astype(float)))


def reflect(row: Mapping[str, Any], _name: str) -> dict[str, Any]:
    flip = np.array([-1.0, 1.0, 1.0])
    result = dict(row, start=row["start"] * flip, end=row["end"] * flip)
    if "through" in row:
        result["through"] = [line * flip for line in row["through"]]
    if "over" in row and not isinstance(row["over"], str):
        result["over"] = [[swap_side_name(k) if isinstance(k, str) else k for k in pair] for pair in row["over"]]
    if amount := row.get("asymmetry"):
        weights = _sample(row.get("widths", 1.0), row["count"])
        result["widths"] = weights * (1 + amount * np.cos(np.pi * (np.arange(len(weights)) + 0.5) / len(weights)))
    return result


def _trace(  # noqa: PLR0913
    mesh: dict[str, Any],
    spec: dict[str, Any],
    obstacles: list[dict[str, Any]] | None,
    *,
    start: Array,
    end: Array,
    u: Array,
    row: Mapping[str, Any],
) -> tuple[Array, Array, dict[str, Any]]:
    """Follow the initial surface flow, then constrain the path to its assigned landing."""
    release = row.get("detach_u", spec["detach_u"] or 1.0)
    ends, directions = _on(mesh, np.stack([start, end], axis=1))
    target = ends[:, 1]
    off = np.linalg.norm(end - target, axis=1)
    step = spec["step_m"]
    distance = np.linalg.norm(target - start, axis=1)
    report: dict[str, Any] = {}
    guided = spec["field"] is not None or spec["field_constraints"] is not None
    t = np.minimum(u, release)
    progress = t[None, :, None]
    chord = start[:, None] * (1 - progress) + target[:, None] * progress
    if guided:
        span = max(float(distance.max()), step)
        settings = dict(spec, roots=start, length_m=span, detach_u=None, lift_profile=[0.0])
        trace, report = native.surface_trace_guides(mesh, settings, obstacles=obstacles)
        walk = trace["positions"].reshape(len(start), -1, 3)
        predicted = np.array(
            [read_at(line, np.linspace(0, span, len(line)), t * d) for line, d in zip(walk, distance, strict=True)]
        )
        weight = smoothstep(0, 1, progress)
        seed = predicted * (1 - weight) + chord * weight
    else:
        # Estimate curvature from endpoint normals. Projecting an inside chord directly can land on the opposite wall.
        bow = unit(directions[:, :1] + directions[:, 1:])
        bend = ((target - start) * (directions[:, 1] - directions[:, 0])).sum(1)
        seed = chord + bow * bend[:, None, None] * progress * (1 - progress) / 2
    on, normal = _on(mesh, seed)
    lift = row.get("lift_profile", spec["lift_profile"])
    h = profile(np.asarray(lift) if len(lift) else None, t)
    if "lift_profile" not in row and not np.any(h):
        spacing = np.median(np.linalg.norm(np.diff(on, axis=0), axis=2), axis=0)
        h = spacing * _TURN * smoothstep(0, _TURN, t)
    paths = on + normal * h[None, :, None]
    if release == 1:
        report["beyond"] = off
    if release < 1:
        free = np.clip((u - release) / (1 - release), 0, 1)
        paths += (end[:, None] - paths[:, -1:]) * free[None, :, None]
    else:
        paths += (end[:, None] - paths[:, -1:]) * smoothstep(0, 1, progress)
    return paths, normal, report


def _paths(
    mesh: dict[str, Any],
    spec: dict[str, Any],
    row: Mapping[str, Any],
    obstacles: list[dict[str, Any]] | None,
    cuts: Array,
) -> tuple[Array, Array, Array, dict[str, Any]]:
    controls = np.array([_across(line, cuts) for line in [row["start"], *row.get("through", []), row["end"]]])
    lengths = np.linalg.norm(np.diff(controls, axis=0), axis=2)
    if any(
        np.linalg.norm(left - right[::-1], axis=1).sum() < np.linalg.norm(left - right, axis=1).sum()
        and np.dot(left[-1] - left[0], right[-1] - right[0]) < 0
        and not np.allclose(left[0], left[-1])
        and not np.allclose(right[0], right[-1])
        for left, right in itertools.pairwise(controls)
    ):
        message = "Opposite line directions. Reverse the end or through line so both run in the same direction"
        raise ValueError(message)
    distances = lengths.mean(axis=1)
    if np.any(distances == 0):
        message = "Two consecutive transverse lines coincide. Remove one"
        raise ValueError(message)
    count = max(_MIN_INTERVALS, int(np.ceil(lengths.sum(axis=0).max() / spec["step_m"])))
    u = np.linspace(0, 1, count + 1)
    if row.get("through"):
        at = np.r_[0.0, np.cumsum(distances)] / distances.sum()
        u = np.concatenate(
            [
                np.linspace(a, b, max(1, int(np.ceil((b - a) * count))), endpoint=False)
                for a, b in itertools.pairwise(at)
            ]
            + [np.ones(1)]
        )
        paths = np.stack([spline(line, at, u) for line in controls.transpose(1, 0, 2)])
        normal = _on(mesh, paths)[1]
        report: dict[str, Any] = {}
    else:
        paths, normal, report = _trace(mesh, spec, obstacles, start=controls[0], end=controls[-1], u=u, row=row)
    for obs in obstacles or ():
        low, direction = _on(obs, paths)
        gap = np.sum((paths - low) * direction, axis=2)
        paths += (
            direction * np.maximum(spec["clearance_m"] - gap, 0)[:, :, None] * smoothstep(0, _TURN, u)[None, :, None]
        )
    return paths, normal, u, report


def layout(
    mesh: dict[str, Any], spec: dict[str, Any], rows: Mapping[str, Any], obstacles: list[dict[str, Any]] | None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    levels = order(rows)
    tree = _Tree()
    for name, row in rows.items():
        try:
            widths = _sample(row.get("widths", 1.0), row["count"])
            cuts = np.r_[0, np.cumsum(widths)] / widths.sum()
            lines, out, u, report = _paths(mesh, spec, row, obstacles, cuts)
            beyond = report.get("beyond", np.zeros(row["count"] + 1))
            for index, miss in enumerate(np.maximum(beyond[:-1], beyond[1:])):
                if miss > spec["clearance_m"]:
                    tree.warnings.append(
                        f"{name}/{index}: end is {miss * 1000:.2f} mm off the support. "
                        "Give detach_u for a free run or through for the path"
                    )
            for issue in ("stuck", "through"):
                for k in report.get(issue, ()):
                    tree.warnings.append(
                        f"{name}/edge/{k}: surface trace reported {issue}. Check clearance or give through lines"
                    )
            _row(tree, name, row, lines=lines, out=out, cuts=cuts, u=u, levels=levels, gap=spec["clearance_m"])
        except ValueError as error:
            message = f"{name}: {error}"
            raise ValueError(message) from None
    point, edge, report = tree.finish()
    pos = point["position"]
    closest, normal = _on(mesh, pos)
    depths = np.sum((closest - pos) * normal, axis=1)
    for key in tree.misses:
        strip = [np.asarray(tree.regions[f"{key}/{side}"]) for side in "ABT"]
        depth = float(np.max(depths[edge["point"][np.concatenate(strip)]]))
        if depth > spec["clearance_m"]:
            report["warnings"].append(
                f"{key}: {depth * 1000:.2f} mm inside support. Raise lift_profile, give through lines or detach_u"
            )
    return point, edge, report


def _tangents(middle: Array) -> Array:
    segment = unit(np.diff(middle, axis=0))
    return unit(np.vstack([segment[0], segment[:-1] + segment[1:], segment[-1]]))


def _facing(left: Array, right: Array, guide: Array) -> Array:
    normal = unit(np.cross(_tangents((left + right) / 2), right - left))
    return -normal if np.sum(normal * guide) < 0 else normal


def _tip(left: Array, right: Array, mid: Array, u: Array, begin: float) -> Array:
    """A cut line can run along the strand at a staggered tip. Carry the last full section around the bend."""
    at = max(0, int(np.searchsorted(u, begin, side="right")) - 1)
    scale = 1 - smoothstep(u[at], 1, u)
    tangent = _tangents(mid)
    chord = (right[at] - left[at]) / 2
    for k in range(at + 1, len(mid)):
        chord = turned(chord, tangent[k - 1], tangent[k])
        left[k], right[k] = mid[k] - scale[k] * chord, mid[k] + scale[k] * chord
    return scale


def _banks(row: Mapping[str, Any], name: str, i: int, levels: dict[str, int]) -> tuple[float, float]:
    """Local differences of order tilt the rims. Repeating the tilt never raises the entire row."""
    order = row.get("over")
    if isinstance(order, str):
        return (0.0, 1.0) if order == "next" else (1.0, 0.0)
    here = levels[f"{name}/{i}"]
    return (float(here > levels.get(f"{name}/{i - 1}", here)), float(here > levels.get(f"{name}/{i + 1}", here)))


def _row(  # noqa: PLR0913
    tree: _Tree,
    name: str,
    row: Mapping[str, Any],
    *,
    lines: Array,
    out: Array,
    cuts: Array,
    u: Array,
    levels: dict[str, int],
    gap: float,
) -> None:
    n = row["count"]
    overlap = row.get("width_overlap", 1.0)
    default = 0.0 if overlap != 1 or row.get("over") else _DEFAULT_RELEASE
    stop = _sample(row.get("split_u", default), max(1, n - 1))
    # Round a closed hem the last strip shares its edge with the first.
    closed = n > _OPEN_ONLY and np.allclose(lines[0], lines[-1])
    split = np.r_[stop[0], stop, stop[0] if closed else stop[-1]]
    span = np.linalg.norm(np.diff(lines, axis=0), axis=2)
    centre = (cuts[1:] + cuts[:-1]) / 2
    taper = row.get("taper_from", _DEFAULT_RELEASE)
    nominal = (profile(_ACCENTS, centre) if row.get("accents", True) else np.ones(n)) * _RELIEF
    raised = smoothstep(0, _TURN, u)[:, None] * (1 - smoothstep(1 - _TURN, 1, u)[:, None])
    for i, tip in enumerate(_across(row["end"], centre)):
        key = f"{name}/{i}"
        a, b = lines[i : i + 2].copy()
        direction = unit(out[i] + out[i + 1])
        centreline = (a + b) / 2
        facing = _facing(a, b, direction)
        uncut = []
        for j, path in enumerate((a, b), start=i):
            release = split[j]
            path[:] += out[j] * levels[name] * gap * raised
            if release == 0 or (release == 1 and default == 0):
                path[:] += (path - centreline) * (overlap - 1)
                path[:] += facing * _banks(row, name, i, levels)[j - i] * gap * raised
            uncut.append(path.copy())
            if release == 1:
                continue
            f = smoothstep(max(release, taper), 1, u)[:, None]
            path[:] += (centreline - path + tip - centreline[-1]) * f
            path[-1] = tip
        mid = (a + b) / 2
        begin = max(taper, *split[i : i + 2])
        h = span[i] * nominal[i] if "crest_m" not in row else profile(np.atleast_1d(row["crest_m"]), u)
        uncut_crest = (uncut[0] + uncut[1]) / 2 + _facing(uncut[0], uncut[1], direction) * np.minimum(
            h, _MAX_SLOPE * np.linalg.norm(uncut[0] - uncut[1], axis=1)
        )[:, None]
        if begin < 1 and np.all(split[i : i + 2] == 0):
            h *= _tip(a, b, mid, u, begin)
        width = np.linalg.norm(b - a, axis=1)
        t = mid + _facing(a, b, direction) * np.minimum(h, _MAX_SLOPE * width)[:, None]
        for side, j, path in (("A", i, a), ("B", i + 1, b)):
            count = int(np.searchsorted(u, split[j], side="right")) if closed or 0 < j < n else 0
            if default == 0 and split[j] == 1:
                count = 0
            tree.add(f"{key}/{side}", path, f"{name}/edge/{j % n if closed else j}", count, uncut=uncut[j - i])
        tree.add(f"{key}/T", t, uncut=uncut_crest)
        tree.misses[key] = float(np.linalg.norm(mid[-1] - tip))


class _Tree:
    def __init__(self) -> None:
        self.positions: list[Array] = []
        self.offsets: list[Array] = []
        self.ids: list[Any] = []
        self.edges: list[tuple[int, int]] = []
        self.regions: dict[str, list[int]] = {}
        self.misses: dict[str, float] = {}
        self.warnings: list[str] = []
        self.size = 0

    def add(self, name: str, line: Array, seam: str = "", count: int = 0, *, uncut: Array | None = None) -> None:
        shared = self.regions.get(seam, [])
        skip = len(shared) + 1 if shared else 0
        self.positions.append(line[skip:])
        self.offsets.append((uncut - line)[skip:] if uncut is not None else np.zeros_like(line[skip:]))
        self.ids.append(derive_part_ids(0, name, np.arange(skip, len(line), dtype=np.uint64)))
        first = self.size
        self.size += len(line) - skip
        begin = len(self.edges)
        if shared and skip < len(line):
            self.edges.append((self.edges[shared[-1]][1], first))
        self.edges.extend((i, i + 1) for i in range(first, self.size - 1))
        self.regions[name] = [*shared, *range(begin, len(self.edges))]
        if count > 1 and not shared:
            self.regions[seam] = self.regions[name][: count - 1]

    def finish(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        point = {"position": np.vstack(self.positions).astype(np.float32), "id": np.concatenate(self.ids)}
        point["curve_uncut_offset"] = np.vstack(self.offsets).astype(np.float32)
        edge: dict[str, Any] = {"point": np.asarray(self.edges, dtype=np.uint32)}
        for name, indices in self.regions.items():
            mask = np.zeros(len(self.edges), dtype=bool)
            mask[indices] = True
            edge[f"region/{name}"] = mask
        return point, edge, {"curves": len(self.misses), "end_error_m": self.misses, "warnings": self.warnings}
