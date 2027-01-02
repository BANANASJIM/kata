"""Recover contact between fitted strips from shared source borders."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.stroke.line import Array, read_at, share_along, unit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.row_coverage import Mesh

_PAIR = 2
type Borders = dict[tuple[int, ...], list[tuple[int, ...]]]
_MIN_EDGES = 4
_MIN_SPAN = 0.6
_MIN_AGREEMENT = 0.65


def _chain(edges: list[tuple[int, ...]], xyz: Array, start: Array) -> Array | None:
    links: dict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        links[i].append(j)
        links[j].append(i)
    ends = [i for i, e in links.items() if len(e) == 1]
    if len(ends) != _PAIR:
        return None
    path = [min(ends, key=lambda i: np.linalg.norm(xyz[i] - start))]
    while len(path) <= len(edges):
        rest = [j for j in links[path[-1]] if j not in path]
        if len(rest) != 1:
            return None
        path.append(rest[0])
    return xyz[path].astype(float)


def _joint(xyz: Array, edges: list[tuple[int, ...]], pair: Array, rims: Array) -> Array | None:
    """Reject shared end caps, reversed runs and edges of another branch."""
    if len(edges) < _MIN_EDGES:
        return None
    points = _chain(edges, xyz, pair[0].mean(0))
    if points is None:
        return None
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    spans = np.linalg.norm(np.diff(pair, axis=0), axis=2).sum(0)
    if length * _MIN_SPAN > spans.min():
        return None
    end = len(pair)
    if length < _MIN_SPAN * spans.max():
        along = np.linalg.norm(rims - points[-1], axis=2).argmin(0)
        end = int(min(along)) + 1
        if end < _MIN_EDGES or abs(np.diff(along)[0]) > 1:
            return None
        pair, rims = pair[:end], rims[:end]

    # Fit a smooth border to arc-length samples, including both ends.
    along = share_along(points)
    dense = read_at(points, along, np.linspace(0, 1, 4 * (len(pair) - 1) + 1))
    # Linear extrapolation at open ends keeps the first station at the parting.
    extended = np.concatenate((2 * dense[:1] - dense[2:0:-1], dense, 2 * dense[-1:] - dense[-2:-4:-1]))
    line = np.stack([extended[k : k + 5].mean(0) for k in range(0, len(dense), 4)])
    line[0] = (line[0] * 2 + dense[1]) / 3
    line[-1] = (line[-1] * 2 + dense[-2]) / 3
    error = np.linalg.norm(line[:, None] - rims, axis=2)
    span = np.linalg.norm(pair - rims, axis=2) * 2
    good = (error < span).mean(axis=0)
    if min(good) < _MIN_AGREEMENT:
        return None
    return line


def _folded(a: Array, b: Array) -> bool:
    step = np.diff((a + b) / 2, axis=0)[:-1]
    normal = np.cross(step, b[:-2] - a[:-2])
    following = np.cross(step, b[1:-1] - a[1:-1])
    return bool(np.any((normal * following).sum(1) <= 0))


def _join(name: str, row: dict[str, Any], source: list[int], borders: Borders, xyz: Array) -> dict[str, Any]:
    lines = np.array([row["start"], *row["through"], row["end"]])
    profiles = row["profiles"]
    half = np.stack([np.asarray(p["width_m"])[:, None] * p["across"] for p in profiles], axis=1) / 2
    sides = [lines - half, lines + half]
    joined = {}
    for j in range(1, len(source)):
        key = tuple(sorted(source[j - 1 : j + 1]))
        rims = np.stack([sides[1][:, j - 1], sides[0][:, j]], axis=1)
        edge = _joint(xyz, borders.get(key, []), lines[:, j - 1 : j + 1], rims)
        if edge is None:
            continue
        left = sides[0][:, j - 1]
        right = sides[1][:, j]
        count = min(len(lines) - 1, len(edge))
        if any(
            np.any(((edge[1:count] - outer[1:count]) * side[1:count]).sum(1) <= 0)
            for outer, side in ((left, half[:, j - 1]), (right, -half[:, j]))
        ):
            continue
        a, b = rims.transpose(1, 0, 2).copy()
        a[:count] = b[:count] = edge[:count]
        if _folded(left, a) or _folded(b, right):
            continue
        sides[1][:, j - 1] = a
        sides[0][:, j] = b
        stop = (count - 1) / (len(lines) - 1)
        row["split_u"][j - 1] = stop
        joined[f"{name}/edge/{j}"] = {"paths": [f"{name}/{j - 1}/B", f"{name}/{j}/A"], "split_u": stop}
    if joined:
        middle = (sides[0] + sides[1]) / 2
        row["start"] = middle[0].tolist()
        row["through"] = middle[1:-1].tolist()
        row["over"] = [(a, b) for a, b in row["over"] if not row["split_u"][min(a, b)]]
        for j, p in enumerate(profiles):
            if not any(row["split_u"][max(j - 1, 0) : j + 1]):
                continue
            delta = (sides[1] - sides[0])[:, j]
            p["width_m"] = np.linalg.norm(delta, axis=1).tolist()
            p["across"][:-1] = unit(delta[:-1]).tolist()
    return joined


type Rows = dict[str, Any]
type Pieces = dict[str, list[int]]
type Label = tuple[str, int, int]
type Meeting = tuple[Array, Array, list[Label]]


def _terminal(row: Rows, i: int, centre: Array) -> tuple[int, Array, Array] | None:
    if not row["through"]:
        return None
    starts = np.stack([row["start"][i], row["end"][i]])
    root = int(np.linalg.norm(starts - centre, axis=1).argmin())
    # The last few sections of a tied strip can run along the parting.
    # Use the direction into the body to tell which bank the strip belongs to.
    at = len(row["through"]) // 2 if root else min(2, len(row["through"]) - 1)
    body = np.array(row["through"][at][i])
    return root, starts[root], body - centre


def _partings(rows: Rows, pieces: Pieces, borders: Borders, xyz: Array) -> list[Meeting]:
    """Find opposed ends at a shared source boundary independently of how strips were grouped."""
    paths: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for name, sources in pieces.items():
        for i, source in enumerate(sources):
            paths[source].append((name, i))
    meetings = []
    valid = []
    for (a, b), edges in borders.items():
        pts = xyz[np.unique(edges)]
        centre = pts.mean(0)
        span = np.linalg.norm(np.ptp(pts, axis=0))
        for (left, i), (right, j) in product(paths[a], paths[b]):
            x, y = rows[left], rows[right]
            first = _terminal(x, i, centre)
            other = _terminal(y, j, centre)
            if first is None or other is None:
                continue
            f, m, d = first
            s, n, e = other
            width = max(*x["profiles"][i]["width_m"], *y["profiles"][j]["width_m"])
            if max(np.linalg.norm(m - centre), np.linalg.norm(n - centre)) > width + span / 2 or span > width * 2:
                continue
            axis = unit(d - e)
            if d @ e >= 0 or f != s or (f and span > max(np.linalg.norm(d), np.linalg.norm(e))):
                continue
            members = [(left, i, f), (right, j, s)]
            if axis[np.argmax(abs(axis))] < 0:
                axis = -axis
                members.reverse()
            meetings.append((centre, axis, members))
            valid.append((width, pts, np.ptp(pts @ axis) <= span * _MIN_AGREEMENT))
    return _extend_partings(meetings, valid)


def _extend_partings(meetings: list[Meeting], evidence: list[tuple[float, Array, bool]]) -> list[Meeting]:
    """Continue the common direction along the seam even if an individual root is skew."""
    if not meetings:
        return []
    centers = np.stack([p[0] for p in meetings])
    axes = np.stack([p[1] for p in meetings])
    widths = np.array([e[0] for e in evidence])
    good = np.array([e[2] for e in evidence])
    result = []
    for (centre, axis, labels), (width, pts, _) in zip(meetings, evidence, strict=True):
        close = np.linalg.norm(centers - centre, axis=1) < width + widths
        agreement = axes @ axis
        take = good & close & (abs(agreement) > _MIN_AGREEMENT)
        if np.count_nonzero(take) < _PAIR:
            continue
        normal = unit((axes[take] * np.sign(agreement[take, None])).sum(0))
        if np.ptp(pts @ normal) < np.linalg.norm(np.ptp(pts, axis=0)) * _MIN_AGREEMENT:
            result.append((centre, normal, labels))
    return result


def _guard_roots(rows: Rows, before: dict[str, Array], crossed: Rows) -> None:
    """A moved shared rim must keep both sections facing forward along the next segment."""
    for name, original in before.items():
        row = rows[name]
        centres = np.stack([row["start"], *row["through"], row["end"]])
        half = np.stack([np.asarray(p["width_m"])[:, None] * p["across"] for p in row["profiles"]], axis=1) / 2
        at = np.linspace(0, 1, len(centres))
        while True:
            moved = False
            for i in range(row["count"]):
                if not any(row["split_u"][max(i - 1, 0) : i + 1]):
                    continue
                left = centres[:, i] - half[:, i]
                right = centres[:, i] + half[:, i]
                if i and row["split_u"][i - 1]:
                    share = at <= row["split_u"][i - 1]
                    left[share] = centres[share, i - 1] + half[share, i - 1]
                if _folded(left, right):
                    for j in range(max(i - 1, 0), i + 1):
                        if crossed.pop(f"{name}/{j}", None):
                            centres[:, j] = original[:, j]
                            moved = True
            if not moved:
                break
        row["start"] = centres[0].tolist()
        row["through"] = centres[1:-1].tolist()


def _cross(rows: Rows, parts: list[Meeting], origin: Array, tuck: float) -> Rows:
    if not parts:
        return {}
    centres = np.stack([p[0] for p in parts])
    order = np.linalg.svd(centres - centres.mean(0), full_matrices=False)[2][0]
    crossed = {}
    before = {
        name: np.stack([rows[name]["start"], *rows[name]["through"], rows[name]["end"]])
        for _, _, labels in parts
        for name, _, _ in labels
    }
    for rank, k in enumerate(np.argsort(centres @ order)):
        mid, axis, pair = parts[k]
        normal = unit(mid - origin)
        along = unit(axis - normal.dot(axis) * normal)
        for side, (name, i, reverse) in enumerate(pair):
            key = f"{name}/{i}"
            if key in crossed:
                continue
            face, index, _ = pair[1 - side]
            row = rows[name]
            # Leave the measured terminal point fixed. In reversed runs tuck the last full cross section.
            line = row["through"][-1] if reverse else row["start"]
            root = np.array(line[i])
            sign = 1 - 2 * side
            advance = tuck + sign * (root - mid) @ along
            if advance <= 0 or advance > max(4 * tuck, max(row["profiles"][i]["width_m"]) / 2 if reverse else 0):
                continue
            low = tuck * (1 + (rank + side) % 2) / 2
            offset = -sign * advance * along - low * normal
            line[i] = (root + offset).tolist()
            if reverse:
                # Fade the motion along the root so it cannot turn back between samples.
                for previous in row["through"][:-1][::-1]:
                    distance = np.linalg.norm(previous[i] - root)
                    if distance >= 2 * advance:
                        break
                    previous[i] = (previous[i] + offset * (1 - distance / (2 * advance)) ** 2).tolist()
            crossed[key] = {"under": f"{face}/{index}", "across_m": tuck, "depth_m": low, "reverse": bool(reverse)}
    _guard_roots(rows, before, crossed)
    return crossed


def _relief(rows: Rows, pieces: Pieces, mesh: Mesh, source: NDArray[Any], origin: Array) -> None:
    """Measure the visible ridge from the new shared chord. Its old height used a different baseline."""
    samples = []
    offsets = np.linspace(-0.35, 0.35, 7)
    for name, row in rows.items():
        lines = np.stack([row["start"], *row["through"], row["end"]])
        for i, p in enumerate(row["profiles"]):
            end = max(row["split_u"][max(0, i - 1) : i + 1], default=0.0)
            if end <= 0:
                continue
            line = lines[:, i]
            width = np.asarray(p["width_m"])
            axis = np.asarray(p["across"])
            out = unit(np.cross(np.gradient(line, axis=0), axis))
            out[((line - origin) * out).sum(1) < 0] *= -1
            stations = np.linspace(0, 1, len(line))
            for j in np.flatnonzero((stations <= end) & (width > 0)):
                probe = line[j] + offsets[:, None] * width[j] * axis[j]
                samples.append((probe, out[j], width[j], pieces[name][i], p, j))
    if not samples:
        return
    probes = np.stack([s[0] for s in samples])
    normals = np.stack([s[1] for s in samples])
    widths = np.array([s[2] for s in samples])
    above = widths / 2
    hits = native.ray_hits(
        *mesh,
        (probes + (above[:, None] * normals)[:, None]).reshape(-1, 3),
        np.repeat(-normals, len(offsets), axis=0),
        all_hits=True,
    )
    rays = hits["ray"]
    owners = np.array([s[3] for s in samples])
    valid = owners[rays // len(offsets)] == source[hits["triangle_row"]]
    depth = np.full(probes.shape[:2], -np.inf)
    np.maximum.at(depth.ravel(), rays[valid], above[rays[valid] // len(offsets)] - hits["distance"][valid])
    touched = {}
    for values, (_, _, width, _, p, j) in zip(depth, samples, strict=True):
        peak = int(values.argmax())
        if width * 0.02 < values[peak] < width * 0.3:
            p["crest_m"][j] = float(values[peak])
            p["bias"][j] = float(offsets[peak])
            touched[id(p)] = p
    # Stabilise the ridge between neighbouring samples without changing the rim locations.
    for profile in touched.values():
        for channel in ("crest_m", "bias"):
            vals = np.asarray(profile[channel])
            profile[channel][1:-1] = np.convolve(vals, [0.25, 0.5, 0.25], mode="valid").tolist()


def _probes(rows: Rows, pieces: Pieces, tuck: float) -> list[tuple[str, int, int, Array, Array, float]]:
    """Probe the source through each close pair of rims, then extend only the lower side."""
    candidates = []
    for name, row in rows.items():
        centres = np.array([row["start"], *row["through"], row["end"]])
        half = np.stack([np.asarray(p["width_m"])[:, None] * p["across"] for p in row["profiles"]], axis=1) / 2
        for j in range(1, len(pieces[name])):
            if row["split_u"][j - 1] or pieces[name][j] == pieces[name][j - 1]:
                continue
            for k in range(1, len(centres) - 1):
                left = centres[k, j - 1] + half[k, j - 1]
                right = centres[k, j] - half[k, j]
                gap = right - left
                if np.linalg.norm(gap) > tuck * 2:
                    continue
                axis = unit(centres[k, j] - centres[k, j - 1])
                if gap @ axis < -tuck or min(half[k, j - 1] @ axis, half[k, j] @ axis) < tuck:
                    continue
                candidates.append((name, j, k, (left + right) / 2, axis, gap @ axis))
    return candidates


def _underlaps(rows: Rows, pieces: Pieces, mesh: Mesh, source: NDArray[Any], origin: Array, tuck: float) -> Rows:  # noqa: PLR0913,PLR0917
    candidates = _probes(rows, pieces, tuck)
    if not candidates:
        return {}
    points = np.stack([c[3] for c in candidates])
    out = unit(points - origin)
    hits = native.ray_hits(*mesh, points + out * tuck * 2, -out, all_hits=True)
    layers = defaultdict(list)
    for ray, face, depth in zip(hits["ray"], hits["triangle_row"], hits["distance"], strict=True):
        if depth < 4 * tuck:
            layers[ray].append(source[face])
    tucked: Rows = {}
    for ray, ids in layers.items():
        name, j, k, _, axis, gap = candidates[ray]
        a, b = pieces[name][j - 1 : j + 1]
        if a not in ids or b not in ids or ids[0] not in (a, b):
            continue
        lower, upper, sign = (j - 1, j, 1) if ids[0] == b else (j, j - 1, -1)
        row = rows[name]
        p = row["profiles"][lower]
        width = p["width_m"][k]
        chord = width * np.array(p["across"][k])
        offset = sign * (tuck + gap) * axis - out[ray] * tuck
        new = chord + sign * offset
        row["through"][k - 1][lower] = (row["through"][k - 1][lower] + offset / 2).tolist()
        p["width_m"][k] = np.linalg.norm(new)
        p["across"][k] = unit(new).tolist()
        key = f"{name}/{lower}/" + ("B" if sign == 1 else "A")
        tucked.setdefault(key, {"under": f"{name}/{upper}", "tuck_m": tuck, "stations": []})["stations"].append(k)
    return tucked


def settle(  # noqa: PLR0913,PLR0917
    rows: Rows,
    pieces: Pieces,
    borders: Borders,
    xyz: Array,
    tri: NDArray[Any],
    source: NDArray[Any],
    origin: Array,
    tuck: float,
) -> Rows:
    joined = {}
    for name, row in rows.items():
        joined.update(_join(name, row, pieces[name], borders, xyz))
    _relief(rows, pieces, (xyz, tri), source, origin)
    crossed = _cross(rows, _partings(rows, pieces, borders, xyz), origin, tuck) if rows and tuck else {}
    tucked = _underlaps(rows, pieces, (xyz, tri), source, origin, tuck) if rows and tuck else {}
    return {"joined": joined, "tucked": tucked, "crossed": crossed}
