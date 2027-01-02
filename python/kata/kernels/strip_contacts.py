"""Recover shared borders and seat overlapping rims on the adjoining strip."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.kernels import native, strands, strip_rays
from kata.kernels.normals import smoothstep
from kata.kernels.stroke.line import SMOOTH, Array, nearest_segment, read_at, share_along, unit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.strip_rays import Mesh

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
    if length < _MIN_SPAN * spans.max():
        along = np.linalg.norm(rims - points[-1], axis=2).argmin(0)
        end = int(min(along)) + 1
        if end < _MIN_EDGES or abs(np.diff(along)[0]) > 1:
            return None
        pair, rims = pair[:end], rims[:end]

    # Fit a smooth border to arc-length samples, including both ends.
    along = share_along(points)
    dense = read_at(points, along, np.linspace(0, 1, 4 * (len(pair) - 1) + 1))
    line = dense[::4].copy()
    line[1:-1] = np.mean([dense[i : i + 4 * (len(line) - 2) : 4] for i in range(2, 7)], axis=0)
    line[[0, -1]] = (2 * line[[0, -1]] + dense[[1, -2]]) / 3
    error = np.linalg.norm(line[:, None] - rims, axis=2)
    span = np.linalg.norm(pair - rims, axis=2) * 2
    good = (error < span).mean(axis=0)
    # A shared prefix cannot begin a whole strip width away from either root.
    if max(error[0]) >= max(span[0]) or min(good) < _MIN_AGREEMENT:
        return None
    return line


def _folded(a: Array, b: Array) -> bool:
    step = np.diff((a + b) / 2, axis=0)[:-1]
    normal = np.cross(step, b[:-2] - a[:-2])
    following = np.cross(step, b[1:-1] - a[1:-1])
    return bool(np.any((normal * following).sum(1) <= 0))


def _sections(row: Rows) -> tuple[Array, Array]:
    centres = np.stack([row["start"], *row["through"], row["end"]])
    half = np.stack([np.asarray(p["width_m"])[:, None] * p["across"] for p in row["profiles"]], axis=1) / 2
    return centres, half


def _join(name: str, row: dict[str, Any], source: list[int], borders: Borders, xyz: Array) -> dict[str, Any]:
    lines, half = _sections(row)
    a, b = lines - half, lines + half
    joined = {}
    for j in range(1, len(source)):
        key = tuple(sorted(source[j - 1 : j + 1]))
        rims = np.stack([b[:, j - 1], a[:, j]], axis=1)
        edge = _joint(xyz, borders.get(key, []), lines[:, j - 1 : j + 1], rims)
        if edge is None:
            continue
        left, right = a[:, j - 1], b[:, j]
        count = min(len(lines) - 1, len(edge))
        if any(
            np.any(((edge[1:count] - outer[1:count]) * side[1:count]).sum(1) <= 0)
            for outer, side in ((left, half[:, j - 1]), (right, -half[:, j]))
        ):
            continue
        rims[:count] = edge[:count, None]
        if _folded(left, rims[:, 0]) or _folded(rims[:, 1], right):
            continue
        b[:, j - 1], a[:, j] = rims[:, 0], rims[:, 1]
        stop = (count - 1) / (len(lines) - 1)
        row["split_u"][j - 1] = stop
        joined[f"{name}/edge/{j}"] = {"paths": [f"{name}/{j - 1}/B", f"{name}/{j}/A"], "split_u": stop}
    if joined:
        middle = (a + b) / 2
        row["start"] = middle[0].tolist()
        row["through"] = middle[1:-1].tolist()
        row["over"] = [(a, b) for a, b in row["over"] if not row["split_u"][min(a, b)]]
        for j, p in enumerate(row["profiles"]):
            if not any(row["split_u"][max(j - 1, 0) : j + 1]):
                continue
            delta = b[:, j] - a[:, j]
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
        centers, half = _sections(row)
        at = np.linspace(0, 1, len(centers))
        for i, stop in enumerate(row["split_u"]):
            if not stop:
                continue
            edge = np.where((at <= stop)[:, None], centers[:, i] + half[:, i], centers[:, i + 1] - half[:, i + 1])
            if _folded(edge, centers[:, i + 1] + half[:, i + 1]):
                for j in (i, i + 1):
                    if crossed.pop(f"{name}/{j}", None):
                        centers[:, j] = original[:, j]
        row.update(start=centers[0].tolist(), through=centers[1:-1].tolist())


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
    starts = probes + (above[:, None] * normals)[:, None]
    own = np.repeat([s[3] for s in samples], len(offsets))
    depths, _ = strip_rays.depth(
        mesh, starts.reshape(-1, 3), np.repeat(-normals, len(offsets), axis=0), owners=source, only=own
    )
    depth = above[:, None] - depths.reshape(probes.shape[:2])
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


def _foot(points: Array, start: Array, end: Array) -> Array:
    k, fraction = nearest_segment(start, end, points)
    return np.asarray(start[k] + fraction[:, None] * (end[k] - start[k]))


class Rim(NamedTuple):
    key: str
    sign: int
    point: Array
    across: Array
    width: Array
    free: NDArray[np.bool_]


def _rims(rows: Rows, pieces: Pieces) -> dict[int, list[Rim]]:
    rims = defaultdict(list)
    for name, row in rows.items():
        centres, half = _sections(row)
        cuts = [0.0, *row["split_u"], 0.0]
        u = np.linspace(0, 1, len(centres))
        for i, src in enumerate(pieces[name]):
            along = unit(np.gradient(centres[:, i], axis=0))
            span = half[:, i]
            width = np.linalg.norm(2 * span, axis=1)
            side = unit(span - along * (along * span).sum(1)[:, None])
            for j, sign in enumerate((-1, 1)):
                edge = centres[:, i] + sign * span
                free = (u > cuts[i + j]) & (u < 1)
                rims[src].append(Rim(f"{name}/{i}", sign, edge, sign * side, width, free))
    return rims


def _tuck_offsets(low: Rim, high: Rim, border: Array, origin: Array, tuck: float) -> tuple[NDArray[Any], Array, Array]:
    # Register each station to the nearest part of the actual contact. Ignore
    # along-strand separation and move only the lower edge of a visible gap.
    p = low.point
    contact = _foot(p, border[:, 0], border[:, 1])
    peer = high.point
    target = _foot(p, peer[:-1], peer[1:])
    j = np.linalg.norm(target[:, None] - peer, axis=2).argmin(1)
    near = np.linalg.norm(contact - p, axis=1) < low.width / 2
    near &= np.linalg.norm(contact - target, axis=1) < high.width[j] / 2
    # A contact can start halfway between two stations. Include the nearest
    # station if the source edge actually runs alongside both rims there.
    ends = border.reshape(-1, 3)
    k, u = nearest_segment(p[:-1], p[1:], ends)
    at = k + np.rint(u).astype(int)
    foot = p[k] + (p[k + 1] - p[k]) * u[:, None]
    radius = np.minimum(low.width[at], high.width[j[at]]) / 2
    reached = np.linalg.norm(foot - ends, axis=1) < radius
    reached &= np.linalg.norm((target - p)[at], axis=1) < radius
    near[at[reached]] = True
    facing = (high.across[j] * low.across).sum(1) < 0
    axis = low.across
    out = unit(np.cross(np.gradient(p, axis=0), axis))
    out[((p - origin) * out).sum(1) < 0] *= -1
    across = ((target - p) * axis).sum(1)
    depth = ((target - p) * out).sum(1)
    # Only a border passing between these rims can establish that the gap is accidental.
    toward = ((contact - p) * axis).sum(1)
    use = low.free & near & facing & (across > -tuck) & (toward >= -tuck) & (toward <= across + tuck)
    use &= (j > 0) & (j < len(peer) - 1)
    offset = axis * (across + tuck)[:, None] - out * np.clip(tuck - depth, 0, tuck)[:, None]
    return np.flatnonzero(use), offset[use], depth[use]


def _underlaps(rows: Rows, pieces: Pieces, borders: Borders, xyz: Array, origin: Array, tuck: float) -> Rows:  # noqa: PLR0913,PLR0917
    rims = _rims(rows, pieces)
    moves: dict[tuple[str, int, int], tuple[str, Array]] = {}
    for (a, b), edges in borders.items():
        border = xyz[np.asarray(edges)].astype(float)
        for x, y in product(rims[a], rims[b]):
            options = []
            for low, high in ((x, y), (y, x)):
                indices, offsets, depth = _tuck_offsets(low, high, border, origin, tuck)
                if len(indices):
                    options.append((float(np.median(depth)), low, high, indices, offsets))
            if not options:
                continue
            _, low, high, indices, offsets = max(options, key=lambda q: q[0])
            for k, delta in zip(indices, offsets, strict=True):
                key = low.key, low.sign, int(k)
                if key not in moves or np.linalg.norm(delta) < np.linalg.norm(moves[key][1]):
                    moves[key] = high.key, delta
    return _apply_tucks(rows, moves, origin)


def _apply_tucks(rows: Rows, moves: dict[tuple[str, int, int], tuple[str, Array]], origin: Array) -> Rows:
    tucked: Rows = {}
    for (key, sign, k), (other, offset) in moves.items():
        name, index = key.rsplit("/", 1)
        row = rows[name]
        i = int(index)
        p = row["profiles"][i]
        if any(row["split_u"][max(0, i - 1) : i + 1]):
            line = np.stack([row["start"], *row["through"], row["end"]])[:, i]
            half = np.asarray(p["width_m"])[:, None] * p["across"] / 2
            left, right = line - half, line + half
            (right if sign == 1 else left)[k] += offset
            if _folded(left, right):
                continue
        chord = p["width_m"][k] * np.array(p["across"][k])
        new = chord + sign * offset
        # Express the existing crest over the new chord, keeping the visible surface in place.
        mid = np.array(row["through"][k - 1][i])
        tangent = np.array((row["through"][k] if k < len(row["through"]) else row["end"])[i]) - np.array(
            (row["through"][k - 2] if k > 1 else row["start"])[i]
        )
        normal = unit(np.cross(tangent, chord))
        if normal @ (mid - origin) < 0:
            normal *= -1
        target = p["bias"][k] * chord + p["crest_m"][k] * normal - offset / 2
        p["bias"][k] = float(np.clip(target @ new / (new @ new), -0.4, 0.4))
        p["crest_m"][k] = float(np.linalg.norm(np.cross(target, unit(new))))
        row["through"][k - 1][i] = (mid + offset / 2).tolist()
        p["width_m"][k] = float(np.linalg.norm(new))
        p["across"][k] = unit(new).tolist()
        rim = key + ("/B" if sign == 1 else "/A")
        tucked.setdefault(rim, {}).setdefault(other, []).append(k)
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
    tucked = _underlaps(rows, pieces, borders, xyz, origin, tuck) if rows and tuck else {}
    return {"joined": joined, "tucked": tucked, "crossed": crossed}


def _outward(points: Array) -> Array:
    a, b, crest = points
    middle = (a + b) / 2
    out = unit(np.cross(np.gradient(middle, axis=0), b - a))
    return -out if ((crest - middle) * out).sum() < 0 else out


def rim_gap(points: Array, side: int, mesh: Mesh) -> Array:
    """Measure the whole run before deciding whether it can move."""
    out = _outward(points)
    reach = np.linalg.norm(np.ptp(np.vstack([mesh[0], points[side]]), axis=0))
    valid = out.any(axis=1)
    distance = np.full(len(out), np.inf)
    distance[valid], _ = strip_rays.depth(mesh, (points[side] + reach * out)[valid], -out[valid])
    return distance - reach


class Contact(NamedTuple):
    owner: Array
    gap: Array


def neighbours(strips: dict[str, Array], meshes: dict[str, Mesh]) -> dict[str, Contact]:
    """Look in from outside each rim. A rim inside the first wall crosses it, one behind it is hidden."""
    vertices, triangles, origins, normals, names = [], [], [], [], []
    offset = 0
    for name, points in strips.items():
        xyz, faces = meshes[name]
        vertices.append(xyz)
        triangles.append(faces + offset)
        offset += len(xyz)
        origins.extend(points[:2])
        normals.extend([_outward(points)] * 2)
        names.extend([name + "/A", name + "/B"])
    p, out = np.vstack(origins), np.vstack(normals)
    valid = np.flatnonzero(out.any(axis=1))
    xyz = np.vstack(vertices)
    reach = np.linalg.norm(np.ptp(xyz, axis=0))
    hits = native.ray_hits(xyz, np.vstack(triangles), p[valid] + reach * out[valid], -out[valid], all_hits=True)
    ray = valid[hits["ray"]]
    source = np.repeat(np.arange(len(strips)), [len(f) for f in triangles])
    owner = source[hits["triangle_row"]]
    lengths = [len(x) for x in origins]
    own = np.repeat(np.arange(len(names)) // 2, lengths)
    keep = owner != own[ray]
    ray, owner, gap = ray[keep], owner[keep], hits["distance"][keep] - reach
    first = np.flatnonzero(np.diff(ray, prepend=-1))
    # The first hit after the entrance into a closed loft tells which side of the rim its back lies on.
    next_hit = np.minimum(first + 1, len(ray) - 1)
    exposed = (gap[first] >= 0) | ((ray[next_hit] == ray[first]) & (gap[next_hit] >= 0))
    at = first[exposed]
    under = np.full(len(p), "", dtype=object)
    under[ray[at]] = np.array(list(strips))[owner[at]]
    distance = np.full(len(p), np.inf)
    distance[ray[at]] = gap[at]
    cuts = np.cumsum(lengths)[:-1]
    return {k: Contact(a, b) for k, a, b in zip(names, np.split(under, cuts), np.split(distance, cuts), strict=True)}


def seat_rim(points: Array, gap: Array, u: Array, clearance: float, tip: float) -> Array:
    shift = np.where(np.isfinite(gap), clearance - gap, 0)
    radius = max(1, round(SMOOTH * (len(u) - 1)))
    weights = np.hanning(2 * radius + 1)
    at = np.linspace(0, 1, len(u))
    uniform = np.interp(at, u, shift)
    pointed = np.array_equal(points[0, -1], points[1, -1])
    # A ray on the very edge of a square cut can miss. Reflect the contact inside the hem.
    padded = np.pad(uniform, radius, mode="edge" if pointed else "reflect")
    shift = np.interp(u, at, np.convolve(padded, weights / weights.sum(), mode="valid"))
    if pointed:
        shift *= smoothstep(0, SMOOTH, u)
    if tip < 1 or pointed:
        shift *= 1 - smoothstep(max(0, tip - strands.ROW["tip_span"]), tip, u)
    return _outward(points) * shift[:, None]
