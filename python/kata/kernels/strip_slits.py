"""Inspect gaps between pairs of strips from outside a finished loft."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.kernels import native, strip_rays
from kata.kernels.camera import view_frame
from kata.kernels.stroke.line import SMOOTH, nearest_share, read_at, share_along, unit

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.strip_rays import Mesh
    from kata.kernels.stroke.line import Array

_VIEWS = ((0, 0), (90, 0), (-90, 0), (180, 0), (0, 90), (140, 55), (-140, 55), (180, -40), (45, 25), (-45, 25))
_FRAMES = {v: view_frame(v) for v in _VIEWS}
_GAP_DEPTH_M = 0.009
_MAX_GAP_M = 0.016
_MIN_SAMPLES = 5
_MIN_VISIBLE_RUN = 6
_MAX_SPILL = 3
_MIN_ALIGNMENT = 0.5
_MIN_VIEWS = 2
_MIN_HIDDEN = 0.8
_MAX_INSETS = 4
_MIN_STATIONS = 7
_CHUNK_M = 3 * _MAX_GAP_M
type Pair = tuple[str, str]
type View = tuple[int, int]


class Sample(NamedTuple):
    position: Array
    width: float
    opening: Array
    view: View
    bare: bool
    empty: bool


def _spans(mask: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Find runs inside a row or column with a solid pixel at both ends."""
    left = []
    right = []
    ids = np.arange(mask.size).reshape(mask.shape)
    for bad, indices in ((mask, ids), (mask.T, ids.T)):
        inside = bad.copy()
        inside[:, [0, -1]] = False
        i, j = np.nonzero(inside[:, 1:] & ~inside[:, :-1])
        x, y = np.nonzero(inside[:, :-1] & ~inside[:, 1:])
        left.append(indices[i, j])
        right.append(indices[x, y + 1])
    return np.concatenate(left), np.concatenate(right)


def _view(base: Mesh, angle: View, pitch: float, reach: float) -> tuple[Array, Array, tuple[int, ...], float]:
    frame = _FRAMES[angle]
    support = frame.to_local(base[0])
    lo, hi = support.min(0) - reach, support.max(0) + reach
    x, y = np.mgrid[lo[0] : hi[0] : pitch, lo[1] : hi[1] : pitch]
    start = frame.to_world(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, hi[2])]))
    return start, frame.out, x.shape, float(hi[2] - lo[2])


class Scan(NamedTuple):
    base: Mesh
    reference: Mesh
    result: Mesh
    owner: NDArray[Any]
    names: list[str]
    inserts: NDArray[Any]
    rails: dict[str, Array]
    seams: dict[str, tuple[str, int]]


class ViewHits(NamedTuple):
    origin: Array
    eye: Array
    shape: tuple[int, ...]
    skin: Array
    ref: Array
    depth: Array
    face: NDArray[Any]
    covered: NDArray[Any]


def _screen(scan: Scan, angle: View, pitch: float, reach: float) -> ViewHits:
    start, eye, shape, limit = _view(scan.base, angle, pitch, reach)
    skin, _ = strip_rays.depth(scan.base, start, -eye)
    old, _ = strip_rays.depth(scan.reference, start, -eye)
    depth, face = strip_rays.depth(scan.result, start, -eye)
    return ViewHits(start, eye, shape, skin, old, depth, face, (old < skin) & (old < limit))


def _count_inner(scan: Scan, hits: ViewHits, counts: NDArray[Any]) -> None:
    visible = (hits.depth < hits.skin) & scan.inserts[scan.owner[hits.face]]
    if not visible.any():
        return
    outer = scan.result[1][~scan.inserts[scan.owner]]
    previous, _ = strip_rays.depth((scan.result[0], outer), hits.origin[visible], -hits.eye)
    old = hits.ref[visible]
    covered = hits.covered[visible]
    useful = covered & (previous > old + _GAP_DEPTH_M)
    unwanted = (~covered) | (hits.depth[visible] < old - _GAP_DEPTH_M)
    visible_before = previous < old + _GAP_DEPTH_M / 3
    # Score a visible hole on the final loft. A patch far in front of the skin can look
    # like a separate strand laid across the surface even if its edge never intersects.
    support = hits.skin[visible]
    seen_skin = (previous >= support) & (support - hits.depth[visible] < 2 * _MAX_GAP_M)
    through = np.isinf(previous) & np.isinf(support)
    hole = covered & (through | seen_skin)
    np.add.at(counts, scan.owner[hits.face[visible]], np.column_stack([useful, unwanted, visible_before, hole]))


def _samples(scan: Scan, angle: View, hits: ViewHits, pitch: float, records: dict[Pair, list[Sample]]) -> None:
    start, eye, shape, skin, old, depth, face, hair = hits
    # A ray through an empty head counts too. A deliberate opening in the original never starts a run.
    missing = hair & ((depth >= skin) | (depth > old + _GAP_DEPTH_M))
    left, right = _spans(missing.reshape(shape))
    wide = np.linalg.norm(start[left] - start[right], axis=1)
    with np.errstate(invalid="ignore"):
        match = hair & (depth < skin) & (np.abs(depth - old) < _GAP_DEPTH_M)
        good = match[left] & match[right] & (wide <= _MAX_GAP_M) & (scan.owner[face[left]] != scan.owner[face[right]])
        good &= np.abs(depth[left] - depth[right]) <= _MAX_GAP_M
    i, j = left[good], right[good]
    projected = (start[j] - start[i]) * (1 - pitch / wide[good])[:, None]
    stride = np.where(j - i >= shape[1], shape[1], 1)
    mid = i + (j - i) // (2 * stride) * stride
    a, b = start[i] - depth[i, None] * eye, start[j] - depth[j, None] * eye
    for k, m in enumerate(mid):
        p, q = a[k], b[k]
        one, two = scan.names[scan.owner[face[i[k]]]], scan.names[scan.owner[face[j[k]]]]
        if one > two:
            one, two = two, one
        records[one, two].append(
            Sample(
                (p + q) / 2,
                float(np.linalg.norm(p - q)),
                projected[k],
                angle,
                bool(depth[m] >= skin[m]),
                bool(np.isinf(min(depth[m], skin[m]))),
            )
        )


def _path(rows: Mapping[str, Any], key: str) -> Array:
    row, index = key.rsplit("/", 1)
    data = rows[row]
    return np.asarray([data["start"], *data["through"], data["end"]])[:, int(index)]


def _extent(seq: list[Sample], guides: list[Array], pitch: float) -> tuple[list[list[float]], float]:
    """Measure the clear span across the local flow, excluding the two occupied boundary pixels."""
    p = np.stack([s.position for s in seq])
    spans = np.stack([s.opening for s in seq])
    if not guides:
        return [], float(np.linalg.norm(spans, axis=1).max())
    intervals = []
    for line in guides:
        u = nearest_share(line, p)
        half = pitch / (2 * np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        intervals.append([max(0.0, float(u.min() - half)), min(1.0, float(u.max() + half))])
    flow = _flow(p.mean(0), guides)
    eye = np.stack([_FRAMES[s.view].out for s in seq])
    across = unit(np.cross(eye, flow))
    width = np.abs((spans * across).sum(1))
    return intervals, float(width.max())


def _suggest(
    pair: Pair, points: Array, rails: dict[str, Array], seams: dict[str, tuple[str, int]], width: float
) -> dict[str, Any]:
    """Move the closest facing rim over the measured interval. Keep both ends fixed."""
    candidates = []
    for name in pair:
        for side, rim in zip("AB", rails[name][:2], strict=True):
            line = rim
            key = f"{name}/{side}"
            at = share_along(line)
            u = nearest_share(line, points, at)
            delta = points - read_at(line, at, u)
            exposed = 0
            if key in seams:
                common, count = seams[key]
                if u.mean() <= at[count - 1]:
                    key = common
                    line = line[:count]
                    at = share_along(line)
                    u = nearest_share(line, points, at)
                    delta = points - read_at(line, at, u)
                else:
                    exposed = at[count - 1]
            if np.any((at > exposed) & (at < 1)):
                candidates.append((float(np.linalg.norm(delta, axis=1).mean()), key, at, u, delta, exposed))
    if not candidates:
        return {}
    _, key, at, u, delta, first = min(candidates, key=lambda v: v[0])
    # A short opening may fall entirely between two knots. Include a movable station.
    movable = at[(at > first) & (at < 1)]
    mark = movable[np.argmin(abs(movable - u.mean()))]
    lo, hi = min(mark, max(first, u.min())), max(mark, min(1.0, u.max()))
    lo = lo if lo > first else mark
    hi = hi if hi < 1 else mark
    shift = unit(delta.mean(0)) * width
    marks = [(max(first, lo - SMOOTH), 0.0), (lo, 1.0), (hi, 1.0), (min(1.0, hi + SMOOTH), 0.0)]
    profile = {float(t): [float(t), *(shift * factor).tolist()] for t, factor in marks if first < t < 1}
    return {key: {"move_m": [[0.0, 0.0, 0.0, 0.0], *profile.values(), [1.0, 0.0, 0.0, 0.0]]}}


def _flow(center: Array, guides: list[Array]) -> Array:
    directions = []
    for line in guides:
        j = int(np.argmin(np.linalg.norm(line - center, axis=1)))
        directions.append(unit(line[min(len(line) - 1, j + 1)] - line[max(0, j - 1)]))
    if directions[0] @ directions[1] > 0:
        return unit(directions[0] + directions[1])
    return directions[0]


def _inner(samples: list[Sample], origin: Array, guides: list[Array], tuck: float) -> dict[str, Any]:
    p = np.stack([s.position for s in samples])
    wide = np.array([s.width for s in samples])
    center = p.mean(0)
    normal = unit(center - origin)
    tangent = _flow(center, guides)
    axis = np.linalg.svd(p - center, full_matrices=False)[2][0]
    if tangent @ axis < 0:
        axis = -axis
    if np.ptp(p @ axis) < 2 * tuck or abs(tangent @ axis) < _MIN_ALIGNMENT:
        axis = tangent
    axis = unit(axis - normal * (normal @ axis))
    t = (p - center) @ axis
    radius = max(tuck, np.median(wide) / 2)
    stations = np.linspace(t.min() - radius * 2, t.max() + radius * 2, max(_MIN_STATIONS, int(np.ptp(t) / radius) + 5))
    dist = stations[:, None] - t
    weights = np.exp(-0.5 * (dist / radius) ** 2)
    weights /= weights.sum(1, keepdims=True)
    centres = weights @ (p - t[:, None] * axis) + stations[:, None] * axis
    out = unit(centres - origin)
    across = unit(np.cross(out, np.gradient(centres, axis=0)))
    spread = np.abs(((p[None] - centres[:, None]) * across[:, None]).sum(2))
    width = (weights * (wide + 2 * spread)).sum(1) + 2 * tuck
    width = np.minimum(width, _MAX_GAP_M)
    width[0:2] *= [0.01, 0.65]
    width[-2:] *= [0.65, 0]
    height = width * 0.09
    depth = np.full(len(width), tuck)
    depth[[0, -1]] += tuck
    centres -= out * (depth + height)[:, None]
    return {
        "start": centres[:1].tolist(),
        "through": centres[1:-1, None, :].tolist(),
        "end": centres[-1:].tolist(),
        "profiles": [
            {
                "width_m": width.tolist(),
                "crest_m": height.tolist(),
                "across": across.tolist(),
                "bias": [0.0] * len(width),
            }
        ],
        "count": 1,
        "over": [],
        "split_u": [],
    }


def _groups(samples: list[Sample], pitch: float) -> list[list[Sample]]:
    """One pair can have several separate gaps. Never draw a line across the space between them."""
    if len(samples) < _MIN_SAMPLES:
        return [samples]
    p = np.stack([s.position for s in samples])
    axis = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
    t = p @ axis
    order = np.argsort(t)
    split = np.diff(t[order])
    if split.max() > 4 * pitch:
        cut = int(split.argmax() + 1)
    elif np.ptp(t) > _CHUNK_M:
        cut = len(samples) // 2
    else:
        return [samples]
    return [group for half in (order[:cut], order[cut:]) for group in _groups([samples[j] for j in half], pitch)]


def lower_hidden(
    scan: Scan, sources: NDArray[Any], mapped: NDArray[Any], rows: Mapping[str, Any], tuck: float
) -> dict[str, Any]:
    """Find short understrips that were covered at the source but rise through the new loft."""
    if not rows or not tuck or np.any(scan.inserts):
        return {}
    mesh = scan.result
    origin = (scan.base[0].min(0) + scan.base[0].max(0)) / 2
    small = [
        i for i, key in enumerate(scan.names) if np.linalg.norm(np.ptp(_path(rows, key), axis=0)) <= 2 * _MAX_GAP_M
    ]
    if not small:
        return {}
    indices = np.isin(scan.owner, small)
    ids = np.unique(mesh[1][indices])
    points = mesh[0][ids].astype(float)
    labels = np.zeros(len(mesh[0]), int)
    labels[mesh[1]] = scan.owner[:, None]
    labels = labels[ids]
    outward = unit(points - origin)
    reach = _MAX_GAP_M

    starts = points + reach * outward
    ref = strip_rays.depth(scan.reference, starts, -outward, owners=sources, exclude=mapped[labels])[0] - reach
    made = strip_rays.depth(mesh, starts, -outward, owners=scan.owner, exclude=labels)[0] - reach
    result = {}
    for k in small:
        mask = labels == k
        if np.mean(ref[mask] < 0) < _MIN_HIDDEN or np.median(ref[mask]) > -tuck / 2:
            continue
        exposed = mask & (ref < 0) & (made >= 0) & (made < tuck)
        if exposed.any():
            delta = np.min([tuck * 1.5, np.max(made[exposed]) + tuck / 2])
            result[scan.names[k]] = (-delta * unit(outward[mask].mean(0))).tolist()
    return result


def _clearance(scan: Scan, tuck: float) -> tuple[dict[str, list[float]], list[str]]:
    """Try deeper positions for complete inner locks. Check every face, including the ends."""
    if not np.any(scan.inserts):
        return {}, []
    vertices, tri = scan.result
    added = scan.inserts[scan.owner]
    outer = tri[~added]
    working = vertices.copy()
    center = (scan.base[0].min(0) + scan.base[0].max(0)) / 2
    shifts: dict[str, list[float]] = {}
    failed = []
    clearance = tuck / 8
    for depth in range(_MAX_INSETS + 1):
        contacts = native.intersecting_faces(working, tri[added], vertices, outer, touch=clearance)
        blocked = np.unique(np.concatenate([v[:, 0] for v in contacts.values()]))
        rejected = np.unique(scan.owner[added][blocked])
        if not len(rejected):
            break
        if depth == _MAX_INSETS:
            failed = [scan.names[j] for j in rejected]
            break
        for j in rejected:
            ids = np.unique(tri[scan.owner == j])
            delta = unit(center - vertices[ids].mean(0)) * tuck * (depth + 1)
            working[ids] = vertices[ids] + delta
            shifts[scan.names[j]] = delta.tolist()
    return shifts, failed


def inspect(scan: Scan, rows: Mapping[str, Any], pitch: float, reach: float, tuck: float) -> dict[str, Any]:
    raw: dict[Pair, list[Sample]] = defaultdict(list)
    counts = np.zeros((len(scan.names), 4), dtype=int)
    vote = np.zeros(len(scan.names))
    extremes = np.zeros((len(scan.names), 2))
    for angle in _VIEWS:
        screen = _screen(scan, angle, pitch, reach)
        if np.any(scan.inserts):
            seen = np.zeros_like(counts)
            _count_inner(scan, screen, seen)
            counts += seen
            extremes = np.maximum(extremes, seen[:, 2:])
            vote += (seen[:, 0] - seen[:, 1] - seen[:, 2]) / np.maximum(seen.sum(1), 1)
        _samples(scan, angle, screen, pitch, raw)
    shifts, blocked = _clearance(scan, tuck)
    # A few rays summed over many views do not make a visible opening in any one view.
    accepted = [
        scan.names[k]
        for k, (good, bad, other) in enumerate(counts[:, :3])
        if extremes[k, 1] >= _MIN_VISIBLE_RUN
        and good > bad + other
        and vote[k] > 0
        and extremes[k, 0] < _MAX_SPILL
        and scan.names[k] not in blocked
    ]
    origin = (scan.base[0].min(0) + scan.base[0].max(0)) / 2
    drawn: dict[str, Any] = {}
    gaps = []
    for pair, hits in sorted(raw.items(), key=lambda item: -len(item[1])):
        for seq in _groups(hits, pitch):
            pos = np.stack([s.position for s in seq])
            visible = Counter(s.view for s in seq)
            guides = [_path(rows, k) for k in pair] if rows else []
            paths = [scan.rails[k][:2].mean(0) for k in pair] if scan.rails else guides
            at, width = _extent(seq, paths, pitch)
            bare = Counter(s.view for s in seq if s.bare)
            info: dict[str, Any] = {
                "pair": list(pair),
                "u": dict(zip(pair, at, strict=True)) if at else {},
                "width_m": width,
                "samples": len(seq),
                "peak_bare": max(bare.values(), default=0),
                "seen_from": [list(v) for v, _ in visible.most_common()],
                "point": pos.mean(0).tolist(),
                "bare": sum(s.bare for s in seq),
                "empty": sum(s.empty for s in seq),
            }
            if scan.rails:
                info["edits"] = _suggest(pair, pos, scan.rails, scan.seams, width)
            gaps.append(info)
            if len(seq) < _MIN_SAMPLES or not rows or not tuck or np.any(scan.inserts):
                continue
            if any(np.linalg.norm(g[-1] - pos.mean(0)) < 2 * tuck for g in guides):
                continue
            if len(visible) < _MIN_VIEWS and len(seq) < 2 * _MIN_SAMPLES:
                continue
            key = f"inner{len(drawn)}"
            drawn[key] = _inner(seq, origin, guides, tuck)
            info["inner"] = key
    return {
        "openings": sorted(gaps, key=lambda v: (-v["width_m"], -v["peak_bare"], -v["samples"])),
        "inner_rows": drawn,
        "useful_inner": accepted,
        "inset_m": shifts,
        "blocked": blocked,
    }
