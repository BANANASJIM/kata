"""Compare the order of surfaces along the same outward rays before and after a fit."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh.topology import connected_rows
from kata.kernels.stroke.line import unit

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

type Mesh = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]


def _layers(
    mesh: Mesh, origins: NDArray[Any], directions: NDArray[Any], owners: NDArray[Any], limit: float | NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    hits = native.ray_hits(*mesh, origins, directions, all_hits=True)
    maximum = limit[hits["ray"]] if isinstance(limit, np.ndarray) else limit
    keep = hits["distance"] <= maximum
    rays = hits["ray"][keep]
    pieces = owners[hits["triangle_row"][keep]]
    outer = np.full(len(origins), -1)
    last = np.r_[rays[:-1] != rays[1:], True][: len(rays)]
    outer[rays[last]] = pieces[last]
    return outer, rays, pieces


def source_ids(mesh: Mesh, paired: Mapping[str, int]) -> NDArray[Any]:
    points, tri = mesh
    source = np.empty(len(tri), dtype=np.intp)
    for i, indices in enumerate(connected_rows(len(points), tri.tolist()).values()):
        source[indices] = paired.get(str(i), i)
    return source


def compare(  # noqa: PLR0913
    base: Mesh,
    reference: Mesh,
    result: Mesh,
    *,
    owner: NDArray[Any],
    read: Mapping[str, Any],
    loft: Mapping[str, Any],
    limit: float,
) -> dict[str, Any]:
    vertices, faces = base
    source = source_ids(reference, read["inner_to_outer"])
    names = loft["names"]
    labels = [(key.rsplit("/", 1)) for key in names]
    mapped = np.array([read["sources"][name][int(i)] for name, i in labels])
    # Sample the skin between vertices too. Use the outermost layer for each ray, preserving all hits for ordering.
    normals = native.vertex_normals(vertices, faces)
    origins = vertices[faces].mean(1)
    directions = unit(normals[faces].mean(1).astype(float))
    good = np.any(directions != 0, axis=1)
    origins, directions = origins[good], directions[good]
    expected, rays, seen = _layers(reference, origins, directions, source, limit)
    current, _, _ = _layers(result, origins, directions, owner, limit)
    lost = np.flatnonzero((expected >= 0) & (current < 0))
    lower = (current[rays] >= 0) & (expected[rays] != seen) & (mapped[current[rays]] == seen)
    above = np.unique(rays[lower])
    counts = Counter((names[current[i]], int(expected[i])) for i in above)
    return {
        **deviations(reference, result, source, mapped[owner], read),
        "exposed_roots": loft["exposed_roots"],
        "tested": int((expected >= 0).sum()),
        "exposed_skin": [{"source": int(expected[i]), "point": origins[i].tolist()} for i in lost],
        "breakthroughs": [
            {"strip": strip, "over_source": other, "rays": n} for (strip, other), n in counts.most_common()
        ],
    }


def _piece(mesh: Mesh, mask: NDArray[Any]) -> Mesh:
    p, t = mesh
    take, inv = np.unique(t[mask], return_inverse=True)
    return p[take], inv.reshape(-1, 3).astype(np.uint32)


def _closest(mesh: Mesh, samples: NDArray[Any]) -> dict[str, NDArray[Any]]:
    p, t = mesh
    return native.closest_points({"positions": p, "indices": t}, samples, np.arange(len(t)))


def _dimensions(mesh: Mesh) -> tuple[float, float, float]:
    """Use area over half the outline as a width estimate, with the diagonal for closed pieces."""
    p, t = mesh
    a, b, c = p[t].transpose(1, 0, 2)
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    span = float(np.linalg.norm(np.ptp(p, axis=0)))
    edges = np.sort(np.stack([t, np.roll(t, 1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    start, end = p[unique[counts == 1]].transpose(1, 0, 2)
    length = max(span, float(np.linalg.norm(end - start, axis=1).sum() / 2))
    return span, area / length, area / span**2


def deviation(
    ref: Mesh, output: Mesh, relative: float, absolute: float
) -> tuple[dict[str, float], NDArray[Any], NDArray[Any]]:
    """Keep local outliers separate from the error over the body of a strip."""
    missing = _closest(output, ref[0])
    excess = _closest(ref, output[0])["distance"]
    span, width, compactness = _dimensions(ref)
    peak = np.zeros(len(output[1]))
    np.maximum.at(peak, missing["triangle"], missing["distance"])
    dist = missing["distance"]
    record = {
        "missing_m": float(dist.max()),
        "excess_m": float(excess.max()),
        "maximum_m": float(max(dist.max(), excess.max())),
        "p90_m": float(max(np.percentile(dist, 90), np.percentile(excess, 90))),
        "source_span_m": span,
        "source_width_m": width,
        "area_over_span_squared": compactness,
        "limit_m": min(relative * width, absolute),
    }
    return record, peak, excess


def deviations(
    reference: Mesh, fit: Mesh, source: NDArray[Any], made: NDArray[Any], read: Mapping[str, Any]
) -> dict[str, Any]:
    """Two-sided vertex-to-triangle maxima, grouped by the source component including its reverse wall."""
    over_limit = []
    records = {}
    for i in np.unique(made):
        key = str(i)
        ref = _piece(reference, source == i)
        output = _piece(fit, made == i)
        record, _, _ = deviation(ref, output, read["max_deviation"], read["max_deviation_m"])
        width = read["peak_width_m"][key]
        records[key] = {**record, "width_m": width, "width_ratio": record["maximum_m"] / width}
        if record["maximum_m"] > record["limit_m"]:
            over_limit.append(key)
    return {
        "deviation": records,
        "over_limit": over_limit,
        "unresolved": read["unresolved"],
        "repairs": read.get("repairs", {}),
    }


# Probe from inside the rim up to a neighbouring strip one eighth of a width away.
_OFFSETS = np.linspace(0.5, 0.625, 11)
_OFFSETS[0] = 0.45


def _ribbons(centres: NDArray[Any], half: NDArray[Any], segments: NDArray[Any]) -> Mesh:
    points = np.stack([centres - half, centres + half], axis=1)
    faces = 2 * segments[:, None, None] + np.array([[0, 1, 2], [2, 1, 3]])
    return points.reshape(-1, 3).astype(np.float32), faces.reshape(-1, 3).astype(np.uint32)


def _rim_rays(
    mid: NDArray[Any], half: NDArray[Any], segments: NDArray[Any], origin: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    along = mid[segments + 1] - mid[segments]
    across = half[segments] + half[segments + 1]
    centre = (mid[segments] + mid[segments + 1]) / 2
    normal = unit(np.cross(along, across))
    normal[(normal * (centre - origin)).sum(1) < 0] *= -1
    # Cast through the entire local layer stack. The first and last samples must
    # land on different, correctly ordered strips. An intentional opening stays open.
    reach = np.linalg.norm(across, axis=1)
    sign = np.array([-1, 1])[:, None]
    samples = centre[:, None, None, :] + (sign * _OFFSETS)[None, :, :, None] * across[:, None, None, :]
    start = (samples - (normal * reach[:, None])[:, None, None, :]).reshape(-1, 3)
    step = np.repeat(normal, sign.size * len(_OFFSETS), axis=0)
    limit = np.repeat(2 * reach, sign.size * len(_OFFSETS))
    return start, step, limit


def close_gaps(  # noqa: PLR0913
    reference: Mesh,
    source: NDArray[Any],
    rows: Mapping[str, Any],
    pieces: Mapping[str, list[int]],
    *,
    origin: NDArray[Any],
    overlap: float,
) -> dict[str, Any]:
    """Test each free rim against the original layer order before widening its section."""
    result: dict[str, Any] = {"widened": {}, "open_gaps": {}}
    if not rows:
        return result
    paths = []
    profiles = {}
    owners = []
    free = []
    for name, row in rows.items():
        lines = np.asarray([row["start"], *row["through"], row["end"]])
        u = np.linspace(0, 1, len(lines))[:-1]
        split = np.r_[0, row["split_u"], 0]
        for i, p in enumerate(row["profiles"]):
            profiles[f"{name}/{i}"] = p
            paths.append(lines[:, i])
            owners.append(pieces[name][i])
            free.append(u >= max(split[i : i + 2]))
    lengths = np.array(list(map(len, paths)))
    ids = np.repeat(np.arange(len(paths)), lengths)
    segments = np.flatnonzero(ids[1:] == ids[:-1])
    owner = np.asarray(owners)[ids[segments]]
    mid = np.vstack(paths)
    width = np.concatenate([p["width_m"] for p in profiles.values()])
    half = np.vstack([p["across"] for p in profiles.values()]) * width[:, None] / 2
    start, step, limit = _rim_rays(mid, half, segments, origin)
    expected, rays, layers = _layers(reference, start, step, source, limit)

    def outside(scale: NDArray[Any]) -> NDArray[Any]:
        mesh = _ribbons(mid, half * scale[:, None], segments)
        return _layers(mesh, start, step, np.repeat(owner, 2), limit)[0]

    scale = np.ones(len(mid))
    found = outside(scale)
    lower = np.zeros(len(found), bool)
    lower[rays[(layers != expected[rays]) & (layers == found[rays])]] = True
    seen = found.reshape(len(segments), 2, len(_OFFSETS))
    target = expected.reshape(seen.shape)
    bracket = (seen[:, :, 0] == owner[:, None]) & (seen[:, :, -1] >= 0) & (seen[:, :, -1] != owner[:, None])
    bracket &= (seen[:, :, -1] == target[:, :, -1]) & np.concatenate(free)[:, None]
    gap = bracket[:, :, None] & (target == owner[:, None, None]) & ((seen < 0) | lower.reshape(seen.shape))
    if not gap.any():
        return result
    # Cover the far side of the sampled interval, including the space between probes.
    span = np.where(gap, 2 * np.r_[_OFFSETS[1:], _OFFSETS[-1]], 1).max(axis=(1, 2))
    factor = np.minimum(overlap, span)
    for end in (segments, segments + 1):
        np.maximum.at(scale, end, factor)
    after = outside(scale).reshape(seen.shape)
    missed = gap & (after != target) & (after != seen[:, :, -1:])
    return _record_changes(profiles, lengths, width, scale, missed)


def _record_changes(
    profiles: dict[str, Any], lengths: NDArray[Any], width: NDArray[Any], scale: NDArray[Any], missed: NDArray[Any]
) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    remaining: dict[str, list[int]] = {}
    delta = (scale - 1) * width
    start_at = 0
    for i, (key, p) in enumerate(profiles.items()):
        sl = slice(start_at, start_at + lengths[i])
        if delta[sl].any():
            p["width_m"] = (width[sl] + delta[sl]).tolist()
            changes[key] = {"added_m": delta[sl].tolist(), "width_overlap": float(scale[sl].max())}
        opened = np.flatnonzero(missed[start_at - i : start_at - i + lengths[i] - 1].any(axis=(1, 2)))
        if len(opened):
            remaining[key] = opened.tolist()
        start_at += lengths[i]
    return {"widened": changes, "open_gaps": remaining}
