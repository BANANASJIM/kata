"""Compare the order of surfaces along the same outward rays before and after a fit."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, sheet, strip_rays, strip_slits
from kata.kernels.mesh.topology import connected_rows
from kata.kernels.stroke.line import unit

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.strip_rays import Mesh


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
    pitch: float | None = None,
    guides: tuple[NDArray[Any], Mapping[str, NDArray[Any]]] | None = None,
) -> dict[str, Any]:
    vertices, faces = base
    source = source_ids(reference, read["inner_to_outer"])
    names = loft["names"]
    labels = [(key.rsplit("/", 1)) for key in names]
    added = set(read.get("inner", ()))
    mapped = np.array([-1 if name in added else read["sources"][name][int(i)] for name, i in labels])
    views = {}
    if pitch is not None:
        rails = {}
        seams = {}
        if guides is not None:
            pos, edge = guides
            rails = {name: pos[ids].astype(float) for name, ids in sheet.strip_rows(edge).items()}
            if set(rails) != set(names):
                message = "guides must be the named rows used for this loft"
                raise ValueError(message)
            for key, seam in loft["seams"].items():
                for path in seam["paths"]:
                    seams[path] = (key, int(edge[f"region/{key}"].sum()) + 1)
        scan = strip_slits.Scan(base, reference, result, owner, names, mapped < 0, rails, seams)
        views = strip_slits.inspect(scan, read.get("rows", {}), pitch, limit, read.get("tuck_m", 0.0))
        views["lower_hidden"] = strip_slits.lower_hidden(
            scan, source, mapped, read.get("rows", {}), read.get("tuck_m", 0.0)
        )
        exposed = set(loft["exposed_roots"])
        views["useful_inner"] = [name for name in views["useful_inner"] if name not in exposed]
    # Sample the skin between vertices too. Use the outermost layer for each ray, preserving all hits for ordering.
    normals = native.vertex_normals(vertices, faces)
    origins = vertices[faces].mean(1)
    directions = unit(normals[faces].mean(1).astype(float))
    good = np.any(directions != 0, axis=1)
    origins, directions = origins[good], directions[good]
    expected, rays, seen = strip_rays.layers(reference, origins, directions, source, limit)
    current, _, _ = strip_rays.layers(result, origins, directions, owner, limit)
    lost = np.flatnonzero((expected >= 0) & (current < 0))
    lower = (current[rays] >= 0) & (expected[rays] != seen) & (mapped[current[rays]] == seen)
    above = np.unique(rays[lower])
    counts = Counter((names[current[i]], int(expected[i])) for i in above)
    return {
        **views,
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
    for i in np.unique(made[made >= 0]):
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
