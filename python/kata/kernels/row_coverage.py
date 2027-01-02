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
    mesh: Mesh, origins: NDArray[Any], directions: NDArray[Any], owners: NDArray[Any], limit: float
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    hits = native.ray_hits(*mesh, origins, directions, all_hits=True)
    keep = hits["distance"] <= limit
    rays = hits["ray"][keep]
    pieces = owners[hits["triangle_row"][keep]]
    outer = np.full(len(origins), -1)
    last = np.r_[rays[:-1] != rays[1:], True][: len(rays)]
    outer[rays[last]] = pieces[last]
    return outer, rays, pieces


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
    originals, tri = reference
    paired = read["inner_to_outer"]
    source = np.empty(len(tri), dtype=np.intp)
    for i, indices in enumerate(connected_rows(len(originals), tri.tolist()).values()):
        source[indices] = paired.get(str(i), i)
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


def _distance(mesh: Mesh, samples: NDArray[Any]) -> float:
    p, t = mesh
    hit = native.closest_points({"positions": p, "indices": t}, samples, np.arange(len(t)))
    return float(hit["distance"].max())


def deviations(
    reference: Mesh, fit: Mesh, source: NDArray[Any], made: NDArray[Any], read: Mapping[str, Any]
) -> dict[str, Any]:
    """Two-sided vertex-to-triangle maxima, grouped by the source component including its reverse wall."""
    unknown = dict(read["unresolved"])
    records = {}
    for i in np.unique(made):
        key = str(i)
        ref = _piece(reference, source == i)
        output = _piece(fit, made == i)
        width = read["peak_width_m"][key]
        missing = _distance(output, ref[0])
        excess = _distance(ref, output[0])
        error = max(missing, excess)
        ratio = error / width
        records[key] = {
            "width_m": width,
            "missing_m": missing,
            "excess_m": excess,
            "maximum_m": error,
            "width_ratio": ratio,
        }
        if ratio > read["max_deviation"]:
            unknown[key] = f"Maximum deviation {error * 1000:.2f} mm ({ratio:.1%} of width), inspect piece {key}"
    return {"deviation": records, "unresolved": unknown}
