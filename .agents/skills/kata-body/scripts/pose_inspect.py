"""Check a reference before a fit, and both layers of our own surface after it."""

import warnings
from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, surface, topology
from pose_branches import moved, vertices, xyz

MISSING, LIMIT, MEASURE = range(3)


def inspect_reference(g: kata.Geometry) -> dict[str, Any]:
    """Pieces, openings and faces that pass through each other. Many models are made that way."""
    hit = mesh.intersecting_faces(g)
    pairs = hit["crossing"]
    ids = np.unique(pairs)
    info = {
        "crossing_pairs": len(pairs),
        "touching_pairs": len(hit["touching"]),
        "overlap_face_ids": ids.tolist(),
        "overlap_pairs": pairs.tolist(),
        "opening_sizes": sorted((len(a) for a in mesh.boundary_loops(g)), reverse=True),
        "components": len(mesh.pieces(g)),
    }
    if len(pairs):
        p = xyz(g)[np.unique(vertices(g)[np.isin(g.face["id"], ids)])]
        info["overlap_bounds_mm"] = [p.min(0).round(3).tolist(), p.max(0).round(3).tolist()]
        message = (
            f"Reference self-intersects in {len(pairs)} face pairs. "
            "Check overlap_face_ids and overlap_bounds_mm before interpreting gaps."
        )
        warnings.warn(message, stacklevel=2)
    return info


def inspect_fit(cage: kata.Geometry, limit: kata.Geometry | None = None) -> dict[str, Any]:
    """Check the cage and its surface at level 2. `clean`, or the face IDs that cross, touch or fold in each."""
    report = topology.cage_topology(cage, level=2) if limit is None else topology.cage_topology(cage, surface=limit)
    out: dict[str, Any] = {}
    for name, layer in (("control", report), ("limit", report["surface"])):
        out[name] = {
            "valid": layer["valid"],
            "crossing": np.asarray(layer["crossing"], np.uint64).tolist(),
            "touching": np.asarray(layer["touching"], np.uint64).tolist(),
            "concave": list(layer["nonconvex_face_ids"]),
        }
    out["clean"] = all(x["valid"] and not (x["crossing"] or x["touching"] or x["concave"]) for x in out.values())
    return out


def measured(g: kata.Geometry) -> tuple[kata.Geometry, dict[str, int]]:
    """The faces of a reference that may be followed from both sides, and how many faces are in each state."""
    state = g.face.get("state")
    if state is None:
        return g, {"measure": len(g.face["id"]), "limit": 0, "missing": 0}
    counts = {
        name: int((state == k).sum()) for name, k in (("measure", MEASURE), ("limit", LIMIT), ("missing", MISSING))
    }
    if not counts["measure"]:
        message = "No measured skin. A clothing envelope alone does not identify a pose."
        raise ValueError(message)
    if counts["measure"] == len(state):
        return g, counts
    return mesh.extract_faces(g, faces=g.face["id"][state == MEASURE])[0], counts


def _influence(
    positions: np.ndarray, layers: dict[str, kata.Geometry], check: dict[str, Any], grow: float, *, mirror: bool
) -> np.ndarray:
    """1 near the bad faces of either layer, fading to 0 over a few of their widths."""
    out = np.zeros(len(positions))
    for key, geo in layers.items():
        defects = [np.asarray(check[key][name], np.uint64).ravel() for name in ("crossing", "touching", "concave")]
        bad = np.isin(geo.face["id"], np.concatenate(defects))
        if not bad.any():
            continue
        polygons = xyz(geo)[vertices(geo)[bad]]
        centers = polygons.mean(1)
        radius = grow * max(8.0, 4.0 * float(np.median(np.linalg.norm(polygons - centers[:, None], axis=2))))
        todo = np.ones(len(centers), bool)
        while todo.any():
            center = centers[np.argmax(todo)]
            todo[np.linalg.norm(centers - center, axis=1) < 0.35 * radius] = False
            d = np.linalg.norm(positions - center, axis=1)
            if mirror:
                d = np.minimum(d, np.linalg.norm(positions - center * [-1, 1, 1], axis=1))
            t = np.clip(2 - d / radius, 0, 1)
            out = np.maximum(out, t * t * (3 - 2 * t))
    return out


def safe_change(
    before: kata.Geometry, fitted: kata.Geometry, *, mirror: bool = False, attempts: int = 6
) -> tuple[kata.Geometry, dict[str, Any]]:
    """`fitted`, taken back towards `before` near bad faces until both layers are clean.

    If that does not help, `before` itself, with `reverted` true in the report.
    """
    result, base, tried = fitted, xyz(before), 0
    for i in range(attempts + 1):
        limit = surface.subd_evaluate(result, level=2)[0]
        check = inspect_fit(result, limit)
        if check["clean"]:
            return result, {"local_steps": tried, "reverted": False}
        if i == attempts:
            break
        positions = xyz(result)
        influence = _influence(positions, {"control": result, "limit": limit}, check, 1 + 0.32 * i, mirror=mirror)
        if not influence.any():
            break
        result = moved(result, positions + (base - positions) * influence[:, None])
        tried += 1
    if inspect_fit(before)["clean"]:
        return before, {"local_steps": tried, "reverted": True}
    message = "Neither the posed cage nor its fit is safe at both levels."
    raise ValueError(message)
