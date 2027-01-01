"""A garment as panels of named curves: sew your own rows, bring them near a reference, read them back, rebuild, change.

A recipe is plain JSON. `panels[name]` has the curves that run down a panel (`lines`, in `order`) and its `rules`:

- `reverse`: true if the columns run the other way round the body. `wrap`: the last column meets the first, as in a
  sleeve.
- `sew`: [[own edge, other panel, its edge], ...]. Two edges become one; what is left unsewn is a slit.
- `stitch`: [[name, sharpness, line], ...]. Names a line and sharpens it, as for a pleat.
- `cuts`: [[row, first column, stop column], ...]. Takes faces out from that row down to the hem.

A line is ["r", row] or ["c", column], with a start and a stop if it is only a part; the stop is not included.
`thickness_mm` is the cloth, `trim.roll_mm` a rolled hem, `trim.seam_mm` the height of named lines. Places are in
metres.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

import kata
from kata.algorithms import deform, mesh, skin, surface, topology
from kata.core import packing

Recipe = dict[str, Any]
Rules = Mapping[str, Mapping[str, Any]]
Rows = Mapping[str, np.ndarray]  # (rows, columns, 3), from the top down


def _along(grid: np.ndarray, line: list[Any]) -> np.ndarray:
    axis, i, *span = line
    if axis not in {"r", "c"}:
        message = "Use r for a row or c for a column"
        raise ValueError(message)
    whole = grid[i] if axis == "r" else grid[:, i]
    return whole[slice(*span)] if span else whole


def _edge(name: str, line: list[Any], shape: tuple[int, ...], rule: Mapping[str, Any]) -> dict[str, Any]:
    """A boundary of a panel as `surface_panels` names it: both ends counted, seen from outside."""
    axis, i, *span = line
    if axis not in {"r", "c"} or i not in {0, -1}:
        message = f"{name}: a seam must run along a boundary"
        raise ValueError(message)
    run = range(shape[1] if axis == "r" else shape[0])
    run = run[slice(*span)] if span else run
    first, last = run[0], run[-1]
    if not rule.get("reverse"):
        if axis == "r":
            end = shape[1] if rule.get("wrap") else shape[1] - 1
            first, last = end - first, end - last
        else:
            i = -1 - i
    side = ("top", "bottom") if axis == "r" else ("left", "right")
    return {"panel": name, "edge": side[i], "range": [first, last]}


def panels(rows: Rows, rules: Rules) -> tuple[kata.Geometry, dict[str, np.ndarray]]:
    """Sew rows of points into one quad sheet. Also returns the point IDs of each panel in the order of its rows."""
    inputs: dict[str, Any] = {}
    seams: list[list[dict[str, Any]]] = []
    for key, grid in rows.items():
        rule = rules[key]
        for own, other, edge in rule.get("sew", []):
            seams.append([_edge(key, own, grid.shape, rule), _edge(other, edge, rows[other].shape, rules[other])])
        full = grid
        if rule.get("wrap"):
            full = np.concatenate([grid, grid[:, :1]], axis=1)
            seams.append([{"panel": key, "edge": e} for e in ("left", "right")])
        inputs[key] = {"rows": (full if rule.get("reverse") else full[:, ::-1]).tolist()}
    g, report = surface.surface_panels(inputs, seams=seams, quads=True)
    ids = {}
    for key, chart in report["charts"].items():
        grid = chart["point_ids"] if rules[key].get("reverse") else chart["point_ids"][:, ::-1]
        ids[key] = grid[:, : rows[key].shape[1]]
    return g, ids


def approach(  # noqa: PLR0913
    g: kata.Geometry,
    ref: kata.Geometry,
    *,
    steps: int = 20,
    most_mm: float = 1.5,
    hold: Iterable[int] = (),
    soft: int = 3,
) -> kata.Geometry:
    """Your own sheet, moved a little at a time until its smooth surface lies near the reference.

    Neighbours move together (`soft` rounds of averaging), and no step is longer than `most_mm`, so the sheet keeps its
    own points, edges and folds. `hold`: point IDs that stay, such as an opening or folds so close together that the
    nearest surface is the wrong one.
    """
    quads = np.asarray(g.corner["point"]).reshape(-1, 4)
    a, b = quads.ravel(), np.roll(quads, 1, 1).ravel()
    i, j = np.r_[a, b], np.r_[b, a]
    count = np.bincount(i, minlength=len(g.point["id"]))[:, None]
    free = ~np.isin(g.point["id"], np.asarray(list(hold), np.uint64))[:, None]
    p = np.asarray(g.point["position"], float)
    for _ in range(steps):
        smooth, _ = surface.subd_evaluate(g.replace(point={"position": p.astype("f")}), level=1)
        own = smooth.point["position"][packing.id_rows(smooth.point["id"], g.point["id"])]
        move = (skin.closest_points(ref, own)["point"] - own) * free
        for _ in range(soft):
            near = np.stack([np.bincount(i, x[j], minlength=len(p)) for x in move.T], 1) / count
            move = (move + near) / 2 * free
        length = np.linalg.norm(move, axis=1, keepdims=True)
        p += move * np.minimum(1, most_mm / 1000 / np.maximum(length, 1e-12))
    return g.replace(point={"position": p.astype("f")})


def encode(
    g: kata.Geometry, ids: Rows, rules: Rules, *, names: Mapping[int, str] | None = None, tolerance_m: float = 0.000115
) -> dict[str, Any]:
    """Read every column of a sewn sheet back as a curve: the `panels` of a recipe. `names` calls columns by a name."""
    points, result = {}, {}
    for key, grid in ids.items():
        order = [(names or {}).get(i, f"warp{i:02}") for i in range(grid.shape[1])]
        rows = packing.id_rows(g.point["id"], grid)
        for name, column in zip(order, rows.T, strict=True):
            points[f"{key}.{name}"] = g.point["position"][column]
        result[key] = {"order": order, "rules": dict(rules[key])}
    fits = surface.curve_fit(points, tolerance_m=tolerance_m)
    for key, panel in result.items():
        lines = {}
        for name in panel["order"]:
            fit = fits[f"{key}.{name}"]
            if fit["warnings"]:
                message = f"{key}.{name}: {fit['warnings']}"
                raise ValueError(message)
            lines[name] = {"curve": fit["curve"], "t": fit["t"]}
        panel["lines"] = lines
    return result


def _rows_of(parts: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The points of every panel, from its curves. A sewn edge follows the panel it is sewn to."""
    lines = {f"{key}.{name}": line for key, part in parts.items() for name, line in part["lines"].items()}
    samples = surface.curve_sample(lines)
    rows = {}
    for key, part in parts.items():
        columns = [[p["point"] for p in samples[f"{key}.{name}"]["samples"]] for name in part["order"]]
        rows[key] = np.stack(columns, axis=1)
    for key, part in parts.items():
        for own, other, edge in part["rules"].get("sew", []):
            _along(rows[key], own)[:] = _along(rows[other], edge)
    return rows


def cage(recipe: Recipe) -> kata.Geometry:
    """The control sheet of a recipe, cut and with its named lines."""
    rules = {key: part["rules"] for key, part in recipe["panels"].items()}
    g, ids = panels(_rows_of(recipe["panels"]), rules)
    drops: list[int] = []
    sharpness = {}
    for key, rule in rules.items():
        if rule.get("cuts"):
            faces = g.face["id"][g.face["region/" + key]].reshape(len(ids[key]) - 1, -1)
            faces = faces if rule.get("reverse") else faces[:, ::-1]
            for row, first, stop in rule["cuts"]:
                drops.extend(faces[row:, first:stop].ravel().tolist())
    if drops:
        g, _ = mesh.extract_faces(g, faces={"exclude": drops})
    for key, rule in rules.items():
        for name, strength, line in rule.get("stitch", []):
            label = f"{key}.{name}"
            g, _ = mesh.tag_region(g, label, line=_along(ids[key], line).tolist())
            sharpness[label] = strength
    return topology.crease(g, sharpness=sharpness)[0] if sharpness else g


def finish(g: kata.Geometry, recipe: Recipe) -> tuple[kata.Geometry, dict[str, Any]]:
    """Make the sheet smooth and give it thickness. Read the warnings and region names in the report."""
    fine, _ = surface.subd_evaluate(g, level=1)
    trim = recipe.get("trim", {})
    seams = {}
    for name, height in trim.get("seam_mm", {}).items():
        matched = [line.removeprefix("region/") for line in fine.edge if line.endswith("." + name)]
        if not matched:
            message = f"No named seam for {name}"
            raise ValueError(message)
        seams.update(dict.fromkeys(matched, height * 0.001))
    shell, report = surface.surface_shell(
        fine, thickness_m=recipe["thickness_mm"] * 0.001, roll_m=trim.get("roll_mm", 0) * 0.001, seams_m=seams
    )
    return shell, report


def audit(shell: kata.Geometry, body: kata.Geometry | None = None) -> Mapping[Any, Any]:
    """Where the cloth meets itself or the body: nothing in a good one. Raises if the shell is not closed."""
    info = topology.cage_topology(shell)
    if not info["valid"] or info["loops"]:
        message = "The shell is not closed. Look at winding and open loops with topology.cage_topology"
        raise ValueError(message)
    parts, pairs = {"cloth": shell}, [("cloth", "cloth")]
    if body is not None:
        parts["body"] = body
        pairs.append(("cloth", "body"))
    found: Mapping[Any, Any] = mesh.intersecting_pairs(parts, pairs=pairs)["pairs"]
    return found


def build(recipe: Recipe, body: kata.Geometry | None = None) -> kata.Geometry:
    """The finished garment. Raises if it warns, or meets itself or the body."""
    shell, report = finish(cage(recipe), recipe)
    if report["warnings"]:
        raise ValueError(report["warnings"])
    if hits := audit(shell, body):
        message = f"Crossing or touching faces in {list(hits)}"
        raise ValueError(message)
    return shell


def refit(
    g: kata.Geometry, body: kata.Geometry, target: kata.Geometry, *, thickness_mm: float, half_width_mm: float
) -> kata.Geometry:
    """A control sheet moved from one body to another with the same points, and kept clear of it.

    `half_width_mm` from the middle: wide enough for the arms inside sleeves, narrow enough to miss hanging hands.
    """
    if not np.array_equal(body.corner["point"], target.corner["point"]):
        message = "Refit needs two bodies with the same point order"
        raise ValueError(message)
    a, b = (np.asarray(x.point["position"], float) * 1000 for x in (body, target))
    y = np.asarray(g.point["position"][:, 1], float) * 1000
    near = (a[:, 1] >= y.min() - 100) & (a[:, 1] <= y.max() + 70) & (abs(a[:, 0]) < half_width_mm)
    spacing = max(32, np.ptp(y) / 13)
    first = np.unique(np.rint(a[near] / spacing), axis=0, return_index=True)[1]
    take = np.flatnonzero(near)[first]
    moved, _ = deform.rbf_warp(g, a[take] * 0.001, b[take] * 0.001, smoothing=0.00038)
    clear = (thickness_mm + 1.45) * 0.001
    out: kata.Geometry
    out, _ = deform.resolve_clearance(moved, target, clearance_m=clear, smooth_iters=5, falloff_m=0.015)
    return out
