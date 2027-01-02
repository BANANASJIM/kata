"""Style hair strands and other curves: braid, curl, clump, tie, smooth, resample."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import PointRows, points_from, query, register
from kata.core.arguments import (
    ABOVE_ZERO,
    AT_LEAST_ZERO,
    Finite,
    Int32,
    Length,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UInt64,
    UnitInterval,
    Vec3,
)
from kata.core.value import Geometry
from kata.geometry import move, transfer
from kata.kernels import curve_edit as bend
from kata.kernels import native, sheet
from kata.kernels.mesh import assemble
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.stroke.line import Array, share_along

_BankAngle = Annotated[float, Range(ge=-85, le=85)]
_Latitude = Annotated[float, Range(gt=-89, lt=89)]
_PositiveShare = Annotated[float, Range(gt=0, le=1)]


def _curve_whole(curves: Geometry) -> dict[str, Any]:
    return {**curves.whole, "deliver": False}


def _resolve_curve_weights(
    curves: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | None,
    region: str | None,
    weights: Mapping[str, Any] | ArrayLike | None,
) -> list[float] | None:
    if sum(item is not None for item in (ids, region, weights)) > 1:
        message = "give at most one of ids, region, or weights"
        raise ValueError(message)
    if ids is None and region is None and weights is None:
        return None
    if region is not None:
        if not isinstance(region, str):
            message = f"region must be a str, got {type(region).__name__}"
            raise TypeError(message)
        normalized = region.removeprefix(selection.REGION_PREFIX)
        key = f"{selection.REGION_PREFIX}{normalized}"
        if key not in curves.edge:
            known = sorted(
                name.removeprefix(selection.REGION_PREFIX)
                for name in curves.edge
                if name.startswith(selection.REGION_PREFIX)
            )
            message = f"no edge region {region!r} in curve geometry; available: {known}"
            raise ValueError(message)
        edge_mask = np.asarray(curves.edge[key], dtype=bool)
        edge_points = np.asarray(curves.edge["point"], dtype=np.intp)
        point_mask = np.zeros(len(curves.point["id"]), dtype=bool)
        if bool(edge_mask.any()):
            point_mask[edge_points[edge_mask].ravel()] = True
        return point_mask.astype(np.float64).tolist()
    dense, _ = selection.resolve_point_weights(curves, ids=ids, weights=weights, default_all=False)
    return None if dense is None else dense.tolist()


class CurveEdit(TypedDict, total=False):
    """World displacements in metres and dimensionless width and height factors along one line or strip."""

    move_m: Sequence[Annotated[Sequence[Finite], Length(4)]]
    width_scale: Annotated[float | Sequence[float], AT_LEAST_ZERO]
    height_scale: Annotated[float | Sequence[float], AT_LEAST_ZERO]


def _names(curves: Geometry) -> set[str]:
    names = set(selection.authored_regions(curves, curves.edge))
    return names | {key[:-2] for key in names if key.endswith("/T")}


def _whole(names: set[str]) -> set[str]:
    """A strip stands for its three lines."""
    return {name for name in names if not (name[-2:] in {"/A", "/B", "/T"} and name[:-2] in names)}


def _edit_names(
    curves: Geometry, edits: Mapping[str, CurveEdit | None], new: Geometry | None
) -> dict[str, CurveEdit | None]:
    names = _names(curves)
    redrawn = set() if new is None else _names(new)
    if not edits and not redrawn:
        message = "give at least one strip or line name in edits, or named lines in new"
        raise ValueError(message)
    result: dict[str, CurveEdit | None] = {}
    for given, edit in edits.items():
        name = selection.region_name(given, label="edits")
        if name in redrawn and edit is not None:
            message = f"{name!r} is in new as well. Draw it in its final shape there, or edit it in a later step"
            raise ValueError(message)
        if name not in names:
            hint = selection.did_you_mean(name, names) or f". There are {', '.join(sorted(_whole(names))[:5])}"
            message = f"no strip or line {given!r} here. An earlier step may have taken it out. Use exact names{hint}"
            raise ValueError(message)
        if name in result:
            message = f"give {name!r} only once in edits"
            raise ValueError(message)
        if edit is not None and (not edit or edit.keys() - CurveEdit.__annotations__.keys()):
            unknown = sorted(edit.keys() - CurveEdit.__annotations__.keys())
            message = f"{name!r}: got {unknown}, give edits from {sorted(CurveEdit.__annotations__)}, or None"
            raise ValueError(message)
        result[name] = edit
    return result


def _without(curves: Geometry, names: set[str]) -> Geometry:
    if packing.has_faces(curves):
        message = "only lines without faces can be taken out or redrawn. On a mesh use mesh.extract_faces"
        raise ValueError(message)
    authored = selection.authored_regions(curves, curves.edge)
    links = curves.edge["point"]
    stay, gone = sheet.without({"point": links, **{f"region/{k}": curves.edge[f"region/{k}"] for k in authored}}, names)
    points = np.ones(len(curves.point["id"]), dtype=bool)
    points[links[~stay]] = False
    points[links[stay]] = True
    edge = {key: column[stay] for key, column in curves.edge.items() if key.removeprefix("region/") not in gone}
    edge["point"] = (np.cumsum(points) - 1)[links[stay]]
    return Geometry(
        point={key: column[points] for key, column in curves.point.items()},
        corner=curves.corner,
        face=curves.face,
        edge=edge,
        whole=curves.whole,
    )


def _joined(curves: Geometry, new: Geometry, warnings: list[str]) -> Geometry:
    """The new lines after the old ones, which keep their rows and IDs."""
    sizes = [len(g.point["id"]) for g in (curves, new)]
    apart = mesh_weld.weld_loops(sizes, [([], [])], [[]])
    tables, notes = assemble.combine_pair(
        ("curves", "new"), [transfer.tables(curves), transfer.tables(new)], apart, packing.remap_skin_joints
    )
    warnings.extend(notes)
    return Geometry(**tables)


def _line_rows(curves: Geometry, name: str) -> NDArray[Any]:
    rows, closed = selection.region_edge_chain(curves, name, label="edits")
    if closed:
        message = f"{name!r}: choose an open line with a start and an end"
        raise ValueError(message)
    # Edge direction follows the drawing. Point IDs need not increase towards the tip.
    edges = curves.edge["point"][curves.edge[f"region/{name}"]]
    return np.asarray(rows[::-1] if rows[0] in edges[:, 1] else rows)


def _moves(name: str, edit: CurveEdit, length: float, warnings: list[str]) -> Array:
    moves = np.asarray(edit.get("move_m", [[0, 0, 0, 0]]), dtype=float)
    if not len(moves) or moves[0, 0] < 0 or moves[-1, 0] > 1 or np.any(np.diff(moves[:, 0]) <= 0):
        message = f"{name!r}: give move_m rows [fraction, dx, dy, dz] in increasing order from 0 to 1"
        raise ValueError(message)
    distance = np.linalg.norm(moves[:, 1:], axis=1).max()
    if distance > length:
        warnings.append(
            f"{name}: move_m is in metres. A {distance:g} m shift exceeds the {length:.4g} m line. Check units"
        )
    return moves


class _Drawing:
    def __init__(self, curves: Geometry) -> None:
        self.curves = curves
        self.points = curves.point["position"].astype(float)
        self.strips = sheet.strip_rows(curves.edge)
        self.rails = {
            f"{name}/{side}": line for name, rows in self.strips.items() for side, line in zip("ABT", rows, strict=True)
        }
        uses = np.zeros(len(self.points), dtype=int)
        for rows in self.strips.values():
            np.add.at(uses, rows, 1)
        self.common = uses > 1
        self.shifts = np.zeros_like(self.points)
        self.profiles: dict[str, tuple[Array, Array, Array]] = {}
        self.columns: dict[str, NDArray[Any]] = {}
        self.shared: dict[str, int] = {}
        self.transition: dict[str, list[dict[str, Any]]] = {}
        self.warnings: list[str] = []
        self.lines: dict[str, NDArray[Any]] = {}

    def add(self, name: str, edit: CurveEdit) -> None:
        if name in self.strips:
            rows = self.strips[name]
            line = self.points[rows[:2]].mean(axis=0)
            count = int(self.common[rows].any(axis=0).sum())
        else:
            rows = self.rails[name] if name in self.rails else _line_rows(self.curves, name)
            line = self.points[rows]
            count = int(self.common[rows].sum()) if name in self.rails else 0
            self.lines[name] = rows
        u = share_along(line)
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        marks = _moves(name, edit, length, self.warnings)
        fork = name in self.lines and name not in self.rails and bool(self.common[rows].any())
        shift = bend.motion(marks, u, fork=fork)
        width = bend.scale("width_scale", edit.get("width_scale", 1), u)
        height = bend.scale("height_scale", edit.get("height_scale", 1), u)
        if count:
            self.shared[name] = count
            if count == len(u):
                self.warnings.append(
                    f"{name} shares every section and stayed put. Name a shared edge to move both neighbours"
                )
                return
            radius = 0.0
            if name in self.strips:
                a, b = self.points[rows[:2, count - 1]]
                radius = float(np.linalg.norm(b - a) / 2)
            distance = max(np.linalg.norm(shift[count - 1]), radius * abs(width[count - 1]))
            weight = bend.release(u, count, length, radius, distance)
            shift, width, height = shift * weight[:, None], width * weight, height * weight
            self.transition[name] = [
                {
                    "u": float(u[i]),
                    "move_m": shift[i].tolist(),
                    "width_scale": float(1 + width[i]),
                    "height_scale": float(1 + height[i]),
                }
                for i in np.flatnonzero((weight > 0) & (weight < 1))
            ]
        if name in self.strips:
            self.profiles[name] = shift, width[:, None], height[:, None]
            return
        self.shifts[rows] += shift
        for key, column, factor in (("width_scale", "curve_width", width), ("height_scale", "curve_thickness", height)):
            if key not in edit:
                continue
            if column not in self.curves.point or name in self.rails or self.common[rows].any():
                message = f"{name!r} has no independent {column}. Scale the whole strip or use move_m"
                raise ValueError(message)
            if column not in self.columns:
                self.columns[column] = self.curves.point[column].copy()
            self.columns[column][rows] *= 1 + factor

    def finish(self) -> tuple[Geometry, dict[str, Any]]:
        offsets = self.curves.point.get("curve_uncut_offset")
        for name, rows in self.strips.items():
            if name not in self.profiles and not self.shifts[rows].any():
                continue
            shift, extra = bend.reshape(
                self.points[rows],
                self.shifts[rows],
                self.common[rows],
                self.profiles.get(name),
                None if offsets is None else offsets[rows],
            )
            self.shifts[rows] = shift
            if extra is not None:
                if "curve_uncut_offset" not in self.columns:
                    self.columns["curve_uncut_offset"] = self.curves.point["curve_uncut_offset"].copy()
                self.columns["curve_uncut_offset"][rows] += extra
        moved, report = move.by_deltas(self.curves, self.shifts, "vertex")
        result = moved.replace(point=self.columns)
        changed = (result.point["position"] != self.points).any(axis=1)
        for column in self.columns:
            diff = result.point[column] != self.curves.point[column]
            changed |= diff.reshape(len(changed), -1).any(axis=1)
        return result, {
            **report,
            "changed": [name for name, rows in self.strips.items() if changed[rows].any()],
            "changed_lines": sorted(name for name, rows in (self.lines | self.rails).items() if changed[rows].any()),
            "shared": self.shared,
            "transition": self.transition,
            "warnings": self.warnings,
        }


def _edit_sources(
    arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    kept = report["points"][0]
    found = {"curves": {point for row, point in output_rows.items() if row < kept}}
    if arguments.get("new") is not None:
        ids = arguments["new"].point["id"]
        found["new"] = {int(ids[row - kept]) for row in output_rows if row >= kept}
    return found


@register(id="curve_edit", point_sources=_edit_sources)
def curve_edit(
    curves: Geometry, *, edits: Mapping[str, CurveEdit | None] | None = None, new: Geometry | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Move, narrow, take out or redraw single strips and lines by name: hair locks, skirt pleats, ribbons.

    Use a strip name like `back/3` for its edges A and B and crest T together. The length is
    measured down the middle between the edges. The cross sections turn with the bend.
    Move one rim (`back/3/A` or `back/3/B`) and its crest follows at the same fraction of
    the width. Name `back/3/T` to move just the crest. A single open line takes its name
    from `edge["region/<name>"]`.

    For a strip or rim, shared sections stay fixed. Just past the fork the edit eases in,
    usually over 15% of the length, longer for a large move on a wide strip. Beyond that
    it applies in full. Name a shared edge (`back/edge/3`) to move both neighbours. Its
    shift fades along both free rims all the way to their tips.

    The report lists affected strips in `changed`, lines in `changed_lines` and fixed
    section counts in `shared`. For each edit, `transition` gives the fraction `u`, actual
    `move_m` (XYZ) and scale factors at each sample receiving a partial change.

    Each `move_m` row is [fraction of length, dx, dy, dz] in world axes, in metres. Fractions
    increase from root (0) to tip (1). Shifts interpolate smoothly and hold beyond the first
    and last marks. One row shifts the whole line. `width_scale` and `height_scale` take one factor
    or a smooth profile at equal fractions of length. Width keeps the crest's share between
    the edges. Height scales its rise. On a centre line these scale `curve_width` and
    `curve_thickness`. All edits use the input drawing and overlapping shifts add.

    `edits={"back/3": None}` takes a strip or line out, even one that does not loft. Lines in `new`, a drawing by
    `hair.hair_guides` or another tool, join this one. A strip or line there with the name of an old one
    takes its place, and later edits of that name act on it. All others keep their names, points and IDs. A shared
    edge stays with the neighbour. Its own name goes once fewer than two strips use it. The report lists `removed`,
    `replaced` and `added` names.

    In a recipe, write back to the lines slot with `curves=kata.At("lines")` and give the
    loft `kata.Live("lines")`. Changing the sampling recomputes the edit at the new points.

    >>> from kata.algorithms import hair
    >>> ribbon = hair.hair_guides(guides={"bow": {"points": [[0, 0, 0], [0, 0.1, 0]], "width": 0.02}})
    >>> edit = {"move_m": [[0.5, 0, 0, 0], [1, 0.008, 0, 0]], "width_scale": [1, 0.5]}
    >>> bent, report = curve_edit(ribbon, edits={"bow": edit})
    >>> round(float(bent.point["curve_width"][-1]), 3)
    0.01
    >>> tail = hair.hair_guides(guides={"tail": {"points": [[0, 0, 0], [0, -0.1, 0]], "width": 0.02}})
    >>> both, report = curve_edit(ribbon, new=tail)
    >>> left, _ = curve_edit(both, edits={"bow": None})
    >>> report["added"], "region/bow" in left.edge
    (['tail'], False)
    """
    named = _edit_names(curves, edits or {}, new)
    redrawn = set() if new is None else _whole(_names(new))
    replaced = _names(curves) & redrawn
    gone = {name for name, edit in named.items() if edit is None} | replaced
    result = _without(curves, gone) if gone else curves
    if new is None and not len(result.edge["point"]):
        message = "this takes out every line. Keep one, or give lines in new"
        raise ValueError(message)
    report: dict[str, Any] = {"changed": [], "changed_lines": [], "shared": {}, "transition": {}, "warnings": []}
    if moves := {name: edit for name, edit in sorted(named.items()) if edit is not None}:
        drawing = _Drawing(result)
        for name, edit in moves.items():
            drawing.add(name, edit)
        result, report = drawing.finish()
    kept = len(result.point["id"])
    if new is not None:
        result = _joined(result, new, report["warnings"])
    return result, {
        **report,
        "removed": sorted(gone - replaced),
        "replaced": sorted(replaced),
        "added": sorted(redrawn - replaced),
        "points": [kept, len(result.point["id"]) - kept],
    }


@query(id="curl_noise_3d")
def curl_noise_3d(  # noqa: PLR0913
    points: ArrayLike,
    *,
    kind: Literal["perlin", "simplex", "cellular", "value"] = "perlin",
    seed: Int32 = 0,
    frequency: Positive = 4.0,
    octaves: PositiveInt = 2,
    lacunarity: Positive = 2.0,
    gain: NonNegative = 0.5,
) -> NDArray[np.float32]:
    """Get swirling noise vectors at given points, for messy hair or a flowing look.

    Evaluate deterministic RMS-normalized divergence-free 3D curl-noise vectors at `(N, 3)` positions.

    Uses exact analytical derivatives of C2 quintic 3D Perlin (`"perlin"`, default) or C3 3D Simplex
    (`"simplex"`) potentials normalized to unit RMS (`rms(||v||) == 1.0`), returning `(N, 3)` finite
    `float32` vectors.

    >>> import numpy as np
    >>> vecs = curl_noise_3d([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], seed=7, frequency=3.0)
    >>> vecs.shape, bool(np.isfinite(vecs).all())
    ((2, 3), True)
    """
    return native.curl_noise_3d(
        points,
        kind=kind,
        seed=seed,
        frequency=frequency,
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
    )


def _curve_segments(curves: Geometry) -> dict[tuple[int, int], list[int]]:
    """Map each maximal directed unbranched segment `(start_id, end_id)` to all point IDs along it."""
    if "point" not in curves.edge or len(curves.edge["point"]) == 0:
        return {}
    ids = curves.point["id"]
    edges = np.asarray(curves.edge["point"], dtype=np.intp)
    n_pts = len(ids)
    in_deg = np.zeros(n_pts, dtype=np.intp)
    children: list[list[int]] = [[] for _ in range(n_pts)]
    for u, v in edges.tolist():
        children[u].append(v)
        in_deg[v] += 1
    starts = [i for i in range(n_pts) if len(children[i]) > 0 and (in_deg[i] != 1 or len(children[i]) != 1)]
    segments: dict[tuple[int, int], list[int]] = {}
    for start in starts:
        for nxt in children[start]:
            chain_ids = [int(ids[start]), int(ids[nxt])]
            cur = nxt
            while in_deg[cur] == 1 and len(children[cur]) == 1:
                cur = children[cur][0]
                chain_ids.append(int(ids[cur]))
            segments[chain_ids[0], chain_ids[-1]] = chain_ids
    return segments


def _curve_resample_sources(
    arguments: Mapping[str, Any], _report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    curves = arguments["curves"]
    in_ids = set(curves.point["id"].tolist())
    wanted = set(output_rows.values())
    found = wanted & in_ids
    missing = wanted - in_ids
    if not missing:
        return {"curves": found}
    spec: dict[str, Any] = {
        "step_m": arguments.get("step_m"),
        "count": arguments.get("count"),
        "curvature_weight": arguments.get("curvature_weight", 0.0),
        "max_turn_deg": arguments.get("max_turn_deg"),
        "interpolation": arguments.get("interpolation", "linear"),
        "recompute_normals": arguments.get("recompute_normals", True),
    }
    mesh, _ = native.curve_resample(packing.lines(curves), spec)
    out = packing.to_geometry(mesh, _curve_whole(curves))
    in_segs = _curve_segments(curves)
    out_segs = _curve_segments(out)
    for key, out_chain in out_segs.items():
        if missing.intersection(out_chain):
            found.update(in_segs.get(key, ()))
    return {"curves": found}


@register(id="curve_resample", point_sources=_curve_resample_sources)
def curve_resample(  # noqa: PLR0913
    curves: Geometry,
    *,
    step_m: Positive | None = None,
    count: Annotated[int, Range(ge=2)] | None = None,
    curvature_weight: NonNegative = 0.0,
    max_turn_deg: Annotated[float, Range(gt=0, lt=180)] | None = None,
    interpolation: Literal["linear", "catmull_rom", "cubic_bspline"] = "linear",
    recompute_normals: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Give a hair curve or strand more points, or fewer, evenly spaced along it or closer together in the bends.

    Resample directed-tree curves along arc length with spline interpolation, curvature adaptation, and RMF.

    Treats `degree != 2` vertices (roots, tips, branch junctions) as exact segment endpoints. Supports
    `interpolation` modes `"linear"` (piecewise linear), `"catmull_rom"` (exact interpolating centripetal
    C1 arcs), and `"cubic_bspline"` (C2 clamped endpoint-interpolating centripetal cubic B-splines). When
    `curvature_weight > 0`, sample density increases smoothly in high-curvature bends while remaining
    sparser along straight shafts. When `max_turn_deg` is set (in `(0, 180)`), automatically subdivides
    tight bends and U-turns so no discrete turning angle exceeds `max_turn_deg` while keeping straight runs
    lean (combinable with `step_m`, `count`, or alone). Transports `curve_normal` via Wang 2008
    double-reflection RMF.

    >>> from kata import Geometry
    >>> g = Geometry(point={"id": [0, 1, 2], "position": [[0, 1, 0], [0, 0.5, 0.1], [0, 0, 0]]},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> out, report = curve_resample(g, count=5, curvature_weight=1.0, interpolation="cubic_bspline")
    >>> report["output_points"], report["interpolation"], out.whole["deliver"]
    (5, 'cubic_bspline', False)
    """
    spec: dict[str, Any] = {
        "step_m": step_m,
        "count": count,
        "curvature_weight": curvature_weight,
        "max_turn_deg": max_turn_deg,
        "interpolation": interpolation,
        "recompute_normals": recompute_normals,
    }
    mesh, report = native.curve_resample(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_field_deform")
def curve_field_deform(  # noqa: PLR0913
    curves: Geometry,
    *,
    wave_amplitude: Finite = 0.0,
    wave_frequency: Finite = 1.0,
    wave_direction: Vec3 = (0.0, -1.0, 0.0),
    wave_axis: Vec3 = (1.0, 0.0, 0.0),
    wave_phase: Finite = 0.0,
    curl_amplitude: Finite = 0.0,
    curl_frequency: Finite = 4.0,
    curl_seed: Int32 = 0,
    curl_octaves: Int32 = 2,
    curl_lacunarity: Finite = 2.0,
    curl_gain: Finite = 0.5,
    curl_kind: Literal["perlin", "simplex", "cellular", "value"] = "perlin",
    vortex_angle_deg: Finite = 0.0,
    vortex_origin: Vec3 = (0.0, 0.0, 0.0),
    vortex_axis: Vec3 = (0.0, 1.0, 0.0),
    vortex_falloff_m: Positive | None = None,
    gravity: float | Vec3 = (0.0, 0.0, 0.0),
    radial_expand: Finite = 0.0,
    radial_origin: Vec3 = (0.0, 0.0, 0.0),
    start_u: Finite = 0.0,
    end_u: Finite = 1.0,
    envelope_power: Positive = 1.5,
    pin_root: bool = True,
    preserve_length: bool = True,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Bend hair strands or curves together with wind, waves, gravity, swirls or noise.

    Deform directed-tree curves by shared Eulerian wave, 3D curl-noise, vortex, gravity, and radial fields.

    Evaluates fields from world position so adjacent curves deform coherently without tearing, weighted
    by a root-to-tip envelope pinning `u = 0` when `pin_root=True`. Supports `transport="rmf"` or `"none"`.

    >>> from kata import Geometry
    >>> g = Geometry(point={"id": [0, 1, 2], "position": [[0, 1, 0], [0, 0.5, 0], [0, 0, 0]]},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> out, report = curve_field_deform(g, wave_amplitude=0.05, wave_frequency=1.0)
    >>> bool(report["max_displacement_m"] > 0.0), out.point["position"][0].tolist()
    (True, [0.0, 1.0, 0.0])
    """
    grav = [0.0, -gravity, 0.0] if isinstance(gravity, float) else list(gravity)
    spec: dict[str, Any] = {
        "wave_amplitude": wave_amplitude,
        "wave_frequency": wave_frequency,
        "wave_direction": list(wave_direction),
        "wave_axis": list(wave_axis),
        "wave_phase": wave_phase,
        "curl_amplitude": curl_amplitude,
        "curl_frequency": curl_frequency,
        "curl_seed": curl_seed,
        "curl_octaves": curl_octaves,
        "curl_lacunarity": curl_lacunarity,
        "curl_gain": curl_gain,
        "curl_kind": curl_kind,
        "vortex_angle_deg": vortex_angle_deg,
        "vortex_origin": list(vortex_origin),
        "vortex_axis": list(vortex_axis),
        "vortex_falloff_m": vortex_falloff_m,
        "gravity": grav,
        "radial_expand": radial_expand,
        "radial_origin": list(radial_origin),
        "start_u": start_u,
        "end_u": end_u,
        "envelope_power": envelope_power,
        "pin_root": pin_root,
        "preserve_length": preserve_length,
        "transport": transport,
    }
    mesh, report = native.curve_field_deform(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_helix")
def curve_helix(  # noqa: PLR0913
    curves: Geometry,
    *,
    region: str | None = None,
    ids: Any = None,
    mirror: bool = False,
    radius_m: Annotated[float | Sequence[float], AT_LEAST_ZERO] = 0.02,
    turns: Finite = 2.0,
    pitch_m: Positive | None = None,
    eccentricity: UnitInterval = 0.0,
    phase_deg: Finite = 0.0,
    spatial_phase: Finite = 0.0,
    taper: UnitInterval = 0.0,
    taper_power: Positive = 1.0,
    start_u: UnitInterval = 0.0,
    end_u: UnitInterval = 1.0,
    ramp_u: NonNegative = 0.15,
    handedness: Finite = 1.0,
    outward_normal: bool = True,
    auto_resample: bool = True,
    strands: PositiveInt = 1,
    strand_phase_offset_deg: Finite | None = None,
    strand_radius_scale: Annotated[float | Sequence[float], ABOVE_ZERO] | None = None,
    normal_mode: Literal["cone_tangent", "outward", "rmf"] | None = None,
    ribbon_bank_deg: Annotated[float, Range(ge=-180, le=180)] = 0.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Curl hair: turn strands into ringlets, drill curls or spirals.

    Curl selected strands into single or multi-ribbon tapered drill helices in local RMF space.

    Select an edge `region` or stable point `ids` to curl only those points. With `mirror=True`, right
    strands (`.R`, or negative X for unnamed sides) get the reflected curl, including phase, banking, and
    handedness.

    With `auto_resample=True` (default), coarse control splines are automatically subdivided via centripetal
    Catmull-Rom to sufficient angular resolution per turn instead of failing on large phase jumps; pass
    `auto_resample=False` to enforce strict pre-resampled input. Set `strands > 1` to generate co-wound
    multi-ribbon drills sharing one `curve_structure` per parent spine with distinct `curve_member` tags,
    optionally configured via `strand_phase_offset_deg` and `strand_radius_scale`.

    `normal_mode` controls ribbon orientation: `"cone_tangent"` (default when `outward_normal=True`) aligns
    `curve_normal` smoothly to the exact outward conical envelope down to a razor-sharp tapered tip,
    `"outward"` blends toward the radial offset, and `"rmf"` keeps transported Bishop frames. `ribbon_bank_deg`
    rolls `curve_twist` along active spans, and `taper` / `taper_power` shape the radial taper envelope.

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0 - 0.5 * i, 0.0] for i in range(3)]
    >>> g = Geometry(point={"id": [0, 1, 2], "position": pts},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> out, report = curve_helix(g, radius_m=0.03, turns=1.5, strands=2, taper=0.8)
    >>> report["strands"], report["auto_resampled"], report["normal_mode"]
    (2, True, 'cone_tangent')
    """
    selected = _resolve_curve_weights(curves, ids=ids, region=region, weights=None)
    spec: dict[str, Any] = {
        "selected": None if selected is None else list(map(bool, selected)),
        "mirror": mirror,
        "radius_m": [radius_m] if isinstance(radius_m, float) else list(radius_m),
        "turns": turns,
        "pitch_m": pitch_m,
        "eccentricity": eccentricity,
        "phase_deg": phase_deg,
        "spatial_phase": spatial_phase,
        "taper": taper,
        "taper_power": taper_power,
        "start_u": start_u,
        "end_u": end_u,
        "ramp_u": ramp_u,
        "handedness": handedness,
        "outward_normal": outward_normal,
        "auto_resample": auto_resample,
        "strands": strands,
        "strand_phase_offset_deg": strand_phase_offset_deg,
        "strand_radius_scale": [strand_radius_scale] if isinstance(strand_radius_scale, float) else strand_radius_scale,
        "normal_mode": normal_mode,
        "ribbon_bank_deg": ribbon_bank_deg,
    }
    mesh, report = native.curve_helix(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_braid", point_sources=points_from("curves"))
def curve_braid(  # noqa: PLR0913
    curves: Geometry,
    *,
    pattern: Literal[
        "three_strand",
        "fishtail",
        "french",
        "dutch",
        "rope_twist",
        "four_strand_flat",
        "four_strand_round",
    ] = "three_strand",
    crossings: Positive | None = None,
    width_m: Positive | None = None,
    depth_m: Positive | None = None,
    taper: UnitInterval = 0.35,
    start_u: UnitInterval = 0.05,
    end_u: UnitInterval = 0.95,
    samples: Annotated[int, Range(ge=4)] | None = None,
    strand_width_scale: Positive = 0.55,
    feed_pairs: NonNegativeInt = 3,
    feed_end_u: _PositiveShare | None = None,
    tightness: UnitInterval = 1.0,
    strand_bank_deg: _BankAngle = 25.0,
    flatten_ratio: _PositiveShare | None = None,
    seat_clearance_m: NonNegative = 0.0,
    surface: Geometry | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Braid hair: weave strands along a curve into a plait, a fishtail, a French braid or a rope twist.

    Weave unbranched spine curves into surface-seated, interlocked multi-strand braids in local RMF space.

    Without more, a braid is as wide as its curve all along, its strands pack tightly against each other, and two of
    them cross again after one and a half widths, sooner where it is thinner. Pass `width_m` to override
    `curve_width` with a uniform total braid width in metres (controlling crossing pitch, weave amplitude, and
    individual strand widths together; `curve_thickness` is not scaled by `width_m`), and `depth_m` to override the
    normal-direction weave half-amplitude in metres (before `flatten_ratio`). If `min_strand_clearance_m < 0`,
    `report["warnings"]` flags strand overlap—reduce `curve_thickness`, widen `width_m`, or increase `depth_m`.
    `tightness` packs strands
    from loose (`0.0`, `1.35x` clearance) to tightly interlocked (`1.0`, `1.10x`). `strand_bank_deg` rolls each
    strand's `curve_twist` along its lateral crossing slope for crisp 3D ribbon catchlights. `flatten_ratio`
    compresses the braid cross-section against the normal (defaulting to `0.7` when seated on `surface`,
    else `1.0`).

    Pass a mesh as `surface` to seat **any** braid pattern flush onto the component it hits (`seat_clearance_m`
    controls underside clearance above `surface`). Closed shells use the outside and open sheets use the side facing
    the guide. Planar polygons may be concave with simple boundaries; zero-area triangles are ignored. For `"french"`
    and `"dutch"`, `feed_pairs` tapered lateral strands also seat onto `surface` and merge into the seated core weave
    before `feed_end_u` (default `end_u`), warning on unseated feeder roots beyond an open rim.

    The spine follows a centripetal Catmull-Rom spline, narrows on tight bends, and closes at or just before `end_u`.
    The report includes `min_strand_clearance_m`, `seated`, and `max_surface_gap_m`. Each strand gets a
    `point["curve_member"]` index while keeping `curve_group`, edge regions, and `curve_structure` tags. Branched or
    cyclic spines raise `ValueError`.

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0 - 0.1 * i, 0.0] for i in range(11)]
    >>> g = Geometry(point={"id": list(range(11)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(10)]}, whole={"deliver": False})
    >>> out, report = curve_braid(g, pattern="french", crossings=4.0, feed_pairs=2, feed_end_u=0.5)
    >>> report["output_strands"], out.whole["deliver"]
    (7, False)
    """
    spec: dict[str, Any] = {
        "pattern": pattern,
        "crossings": crossings,
        "width_m": width_m,
        "depth_m": depth_m,
        "taper": taper,
        "start_u": start_u,
        "end_u": end_u,
        "samples": samples,
        "strand_width_scale": strand_width_scale,
        "feed_pairs": feed_pairs,
        "feed_end_u": feed_end_u,
        "tightness": tightness,
        "strand_bank_deg": strand_bank_deg,
        "flatten_ratio": flatten_ratio,
        "seat_clearance_m": seat_clearance_m,
    }
    mesh, report = native.curve_braid(
        packing.lines(curves),
        spec,
        surface=None if surface is None else packing.from_geometry(surface),
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_gather")
def curve_gather(  # noqa: PLR0913
    curves: Geometry,
    *,
    region: str | None = None,
    ids: Any = None,
    mirror: bool = False,
    center: Vec3,
    axis: Vec3 | None = None,
    cinch_mode: Literal["u_norm", "plane"] = "u_norm",
    radius_m: NonNegative = 0.015,
    gather_u: UnitInterval = 0.35,
    width_before: Positive = 0.25,
    width_after: Positive = 0.25,
    strength: UnitInterval = 1.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    flare: Finite = 0.0,
    min_clearance_m: NonNegative = 0.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Gather hair into a ponytail, pigtails or a tied bundle.

    Gather selected curves into a ponytail or tied bundle at a fraction of each length or a shared plane.

    Select an edge `region` or stable point `ids` to move only those points. With `mirror=True`, right
    strands (`.R`, or negative X for unnamed sides) pack separately around the reflected center and axis.

    Supports `cinch_mode="u_norm"` (where `width_before` and `width_after` are in normalized arc-parameter `u` units
    around `gather_u`) and `cinch_mode="plane"` (where `width_before` and `width_after` are in meters `m`
    along `axis` from `center` so mixed-length chains cinch into the exact same plane). When
    `min_clearance_m > 0`, check separation between selected trees at the tie and at their final plane
    crossings. `report["warnings"]` identifies unresolved clearance. With `preserve_length`, unselected
    neighbors anchor both ends of a partial span. A taut span stays in place with a warning.
    The report gives the effective `axis` and `width_units` (`"u"` or `"m"`).

    >>> from kata import Geometry
    >>> pts = [[-0.1, 1.0, 0.0], [-0.1, 0.5, 0.0], [-0.1, 0.0, 0.0],
    ...        [0.1, 1.0, 0.0], [0.1, 0.5, 0.0], [0.1, 0.0, 0.0]]
    >>> g = Geometry(point={"id": list(range(6)), "position": pts},
    ...              edge={"point": [[0, 1], [1, 2], [3, 4], [4, 5]]}, whole={"deliver": False})
    >>> out, report = curve_gather(g, center=[0.0, 0.5, 0.0], radius_m=0.01, gather_u=0.5)
    >>> bool(report["max_displacement_m"] > 0.05), report["roots"], report["width_units"]
    (True, 2, 'u')
    """
    selected = _resolve_curve_weights(curves, ids=ids, region=region, weights=None)
    spec: dict[str, Any] = {
        "selected": None if selected is None else list(map(bool, selected)),
        "mirror": mirror,
        "center": list(center),
        "axis": None if axis is None else list(axis),
        "cinch_mode": cinch_mode,
        "radius_m": radius_m,
        "gather_u": gather_u,
        "width_before": width_before,
        "width_after": width_after,
        "strength": strength,
        "pin_root": pin_root,
        "preserve_length": preserve_length,
        "flare": flare,
        "min_clearance_m": min_clearance_m,
    }
    mesh, report = native.curve_gather(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_sub_strands")
def curve_sub_strands(  # noqa: PLR0913
    curves: Geometry,
    *,
    count: PositiveInt = 2,
    width_scale: Positive = 0.35,
    thickness_scale: NonNegative = 0.5,
    lateral_offset_m: NonNegative | None = None,
    normal_offset_m: Finite = 0.003,
    jitter_amplitude_m: NonNegative = 0.008,
    jitter_frequency: Finite = 6.0,
    start_u_range: tuple[float, float] = (0.0, 0.2),
    end_u_range: tuple[float, float] = (0.75, 1.0),
    root_taper: Positive = 0.6,
    tip_taper: NonNegative = 0.1,
    seed: Int32 = 0,
    include_parents: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Add thin flyaway strands beside each hair guide, for more detail.

    Generate secondary sub-strand curves offset in local RMF frame with deterministic 3D curl-noise jitter.

    `jitter_frequency` must be positive when `jitter_amplitude_m` is nonzero.
    Pure curve-to-curve generator preserving segment boundaries and `edge["region/*"]` masks. Set
    `include_parents=True` to return parents and generated sub-strands merged into one curve `Geometry`.

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0 - 0.2 * i, 0.0] for i in range(6)]
    >>> g = Geometry(point={"id": list(range(6)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(5)]}, whole={"deliver": False})
    >>> out, report = curve_sub_strands(g, count=3, seed=42)
    >>> report["generated_strands"], out.whole["deliver"]
    (3, False)
    """
    spec: dict[str, Any] = {
        "count": count,
        "width_scale": width_scale,
        "thickness_scale": thickness_scale,
        "lateral_offset_m": lateral_offset_m,
        "normal_offset_m": normal_offset_m,
        "jitter_amplitude_m": jitter_amplitude_m,
        "jitter_frequency": jitter_frequency,
        "start_u_range": [float(start_u_range[0]), float(start_u_range[1])],
        "end_u_range": [float(end_u_range[0]), float(end_u_range[1])],
        "root_taper": root_taper,
        "tip_taper": tip_taper,
        "seed": seed,
        "include_parents": include_parents,
    }
    mesh, report = native.curve_sub_strands(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_clump_bundle")
def curve_clump_bundle(  # noqa: PLR0913
    curves: Geometry,
    *,
    flank_count: NonNegativeInt = 2,
    flank_spread_scale: NonNegative = 0.75,
    flank_width_scale: Positive = 0.62,
    flank_length_stagger: Annotated[float, Range(ge=0, le=0.8)] = 0.15,
    flank_phase_jitter: UnitInterval = 0.25,
    flank_tip_splay: NonNegative = 0.35,
    liner_count: NonNegativeInt = 1,
    liner_offset_m: NonNegative = 0.006,
    liner_width_scale: Positive = 0.95,
    detail_count: NonNegativeInt = 1,
    detail_curl_amplitude_m: NonNegative = 0.008,
    detail_curl_frequency: Positive = 6.0,
    detail_width_scale: Positive = 0.22,
    asymmetry: UnitInterval = 0.2,
    seed: Int32 = 0,
    include_lead: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Thicken each hair guide into a lock of several blades: a main one, side blades and thin ones below.

    Expand directed-tree curves into multi-blade bundles along continuous root-to-tip paths.

    Traces continuous root-to-tip paths across Y-junctions, honors `curve_twist`, tapers staggered flank
    and liner tips smoothly to match the parent tip taper, and records blade roles in
    `point["curve_bundle_role"]` (`0=lead`, `1=flank`, `2=liner`, `3=detail`, also reported in
    `report["role_codes"]`) without polluting `edge["region/*"]` while preserving parent `edge["region/*"]`
    masks per edge.

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0 - 0.2 * i, 0.0] for i in range(6)]
    >>> g = Geometry(point={"id": list(range(6)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(5)]}, whole={"deliver": False})
    >>> out, report = curve_clump_bundle(g, flank_count=2, liner_count=1, detail_count=1, seed=7)
    >>> (report["lead_curves"], report["flank_curves"], report["liner_curves"], report["detail_curves"])
    (1, 2, 1, 1)
    """
    spec: dict[str, Any] = {
        "flank_count": flank_count,
        "flank_spread_scale": flank_spread_scale,
        "flank_width_scale": flank_width_scale,
        "flank_length_stagger": flank_length_stagger,
        "flank_phase_jitter": flank_phase_jitter,
        "flank_tip_splay": flank_tip_splay,
        "liner_count": liner_count,
        "liner_offset_m": liner_offset_m,
        "liner_width_scale": liner_width_scale,
        "detail_count": detail_count,
        "detail_curl_amplitude_m": detail_curl_amplitude_m,
        "detail_curl_frequency": detail_curl_frequency,
        "detail_width_scale": detail_width_scale,
        "asymmetry": asymmetry,
        "seed": seed,
        "include_lead": include_lead,
    }
    mesh, report = native.curve_clump_bundle(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_resolve_overlap", point_sources=points_from("curves"))
def curve_resolve_overlap(  # noqa: PLR0913
    curves: Geometry,
    *,
    min_clearance_m: NonNegative = 0.001,
    surface: Geometry | None = None,
    min_surface_clearance_m: NonNegative = 0.002,
    layer_order: Sequence[str | int] = (),
    layer_attr: str | None = None,
    radius_mode: Literal["thickness", "width", "anisotropic"] = "thickness",
    iterations: PositiveInt = 24,
    stiffness: _PositiveShare = 0.75,
    root_pin_u: UnitInterval = 0.15,
    root_fade_u: UnitInterval = 0.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    max_push_m: Positive | None = None,
    convergence_tol_m: NonNegative = 1e-5,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Push hair strands apart where they run through each other.

    Resolve curve-to-curve overlaps with a deterministic BVH iterative PBD clearance solver.

    Uses arc-length same-tree adjacency (`arc_dist < (pi / 2) * (r1 + r2 + clearance)`) so dense thick
    curves never self-collide, true rotated anisotropic ribbon separation accounting for `curve_width`,
    `curve_thickness`, and `curve_twist` (`radius_mode="anisotropic"`), optional backing `surface`
    clearance (`min_surface_clearance_m`) enforced inside the PBD loop, and optional `root_fade_u` for
    tight root nesting with zero exposed mid/tip piercings. Respects `layer_order` over edge regions
    (or integer `layer_attr` such as `"curve_bundle_role"`), raising `ValueError` on unknown names, and
    transports `curve_normal` incrementally (`transport="rmf"` or `"none"`).

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0 - 0.25 * i, 0.0] for i in range(5)] + [[0.0, 1.0 - 0.25 * i, 0.002] for i in range(5)]
    >>> edges = [[i, i + 1] for i in range(4)] + [[5 + i, 6 + i] for i in range(4)]
    >>> g = Geometry(point={"id": list(range(10)), "position": pts},
    ...              edge={"point": edges}, whole={"deliver": False})
    >>> out, report = curve_resolve_overlap(g, min_clearance_m=0.002, iterations=16)
    >>> bool(report["overlaps_before"] > 0 and report["overlaps_after"] == 0 and report["converged"])
    True
    """
    spec: dict[str, Any] = {
        "min_clearance_m": min_clearance_m,
        "min_surface_clearance_m": min_surface_clearance_m,
        "layer_order": [str(item) for item in layer_order],
        "layer_attr": layer_attr,
        "radius_mode": radius_mode,
        "iterations": iterations,
        "stiffness": stiffness,
        "root_pin_u": root_pin_u,
        "root_fade_u": root_fade_u,
        "pin_root": pin_root,
        "preserve_length": preserve_length,
        "max_push_m": max_push_m,
        "convergence_tol_m": convergence_tol_m,
        "transport": transport,
    }
    mesh, report = native.curve_resolve_overlap(
        packing.lines(curves),
        spec,
        surface=None if surface is None else packing.from_geometry(surface),
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_fair")
def curve_fair(  # noqa: PLR0913
    curves: Geometry,
    *,
    smooth: NonNegative = 0.25,
    laplacian_weight: NonNegative | None = None,
    biharmonic_weight: NonNegative | None = None,
    pin_roots: bool = True,
    pin_tips: bool = False,
    pin_junctions: bool = True,
    pin_tangents: bool = False,
    ids: str | Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    fair_attributes: bool = True,
    preserve_length: bool = True,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth curves and hair guides: take out kinks and wobbles without changing the overall flow.

    Fair directed-tree curves with an unconditionally stable SPD screened biharmonic solver.

    Solves `(M + alpha1 * L1 + alpha2 * L2) x = M x_orig` per maximal unbranched chain via exact
    pentadiagonal `L D L^T` factorization in float64, damping curvature oscillations while preserving
    global curve silhouettes. Supports exact root/tip/junction pinning, C1 endpoint tangent locking
    (`pin_tangents=True`), partial masking via `ids`/`region`/`weights`, non-negative attribute fairing
    (`curve_width`, `curve_thickness`, `curve_twist`), arc-length preservation, and Wang 2008 RMF normal
    transport (`transport="rmf"` or `"none"`).

    >>> from kata import Geometry
    >>> pts = [[0.0, 1.0, 0.0], [0.02, 0.75, 0.0], [-0.02, 0.5, 0.0], [0.02, 0.25, 0.0], [0.0, 0.0, 0.0]]
    >>> g = Geometry(point={"id": list(range(5)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(4)]}, whole={"deliver": False})
    >>> out, report = curve_fair(g, smooth=0.5)
    >>> bool(report["curvature_variation_after"] < report["curvature_variation_before"]), report["chains_faired"]
    (True, 1)
    """
    resolved_weights = _resolve_curve_weights(curves, ids=ids, region=region, weights=weights)
    spec: dict[str, Any] = {
        "smooth": smooth,
        "laplacian_weight": laplacian_weight,
        "biharmonic_weight": biharmonic_weight,
        "pin_roots": pin_roots,
        "pin_tips": pin_tips,
        "pin_junctions": pin_junctions,
        "pin_tangents": pin_tangents,
        "weights": resolved_weights,
        "fair_attributes": fair_attributes,
        "preserve_length": preserve_length,
        "transport": transport,
    }
    mesh, report = native.curve_fair(packing.lines(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_indent_by_collider", point_sources=points_from("curves"))
def curve_indent_by_collider(  # noqa: PLR0913
    curves: Geometry,
    *,
    surface: Geometry,
    pressers: Geometry | Sequence[Geometry],
    min_surface_clearance_m: NonNegative = 0.001,
    presser_clearance_m: NonNegative = 0.0005,
    band_falloff_m: Positive = 0.015,
    thickness_compress: UnitInterval = 0.5,
    shoulder_bulge: NonNegative = 0.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Press hair in where a headband, hat, ribbon or strap sits on it.

    Press directed curves inward toward an impenetrable backing `surface` beneath external `pressers`.

    Respects `min_surface_clearance_m`, compresses `curve_thickness` smoothly across the contact band by
    `thickness_compress`, optionally adds a smooth outward `shoulder_bulge` just outside the contact rim,
    preserves arc length, and transports `curve_normal` via Wang 2008 RMF.

    >>> from kata import Geometry
    >>> backing = Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    >>> presser = Geometry.polygons(
    ...     [[-1, -0.1, 0.01], [1, -0.1, 0.01], [1, 0.1, 0.01], [-1, 0.1, 0.01]], [[0, 1, 2], [0, 2, 3]]
    ... )
    >>> pts = [[0.0, 0.5 - 0.1 * i, 0.03] for i in range(11)]
    >>> g = Geometry(point={"id": list(range(11)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(10)]}, whole={"deliver": False})
    >>> out, report = curve_indent_by_collider(g, surface=backing, pressers=presser)
    >>> bool(report["indented_vertices"] > 0 and report["min_surface_clearance_m"] >= 0.0009)
    True
    """
    presser_list = [pressers] if isinstance(pressers, Geometry) else list(pressers)
    spec: dict[str, Any] = {
        "min_surface_clearance_m": min_surface_clearance_m,
        "presser_clearance_m": presser_clearance_m,
        "band_falloff_m": band_falloff_m,
        "thickness_compress": thickness_compress,
        "shoulder_bulge": shoulder_bulge,
        "pin_root": pin_root,
        "preserve_length": preserve_length,
        "transport": transport,
    }
    mesh, report = native.curve_indent_by_collider(
        packing.lines(curves),
        packing.from_geometry(surface),
        [packing.from_geometry(p) for p in presser_list],
        spec,
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_wrap_surface")
def curve_wrap_surface(  # noqa: PLR0913
    surface: Geometry,
    *,
    strands: PositiveInt = 8,
    turns: Positive = 1.5,
    samples: Annotated[int, Range(ge=4)] = 32,
    axis: Vec3 | None = None,
    origin: Vec3 | None = None,
    clearance_m: NonNegative = 0.002,
    width_m: Positive = 0.02,
    thickness_m: Positive = 0.006,
    start_latitude_deg: _Latitude = -65.0,
    end_latitude_deg: _Latitude = 70.0,
    phase_deg: Finite = 0.0,
    handedness: Finite = 1.0,
    layer_step_m: NonNegative = 0.0,
    tuck_depth_m: NonNegative = 0.0,
    tuck_u: Annotated[float, Range(gt=0, le=0.5)] = 0.18,
) -> tuple[Geometry, dict[str, Any]]:
    """Wind ribbons, straps or strands around a leg, an arm or another part.

    Wrap uniformly angularly spaced spiral/loop curves around a target manifold shell `surface`.

    Produces `in_degree <= 1` directed curves with coherent outward `curve_normal`, `curve_group`, and
    `curve_structure` tags, optional inward tip tuck (`tuck_depth_m`), and strict non-penetration above
    the target shell (`clearance_m`).

    >>> from kata import Geometry
    >>> box = Geometry.polygons(
    ...     [[-0.1, -0.1, -0.1], [0.1, -0.1, -0.1], [0.1, 0.1, -0.1], [-0.1, 0.1, -0.1],
    ...      [-0.1, -0.1, 0.1], [0.1, -0.1, 0.1], [0.1, 0.1, 0.1], [-0.1, 0.1, 0.1]],
    ...     [[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
    ...      [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]],
    ... )
    >>> wrapped, report = curve_wrap_surface(box, strands=4, turns=1.0, samples=12, tuck_depth_m=0.003)
    >>> report["strands"], bool(report["min_surface_clearance_m"] >= 0.0019), wrapped.whole["deliver"]
    (4, True, False)
    """
    spec: dict[str, Any] = {
        "strands": strands,
        "turns": turns,
        "samples": samples,
        "axis": None if axis is None else list(axis),
        "origin": None if origin is None else list(origin),
        "clearance_m": clearance_m,
        "width_m": width_m,
        "thickness_m": thickness_m,
        "start_latitude_deg": start_latitude_deg,
        "end_latitude_deg": end_latitude_deg,
        "phase_deg": phase_deg,
        "handedness": handedness,
        "layer_step_m": layer_step_m,
        "tuck_depth_m": tuck_depth_m,
        "tuck_u": tuck_u,
    }
    mesh, report = native.curve_wrap_surface(packing.from_geometry(surface), spec)
    return packing.to_geometry(mesh, {"deliver": False}), report


@register(id="curve_knot")
def curve_knot(  # noqa: PLR0913
    *,
    pattern: Literal["rosette", "figure_eight", "torus_coil", "folded_bun"] = "rosette",
    center: Vec3 = (0.0, 0.0, 0.0),
    axis: Vec3 | None = None,
    up: Vec3 | None = None,
    radius_m: Positive = 0.04,
    lobes: PositiveInt = 3,
    layers: PositiveInt = 1,
    turns: Positive = 1.0,
    samples: Annotated[int, Range(ge=8)] = 32,
    width_m: Positive = 0.02,
    thickness_m: Positive = 0.006,
    tuck_center: Annotated[float, Range(ge=0, le=0.9)] = 0.35,
    overlap_lift_m: NonNegative = 0.004,
    ribbon_roll_deg: _BankAngle = 20.0,
    tilt_deg: Annotated[float, Range(ge=-60, le=60)] = 0.0,
    surface: Geometry | None = None,
    seat_offset_m: NonNegative = 0.0,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Make a ribbon bow, a rosette, a knot or a hair bun from curves.

    Generate parametric folded-loop, rosette, figure-eight, torus-coil, or bun directed-tree curves.

    Produces clean `in_degree <= 1` ribbon curve bundles with coherent outward `curve_normal`, banked
    `curve_twist`, crest-weighted `curve_width` / `curve_thickness`, and `curve_group` / `curve_structure` /
    `curve_member` tags ready for any curve sweeper. When `surface` is provided, the knot conforms onto the
    backing mesh normal frame (auto-aligning `axis` when omitted) with non-penetrating clearance `seat_offset_m`.
    Set `mirror=True` to emit a bilaterally reflected twin pair tagged with `region/knot.L` and `region/knot.R`.

    >>> out, report = curve_knot(pattern="rosette", lobes=4, layers=2, radius_m=0.035, samples=24)
    >>> report["strands"], report["layers"], out.whole["deliver"]
    (8, 2, False)
    """
    spec: dict[str, Any] = {
        "pattern": pattern,
        "center": list(center),
        "axis": None if axis is None else list(axis),
        "up": None if up is None else list(up),
        "radius_m": radius_m,
        "lobes": lobes,
        "layers": layers,
        "turns": turns,
        "samples": samples,
        "width_m": width_m,
        "thickness_m": thickness_m,
        "tuck_center": tuck_center,
        "overlap_lift_m": overlap_lift_m,
        "ribbon_roll_deg": ribbon_roll_deg,
        "tilt_deg": tilt_deg,
        "seat_offset_m": seat_offset_m,
        "mirror": mirror,
    }
    mesh, report = native.curve_knot(
        spec,
        surface=None if surface is None else packing.from_geometry(surface),
    )
    return packing.to_geometry(mesh, {"deliver": False}), report


@register(id="interpolate_guides", point_sources=points_from("roots"))
def interpolate_guides(  # noqa: PLR0913
    guides: Geometry,
    roots: Geometry,
    surface: Geometry,
    *,
    group_attr: str | None = None,
    k: PositiveInt = 3,
    length_jitter: Annotated[float, Range(ge=0, lt=1)] = 0.0,
    seed: UInt64 = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Fill in many hair strands between a few guide curves.

    Interpolate guide curves onto scattered `roots` via group-isolated kNN in local surface tangent frames.

    Never bridges across different `group_attr` partitions. Writes `point["guide_index"]` (`int32`),
    `point["guide_weight"]` (`float32`), `point["curve_u"]` (`float32`), and propagates `group_attr`
    and `curve_root_uv` so downstream `curve.clump` consumes them directly.

    >>> from kata import Geometry
    >>> surf = Geometry.polygons([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], [[0, 2, 1], [0, 3, 2]])
    >>> g = Geometry(point={"id": [0, 1, 2], "position": [[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]]},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> roots = Geometry(point={"id": [0, 1], "position": [[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]]},
    ...                  whole={"deliver": False})
    >>> out, report = interpolate_guides(g, roots, surf, k=1)
    >>> report["output_curves"], "guide_index" in out.point, "guide_weight" in out.point
    (2, True, True)
    """
    spec: dict[str, Any] = {
        "group_attr": group_attr,
        "k": k,
        "length_jitter": length_jitter,
        "seed": seed,
    }
    mesh, report = native.curve_interpolate_guides(
        packing.lines(guides),
        packing.lines(roots),
        packing.from_geometry(surface),
        spec,
    )
    return packing.to_geometry(mesh, _curve_whole(guides)), report


_DEFAULT_CLUMP_PROFILE: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.35, 0.45),
    (0.85, 0.85),
    (1.0, 0.98),
)


@register(id="clump", point_sources=points_from("curves"))
def clump(  # noqa: PLR0913
    curves: Geometry,
    *,
    clump_guides: Geometry | None = None,
    clump_count: PositiveInt | None = None,
    clump_profile: Sequence[tuple[float, float]] | None = None,
    twist_deg: Finite = 0.0,
    crossover_rate: UnitInterval = 0.0,
    group_attr: str | None = None,
    preserve_length: bool = True,
    seed: UInt64 = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Clump hair strands into tufts that meet at the tips, at several levels.

    Apply generic multi-level hierarchical curve clumping with profile ramp, twist, and group isolation.

    Pulls each curve toward its assigned clump center along `clump_profile` (`[(u, weight), ...]`,
    defaulting to `[(0.0, 0.0), (0.35, 0.45), (0.85, 0.85), (1.0, 0.98)]` so roots remain pinned).
    When `clump_guides` is omitted, deterministically selects `clump_count` sparse subset centers per
    `group_attr` partition. `crossover_rate` reassigns a fraction of strands to their second-nearest
    center strictly within the same `group_attr` partition (zero crossover across group boundaries).

    >>> from kata import Geometry
    >>> pts = [[-0.05, 1.0, 0.0], [-0.05, 0.5, 0.0], [-0.05, 0.0, 0.0],
    ...        [0.05, 1.0, 0.0], [0.05, 0.5, 0.0], [0.05, 0.0, 0.0]]
    >>> g = Geometry(point={"id": list(range(6)), "position": pts},
    ...              edge={"point": [[0, 1], [1, 2], [3, 4], [4, 5]]}, whole={"deliver": False})
    >>> out, report = clump(g, clump_count=1, seed=0)
    >>> report["clump_guides"], out.point["position"][0].tolist()
    (1, [-0.05000000074505806, 1.0, 0.0])
    """
    profile = _DEFAULT_CLUMP_PROFILE if clump_profile is None else clump_profile
    spec: dict[str, Any] = {
        "clump_count": clump_count,
        "clump_profile": [[float(u), float(w)] for u, w in profile],
        "twist_deg": twist_deg,
        "crossover_rate": crossover_rate,
        "group_attr": group_attr,
        "preserve_length": preserve_length,
        "seed": seed,
    }
    packed_guides = None if clump_guides is None else packing.lines(clump_guides)
    mesh, report = native.curve_clump(packing.lines(curves), spec, clump_guides=packed_guides)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


_DEFAULT_ALIGN_PROFILE: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (0.35, 1.0),
    (0.6, 0.3),
    (1.0, 0.0),
)


@register(id="align_normal", point_sources=points_from("curves"))
def align_normal(  # noqa: PLR0913
    curves: Geometry,
    surface: Geometry,
    *,
    align_profile: Sequence[tuple[float, float]] | None = None,
    outer_shell: Geometry | None = None,
    min_inner_clearance_m: NonNegative | None = None,
    max_outer_clearance_m: NonNegative | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Turn hair strands to face away from the head, flat at the root and free towards the tip.

    Align `point["curve_normal"]` to `surface` outward normals blended along `curve_u` into Wang 2008 RMF.

    Uses BVH closest-point queries against `surface`, blending strongly near the root (`align_profile`
    defaults to `[(0.0, 1.0), (0.35, 1.0), (0.6, 0.3), (1.0, 0.0)]`) and relaxing smoothly into RMF
    parallel transport along the free tip. Optionally clamps non-root vertices inside the nested-shell
    corridor bounded by `min_inner_clearance_m` outside `surface` and `max_outer_clearance_m` inward
    from an enclosing outer canopy `outer_shell` (or outward ceiling above `surface` when `outer_shell`
    is omitted); roots are never pulled off `surface` by `outer_shell`.

    >>> from kata import Geometry
    >>> surf = Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    >>> g = Geometry(point={"id": [0, 1, 2], "position": [[0, 0.5, 0.01], [0, 0, 0.01], [0, -0.5, 0.01]],
    ...                     "curve_normal": [[1, 0, 0], [1, 0, 0], [1, 0, 0]]},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> out, report = align_normal(g, surf)
    >>> round(float(out.point["curve_normal"][0, 2]), 3), bool(report["mean_root_alignment_dot"] > 0.99)
    (1.0, True)
    """
    profile = _DEFAULT_ALIGN_PROFILE if align_profile is None else align_profile
    spec: dict[str, Any] = {
        "align_profile": [[float(u), float(w)] for u, w in profile],
        "min_inner_clearance_m": min_inner_clearance_m,
        "max_outer_clearance_m": max_outer_clearance_m,
    }
    packed_outer = None if outer_shell is None else packing.from_geometry(outer_shell)
    mesh, report = native.curve_align_normal(
        packing.lines(curves),
        packing.from_geometry(surface),
        spec,
        outer_shell=packed_outer,
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report
