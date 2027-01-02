"""Build surfaces from rows, sections, sweeps or panels; fit cages and curves to a reference; cut and measure."""

import itertools
import math
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, Required, SupportsIndex, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.arguments import (
    ABOVE_ZERO,
    AT_LEAST_ZERO,
    UNIT,
    Constraint,
    Finite,
    Length,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UInt64,
    UnitInterval,
    Vec3,
    integer,
    real,
)
from kata.core.value import Data, Geometry, Skeleton, public_report
from kata.geometry import curve_schema
from kata.kernels import lift as lift_kernel
from kata.kernels import measure_rows, native, row_coverage, strands
from kata.kernels import normals as normals_kernel
from kata.kernels import rows as row_kernel
from kata.kernels.garment import borders
from kata.kernels.mesh import hem
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh.topology import welded_maximum
from kata.kernels.native import surface as native_surface
from kata.kernels.native import texture as native_texture

# Width of a drawn curve, in lengths of it or in edges of the cage it shapes, and how many colours tell curves apart.
_DRAWN_WIDTH = 0.008
_FITTED_WIDTH = 0.12
# Where the colours of a fit are full: edges of the cage from any curve, edges off the target, and tolerances from its
# own curve. A curve that is met still differs from the surface.
_LOOSE_EDGES = 6
_OFF_EDGES = 0.2
# Part of its own reach across x = 0 within which a point of a line or curve counts as in the middle.
_ON_MIDDLE = 1e-3
_MISSED = 2.0
_MET = 0.15
_DRAWN_GROUPS = 1 << 16
_MIN_SECTIONS = 2
_MIN_CLOSED_COLUMNS = 3
_SUBD_LEVEL = 2
_TILT_DEG = 8.0
# Lean of a face from its corner normal that counts as none.
_LEAST_LEAN_DEG = 0.2
# Share of its width by which a strip may lie on its own mirror image.
_MOSTLY = 0.5

_Vec2 = Annotated[Sequence[Finite], Length(2)]
_Vec4 = Annotated[Sequence[Finite], Length(4)]
_Support = Annotated[Sequence[Finite], Length(6)]
_FieldConstraints = Sequence[tuple[Vec3, Vec3]]
_POSITIONS = Constraint(items=Constraint(size=3, items=Constraint(float)))

# The argument checker accepts NumPy arrays, which do not implement typing.Sequence.
if TYPE_CHECKING:
    _Points = ArrayLike
else:
    _Points = Sequence[Vec3]
_Tangents = Annotated[_Points, Length(2)]


class CurveSpec(TypedDict, total=False):
    order: Required[Sequence[str]]
    controls: Required[Mapping[str, Vec3]]
    tangents: _Tangents | None
    closed: bool
    linear: bool


@query(id="curve_fit")
def curve_fit(
    points: _Points | Mapping[str, _Points],
    controls: Sequence[str] | str | Mapping[str, Sequence[str] | str] | None = None,
    *,
    closed: bool | Mapping[str, bool] = False,
    tangents: _Tangents | None = None,
    tolerance_m: Positive | None = None,
) -> dict[str, Any]:
    """Fit smooth curves to one or many rows of 3D points within a tolerance, even on long pleats.

    For several lines, give `points={name: row}`. Each name supplies the control prefix unless you give
    `controls={name: prefix_or_names}`. Results are keyed by the same names. Give them straight to
    `curve_sample` to see each fitted line at its own observation parameters. Use `closed=True`
    for all loops or `closed={"waist": True}` to close only selected lines. Omitted lines stay open.
    Each line has its own control namespace. Matching control names alone do not join curves.

    Fit named cubic controls to ordered XYZ points. Omit the repeated endpoint for a periodic fit.

    Give one name for all `controls` to get as few as keep the curve within `tolerance_m` (0.00015) of the points and
    of a smooth line through them. "a" gives "a.0", "a.1", ... The search tries up to 100 controls, spacing them
    by length, turn and input order. If needed, it samples short spans more densely.
    Check `warnings` for a tolerance it could not reach.
    A list of names gives that many, evenly spaced, and looks at the points only.
    An open curve passes its `controls`, but a closed one stays inside them, so a ring written as its controls comes out
    smaller. Fit places here, or give them to `subd_fit` as `points`.
    `tangents` are the directions in which an open curve leaves its first point and arrives at its last, of any length.
    The result includes the curve, observation parameters t, RMS and maximum errors in metres, and the worst observation
    index.
    To draw a line on a surface from a few points, use `curve_trace`; to read one off a cage, `subd_curves`.

    >>> fit = curve_fit([[0,0,0], [1,0,0]], ["a", "b"])
    >>> fit["max_m"] < 1e-8
    True
    >>> curve_fit([[0, 0, 0], [0.5, 0, 0], [1, 0, 0]], "a")["curve"]["order"]
    ['a.0', 'a.1']
    """
    if isinstance(points, Mapping):
        if controls is not None and (not isinstance(controls, Mapping) or controls.keys() != points.keys()):
            msg = f"controls must match the names in points {list(points)}. Omit controls to use the line names"
            raise ValueError(msg)
        if isinstance(closed, Mapping) and (unknown := closed.keys() - points.keys()):
            msg = f"closed names unknown lines {sorted(unknown)}. Choose from {list(points)}"
            raise ValueError(msg)
        reports = {}
        for name, row in points.items():
            loop = closed.get(name, False) if isinstance(closed, Mapping) else closed
            names = name if controls is None else controls[name]
            try:
                reports[name] = public_report(native.curve_fit(row, names, loop, tangents, tolerance_m))
            except (TypeError, ValueError) as exc:
                msg = f"curve_fit[{name!r}]: {exc}"
                raise type(exc)(msg) from exc
        return reports
    if isinstance(closed, Mapping):
        msg = "give closed as a bool for one line"
        raise TypeError(msg)
    if controls is None or isinstance(controls, Mapping):
        msg = 'give a control name or a sequence of names for one line, e.g. curve_fit(points, "hem")'
        raise ValueError(msg)
    return public_report(native.curve_fit(points, controls, closed, tangents, tolerance_m))


def _shares(
    normals: NDArray[np.float32],
    face_normals: NDArray[np.float64],
    triangles: NDArray[np.float64],
    groups: NDArray[np.intp],
) -> NDArray[np.float64]:
    """How much each corner of a triangle weighs in the normal it shares, given the normals of equal shares.

    With equal shares a large flat face leans at a fold it has with a narrow strip, and dips over its whole width to
    meet that slope. A face with a corner that does not lean is flat, and may lean at the others only as far as suits
    the smallest face there. The flattest corner counts most, as in the harmonic mean that keeps monotone curves from
    overshooting (Fritsch and Butland, "A Method for Constructing Local Monotone Piecewise Cubic Interpolants", 1984).
    Faces that lean alike at all corners, as round a tube, and faces of one size keep equal shares.
    """
    cross = np.linalg.norm(np.cross(normals, face_normals), axis=1)
    lean = np.arctan2(cross, (normals * face_normals).sum(1)).reshape(-1, 3) + math.radians(_LEAST_LEAN_DEG)
    whole = 3 / (1 / lean).sum(1, keepdims=True)
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None]
    area[area == 0] = np.inf
    smallest = np.full(groups.max(initial=0) + 1, np.inf)
    np.minimum.at(smallest, groups, area)
    # Squared, or the dip would still grow with the size of the flat face.
    size = (smallest[groups] / area) ** 2
    shares: NDArray[np.float64] = 1 / (whole + np.maximum(lean - whole, 0) * size)
    return shares


@query(id="round_facets")
def round_facets(
    geometry: Geometry, *, angle_deg: Annotated[float, Range(ge=0, le=180)] = 60.0
) -> tuple[Geometry, dict[str, Any]]:
    """Turn a low-poly model into the smooth shape its shading suggests, to look at it and measure it as a reference.

    For looking at a reference and measuring it: a game model is flat faces that only look round, and a line measured
    on it as it is picks up the flats and corners. A query and no step, since a reference has no place in a recipe.
    Edges that turn by more than `angle_deg` stay sharp. The normals are worked out from the points, since those stored
    in game models are often edited. A large flat face stays flat beside a fold where narrower rows take the turn. It
    does not if it is one row wide with a fold on both sides, or if the fold has faces of one size: that is taken for a
    round shape, which at 50 degrees dips by a twentieth of the width of the face. A border point that nearly meets a
    point of another part, within a hundredth of the edges there, becomes one with it; join parts further apart first,
    with `mesh.combine(weld_tolerance_m=...)`. Face columns such as `region/*` carry over; points are new, without UVs
    or weights. The report has `moved_m`, the largest distance from a point of the input to the result, `moved_point`,
    the stable ID of that point, `joined`, how many points moved to one of another part, and `faces`.
    See also: `curve_trace`, `surface_section`, `skin.closest_points`, which measure on the result.

    >>> import math
    >>> from kata.algorithms.surface import subd_cage
    >>> ring = [(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)]
    >>> tube = subd_cage([[[x, y, z] for x, y in ring] for z in (0, 1, 2)], closed=True)
    >>> smooth, report = round_facets(tube)
    >>> min(math.hypot(x, y) for x, y, _ in smooth.point["position"]) > 0.98, report["faces"]
    (True, [16, 512])
    """
    triangles = packing.triangles(geometry)
    given = geometry.point["position"]
    first = native.joined_borders(given, triangles)
    positions = given[first]
    corners = triangles.ravel().astype(np.intp)
    data = normals_kernel.polygon_corner_data(positions.astype(np.float64), corners, np.full(len(triangles), 3))
    groups = normals_kernel.position_groups(positions)[corners]
    least_dot = math.cos(math.radians(angle_deg))
    normals = normals_kernel.crease_corner_normals(data, groups, least_dot)
    shares = _shares(normals, data.face_normal, positions[triangles].astype(np.float64), groups.reshape(-1, 3))
    weighted = data.weighted * shares.reshape(-1, 1)
    normals = normals_kernel.crease_corner_normals(replace(data, weighted=weighted), groups, least_dot)
    points, small = native.round_facets(positions, triangles, normals)
    parents = np.repeat(packing.triangle_faces(geometry), len(small) // max(len(triangles), 1))
    result = Geometry.polygons(points, small.ravel(), 3)
    columns = {name: values[parents] for name, values in geometry.face.items() if name not in ("id", "size")}
    whole = {name: value for name, value in geometry.whole.items() if name != "landmarks"}
    result = result.replace(face=columns, whole=whole)
    used = np.unique(corners)
    moved = native.closest_points({"positions": points, "indices": small}, given[used], np.arange(len(small)))[
        "distance"
    ]
    worst = int(np.argmax(moved))
    return result, {
        "moved_m": float(moved[worst]),
        "moved_point": int(geometry.point["id"][used[worst]]),
        "joined": int(np.any(positions != given, axis=1).sum()),
        "faces": [len(geometry.face["size"]), len(small)],
    }


def _line_drawing(name: str, points: NDArray[Any], normals: NDArray[Any], length_m: float, *, closed: bool) -> Geometry:
    # Half a width above the surface, so that the ribbon is not cut by it.
    width = length_m * _DRAWN_WIDTH
    count = len(points)
    rows = np.arange(count, dtype=np.uint32)
    edges = np.stack((rows, np.roll(rows, -1)), axis=1)
    return Geometry(
        point={
            "id": np.arange(count, dtype=np.uint64),
            "position": points + normals * (width / 2),
            "curve_width": np.full(count, width, dtype=np.float32),
            "curve_group": np.full(count, zlib.crc32(name.encode()) % _DRAWN_GROUPS, dtype=np.int32),
        },
        edge={"point": edges if closed else edges[:-1]},
        whole={"deliver": False},
    )


def _mirrored_name(name: str) -> str:
    swapped = mesh_mirror.swap_side_name(name)
    return f"{name}.mirror" if swapped == name else swapped


def _mirrored_curve(curve: Mapping[str, Any], name: str, other: str) -> dict[str, Any]:
    def renamed(control: str) -> str:
        return other + control.removeprefix(name) if control.startswith(name) else control

    controls = {renamed(key): [-x, y, z] for key, (x, y, z) in curve["controls"].items()}
    mirrored = {**curve, "order": [renamed(key) for key in curve["order"]], "controls": controls}
    if "tangents" in curve:
        mirrored["tangents"] = [[-x, y, z] for x, y, z in curve["tangents"]]
    return mirrored


def _curve_drawing(
    name: str,
    curve_entry: dict[str, Any],
    ribbon: tuple[NDArray[np.float32], NDArray[np.float32], float],
    *,
    closed: bool,
    mirror_copy: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Geometry]]:
    dense_f32, normals_f32, length_m = ribbon
    curves: dict[str, dict[str, Any]] = {name: curve_entry}
    drawing: dict[str, Geometry] = {name: _line_drawing(name, dense_f32, normals_f32, length_m, closed=closed)}
    if mirror_copy:
        other = _mirrored_name(name)
        mirrored_entry: dict[str, Any] = {"curve": _mirrored_curve(curve_entry["curve"], name, other)}
        if "start" in curve_entry:
            mirrored_entry["start"] = _mirrored_curve(curve_entry["start"], name, other)
        curves[other] = mirrored_entry
        flip = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
        drawing[other] = _line_drawing(other, dense_f32 * flip, normals_f32 * flip, length_m, closed=closed)
    return curves, drawing


@query(id="curve_trace")
def curve_trace(  # noqa: PLR0913
    surface: Geometry,
    points: _Points,
    name: str,
    *,
    follow: Literal["groove", "ridge"] | None = None,
    closed: bool = False,
    mirror: bool = False,
    reach_m: Positive | None = None,
    tolerance_m: Positive | None = None,
) -> dict[str, Any]:
    """Draw a smooth curve or line on a surface through a few picked points, and say how well it lies there.

    Look at a `kata.render` of the surface with `look={"grid": True}` and take places on it with `Picture.points_at`,
    more of them where the line bends: with `edge=True` for a rim or an outline, which needs no `follow`. On a
    low-poly reference trace on `round_facets(reference)[0]`, or the line follows its flat faces.

    Without `follow` the line passes through the points. With `follow` they only show the way: the line slides sideways
    to the place where the surface folds in most ("groove") or out most ("ridge"), within about `reach_m`, by default
    half the mean distance between points. Turns are measured over half of `reach_m` to both sides, so pick closer
    together, or lower it, for a fine line.
    A wide, gentle ridge or groove has no clear line: there the result is smooth, but its place says little. Leave
    `follow` out where you know better where the line belongs.
    `closed` returns to the first point. `mirror` is for a surface mirrored across x = 0: pick one side, and the other
    comes along, named by swapping `L` and `R` in `name` or else with `.mirror` after it. An end on x = 0, or a little
    past it, meets its mirror image there without a corner.

    The result has:

    - `curves`: `{name: {"curve": ...}}`, ready for `subd_fit(cage, settings={"curves": ...})`. The controls are as few
      as keep within `tolerance_m` (0.00015) of the line, closer together where it turns, and named "name.0", ...
      A line traced on the cage itself is the `start` there of the one traced on the reference.
    - `drawing`: `{name: Geometry}` to see it on the surface: `kata.render({"ref": surface, **drawing}, camera,
      look={"shader": "polygroup", "attribute": "curve_group"})` colours it by its name over a grey surface.
    - `picks`: for each point `off_surface_m`, how far it was from the surface, `moved_m`, how far the line passes from
      it, `s_m`, where along the line, and `across_deg`, how much the surface turns across the line there, over half of
      `reach_m` to both sides: positive on a ridge, negative in a groove, near 0 on plain surface, None at an open
      border.
    - `length_m`, `reach_m`, `off_surface_m`, the most the curve is off the surface, and `worst`, the control there.
    - `warnings`: places to look at. A line can lie well and still be the wrong one, such as a material seam taken for
      a groove: compare `across_deg` along it and look at the drawing from two sides.

    See also: `round_facets`, `curve_fit`, `subd_fit`, `surface_section`.

    >>> from kata.algorithms.surface import subd_cage
    >>> valley = subd_cage([[[x / 10, y / 10, abs(x - 3) / 10] for x in range(9)] for y in range(9)])
    >>> line = curve_trace(valley, [[0.32, 0.1, 0.02], [0.28, 0.4, 0.02], [0.32, 0.7, 0.02]], "fold", follow="groove")
    >>> curve = line["curves"]["fold"]["curve"]
    >>> all(abs(x - 0.3) < 0.01 for x, _, _ in curve["controls"].values())
    True
    >>> line["picks"][1]["across_deg"] < -80, line["warnings"]
    (True, [])
    """
    if not isinstance(name, str) or not name:
        message = "name must be a nonempty string; the curve and its controls are called by it"
        raise ValueError(message)
    spec = {
        "points": points,
        "name": name,
        "follow": follow,
        "closed": closed,
        "mirror": mirror,
        "reach_m": reach_m,
        "tolerance_m": tolerance_m,
    }
    curve, line, normals, flat, report = native.curve_trace(packing.surface(surface), spec)
    curves, drawing = _curve_drawing(
        name, {"curve": curve}, (line, normals, report["length_m"]), closed=closed, mirror_copy=mirror and not flat
    )
    return {"curves": curves, "drawing": drawing, **report}


_LIFT_NORM_EPS = 1e-12


def _unwrap_data(value: Any) -> Any:
    return value.to_plain() if isinstance(value, Data) else value


def _lift_surface_input(surface: Geometry) -> lift_kernel.SurfaceInput:
    if not isinstance(surface, Geometry) or len(surface.face.get("size", ())) == 0:
        message = "surface must be a polygon Geometry with at least one face"
        raise ValueError(message)
    pos_f32 = np.asarray(surface.point["position"], dtype=np.float32)
    tris_u32 = np.asarray(packing.triangles(surface), dtype=np.uint32)
    weld = np.asarray(native.position_remap(pos_f32), dtype=np.intp)
    return lift_kernel.SurfaceInput(
        positions=pos_f32.astype(np.float64),
        triangles=tris_u32.astype(np.intp),
        weld=weld,
        cast_rays=lambda origins, dirs: native.ray_hits(pos_f32, tris_u32, origins, dirs, all_hits=False),
    )


def _interpolate_ribbon_normals(
    draft_normals: NDArray[np.float64] | None,
    station_t: Sequence[float],
    samples: Sequence[Mapping[str, Any]],
    *,
    closed: bool,
) -> NDArray[np.float32]:
    if draft_normals is None:
        return np.zeros((len(samples), 3), dtype=np.float32)
    u_dst = [sample["t"] for sample in samples]
    interp = np.column_stack([np.interp(u_dst, station_t, n, period=1.0 if closed else None) for n in draft_normals.T])
    norms = np.linalg.norm(interp, axis=1, keepdims=True)
    unit = np.where(norms > _LIFT_NORM_EPS, interp / np.maximum(norms, _LIFT_NORM_EPS), 0.0)
    return unit.astype(np.float32)


def _validate_lift_args(
    views: Sequence[Mapping[str, Any]],
    name: str,
    priors: tuple[Any, Geometry | None, float, bool],
) -> None:
    plane, surface, offset_m, silhouette = priors
    if not isinstance(name, str) or not name:
        message = "name must be a nonempty string; the curve and its controls are called by it"
        raise ValueError(message)
    if plane is not None and surface is not None:
        message = "give at most one of plane or surface"
        raise ValueError(message)
    if silhouette and surface is None:
        message = "silhouette=True requires surface"
        raise ValueError(message)
    if silhouette and offset_m != 0.0:
        message = "offset_m cannot be combined with silhouette=True"
        raise ValueError(message)
    if surface is None and offset_m != 0.0:
        message = "offset_m requires surface"
        raise ValueError(message)
    if isinstance(views, str | bytes) or not isinstance(views, Sequence):
        message = "views must be a nonempty sequence of view mappings"
        raise TypeError(message)
    if silhouette and len(views) != 1:
        message = "silhouette=True requires a single view"
        raise ValueError(message)


def _dispatch_lift(
    parsed_views: Sequence[lift_kernel.ParsedView],
    plane_spec: lift_kernel.PlaneSpec | None,
    surf_in: lift_kernel.SurfaceInput | None,
    options: tuple[str, float, bool, bool],
) -> tuple[str, lift_kernel.LiftDraft]:
    pairing, offset, silhouette, closed = options
    if len(parsed_views) == 1:
        if plane_spec is not None:
            return "plane", lift_kernel.lift_plane(parsed_views[0], plane_spec)
        if surf_in is None:
            message = "a single view requires plane or surface to determine depth, or give at least two views"
            raise ValueError(message)
        if silhouette:
            return "silhouette", lift_kernel.lift_silhouette(parsed_views[0], surf_in, closed=closed)
        return "surface", lift_kernel.lift_surface(parsed_views[0], surf_in, offset_m=offset, closed=closed)
    lift = lift_kernel.lift_paired if pairing == "paired" else lift_kernel.lift_epipolar
    return pairing, lift(parsed_views, plane_spec=plane_spec, surface=surf_in, offset_m=offset, closed=closed)


def _fit_lifted_curve(
    points: NDArray[np.float64],
    name: str,
    views: Sequence[lift_kernel.ParsedView],
    *,
    closed: bool,
    tolerance_m: float | None,
) -> dict[str, Any]:
    lift_kernel.check_depth(views, points)
    fit = native.curve_fit(points, name, closed, None, tolerance_m)
    if any(not v.plane.parallel for v in views):
        curve = fit["curve"]
        # Native Path places its control knots uniformly in t, not in arc length.
        knots = np.linspace(0.0, 1.0, len(curve["order"]) + int(closed))
        stations = np.asarray(fit["t"], dtype=np.float64)
        if any(not v.valid.all() for v in views):
            knots = np.union1d(knots, stations)
        samples = native.curve_sample(curve, None, None, knots.tolist(), None)["samples"]
        lift_kernel.check_fitted_depth(
            views, stations, knots, np.array([s["point"] for s in samples]), np.array([s["d1"] for s in samples])
        )
    return fit


@query(id="curve_lift")
def curve_lift(  # noqa: PLR0913
    views: Sequence[Mapping[str, Any]],
    name: str,
    *,
    pairing: Literal["epipolar", "paired"] = "epipolar",
    plane: Literal["x=0", "y=0", "z=0"] | Mapping[str, Any] | None = None,
    surface: Geometry | None = None,
    offset_m: Finite = 0.0,
    silhouette: bool = False,
    closed: bool = False,
    mirror: bool = False,
    tolerance_m: Positive | None = None,
) -> dict[str, Any]:
    """Turn lines drawn on reference images, from the front or several views, into a 3D curve.

    Lift 2D polylines from one or more calibrated views into a named 3D cubic curve with geometric diagnostics.

    Each entry in `views` is a mapping with `"camera"` (a camera dict or `Data`) and either `"mm"` (`(right, up)`
    millimetres on the camera's `look_at` plane) or `"px"` + `"size": (width, height)`, plus optional `"weight"` and
    `"anchors": {idx: label}`.

    Choose how to determine depth from the observations.

    - For one view, `plane` intersects rays with `"x=0"`, `"y=0"`, `"z=0"`, or `{"origin": ..., "normal": ...}`.
      Rays meeting the plane at less than 15 degrees are refused.
    - For one view, `surface` casts rays onto the mesh and adds `offset_m` along its normals. Misses and
      grazing angles below 15 degrees are reported.
    - Add `silhouette=True` to pair the drawing with the visible outline of `surface`. This lifts the target to
      the outline's depth and returns `{"curve": ..., "start": ...}` for
      `subd_fit(..., settings={"curves": result["curves"]})`.
    - With multiple views, `"paired"` solves weighted least squares on corresponding rays. Give equal-length
      lists with `None` for occlusions. A station seen once takes depth from the prior or neighboring triangulated
      stations, with a warning. The default `"epipolar"` matches curves of unequal lengths in order, using shared
      anchor labels to constrain correspondence, then refines a cubic B-spline against all views.

    Without a prior, triangulation needs an angle of at least 25 degrees. A plane constrains the solution.
    A surface supplies depth plus `offset_m` where triangulation is unreliable. In epipolar mode, rays from the
    highest-weight view must hit the surface along each shallow span. Warnings locate these spans by arc fraction
    `u`. All views contribute to diagnostics. A fitted span that crosses behind an observing camera is refused.

    `points` and `length_m` are in metres. Inspect `drawing` over the source images. With `mirror=True`, a curve
    off the midline has a second copy across x = 0. Check `warnings`, `uncertain_spans`, `min_triangulation_deg`
    and `epipolar_miss_mm` for unreliable depth. `reprojection_mm` measures distance to the observed sight lines
    and includes pixel errors where `size` is known. Omit the repeated endpoint for `closed=True`.

    See also: `curve_fit`, `curve_trace`, `subd_fit`, `kata.image_camera`.

    >>> import kata
    >>> side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.2)
    >>> lifted = curve_lift([{"camera": side, "mm": [(0.0, 0.0), (-20.0, 40.0)]}], "profile", plane="x=0")
    >>> round(lifted["points"][1][0], 6), round(lifted["points"][1][1], 3), round(lifted["points"][1][2], 3)
    (0.0, 0.04, 0.02)
    >>> lifted["reprojection_mm"]["max"] < 1e-3, lifted["warnings"]
    (True, [])
    """
    _validate_lift_args(views, name, (plane, surface, offset_m, silhouette))
    norm_views = [
        {**entry, "camera": _unwrap_data(entry["camera"])}
        if isinstance(entry, Mapping) and "camera" in entry
        else entry
        for entry in views
    ]
    allow_none = len(norm_views) > 1 and pairing == "paired"
    parsed_views = lift_kernel.parse_views(norm_views, allow_none=allow_none, closed=closed)
    plane_spec = lift_kernel.parse_plane(_unwrap_data(plane))
    surf_in = None if surface is None else _lift_surface_input(surface)
    mode, draft = _dispatch_lift(parsed_views, plane_spec, surf_in, (pairing, offset_m, silhouette, closed))

    points = draft.points.copy()
    start_pts = None if draft.start_points is None else draft.start_points.copy()
    reach = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    flat = mirror and float(np.abs(points[:, 0]).max()) <= _ON_MIDDLE * reach
    if flat:
        points[:, 0] = 0.0
        if start_pts is not None:
            start_pts[:, 0] = 0.0

    fit_input = lift_kernel.deduplicate_3d(points, closed=closed) if mode in {"epipolar", "silhouette"} else points
    fit = _fit_lifted_curve(fit_input, name, parsed_views, closed=closed, tolerance_m=tolerance_m)
    curve = fit["curve"]
    curve_entry: dict[str, Any] = {"curve": curve}
    fit_warnings = list(fit.get("warnings") or [])
    if start_pts is not None:
        start_fit = _fit_lifted_curve(start_pts, f"{name}.start", parsed_views, closed=closed, tolerance_m=tolerance_m)
        curve_entry["start"] = start_fit["curve"]
        fit_warnings.extend(start_fit.get("warnings") or [])

    sample_count = max(lift_kernel.RESAMPLE_COUNT, len(points))
    sampled = native.curve_sample(curve, None, sample_count, None, None)
    length_m = float(sampled["length_m"])
    dense_pts = np.asarray([sample["point"] for sample in sampled["samples"]], dtype=np.float64)
    station_pts: NDArray[np.float64] | None = None
    if mode in {"plane", "surface", "paired"}:
        st_sampled = native.curve_sample(curve, None, None, fit["t"], None)
        station_pts = np.asarray([sample["point"] for sample in st_sampled["samples"]], dtype=np.float64)

    reproj, epi_miss, min_tri, spans, warnings = lift_kernel.finalize_diagnostics(
        parsed_views,
        draft,
        (dense_pts, station_pts),
        closed=closed,
    )
    warnings.extend(fit_warnings)

    ribbon_normals = _interpolate_ribbon_normals(draft.ribbon_normals, fit["t"], sampled["samples"], closed=closed)
    curves, drawing = _curve_drawing(
        name,
        curve_entry,
        (dense_pts.astype(np.float32), ribbon_normals, length_m),
        closed=closed,
        mirror_copy=mirror and not flat,
    )
    return {
        "curves": curves,
        "points": points.tolist(),
        "drawing": drawing,
        "length_m": length_m,
        "reprojection_mm": reproj,
        "epipolar_miss_mm": epi_miss,
        "min_triangulation_deg": min_tri,
        "uncertain_spans": spans,
        "warnings": warnings,
    }


@query(id="curve_sample")
def curve_sample(
    curve: CurveSpec | Mapping[str, Any],
    *,
    count: Annotated[int, Range(ge=2, le=np.iinfo(np.uint32).max)] | None = None,
    t: Sequence[UnitInterval] | Mapping[str, Sequence[UnitInterval]] | None = None,
    s_m: Sequence[NonNegative] | Mapping[str, Sequence[NonNegative]] | None = None,
    tolerance_m: Positive | None = None,
) -> dict[str, Any]:
    """Get points along one or many curves: evenly spaced, or at given fractions or distances.

    Pass one `curve_fit` result directly to sample at its original parameters.
    For several lines, give `curve={name: curve}` and either shared settings or a mapping by name
    for `t` or `s_m`. Each value can also be a `curve_fit` result. Its own `t` is used unless overridden.
    The result maps the same names to sample reports.

    Sample a curve by `count`, normalized parameters `t` in [0, 1], or arc distances `s_m` in metres.

    Give at most one of:

    - `count`: number of evenly spaced arc-length samples. Closed curves need at least three and omit the seam endpoint.
    - `t`: sequence of normalized curve parameters in `[0, 1]`.
    - `s_m`: sequence of arc-length distances in metres in `[0, length_m]`.

    Omit all three to return the arc-length lookup table samples. `tolerance_m` controls the arc-length lookup
    chord tolerance in metres.

    Returns `{"length_m": float, "samples": list[dict]}`. Each `samples[i]` has:

    - `point`: `[x, y, z]` world position in metres.
    - `t`: normalized curve parameter in `[0, 1]`.
    - `s_m`: arc-length distance from start in metres.
    - `d1`, `d2`: first and second derivatives `[x, y, z]`.
    - `tangent`: unit tangent `[x, y, z]`, or `None` where speed is zero.
    - `curvature_per_m`: curvature in `1/m`, or `None` where speed is zero.
    - `weights`: list of `[control_name, weight]` non-zero basis weights.
    - `offset`: `[x, y, z]` curve offset vector.

    >>> line = {"order": ["a", "b"], "controls": {"a": [0, 0, 0], "b": [1, 0, 0]}, "linear": True}
    >>> out = curve_sample(line, count=3)
    >>> out["length_m"], out["samples"][1]["point"]
    (1.0, [0.5, 0.0, 0.0])
    """

    def sample(
        line: Mapping[str, Any], at: Sequence[float] | None, distances: Sequence[float] | None
    ) -> dict[str, Any]:
        if "curve" in line and count is None and at is None and distances is None:
            at = line.get("t")
        return native.curve_sample(line.get("curve", line), tolerance_m, count, at, distances)

    single = "order" in curve and not isinstance(curve["order"], Mapping)
    fit = "curve" in curve and "t" in curve and not isinstance(curve.get("t"), Mapping)
    if single or fit:
        if isinstance(t, Mapping) or isinstance(s_m, Mapping):
            msg = "named sample places need named curves"
            raise ValueError(msg)
        return sample(curve, t, s_m)
    for places in (t, s_m):
        if isinstance(places, Mapping) and places.keys() != curve.keys():
            msg = (
                f"sample places must match the curve names {list(curve)}. "
                "Give a value for every line or one sequence shared by all"
            )
            raise ValueError(msg)
    reports = {}
    for name, line in curve.items():
        if not isinstance(line, Mapping):
            msg = f"expected a curve or a fit result for {name!r}. For raw points use curve_sample(curve_fit(lines))"
            raise TypeError(msg)
        at = t[name] if isinstance(t, Mapping) else t
        distances = s_m[name] if isinstance(s_m, Mapping) else s_m
        try:
            reports[name] = sample(line, at, distances)
        except (TypeError, ValueError) as exc:
            msg = f"curve_sample[{name!r}]: {exc}"
            raise type(exc)(msg) from exc
    return reports


@query(id="surface_basis")
def surface_basis(
    u: Sequence[Finite] | int, v: Sequence[Finite], points: Sequence[_Vec2], *, support: _Support | None = None
) -> list[list[tuple[int, float]]]:
    """Get the spline weights of each control point at UV positions, for a surface of your own formula.

    Return sparse (pole index, weight) rows at UV pairs, u varying fastest. Integer u denotes a periodic pole count.

    A periodic grid needs at least three poles around the ring. Optional support
    [u_full, u_end, v_start, v_full, v_fade, v_end] tapers an open grid to zero.

    >>> rows = surface_basis([0,1], [0,1], [[0.5,0.5]])
    >>> sum(w for _, w in rows[0])
    1.0
    """
    return native.surface_basis({"u": u, "v": v, "support": support}, points)


class ReliefSpec(TypedDict, total=False):
    point: _Vec4
    mirror: bool
    curve: CurveSpec
    sigma: Positive


@query(id="surface_relief")
def surface_relief(
    features: Mapping[str, ReliefSpec | Mapping[str, Any]], points: Sequence[_Vec2]
) -> dict[str, list[float]]:
    """Get height values for bumps and ridges placed in UV space, to displace a surface with.

    Evaluate named point [u,v,width,height] and curve ridge weights at chart coordinates.

    A point accepts mirror=True across u=0. A ridge takes a planar XYZ curve and positive sigma.

    >>> surface_relief({"tip":{"point":[0,0,1,1]}}, [[0,0]])
    {'tip': [1.0]}
    """
    return native.surface_relief(features, points)


class _Section(dict[str, Any]):
    def __missing__(self, key: str) -> Any:
        message = (
            f"a section has no {key!r}, only {', '.join(self)}. Its lines are `outlines`: the first is the one at the "
            "origin or the point given as near, and the longest is max(outlines, key=lambda line: line['length_m'])"
        )
        raise KeyError(message)


class SectionPlane(TypedDict, total=False):
    origin: Required[Vec3]
    normal: Required[Vec3]
    region: str | None
    rays: Sequence[Vec3]


@query(id="surface_section")
def surface_section(
    geometry: Geometry,
    plane: SectionPlane | Mapping[str, Any],
    *,
    near: Vec3 | None = None,
    radius_m: Positive | None = None,
    connected: bool = False,
) -> dict[str, Any]:
    """Cut a mesh with a plane to get its outline at a height (cross-section), all of it or only the nearest loop.

    Give the plane's `origin` and `normal`, optionally a face `region` and `rays` from the origin.
    `outlines` lists polylines with ordered `points`, `closed` and `length_m`, nearest to the XYZ point `near`
    (by default the origin) first. Use `connected=True` for just the nearest outline, as for one finger.
    A positive `radius_m` keeps whole outlines that come that close, even if only part of a segment is in range.
    `segments` and the sorted ray distances in `radii` cover only those outlines. Each segment's `face` indexes
    packing.triangles(geometry).
    See also: `surface_rings`, which finds the planes square to a limb itself.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]])
    >>> len(surface_section(g, {"origin":[0.5,0,0], "normal":[1,0,0]}, connected=True)["segments"])
    1
    """
    query = {"plane": plane, "near": near, "radius_m": radius_m, "connected": connected}
    return _Section(native.surface_section(packing.surface(geometry), query))


@query(id="surface_rings")
def surface_rings(geometry: Geometry, along: _Points) -> dict[str, Any]:
    """Measure round a finger, a toe, an arm or a neck: one ring square across it at each place picked along it.

    `along` has two or more points one after the other along the limb, on its skin or inside, such as five places down
    the back of a finger from `Picture.points_at`. The way the limb runs and its middle come from the surface at each
    place alone, so that one ring at a root spoils no other. Only the outline at the picked place is taken, not that of
    the finger beside it. On a low-poly reference cut `round_facets(reference)[0]`.

    `rings` has for each place its `points`, in order from the picked place on and right-handed about `normal`, which
    points the way the picks run; `closed`, `length_m` round it and `center`. `warnings` names each ring that

    - is long for how thick the limb is under the pick. At the root of a finger it runs on into the palm or the next
      finger: cut it at a slant there yourself, with a normal of your own in `surface_section`, whose first outline is
      the one at the origin. On a limb that is flat, more than twice as wide as thick, or has a layer inside, such as a
      lined sleeve, the ring is right: draw it to see which;
    - may stand at a slant, because the limb is joined to something or ends too close beside it to tell how it runs. It
      then goes the shortest way round from the pick;
    - is open, or much longer or shorter than the others;

    and points that do not follow one another along the limb.
    To use a ring, `curve_trace(geometry, ring["points"], name, closed=True)`.

    >>> import math
    >>> from kata.algorithms.surface import subd_cage
    >>> ring = [(math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)]
    >>> tube = subd_cage([[[x, y, z] for x, y in ring] for z in range(9)], closed=True)
    >>> first, second = surface_rings(tube, [[1, 0, 2.5], [1, 0, 4]])["rings"]
    >>> round(second["center"][2], 2), round(second["length_m"], 1), first["closed"]
    (4.0, 6.2, True)
    """
    return native.surface_rings(packing.surface(geometry), along)


@register(id="subd_cage")
def subd_cage(rows: Sequence[Sequence[Vec3]], *, closed: bool = False) -> Geometry:
    """Make a quad mesh or cage from rows of points, open or closed to a tube.

    Build a quad cage from rows of XYZ points, optionally joining the last column to the first.

    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> cage.face["size"].tolist()
    [4]
    """
    return packing.to_geometry(native.subd_cage(rows, closed=closed))


_MIN_SHEET_COLUMNS = 2
_SHEET_WALL_NAMES = {"front", "lining", "rim"}


class SheetSection(TypedDict, total=False):
    center: Required[Vec3]
    tangent: Required[Vec3]
    spans: Required[tuple[Positive, Positive]]
    side: Vec3
    bow: Finite
    offset: Finite


class SheetFork(TypedDict):
    cuts: Sequence[PositiveInt]
    children: Sequence["SheetNode"]


class SheetNode(TypedDict, total=False):
    name: Required[str]
    rows: Sequence[Sequence[Vec3]]
    sections: Sequence[SheetSection]
    columns: Annotated[int, Range(ge=_MIN_SHEET_COLUMNS)]
    fork: SheetFork


class _SheetEntry(NamedTuple):
    rows: NDArray[np.intp]
    across: NDArray[np.float64]
    distance: float
    tangent: NDArray[np.float64]


class _SheetPatch(NamedTuple):
    name: str
    rows: NDArray[np.intp]
    across: NDArray[np.float64]
    distances: NDArray[np.float64]
    cut_points: NDArray[np.intp]
    quads: NDArray[np.intp]


def _sheet_fields(value: Mapping[str, Any], allowed: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    if value.keys() - allowed.keys():
        message = f"{label} needs an object with fields from {sorted(allowed)}"
        raise ValueError(message)
    return value


def _sheet_array(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, list | tuple) or not value:
        message = f"{label} must be a nonempty array"
        raise ValueError(message)
    return value


class _SheetSamples(NamedTuple):
    points: NDArray[np.float64]
    centers: NDArray[np.float64]
    tangent: NDArray[np.float64] | None


def _sheet_rows(
    node: Mapping[str, Any], name: str, positions: list[list[float]], entry: _SheetEntry | None
) -> _SheetSamples:
    explicit = "rows" in node
    if explicit == ("sections" in node) or ("columns" in node and (explicit or entry is not None)):
        message = f"{name} needs exactly one of rows or sections. Only a section root takes columns"
        raise ValueError(message)
    if explicit:
        points = _sheet_array(node["rows"], f"{name} rows")
        width = len(points[0]) if entry is None else len(entry.rows)
        if width < _MIN_SHEET_COLUMNS or any(len(row) != width for row in points):
            message = f"{name} rows need a consistent width of at least two, matching the inherited frontier"
            raise ValueError(message)
        xyz = np.asarray(points, dtype=np.float64)
        return _SheetSamples(xyz, xyz.mean(axis=1), None)

    if entry is None and "columns" not in node:
        message = f"{name} needs columns for its sections"
        raise ValueError(message)
    columns = node["columns"] if entry is None else len(entry.rows)
    sections = _sheet_array(node["sections"], f"{name} sections")
    inherited = None
    if entry is not None:
        row = np.asarray([positions[i] for i in entry.rows])
        inherited = [row.mean(axis=0).tolist(), entry.tangent.tolist(), (row[-1] - row[0]).tolist()]
    try:
        sampled = native_surface.sheet_sections(sections, columns, inherited)
    except ValueError as exc:
        message = f"{name} {exc}"
        raise ValueError(message) from exc
    return _SheetSamples(
        np.asarray(sampled, dtype=np.float64),
        np.asarray([section["center"] for section in sections], dtype=np.float64),
        np.asarray(sections[-1]["tangent"], dtype=np.float64),
    )


def _sheet_partition(node: Mapping[str, Any], name: str, width: int) -> tuple[list[int], Sequence[Any]]:
    if "fork" not in node:
        return [], []
    fork = _sheet_fields(node["fork"], SheetFork.__annotations__, f"{name} fork")
    cuts = list(_sheet_array(fork.get("cuts"), f"{name} cuts"))
    children = _sheet_array(fork.get("children"), f"{name} children")
    if any(c >= width - 1 for c in cuts) or cuts != sorted(set(cuts)):
        message = f"{name} cuts must be strictly increasing interior column indices"
        raise ValueError(message)
    if len(children) != len(cuts) + 1:
        message = f"{name} fork needs one child for each interval between cuts"
        raise ValueError(message)
    return cuts, children


def _check_sheet_cells(points: NDArray[np.float64], name: str) -> None:
    corners = np.stack((points[:-1, :-1], points[:-1, 1:], points[1:, 1:], points[1:, :-1]), axis=-2)
    legs = np.roll(corners, -1, axis=-2) - corners
    normals = np.cross(legs, np.roll(legs, -1, axis=-2))
    bad = np.argwhere(np.any(np.sum(normals * normals.sum(axis=-2, keepdims=True), axis=-1) <= 0, axis=-1))
    if len(bad):
        row, col = bad[0]
        message = f"{name} has a degenerate or folded cell at row {row}, column {col}"
        raise ValueError(message)


class _SheetBuilder:
    def __init__(self) -> None:
        self.positions: list[list[float]] = []
        self.patches: dict[str, _SheetPatch] = {}

    def add(self, value: Mapping[str, Any], entry: _SheetEntry | None = None) -> None:
        node = _sheet_fields(value, SheetNode.__annotations__, "sheet node")
        name = node.get("name")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name.endswith("/root")
            or name in _SHEET_WALL_NAMES
            or name in self.patches
        ):
            message = f"invalid, reserved or duplicate sheet branch name {name!r}"
            raise ValueError(message)
        points, centers, tangent = _sheet_rows(node, name, self.positions, entry)
        with np.errstate(over="ignore", invalid="ignore"):
            points = points.astype(np.float32).astype(np.float64)
        if not np.isfinite(points).all():
            message = f"{name} positions must be finite in the geometry's precision"
            raise ValueError(message)
        width = points.shape[1]
        if len(points) + (entry is not None) < _MIN_SECTIONS:
            message = f"{name} root needs at least two rows"
            raise ValueError(message)
        rows = np.arange(len(self.positions), len(self.positions) + len(points) * width).reshape(-1, width)
        self.positions.extend(points.reshape(-1, 3).tolist())
        across = np.linspace(0, 1, width)
        distance = 0.0
        if entry is not None:
            rows = np.vstack((entry.rows, rows))
            inherited = np.asarray([self.positions[i] for i in entry.rows])
            points = np.concatenate((inherited[None], points))
            centers = np.vstack((inherited.mean(axis=0), centers))
            across, distance = entry.across, entry.distance
        _check_sheet_cells(points, name)
        intervals = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        distances = distance + np.r_[0.0, np.cumsum(intervals)]
        if not np.isfinite(distances).all() or np.any(np.diff(distances) <= 0.0):
            message = f"{name} centerline distances must be finite and increase"
            raise ValueError(message)
        quads = np.stack((rows[:-1, :-1], rows[:-1, 1:], rows[1:, 1:], rows[1:, :-1]), axis=-1).reshape(-1, 4)
        cuts, children = _sheet_partition(node, name, width)
        self.patches[name] = _SheetPatch(name, rows, across, distances, rows[-1, cuts], quads)
        boundaries = [0, *cuts, width - 1]
        for i, child in enumerate(children):
            first, last = boundaries[i : i + 2]
            interval = slice(first, last + 1)
            incoming = tangent if tangent is not None else (points[-1, interval] - points[-2, interval]).mean(axis=0)
            self.add(child, _SheetEntry(rows[-1, interval], across[interval], float(distances[-1]), incoming))


def _sheet_chart(across: NDArray[np.float64], along: NDArray[np.float64]) -> NDArray[np.float32]:
    u, v = np.meshgrid(across.astype(np.float32), along.astype(np.float32))
    if np.any(np.diff(u[0]) <= 0) or np.any(np.diff(v[:, 0]) >= 0):
        message = "sheet chart coordinates collapse at geometry precision"
        raise ValueError(message)
    chart = np.stack((u, v), axis=-1)
    return np.stack((chart[:-1, :-1], chart[:-1, 1:], chart[1:, 1:], chart[1:, :-1]), axis=2).reshape(-1, 2)


def _sheet_atlas(patches: Sequence[_SheetPatch], pad: float) -> NDArray[np.float32]:
    n = len(patches)
    rectangle = np.asarray([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float64)
    rectangles = native_texture.uv_pack_boxes(
        np.tile(rectangle, (n, 1)),
        np.tile([[0, 1, 2], [0, 2, 3]], (n, 1)),
        [{"uv_start": 4 * i, "uv_end": 4 * (i + 1), "tri_start": 2 * i, "tri_end": 2 * (i + 1)} for i in range(n)],
        margin=pad,
    ).reshape(n, 4, 2)
    charts = []
    for patch, rect in zip(patches, rectangles, strict=True):
        across = np.linspace(rect[0, 0], rect[1, 0], patch.rows.shape[1])
        distance = patch.distances - patch.distances[0]
        along = rect[0, 1] + (rect[3, 1] - rect[0, 1]) * distance / distance[-1]
        charts.append(_sheet_chart(across, along))
    return np.concatenate(charts)


def _sheet_geometry(builder: _SheetBuilder, uv_pad: float) -> tuple[Geometry, dict[str, Any]]:
    patches = list(builder.patches.values())
    faces = np.concatenate([patch.quads for patch in patches])
    point_ids = np.empty(len(builder.positions), dtype=np.uint64)
    face_ids = []
    report = {}
    branch_edges: dict[str, set[tuple[int, int]]] = {}
    face_regions = {}
    seams: set[tuple[int, int]] = set()
    distance = max(patch.distances[-1] for patch in patches)
    face_cursor = 0
    for i, patch in enumerate(patches):
        name, rows, across, distances, cut_points, quads = patch
        key = f"region/{name}"
        own_points = rows[int(i > 0) :]
        point_ids[own_points] = mesh_topology.derive_part_ids(
            mesh_topology.ID_KIND_POINT, name, np.arange(own_points.size)
        ).reshape(own_points.shape)
        face_ids.append(mesh_topology.derive_part_ids(mesh_topology.ID_KIND_FACE, name, np.arange(len(quads))))
        mask = np.zeros(len(faces), dtype=bool)
        mask[face_cursor : face_cursor + len(quads)] = True
        face_regions[key] = mask
        face_cursor += len(quads)
        root = {(int(a), int(b)) for a, b in itertools.pairwise(rows[0])}
        if i > 0:
            seams.update(root)
        branch_edges[f"{key}/root"] = root
        branch_edges[key] = {
            (int(min(a, b)), int(max(a, b))) for quad in quads for a, b in itertools.pairwise([*quad, quad[0]])
        }
        report[name] = {
            "rows": len(rows),
            "columns": len(across),
            "entry_point_ids": point_ids[rows[0]].tolist(),
            "exit_point_ids": point_ids[rows[-1]].tolist(),
            "cut_point_ids": point_ids[cut_points].tolist(),
            "length_m": float(distances[-1] - distances[0]),
        }
    edges = sorted(set().union(*branch_edges.values()))
    edge = {name: [pair in group for pair in edges] for name, group in branch_edges.items()}
    geometry = Geometry.polygons(builder.positions, faces, 4, point_ids=point_ids, face_ids=np.concatenate(face_ids))
    uv = np.concatenate([_sheet_chart(patch.across, 1.0 - patch.distances / distance) for patch in patches])
    return geometry.replace(
        face=face_regions,
        edge={"point": edges, "seam": [pair in seams for pair in edges], **edge},
        corner={"uv": uv, "uv1": _sheet_atlas(patches, uv_pad)},
    ), {"branches": report}


@register(id="sheet_build")
def sheet_build(
    sheet: SheetNode, *, uv_pad: Annotated[float, Range(ge=0, lt=0.5)] = 0.005
) -> tuple[Geometry, dict[str, Any]]:
    """Build a sheet of quads that divides into branches, as a coat back with two tails, a collar or split hair.

    Nodes provide a unique `name` and either left-to-right XYZ `rows` or `sections` with
    `center`, `tangent`, `spans` (left and right in metres), and optional `side`, `bow` and
    `offset`. A section root also needs `columns` and a first `side`. A `fork` gives
    strictly increasing interior column `cuts` and one child per inclusive interval.
    Each child inherits its first row from the parent, including the exact IDs at the cuts.
    The side vector points left to right and is projected off the tangent. Missing sides
    are transported from the preceding station or inherited edge. Bow raises the center
    relative to the ends, and offset moves the whole section along the cross product of side and tangent.
    Root rows need at least two stations, and children supply at least one new station.

    `region/<name>` marks each patch's faces and edges, and `region/<name>/root` marks
    its entry edges. UV0 spans left to right with V decreasing along arc length. UV1 packs
    one rectangle per patch with `uv_pad` as the tile margin. The report lists dimensions and entry, exit and cut IDs.

    >>> cage, report = sheet_build({"name": "main", "rows": [[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]]})
    >>> cage.face["size"].tolist(), report["branches"]["main"]["columns"]
    ([4], 2)
    """
    builder = _SheetBuilder()
    builder.add(sheet)
    return _sheet_geometry(builder, uv_pad)


def _limit_sources(
    arguments: Mapping[str, Any], report: Mapping[str, Any], rows: Mapping[int, int]
) -> dict[str, set[int]]:
    if "jacobian" not in report:
        _, report = _subd_evaluate(arguments["cage"], level=report["level"], derivatives=True)
    matrix = report["jacobian"]
    offsets = matrix["offsets"]
    return {
        "cage": {
            report["controls"][matrix["indices"][entry]]
            for row in rows
            for entry in range(offsets[row], offsets[row + 1])
            if matrix["weights"][entry] != 0
        }
    }


@register(id="subd_evaluate", point_sources=_limit_sources)
def subd_evaluate(
    cage: Geometry, *, level: PositiveInt = _SUBD_LEVEL, derivatives: bool = False
) -> tuple[Geometry, dict[str, Any]]:
    """Subdivide a cage to see or use its smooth surface (Catmull-Clark limit).

    Sample the subdivision limit, optionally with its Jacobian.

    The view faces follow the cage faces in order, `size * 4 ** (level - 1)` of them for each. Smooth polygon-native
    angle-weighted `corner["normal"]` vectors are computed directly on the evaluated quad surface (welded across UV
    seams), so `matcap`, `zebra`, and `"stored"` normal shading work immediately without calling
    `shading.recompute_normals`. With `derivatives` the report has the sparse `jacobian`, which maps cage points
    directly to view points with one row per point across UV seams, and `controls`, the stable cage point ID of each of
    its columns. Named `edge["region/*"]` masks are inherited across Catmull-Clark edge splits onto the refined surface.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> view, info = subd_evaluate(cage, level=1)
    >>> info["level"], "normal" in view.corner
    (1, True)
    """
    return _subd_evaluate(cage, level=level, derivatives=derivatives)


def _subd_evaluate(cage: Geometry, *, level: int, derivatives: bool) -> tuple[Geometry, dict[str, Any]]:
    packed = packing.from_geometry(cage)
    if marks := cage.whole.get("landmarks"):
        anchors = packing.anchor_rows(cage, marks.values())
        packed["landmarks"] = {
            name: (a["face"], tuple(a["barycentric"])) for name, a in zip(marks, anchors, strict=True)
        }
    mesh, report = native.subd_evaluate(packed, level, derivatives=derivatives)
    whole = dict(cage.whole)
    if parts := whole.get("part_ids"):
        whole["part_ids"] = {
            name: {**record, "levels": [*record.get("levels", ()), level]} for name, record in parts.items()
        }
    if marks:
        # Every output polygon is a quad with two fan triangles.
        whole["landmarks"] = {
            name: {"face": int(mesh["face_ids"][row // 2]), "triangle": row % 2, "barycentric": weights}
            for name, (row, weights) in mesh["landmarks"].items()
        }
    return packing.to_geometry(mesh, whole), report


def _controls(cage: Geometry, *, respect_stiffness: bool = True) -> dict[str, Any]:
    if not respect_stiffness:
        cage = cage.replace(point={"stiffness": None})
    # Keep one native row per point even across corner seams.
    return packing.from_geometry(cage.replace(corner={name: None for name in cage.corner if name != "point"}))


def _one_side(cage: Geometry, chain: list[int]) -> list[int]:
    """The part of a line across the middle of a mirrored cage that lies on the side of positive x."""
    across = cage.point["position"][chain, 0]
    middle = float(np.abs(across).max()) * _ON_MIDDLE
    if across.min() >= -middle or across.max() <= middle:
        return chain
    if chain[0] == chain[-1]:
        # Begin a loop where it is on the other side, so that the part kept is in one piece.
        first = int(np.argmin(across))
        chain = [*chain[first:-1], *chain[: first + 1]]
    return [row for row in chain if cage.point["position"][row, 0] >= -middle]


def _on_one_side(curve: Mapping[str, Any]) -> bool:
    """Whether an open curve lies on the side of positive x."""
    if curve.get("closed"):
        return False
    across = [x for x, _, _ in curve["controls"].values()]
    return bool(min(across) >= -_ON_MIDDLE * max(map(abs, across)))


def _decimal_int(text: str) -> int | None:
    if text.isascii() and (text.isdigit() or (text.startswith("-") and len(text) > 1 and text[1:].isdigit())):
        return int(text)
    return None


_Chain = str | Sequence[int | str] | selection.Selector


def _chain_rows(cage: Geometry, given: Any, rows: Callable[[Iterable[int]], list[int]], label: str) -> list[int]:
    ids, closed = selection.chain_ids(cage, given, label=label)
    try:
        chain = rows(ids)
    except (TypeError, ValueError) as exc:
        message = f"{label}: {exc}"
        raise type(exc)(message) from exc
    return [*chain, chain[0]] if closed else chain


def _start_line(
    name: str, spec: Mapping[str, Any], cage: Geometry, rows: Callable[[Iterable[int]], list[int]], *, half: bool
) -> dict[str, Any]:
    """The line that goes to a curve, given as a chain of edges or drawn on the cage."""
    given = spec.get("start")
    label = f"curves[{name!r}]['start']"
    if isinstance(given, Mapping) and not selection.is_selector(given):
        if "controls" not in given:
            inner = "its 'curve'" if "curve" in given else "a curve with 'order' and 'controls'"
            message = f"{label} takes the curve itself: give {inner}, not all of {sorted(given)}"
            raise ValueError(message)
        return {"drawn": given}
    if given is None:
        if f"{selection.REGION_PREFIX}{name}" not in cage.edge:
            return {}
        given = name
    chain = _chain_rows(cage, given, rows, label)
    if half and (selection.has_names(given) or selection.is_selector(given)):
        chain = _one_side(cage, chain)
    return {"chain": chain}


def _goal_curve(spec: Mapping[str, Any], target: Geometry | None, label: str) -> Mapping[str, Any]:
    if "points" in spec:
        try:
            return native.curve_through(spec["points"])
        except ValueError as exc:
            message = f"{label}['points']: {exc}"
            raise ValueError(message) from exc
    if "curve" in spec:
        curve: Mapping[str, Any] = spec["curve"]
        if "controls" not in curve:
            message = f"{label}['curve'] needs 'order' and 'controls', got {sorted(curve)}"
            if "curve" in curve:
                message += "; from curve_trace give the inner one, result['curves'][name]['curve']"
            raise ValueError(message)
        return curve
    if target is None:
        message = f"{label}['target_region'] reads an edge region of target, and no target is given"
        raise ValueError(message)
    points, closed = selection.region_edge_polyline(target, spec["target_region"], label=f"{label}['target_region']")
    return curve_schema.polyline(points.tolist(), closed=closed)


def _resolve_curve_constraint(  # noqa: PLR0913
    name: str,
    spec: Any,
    cage: Geometry,
    target: Geometry | None,
    rows: Callable[[Iterable[int]], list[int]],
    *,
    mirror: bool,
) -> dict[str, Any]:
    label = f"curves[{name!r}]"
    sources = ("curve", "points", "target_region")
    if unknown := sorted(spec.keys() - SubdCurveSpec.__annotations__.keys()):
        allowed = dict.fromkeys((*sources, *SubdCurveSpec.__annotations__))
        message = f"{label} has no setting {unknown[0]!r}; it takes {', '.join(allowed)}"
        raise ValueError(message)
    given = [key for key in sources if key in spec]
    if len(given) != 1:
        message = f"{label} needs exactly one of 'curve', 'points' or 'target_region', got {sorted(spec)}"
        raise ValueError(message)
    resolved = {key: value for key, value in spec.items() if key not in {*sources, "start", "at"}}
    resolved["curve"] = curve = _goal_curve(spec, target, label)
    resolved |= _start_line(name, spec, cage, rows, half=mirror and _on_one_side(curve))
    if "at" in spec:
        at_map = spec["at"]
        if not isinstance(at_map, Mapping):
            message = f"{label}['at'] must be a mapping, got {type(at_map).__name__}"
            raise TypeError(message)
        for ctrl in at_map:
            if not isinstance(ctrl, str):
                integer(ctrl, f"{label}['at']")
        at_ids = [
            selection.single_point_id(cage, val, label=f"{label}['at'][{ctrl!r}]", allow_face_regions=True)
            for ctrl, val in at_map.items()
        ]
        resolved["at"] = dict(zip(map(str, at_map), rows(at_ids), strict=True))
    if "normals" in spec:
        resolved["normals"] = {str(control): normal for control, normal in spec["normals"].items()}
    return resolved


def _curve_constraints(
    curves: Any, cage: Geometry, target: Geometry | None, rows: Callable[[Iterable[int]], list[int]], *, mirror: bool
) -> dict[str, Any]:
    return {
        name: _resolve_curve_constraint(name, spec, cage, target, rows, mirror=mirror) for name, spec in curves.items()
    }


def _cage_rows(ids: NDArray[Any], kind: str) -> Callable[[Iterable[int]], list[int]]:
    by_id = packing.rows_by_id(ids)

    def rows(wanted: Iterable[int]) -> list[int]:
        checked, _, _ = packing.split_uint64_ids(wanted, name=f"cage {kind}")
        try:
            return [by_id[pid][-1] for pid in checked]
        except KeyError as exc:
            message = f"unknown cage {kind} ID {exc.args[0]}"
            raise ValueError(message) from exc

    return rows


def _point_goal_id(cage: Geometry, key: Any) -> int:
    label = f"points[{key!r}]"
    if isinstance(key, str):
        parsed = _decimal_int(key)
        if parsed is not None:
            return selection.single_point_id(cage, parsed, label=label)
    return selection.single_point_id(cage, key, label=label, allow_face_regions=True)


def _point_goals(
    cage: Geometry, points: Mapping[int | str, Vec3], rows: Callable[[Iterable[int]], list[int]]
) -> list[tuple[int, Vec3]]:
    keys = [_point_goal_id(cage, key) for key in points]
    return list(zip(rows(keys), points.values(), strict=True))


def _meet_constraints(meets: Any, cage: Geometry, rows: Callable[[Iterable[int]], list[int]]) -> list[dict[str, Any]]:
    allowed = SubdMeetSpec.__annotations__.keys()
    resolved: list[dict[str, Any]] = []
    for index, spec in enumerate(meets):
        label = f"meets[{index}]"
        if unknown := sorted(spec.keys() - allowed):
            message = f"{label} has no setting {unknown[0]!r}; it takes {', '.join(sorted(allowed))}"
            raise ValueError(message)
        entry = {key: value for key, value in spec.items() if value is not None or key == "mode"}
        for end in ("a", "b"):
            if end not in spec:
                message = f"{label} needs {end!r}"
                raise ValueError(message)
            entry[end] = _chain_rows(cage, spec[end], rows, f"{label}[{end!r}]")
        resolved.append(entry)
    return resolved


def _normalize_fit_regions(result: dict[str, Any]) -> None:
    if isinstance(raw_regions := result.get("regions"), Mapping):
        normalized_regions: dict[str, Any] = {}
        for raw_name, rule in raw_regions.items():
            norm_name = "unmarked" if raw_name == "unmarked" else selection.region_name(raw_name, label="regions")
            if norm_name in normalized_regions:
                message = f"regions: duplicate region {norm_name!r} (given with and without 'region/' prefix)"
                raise ValueError(message)
            clean_rule = rule
            if isinstance(rule, Mapping) and "target" in rule and rule["target"] is not None:
                norm_target = selection.region_name(rule["target"], label=f"regions[{raw_name!r}]['target']")
                clean_rule = {**rule, "target": norm_target}
            normalized_regions[norm_name] = clean_rule
        result["regions"] = normalized_regions
    if (raw_features := result.get("feature_regions")) is not None:
        if isinstance(raw_features, str | bytes | bytearray) or not isinstance(raw_features, Sequence):
            message = f"feature_regions must be a sequence of region names, got {type(raw_features).__name__}"
            raise TypeError(message)
        result["feature_regions"] = [selection.region_name(name, label="feature_regions") for name in raw_features]
    for field in ("separate", "coverage"):
        if isinstance(section := result.get(field), Mapping) and "region" in section and section["region"] is not None:
            result[field] = {
                **section,
                "region": selection.region_name(section["region"], label=f"{field}['region']"),
            }


def _constraint_rows(
    cage: Geometry,
    settings: Mapping[str, Any] | None,
    target: Geometry | None = None,
    curves: Data | Geometry | None = None,
) -> dict[str, Any]:
    result = {key: value for key, value in (settings or {}).items() if key != "keep_morphs"}
    if curves is not None:
        if "curves" in result:
            message = "give a curves slot or inline settings['curves'], not both"
            raise ValueError(message)
        result["curves"] = curve_schema.named_curves(curves)
    _normalize_fit_regions(result)
    if result.keys().isdisjoint(("fixed", "slides", "curves", "points", "meets")):
        return result
    rows = _cage_rows(cage.point["id"], "point")

    def selected(given: Any, label: str) -> list[int]:
        return rows(selection.point_ids(cage, given, label=label, allow_face_regions=True))

    resolvers: dict[str, Callable[[Any], Any]] = {
        "fixed": lambda v: selected(v, "fixed"),
        "slides": lambda v: [{**slide, "vertices": selected(slide["vertices"], "slides.vertices")} for slide in v],
        "curves": lambda v: _curve_constraints(v, cage, target, rows, mirror=bool(result.get("mirror"))),
        "points": lambda v: _point_goals(cage, v, rows),
        "meets": lambda v: _meet_constraints(v, cage, rows),
    }
    for key, resolve in resolvers.items():
        if key in result:
            result[key] = resolve(result[key])
    return result


def _moved(cage: Geometry, mesh: Mapping[str, Any]) -> Geometry:
    return cage.replace(point={"position": mesh["positions"]}, corner={"normal": mesh["normals"][cage.corner["point"]]})


class SubdStageSpec(TypedDict, total=False):
    """One coarse-to-fine optimization stage for `subd_fit`."""

    level: PositiveInt
    iterations: PositiveInt
    fair: NonNegative | None
    hinge: NonNegative
    bend: NonNegative
    stretch: NonNegative
    tangent: UnitInterval
    step_m: Positive
    huber_m: Positive


class SubdRegionSpec(TypedDict, total=False):
    """Region pairing, tolerance and fairing multiplier inside `SubdFitSettings`."""

    fair: NonNegative | None
    target: str
    feature: bool
    weight: NonNegative | None
    tolerance_m: Positive | None


class CurveOptions(TypedDict, total=False):
    start: str | Sequence[int | str] | selection.Selector | Mapping[str, Any]
    at: Mapping[str, int | str | selection.Selector]
    fold: bool
    normals: Mapping[str, Vec3]


class GuideCurve(CurveOptions, total=False):
    """One curve with positions or anchor names in `points` or `curve.controls`."""

    points: Sequence[Sequence[float] | str]
    curve: curve_schema.GuidePath
    tolerance_m: Positive
    normal_tolerance_deg: Positive


class SubdCurveSpec(CurveOptions, total=False):
    """One inline constraint. Give one of `curve`, `points` or `target_region`."""

    curve: CurveSpec
    points: Sequence[Vec3]
    target_region: str
    tolerance_m: Positive | None
    normal_tolerance_deg: Positive | None


@register(id="curve_set")
def curve_set(curves: Mapping[str, GuideCurve], *, anchors: Mapping[str, Vec3] | None = None) -> Data:
    """Define named guide curves for `subd_fit`, `subd_measure` and `stroke`, with shared points where they meet.

    Build named curves for `subd_fit`, `subd_measure` and `sculpt.stroke`, sharing positions by anchor name.

    Each entry has `points` or a fitted `curve` with `order` and `controls`, plus optional constraints as in
    `subd_fit`. Replace a point or control position with a name in `anchors`. The recipe stores the references.
    Revising `anchors` updates all uses together. The Data holds the resolved curves in `value["curves"]`.

    >>> lines = {"a": {"points": [[0, 0, 0], "join"]}, "b": {"points": ["join", [1, 1, 0]]}}
    >>> guides = curve_set(lines, anchors={"join": [1, 0, 0]})
    >>> guides.value["curves"]["a"]["points"][-1] == guides.value["curves"]["b"]["points"][0]
    True
    """
    return Data({"curves": curve_schema.resolve(curves, anchors)})


class SubdFairSettings(TypedDict, total=False):
    """The movable controls, protected chains, smoothing weights and movement budget."""

    vertices: Required[str | Sequence[int | str] | selection.Selector]
    keep: Sequence[_Chain]
    mirror: bool
    fair: Required[NonNegative]
    hinge: Required[NonNegative]
    max_move_m: Required[Positive]


class SubdSlideSpec(TypedDict, total=False):
    """Directional or planar slide constraint on stable cage point IDs, names, or selectors."""

    vertices: Required[str | Sequence[int | str] | selection.Selector]
    direction: Vec3 | None
    normal: Vec3 | None


class SubdMeetSpec(TypedDict, total=False):
    """Paired same-mesh limit-curve contact rule (`seal` or `clear`) for `subd_fit`."""

    a: Required[_Chain]
    b: Required[_Chain]
    gap_m: NonNegative | None
    tolerance_m: Positive | None
    mode: Literal["seal", "clear"]


class SubdSeparationSpec(TypedDict):
    region: str
    clearance_m: NonNegative
    passes: PositiveInt


class SubdCoverageSpec(TypedDict, total=False):
    samples: Required[Annotated[int, Range(ge=1, le=np.iinfo(np.uint32).max)]]
    region: str | None


class SubdFitSettings(TypedDict, total=False):
    """Structured settings schema for `subd_fit` and `subd_measure`."""

    backend: Literal["auto", "cpu", "gpu"]
    stages: Sequence[SubdStageSpec] | None
    regions: Mapping[str, SubdRegionSpec]
    feature_regions: Sequence[str]
    curves: Mapping[str, SubdCurveSpec]
    meets: Sequence[SubdMeetSpec]
    points: Mapping[int | str, Vec3]
    fixed: str | Sequence[int | str] | selection.Selector
    slides: Sequence[SubdSlideSpec]
    reach_m: Positive | None
    mirror: bool
    size: Positive | None
    tolerance_m: Positive | None
    feature_m: Positive | None
    settle: bool
    details: bool
    keep_morphs: bool
    separate: SubdSeparationSpec | None
    coverage: SubdCoverageSpec | None


class SettleContactSpec(TypedDict, total=False):
    """One collider contact rule for `surface_settle`, which `garment.garment_measure` takes as well."""

    part: Required[str]
    region: str | None
    side: Literal["closed", "normal", "reverse", "unsigned"]
    clearance: Finite
    reach: NonNegative | None


def _wall_faces(report: dict[str, Any], target: Geometry | None) -> None:
    if target is None:
        return
    for result in (report, report.get("before", {})):
        if walls := result.get("wall_conflicts"):
            faces = target.face["id"][packing.triangle_faces(target)]
            walls["target_face_ids"] = faces[walls["target_triangles"]].tolist()
            if chosen := walls.pop("chosen_triangles", None):
                walls["chosen_face_ids"] = faces[chosen].tolist()


@register(id="subd_fit", point_sources=points_from("cage"))
def subd_fit(  # noqa: PLR0913
    cage: Geometry,
    target: Geometry | None = None,
    *,
    curves: Data | Geometry | None = None,
    settings: SubdFitSettings | Mapping[str, Any] | None = None,
    boundary_locks: Mapping[str, Literal["planar", "rigid", "fixed"]] | None = None,
    respect_stiffness: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Fit or wrap a subd quad cage to a scan or reference, or reshape and pull a mesh to lines you draw.

    Start from a cage that already looks right: the result keeps its shape between the curves, wrinkles included.

        settings = {"curves": {"jaw": {"curve": jaw}, "neck": {"curve": neck, "fold": True}}, "mirror": True}
        head, report = subd_fit(start, settings=settings)
        fit = subd_measure(head, start=start, settings=settings)
        kata.render(fit["drawing"], [30, 0], look=fit["look"]).save("fit.png")

    To follow a reference, give it as `target` with the few lines that matter: the profile, the rims of eyes, lips and
    ears, and each fold, because a fold of the target that no line follows comes out soft. One call is enough: the
    curves bring the start near before the rest is laid on the target. Take the lines this finds with `subd_curves`; the
    step in a recipe then needs the curves alone.

    Read `report["warnings"]` first, then look at the picture: the surface bends towards a wrong curve as well. Dents
    come from curves drawn one by one that disagree a little, and from a smooth curve for a line that turns a corner, as
    at a pole; curves read with `subd_curves` have neither.

    **Curves.** Pass a `curve_set` or a Geometry with named edge lines in `curves` (e.g. `curves=Live("guides")` in a
    recipe), or map names to goals in `settings["curves"]`. A goal is a `curve` (as from `curve_trace`, `curve_fit` or
    `subd_curves`; it goes round a loop only if it says `closed`, not where its ends touch), `points` (places that a
    smooth line passes, called "0", "1", ... with the first repeated at the end to close it) or a `target_region` (a
    named line of `target.edge`), and takes:

    - `start`: the line of the cage that goes there: a name or sequence of names in `edge["region/<name>"]`, an edge
      `Selector`, stable IDs of a chain of points as from `topology.trace_loop`, or a curve drawn on the start with
      `curve_trace`. Leave it out where the line has the name of the curve. With neither, the curve takes the nearest
      place, which can be the wrong one. The two ends of the line go to the two ends of the curve, so both have to
      end at the same feature, such as the corner of an eye or of the mouth, the root of an ear or of the nose. If the
      line of the start stops short of the root of the nose and the curve runs up to it, every row beside them goes
      aslant. No warning can tell that from other proportions.
    - `at`: control names mapped to the cage point ID, landmark/single-point name, or single-point `Selector` that
      goes there. Seldom needed: ends go to ends, lines that cross go to where their curves meet, and the points
      between keep the spacing of the start.
    - `fold`: the surface folds along this chain, as where a jaw meets the neck. Without it a change of the angle
      spreads as a bulge. For a sharp edge run `topology.crease` on the chain.
    - `tolerance_m`: how far the surface may stay from the curve, a tenth of the cage edges there unless given. Closer
      than the curves agree with each other, it shows as dents. Beside `curves` it is for all of them, and for regions,
      which otherwise have 0.0005.
    - `normals`: surface normals by control name, within `normal_tolerance_deg` (5).

    Where curves cover most of the start, it is first scaled, turned and moved to them as a whole; `size` sets the
    factor. With `fixed` it scales the free part about the centre of the fixed boundary. `mirror` is for a cage that is
    the same on both sides of x = 0. Give one side and the midline. Mirrored pairs stay on their own sides during
    the pull. Where the target would crowd a row against the midline, the fit can leave a wider groove. Guide the
    row with a curve to bring it closer. A rigid boundary moves as a group and can stop short of a guide when
    its inner edge reaches the mirror plane. If `separate` asks for more clearance than fits on that side,
    check `report["constraints"]["groups"]["separate"]` for the points still too close.

    **Target.** Each place goes to the nearest one that faces the same way, unless that belongs to another part of the
    cage. On a thin part, such as an ear, a curve can slip to the other side for a part of its length. Where that can be
    told, as on a plain plate and seldom on an ear with folds, it is left out there, and a warning names it. What has
    none, as a skull beside a target that is only a face, keeps the shape of the start and moves with the rest;
    `regions` counts it as `beside`. The target lets go over the last edges before a large part like that. A soft ridge
    there, which the report names, means that it goes another way than the start: cut it back. What lies between two
    walls that face the same way goes with the faces beside it, and stays where the curves put it if nothing beside it
    knows better. `wall_conflicts` tells the `count` of such samples, how many are still `between`, the `face_ids`, the
    `chosen_face_ids` of the target that the others went to, and one example (`at_m`, `target_triangles`,
    `target_face_ids`). A warning comes only where some are still in between, or were half of a face.

    The nearest wall can be close even where the surface spans a deep groove: check a `surface_section` across
    the groove and guide its bottom with a curve if needed.

    When the target pulls two walls close together away from guides and hard constraints, a step that would
    make their cage faces cross is shortened locally. Where separate pieces of the target intersect, the target
    can instead let go of a small patch. If cage faces still cross after a curve or target fit, the controls there
    can move towards their own limit points to clear the gap. Rows drawn to the same curve can stay in contact.
    A move that would break a satisfied `seal` or `clear` is left out. Check `crossings` and `cage_crossings`
    for any remaining intersections.

    `settings["regions"]` maps a face region of the cage to a rule. "unmarked" stands for the faces without a region, of
    the cage and of the target:

    - `weight`: 0 frees the faces from the target, as inside a mouth that it does not have.
    - `target`: the only region of the target to go to, where the wrong one of two close walls wins.
    - `fair`: how evenly the shape turns. It multiplies the `fair` of each stage, or beside a target a standard one
      where the stage does not give any. Leave it out for a smooth target: what lies on it then has 0.01, which keeps it
      smooth, though a form only one row of faces wide comes out a little softer; to keep that give it 0 and the other
      regions 0.01. A game model has facets: once any region has a `fair`, the rest of what lies on the target has 1,
      which evens them out, and more only leaves the target. It also evens out narrow rows there, and what lies beside
      the target slides along. Give 0.02 to 0.1 to small forms, as a nose, lips and ears,
      and under 0.3 where a ring has only 6 to 8 edges, as a finger, which gets thinner. Where regions meet the smaller
      one counts. A face that lies between two walls of the target altogether gets none, whatever is given. A step in
      the target narrower than a row of the cage comes out as a slit, which `waves` names; more fair there closes it.

    **Constraints.** To change one line of a finished cage, add a step with that curve alone and `reach_m`. Holding
    its neighbors to their old curves from `subd_curves` can leave a crease.

    `reach_m` measures distance along the starting cage. Controls beyond it stay put. A surface seen through an
    opening can be far from the rim along the cage. Use `picture.pick(x, y)` to identify that surface and give it
    a curve in the same fit if it should move too.

    - `points`: maps a cage point (ID, landmark or single-point name; as a string in a recipe) to its place `[x, y, z]`
      on the limit surface. `reach_m` counts from these, too.
    - `fixed`, `slides`, `meets`: IDs, names or `Selector` expressions. `meets` pairs chains of this mesh (`a`, `b`,
      `gap_m`, `mode` `"seal"` or `"clear"`), so that lips or eyelids seal or keep clear without crossing.
    - `boundary_locks`: an argument, not a setting. It maps a named edge line, or the open edges of a face region, to
      `"fixed"` (stays), `"rigid"` (turns and moves as one) or `"planar"` (stays in its best-fit plane). Use disjoint
      groups, with matching locks across x = 0 under `mirror`. `max_residual_m` in the report is the largest miss.
    - `point["stiffness"]` of the cage, unless `respect_stiffness=False`: 1 holds a point like `fixed`. Less takes back
      that part of its move after the pull, and the places near it stay behind only where a triangle would turn over.

    Beside a constraint, one of `points` too, the pull stops short where a triangle would turn over, and a warning names
    the constraint; free it, or move the goal closer. `settle=True` reduces the remaining misses of curves and points,
    where that adds no fold to those of the pull.

    A target fit or a curve pull with `settle=True` slows down where a corner of a convex quad would turn back.
    This can leave the ends of a single guide apart when closing lips. Keep the supporting curves returned by
    `subd_curves` with `start`, or leave `settle` off for a deliberate fold and inspect the result.
    Check `topology.cage_topology` for any nonconvex quads left in the cage, independently of folded faces.

    **Stages**, seldom needed, go from coarse to fine. The `level` of the last one is that of the report. `bend` smooths
    the move and leaves affine changes free, `stretch` resists differences in how far neighbors move. `fair` and `hinge`
    smooth the shape itself and stop at creases and `fold` chains.

    The `morph/*` shapes of the cage follow, in the size of the new one, unless `keep_morphs`.

    | report | |
    | --- | --- |
    | `curves` | for each, the one furthest beyond its tolerance first: `max_m`, with `control` and `at_m` |
    | `meets` | per paired contact (`seal` / `clear`): `min_signed_gap_m`, `max_gap_m`, `max_violation_m`, `crossings` |
    | `points` | `count`, `max_m`, `mean_m`, `worst_point_id`, `at_m`, `tolerance_m` and, with `details`, `misses` |
    | `whole` | `size`, `turn_deg` and `shift_m` of the start before the pull, or why it was `kept` |
    | `conflicts` | where two curves cross without meeting |
    | `loose` | places off the curves: `far_m` from them and `moved_m` by the pull, to choose `reach_m` by |
    | `waves` | up to three dents and bumps the start does not have; ears and lips that only differ are some, too |
    | `crossings` | parts of the surface that pass through each other, and whether they do `on_start` |
    | `cage_crossings` | parts of the control cage that self-intersect, and whether they do `on_start` |
    | `folded_face_ids` | cage faces with a fold or a newly reversed or collapsed triangle, not those in `crossings` |
    | `regions`, `off`, `turned` | distance to the target, and the places that lie or face the furthest from it |
    | `off_target_curves` | curves that lie off the target surface on active regions beyond their local limit |

    `morphs` has the `crossings` of each shape that followed, where it has none on the start. With `mirror`
    only one side is reported. For a look at the faces of `crossings`, `cage_crossings` or `folded_face_ids` give them
    to `mesh.locate`.
    `details` adds more numbers to `curves` and `regions`, the state before, `strain` (cage edges that got the most
    shorter and longer), `corners` (curves that make a V with their mirror image) and the steps of the pull.

    See also: `subd_curves`, `curve_trace`, `topology.trace_loop`, `topology.crease`, `subd_fair`, `subd_measure`.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    >>> arch = {"order": ["a", "b", "c"], "controls": {"a": [0, 2, 0], "b": [2, 2, 1], "c": [4, 2, 0]}}
    >>> middle = cage.point["id"].reshape(5, 5)[2]
    >>> curves = {"arch": {"curve": arch, "start": middle, "tolerance_m": 0.05}}
    >>> bent, report = subd_fit(cage, settings={"curves": curves})
    >>> float(bent.point["position"][12, 2]) > 0.9, report["curves"]["arch"]["max_m"] < 0.06
    (True, True)
    """
    rows = _constraint_rows(cage, settings, target, curves)
    if "boundary_locks" in rows:
        message = "pass boundary_locks directly to subd_fit, outside settings"
        raise ValueError(message)

    if boundary_locks is not None:
        if not isinstance(boundary_locks, Mapping):
            message = "boundary_locks must map boundary names to 'fixed', 'rigid' or 'planar'"
            raise TypeError(message)
        locks: dict[str, Any] = {}
        for name, mode in boundary_locks.items():
            if not isinstance(mode, str) or mode not in ("fixed", "rigid", "planar"):
                message = f"boundary_locks[{name!r}] must be 'fixed', 'rigid' or 'planar', got {mode!r}"
                raise ValueError(message)
            locks[name] = {"mode": mode, **selection.region_line_or_faces(cage, name, label="boundary_locks")}
        rows["boundary_locks"] = locks
    goal = None if target is None else packing.surface(target)
    if respect_stiffness and "stiffness" in cage.point:
        first = native.position_remap(cage.point["position"])
        rigid = np.flatnonzero(welded_maximum(cage.point["stiffness"], first) == 1.0)
        rows["fixed"] = sorted(set(rows.get("fixed", ())).union(rigid.tolist()))
    mesh, report = native.subd_fit(_controls(cage, respect_stiffness=respect_stiffness), goal, rows)
    _wall_faces(report, target)
    pulled = _moved(cage, mesh)
    names = [key for key in cage.point if key.startswith(packing.MORPH)]
    if not names or (settings or {}).get("keep_morphs"):
        return pulled, report
    deltas = [cage.point[key] for key in names]
    carried, _ = native.transfer_morphs(
        cage.point["position"], pulled.point["position"], packing.triangles(cage).astype(np.uint32), deltas
    )
    pulled = pulled.replace(point=dict(zip(names, carried, strict=True)))
    shapes = [key.removeprefix(packing.MORPH) for key in names]
    torn = native.subd_shapes(
        _controls(cage), _controls(pulled), list(zip(deltas, carried, strict=True)), report["level"]
    )
    report["morphs"] = {name: {"crossings": found} for name, found in zip(shapes, torn, strict=True)}
    if words := [_torn(name, found) for name, found in zip(shapes, torn, strict=True) if found]:
        report.setdefault("warnings", []).append(
            f"shapes of the cage followed the pull, and some pass through themselves where they do not on the start: "
            f"{', '.join(words)}; look at them, and give such a shape curves of its own"
        )
    return pulled, report


def _torn(name: str, crossings: Sequence[Mapping[str, Any]]) -> str:
    """A shape with the parts that came to pass through each other in it, and where."""
    first = crossings[0]
    place = ", ".join(f"{1000 * v:.0f}" for v in first["at_m"])
    more = " and others" if len(crossings) > 1 else ""
    return f"{name} ({' through '.join(first['between'])}{more}, near ({place}) mm)"


def _fit_ribbon(line: Mapping[str, Any], width: float, flip: NDArray[Any], *, plain: bool) -> Geometry:
    """A curve on the surface, coloured by how far it misses.

    An open surface can be wound either way, so the curve lies on both faces.
    """
    points, normals = (np.array(line[key], dtype=np.float32) * flip for key in ("points", "normals"))
    rows = np.arange(2 * len(points), dtype=np.uint32).reshape(2, len(points))
    if plain:
        zero = np.zeros(rows.size, dtype=np.float32)
        colors = {"fit": zero, "turn": zero}
    else:
        missed = np.minimum(np.array(line["miss_m"]) / np.array(line["tolerance_m"]) / _MISSED, 1)
        colors = {"fit": np.tile(_MET + (1 - _MET) * missed, 2).astype(np.float32)}
    return Geometry(
        point={
            "id": rows.ravel(),
            "position": np.concatenate([points + normals * (width / 2), points - normals * (width / 2)]),
            "curve_width": np.full(rows.size, width, dtype=np.float32),
            **colors,
        },
        edge={"point": np.stack([rows[:, :-1].ravel(), rows[:, 1:].ravel()], axis=1)},
        whole={"deliver": False},
    )


def _free(cage: Geometry, found: Mapping[str, Any]) -> tuple[Geometry, NDArray[np.float32]]:
    """The surface, with how far each place of it is from what decides where it is: 1 is far."""
    view, info = _subd_evaluate(cage, level=_SUBD_LEVEL, derivatives=True)
    spread, order = info["jacobian"], packing.rows_by_id(cage.point["id"])
    reach = (found["reach_m"][order[pid][-1]] for pid in info["controls"])
    far = np.array([np.inf if way is None else way for way in reach])
    loose = np.minimum(far / (found["edge_m"] * _LOOSE_EDGES), 1)[spread["indices"]] * spread["weights"]
    return view, np.add.reduceat(loose, spread["offsets"][:-1]).astype(np.float32)


def _faces(view: Geometry, chosen: NDArray[np.bool_]) -> Geometry:
    """Some of the quads of a surface with their points, to draw them."""
    corners = view.corner["point"].reshape(-1, 4)[chosen]
    used, corners = np.unique(corners, return_inverse=True)
    points = view.point["position"][used]
    part: Geometry = Geometry.polygons(points, corners.ravel().tolist(), 4)
    return part.replace(point={key: view.point[key][used] for key in ("fit", "turn") if key in view.point})


def _fit_drawing(
    cage: Geometry, found: Mapping[str, Any], *, mirror: bool
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """The surface and its curves, and the look to draw them with.

    Beside a target the surface has the colour of its distance and the curves are plain, or two scales would mix.
    """
    width = found["edge_m"] * _FITTED_WIDTH
    look = {"shader": "attribute", "attribute": "fit", "colormap": "diverging", "range": [-1.0, 1.0]}
    compared = "against" in found
    if compared:
        view = _subd_evaluate(cage, level=found["level"], derivatives=False)[0]
        place = np.array([[np.nan] * 2 if one is None else one for one in found["against"]], dtype=np.float32)
        most = found["edge_m"] * _OFF_EDGES
        look["range"] = [-most, most]
        # A part without the attribute is drawn gray.
        known = np.isfinite(place[view.corner["point"].reshape(-1, 4), 0]).all(axis=1)
        drawing = {"beside": _faces(view, ~known)} if not known.all() else {}
        if known.any():
            drawing["surface"] = _faces(view.replace(point={"fit": place[:, 0], "turn": place[:, 1]}), known)
    else:
        view, free = _free(cage, found)
        drawing = {"surface": view.replace(point={"fit": -free})}
    same, flip = np.array([[1, 1, 1], [-1, 1, 1]], dtype=np.float32)
    for name, line in found["lines"].items():
        drawing[name] = _fit_ribbon(line, width, same, plain=compared)
        across = np.array(line["points"])[:, 0]
        one_sided = min(across.max(), -across.min()) < width < np.abs(across).max()
        if mirror and one_sided and _mirrored_name(name) not in found["lines"]:
            drawing[_mirrored_name(name)] = _fit_ribbon(line, width, flip, plain=compared)
    return drawing, look


class SubdProbeSpec(TypedDict, total=False):
    """Probe target specification for `subd_measure(at=...)`."""

    point: int | str | Sequence[int | str] | selection.Selector
    face: int | str | Sequence[int | str] | selection.Selector
    position: Sequence[Finite] | Sequence[Vec3]
    radius_m: Positive


_PROBE_KEYS = frozenset(SubdProbeSpec.__annotations__.keys())


def _position_targets(raw: Any) -> list[dict[str, Any]]:
    points = _POSITIONS.check("at", np.atleast_2d(np.asarray(raw, dtype=object)))
    if not points:
        message = "at needs at least one position"
        raise ValueError(message)
    return [{"kind": "position", "position": point} for point in points]


def _probe_query(cage: Geometry, at: Any) -> dict[str, Any]:
    if isinstance(at, int | np.integer):
        at = {"point": at}
    elif isinstance(at, str):
        marks = cage.whole.get("landmarks", {})
        lines = set(selection.region_names(cage.edge))
        faces = set(selection.region_names(cage.face))
        bare = at.removeprefix(selection.REGION_PREFIX)
        in_mark = not at.startswith(selection.REGION_PREFIX) and at in marks
        in_line = bool(bare) and bare in lines
        in_face = bool(bare) and bare in faces
        at = {"face": at} if (in_face and not in_mark and not in_line) else {"point": at}
    if not isinstance(at, Mapping):
        return {"targets": _position_targets(at)}
    if unknown := at.keys() - _PROBE_KEYS:
        message = f"at has no setting {next(iter(unknown))!r}. It takes {', '.join(sorted(_PROBE_KEYS))}"
        raise ValueError(message)
    targets = _position_targets(at["position"]) if "position" in at else []
    for kind, column, field in (("point", cage.point, "vertex"), ("face", cage.face, "face")):
        if kind in at:
            raw = (
                selection.point_ids(cage, at[kind], label="at['point']", allow_face_regions=True)
                if kind == "point"
                else selection.face_ids(cage, at[kind])
            )
            ids = packing.parse_uint64_ids(raw, name=f"at[{kind!r}]", allow_scalar=True)
            rows = _cage_rows(column["id"], kind)
            targets.extend({"kind": kind, field: row} for row in rows(ids.tolist()))
    if not targets:
        message = "at needs at least one position, point ID or face ID"
        raise ValueError(message)
    query: dict[str, Any] = {"targets": targets}
    if "radius_m" in at:
        query["radius_m"] = at["radius_m"]
    return query


@query(id="subd_measure")
def subd_measure(  # noqa: PLR0913
    cage: Geometry,
    target: Geometry | None = None,
    *,
    start: Geometry | None = None,
    curves: Data | Geometry | None = None,
    settings: SubdFitSettings | Mapping[str, Any] | None = None,
    level: PositiveInt = _SUBD_LEVEL,
    at: int | str | ArrayLike | SubdProbeSpec | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure how far a cage is from its curves or its reference, or find which controls cause a bump (`at`).

    Compare a cage with curves, point goals or a target, or use `at` to find the controls behind a bump.

    Give `curves` the same curve set or named edge geometry as `subd_fit`, e.g. `curves=c["guides"]`.
    Give the cage that went into `subd_fit` as `start`, so that each curve is compared with the line that was pulled to
    it. Without it the curves look for their lines on `cage` as it is. Measurements use the current crease and
    corner sharpness even when they differ from `start`.

    Pass `at` to inspect a bump. Give a cage point ID, a landmark/line/face-region name, a position `[x, y, z]` in
    metres, or several positions. A mapping can combine `position`, `point` (IDs, names, or a `Selector`) and `face`
    (IDs, region names, or a `Selector`, reported in that order), with a positive `radius_m` (default two local cage
    edges). The nearest sample always counts. A face selects its centre.
    If a position is too far away to resolve individual triangles, move it closer to the cage.
    With just `at` you get `level` and one entry per place in `at`. Add curves, point goals or a target to get
    the comparison and drawing too.

    Each entry gives the closest place on the sampled surface and its strongest nearby curvature jump in `peak`,
    with nearby poles, creases and maximum bend. `controls` ranks up to eight cage points by position `weight`.
    At the nearest sample, `bump_m` is height above its neighbours along the normal. `normal_sensitivity` and
    `curvature_sensitivity_per_m2` estimate changes in height and mean curvature per metre of control motion
    along that normal with weights held constant. `direction` points towards increasing curvature.

    The target is only compared with: give the reference here after a pull by curves alone, to see where a line is still
    missing. `off` has the places furthest from it, and `turned` those that face another way: a highlight runs wrong
    there however near the surface is. To see that draw `look={**fit["look"], "attribute": "turn", "range": [-12, 12]}`.

    `crossings`, `cage_crossings` and `off_target_curves` are as in `subd_fit`. `drawing` is a mapping for
    `kata.render`, with the `look` for it. With a target
    the surface is red outside it and blue inside, in metres, white where both agree, and gray where the target has
    nothing for it, which is the part `beside`; the curves are plain white. Without one it goes from white, where curves
    decide, to blue, where only the start does, and each curve from pale red, met, to dark red, twice its tolerance
    away.
    Each curve is a part of its own, so `Picture.pick(x, y)["slot"]` names the one under a pixel.
    To see whether a dent or wave comes from the start, render the start and the result with one `look`, such as
    `{"shader": "matcap"}`, side by side with `kata.compare_images`.

    >>> from kata.algorithms.surface import subd_cage, subd_evaluate
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> target, _ = subd_evaluate(cage)
    >>> subd_measure(cage, target)["level"]
    2
    >>> subd_measure(cage, at=[0.5, 0.5, 0])["at"][0]["bump_m"]
    0.0
    """
    probe = None if at is None else _probe_query(cage, at)
    report = native.subd_measure(
        _controls(cage),
        None if start is None else _controls(start),
        None if target is None else packing.surface(target),
        level,
        _constraint_rows(cage if start is None else start, settings, target, curves),
        at=probe,
    )
    _wall_faces(report, target)
    if "lines" in report:
        found = {key: report.pop(key) for key in ("lines", "reach_m", "edge_m", "against") if key in report}
        report["drawing"], report["look"] = _fit_drawing(
            cage, found | {"level": level}, mirror=bool((settings or {}).get("mirror"))
        )
    return public_report(report)


_Lines = str | Sequence[str] | Mapping[str, _Chain]


def _line_sources(cage: Geometry, lines: _Lines | None, given: Mapping[str, Any]) -> dict[str, _Chain]:
    if lines is None:
        lines = selection.region_names(cage.edge)
    if isinstance(lines, str):
        lines = [lines]
    items: Iterable[tuple[str, _Chain]]
    if isinstance(lines, Mapping):
        items = lines.items()
    elif isinstance(lines, Sequence) and not isinstance(lines, bytes | bytearray):
        items = ((name, name) for name in lines)
    else:
        message = f"lines must be line names or a mapping from names to chains, got {type(lines).__name__}"
        raise TypeError(message)
    sources: dict[str, _Chain] = {}
    for key, chain in items:
        name = selection.region_name(key, label="lines")
        if name in given:
            continue
        if name in sources:
            message = f"lines: duplicate name {name!r}"
            raise ValueError(message)
        sources[name] = chain
    return sources


def _lines(cage: Geometry, sources: Mapping[str, _Chain], *, skip_non_lines: bool) -> dict[str, list[int]]:
    rows = _cage_rows(cage.point["id"], "point")
    found = {}
    for name, source in sources.items():
        try:
            found[name] = _chain_rows(cage, source, rows, f"lines[{name!r}]")
        except ValueError:
            # Some edge tags, such as creases, need not form a line.
            if not skip_non_lines:
                raise
    return found


@query(id="subd_curves")
def subd_curves(
    cage: Geometry,
    lines: _Lines | None = None,
    *,
    start: Geometry | None = None,
    settings: SubdFitSettings | Mapping[str, Any] | None = None,
    tolerance_m: Positive | Mapping[str, Positive] | None = None,
) -> dict[str, Any]:
    """Extract edge lines of a mesh as curves, to edit them or to keep a fit without its reference (see `subd_fit`).

    Read point ID paths or edge regions as curves for `subd_fit`. With `start`, find the lines that recover the cage.

    This takes a reference out of a recipe. Draw the lines that matter, let `subd_fit` lay the rest on the reference,
    and keep what it found as curves:

        settings = {"curves": drawn, "mirror": True}
        laid, _ = subd_fit(start, reference, settings=settings)
        settings["curves"] = subd_curves(laid, start=start, settings=settings)["curves"]
        character = character.apply(subd_fit, "head", cage=start, settings=settings)

    Give `lines` as a mapping from curve names to chains, as in `{"arc": [42, 17, 25], "rim": "border"}`.
    Use stable point IDs in edge order. Repeat the first ID at the end to close a loop. A chain can also be an
    edge region, several connected region names or an edge selector, as for a curve's `start` in `subd_fit`.
    A name or list of names reads those edge regions under their own names. Omit `lines` for all edge regions
    that form lines. Each new curve keeps the ordered IDs in `start` so it can be used without the tags.

    Give `tolerance_m` as a positive distance or a mapping with an optional `"default"`. Face regions set the
    tolerance at their points, with the smallest value winning where regions overlap. A named line overrides the
    average of its point tolerances for that line alone. Names in `lines` and `tolerance_m` accept a `'region/'` prefix.

    With `start` the result has the curves of `settings` as they are and adds lines where the pull by the ones so far
    misses `cage` the most, until its points stay within `tolerance_m`, a twentieth of the cage edges there unless
    given. `added` names them. The cages need the same point IDs in the same order. Extracted lines that
    cannot follow the edges of `start` are omitted with a diagnostic in `warnings`.
    A line without a name is called by its region and first edge, as in "cheek.L/116-117".
    `tolerance_m` is the middle one used. `max_m`, `at_m` and the curve `nearest` say what is left
    and where. A slip along the surface, which does not change its shape, counts a quarter there and in the tolerance.
    `warnings` says in which regions the curves do not give `cage` again, by how much and why, as where a given one says
    something else, or where something in `settings` holds the pull back.
    `fold` is not read: the lines beside a fold keep its angle. Give it again to pull such a line alone.
    Read once, when the cage is right: these lines hold each other in place, so change one later in a step of its own,
    `subd_fit(head, settings={"curves": {name: changed}, "reach_m": 0.02})`.

    Without `start` it reads all requested lines, for instance to draw a morph of a finished cage.
    That checks the lines alone. Pulling them from a different pose can change the direction of a short finger
    or toe even when every line fits. For replay, give the starting cage and the settings of the intended pull,
    keep the added lines and check the resulting skin with `kata.sheet` using `overlay` and `segments`.
    See also: `subd_fit`, `curve_fit`, `topology.trace_loop`.

    >>> from kata.algorithms.surface import subd_cage, subd_fit
    >>> start = subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    >>> bent = start.replace(point={"position": [[x, y, 0.1 * x * x] for x, y, _ in start.point["position"]]})
    >>> found = subd_curves(bent, start=start)
    >>> again, _ = subd_fit(start, settings={"curves": found["curves"]})
    >>> bool(abs(again.point["position"] - bent.point["position"]).max() < 0.2), found["max_m"] < 0.1
    (True, True)
    """
    resolved_tol: float | Mapping[str, float] | None = tolerance_m
    if isinstance(tolerance_m, Mapping):
        normalized_tol: dict[str, float] = {}
        for raw_key, value in tolerance_m.items():
            key = "default" if raw_key == "default" else selection.region_name(raw_key, label="tolerance_m")
            if key in normalized_tol:
                message = f"tolerance_m: duplicate region {key!r} (given with and without 'region/' prefix)"
                raise ValueError(message)
            normalized_tol[key] = value
        resolved_tol = normalized_tol
    given = dict((settings or {}).get("curves", {}))
    sources = _line_sources(cage, lines, given)
    named = _lines(cage, sources, skip_non_lines=lines is None)
    found = native.subd_curves(
        _controls(cage),
        named,
        None if start is None else _controls(start),
        None if start is None else _constraint_rows(start, settings),
        resolved_tol,
    )
    if start is not None:
        known = set(selection.region_names(start.edge))
        tags = {
            name: tag
            for name, tag in sources.items()
            if name in found["curves"] and isinstance(tag, str) and selection.region_name(tag) in known
        }
        original = _lines(start, tags, skip_non_lines=True)
        for name in tags:
            if original.get(name) != named[name]:
                found["warnings"].append(f"{name} differs on start, kept explicit cage point IDs")
    return found | {"curves": given | found["curves"], "added": list(found["curves"])}


def _kept_chains(cage: Geometry, keep: Any, rows: Callable[[Iterable[int]], list[int]]) -> list[list[int]]:
    def sequence(items: Any, label: str) -> None:
        valid = items.ndim > 0 if isinstance(items, np.ndarray) else isinstance(items, Sequence)
        if not valid or isinstance(items, (str, bytes, bytearray, Mapping)):
            message = f"{label} must be a sequence of named lines or point IDs"
            raise TypeError(message)

    sequence(keep, "keep")
    result = []
    for index, line in enumerate(keep):
        label = f"keep[{index}]"
        if not isinstance(line, str) and not selection.is_selector(line):
            sequence(line, label)
        result.append(_chain_rows(cage, line, rows, label))
    return result


@register(id="subd_fair")
def subd_fair(
    cage: Geometry, *, settings: SubdFairSettings, level: PositiveInt = _SUBD_LEVEL, respect_stiffness: bool = True
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth chosen points of a subdivision cage, by no more than a limit, with lines that stay and mirrored sides.

    For a cage whose smooth surface has dents, as between the lines of `subd_fit`: it judges that surface and moves the
    controls. `shape.fair` smooths the points of any mesh as they are, without lines to keep.

    By default, `point["stiffness"]` reduces the proposed step before fold checks and pins controls at 1.
    Set `respect_stiffness=False` to ignore it.

    Give `vertices` as stable point IDs, a name or a selector as in `shape.fair`, e.g. `{"exclude": ["rim"]}`.
    Each chain in `keep` is an ordered ID list, named line(s), or an edge `Selector`. Set nonnegative `fair` and
    `hinge` weights for smoothing strips and angles (`fair` acts on 4-point quad strips; on triangle meshes or small
    patches without them, set `hinge > 0` or use `shape.fair`). Set `max_move_m` to the largest allowed displacement.
    The other vertices settle around controls that reach the limit. To smooth a lone spike without pulling its
    surroundings toward it, select only the spike or raise the limit.

    By default each control moves independently. Set `settings["mirror"] = True` to mirror the displacements
    across x = 0. The pairing tolerance is 1% of the mean cage edge length, as in `subd_fit`. Any initial mismatch
    between paired positions remains, and each midline point keeps its original x coordinate. To align the
    starting positions, use `shape.symmetrize` first.

    With `mirror`, the greater stiffness of a pair applies to both controls. Kata resolves `vertices` and `keep`
    first, then adds their mirror images. Excluding only one point lets its partner bring it back into the
    selection. For example, set `settings["vertices"] = {"exclude": ["rim.L", "rim.R"]}` to hold both rims still.

    The report gives `max_moved_m` and `mean_moved_m` over movable controls and counts the controls constrained by
    the limit in `clamped_points`. Where cage or limit triangles would fold, the solver damps nearby controls and
    reports `damped_points` with a warning. `step_fraction` measures how much of the proposed movement survived
    damping, capped at the proposed distance per control. To check for self-intersections, use
    `mesh.intersecting_faces`.
    See also: `shape.fair`, `sculpt.sculpt`, `sculpt.proximity_weights`.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[x,y,0] for x in range(3)] for y in range(3)])
    >>> settings = {"vertices":[int(cage.point["id"][4])], "fair":0.2, "hinge":0, "max_move_m":0.01}
    >>> result, report = subd_fair(cage, settings=settings)
    >>> report["max_moved_m"], report["clamped_points"]
    (0.0, 0)
    """
    if unknown := settings.keys() - SubdFairSettings.__annotations__.keys():
        message = f"unknown subd_fair setting {next(iter(unknown))!r}"
        raise ValueError(message)
    if missing := SubdFairSettings.__required_keys__ - settings.keys():
        message = f"missing subd_fair settings: {sorted(missing)}"
        raise ValueError(message)
    rows = _cage_rows(cage.point["id"], "point")
    options = dict(settings)
    options["vertices"] = rows(
        selection.point_ids(cage, settings["vertices"], label="vertices", allow_face_regions=True)
    )
    options["keep"] = _kept_chains(cage, settings.get("keep", ()), rows)
    mesh, report = native.subd_fair(_controls(cage, respect_stiffness=respect_stiffness), options, level)
    return _moved(cage, mesh), report


@register(id="surface_loft_grid")
def surface_loft_grid(  # noqa: PLR0913
    u: Sequence[Finite] | int,
    v: Sequence[Finite],
    poles: Sequence[Sequence[Vec3]],
    *,
    columns: Sequence[Finite],
    rows: Sequence[Finite],
    support: _Support | None = None,
) -> Geometry:
    """Get a regular grid of points from a few control points, as for a smooth sheet.

    Sample a tensor product grid of XYZ poles using surface_basis stations. Omit the seam for periodic u.

    >>> poles = [[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]]
    >>> cage = surface_loft_grid([0,1], [0,1], poles, columns=[0,0.5,1], rows=[0,1])
    >>> len(cage.point["id"])
    6
    """
    grid = {"u": u, "v": v, "support": support}
    return packing.to_geometry(
        native.surface_loft_grid({"grid": grid, "poles": poles, "columns": columns, "rows": rows})
    )


def _curves(curves: Mapping[str, Any]) -> dict[str, Any]:
    """Name the points of curves that are given as plain points."""
    return {
        name: curve
        if curve is None or isinstance(curve, Mapping)
        else {
            "order": [str(i) for i in range(len(curve))],
            "controls": {str(i): p for i, p in enumerate(_POSITIONS.check(f"curves[{name!r}]", curve))},
        }
        for name, curve in curves.items()
    }


_PatchCurves = Mapping[str, CurveSpec | Mapping[str, Any] | ArrayLike | None]


class AlignmentSpec(TypedDict, total=False):
    reverse: bool
    phase: Finite
    marks: Mapping[str, Annotated[Sequence[float], Length(2), Range(gt=0, lt=1)]]


class FairnessSpec(TypedDict, total=False):
    strength: Required[Positive]
    max_error_m: Required[Positive]
    keep: Sequence[Literal["bottom", "top", "left", "right"]]


def _stations(spans: Sequence[float] | int, lines: Iterable[float], name: str, *, closed: bool) -> Sequence[float]:
    """Cut the stretch between neighboring lines into `spans` equal parts, so that every line gets a station."""
    if not isinstance(spans, int):
        return spans
    count = integer(spans, name, ABOVE_ZERO)
    knots = sorted({0.0, 1.0, *lines})
    cut = [a + (b - a) * k / count for a, b in itertools.pairwise(knots) for k in range(count)]
    return cut if closed else [*cut, 1.0]


class _BothSides(NamedTuple):
    """The curves, sections and guides of a loft with those of the other side, and which are made."""

    made: mesh_mirror.Sides
    sections: Mapping[str, float] | Sequence[str]
    guides: dict[str, float] | None


def _lines_of_both_sides(
    curves: Mapping[str, Any], sections: Mapping[str, float] | Sequence[str], guides: Mapping[str, float] | None
) -> _BothSides:
    swap = mesh_mirror.swap_side_name
    mesh_mirror.need_sides(curves)
    given = _curves(curves)
    made = mesh_mirror.both_sides(given, "order", lambda curve, name: _mirrored_curve(curve, name, swap(name)))
    for name, keys in made.own.items():
        if "order" in keys:
            made.own[name] = ["all points"]
        elif wrong := set(given[name].get("controls") or ()) - set(points := made.items[name]["order"]):
            message = f"line {name} has no point {min(wrong)!r}; its points are {', '.join(points)}"
            raise ValueError(message)
    if guides is not None:
        there = {swap(name): 1 - u for name, u in guides.items() if swap(name) not in guides}
        guides = {**guides} | {name: u for name, u in there.items() if name in made.items}
    beyond = [swap(name) for name in reversed([*sections]) if swap(name) not in sections and swap(name) in made.items]
    if not beyond:
        return _BothSides(made, sections, guides)
    if isinstance(sections, Mapping):
        message = "with mirror=True give the sections as a list of names, from one side to the middle"
        raise TypeError(message)
    if both := [name for name in sections if swap(name) != name and swap(name) in sections]:
        message = (
            f"sections: give those of one side up to the middle, or those of both; {both[0]!r} and its opposite are"
        )
        message += f" there, {beyond[0]!r} is not"
        raise ValueError(message)
    # The two halves join where they are nearest to the middle.
    first, last = (np.abs([at[0] for at in made.items[sections[end]]["controls"].values()]).mean() for end in (0, -1))
    return _BothSides(made, [*beyond, *sections] if first < last else [*sections, *beyond], guides)


def _patch(**fields: Any) -> tuple[Geometry, dict[str, Any]]:
    fields["curves"] = _curves(fields["curves"])
    mesh, report = native.surface_patch({key: value for key, value in fields.items() if value is not None})
    return packing.to_geometry(mesh), report


@register(id="surface_loft")
def surface_loft(  # noqa: PLR0913
    curves: _PatchCurves,
    sections: Mapping[str, float] | Sequence[str],
    *,
    columns: Sequence[NonNegative] | int,
    rows: Sequence[NonNegative] | int,
    guides: Mapping[str, UnitInterval] | None = None,
    mirror: bool = False,
    ruled: bool = False,
    alignment: Mapping[str, AlignmentSpec] | None = None,
    space: Literal["cage", "limit"] = "cage",
    fairness: FairnessSpec | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Build a tube or body from sections, such as a tongue, teeth, a horn, a sleeve or a skirt.

    Loft named sections at v stations with optional guides at u stations. Use cage or limit space.

    For any body drawn by its sections, such as a tongue, a tooth or a row of teeth, a horn, a sleeve or a skirt.

    A curve is a list of points, or a mapping with named points. A list of section names spaces them evenly. Both axes
    run from 0 to 1, omitting 1 on closed axes. A positive integer for `rows` or `columns` divides each interval between
    sections or guides into that many parts, which puts every named line on the grid. Open longitudinal guides work with
    both open and closed sections (periodic C2 Gordon blending across the u seam on closed sections).
    Closed sections need at least three column stations around the loop.
    `mirror=True` adds the other side across x = 0: `ear.R` from `ear.L`. The sections then run from one side to the
    middle, as in `["ear.L", "back"]`. A side that differs in a few points gives these by their number, or name, and
    follows in the others: `"ear.R": {"controls": {"3": [-0.11, 0.1, 0.02]}}`. A list of points is a line of its own,
    and None leaves it out. `report["sides"]` says which lines were made.
    Grid edges lying along each section (at matching `rows` stations) and each guide (at matching
    `columns` stations) are tagged as `edge["region/<name>"]` and preserved through `subd_evaluate`.
    `surface_grid_curves` cuts strips by these lines. It reads their order and direction from `point["surface_place"]`:
    along open sections, or from the first closed one to the last.
    Use ruled=True for linear interpolation. Alignment maps curve names to reverse, phase or marks.
    Fairness takes strength, max_error_m and optional borders to keep. The report includes limit
    errors and cage crossings. `report["warnings"]` names lines that the grid misses, and sections whose points run the
    other way than their neighbors'.

    >>> lines = {"a": [[0, 0, 0], [1, 0, 0]], "b": [[0, 1, 0], [1, 1, 0]]}
    >>> cage, report = surface_loft(lines, ["a", "b"], columns=2, rows=1)
    >>> report["shape"]
    [2, 3]
    """
    made = None
    if mirror:
        made, sections, guides = _lines_of_both_sides(curves, sections, guides)
        curves = made.items
    if len(sections) < _MIN_SECTIONS:
        message = f"a loft needs at least {_MIN_SECTIONS} sections, not {len(sections)}"
        raise ValueError(message)
    if isinstance(sections, Mapping):
        sections = {name: real(v, f"sections[{name!r}]", UNIT) for name, v in sections.items()}
    else:
        sections = {name: i / (len(sections) - 1) for i, name in enumerate(sections)}
    closed = any(isinstance(curve := curves.get(name), Mapping) and curve.get("closed", False) for name in sections)
    stations = _stations(columns, (guides or {}).values(), "columns", closed=closed)
    if closed and len(stations) < _MIN_CLOSED_COLUMNS:
        message = (
            f"closed sections require columns >= {_MIN_CLOSED_COLUMNS} around the loop, omitting the seam endpoint"
        )
        raise ValueError(message)
    loft, report = _patch(
        kind="loft",
        curves=curves,
        sections=sections,
        columns=stations,
        rows=_stations(rows, sections.values(), "rows", closed=False),
        guides=guides,
        ruled=ruled,
        alignment=alignment,
        space=space,
        fairness=fairness,
    )
    return loft, report if made is None else report | {"sides": made.report()}


@register(id="surface_sweep")
def surface_sweep(  # noqa: PLR0913
    curves: _PatchCurves,
    rail: str,
    profile: str,
    *,
    across: Vec3,
    columns: Sequence[UnitInterval],
    rows: Sequence[UnitInterval],
    law: Sequence[_Vec4] | None = None,
    alignment: Mapping[str, AlignmentSpec] | None = None,
    space: Literal["cage", "limit"] = "cage",
    fairness: FairnessSpec | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Make a tube, band or other profile along a curve, as for a belt, piping, a horn or a tail.

    Transport a named profile along a rail. Law rows give station, two scales and twist in degrees.

    across sets the initial profile direction in the rail normal plane. Columns sample the profile
    and rows sample the rail. Row `v=0` edges are tagged as `edge["region/<profile>"]` and preserved
    through `subd_evaluate`. Use space="limit" to fit the subdivision limit to those stations.

    >>> def line(end):
    ...     return {"order":["a","b"], "controls":{"a":[0,0,0], "b":end}, "linear":True}
    >>> curves = {"r":line([0,0,1]), "p":line([1,0,0])}
    >>> cage, report = surface_sweep(curves, "r", "p", across=[1,0,0], columns=[0,1], rows=[0,1])
    """
    return _patch(
        kind="sweep",
        curves=curves,
        rail=rail,
        profile=profile,
        across=across,
        columns=columns,
        rows=rows,
        law=law,
        alignment=alignment,
        space=space,
        fairness=fairness,
    )


def _remap_body_skin(body: Geometry, names: tuple[str, ...]) -> dict[str, Any]:
    packed = packing.surface(body)
    if packed["joints"] is None or packed["weights"] is None:
        return packed
    local_names = tuple(body.whole.get("joints", ()))
    remapped = packing.remap_skin_joints(packed["joints"], packed["weights"], local_names, names, "body")
    return packed | {"joints": remapped}


class BandSpec(TypedDict):
    points: Sequence[Vec3]
    width: Finite | Sequence[Finite]
    offset: Finite | Sequence[Finite]


class PanelSpec(TypedDict, total=False):
    lines: Sequence[Sequence[str]]
    rows: Sequence[Sequence[Vec3]] | None
    band: BandSpec | None
    columns: Annotated[int, Range(ge=2, le=np.iinfo(np.uint16).max)] | None
    uvs: Sequence[_Vec2] | None
    normals: Sequence[Vec3] | None


def _panel_rows(name: str, panel: PanelSpec, anchors: Mapping[str, Vec3] | None) -> PanelSpec:
    if "lines" not in panel:
        return panel
    if anchors is None or panel.get("rows") is not None or panel.get("band") is not None:
        message = f"panel {name!r} needs anchors alone with lines"
        raise ValueError(message)
    out = panel.copy()
    try:
        out["rows"] = [[anchors[key] for key in row] for row in zip(*out.pop("lines"), strict=True)]
    except KeyError as exc:
        message = f"panel {name!r} references unknown anchor {exc}"
        raise ValueError(message) from exc
    return out


class PanelBoundary(TypedDict, total=False):
    panel: Required[str]
    edge: Required[Literal["left", "right", "top", "bottom"]]
    range: tuple[NonNegativeInt, NonNegativeInt] | None


@register(id="surface_panels")
def surface_panels(  # noqa: PLR0913
    panels: Mapping[str, PanelSpec],
    *,
    seams: Sequence[Sequence[PanelBoundary]] = (),
    check_seams_m: NonNegative | None = None,
    anchors: Mapping[str, Vec3] | None = None,
    quads: bool = False,
    thickness: NonNegative = 0.0,
    flow_attribute: str | None = None,
    body: Geometry | None = None,
    region: str | None = None,
    blend: Mapping[str, Any] | None = None,
    skeleton: Skeleton | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Build clothes from panels placed in 3D, sewn along their edges, as quads or with UVs and a lining.

    Sew named 3D panels into one surface with face regions, UV islands and optional inward lining.

    Use `quads=True` to keep the grid for subdivision. Only sewn edges share points. Each chart gives
    a grid of stable `point_ids` in row order. Direct calls return a uint64 array. For a saved step,
    use `np.asarray(chart["point_ids"], dtype=np.uint64)` to keep all bits. UVs stay separate.
    To write a direct report as JSON, call `.tolist()` on each ID array. Add thickness afterwards
    with `surface_shell`.
    To find nearly coincident unsewn edges, set `check_seams_m` with `quads=True`. The report lists
    `unsewn` runs of mutually nearest open edges with both endpoints within that distance. Each run gives
    its maximum gap `max_m` and paired panel edges `seam`. Inspect intentional slits before adding a run to
    `seams`. An empty list can miss gaps with unequal sample counts or staggered points along the borders.
    Each seam pairs two boundaries. Give `range=[first, last]` on either side to sew only that run of points,
    including both ends. Top is the first row, left the first column. A descending range reverses the
    pairing of samples, not the face winding. Adjacent faces must traverse their shared edge in opposite
    directions. To flip a panel while keeping the seam points in place, reverse its columns for a vertical
    seam and swap left with right, or reverse the row order for a horizontal seam and swap top with bottom.
    A quad seam needs at least two samples. Runs can meet at a corner but cannot reuse an edge.

    Supply `rows`, a body-projected `band`, or vertical `lines` of names in `anchors` as returned by
    `garment.panel_curves`. Each line gives one column of the grid. Optional fields are `columns`, `uvs` and `normals`.
    Optional `body` transfers skin weights (remapped to `skeleton.names` when `skeleton` is given) and
    `blend` mixes weights toward named joints. Returns the geometry and `{"charts": layout}`.

    >>> rows = [[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]]
    >>> cloth, report = surface_panels({"front": {"rows": rows}})
    >>> sorted(report["charts"])
    ['front']
    """
    names: tuple[str, ...] = (
        skeleton.names if skeleton is not None else (() if body is None else tuple(body.whole.get("joints", ())))
    )
    body_mesh = None if body is None else _remap_body_skin(body, names)
    spec: dict[str, Any] = {
        "panels": {key: _panel_rows(key, panel, anchors) for key, panel in panels.items()},
        "seams": seams,
        "quads": quads,
        "thickness": thickness,
        "flow_attribute": flow_attribute,
        "region": region,
        "blend": blend,
    }
    if check_seams_m is not None and not quads:
        message = "check_seams_m needs quads=True to identify the panel edges"
        raise ValueError(message)
    mesh, layout = native.surface_panels(spec, body=body_mesh, names=names)
    report: dict[str, Any] = {"charts": layout}
    if quads:
        for chart in layout.values():
            start = chart.pop("start")
            rows, cols = chart["rows"], chart["columns"]
            chart["point_ids"] = mesh["point_ids"][start : start + rows * cols].reshape(rows, cols)
    whole: dict[str, Any] = {"joints": names} if mesh.get("joints") is not None else {}
    g = packing.to_geometry(mesh, whole)
    if check_seams_m is not None:
        grids = {k: packing.id_rows(g.point["id"], v["point_ids"]) for k, v in layout.items()}
        report["unsewn"] = borders.unsewn(grids, g.point["position"], check_seams_m)
    return g, report


@register(id="surface_offset")
def surface_offset(cage: Geometry, *, distance_m: Finite, scale: str | None = None) -> tuple[Geometry, dict[str, Any]]:
    """Push a whole mesh outward or inward along its normals, as for a second skin or a layer of clothes.

    Offset a polygon cage along area-weighted vertex normals by `distance_m` in metres.

    Optional `scale` names a scalar point attribute multiplying `distance_m`. Preserves topology,
    stable IDs, attributes and `whole` data, recomputes corner normals and reports separation,
    flipped or collapsed triangles and crossings by stable ID.
    See also: `shape.offset`, `surface.surface_shell`, `garment.garment_shell`.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
    >>> moved, report = surface_offset(cage, distance_m=0.1)
    >>> round(float(moved.point["position"][0, 2]), 4)
    0.1
    """
    mesh, report = native.surface_offset(packing.from_geometry(cage), distance_m, scale=scale)
    return packing.to_geometry(mesh, cage.whole), report


def _roll_edges(  # noqa: PLR0913
    cage: Geometry, pairs: Any, *, thickness: float, height: float, seams: Mapping[str, float], scale: str | None
) -> Geometry:
    def rows(edges: Any) -> NDArray[np.intp]:
        return packing.id_rows(cage.point["id"], np.asarray(edges, dtype=np.uint64))

    # A seam can span several named runs. Lift their common endpoint only once.
    groups: dict[float, list[str]] = {}
    for name, lift in seams.items():
        groups.setdefault(lift, []).append(name)
    lines = [(rows(selection.edge_ids(cage, names)), lift) for lift, names in groups.items()]
    positions, extra = hem.roll(
        cage.point["position"],
        cage.corner["point"],
        cage.face["size"],
        cage.corner.get("normal"),
        rim=None if pairs is None else rows(pairs),
        height=height,
        seams=lines,
    )
    if scale is not None:
        if scale not in cage.point or cage.point[scale].ndim != 1 or not np.all(cage.point[scale] > 0):
            msg = f"shell scale {scale!r} must name a positive scalar point attribute. Omit scale for uniform thickness"
            raise ValueError(msg)
        extra *= cage.point[scale]
    if "_hem_scale" in cage.point:
        msg = "roll needs a free point attribute named _hem_scale. Rename that input column"
        raise ValueError(msg)
    local = (1 if scale is None else cage.point[scale]) + extra / thickness
    return cage.replace(point={"position": positions, "_hem_scale": local.astype(np.float32)})


@register(id="surface_shell")
def surface_shell(  # noqa: PLR0913
    cage: Geometry,
    *,
    thickness_m: Positive,
    scale: str | None = None,
    rim: str | Sequence[str | tuple[int, int]] | selection.Selector | None = None,
    roll_m: NonNegative = 0.0,
    seams_m: Mapping[str, NonNegative] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Solidify a sheet or cage: give it thickness, a closed rim and raised hems or seams, as for a jacket or armor.

    Thicken a polygon cage inward by `thickness_m`. The generated face regions are `front`, `lining` and
    `rim`. An input panel keeps its name: if `front` is taken, the new region is `shell.front`, and likewise
    for the other two. The report gives the generated names in `regions`. Edge names never conflict.

    Optional `scale` names a positive scalar point attribute multiplying `thickness_m`. Optional `rim`
    names the lines, lists the pairs of stable point IDs, or gives an edge `Selector` for the boundary edges to close
    (omit to close all). Named lines stay on the outer sheet, which keeps its IDs.
    Set `roll_m` for a raised hem at the closed edges, and `seams_m` for raised lines such as
    `{"placket": 0.001}`. At a junction the highest crest wins. The roll adds thickness and lifts the
    outer face. Its height falls off in metres along edges and eases off at tight turns. Start with
    `roll_m` between 0.5 and 1.5 times `thickness_m`, and no more than 1.5 mm, on a millimetre grid. Even
    a small roll can cross a nearby fold. Check `warnings`, `crossings` and `limit` before increasing the height.
    Textured cages keep front UV0. Lining and rim UV0 charts sit to its right, and UV1 packs the walls
    and rim into one tile for baking.
    Reports offset diagnostics, omitted attributes and level-1 Catmull-Clark limit thickness.
    For a cage that is subdivided or edited later: all faces are quads. For cloth in tight folds, where an inner side at
    full thickness would cross itself, use `garment.garment_shell`.
    See also: `surface.surface_offset`, `shape.offset`.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
    >>> shell, report = surface_shell(cage, thickness_m=0.1)
    >>> int(shell.face["region/rim"].sum()), report["limit"]["level"]
    (4, 1)
    """
    pairs = None if rim is None else selection.edge_ids(cage, rim, label="rim")
    if roll_m or seams_m:
        cage = _roll_edges(cage, pairs, thickness=thickness_m, height=roll_m, seams=seams_m or {}, scale=scale)
        scale = "_hem_scale"
    regions = {}
    swaps = {}
    for name in ("front", "lining", "rim"):
        regions[name] = name
        key = "region/" + name
        if key in cage.face:
            regions[name] = "shell." + name
            other = "region/" + regions[name]
            if other in cage.face:
                msg = (
                    f"shell needs a free region named {name} or {regions[name]}. "
                    "Rename one input region or start from the sheet before thickening"
                )
                raise ValueError(msg)
            swaps[key] = other
    # The thickness measurement uses the canonical names on both sides.
    if swaps:
        cage = cage.replace(face={**dict.fromkeys(swaps), **{other: cage.face[key] for key, other in swaps.items()}})
    mesh, report = native.surface_shell(packing.from_geometry(cage), thickness_m, scale=scale, rim=pairs)
    report["regions"] = regions
    shell = packing.to_geometry(mesh, cage.whole)
    if roll_m or seams_m:
        shell = shell.replace(point={"_hem_scale": None})
        # Folds can cross at level 1 without any roll, so that count stays in the report.
        if direct := report["crossings"]["count"]:
            report.setdefault("warnings", []).append(
                f"Raised shell self-intersections: {direct}. "
                "Reduce roll_m or seams_m and check the first crossing faces. If they persist at zero, "
                "check thickness_m and the space between folds."
            )
    if swaps:
        shell = shell.replace(face={k: shell.face[v] for a, b in swaps.items() for k, v in ((a, b), (b, a))})
    lines = [name for name in shell.edge if name.startswith(selection.REGION_PREFIX)]
    outer = np.isin(shell.point["id"], cage.point["id"])[shell.edge["point"]].all(axis=1) if lines else None
    return shell.replace(edge={name: shell.edge[name] & outer for name in lines}), report


@register(id="clearance", point_sources=points_from("geometry"))
def clearance(
    geometry: Geometry,
    surface: Geometry,
    *,
    clearance_m: Finite | Sequence[Finite],
    region: str | None = None,
    ids: int | str | Sequence[int | str] | selection.Selector | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Keep points a set distance off a surface, as a layer over the body: push out those too close to it or below it.

    Push points closer than `clearance_m` to `surface` (or `surface.face["region/<region>"]`) out to `clearance_m`.

    `clearance_m` is a signed distance, given once or per point. Negative values allow that much penetration.
    Points already meeting the requested clearance stay bit-for-bit untouched.
    `region` accepts bare or `'region/'`-prefixed names. Optional `ids` restricts the push to some points, by stable
    ID, line/landmark/face-region name, or a `Selector` expression. Transports normals and morphs.
    See also: `deform.resolve_clearance`, `deform.surface_conform`, `surface.surface_settle`.

    >>> from kata import Geometry
    >>> sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> moved, report = clearance(sheet, sheet, clearance_m=0.05)
    >>> report["moved"], round(report["max_m"], 4)
    (3, 0.05)
    """
    point_ids = geometry.point["id"]
    point_count = len(point_ids)
    per_point = [clearance_m] * point_count if isinstance(clearance_m, float) else clearance_m
    if len(per_point) != point_count:
        message = f"clearance_m needs a scalar or shape ({point_count},); got {len(per_point)} entries"
        raise ValueError(message)
    target_region = None if region is None else selection.region_name(region, label="region")
    mesh = packing.from_geometry(geometry)
    rows = packing.id_rows(point_ids, mesh["point_ids"])
    mask: list[bool] | None = None
    if ids is not None:
        resolved = selection.point_ids(geometry, ids, label="ids", allow_face_regions=True)
        matched_rows, _ = selection.lookup_ids(point_ids, resolved, name="ids", label="point", allow_scalar=True)
        mask = np.isin(mesh["point_ids"], point_ids[matched_rows]).tolist()

    wanted = [per_point[i] for i in rows]
    cleared, report = native.surface_clearance(mesh, packing.surface(surface), wanted, region=target_region, mask=mask)
    if report["moved"] == 0:
        return geometry, report
    return packing.to_geometry(cleared, geometry.whole), report


def _surface_with_ids(geometry: Geometry) -> dict[str, Any]:
    return packing.surface(geometry) | {
        "point_ids": geometry.point["id"],
        "face_ids": geometry.face["id"],
        "polygon_sizes": geometry.face["size"],
    }


def _normalize_contacts(contacts: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    normalized: list[Mapping[str, Any]] = []
    for idx, contact in enumerate(contacts):
        if isinstance(contact, Mapping) and "region" in contact and contact["region"] is not None:
            region = selection.region_name(contact["region"], label=f"contacts[{idx}]['region']")
            normalized.append({**contact, "region": region})
        else:
            normalized.append(contact)
    return normalized


def _prepare_colliders(
    contacts: Sequence[Mapping[str, Any]], colliders: Mapping[str, Geometry]
) -> dict[str, dict[str, Any]]:
    packed: dict[str, dict[str, Any]] = {}
    for contact in contacts:
        name = contact["part"]
        if name not in colliders:
            message = f"contact references missing collider {name!r}; given: {sorted(colliders)}"
            raise ValueError(message)
        if name not in packed:
            packed[name] = _surface_with_ids(colliders[name])
    return packed


def _mobility_rows(geometry: Geometry, by_id: Mapping[int, list[int]], key: Any) -> list[int]:
    pid = _decimal_int(key) if isinstance(key, str) else integer(key, "mobility key")
    if pid is None:
        pids = selection.point_ids(geometry, key, label=f"mobility[{key!r}]", allow_face_regions=True)
        return [row for pid in pids for row in by_id[int(pid)]]
    if pid not in by_id:
        message = f"unknown point ID {key}"
        raise ValueError(message)
    return by_id[pid]


@register(id="surface_settle", point_sources=points_from("geometry"))
def surface_settle(  # noqa: PLR0913
    geometry: Geometry,
    *,
    contacts: Sequence[SettleContactSpec | Mapping[str, Any]],
    iterations: Annotated[int, Range(ge=0, le=np.iinfo(np.uint32).max)],
    mobility: Annotated[float | Sequence[float] | Mapping[int | str, float], UNIT] | None = None,
    initial: Sequence[Vec3] | None = None,
    weld: bool = True,
    centroids: bool = False,
    stretch: UnitInterval = 1.0,
    bend: UnitInterval = 0.0,
    tether: UnitInterval = 0.0,
    rest: Geometry | None = None,
    **colliders: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Push cloth out of the body and keep it there, with little stretching and bending. There is no gravity.

    Project a surface sheet against frozen collider geometries with stretch, bend and tether constraints.

    Each contact entry names a collider keyword argument via `part`, plus optional `region` (bare or
    `'region/'`-prefixed), `side` (`closed`, `normal`, `reverse`, `unsigned`), `clearance` and `reach`.
    `mobility` accepts a scalar, a per-point `(N,)` array, or a mapping from point IDs or line/landmark/face-region
    names to weights (unspecified points default to `1.0`). Recomputes corner normals on displacement and reports
    `max_move_m`, and what `garment.garment_measure` finds `before` and `after`.
    See also: `deform.resolve_clearance`, `deform.surface_conform`, `surface.clearance`.

    >>> from kata import Geometry
    >>> body = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> cloth = Geometry.polygons([[0.1, 0.1, 0], [0.4, 0.1, 0], [0.1, 0.4, 0]], [[0, 1, 2]])
    >>> settled, report = surface_settle(
    ...     cloth, contacts=[{"part": "body", "side": "normal", "clearance": 0.0625}], iterations=5, body=body
    ... )
    >>> report["after"]["unresolved"]
    False
    """
    norm_contacts = _normalize_contacts(contacts)
    solve: dict[str, Any] = {
        "contacts": norm_contacts,
        "iterations": iterations,
        "weld": weld,
        "centroids": centroids,
        "stretch": stretch,
        "bend": bend,
        "tether": tether,
    }
    if isinstance(mobility, Mapping):
        point_ids = geometry.point["id"]
        by_id = packing.rows_by_id(point_ids)
        values = [1.0] * len(point_ids)
        for key, weight in mobility.items():
            for row in _mobility_rows(geometry, by_id, key):
                values[row] = weight
        mobility = values
    if mobility is not None:
        solve["mobility"] = mobility
    if initial is not None:
        solve["initial"] = initial
    rest_geom = geometry if rest is None else rest
    settled, report = native.surface_settle(
        _surface_with_ids(geometry),
        _surface_with_ids(rest_geom),
        solve,
        _prepare_colliders(norm_contacts, colliders),
    )
    if report["max_move_m"] > 0.0:
        return (
            geometry.replace(
                point={"position": settled["positions"]},
                corner={"normal": settled["normals"][geometry.corner["point"]]},
            ),
            report,
        )
    return geometry, report


def _validate_discrete_region_array(vals: NDArray[Any], label: str) -> NDArray[Any]:
    if vals.ndim != 1:
        message = f"{label} must be 1D, got shape {vals.shape}"
        raise ValueError(message)
    if not (np.issubdtype(vals.dtype, np.integer) or vals.dtype == np.dtype(bool)):
        message = f"{label} must have an integer or bool dtype, got {vals.dtype}"
        raise ValueError(message)
    return vals


def _resolve_heat_regions(surface: Geometry, region_attr: str | None) -> tuple[list[int] | None, list[int] | None]:
    if region_attr is None:
        return None, None
    point_key = (
        region_attr
        if region_attr in surface.point
        else (f"region/{region_attr}" if f"region/{region_attr}" in surface.point else None)
    )
    if point_key is not None:
        vals = _validate_discrete_region_array(np.asarray(surface.point[point_key]), f"point attribute {point_key!r}")
        return [int(v) for v in vals.tolist()], None
    face_key = (
        region_attr
        if region_attr in surface.face
        else (f"region/{region_attr}" if f"region/{region_attr}" in surface.face else None)
    )
    if face_key is not None:
        vals = _validate_discrete_region_array(np.asarray(surface.face[face_key]), f"face attribute {face_key!r}")
        tri_faces = packing.triangle_faces(surface)
        return None, [int(v) for v in vals[tri_faces].tolist()]
    available = sorted(set(surface.point) | set(surface.face))
    message = f"region_attr {region_attr!r} not found in surface.point or surface.face; available: {available}"
    raise ValueError(message)


_CORNER_FIELD_NDIM = 3
_EDGE_PAIR_LEN = 2


def _parting_edges_payload(surface: Geometry, parting_edges: Any) -> list[list[int]] | None:
    if parting_edges is None:
        return None
    resolved = selection.edge_ids(surface, parting_edges, label="parting_edges")
    if isinstance(resolved, str | bytes | bytearray | Mapping) or not isinstance(resolved, Sequence | np.ndarray):
        message = (
            f"parting_edges must be line names, pairs of point IDs, or an edge Selector, got {type(resolved).__name__}"
        )
        raise TypeError(message)
    if isinstance(resolved, np.ndarray) and resolved.ndim == 0:
        message = "parting_edges must be line names, pairs of point IDs, or an edge Selector, got 0D array"
        raise TypeError(message)
    payload: list[list[int]] = []
    for pair in resolved:
        ids = packing.parse_uint64_ids(pair, name="parting_edges", allow_empty=False)
        if len(ids) != _EDGE_PAIR_LEN:
            message = f"parting_edges entries must be pairs of point IDs, got length {len(ids)}"
            raise ValueError(message)
        payload.append([int(ids[0]), int(ids[1])])
    return payload


@query(id="vector_heat_field")
def vector_heat_field(
    surface: Geometry,
    constraints: _FieldConstraints,
    *,
    parting_edges: str | Sequence[str | tuple[int, int]] | selection.Selector | None = None,
    region_attr: str | None = None,
    level: Literal["vertex", "corner"] = "vertex",
) -> NDArray[np.float32]:
    """Spread a few given directions smoothly over a surface, as the flow of hair on a scalp.

    Interpolate sparse `(point_xyz, direction_xyz)` tangent constraints across a manifold surface.

    Projects each constraint direction into the nearest surface vertex tangent plane and solves tangent
    transport via the Vector Heat Method. With `level="vertex"` (default), returns `(N_verts, 3)` unit
    3D tangent vectors aligned with `surface.point["position"]`. With `level="corner"`, returns a plain
    `(N_tris, 3, 3)` `float32` per-triangle-corner field preserving distinct seam-side vectors across
    barriers for lossless consumption by `surface_trace_guides(field=...)` (including across `Character`
    / `Store` caching). Optional `parting_edges` (named line(s), edge `Selector`, or undirected pairs of
    stable surface point IDs) slits the mesh topologically along the barrier seam, and optional `region_attr`
    (discrete `point` or `face` integer/bool attribute) runs independent per-region Connection Laplacian solves
    so opposing tangent constraints never blur or cancel to zero. For zero-crossing seam isolation during tracing,
    use `parting_edges` or a `face`-level `region_attr` (a `point`-level `region_attr` leaves boundary
    triangles straddling two point labels). Rejects non-manifold surfaces.

    >>> from kata import Geometry
    >>> pts = [[x, y, 0.0] for y in range(3) for x in range(3)]
    >>> tris = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]]
    >>> sheet = Geometry.polygons(pts, tris)
    >>> field = vector_heat_field(sheet, [([1.0, 1.0, 0.0], [1.0, 0.0, 0.0])])
    >>> field.shape, round(float(field[4, 0]), 3)
    ((9, 3), 1.0)
    """
    packed = packing.surface(surface)
    packed["point_ids"] = surface.point["id"]
    point_regions, triangle_regions = _resolve_heat_regions(surface, region_attr)
    edges_payload = _parting_edges_payload(surface, parting_edges)
    return native.vector_heat_field(
        packed,
        constraints,
        parting_edges=edges_payload,
        point_regions=point_regions,
        triangle_regions=triangle_regions,
        level=level,
    )


@register(id="scatter_points")
def scatter_points(  # noqa: PLR0913
    surface: Geometry,
    *,
    count: PositiveInt | None = None,
    min_spacing_m: Positive | None = None,
    density_attr: str | None = None,
    region_attr: str | None = None,
    seed: UInt64 = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Spread points evenly over a surface, as roots for hair or places for studs.

    Scatter deterministic weighted Poisson-disk / blue-noise points on a manifold triangle surface.

    Provide `count` (exact-count weighted sample elimination), `min_spacing_m` (strict spatial-hash
    Poisson-disk minimum spacing in metres), or both. Optional `density_attr` (nonnegative point or face
    scalar) weights sampling density and optional `region_attr` (discrete point or face label) populates
    the output `region` column. Returns a faceless point-cloud `Geometry` (`whole["deliver"] == False`)
    carrying `position`, `normal`, `face_id` (0-based triangle index), `barycentric`, `region`, and
    `curve_root_uv` (barycentrically interpolated from `surface.corner["uv"]` when present), directly consumable
    as `roots` by `surface.surface_trace_guides` and `curve.interpolate_guides`.

    >>> from kata import Geometry
    >>> sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    >>> pts, report = scatter_points(sheet, count=16, seed=7)
    >>> report["points"], pts.point["position"].shape, pts.whole["deliver"]
    (16, (16, 3), False)
    """
    spec: dict[str, Any] = {
        "count": count,
        "min_spacing_m": min_spacing_m,
        "density_attr": density_attr,
        "region_attr": region_attr,
        "seed": seed,
    }
    mesh, report = native.surface_scatter_points(packing.from_geometry(surface), spec)
    return packing.to_geometry(mesh, {"deliver": False}), report


@query(id="heat_distance")
def heat_distance(surface: Geometry, seeds: _Points) -> NDArray[np.float64]:
    """Measure distances along a surface from given points, not through the air.

    Compute smooth geodesic distances from 3D `seeds` across a manifold surface via the Heat Method.

    Each seed point is projected onto the nearest surface vertex. Returns `(N,)` non-negative distances
    in metres aligned with `surface.point["position"]`.

    >>> from kata import Geometry
    >>> pts = [[x, y, 0.0] for y in range(3) for x in range(3)]
    >>> tris = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]]
    >>> sheet = Geometry.polygons(pts, tris)
    >>> dists = heat_distance(sheet, [[0.0, 0.0, 0.0]])
    >>> dists.shape, bool(dists[8] > dists[0])
    ((9,), True)
    """
    return native.heat_distance(packing.surface(surface), seeds)


@query(id="tufted_fiedler")
def tufted_fiedler(surface: Geometry) -> NDArray[np.float64]:
    """Get a value that runs from one end of a mesh to the other, as from root to tip of a hair strand without UVs.

    Compute the normalized `[0, 1]` Fiedler scalar field via the tufted intrinsic Delaunay Laplacian.

    Supports open boundaries and non-manifold triangle surfaces; requires a single connected component.

    >>> from kata import Geometry
    >>> pts = [[x, y, 0.0] for y in range(2) for x in range(4)]
    >>> tris = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6]]
    >>> strip = Geometry.polygons(pts, tris)
    >>> vals = tufted_fiedler(strip)
    >>> round(float(vals.min()), 4), round(float(vals.max()), 4)
    (0.0, 1.0)
    """
    return native.tufted_fiedler(packing.surface(surface))


def _curve_point_owners(n_points: int, edge_points: NDArray[Any]) -> NDArray[np.intp]:
    owner = np.full(n_points, -1, dtype=np.intp)
    in_deg = np.zeros(n_points, dtype=np.intp)
    nxt = np.full(n_points, -1, dtype=np.intp)
    for u_raw, v_raw in np.asarray(edge_points, dtype=np.intp).reshape(-1, 2):
        u, v = int(u_raw), int(v_raw)
        nxt[u] = v
        in_deg[v] += 1
    chain_idx = 0
    for pt in range(n_points):
        if in_deg[pt] == 0:
            cur = pt
            while cur != -1 and owner[cur] == -1:
                owner[cur] = chain_idx
                cur = int(nxt[cur])
            chain_idx += 1
    return owner


def _carry_root_attributes(traced: Geometry, roots: Geometry) -> Geometry:
    carried_keys = [col for col in roots.point if col in ("region", "curve_root_uv") or col.startswith("region/")]
    if not carried_keys:
        return traced
    n_roots = len(roots.point["position"])
    n_pts = len(traced.point["position"])
    edge_pts = traced.edge.get("point")
    if n_roots == 0 or n_pts == 0 or edge_pts is None or len(edge_pts) == 0:
        return traced
    owners = _curve_point_owners(n_pts, edge_pts)
    if bool((owners < 0).any()) or int(owners.max()) >= n_roots:
        return traced
    extra_point = {col: np.asarray(roots.point[col])[owners] for col in carried_keys}
    return traced.replace(point=extra_point)


_POSITIONS_DIM = 2
_XYZ = 3
_ORDERS = ("next", "previous")
Boundary = str | Sequence[float] | Sequence[Sequence[float]] | NDArray[Any] | CurveSpec


class StripProfile(TypedDict):
    """Width, crest height, lateral offset as a fraction of width, and directions across each section."""

    width_m: Sequence[NonNegative]
    crest_m: Sequence[NonNegative]
    bias: Annotated[Sequence[float], Range(gt=-0.5, lt=0.5)]
    across: Sequence[Vec3]


class RowSpec(TypedDict, total=False):
    """Crosswise start and end lines, in matching order. Distances in metres, fractions from root to tip."""

    start: Required[Boundary]
    end: Required[Boundary]
    count: Required[PositiveInt]
    widths: Sequence[Positive]
    split_u: Annotated[float | Sequence[float], UNIT]
    crest_m: Annotated[float | Sequence[float], ABOVE_ZERO]
    lift_profile: Sequence[NonNegative]
    detach_u: Annotated[float, Range(gt=0, le=1)]
    through: Sequence[Boundary]
    profiles: Sequence[StripProfile]
    tip_turn_deg: Annotated[float, Range(gt=-90, lt=90)]
    bias: Annotated[float, Range(gt=-0.5, lt=0.5)]
    asymmetry: UnitInterval
    width_overlap: Positive
    accents: bool
    taper_from: Annotated[float, Range(ge=0, lt=1)]
    over: Literal["next", "previous"] | Sequence[tuple[int | str, int | str]]


def _boundary(surface: Geometry, value: Any, label: str) -> NDArray[np.float64]:
    if isinstance(value, str):
        try:
            line, closed = selection.region_edge_polyline(surface, value, label=label)
        except ValueError as error:
            message = f"{error}. Pick points with Picture.points_at and pass them or a fitted curve from curve_trace"
            raise ValueError(message) from None
    elif isinstance(value, Mapping):
        samples = native.curve_sample(value, None, None, None, None)["samples"]
        line = np.asarray([sample["point"] for sample in samples], dtype=float)
        closed = value.get("closed", False)
    else:
        line = np.atleast_2d(np.asarray(value, dtype=float))
        closed = False
    if not line.size or line.ndim != _POSITIONS_DIM or line.shape[1] != _XYZ or not np.isfinite(line).all():
        message = f"{label} needs an edge name, a point, a line or a curve"
        raise ValueError(message)
    return np.vstack([line, line[0]]) if closed and not np.array_equal(line[0], line[-1]) else line


def _resolve_rows(surface: Geometry, rows: Mapping[str, RowSpec], *, mirror: bool) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for name, row in rows.items():
        if not all(k in row for k in ("start", "end", "count")):
            message = f"{name} needs start, end and count"
            raise ValueError(message)
        if unknown := row.keys() - RowSpec.__annotations__.keys():
            message = f"{name}: unknown row fields {sorted(unknown)}. See kata.spec('RowSpec')"
            raise ValueError(message)
        if "profiles" in row:
            extra = row.keys() - {"start", "end", "through", "profiles", "count", "split_u", "over"}
            if extra:
                message = f"{name}: {sorted(extra)} cannot change fitted strips. Edit profiles or the transverse lines"
                raise ValueError(message)
        over = row.get("over")
        if over is not None and (not isinstance(over, Sequence) or (isinstance(over, str) and over not in _ORDERS)):
            message = f"{name}.over needs 'next', 'previous' or pairs [above, below], got {over!r}"
            raise ValueError(message)
        if "through" in row and len(row["through"]) > 1 and all(np.asarray(x).shape == (_XYZ,) for x in row["through"]):
            message = f"{name}.through expects a list of lines. Wrap one line as through=[line]"
            raise ValueError(message)
        resolved[name] = {
            k: _boundary(surface, v, f"{name}.{k}") if k in {"start", "end"} else v for k, v in row.items()
        }
        if "through" in row:
            resolved[name]["through"] = [_boundary(surface, line, f"{name}.through") for line in row["through"]]
    if mirror:
        mesh_mirror.need_sides(rows)
        resolved = mesh_mirror.both_sides(resolved, "start", row_kernel.reflect).items
    return resolved


def _reject_unused(options: Mapping[str, bool]) -> None:
    if ignored := [key for key, changed in options.items() if changed]:
        message = f"Fitted rows cannot use {ignored}. Edit their profiles or transverse lines instead"
        raise ValueError(message)


_GUIDE_LENGTH_M = 0.2
_GUIDE_LIFT_PROFILE = (0.0,)
_GUIDE_FREE_TURN_M = 0.035
_GUIDE_FREE_DIR = (0.0, -1.0, 0.0)
_GUIDE_WIDTH_M = 0.02
_GUIDE_THICKNESS_M = 0.005


@register(id="surface_trace_guides", point_sources=points_from("roots"))
def surface_trace_guides(  # noqa: PLR0913
    surface: Geometry,
    *,
    roots: Geometry | ArrayLike | None = None,
    rows: Mapping[str, RowSpec] | None = None,
    mirror: bool = False,
    smooth_radius_m: NonNegative = 0.0,
    field_constraints: _FieldConstraints | None = None,
    field: Sequence[Vec3] | Sequence[tuple[Vec3, Vec3, Vec3]] | None = None,
    parting_edges: str | Sequence[str | tuple[int, int]] | selection.Selector | None = None,
    region_attr: str | None = None,
    length_m: Positive = _GUIDE_LENGTH_M,
    step_m: Positive = 0.02,
    lift_profile: Sequence[NonNegative] = _GUIDE_LIFT_PROFILE,
    detach_u: Annotated[float, Range(gt=0, le=1)] | None = None,
    free_dir: Vec3 = _GUIDE_FREE_DIR,
    free_turn_m: Positive = _GUIDE_FREE_TURN_M,
    width_m: Positive = _GUIDE_WIDTH_M,
    thickness_m: Positive = _GUIDE_THICKNESS_M,
    clearance_m: NonNegative = 0.002,
    obstacles: Sequence[Geometry] = (),
) -> tuple[Geometry, dict[str, Any]]:
    """Lay rows of hair locks, feathers or overlapping pleats between lines, or grow guides from roots.

    For a silhouette drawn in space, start with `rows={"side": dict(start=part, through=[widest], end=hem, count=6)}`.
    Use `surface_grid_curves` when the strips are already laid out on an existing surface grid.
    Give `rows` instead of `roots` for named left, right and crest paths ready for `hair_sheet(pairs="named")`.
    Each row has `start`, `end` and `count`. Either line can be a named edge region, a curve from `curve_fit`
    (its `curve`), rough XYZ points in metres, one point for a fan, or a ring repeating its first point.
    Follow the same direction on both lines. `widths` are positive ratios across the row. `split_u` tells
    where neighbours part, one fraction or one per internal edge. At 1 they stay together to the end.
    Pass `tip="blunt_cap"` to keep the full width there. `back/edge/3` names the shared part of
    `back/2/B` and `back/3/A`. Round a closed ring the last strip meets the first at `back/edge/0`. All numbering
    begins at zero. `crest_m` gives a height or a profile along
    each crest. Otherwise the relief varies across the row with the boundary spacing.
    `lift_profile` sets the distance from the surface. With `detach_u`, paths leave the surface towards
    the end. `smooth_radius_m` fairs the support before tracing, to ignore detail such as eye sockets.
    To set the silhouette directly, give `through=[widest, ...]` between start and end. Each is another
    crosswise line. The paths pass through these in space, independent of the support and its lift profile.
    With `mirror=True`, a row called `side.L` gives `side.R` too. Its `asymmetry` varies the reflected
    spacing by up to that fraction while keeping the same boundaries.

    `width_overlap` multiplies the width of independent strips. `over="next"` lays each over the next,
    `"previous"` reverses it. Or give [above, below] pairs by strip index or row name. Each strip tilts by
    `clearance_m` between its rims without stacking the offsets along the row. With overlap or ordering,
    edges are independent by
    default. Otherwise they share their first half. `taper_from` sets the earliest narrowing along the
    path. Width and thickness taper together to a fine point. `step_m` sets sampling. Rows derive
    their length and width from the lines. Choose `accents=False` to turn off automatic relief variation.
    On overlapping strips `split_u=1` keeps the full width without joining the sides. For a cut hem, use
    `tip="blunt_cap"` on the loft. It restores the width and thickness before narrowing.
    For fitted rows, `profiles` supplies a section history for each strip,
    and every crosswise line gives one centre per strip. The end line gives each tip its own destination.
    Edit the section profiles and crosswise lines directly. Fitted rows accept `split_u` and `over`,
    with `step_m` and `clearance_m` on the step. Surface-following and drawn profile options do not apply.
    On drawn rows `bias` shifts the crest toward B by this fraction of the width. An optional
    `tip_turn_deg` bends the free end of a detached path while keeping its destination. The default
    adds no bend. The report gives `end_error_m` by strip name.

    Trace directed surface-hugging guide curves with lift profile and obstacle clearance.

    Accepts `roots` either as an `(M, 3)` array or as a faceless point-cloud `Geometry` (such as the output
    of `surface.scatter_points`). When `roots` is a `Geometry`, carries per-root `region`, `curve_root_uv`,
    and `region/*` columns onto every point of each traced guide curve. Accepts `field` as `(N_verts, 3)`
    or per-triangle-corner `(N_tris, 3, 3)` / `(N_tris * 3, 3)` (as returned by
    `surface.vector_heat_field(..., level="corner")`), or solves directly from `field_constraints` with
    optional `parting_edges` (named line(s), edge `Selector`, or point-ID pairs) and `region_attr` using
    per-triangle-corner interpolation. For zero-crossing seam isolation, use `parting_edges` or a `face`-level
    `region_attr` (not `point`-level, since boundary triangles straddle two point labels). Rejects non-manifold
    `surface` meshes explicitly. A guide follows the field until it reaches the end of `surface` or the share `detach_u`
    of its length, and turns towards `free_dir` from there. `free_turn_m` is the length in which the angle between them
    falls to about 40%: short for hair that drops at once, long for a wide arc. A guide that points straight away from
    `free_dir` does not turn, as no side is nearer.

    A guide starts on `surface`, rises above it by `lift_profile` and keeps `clearance_m` from `obstacles`. From one
    that is nearer than that at the root it gets away within the first 15% of the length. Where a guide comes to an
    obstacle, or back to `surface`, it bends aside and goes on along it. It does so in an arc of half `free_turn_m`,
    or in a tighter one if there is no room for that. All of this goes by length, so `step_m` does not change the
    shape of a guide. It only says how far apart its points are. The lines between points far apart cut through what
    it goes around.

    A low roof can press a guide down to half its thickness above the surface, or to the requested lift if less,
    even after it lets go. Once clear, it rises back to the profile. A hanging guide can roll a wide strip to rest
    on a support. Guides choose their paths independently, so close roots can still part on a sharp ridge.
    Clearance applies to the guide line. Check the edges of a swept strip and try a shorter step at thin obstacles.

    A guide goes over a low and wide obstacle, such as a hair band, and around one that is narrow or high,
    such as an ear or a horn. Low is what it gets over within the arc in which it
    bends aside. Where there is no way around, as with the brim of a hat, it goes over that too. Where it finds no way
    at all, `stuck` in the report lists it, and `through` lists the guides that went through an obstacle, as they do
    through an open sheet that they meet from behind. `warnings` names both. `max_clearance_push_m` is the furthest
    that `obstacles` moved a point. Past an obstacle the whole rest of a guide moves along, so it can be much more
    than the size of the obstacle. Outputs a directed edge-curve `Geometry` (`whole["deliver"] == False`) with
    `curve_width`, `curve_thickness`, `curve_twist` and `curve_normal`.

    >>> from kata import Geometry
    >>> pts = [[x * 0.1, y * 0.1, 0.0] for y in range(4) for x in range(4)]
    >>> tris = [
    ...     tri
    ...     for y in range(3)
    ...     for x in range(3)
    ...     for a, b, c, d in [(y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x)]
    ...     for tri in ([a, b, c], [a, c, d])
    ... ]
    >>> sheet = Geometry.polygons(pts, tris)
    >>> curves, report = surface_trace_guides(
    ...     sheet,
    ...     roots=[[0.05, 0.15, 0.0]],
    ...     field_constraints=[([0.15, 0.15, 0.0], [1.0, 0.0, 0.0])],
    ...     length_m=0.15,
    ...     step_m=0.05,
    ... )
    >>> report["curves"], curves.whole["deliver"]
    (1, False)
    """
    if mirror and roots is not None:
        message = "mirror=True needs named rows, not roots"
        raise ValueError(message)
    if (roots is None) == (rows is None) or rows == {}:
        message = "Give either roots for independent paths or rows with start, end and count"
        raise ValueError(message)
    if rows and all("profiles" in row for row in rows.values()):
        unused = {
            "smooth_radius_m": bool(smooth_radius_m),
            "length_m": length_m != _GUIDE_LENGTH_M,
            "lift_profile": tuple(lift_profile) != _GUIDE_LIFT_PROFILE,
            "free_turn_m": free_turn_m != _GUIDE_FREE_TURN_M,
            "free_dir": tuple(free_dir) != _GUIDE_FREE_DIR,
            "width_m": width_m != _GUIDE_WIDTH_M,
            "thickness_m": thickness_m != _GUIDE_THICKNESS_M,
            "detach_u": detach_u is not None,
            "obstacles": bool(obstacles),
            "field": field is not None,
            "field_constraints": field_constraints is not None,
            "region_attr": region_attr is not None,
            "parting_edges": parting_edges is not None,
        }
        _reject_unused(unused)
    roots_array = roots.point["position"] if isinstance(roots, Geometry) else roots
    if roots_array is not None:
        roots_array = _POSITIONS.check("roots", roots_array)
    point_regions, triangle_regions = _resolve_heat_regions(surface, region_attr)
    edges_payload = _parting_edges_payload(surface, parting_edges)
    resolved_field: Any = field
    if resolved_field is not None:
        field_arr = np.asarray(resolved_field, dtype=np.float64)
        if field_arr.ndim == _CORNER_FIELD_NDIM and field_arr.shape[1:] == (3, 3):
            resolved_field = field_arr.reshape(-1, 3)

    spec: dict[str, Any] = {
        "roots": roots_array,
        "field_constraints": field_constraints,
        "field": resolved_field,
        "parting_edges": edges_payload,
        "point_regions": point_regions,
        "triangle_regions": triangle_regions,
        "length_m": length_m,
        "step_m": step_m,
        "lift_profile": lift_profile,
        "detach_u": detach_u,
        "free_dir": free_dir,
        "free_turn_m": free_turn_m,
        "width_m": width_m,
        "thickness_m": thickness_m,
        "clearance_m": clearance_m,
    }
    packed_surface = packing.surface(surface)
    packed_surface["point_ids"] = surface.point["id"]
    obs_meshes = [packing.surface(obs) for obs in obstacles] if obstacles else None
    if smooth_radius_m:
        pos = packed_surface["positions"]
        delta, _ = native.fair(pos, packed_surface["indices"], np.ones(len(pos)), radius_m=smooth_radius_m)
        packed_surface["positions"] = (pos + delta).astype(np.float32)
    if rows is not None:
        resolved = _resolve_rows(surface, rows, mirror=mirror)
        point, edge, report = row_kernel.layout(packed_surface, spec, resolved, obs_meshes)
        return Geometry(point=point, edge=edge, whole={"deliver": False}), report
    mesh, report = native.surface_trace_guides(packed_surface, spec, obstacles=obs_meshes)
    told = {"stuck": "run on the spot, as they find no way past an obstacle", "through": "go through an obstacle"}
    report["warnings"] = [
        f"{len(report[key])} of {report['curves']} guides {what}, the first from root {report[key][0]}"
        for key, what in told.items()
        if report[key]
    ]
    traced = packing.to_geometry(mesh, {"deliver": False})
    if isinstance(roots, Geometry):
        traced = _carry_root_attributes(traced, roots)
    return traced, report


LinePlace = float | str | Sequence[str | float]
_StripStart = Annotated[float, Range(ge=0, lt=1)]
_StripSize = Annotated[float | Sequence[float], AT_LEAST_ZERO]


class StripSpec(TypedDict, total=False):
    """One strip of a surface, for `surface.surface_grid_curves`. A place is a line's number, its name, or both parts of
    `[name, offset]`."""

    across: Sequence[LinePlace]
    tip: Sequence[LinePlace]
    curl_deg: Finite | Sequence[Finite] | None
    bend_from: _StripStart | None
    taper_from: _StripStart | None
    tip_width: UnitInterval | None
    width: _StripSize | None
    thickness: _StripSize | None
    cut: Sequence[tuple[UnitInterval, UnitInterval]] | None
    root: Finite | None
    lift_m: Finite | None


def _mirrored_place(place: LinePlace, name: str) -> LinePlace:
    if isinstance(place, str):
        return mesh_mirror.swap_side_name(place)
    if isinstance(place, Sequence):
        line, offset = place
        return [mesh_mirror.swap_side_name(str(line)), -float(offset)]
    message = f"strip {name}: only places by the name of a line can be mirrored, not the number {place}"
    raise ValueError(message)


def _mirrored_strip(strip: Mapping[str, Any], name: str) -> dict[str, Any]:
    left, right = strip["across"]
    out = {**strip, "across": [_mirrored_place(right, name), _mirrored_place(left, name)]}
    if "tip" in strip:
        out["tip"] = [_mirrored_place(strip["tip"][0], name), strip["tip"][1]]
    if "cut" in strip:
        out["cut"] = strands.turned(strip["cut"])
    return out


def _checked_strips(strips: Mapping[str, Any]) -> dict[str, dict[str, Any] | None]:
    for name, strip in strips.items():
        across = None if strip is None else strip.get("across")
        if across is not None and (isinstance(across, str) or len(across) != len(("from", "to"))):
            message = f"strip {name}: `across` takes two places, from which line to which it runs, not {across!r}"
            raise ValueError(message)
    return strands.outlined({f"{name}": strip for name, strip in strips.items()})


def _oddly_named(made: mesh_mirror.Sides, lines: Sequence[str]) -> list[str]:
    """Warnings of strips over the middle that say a side, and of strips beside it that say none."""
    swap = mesh_mirror.swap_side_name

    def onto_itself(places: Sequence[LinePlace]) -> bool:
        """Whether a strip and its mirror image mostly lie on one another."""
        named = [(place, 0.0) if isinstance(place, str) else place for place in places]
        if not all(isinstance(place, Sequence) and swap(str(place[0])) in lines for place in named):
            return False
        ends = [[lines.index(str(line)), float(offset)] for line, offset in cast("list[tuple[str, float]]", named)]
        there = [[lines.index(swap(str(line))), -float(offset)] for line, offset in cast("list[Any]", named)]
        (a, b), (d, c) = map(sum, ends), map(sum, there)
        return bool(min(b, d) - max(a, c) > _MOSTLY * min(b - a, d - c))

    found = [
        f"strip {name} lies on {swap(name)}, which it is the mirror image of: a strip over the middle needs no side in "
        "its name"
        for name in made.mirrored
        if onto_itself(made.items[name]["across"])
    ]
    alone = [
        name
        for name, strip in made.items.items()
        if swap(name) == name
        and not any(isinstance(place, (int, float)) for place in strip["across"])
        and not onto_itself(strip["across"])
    ]
    if alone:
        found.append(
            "these strips lie beside the middle and have no mirror image, since their names say no side as "
            f"{alone[0]}.L does: {', '.join(alone)}. If one is meant for one side only, name it {alone[0]}.L and give "
            f'"{alone[0]}.R": None'
        )
    return found


@register(id="surface_grid_curves", live=("surface", "body"), point_sources=points_from("surface"))
def surface_grid_curves(  # noqa: PLR0913
    surface: Geometry,
    *,
    strips: Mapping[str, StripSpec | None] | SupportsIndex | None = None,
    mirror: bool = False,
    body: Geometry | None = None,
    away_from: Vec3 | None = None,
    lift_m: Finite = 0.0,
    tilt_deg: Finite = _TILT_DEG,
    thickness: _StripSize | None = None,
    width_overlap: Positive = 1.0,
    steps: Annotated[int, Range(ge=2)] | None = None,
    root_point: Vec3 | None = None,
    spacing_m: Positive | None = None,
    field_constraints: _FieldConstraints | None = None,
    field: Sequence[Vec3] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Cut a surface into strips for locks of hair, pleats or ribbons: curves for `hair_cards` that lie on it.

    Say which part of the surface each strip covers and where its tip lands. It then lies on the surface, faces out,
    takes its width from the surface and bends more towards its tip. Change the surface and every strip follows. This
    works for locks of hair as for pleats and ribbons. The keys of a strip:

    - `across`: from which line to which it covers the surface, e.g. `[["ear", 0.25], "back"]` or `[2.25, 3]`.
    - `tip`: the line and the length its tip lands on, e.g. `["back", 0.9]`. Default: straight down to 1.
    - `curl_deg`: how far its lower end turns away from the surface. Negative curls it in. Its length stays. A list of
      angles is reached one after the other: `[50, -20]` flicks out and comes back in.
    - `bend_from`: the share of its length above which it runs straight. Below, it bends to its tip and curls, so a late
      start gives a hook. By default it bends sideways from the root on and curls from 0.4.
    - `taper_from` and `tip_width`: the share of its length above which it keeps its width, and the share of its width
      left at its tip: 0 for a point, more for a flat end. Without them it goes by those of `hair.hair_cards`.
    - `width`: how wide it is, as a multiple of the width it has from the surface. A list goes evenly from root to tip
      and says itself what is left there: `[0.7, 1, 1.2, 0]` is full in its lower half and ends in a point.
    - `thickness`: its height as a share of its width, as for the whole layer below, or a list from root to tip.
    - `cut`: the outline of its end where that is neither a point nor straight, from left to right as seen from outside
      with the root on top, as corners of a share of its width and one of its length: `[[0, 1], [1, 0.9]]` is aslant.
      `hair.hair_cards` has a table of the ends.
    - `root`: the length it starts at. Default: 2 mm past the root edge, which closes a parting. A strip that starts
      further down comes out from under its neighbors.
    - `lift_m`: its distance from the surface, on top of the layer's.

    Say one side and the other one comes by itself. With `mirror=True`, `"lock.L"` makes a `"lock.R"` between the lines
    of the opposite names. Where that one differs, give only what is different, be it `across` or anything else, as in
    `"lock.R": {"curl_deg": 30}`: all else follows `"lock.L"`, also when that changes, and the tip moves along with
    an `across` of its own. None for a key takes the usual
    value, and `"lock.R": None` leaves the strip out. `report["sides"]` says which strips were made and what others give
    themselves.

    Lines are the named lines of the surface, such as the sections of `surface_loft`. Give a line by its name, by its
    name and an offset towards the next one (`["ear", 0.5]` lies halfway), or by its number from 0. Numbers shift when a
    line is added in between, names do not. An offset counts lines, so keep it below 1, or it shifts as well.
    `report["lines"]` lists them in order: that of the sections, or on a surface not made by a loft from left to right
    as seen from outside with the root edge on top. To rename a line, change the strips that name it in the same call:
    `c.revise({"shell": {"curves": curves}, "locks": {"strips": strips}})`. The borders of a surface
    without named lines are 0 and 1. Around a closed surface the count goes on past the seam.

    Lengths run from 0 at the root edge to 1 at the far one, and on beyond it. A lofted surface has its root edge at
    the first points of its open sections, or at its first closed one. On other surfaces it is the highest edge.
    `root_point` picks the edge nearest to it instead. A positive integer for `strips` cuts that many equal strips.
    The surface must be a quad grid.

    Strips face the outer side of the surface. With `body`, the head or figure that wears it, that is the side to which
    the layer can be lifted off it, and for a tail or a tube the one away from its own middle. Clothes that `body` wears
    make no difference, not even a hood over the hair. Give the whole figure if the surface reaches beyond the head.
    Without `body` it is the side to which the surface bends across its lines. A warning says where that is a guess. To
    settle it yourself, give `away_from`: a point that the strips face away from, such as the middle of the head, or of
    the tail. `report["outer"]` says how it came out, so look at it once: `faces` in words (+x is left, +z front),
    `away_from_body`, how far lifting the layer takes it away from the body (1 straight away, -1 straight at it), and
    `from_body_m`, the mean distance of the strips from the body, below 0 inside it. For a tail or a tube, and for what
    hangs straight below the body, `away_from_body` is near 0, and that is right.

    `lift_m` moves the whole layer off the surface, negative inwards, growing from 0 at the root edge. Strips that
    overlap lean by `tilt_deg` like roof tiles: those nearer the middle of the surface lie on top, mirrored on both
    sides. A negative angle puts them below.

    The surface is the outside of the hair: strips have their full height below it, so draw the lines where the
    silhouette is. Without `thickness` they are as thick as the locks of game models: 6 mm where a strip is 10 mm wide,
    14 at 30 and 30 at 80, thinner at the root and the tip. One number is a share of the width with the same thinner
    ends, a list from root to tip is taken as it is.

    `report["warnings"]` names strips that are too narrow or turn over. `report["strips"]` has their sizes. The curves
    come in the order in which they lie side by side.

    Without `strips`, curves follow the flow of any manifold surface, `spacing_m` apart. The flow leads away from
    `root_point`, or from the highest point, unless `field_constraints` or `field` give its direction.

    >>> from kata.algorithms.surface import surface_loft
    >>> lines = {name: [[x, 1, z], [x, 0, z]] for name, x, z in (("ear", 0, 0), ("mid", 0.4, 0.2), ("end", 1, 0))}
    >>> shell, _ = surface_loft(lines, list(lines), columns=8, rows=4)
    >>> strips = {"lock": {"across": ["ear", ["mid", 0.2]], "tip": [["mid", -0.2], 0.9]}}
    >>> curves, report = surface_grid_curves(shell, strips=strips)
    >>> report["lines"], round(report["strips"]["lock"]["width_m"], 2), report["warnings"]
    (['ear', 'mid', 'end'], 0.57, [])
    """
    if strips is None:
        idle = {
            "body": body is not None,
            "away_from": away_from is not None,
            "lift_m": lift_m != 0,
            "tilt_deg": tilt_deg != _TILT_DEG,
            "mirror": mirror,
        }
    else:
        idle = {
            "spacing_m": spacing_m is not None,
            "field_constraints": field_constraints is not None,
            "field": field is not None,
        }
    if given := [name for name, is_given in idle.items() if is_given]:
        message = f"{', '.join(given)}: no effect {'without' if strips is None else 'with'} `strips`; leave it out"
        raise ValueError(message)
    count = None if strips is None or isinstance(strips, Mapping) else integer(strips, "strips", ABOVE_ZERO)
    if mirror and count is not None:
        message = "mirror: no effect on a number of strips; name them"
        raise ValueError(message)
    made = None
    if isinstance(strips, Mapping) and strips:
        checked = _checked_strips(strips)
        made = (
            mesh_mirror.both_sides(checked, "across", _mirrored_strip)
            if mirror
            else mesh_mirror.one_by_one(checked, "across")
        )
        for name, keys in made.own.items():
            if "across" in keys and "tip" not in keys and "tip" in (strip := made.items[name]):
                # Where the strip moves, its tip moves along.
                there = mesh_mirror.swap_side_name(name)
                strip["tip_from"] = _mirrored_strip(checked[there] or {}, there)["across"]
    spec: dict[str, Any] = {
        "strips": strips if made is None and count is None else made and made.items,
        "count": count,
        "steps": steps,
        "lift_m": lift_m,
        "tilt_deg": tilt_deg,
        "root_point": root_point,
        "away_from": away_from,
        "width_overlap": width_overlap,
        "thickness": thickness,
        "spacing_m": spacing_m,
        "field_constraints": field_constraints,
        "field": field,
    }
    packed = packing.surface(surface) if strips is None else packing.from_geometry(surface)
    skin = None if body is None else packing.surface(body)
    try:
        mesh, report = native.surface_grid_curves(packed, spec, body=skin)
    except ValueError as error:
        raise error if made is None else made.told(error) from None
    if made is not None and mirror:
        report = report | {
            "sides": made.report(),
            "warnings": [*report["warnings"], *_oddly_named(made, report["lines"])],
        }
    return packing.to_geometry(mesh, {"deliver": False}), report


def _empty_curve_ir() -> Geometry:
    return Geometry(
        point={
            "id": np.zeros(0, dtype=np.uint64),
            "position": np.zeros((0, 3), dtype=np.float32),
            "curve_width": np.zeros(0, dtype=np.float32),
            "curve_thickness": np.zeros(0, dtype=np.float32),
            "curve_twist": np.zeros(0, dtype=np.float32),
            "curve_normal": np.zeros((0, 3), dtype=np.float32),
        },
        corner={"point": np.zeros(0, dtype=np.uint32)},
        face={"id": np.zeros(0, dtype=np.uint64), "size": np.zeros(0, dtype=np.uint32)},
        edge={"point": np.zeros((0, 2), dtype=np.uint32)},
        whole={"deliver": False},
    )


@register(id="extract_strands", point_sources=points_from("geometry"))
def extract_strands(  # noqa: PLR0913
    geometry: Geometry,
    *,
    surface: Geometry | None = None,
    samples: Annotated[int, Range(ge=2)] = 12,
    min_length_m: Positive = 0.005,
    persistence_ratio: UnitInterval = 0.15,
    min_component_triangles: NonNegativeInt = 2,
    row_spacing_m: Positive | None = None,
    max_deviation: Positive = 0.25,
    max_deviation_m: Positive = 0.025,
    tuck_m: NonNegative = 0.003,
    root_direction: Vec3 | None = None,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Get hair curves from an existing hair mesh: the center line of each strand, to rebuild or restyle it.

    Select separate strips with their seams intact. The optional aligned `surface` orients the strips.
    `root_direction` points toward the start, e.g. (0,1,0) for hanging strips. The reader follows paired
    triangles from the tips and uses geometric sections where the wiring is irregular. `topology` reports
    the method, pairing rate and paths traced. `samples` sets the minimum station count and
    `row_spacing_m` adds stations on long pieces. Secondary runs shorter than `persistence_ratio`
    of the primary run are reported and skipped.

    Inspect `unresolved` before using `surface_trace_guides(support, rows=report["rows"])`.
    The reader compares the fitted sections with their own source piece in both directions.
    `repairs` names editable strips with a reversed rim or local errors above `max_deviation_m` or
    `max_deviation` times the source width estimate (area over half the outline, using at least
    the source diagonal for length). Each interval gives root-to-tip fractions `u`, maximum error
    in metres and a fold flag. A poor corner alone keeps the strip. A broad surface without strip
    paths or multiple tips collapsed to one path can be skipped if the 90th percentile exceeds
    the local tolerance and the peak also exceeds the absolute limit. See `deviation` for both.

    The drawing under `curves` carries curve_width, curve_thickness and curve_normal at each station.
    The rows give transverse lines and section profiles. The report lists `joined` rims sharing
    an original border, `tucked` lower rims and `crossed` roots. `tuck_m` sets the local underlap.
    Set it to zero for shared borders alone. Inspect the finished loft using `coverage_raycast`.
    Repairs are listed in descending order of maximum error, both by strip and within a strip.
    """
    xyz = geometry.point["position"]
    support = surface.point["position"] if surface is not None else xyz
    origin = (support.min(axis=0) + support.max(axis=0)) / 2
    if root_direction is not None and not np.any(root_direction):
        message = "root_direction must be a nonzero vector toward the start"
        raise ValueError(message)
    report = measure_rows.read(
        xyz,
        packing.triangles(geometry),
        origin,
        count=samples,
        minimum=min_length_m,
        faces=min_component_triangles,
        direction=np.array(root_direction) if root_direction is not None else None,
        persistence=persistence_ratio,
        spacing=row_spacing_m,
        tuck=tuck_m,
        max_deviation=max_deviation,
        max_deviation_m=max_deviation_m,
    )
    if not report["rows"]:
        return {"curves": _empty_curve_ir()}, report
    points, edges = row_kernel.drawing(report["rows"], origin)
    return {"curves": Geometry(point=points, edge=edges, whole={"deliver": False})}, report


def _merge_cover_geometries(
    cover_parts: Geometry | Sequence[Geometry] | Mapping[str, Geometry],
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    if isinstance(cover_parts, Geometry):
        items: list[Geometry] = [cover_parts]
    elif isinstance(cover_parts, Mapping):
        items = list(cover_parts.values())
    else:
        items = list(cover_parts)
    pos_parts: list[NDArray[np.float32]] = []
    tri_parts: list[NDArray[np.uint32]] = []
    offset = 0
    for idx, part in enumerate(items):
        if not isinstance(part, Geometry):
            message = f"cover_parts[{idx}] must be a Geometry, got {type(part).__name__}"
            raise TypeError(message)
        tris = np.asarray(packing.triangles(part), dtype=np.uint32)
        if len(tris) == 0:
            continue
        pos = np.asarray(part.point["position"], dtype=np.float32)
        pos_parts.append(pos)
        tri_parts.append(tris + np.uint32(offset))
        offset += len(pos)
    if not tri_parts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32)
    return np.vstack(pos_parts), np.vstack(tri_parts)


@register(id="curvature")
def curvature(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Measure where and how strongly a surface curves, and whether it is a bulge or a hollow there.

    Compute discrete signed mean curvature (`1/m`) and Gaussian curvature (`1/m^2`) as point attributes.

    Writes `point["mean_curvature"]` (`+` convex outward, `-` concave, `0` flat) and
    `point["gaussian_curvature"]` using polygon-native discrete operators so quads and n-gons stay
    free of diagonal bias and bilaterally symmetric across mirrored cages. Returns `(Geometry, report)`
    with raw summary statistics (`mean_min`, `mean_max`, `mean_p05`, `mean_p50`, `mean_p95`,
    `gaussian_min`, `gaussian_max`, `boundary_points`, `non_manifold_points`).

    >>> from kata.algorithms.surface import subd_cage
    >>> plane = subd_cage([[[x, y, 0.0] for x in range(3)] for y in range(3)])
    >>> out, report = curvature(plane)
    >>> round(float(out.point["mean_curvature"].max()), 6), report["boundary_points"]
    (0.0, 8)
    """
    if "size" not in geometry.face or len(geometry.face["size"]) == 0:
        message = "curvature requires a polygon surface with at least one face"
        raise ValueError(message)
    mean_arr, gauss_arr, report = native.surface_curvature(_surface_with_ids(geometry))
    return (
        geometry.replace(
            point={
                "mean_curvature": np.asarray(mean_arr, dtype=np.float32),
                "gaussian_curvature": np.asarray(gauss_arr, dtype=np.float32),
            }
        ),
        report,
    )


@query(id="coverage_raycast")
def coverage_raycast(  # noqa: PLR0913
    base: Geometry,
    cover_parts: Geometry | Sequence[Geometry] | Mapping[str, Geometry],
    *,
    region: str | None = None,
    reference: Geometry | None = None,
    read: Mapping[str, Any] | None = None,
    loft: Mapping[str, Any] | None = None,
    max_distance_m: NonNegative = 0.05,
    view_pitch_m: Positive | None = None,
    guides: Geometry | None = None,
) -> dict[str, Any]:
    """Check whether hair or clothes cover the skin: find a bald spot on the scalp or skin that shows through a gap.

    Cast outward surface rays from `base` (or one named `region`) against `cover_parts` to measure coverage.

    To audit a fitted row assembly, pass the original `reference`, the `read` report from
    `extract_strands` and the named `loft` report with one reconstructed mesh. The added
    `fit` result lists `exposed_roots`, `exposed_skin` where the original covered the support, and
    `breakthroughs` where a lower source strip now comes to the surface. Inspect these candidates in
    oblique views. A fold or a change in visibility at a silhouette can also change the ray order.
    `over_limit` lists original piece numbers above tolerance on the loft. `repairs` retains the
    reader's named intervals for editing. `unresolved` retains the missing or ambiguous input pieces.

    With `view_pitch_m`, compare the source and the loft from outside, checking visibility against
    the support too. `openings` groups missed samples by strip pair and viewing direction, including
    views through an empty head. Widest first. `width_m` estimates the largest clear span across the
    local flow in the sampled views. With the original `read["rows"]`, `u` gives the start and end
    fractions along each strip's centre line for `curve_edit`. Allow for the pixel pitch.
    Give the named `guides` used for the loft to measure on the traced paths and propose `edits`
    for `curve_edit`. Preview one suggestion at a time. An empty edit has no movable interior station.
    `inner_rows` suggests removable strips. Pass their row names in `read["inner"]` to check which
    to keep in `useful_inner`. `inset_m` suggests deeper positions. `blocked` names remaining collisions.

    For skin that shows where hair or cloth should hide it, such as a bald spot on a scalp.
    Pure read-only diagnostic returning `total_count`, `covered_count`, `uncovered_count`, `uncovered_ratio`,
    `max_gap_pos` (world XYZ of the deepest uncovered sample, or `None` when fully covered), and
    `max_gap_distance_m`. `uncovered` holds three NumPy arrays in sampling order: base row indices
    `vertex` (uint32, N), world `position` and outward `direction` (float32, N by 3 each).
    These are missed rays within the given distance,
    without testing the base for self-occlusion. A zero direction means the vertex has no usable normal.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> cover = Geometry.polygons(
    ...     [[-0.1, -0.1, 0.02], [1.1, -0.1, 0.02], [1.1, 1.1, 0.02], [-0.1, 1.1, 0.02]], [0, 1, 2, 3], 4
    ... )
    >>> rep = coverage_raycast(base, [cover], max_distance_m=0.05)
    >>> rep["uncovered_count"], rep["uncovered_ratio"], rep["max_gap_pos"]
    (0, 0.0, None)
    """
    if guides is not None and view_pitch_m is None:
        message = "guides for opening edits require view_pitch_m"
        raise ValueError(message)
    sample_vertices: NDArray[np.uint32] | None = None
    if region is not None:
        face_mask = selection.region_face_mask(base, region, strip_prefix=True)
        sizes = np.asarray(base.face["size"], dtype=np.int64)
        corner_mask = np.repeat(face_mask, sizes)
        pts = np.asarray(base.corner["point"], dtype=np.uint32)[corner_mask]
        sample_vertices = np.unique(pts).astype(np.uint32)

    base_positions = np.asarray(base.point["position"], dtype=np.float32)
    base_triangles = np.asarray(packing.triangles(base), dtype=np.uint32)
    cover_positions, cover_triangles = _merge_cover_geometries(cover_parts)
    report = native.coverage_raycast(
        base_positions,
        base_triangles,
        cover_positions,
        cover_triangles,
        sample_vertices=sample_vertices,
        max_distance_m=max_distance_m,
    )
    if reference is not None or read is not None or loft is not None or view_pitch_m is not None:
        if reference is None or read is None or loft is None or not isinstance(cover_parts, Geometry):
            message = "For a row audit give one mesh, reference, read and loft"
            raise ValueError(message)
        audit_faces = base_triangles
        if region is not None:
            audit_faces = audit_faces[np.repeat(face_mask, sizes - 2)]
        report["fit"] = row_coverage.compare(
            (base_positions, audit_faces),
            (reference.point["position"], packing.triangles(reference)),
            (cover_positions, cover_triangles),
            owner=np.repeat(cover_parts.face["curve_index"], cover_parts.face["size"] - 2),
            read=read,
            loft=loft,
            limit=max_distance_m,
            pitch=view_pitch_m,
            guides=(guides.point["position"], guides.edge) if guides is not None else None,
        )
    return report
