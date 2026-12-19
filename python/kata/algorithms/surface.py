"""Curve queries, surface construction and subdivision cages."""

from collections.abc import Mapping, Sequence
from typing import Any

from numpy.typing import ArrayLike

from kata import packing
from kata.algorithm import query, register
from kata.kernels import native
from kata.value import Geometry


@query(id="curve_fit")
def curve_fit(
    points: ArrayLike, controls: Sequence[str], *, closed: bool = False, tangents: ArrayLike | None = None
) -> dict[str, Any]:
    """Fit named cubic controls to ordered XYZ points. Omit the repeated endpoint for a periodic fit.

    Supply two endpoint tangents for open curves. The result includes the curve, observation
    parameters t, RMS and maximum errors in metres, and the worst observation index.

    >>> fit = curve_fit([[0,0,0], [1,0,0]], ["a", "b"])
    >>> fit["max_m"] < 1e-8
    True
    """
    return native.curve_fit(points, controls, closed, tangents)


@query(id="curve_sample")
def curve_sample(
    curve: Mapping[str, Any],
    *,
    count: int | None = None,
    t: Sequence[float] | None = None,
    s_m: Sequence[float] | None = None,
    tolerance_m: float | None = None,
) -> dict[str, Any]:
    """Sample at equal distances, normalized parameters or distances in metres. Omit all three for arc table samples.

    tolerance_m controls the arc lookup error. Each sample includes point, derivatives, tangent,
    curvature and control weights. Closed curves omit the duplicate seam when using count.

    >>> line = {"order":["a","b"], "controls":{"a":[0,0,0], "b":[1,0,0]}, "linear":True}
    >>> curve_sample(line, count=3)["samples"][1]["point"]
    [0.5, 0.0, 0.0]
    """
    return native.curve_sample(curve, tolerance_m, count, t, s_m)


@query(id="surface_basis")
def surface_basis(
    u: Sequence[float] | int, v: Sequence[float], points: ArrayLike, *, support: Sequence[float] | None = None
) -> list[list[tuple[int, float]]]:
    """Return sparse (pole index, weight) rows at UV pairs, u varying fastest. Integer u denotes a periodic pole count.

    Optional support [u_full, u_end, v_start, v_full, v_fade, v_end] tapers an open grid to zero.

    >>> rows = surface_basis([0,1], [0,1], [[0.5,0.5]])
    >>> sum(w for _, w in rows[0])
    1.0
    """
    return native.surface_basis({"u": u, "v": v, "support": support}, points)


@query(id="surface_relief")
def surface_relief(features: Mapping[str, Any], points: ArrayLike) -> dict[str, list[float]]:
    """Evaluate named point [u,v,width,height] and curve ridge weights at chart coordinates.

    A point accepts mirror=True across u=0. A ridge takes a planar XYZ curve and positive sigma.

    >>> surface_relief({"tip":{"point":[0,0,1,1]}}, [[0,0]])
    {'tip': [1.0]}
    """
    return native.surface_relief(features, points)


@query(id="surface_section")
def surface_section(geometry: Geometry, plane: Mapping[str, Any]) -> dict[str, Any]:
    """Intersect a plane (origin, normal, optional region and rays) with triangles. Segment faces are triangle rows.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]])
    >>> len(surface_section(g, {"origin":[0.5,0,0], "normal":[1,0,0]})["segments"])
    1
    """
    return native.surface_section(packing.surface(geometry), plane)


@register(id="subd_cage")
def subd_cage(rows: ArrayLike, *, closed: bool = False) -> Geometry:
    """Build a quad cage from rows of XYZ points, optionally joining the last column to the first.

    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> cage.face["size"].tolist()
    [4]
    """
    return packing.to_geometry(native.subd_cage(rows, closed=closed))


@register(id="subd_evaluate")
def subd_evaluate(cage: Geometry, *, level: int = 2, derivatives: bool = False) -> tuple[Geometry, dict[str, Any]]:
    """Sample the subdivision limit and report parent faces, control and sample rows, and optionally the Jacobian.

    Jacobian rows include seam copies. Index view points with report["samples"] to match them.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> view, info = subd_evaluate(cage, level=1)
    >>> info["level"]
    1
    """
    packed = packing.from_geometry(cage)
    if "landmarks" in cage.whole:
        packed["landmarks"] = packing.surface(cage)["landmarks"]
    mesh, report = native.subd_evaluate(packed, level, derivatives=derivatives)
    whole = dict(cage.whole)
    if "landmarks" in whole:
        # Every output polygon is a quad with two fan triangles.
        whole["landmarks"] = {
            name: {"face": int(mesh["face_ids"][row // 2]), "triangle": row % 2, "barycentric": weights}
            for name, (row, weights) in mesh["landmarks"].items()
        }
    return packing.to_geometry(mesh, whole), report


def _controls(cage: Geometry) -> dict[str, Any]:
    # Vertex constraints index original points, independent of UV and normal seams.
    return packing.from_geometry(cage.replace(corner={"uv": None, "normal": None}))


def _moved(cage: Geometry, mesh: Mapping[str, Any]) -> Geometry:
    return cage.replace(point={"position": mesh["positions"]}, corner={"normal": mesh["normals"][cage.corner["point"]]})


@register(id="subd_fit")
def subd_fit(
    cage: Geometry, target: Geometry, *, settings: Mapping[str, Any] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Fit controls to a target mesh. Settings include fixed point rows, slides, curves, region weights and stages.

    >>> from kata.algorithms.surface import subd_cage, subd_evaluate
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> target, _ = subd_evaluate(cage)
    >>> fitted, report = subd_fit(cage, target, settings={"backend":"cpu", "fixed":[0]})
    >>> "constraints" in report
    True
    """
    mesh, report = native.subd_fit(_controls(cage), packing.surface(target), settings)
    return _moved(cage, mesh), report


@query(id="subd_measure")
def subd_measure(
    cage: Geometry, target: Geometry, *, settings: Mapping[str, Any] | None = None, level: int = 2
) -> dict[str, Any]:
    """Measure distances from limit samples to a target, with optional region, curve and coverage settings.

    >>> from kata.algorithms.surface import subd_cage, subd_evaluate
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> target, _ = subd_evaluate(cage)
    >>> subd_measure(cage, target)["level"]
    2
    """
    return native.subd_measure(_controls(cage), packing.surface(target), level, settings)


@register(id="subd_fair")
def subd_fair(cage: Geometry, *, settings: Mapping[str, Any], level: int = 2) -> tuple[Geometry, dict[str, Any]]:
    """Smooth selected cage vertices within max_move_m. Optional keep chains protect limit samples.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[x,y,0] for x in range(3)] for y in range(3)])
    >>> settings = {"vertices":[4], "fair":0.2, "hinge":0, "max_move_m":0.01}
    >>> result, report = subd_fair(cage, settings=settings)
    """
    mesh, report = native.subd_fair(_controls(cage), settings, level)
    return _moved(cage, mesh), report


@register(id="surface_loft_grid")
def surface_loft_grid(  # noqa: PLR0913
    u: Sequence[float] | int,
    v: Sequence[float],
    poles: ArrayLike,
    *,
    columns: Sequence[float],
    rows: Sequence[float],
    support: Sequence[float] | None = None,
) -> Geometry:
    """Sample a tensor product grid of XYZ poles using surface_basis stations. Omit the seam for periodic u.

    >>> poles = [[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]]
    >>> cage = surface_loft_grid([0,1], [0,1], poles, columns=[0,0.5,1], rows=[0,1])
    >>> len(cage.point["id"])
    6
    """
    grid = {"u": u, "v": v, "support": support}
    return packing.to_geometry(
        native.surface_loft_grid({"grid": grid, "poles": poles, "columns": columns, "rows": rows})
    )


def _patch(**fields: Any) -> tuple[Geometry, dict[str, Any]]:
    mesh, report = native.surface_patch({key: value for key, value in fields.items() if value is not None})
    return packing.to_geometry(mesh), report


@register(id="surface_loft")
def surface_loft(  # noqa: PLR0913
    curves: Mapping[str, Any],
    sections: Mapping[str, float],
    *,
    columns: Sequence[float],
    rows: Sequence[float],
    guides: Mapping[str, float] | None = None,
    ruled: bool = False,
    alignment: Mapping[str, Any] | None = None,
    space: str = "cage",
    fairness: Mapping[str, Any] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Loft named sections at v stations with optional guides at u stations. Use cage or limit space.

    Both axes run from 0 to 1, omitting 1 on closed axes. Use ruled=True for linear interpolation.
    Alignment maps curve names to reverse, phase or marks. Fairness takes strength, max_error_m
    and optional borders to keep. The report includes limit errors and cage crossings.

    >>> def line(y):
    ...     return {"order":["a","b"], "controls":{"a":[0,y,0], "b":[1,y,0]}, "linear":True}
    >>> cage, report = surface_loft({"a":line(0),"b":line(1)}, {"a":0,"b":1}, columns=[0,1], rows=[0,1])
    """
    return _patch(
        kind="loft",
        curves=curves,
        sections=sections,
        columns=columns,
        rows=rows,
        guides=guides,
        ruled=ruled,
        alignment=alignment,
        space=space,
        fairness=fairness,
    )


@register(id="surface_sweep")
def surface_sweep(  # noqa: PLR0913
    curves: Mapping[str, Any],
    rail: str,
    profile: str,
    *,
    across: Sequence[float],
    columns: Sequence[float],
    rows: Sequence[float],
    law: ArrayLike | None = None,
    alignment: Mapping[str, Any] | None = None,
    space: str = "cage",
    fairness: Mapping[str, Any] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Transport a named profile along a rail. Law rows give station, two scales and twist in degrees.

    across sets the initial profile direction in the rail normal plane. Columns sample the profile
    and rows sample the rail. Use space="limit" to fit the subdivision limit to those stations.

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
