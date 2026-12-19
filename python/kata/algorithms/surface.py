"""Curve queries, surface construction and subdivision cages."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kata import packing
from kata.algorithm import query, register
from kata.kernels import native
from kata.value import Geometry, Skeleton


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
    """Intersect a plane (origin, normal, optional region and rays) with triangles.

    Each seg["face"] indexes packing.triangles(geometry).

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
    """Sample the subdivision limit and report control IDs, parent face IDs and optionally the Jacobian.

    The controls are stable cage point IDs in column order. Each parent is a stable cage face ID.
    The sparse Jacobian maps cage points directly to view points, one row per point across UV seams.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> view, info = subd_evaluate(cage, level=1)
    >>> info["level"]
    1
    """
    packed = packing.from_geometry(cage)
    if marks := cage.whole.get("landmarks"):
        anchors = packing.anchor_rows(cage, marks.values())
        packed["landmarks"] = {
            name: (a["face"], tuple(a["barycentric"])) for name, a in zip(marks, anchors, strict=True)
        }
    mesh, report = native.subd_evaluate(packed, level, derivatives=derivatives)
    whole = dict(cage.whole)
    if marks:
        # Every output polygon is a quad with two fan triangles.
        whole["landmarks"] = {
            name: {"face": int(mesh["face_ids"][row // 2]), "triangle": row % 2, "barycentric": weights}
            for name, (row, weights) in mesh["landmarks"].items()
        }
    return packing.to_geometry(mesh, whole), report


def _controls(cage: Geometry) -> dict[str, Any]:
    # Keep one native row per point even across corner seams.
    return packing.from_geometry(cage.replace(corner={name: None for name in cage.corner if name != "point"}))


def _constraint_rows(cage: Geometry, settings: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(settings or {})
    if result.keys().isdisjoint(("fixed", "vertices", "keep", "slides", "curves")):
        return result
    by_id = {int(pid): row for row, pid in enumerate(cage.point["id"])}

    def rows(ids: Iterable[int]) -> list[int]:
        try:
            return [by_id[pid] for pid in ids]
        except KeyError as exc:
            message = f"unknown cage point ID {exc.args[0]}"
            raise ValueError(message) from exc

    def constraint(spec: Mapping[str, Any]) -> dict[str, Any]:
        return {**spec, "vertices": rows(spec["vertices"])}

    for key in ("fixed", "vertices"):
        if key in result:
            result[key] = rows(result[key])
    if "keep" in result:
        result["keep"] = [rows(chain) for chain in result["keep"]]
    if "slides" in result:
        result["slides"] = [constraint(slide) for slide in result["slides"]]
    if "curves" in result:
        result["curves"] = {name: constraint(curve) for name, curve in result["curves"].items()}
    return result


def _moved(cage: Geometry, mesh: Mapping[str, Any]) -> Geometry:
    return cage.replace(point={"position": mesh["positions"]}, corner={"normal": mesh["normals"][cage.corner["point"]]})


@register(id="subd_fit")
def subd_fit(
    cage: Geometry, target: Geometry, *, settings: Mapping[str, Any] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Fit controls to a target mesh. Use stable cage point IDs in fixed, slide vertices and curve vertices.

    Set regions to match named cage and target regions. Stages control the fit schedule.

    >>> from kata.algorithms.surface import subd_cage, subd_evaluate
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> target, _ = subd_evaluate(cage)
    >>> fitted, report = subd_fit(cage, target, settings={"backend":"cpu", "fixed":[int(cage.point["id"][0])]})
    >>> "constraints" in report
    True
    """
    mesh, report = native.subd_fit(_controls(cage), packing.surface(target), _constraint_rows(cage, settings))
    return _moved(cage, mesh), report


@query(id="subd_measure")
def subd_measure(
    cage: Geometry, target: Geometry, *, settings: Mapping[str, Any] | None = None, level: int = 2
) -> dict[str, Any]:
    """Measure distances from limit samples to a target, with optional region, curve and coverage settings.

    Use stable cage point IDs in fixed, slide vertices and curve vertices.

    >>> from kata.algorithms.surface import subd_cage, subd_evaluate
    >>> cage = subd_cage([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]])
    >>> target, _ = subd_evaluate(cage)
    >>> subd_measure(cage, target)["level"]
    2
    """
    return native.subd_measure(_controls(cage), packing.surface(target), level, _constraint_rows(cage, settings))


@register(id="subd_fair")
def subd_fair(cage: Geometry, *, settings: Mapping[str, Any], level: int = 2) -> tuple[Geometry, dict[str, Any]]:
    """Smooth selected cage vertices within max_move_m. Optional keep chains protect limit samples.

    Both vertices and the chains in keep take stable cage point IDs.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[x,y,0] for x in range(3)] for y in range(3)])
    >>> settings = {"vertices":[int(cage.point["id"][4])], "fair":0.2, "hinge":0, "max_move_m":0.01}
    >>> result, report = subd_fair(cage, settings=settings)
    """
    mesh, report = native.subd_fair(_controls(cage), _constraint_rows(cage, settings), level)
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


def _remap_body_skin(body: Geometry, names: tuple[str, ...]) -> dict[str, Any]:
    packed = packing.surface(body)
    if packed["joints"] is None or packed["weights"] is None:
        return packed
    local_names = tuple(body.whole.get("joints", ()))
    old_joints = np.asarray(packed["joints"], dtype=np.uint16)
    weights = np.asarray(packed["weights"], dtype=np.float32)
    if ((old_joints >= len(local_names)) & (weights > 0.0)).any():
        message = f"skin_joint index out of range for body joints ({len(local_names)})"
        raise ValueError(message)
    if local_names == names:
        return packed
    index = {name: i for i, name in enumerate(names)}
    remapped = np.zeros_like(old_joints)
    for local_i, name in enumerate(local_names):
        mask = old_joints == local_i
        if not mask.any():
            continue
        if name not in index:
            if (weights[mask] > 0.0).any():
                message = f"body skin joint {name!r} is not in skeleton"
                raise ValueError(message)
            continue
        remapped[mask] = index[name]
    return packed | {"joints": remapped}


@register(id="surface_panels")
def surface_panels(  # noqa: PLR0913
    panels: Mapping[str, Any],
    *,
    seams: Sequence[Any] = (),
    thickness: float = 0.0,
    flow_attribute: str | None = None,
    body: Geometry | None = None,
    region: str | None = None,
    blend: Mapping[str, Any] | None = None,
    skeleton: Skeleton | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Sew named 3D panels into one surface with face regions, UV islands and optional inward lining.

    Each panel supplies `rows` or a body-projected `band`, with optional `columns`, `uvs` and `normals`.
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
        "panels": panels,
        "seams": seams,
        "thickness": thickness,
        "flow_attribute": flow_attribute,
        "region": region,
        "blend": blend,
    }
    mesh, layout = native.surface_panels(spec, body=body_mesh, names=names)
    whole: dict[str, Any] = {"joints": names} if mesh.get("joints") is not None else {}
    return packing.to_geometry(mesh, whole), {"charts": layout}


@register(id="surface_offset")
def surface_offset(cage: Geometry, *, distance_m: float, scale: str | None = None) -> tuple[Geometry, dict[str, Any]]:
    """Offset a polygon cage along area-weighted vertex normals by `distance_m` in metres.

    Optional `scale` names a scalar point attribute multiplying `distance_m`. Preserves topology,
    stable IDs, attributes and `whole` data, recomputes corner normals and reports separation,
    flipped or collapsed triangles and crossings by stable ID.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
    >>> moved, report = surface_offset(cage, distance_m=0.1)
    >>> round(float(moved.point["position"][0, 2]), 4)
    0.1
    """
    mesh, report = native.surface_offset(packing.from_geometry(cage), distance_m, scale=scale)
    return packing.to_geometry(mesh, cage.whole), report


@register(id="surface_shell")
def surface_shell(
    cage: Geometry,
    *,
    thickness_m: float,
    scale: str | None = None,
    rim: Sequence[tuple[int, int]] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Thicken a polygon cage inward by `thickness_m` into a manifold shell with front, lining and rim regions.

    Optional `scale` names a positive scalar point attribute multiplying `thickness_m`. Optional `rim`
    lists undirected boundary edge pairs of stable point IDs to close (omit to close all boundary edges).
    Reports offset diagnostics, omitted attributes and level-1 Catmull-Clark limit thickness.

    >>> from kata.algorithms.surface import subd_cage
    >>> cage = subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
    >>> shell, report = surface_shell(cage, thickness_m=0.1)
    >>> int(shell.face["region/rim"].sum()), report["limit"]["level"]
    (4, 1)
    """
    mesh, report = native.surface_shell(packing.from_geometry(cage), thickness_m, scale=scale, rim=rim)
    return packing.to_geometry(mesh, cage.whole), report


@register(id="clearance")
def clearance(
    geometry: Geometry,
    surface: Geometry,
    *,
    clearance_m: float | ArrayLike,
    region: str | None = None,
    ids: Sequence[int] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Push points closer than `clearance_m` to `surface` (or `surface.face["region/<region>"]`) out to `clearance_m`.

    Already-clear points stay bit-for-bit untouched. `clearance_m` may be a scalar or per-point array.
    Optional `ids` restricts the push to a subset of stable point IDs. Transports normals and morphs.

    >>> from kata import Geometry
    >>> sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> moved, report = clearance(sheet, sheet, clearance_m=0.05)
    >>> report["moved"], round(report["max_m"], 4)
    (3, 0.05)
    """
    point_ids = geometry.point["id"]
    point_count = len(point_ids)
    raw = np.asarray(clearance_m, dtype=np.float32)
    if raw.ndim == 0:
        per_point = np.full(point_count, float(raw), dtype=np.float32)
    elif raw.ndim == 1 and len(raw) == point_count:
        per_point = raw
    else:
        message = f"clearance_m needs a scalar or shape ({point_count},); got {raw.shape}"
        raise ValueError(message)

    mesh = packing.from_geometry(geometry)
    order = np.argsort(point_ids)
    rows = order[np.searchsorted(point_ids, mesh["point_ids"], sorter=order)]
    mask: list[bool] | None = None
    if ids is not None:
        by_id = {int(pid): row for row, pid in enumerate(point_ids)}
        selected = np.zeros(point_count, dtype=bool)
        for pid in ids:
            key = int(pid)
            if key not in by_id:
                message = f"unknown point ID {pid}"
                raise ValueError(message)
            selected[by_id[key]] = True
        mask = [bool(v) for v in selected[rows]]

    wanted = [float(v) for v in per_point[rows]]
    cleared, report = native.surface_clearance(mesh, packing.surface(surface), wanted, region=region, mask=mask)
    if report["moved"] == 0:
        return geometry, report
    return packing.to_geometry(cleared, geometry.whole), report


def _surface_with_ids(geometry: Geometry) -> dict[str, Any]:
    return packing.surface(geometry) | {
        "point_ids": geometry.point["id"],
        "face_ids": geometry.face["id"],
        "polygon_sizes": geometry.face["size"],
    }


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


def _resolve_mobility(
    geometry: Geometry, mobility: float | ArrayLike | Mapping[int, float] | None
) -> float | list[float] | None:
    if mobility is None:
        return None
    if isinstance(mobility, Mapping):
        point_ids = geometry.point["id"]
        by_id = {int(pid): row for row, pid in enumerate(point_ids)}
        values = np.ones(len(point_ids), dtype=np.float32)
        for pid, weight in mobility.items():
            key = int(pid)
            if key not in by_id:
                message = f"unknown point ID {pid}"
                raise ValueError(message)
            values[by_id[key]] = float(weight)
        return [float(v) for v in values]
    raw = np.asarray(mobility, dtype=np.float32)
    if raw.ndim == 0:
        return float(raw)
    if raw.ndim == 1:
        return [float(v) for v in raw]
    message = f"mobility must be a scalar, 1D array or point_id mapping; got shape {raw.shape}"
    raise ValueError(message)


@register(id="surface_settle")
def surface_settle(  # noqa: PLR0913
    geometry: Geometry,
    *,
    contacts: Sequence[Mapping[str, Any]],
    iterations: int,
    mobility: float | ArrayLike | Mapping[int, float] | None = None,
    initial: ArrayLike | None = None,
    weld: bool = True,
    centroids: bool = False,
    stretch: float = 1.0,
    bend: float = 0.0,
    tether: float = 0.0,
    rest: Geometry | None = None,
    **colliders: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Project a surface sheet against frozen collider geometries with stretch, bend and tether constraints.

    Each contact entry names a collider keyword argument via `part`, plus optional `region`, `side`
    (`closed`, `normal`, `reverse`, `unsigned`), `clearance` and `reach`. `mobility` accepts a scalar,
    a per-point `(N,)` array or `{point_id: float}` (unspecified points default to `1.0`). Recomputes
    corner normals on displacement and reports `max_move_m`, `before` and `after` contact reviews.

    >>> from kata import Geometry
    >>> body = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> cloth = Geometry.polygons([[0.1, 0.1, 0], [0.4, 0.1, 0], [0.1, 0.4, 0]], [[0, 1, 2]])
    >>> settled, report = surface_settle(
    ...     cloth, contacts=[{"part": "body", "side": "normal", "clearance": 0.0625}], iterations=5, body=body
    ... )
    >>> report["after"]["unresolved"]
    False
    """
    solve: dict[str, Any] = {
        "contacts": contacts,
        "iterations": iterations,
        "weld": weld,
        "centroids": centroids,
        "stretch": stretch,
        "bend": bend,
        "tether": tether,
    }
    resolved_mobility = _resolve_mobility(geometry, mobility)
    if resolved_mobility is not None:
        solve["mobility"] = resolved_mobility
    if initial is not None:
        solve["initial"] = initial
    rest_geom = geometry if rest is None else rest
    settled, report = native.surface_settle(
        _surface_with_ids(geometry),
        _surface_with_ids(rest_geom),
        solve,
        _prepare_colliders(contacts, colliders),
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


@query(id="surface_contact_review")
def surface_contact_review(
    geometry: Geometry,
    *,
    contacts: Sequence[Mapping[str, Any]] = (),
    rest: Geometry | None = None,
    **colliders: Geometry,
) -> dict[str, Any]:
    """Measure surface strain, self-crossings and contact clearance against frozen collider geometries.

    Returns the same review structure as `before` and `after` in `surface_settle`, with all locations
    keyed by stable `point_id` and `face_id` plus `unresolved: bool`.

    >>> from kata import Geometry
    >>> body = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> cloth = Geometry.polygons([[0.1, 0.1, 0.125], [0.4, 0.1, 0.125], [0.1, 0.4, 0.125]], [[0, 1, 2]])
    >>> surface_contact_review(
    ...     cloth, contacts=[{"part": "body", "side": "normal", "clearance": 0.0625}], body=body
    ... )["unresolved"]
    False
    """
    rest_geom = geometry if rest is None else rest
    return native.surface_contact_review(
        _surface_with_ids(geometry),
        _surface_with_ids(rest_geom),
        contacts,
        _prepare_colliders(contacts, colliders),
    )
