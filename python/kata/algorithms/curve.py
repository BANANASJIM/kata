"""Part-agnostic directed-tree curve RMF resampling, spatial field deformation, and curve modifiers."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import PointRows, points_from, query, register
from kata.core.value import Geometry
from kata.kernels import native


def _curve_whole(curves: Geometry) -> dict[str, Any]:
    return {**curves.whole, "deliver": False}


def _pack_curves(curves: Geometry) -> dict[str, Any]:
    if "point" not in curves.corner or "size" not in curves.face:
        curves = curves.replace(
            corner={"point": np.empty(0, dtype=np.uint32)},
            face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        )
    return packing.from_geometry(curves)


def _check_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        message = f"{name} must be a real number, not {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not np.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _check_opt_real(value: Any, name: str) -> float | None:
    return None if value is None else _check_real(value, name)


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        message = f"{name} must be an int, not {type(value).__name__}"
        raise TypeError(message)
    return int(value)


def _check_opt_int(value: Any, name: str) -> int | None:
    return None if value is None else _check_int(value, name)


_VEC3_LEN = 3


def _check_vec3(value: Sequence[float], name: str) -> list[float]:
    items = [_check_real(c, name) for c in value]
    if len(items) != _VEC3_LEN:
        message = f"{name} must have {_VEC3_LEN} components, got {len(items)}"
        raise ValueError(message)
    return items


def _to_float_list(value: float | Sequence[float], name: str = "value") -> list[float]:
    if isinstance(value, (bool, np.bool_)):
        message = f"{name} must be a real number or sequence of real numbers, not {type(value).__name__}"
        raise TypeError(message)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [_check_real(value, name)]
    return [_check_real(v, name) for v in value]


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


@query(id="curl_noise_3d")
def curl_noise_3d(  # noqa: PLR0913
    points: ArrayLike,
    *,
    kind: Literal["perlin", "simplex", "cellular", "value"] = "perlin",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 2,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> NDArray[np.float32]:
    """Evaluate deterministic RMS-normalized divergence-free 3D curl-noise vectors at `(N, 3)` positions.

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
    mesh, _ = native.curve_resample(_pack_curves(curves), spec)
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
    step_m: float | None = None,
    count: int | None = None,
    curvature_weight: float = 0.0,
    max_turn_deg: float | None = None,
    interpolation: Literal["linear", "catmull_rom", "cubic_bspline"] = "linear",
    recompute_normals: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Resample directed-tree curves along arc length with spline interpolation, curvature adaptation, and RMF.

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
    mesh, report = native.curve_resample(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_field_deform")
def curve_field_deform(  # noqa: PLR0913
    curves: Geometry,
    *,
    wave_amplitude: float = 0.0,
    wave_frequency: float = 1.0,
    wave_direction: Sequence[float] = (0.0, -1.0, 0.0),
    wave_axis: Sequence[float] = (1.0, 0.0, 0.0),
    wave_phase: float = 0.0,
    curl_amplitude: float = 0.0,
    curl_frequency: float = 4.0,
    curl_seed: int = 0,
    curl_octaves: int = 2,
    curl_lacunarity: float = 2.0,
    curl_gain: float = 0.5,
    curl_kind: Literal["perlin", "simplex", "cellular", "value"] = "perlin",
    vortex_angle_deg: float = 0.0,
    vortex_origin: Sequence[float] = (0.0, 0.0, 0.0),
    vortex_axis: Sequence[float] = (0.0, 1.0, 0.0),
    vortex_falloff_m: float | None = None,
    gravity: float | Sequence[float] = (0.0, 0.0, 0.0),
    radial_expand: float = 0.0,
    radial_origin: Sequence[float] = (0.0, 0.0, 0.0),
    start_u: float = 0.0,
    end_u: float = 1.0,
    envelope_power: float = 1.5,
    pin_root: bool = True,
    preserve_length: bool = True,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Deform directed-tree curves by shared Eulerian wave, 3D curl-noise, vortex, gravity, and radial fields.

    Evaluates fields from world position so adjacent curves deform coherently without tearing, weighted
    by a root-to-tip envelope pinning `u = 0` when `pin_root=True`. Supports `transport="rmf"` or `"none"`.

    >>> from kata import Geometry
    >>> g = Geometry(point={"id": [0, 1, 2], "position": [[0, 1, 0], [0, 0.5, 0], [0, 0, 0]]},
    ...              edge={"point": [[0, 1], [1, 2]]}, whole={"deliver": False})
    >>> out, report = curve_field_deform(g, wave_amplitude=0.05, wave_frequency=1.0)
    >>> bool(report["max_displacement_m"] > 0.0), out.point["position"][0].tolist()
    (True, [0.0, 1.0, 0.0])
    """
    grav = (
        [0.0, -float(gravity), 0.0]
        if isinstance(gravity, (int, float, np.integer, np.floating))
        else [float(c) for c in gravity]
    )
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
    mesh, report = native.curve_field_deform(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_helix")
def curve_helix(  # noqa: PLR0913
    curves: Geometry,
    *,
    region: str | None = None,
    ids: Any = None,
    mirror: bool = False,
    radius_m: float | Sequence[float] = 0.02,
    turns: float = 2.0,
    pitch_m: float | None = None,
    eccentricity: float = 0.0,
    phase_deg: float = 0.0,
    spatial_phase: float = 0.0,
    taper: float = 0.0,
    taper_power: float = 1.0,
    start_u: float = 0.0,
    end_u: float = 1.0,
    ramp_u: float = 0.15,
    handedness: float = 1.0,
    outward_normal: bool = True,
    auto_resample: bool = True,
    strands: int = 1,
    strand_phase_offset_deg: float | None = None,
    strand_radius_scale: Sequence[float] | None = None,
    normal_mode: Literal["cone_tangent", "outward", "rmf"] | None = None,
    ribbon_bank_deg: float = 0.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Curl selected strands into single or multi-ribbon tapered drill helices in local RMF space.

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
        "mirror": bool(mirror),
        "radius_m": _to_float_list(radius_m, "radius_m"),
        "turns": _check_real(turns, "turns"),
        "pitch_m": _check_opt_real(pitch_m, "pitch_m"),
        "eccentricity": _check_real(eccentricity, "eccentricity"),
        "phase_deg": _check_real(phase_deg, "phase_deg"),
        "spatial_phase": _check_real(spatial_phase, "spatial_phase"),
        "taper": _check_real(taper, "taper"),
        "taper_power": _check_real(taper_power, "taper_power"),
        "start_u": _check_real(start_u, "start_u"),
        "end_u": _check_real(end_u, "end_u"),
        "ramp_u": _check_real(ramp_u, "ramp_u"),
        "handedness": _check_real(handedness, "handedness"),
        "outward_normal": bool(outward_normal),
        "auto_resample": bool(auto_resample),
        "strands": _check_int(strands, "strands"),
        "strand_phase_offset_deg": _check_opt_real(strand_phase_offset_deg, "strand_phase_offset_deg"),
        "strand_radius_scale": (
            None if strand_radius_scale is None else _to_float_list(strand_radius_scale, "strand_radius_scale")
        ),
        "normal_mode": normal_mode,
        "ribbon_bank_deg": _check_real(ribbon_bank_deg, "ribbon_bank_deg"),
    }
    mesh, report = native.curve_helix(_pack_curves(curves), spec)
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
    crossings: float | None = None,
    width_m: float | None = None,
    depth_m: float | None = None,
    taper: float = 0.35,
    start_u: float = 0.05,
    end_u: float = 0.95,
    samples: int | None = None,
    strand_width_scale: float = 0.55,
    feed_pairs: int = 3,
    feed_end_u: float | None = None,
    tightness: float = 1.0,
    strand_bank_deg: float = 25.0,
    flatten_ratio: float | None = None,
    seat_clearance_m: float = 0.0,
    surface: Geometry | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Weave unbranched spine curves into surface-seated, interlocked multi-strand braids in local RMF space.

    Without more, a braid is as wide as its curve all along, its strands pack tightly against each other, and two of
    them cross again after one and a half widths, sooner where it is thinner. `tightness` in `[0, 1]` packs strands
    from loose (`0.0`, `1.35x` clearance) to tightly interlocked (`1.0`, `1.10x`). `strand_bank_deg` rolls each
    strand's `curve_twist` along its lateral crossing slope for crisp 3D ribbon catchlights. `flatten_ratio` in
    `(0, 1]` compresses the braid cross-section against the normal (defaulting to `0.7` when seated on `surface`,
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
        "crossings": _check_opt_real(crossings, "crossings"),
        "width_m": _check_opt_real(width_m, "width_m"),
        "depth_m": _check_opt_real(depth_m, "depth_m"),
        "taper": _check_real(taper, "taper"),
        "start_u": _check_real(start_u, "start_u"),
        "end_u": _check_real(end_u, "end_u"),
        "samples": _check_opt_int(samples, "samples"),
        "strand_width_scale": _check_real(strand_width_scale, "strand_width_scale"),
        "feed_pairs": _check_int(feed_pairs, "feed_pairs"),
        "feed_end_u": _check_opt_real(feed_end_u, "feed_end_u"),
        "tightness": _check_real(tightness, "tightness"),
        "strand_bank_deg": _check_real(strand_bank_deg, "strand_bank_deg"),
        "flatten_ratio": _check_opt_real(flatten_ratio, "flatten_ratio"),
        "seat_clearance_m": _check_real(seat_clearance_m, "seat_clearance_m"),
    }
    mesh, report = native.curve_braid(
        _pack_curves(curves),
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
    center: Sequence[float],
    axis: Sequence[float] | None = None,
    cinch_mode: Literal["u_norm", "plane"] = "u_norm",
    radius_m: float = 0.015,
    gather_u: float = 0.35,
    width_before: float = 0.25,
    width_after: float = 0.25,
    strength: float = 1.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    flare: float = 0.0,
    min_clearance_m: float = 0.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Gather selected curves into a ponytail or tied bundle at a fraction of each length or a shared plane.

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
    mesh, report = native.curve_gather(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_sub_strands")
def curve_sub_strands(  # noqa: PLR0913
    curves: Geometry,
    *,
    count: int = 2,
    width_scale: float = 0.35,
    thickness_scale: float = 0.5,
    lateral_offset_m: float | None = None,
    normal_offset_m: float = 0.003,
    jitter_amplitude_m: float = 0.008,
    jitter_frequency: float = 6.0,
    start_u_range: tuple[float, float] = (0.0, 0.2),
    end_u_range: tuple[float, float] = (0.75, 1.0),
    root_taper: float = 0.6,
    tip_taper: float = 0.1,
    seed: int = 0,
    include_parents: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Generate secondary sub-strand curves offset in local RMF frame with deterministic 3D curl-noise jitter.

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
    mesh, report = native.curve_sub_strands(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_clump_bundle")
def curve_clump_bundle(  # noqa: PLR0913
    curves: Geometry,
    *,
    flank_count: int = 2,
    flank_spread_scale: float = 0.75,
    flank_width_scale: float = 0.62,
    flank_length_stagger: float = 0.15,
    flank_phase_jitter: float = 0.25,
    flank_tip_splay: float = 0.35,
    liner_count: int = 1,
    liner_offset_m: float = 0.006,
    liner_width_scale: float = 0.95,
    detail_count: int = 1,
    detail_curl_amplitude_m: float = 0.008,
    detail_curl_frequency: float = 6.0,
    detail_width_scale: float = 0.22,
    asymmetry: float = 0.2,
    seed: int = 0,
    include_lead: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Expand directed-tree curves into multi-blade bundles along continuous root-to-tip paths.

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
    mesh, report = native.curve_clump_bundle(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_resolve_overlap", point_sources=points_from("curves"))
def curve_resolve_overlap(  # noqa: PLR0913
    curves: Geometry,
    *,
    min_clearance_m: float = 0.001,
    surface: Geometry | None = None,
    min_surface_clearance_m: float = 0.002,
    layer_order: Sequence[str | int] = (),
    layer_attr: str | None = None,
    radius_mode: Literal["thickness", "width", "anisotropic"] = "thickness",
    iterations: int = 24,
    stiffness: float = 0.75,
    root_pin_u: float = 0.15,
    root_fade_u: float = 0.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    max_push_m: float | None = None,
    convergence_tol_m: float = 1e-5,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Resolve curve-to-curve overlaps with a deterministic BVH iterative PBD clearance solver.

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
        _pack_curves(curves),
        spec,
        surface=None if surface is None else packing.from_geometry(surface),
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_fair")
def curve_fair(  # noqa: PLR0913
    curves: Geometry,
    *,
    smooth: float = 0.25,
    laplacian_weight: float | None = None,
    biharmonic_weight: float | None = None,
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
    """Fair directed-tree curves with an unconditionally stable SPD screened biharmonic solver.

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
    mesh, report = native.curve_fair(_pack_curves(curves), spec)
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@query(id="curve_curvature")
def curve_curvature(curves: Geometry) -> dict[str, Any]:
    """Measure read-only discrete arc-length curvature diagnostics across every directed-tree curve chain.

    Evaluates `kappa_i = 2 * sin(theta_i / 2) / s_bar_i` at every interior (`degree == 2`) vertex while
    cleanly ignoring roots, tips, and branch junctions. Returns global and per-chain `max_curvature`,
    `mean_curvature`, `curvature_variation`, `min_turn_cos`, `inflection_count`, `worst_point_id`, and
    `worst_kink_deg`.

    >>> import math
    >>> from kata import Geometry
    >>> pts = [[0.5 * math.cos(math.pi * i / 8), 0.5 * math.sin(math.pi * i / 8), 0.0] for i in range(9)]
    >>> g = Geometry(point={"id": list(range(9)), "position": pts},
    ...              edge={"point": [[i, i + 1] for i in range(8)]}, whole={"deliver": False})
    >>> report = curve_curvature(g)
    >>> round(report["mean_curvature"], 2), report["inflection_count"]
    (2.0, 0)
    """
    return native.curve_curvature(_pack_curves(curves))


@register(id="curve_indent_by_collider", point_sources=points_from("curves"))
def curve_indent_by_collider(  # noqa: PLR0913
    curves: Geometry,
    *,
    surface: Geometry,
    pressers: Geometry | Sequence[Geometry],
    min_surface_clearance_m: float = 0.001,
    presser_clearance_m: float = 0.0005,
    band_falloff_m: float = 0.015,
    thickness_compress: float = 0.5,
    shoulder_bulge: float = 0.0,
    pin_root: bool = True,
    preserve_length: bool = True,
    transport: Literal["rmf", "none"] = "rmf",
) -> tuple[Geometry, dict[str, Any]]:
    """Press directed curves inward toward an impenetrable backing `surface` beneath external `pressers`.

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
        _pack_curves(curves),
        packing.from_geometry(surface),
        [packing.from_geometry(p) for p in presser_list],
        spec,
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report


@register(id="curve_wrap_surface")
def curve_wrap_surface(  # noqa: PLR0913
    surface: Geometry,
    *,
    strands: int = 8,
    turns: float = 1.5,
    samples: int = 32,
    axis: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    clearance_m: float = 0.002,
    width_m: float = 0.02,
    thickness_m: float = 0.006,
    start_latitude_deg: float = -65.0,
    end_latitude_deg: float = 70.0,
    phase_deg: float = 0.0,
    handedness: float = 1.0,
    layer_step_m: float = 0.0,
    tuck_depth_m: float = 0.0,
    tuck_u: float = 0.18,
) -> tuple[Geometry, dict[str, Any]]:
    """Wrap uniformly angularly spaced spiral/loop curves around a target manifold shell `surface`.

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
    center: Sequence[float] = (0.0, 0.0, 0.0),
    axis: Sequence[float] | None = None,
    up: Sequence[float] | None = None,
    radius_m: float = 0.04,
    lobes: int = 3,
    layers: int = 1,
    turns: float = 1.0,
    samples: int = 32,
    width_m: float = 0.02,
    thickness_m: float = 0.006,
    tuck_center: float = 0.35,
    overlap_lift_m: float = 0.004,
    ribbon_roll_deg: float = 20.0,
    tilt_deg: float = 0.0,
    surface: Geometry | None = None,
    seat_offset_m: float = 0.0,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Generate parametric folded-loop, rosette, figure-eight, torus-coil, or bun directed-tree curves.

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
        "center": _check_vec3(center, "center"),
        "axis": None if axis is None else _check_vec3(axis, "axis"),
        "up": None if up is None else _check_vec3(up, "up"),
        "radius_m": _check_real(radius_m, "radius_m"),
        "lobes": _check_int(lobes, "lobes"),
        "layers": _check_int(layers, "layers"),
        "turns": _check_real(turns, "turns"),
        "samples": _check_int(samples, "samples"),
        "width_m": _check_real(width_m, "width_m"),
        "thickness_m": _check_real(thickness_m, "thickness_m"),
        "tuck_center": _check_real(tuck_center, "tuck_center"),
        "overlap_lift_m": _check_real(overlap_lift_m, "overlap_lift_m"),
        "ribbon_roll_deg": _check_real(ribbon_roll_deg, "ribbon_roll_deg"),
        "tilt_deg": _check_real(tilt_deg, "tilt_deg"),
        "seat_offset_m": _check_real(seat_offset_m, "seat_offset_m"),
        "mirror": bool(mirror),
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
    k: int = 3,
    length_jitter: float = 0.0,
    seed: int = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Interpolate guide curves onto scattered `roots` via group-isolated kNN in local surface tangent frames.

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
        "k": int(k),
        "length_jitter": float(length_jitter),
        "seed": int(seed),
    }
    mesh, report = native.curve_interpolate_guides(
        _pack_curves(guides),
        _pack_curves(roots),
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
    clump_count: int | None = None,
    clump_profile: Sequence[tuple[float, float]] | None = None,
    twist_deg: float = 0.0,
    crossover_rate: float = 0.0,
    group_attr: str | None = None,
    preserve_length: bool = True,
    seed: int = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Apply generic multi-level hierarchical curve clumping with profile ramp, twist, and group isolation.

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
        "twist_deg": float(twist_deg),
        "crossover_rate": float(crossover_rate),
        "group_attr": group_attr,
        "preserve_length": bool(preserve_length),
        "seed": int(seed),
    }
    packed_guides = None if clump_guides is None else _pack_curves(clump_guides)
    mesh, report = native.curve_clump(_pack_curves(curves), spec, clump_guides=packed_guides)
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
    min_inner_clearance_m: float | None = None,
    max_outer_clearance_m: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Align `point["curve_normal"]` to `surface` outward normals blended along `curve_u` into Wang 2008 RMF.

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
        _pack_curves(curves),
        packing.from_geometry(surface),
        spec,
        outer_shell=packed_outer,
    )
    return packing.to_geometry(mesh, _curve_whole(curves)), report
