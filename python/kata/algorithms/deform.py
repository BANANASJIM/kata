"""Deforming geometries and skeletons with smooth fields and per-vertex displacements."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.value import Data, Geometry, Skeleton, require_geometry
from kata.geometry import move
from kata.kernels import native
from kata.kernels.geometry import normalize_turn, rotation_quaternion
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import ordered_grid
from kata.kernels.native.deform import patch_sculpt_offsets

IDENTITY_MAT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
MIX_SUM_TOL = 1e-4
UNIT_EPS = 1e-12
CAGE_DRIFT_TOL_M = 1e-5
RIGID_ROTATION_TOL = 1e-6


def _within(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith((f"{prefix}.", f"{prefix}/"))


def _quat_matrix(q: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = float(np.linalg.norm(q))
    if norm <= UNIT_EPS:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _world_matrices(skeleton: Skeleton) -> NDArray[np.float64]:
    parents = skeleton.joint["parent"]
    translations = skeleton.joint["translation"].astype(np.float64)
    rotations = skeleton.joint["rotation"].astype(np.float64)
    scales = skeleton.joint["scale"].astype(np.float64)
    done: list[NDArray[np.float64] | None] = [None] * len(skeleton.names)

    def resolve(index: int) -> NDArray[np.float64]:
        cached = done[index]
        if cached is not None:
            return cached
        local = np.eye(4, dtype=np.float64)
        local[:3, :3] = _quat_matrix(rotations[index]) * scales[index][None, :]
        local[:3, 3] = translations[index]
        parent = int(parents[index])
        world = local if parent < 0 else resolve(parent) @ local
        done[index] = world
        return world

    return np.stack([resolve(i) for i in range(len(skeleton.names))], axis=0)


def _rotation_cols(turn: Mapping[str, Any] | None) -> list[list[float]]:
    if turn is None:
        return IDENTITY_MAT
    axis = np.asarray(turn["axis"], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(axis).all() or norm <= UNIT_EPS:
        message = "a turn needs a nonzero finite axis, like [0, 0, 1]"
        raise ValueError(message)
    degrees = float(turn["degrees"])
    if not math.isfinite(degrees):
        message = "turn degrees must be finite"
        raise ValueError(message)
    ax, ay, az = axis / norm
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    mat = np.array(
        [
            [t * ax * ax + c, t * ax * ay - s * az, t * ax * az + s * ay],
            [t * ax * ay + s * az, t * ay * ay + c, t * ay * az - s * ax],
            [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
        ],
        dtype=np.float64,
    )
    # Rust glam::Mat3::from_cols_array_2d expects column vectors.
    return [[float(v) for v in col] for col in mat.T]


def _geometry_ref(refs: Mapping[str, Geometry | Skeleton], name: str) -> Geometry:
    if name not in refs:
        known = sorted(key for key, item in refs.items() if isinstance(item, Geometry))
        message = f"no geometry reference {name!r}; given: {known}"
        raise ValueError(message)
    found = refs[name]
    if not isinstance(found, Geometry):
        message = f"reference {name!r} must be a Geometry, got {type(found).__name__}"
        raise TypeError(message)
    return found


def _skeleton_ref(refs: Mapping[str, Geometry | Skeleton]) -> Skeleton:
    if isinstance(refs.get("skeleton"), Skeleton):
        return refs["skeleton"]  # type: ignore[return-value]
    found = [item for item in refs.values() if isinstance(item, Skeleton)]
    if len(found) == 1:
        return found[0]
    message = "joint references need a Skeleton passed in refs"
    raise ValueError(message)


def _landmark_points(geometry: Geometry, name: str) -> list[NDArray[np.float64]]:
    marks: Mapping[str, Any] = geometry.whole.get("landmarks", {})
    if name in marks:
        anchors = [marks[name]]
    else:
        prefix = f"{name}."
        anchors = [anchor for key, anchor in marks.items() if key.startswith(prefix) and "." not in key[len(prefix) :]]
    if not anchors:
        message = f"no landmark {name!r}; give a landmark name or the prefix of numbered ones"
        raise ValueError(message)
    positions = geometry.point["position"].astype(np.float64)
    tris = packing.triangles(geometry)
    return [
        np.asarray(row["barycentric"], dtype=np.float64) @ positions[tris[row["face"]]]
        for row in packing.anchor_rows(geometry, anchors)
    ]


def _joint_world(
    name: str,
    refs: Mapping[str, Geometry | Skeleton],
    bones: Mapping[str, str],
    cache: list[NDArray[np.float64] | None],
) -> NDArray[np.float64]:
    skeleton = _skeleton_ref(refs)
    target = bones.get(name, name)
    if target not in skeleton.names:
        message = f"no joint {target!r}; joints: {list(skeleton.names)}"
        raise ValueError(message)
    worlds = cache[0]
    if worlds is None:
        worlds = _world_matrices(skeleton)
        cache[0] = worlds
    return np.asarray(worlds[skeleton.names.index(target)], dtype=np.float64)


def _locate(
    spec: Mapping[str, Any],
    refs: Mapping[str, Geometry | Skeleton],
    bones: Mapping[str, str],
    cache: list[NDArray[np.float64] | None],
) -> NDArray[np.float64]:
    if "point" in spec:
        return np.asarray(spec["point"], dtype=np.float64)
    if "center" in spec:
        geom = _geometry_ref(refs, spec["center"])
        used = np.unique(packing.triangles(geom).ravel())
        if len(used) == 0:
            message = f"geometry {spec['center']!r} has no vertices"
            raise ValueError(message)
        return np.asarray(geom.point["position"][used].astype(np.float64).mean(axis=0))
    if "region" in spec:
        ref_name, region = spec["region"]
        geom = _geometry_ref(refs, ref_name)
        tris = packing.triangles(geom)[selection.region_triangles(geom, region)]
        used = np.unique(tris.ravel())
        if len(used) == 0:
            message = f"region {region!r} on {ref_name!r} has no vertices"
            raise ValueError(message)
        return np.asarray(geom.point["position"][used].astype(np.float64).mean(axis=0))
    if "landmark" in spec:
        ref_name, name = spec["landmark"]
        return np.asarray(np.mean(_landmark_points(_geometry_ref(refs, ref_name), name), axis=0))
    if "joint" in spec:
        return np.asarray(_joint_world(spec["joint"], refs, bones, cache)[:3, 3])
    if "mix" in spec:
        items = spec["mix"]
        total = sum(float(weight) for _, weight in items)
        if abs(total - 1.0) > MIX_SUM_TOL:
            message = "a mix needs weights that sum to 1"
            raise ValueError(message)
        return sum(
            (_locate(point, refs, bones, cache) * float(weight) for point, weight in items),
            np.zeros(3, dtype=np.float64),
        )
    message = f"unknown point spec: {sorted(spec)}"
    raise ValueError(message)


def _axes(
    spec: Any,
    refs: Mapping[str, Geometry | Skeleton],
    bones: Mapping[str, str],
    cache: list[NDArray[np.float64] | None],
) -> NDArray[np.float64]:
    if spec is None or spec == "world":
        return np.eye(3, dtype=np.float64)
    if "joint" in spec:
        linear = _joint_world(spec["joint"], refs, bones, cache)[:3, :3]
        cols = [linear[:, i] / float(np.linalg.norm(linear[:, i])) for i in range(3)]
        return np.stack(cols, axis=0)
    if "along" in spec:
        along = spec["along"]
        lateral = _locate(along["to"], refs, bones, cache) - _locate(along["from"], refs, bones, cache)
        up = np.asarray(along.get("up", [0.0, 1.0, 0.0]), dtype=np.float64)
        if float(np.linalg.norm(np.cross(lateral, up))) <= UNIT_EPS:
            message = "an along frame runs parallel to its up; give an up across it, like [0, 0, 1]"
            raise ValueError(message)
        lateral = lateral / float(np.linalg.norm(lateral))
        up = up - lateral * float(np.dot(up, lateral))
        up = up / float(np.linalg.norm(up))
        return np.stack([lateral, up, np.cross(lateral, up)], axis=0)
    if "axes" in spec:
        return np.asarray(spec["axes"], dtype=np.float64)
    message = f"unknown frame spec: {spec!r}"
    raise ValueError(message)


def _scale_term(term: Mapping[str, Any], value: float) -> dict[str, Any]:
    scaled = dict(term)
    if "move" in scaled:
        scaled["move"] = [float(v) * value for v in scaled["move"]]
    if "scale" in scaled:
        scaled["scale"] = [float(v) * value for v in scaled["scale"]]
    if scaled.get("turn") is not None:
        turn = dict(scaled["turn"])
        turn["degrees"] = float(turn["degrees"]) * value
        scaled["turn"] = turn
    return scaled


def _expand_controls(
    controls: Mapping[str, float], control_set: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[str] | None, list[str], list[str]]:
    known: Mapping[str, Any] = control_set["controls"]
    extra_terms: list[dict[str, Any]] = []
    joints: list[str] | None = []
    changes: list[str] = []
    hints: list[str] = []
    for name, raw_value in controls.items():
        if name not in known:
            message = f"no control {name!r}; controls: {', '.join(sorted(known))}"
            raise ValueError(message)
        control = known[name]
        value = float(raw_value)
        low, high = control["range"]
        if not (low <= value <= high):
            hints.append(f"{name}={value} is outside the typical range {low}..{high} {control['unit']}")
        if value == 0.0:
            continue
        for term in control["terms"]:
            item = _scale_term(term, value)
            item.setdefault("group", name)
            extra_terms.append(item)
        changes.extend(control.get("changes", ()))
        more = control.get("joints")
        if joints is not None and more is not None:
            joints.extend(more)
        else:
            joints = None
    return extra_terms, joints, changes, hints


def _resolve_term(
    spec: Mapping[str, Any],
    group: int,
    refs: Mapping[str, Geometry | Skeleton],
    bones: Mapping[str, str],
    cache: list[NDArray[np.float64] | None],
) -> dict[str, Any]:
    origin = _locate(spec["at"], refs, bones, cache)
    axes = _axes(spec.get("frame"), refs, bones, cache)
    space = axes if spec.get("space") is None else _axes(spec["space"], refs, bones, cache)
    raw_extent = spec["extent"]
    if isinstance(raw_extent, (int, float)):
        extent = float(raw_extent)
    else:
        a, b = raw_extent
        extent = float(np.linalg.norm(_locate(b, refs, bones, cache) - _locate(a, refs, bones, cache)))
    if not math.isfinite(extent) or extent <= 0.0:
        message = "extent must be finite and positive"
        raise ValueError(message)
    shape = np.asarray(spec.get("shape", [1.0, 1.0, 1.0]), dtype=np.float64)
    pivot_local = np.asarray(spec.get("pivot", [0.0, 0.0, 0.0]), dtype=np.float64)
    pivot = origin + pivot_local @ space
    shift = [float(v) for v in spec.get("move", [0.0, 0.0, 0.0])]
    scale = [float(v) + 1.0 for v in spec.get("scale", [0.0, 0.0, 0.0])]
    seeds = spec.get("seeds")
    if seeds is None and isinstance(spec["at"], Mapping) and "region" in spec["at"]:
        seeds = list(spec["at"]["region"])
    resolved: dict[str, Any] = {
        "group": group,
        "origin": [float(v) for v in origin],
        "axes": [[float(v) for v in row] for row in axes],
        "space": [[float(v) for v in row] for row in space],
        "reach": [float(v) for v in shape * extent],
        "falloff": [float(v) for v in spec["falloff"]],
        "pivot": [float(v) for v in pivot],
        "shift": shift,
        "scale": scale,
        "turn": _rotation_cols(spec.get("turn")),
        "mirror": bool(spec.get("mirror", False)),
    }
    if spec.get("parts") is not None:
        resolved["parts"] = list(spec["parts"])
    if spec.get("geodesic"):
        resolved["geodesic"] = list(spec["geodesic"]) if isinstance(spec["geodesic"], (list, tuple)) else True
    if seeds is not None:
        resolved["seeds"] = list(seeds) if isinstance(seeds, (list, tuple)) else str(seeds)
    return resolved


def _resolve_terms(
    all_terms: Sequence[Mapping[str, Any]],
    refs: Mapping[str, Geometry | Skeleton],
    bones: Mapping[str, str],
) -> list[dict[str, Any]]:
    cache: list[NDArray[np.float64] | None] = [None]
    groups: dict[str, int] = {}
    resolved = []
    for index, item in enumerate(all_terms):
        name = item.get("group")
        group = len(all_terms) + index if name is None else groups.setdefault(str(name), len(groups))
        resolved.append(_resolve_term(item, group, refs, bones, cache))
    return resolved


@register(id="deform_field")
def deform_field(  # noqa: PLR0913
    *,
    terms: Sequence[Mapping[str, Any]] = (),
    controls: Mapping[str, float] | None = None,
    control_set: Mapping[str, Any] | None = None,
    bones: Mapping[str, str] | None = None,
    parts: Sequence[str] | None = None,
    joints: Sequence[str] | None = None,
    **refs: Geometry | Skeleton,
) -> tuple[Data, dict[str, Any]]:
    """Resolve field terms and optional controls into a world-coordinate field Data.

    Pass any referenced geometries or skeletons as keyword inputs (`At` the pre-deform step when sharing
    one field across connected parts) so every part sees the same anchors and revising this single step
    recomputes them together. `controls` requires an explicit `control_set`.

    >>> term = {"at": {"point": [0, 0, 0]}, "extent": 1.0, "falloff": [0.5, 1.0], "move": [1, 0, 0]}
    >>> f, _ = deform_field(terms=[term])
    >>> f.value["terms"][0]["shift"]
    (1.0, 0.0, 0.0)
    """
    all_terms = [dict(t) for t in terms]
    allowed_joints = None if joints is None else list(joints)
    changes: list[str] = []
    hints: list[str] = []
    if controls is not None:
        if control_set is None:
            message = "controls requires an explicit control_set"
            raise ValueError(message)
        more_terms, more_joints, more_changes, hints = _expand_controls(controls, control_set)
        all_terms.extend(more_terms)
        changes.extend(more_changes)
        allowed_joints = more_joints if allowed_joints is None else allowed_joints
    bone_map = dict(bones or {})
    payload: dict[str, Any] = {"terms": _resolve_terms(all_terms, refs, bone_map)}
    if parts is not None:
        payload["parts"] = list(parts)
    if allowed_joints is not None:
        payload["joints"] = [bone_map.get(name, name) for name in allowed_joints]
    if changes:
        payload["changes"] = changes
    if control_set is not None:
        payload |= {key: control_set[key] for key in ("folds", "gap", "tolerance") if key in control_set}
    report: dict[str, Any] = {"hints": hints} | ({"warnings": list(hints)} if hints else {})
    return Data(payload), report


def _term_for_mesh(
    term: Mapping[str, Any],
    geometry: Geometry | None,
    *,
    geodesic: bool,
    seeds: str | None,
    part: str | None,
) -> dict[str, Any] | None:
    if part is not None and term.get("parts") is not None and not any(_within(part, p) for p in term["parts"]):
        return None
    raw_geo = term.get("geodesic", False)
    use_geo = geodesic or (
        raw_geo is True
        or (part is not None and isinstance(raw_geo, (list, tuple)) and any(_within(part, p) for p in raw_geo))
    )
    seed_region = seeds
    if seed_region is None and "seeds" in term:
        raw_seed = term["seeds"]
        if isinstance(raw_seed, (list, tuple)) and len(raw_seed) == 2:  # noqa: PLR2004
            if part is None or raw_seed[0] == part:
                seed_region = str(raw_seed[1])
        elif isinstance(raw_seed, str):
            seed_region = raw_seed
    seed_faces = None
    if use_geo and seed_region is not None and geometry is not None:
        seed_faces = selection.region_triangles(geometry, seed_region).tolist()
    return {
        "group": term["group"],
        "origin": term["origin"],
        "axes": term["axes"],
        "space": term["space"],
        "reach": term["reach"],
        "falloff": term["falloff"],
        "pivot": term["pivot"],
        "shift": term["shift"],
        "scale": term["scale"],
        "turn": term["turn"],
        "mirror": bool(term.get("mirror", False)),
        "geodesic": bool(use_geo),
        "seeds": seed_faces,
    }


def _mesh_terms(
    geometry: Geometry | None,
    field: Data,
    *,
    geodesic: bool,
    seeds: str | None,
    part: str | None,
) -> list[dict[str, Any]]:
    payload = field.value
    if part is not None and payload.get("parts") is not None and not any(_within(part, p) for p in payload["parts"]):
        return []
    prepared = []
    for term in payload.get("terms", ()):
        entry = _term_for_mesh(term, geometry, geodesic=geodesic, seeds=seeds, part=part)
        if entry is not None:
            prepared.append(entry)
    return prepared


def _rigid_faces(geometry: Geometry, *, rigid: bool, rigid_region: str | None) -> NDArray[np.uint32] | None:
    if rigid_region is not None:
        faces = selection.region_triangles(geometry, rigid_region)
        if len(faces) == 0:
            message = f"rigid region {rigid_region!r} has no faces"
            raise ValueError(message)
        return faces
    if rigid:
        return np.empty(0, dtype=np.uint32)
    return None


def _folds_dict(folds: Mapping[str, float] | None, field: Data | None = None) -> dict[str, float] | None:
    chosen = folds if folds is not None else (None if field is None else field.value.get("folds"))
    return None if chosen is None else dict(chosen)


@register(id="deform", parallel=True)
def deform(  # noqa: PLR0913
    geometry: Geometry,
    field: Data,
    *,
    geodesic: bool = False,
    seeds: str | None = None,
    rigid: bool = False,
    rigid_region: str | None = None,
    part: str | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Deform a geometry with a resolved field `Data`, updating normals, morphs and any `rest` shape.

    >>> from kata.algorithms.deform import deform_field
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> term = {"at": {"point": [0, 0, 0]}, "extent": 2.0, "falloff": [1.0, 2.0], "move": [0, 0, 0.5]}
    >>> f, _ = deform_field(terms=[term])
    >>> out, _ = deform(g, f)
    >>> out.point["position"][0].tolist()
    [0.0, 0.0, 0.5]
    """
    terms = _mesh_terms(geometry, field, geodesic=geodesic, seeds=seeds, part=part)
    faces = _rigid_faces(geometry, rigid=rigid, rigid_region=rigid_region)
    moved, report = native.deform_apply(
        packing.from_geometry(geometry),
        terms,
        rigid_faces=faces,
        folds=_folds_dict(folds, field),
        gap=gap if gap is not None else field.value.get("gap"),
    )
    return packing.to_geometry(moved, geometry.whole), report


@register(id="deform_residual", point_sources=points_from("geometry"))
def deform_residual(  # noqa: PLR0913
    geometry: Geometry,
    before: Geometry,
    now: Geometry,
    field: Data,
    *,
    geodesic: bool = False,
    seeds: str | None = None,
    rigid: bool = False,
    rigid_region: str | None = None,
    part: str | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Add only the deformation that following supports did not already give a driven geometry.

    `before` is this slot before the support deform (`At`), `now` is this slot right after the support
    deform (`At`), and `geometry` is its current value (`previous`). Later support rotations turn the
    residual with the local surface frame.

    >>> from kata.algorithms.deform import deform_field
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> term = {"at": {"point": [0, 0, 0]}, "extent": 2.0, "falloff": [1.0, 2.0], "move": [0, 0, 1.0]}
    >>> f, _ = deform_field(terms=[term])
    >>> followed = g.replace(point={"position": g.point["position"] + [0, 0, 0.4]})
    >>> out, _ = deform_residual(followed, g, followed, f)
    >>> out.point["position"][0].tolist()
    [0.0, 0.0, 1.0]
    """
    terms = _mesh_terms(before, field, geodesic=geodesic, seeds=seeds, part=part)
    faces = _rigid_faces(before, rigid=rigid, rigid_region=rigid_region)
    moved, report = native.deform_residual(
        packing.from_geometry(geometry),
        packing.from_geometry(before),
        packing.from_geometry(now),
        terms,
        rigid_faces=faces,
        folds=_folds_dict(folds, field),
        gap=gap if gap is not None else field.value.get("gap"),
    )
    return packing.to_geometry(moved, geometry.whole), report


@register(id="displace")
def displace(
    geometry: Geometry,
    *,
    delta: ArrayLike,
    transport: Literal["surface", "vertex"] = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Apply raw per-point displacements `(N, 3)` in meters, carrying normals, morphs and any `rest` shape.

    Applies fixed vertex-row deltas that do not adapt to upstream topology or proportion changes; for parametric
    edits prefer `deform.surface_conform`, `deform.resolve_clearance`, `deform.deform_field`,
    `shape.offset(frame="surface")`, or `sculpt.sculpt`. `transport` is `surface` (morph targets interpolate
    shifts at their closest rest point) or `vertex`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> out, _ = displace(g, delta=[[0, 0, 0.2], [0, 0, 0.2], [0, 0, 0.2]])
    >>> round(float(out.point["position"][1, 2]), 4)
    0.2
    """
    shifts = np.asarray(delta, dtype=np.float32)
    point_count = len(geometry.point["position"])
    if shifts.shape != (point_count, 3):
        message = f"delta needs shape ({point_count}, 3); got {shifts.shape}"
        raise ValueError(message)
    return _displace(geometry, shifts, transport=transport, folds=folds, gap=gap)


def _displace(  # noqa: PLR0913
    geometry: Geometry,
    shifts: NDArray[np.float32],
    *,
    transport: Literal["surface", "vertex"] = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    rotations: NDArray[np.float64] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    mesh = packing.from_geometry(geometry)
    point_ids = geometry.point["id"]
    order = np.argsort(point_ids)
    rows = order[np.searchsorted(point_ids, mesh["point_ids"], sorter=order)]
    moved, report = native.deform_displace(
        mesh,
        shifts[rows],
        transport=transport,
        folds=_folds_dict(folds),
        gap=gap,
        rotations=None if rotations is None else rotations[rows],
    )
    return packing.to_geometry(moved, geometry.whole), report


def _patch_folds(geometry: Geometry, faces: NDArray[np.intp], folds: Mapping[str, Any]) -> list[dict[str, Any]]:
    cells = {int(face): cell for cell, face in np.ndenumerate(faces)}
    parents = packing.triangle_faces(geometry)
    ids = geometry.face["id"]
    result = []
    for layer, triangles in folds["faces"].items():
        for triangle, kind in zip(triangles, folds["kinds"][layer], strict=True):
            face = int(parents[triangle])
            row, col = cells.get(face, (None, None))
            result.append({"face_id": int(ids[face]), "row": row, "col": col, "kind": kind, "layer": layer})
    return result


@register(id="patch_sculpt", point_sources=points_from("geometry"))
def patch_sculpt(  # noqa: PLR0913
    geometry: Geometry,
    *,
    patch: str | Sequence[Sequence[int]],
    window: tuple[float, float, float, float],
    radii: tuple[float, float],
    peak: tuple[float, float] = (0.5, 0.5),
    edge: Literal["left", "right"] | None = None,
    height: float = 0.0,
    slide: float = 0.0,
    twist_deg: float = 0.0,
    normal_mode: Literal["row", "surface"] = "surface",
    domain: tuple[float, float] = (0.0, 1.0),
    pin_edges: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Lift, slide and roll a drifting crest on a rectangular quad patch.

    Supply stable point IDs in root-to-end rows, left to right, or a face region name with a corresponding
    `<name>/root` edge line. `window=(a,b,c,d)` ramps up over a-b and down over c-d with quintic easing,
    on the normalized centerline arc mapped into `domain`. `peak` drifts from its start to end fraction
    of row arc, with independent left and right `radii`. An `edge` crest requires `pin_edges=False`.
    Height and slide are in metres. Height uses wound geometric point normals in surface mode or one
    frame per row in row mode. Twist is about the row-center tangent through the crest.
    Shared entry points and external points of explicit patches are held. A named patch owns its exit seam.
    Fold entries identify the polygon, zero-based patch cell (null outside the patch), kind and layer.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 3, 2]], 4)
    >>> out, _ = patch_sculpt(g, patch=[[0, 1], [2, 3]], window=(0, .2, .8, 1), radii=(1, 1),
    ...                       domain=(0, .5), edge="left", pin_edges=False, height=.25)
    >>> float(out.point["position"][2, 2])
    0.25
    """
    grid = ordered_grid.resolve(geometry.point["id"], geometry.corner, geometry.face, geometry.edge, patch)
    positions = geometry.point["position"]
    points = grid.points.ravel()
    options = {
        "window": window,
        "radii": radii,
        "peak": peak,
        "edge": edge,
        "height": height,
        "slide": slide,
        "twist_deg": twist_deg,
        "normal_mode": normal_mode,
        "domain": domain,
        "pin_edges": pin_edges,
    }
    shifts, roll = patch_sculpt_offsets(
        positions[points], grid.points.shape[1], grid.external.ravel(), options, forward=grid.forward
    )
    delta = np.zeros_like(positions)
    delta[points] = shifts
    rotations = np.zeros((len(positions), 4), dtype=np.float64)
    rotations[:, 3] = 1
    rotations[points] = roll
    moved, report = _displace(geometry, delta, rotations=rotations)
    return moved, report | {"folds": _patch_folds(geometry, grid.faces, report["folds"])}


def _remap_skin_joints(geometry: Geometry, skeleton: Skeleton) -> dict[str, Any]:
    mesh = packing.from_geometry(geometry)
    if "joints" not in mesh or "joints" not in geometry.whole:
        return mesh
    joints = packing.remap_skin_joints(
        mesh["joints"], mesh["weights"], tuple(geometry.whole["joints"]), skeleton.names, "geometry"
    )
    return mesh | {"joints": joints}


@register(id="deform_skeleton")
def deform_skeleton(
    skeleton: Skeleton,
    before: Geometry,
    after: Geometry,
    *,
    joints: Sequence[str] | None = None,
    tolerance: float = 1e-5,
) -> tuple[Skeleton, dict[str, Any]]:
    """Move skeleton joints to follow a deformed skinned geometry and update inverse bind matrices.

    >>> import numpy as np
    >>> from kata.core.value import Geometry, Skeleton
    >>> s = Skeleton(
    ...     ["root"],
    ...     {
    ...         "parent": np.array([-1], np.int32),
    ...         "translation": np.array([[0, 0, 0]], np.float32),
    ...         "rotation": np.array([[0, 0, 0, 1]], np.float32),
    ...         "scale": np.array([[1, 1, 1]], np.float32),
    ...         "inverse_bind": np.eye(4, dtype=np.float32)[None],
    ...     },
    ... )
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
    ...     point={"skin_joint": np.zeros((3, 1), np.uint16), "skin_weight": np.ones((3, 1), np.float32)},
    ...     whole={"joints": ["root"]},
    ... )
    >>> moved_g = g.replace(point={"position": g.point["position"] + [0, 0.25, 0]})
    >>> out, report = deform_skeleton(s, g, moved_g)
    >>> out.joint["translation"][0].tolist()
    [0.0, 0.25, 0.0]
    """
    rig, report = native.deform_skeleton(
        packing.from_skeleton(skeleton),
        [(_remap_skin_joints(before, skeleton), packing.from_geometry(after))],
        joints=joints,
        tolerance=tolerance,
    )
    updated = dict(skeleton.joint) | {"translation": rig["translations"], "inverse_bind": rig["inverse_binds"]}
    return Skeleton(skeleton.names, updated), report


@query(id="displace_points")
def displace_points(  # noqa: PLR0913
    points: ArrayLike,
    field: Data,
    geometry: Geometry | None = None,
    *,
    geodesic: bool = False,
    seeds: str | None = None,
    rigid: bool = False,
    rigid_region: str | None = None,
    part: str | None = None,
) -> NDArray[np.float32]:
    """Read-only query: where `points` `(N, 3)` would move under a resolved `field`.

    With `geometry`, geodesic detours and rigid fitting apply as in `deform`, so passing
    `geometry.point["position"]` matches `deform(geometry, field, ...)` bit for bit.
    """
    terms = _mesh_terms(geometry, field, geodesic=geodesic, seeds=seeds, part=part)
    if geometry is None:
        return native.deform_points(points, terms)
    mesh = packing.from_geometry(geometry)
    faces = _rigid_faces(geometry, rigid=rigid, rigid_region=rigid_region)
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape == geometry.point["position"].shape and np.array_equal(pts, geometry.point["position"]):
        moved_rows = native.deform_points(mesh["positions"], terms, mesh=mesh, rigid_faces=faces)
        mesh_ids = mesh["point_ids"]
        order = np.argsort(mesh_ids, kind="stable")
        first_rows = order[np.searchsorted(mesh_ids, geometry.point["id"], sorter=order)]
        return np.asarray(moved_rows[first_rows], dtype=np.float32)
    return native.deform_points(pts, terms, mesh=mesh, rigid_faces=faces)


def _match_by_id(
    source_ids: NDArray[Any],
    source_positions: NDArray[Any],
    wanted_ids: NDArray[Any],
    label: str,
) -> NDArray[np.float64]:
    positions = _as_real_array(source_positions, f"{label} positions")
    if positions.shape != (len(source_ids), _COORD_COLS) or not np.isfinite(positions).all():
        msg = f"{label} needs one finite position per point ID"
        raise ValueError(msg)
    wanted = packing.parse_uint64_ids(wanted_ids, name="cage_point_id")
    if len(wanted) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(source_ids) == 0:
        message = f"{label} has no points; binding requires {len(wanted)}"
        raise ValueError(message)
    rows, found = selection.match_ids(source_ids, wanted)
    if not bool(found.all()):
        missing = wanted[~found][:8].tolist()
        message = f"{label} is missing {int(np.sum(~found))} cage point ID(s) (first {missing})"
        raise ValueError(message)
    return positions[rows]


def _resolve_cage_options(method: str, volume: Data | None, exterior: str) -> str:
    resolved = ("tet" if volume is not None else "mvc") if method == "auto" else method
    if resolved not in {"tet", "mvc", "green", "surface"}:
        message = f"unknown cage method {method!r}; expected 'auto', 'tet', 'surface', 'mvc' or 'green'"
        raise ValueError(message)
    if exterior not in {"rigid", "affine"}:
        message = f"unknown exterior mode {exterior!r}; expected 'rigid' or 'affine'"
        raise ValueError(message)
    if resolved == "tet":
        if volume is None:
            message = "method='tet' requires volume"
            raise ValueError(message)
        return resolved
    if volume is not None:
        message = f"volume is only valid for method='tet', not {resolved!r}"
        raise ValueError(message)
    if exterior != "rigid":
        message = f"exterior={exterior!r} is only valid for method='tet'"
        raise ValueError(message)
    return resolved


def _resolve_cage_bind_rows(
    geometry: Geometry,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None,
    region: str | None,
) -> NDArray[np.intp] | None:
    if ids is not None and region is not None:
        message = "pass at most one of ids and region"
        raise ValueError(message)
    if region is not None:
        used_rows = np.flatnonzero(selection.region_point_mask(geometry, region))
        if len(used_rows) == 0:
            message = f"region {region!r} has no vertices"
            raise ValueError(message)
        return np.asarray(used_rows, dtype=np.intp)
    if ids is not None:
        wanted = selection.point_ids(geometry, ids)
        rows, _ = selection.lookup_ids(geometry.point["id"], wanted, name="ids", label="point", allow_empty=False)
        return np.unique(rows)
    return None


def _resolve_cage_deform_weights(
    geometry: Geometry,
    weights: Mapping[str, Any] | ArrayLike | None,
    region: str | None,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None,
) -> tuple[NDArray[np.float64] | None, list[int]]:
    return selection.resolve_point_weights(
        geometry,
        ids=ids,
        region=region,
        weights=weights,
        default_all=False,
        allow_missing_ids=False,
        allow_missing_mapping=True,
        require_unique=isinstance(weights, Mapping),
        require_nonempty_ids=True,
        require_nonempty_region=True,
        ids_label="point",
    )


def _surface_identity(geometry: Geometry, label: str) -> str:
    if (
        not {"id", "position"} <= geometry.point.keys()
        or "point" not in geometry.corner
        or not {"size", "id"} <= geometry.face.keys()
    ):
        msg = f"{label} requires polygon topology and stable IDs"
        raise ValueError(msg)
    ids = geometry.point["id"]
    positions = geometry.point["position"]
    if positions.shape != (len(ids), _COORD_COLS) or not np.isfinite(positions).all():
        msg = f"{label} needs one finite position per point ID"
        raise ValueError(msg)
    if len(np.unique(ids)) != len(ids) or len(np.unique(geometry.face["id"])) != len(geometry.face["id"]):
        msg = f"{label} needs unique point and face IDs"
        raise ValueError(msg)
    return packing.polygon_topology_digest(geometry)


_CAGE_INDEX_ARRAYS = frozenset(
    {"point_id", "cage_point_id", "cage_tris", "cells", "face", "tet_verts", "exterior", "ext_face"}
)


def _check_cage_arrays(binding: Data) -> None:
    for name, array in binding.arrays.items():
        index = name in _CAGE_INDEX_ARRAYS
        if array.dtype.kind not in ("iu" if index else "iuf"):
            expected = "integers" if index else "real numbers"
            msg = f"cage binding {name} needs {expected}, got {array.dtype}"
            raise TypeError(msg)

    cage_ids = packing.parse_uint64_ids(binding.arrays["cage_point_id"], name="cage_point_id", allow_empty=False)
    if len(np.unique(cage_ids)) != len(cage_ids):
        msg = "cage binding contains duplicate cage_point_id entries"
        raise ValueError(msg)
    if len(cage_ids) != binding.value["cage_surface_count"]:
        msg = "cage_surface_count must match the saved cage_point_id array"
        raise ValueError(msg)


def _check_cage_metadata(meta: Mapping[str, Any]) -> None:
    if not isinstance(meta["localized"], bool):
        msg = "cage binding localized must be a bool"
        raise TypeError(msg)
    for field in ("cage_surface_count", "cage_interior_count"):
        count = meta[field]
        if isinstance(count, bool) or not isinstance(count, int):
            msg = f"cage binding {field} must be an integer"
            raise TypeError(msg)
        if count < 0:
            msg = f"cage binding {field} must be nonnegative"
            raise ValueError(msg)
    if meta["method"] != "tet" and meta["cage_interior_count"] != 0:
        msg = "only tet bindings can have nonzero cage_interior_count"
        raise ValueError(msg)


def _check_surface_binding(geometry: Geometry, cage: Geometry | Data, binding: Data) -> None:
    if _surface_identity(geometry, "target") != binding.value.get("target_topology"):
        msg = "target topology or IDs changed since cage_bind"
        raise ValueError(msg)
    saved = binding.arrays["point_id"]
    selection.lookup_ids(geometry.point["id"], saved, name="binding point_id", require_unique=True, allow_empty=False)
    if not binding.value["localized"] and len(saved) != len(geometry.point["id"]):
        msg = "surface binding point_id must cover every target point"
        raise ValueError(msg)
    if isinstance(cage, Geometry):
        topology = _surface_identity(cage, "cage")
    else:
        if not isinstance(cage.value, Mapping) or not {"id", "position"} <= cage.arrays.keys():
            msg = "surface cage Data must be a soft_solve result with topology, id and position"
            raise ValueError(msg)
        topology = cage.value.get("polygon_topology_digest", "")
        ids = packing.parse_uint64_ids(cage.arrays["id"], name="cage point IDs")
        if len(ids) != binding.value["cage_surface_count"] or len(np.unique(ids)) != len(ids):
            msg = "cage Data requires one position per unique cage point ID"
            raise ValueError(msg)
    if topology != binding.value.get("cage_topology"):
        msg = "cage topology or IDs changed since cage_bind, pass the original cage deformed or its soft_solve output"
        raise ValueError(msg)


@register(id="cage_bind")
def cage_bind(  # noqa: PLR0913
    geometry: Geometry,
    cage: Geometry,
    *,
    volume: Data | None = None,
    method: Literal["auto", "tet", "mvc", "green", "surface"] = "auto",
    exterior: Literal["rigid", "affine"] = "rigid",
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Bind target `geometry` points to a tetrahedral or surface `cage`.

    `method` is `auto` (`tet` when `volume` is supplied, else `mvc`), `tet`, `surface`, `mvc` or `green`.
    For an open or closed simulation cage choose `method="surface"`. First evaluate or model the fine mesh
    at its intended contact shape. Each point keeps a barycentric foot and its full offset, including at an
    open rim. Pass the solved cage directly to `cage_deform` to avoid another shrinking subdivision pass.
    This preserves existing offsets, including gaps already present at bind time.
    Give `mvc` and `green` a closed cage with room for the points and for where their morphs lead. `green` takes a
    place outside along with the nearest face of the cage, and jumps where a morph crosses it.
    For `tet`, pass a `Volume` `Data` (`tet_mesh`, `tet_volume`, or `tet_update`) whose surface
    matches `cage`. `exterior` is `rigid` (default; clamped foot with SO(3) polar rotation) or
    `affine` (`tet` only). Pass `ids` (stable, or names of lines and landmarks) or `region` to bind only a localized
    subset so unselected vertices remain unmoved with zero extrapolation.

    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> cage = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, _ = tet_volume(cage, cells=[[0, 1, 2, 3]])
    >>> target = Geometry.polygons([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]], [0, 1, 2])
    >>> binding, report = cage_bind(target, cage, volume=vol)
    >>> report["method"], report["inside"]
    ('tet', 3)
    """
    if not isinstance(geometry, Geometry) or not isinstance(cage, Geometry):
        msg = "cage_bind needs a target Geometry and a cage Geometry"
        raise TypeError(msg)
    resolved = _resolve_cage_options(method, volume, exterior)
    topology = {}
    if resolved == "surface":
        topology = {
            "target_topology": _surface_identity(geometry, "target"),
            "cage_topology": _surface_identity(cage, "cage"),
        }
    selected_rows = _resolve_cage_bind_rows(geometry, ids, region)
    if selected_rows is None:
        targets = np.asarray(geometry.point["position"], dtype=np.float64)
        point_id = np.asarray(geometry.point["id"], dtype=np.uint64)
    else:
        targets = np.asarray(geometry.point["position"][selected_rows], dtype=np.float64)
        point_id = np.asarray(geometry.point["id"][selected_rows], dtype=np.uint64)
    cage_surface = np.asarray(cage.point["position"], dtype=np.float64)
    cage_point_id = np.asarray(cage.point["id"], dtype=np.uint64)

    cage_tris: NDArray[np.uint32] | None = None
    cells_arr: NDArray[np.uint32] | None = None
    stale_warnings: list[str] = []
    if resolved == "tet" and volume is not None:
        packed = packing.from_volume(volume, cage)
        cells_arr = packed["cells"]
        interior_arr = packed["interior_position"]
        interior_count = len(interior_arr)
        surf_pos = packed["surface_position"]
        if interior_count > 0 and surf_pos is not None:
            drift = float(np.linalg.norm(cage_surface - surf_pos, axis=1).max())
            if drift > CAGE_DRIFT_TOL_M:
                stale_warnings.append(
                    f"volume interior_position is stale relative to cage surface (max drift {drift:.6g} m); "
                    "run tet_update before cage_bind"
                )
        cage_rest = np.concatenate([cage_surface, interior_arr], axis=0) if interior_count else cage_surface
    else:
        cage_rest, interior_count = cage_surface, 0
        cage_tris = np.asarray(packing.triangles(cage), dtype=np.uint32)

    arrays, report = native.cage_bind(
        targets,
        cage_rest,
        method=resolved,
        cage_tris=cage_tris,
        cells=cells_arr,
        exterior=exterior,
    )
    if stale_warnings:
        report = {**report, "warnings": stale_warnings + list(report.get("warnings", ()))}
    arrays["point_id"] = point_id
    arrays["cage_point_id"] = cage_point_id
    meta = {
        **topology,
        "method": resolved,
        "exterior": exterior,
        "cage_surface_count": len(cage_surface),
        "cage_interior_count": interior_count,
        "localized": selected_rows is not None,
    }
    return Data(value=meta, arrays=arrays), report


def _cage_positions_from_data(cage: Data, cage_point_id: NDArray[Any], interior_count: int) -> NDArray[np.float64]:
    if isinstance(cage.value, Mapping) and cage.value.get("kind") == "volume":
        if "surface_point_id" not in cage.arrays or "surface_position" not in cage.arrays:
            message = "volume Data must contain 'surface_point_id' and 'surface_position' arrays"
            raise ValueError(message)
        surf_curr = _match_by_id(
            cage.arrays["surface_point_id"], cage.arrays["surface_position"], cage_point_id, "cage"
        )
        if interior_count == 0:
            return surf_curr
        if "interior_position" not in cage.arrays:
            message = f"volume Data is missing 'interior_position' array required for {interior_count} interior node(s)"
            raise ValueError(message)
        interior_curr = _as_real_array(cage.arrays["interior_position"], "cage interior_position")
    else:
        if "id" not in cage.arrays or "position" not in cage.arrays:
            message = "cage Data must contain 'id' and 'position' arrays (soft_solve output) or kind='volume'"
            raise ValueError(message)
        surf_curr = _match_by_id(cage.arrays["id"], cage.arrays["position"], cage_point_id, "cage")
        if interior_count == 0:
            return surf_curr
        if "interior" not in cage.arrays:
            message = f"cage Data is missing 'interior' array required for {interior_count} interior node(s)"
            raise ValueError(message)
        interior_curr = _as_real_array(cage.arrays["interior"], "cage interior")
    if interior_curr.shape != (interior_count, 3):
        message = f"cage Data interior shape {interior_curr.shape} does not match binding ({interior_count}, 3)"
        raise ValueError(message)
    return np.concatenate([surf_curr, interior_curr], axis=0)


@register(id="cage_deform", live=("cage",), point_sources=points_from("geometry"))
def cage_deform(  # noqa: PLR0913
    geometry: Geometry,
    binding: Data,
    cage: Geometry | Data,
    *,
    carry: bool = True,
    update_rest: bool = False,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    region: str | None = None,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Deform `geometry` using a `cage_bind` binding and a `Geometry`, `soft_solve` or `Volume` `Data` `cage`.

    For a surface binding pass a deformed cage with matching polygons and point IDs, or its `soft_solve`
    result. Local rotations blended across cage edges carry offsets, normals and tangents.
    The surface fold audit distinguishes open hinges from sheets folded flat onto each other. If the
    geometry cannot distinguish which side folded, both appear in `folds.faces` with `ambiguous` in `folds.kinds`.
    `carry=True` (default) takes along all that is stored on the points, `carry=False` moves positions alone. A
    `morph/*` and a `hinge` lead to a place. With `tet`, `mvc` and `green` the cage moves that place as it would a point
    there, so an eye shut on the deformed head is the shut eye deformed. With `surface` each point holds on to its own
    part of the cage: morphs and hinges turn with it and keep their length. Normals and tangents turn with the surface,
    and `point["curve_normal"]` on faceless edge curves with the cage. UV seams, hard normals and `region/*` stay.
    `update_rest=False`
    (default) keeps `point["rest"]` intact for simulation/posing; set `update_rest=True` for rest-shape FFD.
    Pass at most one of `weights` (dense 1D `(N,)` array in `[0, 1]` or `{ids, weights}` dict), `region`, or
    `ids` to blend displacements smoothly (`p_out = p_in + w * (p_deformed - p_in)`); vertices with weight `0`
    remain bit-for-bit identical.

    >>> from kata.algorithms.deform import cage_bind
    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> cage = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, _ = tet_volume(cage, cells=[[0, 1, 2, 3]])
    >>> target = Geometry.polygons([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]], [0, 1, 2])
    >>> binding, _ = cage_bind(target, cage, volume=vol)
    >>> moved_cage = cage.replace(point={"position": cage.point["position"] + [0, 0.5, 0]})
    >>> out, report = cage_deform(target, binding, moved_cage)
    >>> report["moved"], round(float(out.point["position"][0, 1]), 4)
    (3, 0.6)
    """
    if not isinstance(cage, Geometry | Data):
        msg = f"cage must be a Geometry or Data, got {type(cage).__name__}"
        raise TypeError(msg)
    if not isinstance(carry, bool | np.bool_):
        msg = f"carry must be a bool, got {type(carry).__name__}"
        raise TypeError(msg)
    if not isinstance(geometry, Geometry) or not isinstance(binding, Data) or not isinstance(binding.value, Mapping):
        msg = "cage_deform needs a target Geometry and cage_bind Data"
        raise TypeError(msg)
    meta = binding.value
    if (
        not {"method", "exterior", "cage_interior_count", "cage_surface_count", "localized"} <= meta.keys()
        or not {"cage_point_id", "point_id"} <= binding.arrays.keys()
    ):
        msg = "incomplete cage_bind Data"
        raise ValueError(msg)
    _check_cage_metadata(meta)
    _check_cage_arrays(binding)
    method = meta["method"]
    exterior = meta["exterior"]
    interior_count = meta["cage_interior_count"]
    cage_point_id = binding.arrays["cage_point_id"]
    if method == "surface":
        _check_surface_binding(geometry, cage, binding)

    if isinstance(cage, Geometry):
        if interior_count > 0:
            message = (
                f"tet cage binding requires {interior_count} interior node(s); "
                "pass a soft_solve or Volume Data slot as cage instead of a surface Geometry"
            )
            raise ValueError(message)
        cage_curr = _match_by_id(cage.point["id"], cage.point["position"], cage_point_id, "cage")
    else:
        cage_curr = _cage_positions_from_data(cage, cage_point_id, interior_count)

    dense_w, missing_w = _resolve_cage_deform_weights(geometry, weights, region, ids)
    mesh = packing.from_geometry(geometry)
    mesh_weights = _mesh_weights_for_rows(geometry, mesh["point_ids"], dense_w)

    moved, report = native.cage_deform(
        mesh,
        method,
        binding.arrays,
        cage_curr,
        exterior=exterior,
        carry=bool(carry),
        update_rest=update_rest,
        folds=_folds_dict(folds),
        gap=_validate_optional_nonnegative_float("gap", gap),
        weights=mesh_weights,
        allow_unbound=meta["localized"],
    )
    if missing_w:
        report = {
            **report,
            "warnings": [*list(report.get("warnings", ())), f"{len(missing_w)} weighted point(s) no longer exist"],
        }
    return packing.to_geometry(moved, geometry.whole), report


_CONFORM_FALLOFFS = frozenset({"arap", "poisson", "harmonic"})


def _resolve_conform_contacts(
    geometry: Geometry,
    region: str | None,
    points: Sequence[int] | None,
) -> NDArray[np.uint64] | None:
    if region is not None and points is not None:
        message = "pass at most one of region and points"
        raise ValueError(message)
    if region is not None:
        used_rows = np.flatnonzero(selection.region_point_mask(geometry, region))
        if len(used_rows) == 0:
            message = f"region {region!r} has no vertices"
            raise ValueError(message)
        return np.asarray(geometry.point["id"][used_rows], dtype=np.uint64)
    if points is not None:
        rows, _ = selection.lookup_ids(
            geometry.point["id"], points, name="points", label="contact point", allow_empty=False
        )
        return np.asarray(geometry.point["id"][rows], dtype=np.uint64)
    return None


def _resolve_conform_offsets(
    geometry: Geometry,
    mesh_point_ids: NDArray[np.uint64],
    offset_m: float | ArrayLike,
    points: Sequence[int] | None,
) -> NDArray[np.float64]:
    raw = np.asarray(offset_m, dtype=np.float64)
    if not bool(np.isfinite(raw).all()):
        message = "offset_m must be finite"
        raise ValueError(message)
    if raw.ndim == 0:
        return np.full(len(mesh_point_ids), float(raw), dtype=np.float64)
    if raw.ndim != 1:
        message = f"offset_m must be a scalar or 1D array; got shape {raw.shape}"
        raise ValueError(message)
    if points is not None and len(raw) == len(points):
        by_id = {int(pid): float(val) for pid, val in zip(points, raw.tolist(), strict=True)}
        return np.array([by_id.get(int(pid), 0.0) for pid in mesh_point_ids.tolist()], dtype=np.float64)
    n_pts = len(geometry.point["position"])
    if len(raw) == n_pts:
        point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
        order = np.argsort(point_ids)
        rows = order[np.searchsorted(point_ids, mesh_point_ids, sorter=order)]
        return np.asarray(raw[rows], dtype=np.float64)
    message = f"offset_m length {len(raw)} does not match point count {n_pts}"
    raise ValueError(message)


@register(id="surface_conform", point_sources=points_from("geometry"))
def surface_conform(  # noqa: PLR0913
    geometry: Geometry,
    support: Geometry,
    *,
    region: str | None = None,
    points: str | Sequence[int] | None = None,
    support_region: str | None = None,
    offset_m: float | ArrayLike = 0.0,
    falloff: Literal["arap", "poisson", "harmonic"] = "arap",
    falloff_m: float | None = None,
    iterations: int = 8,
    enforce_clearance: bool = True,
    transport: Literal["surface", "vertex"] = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Conform contact vertices of `geometry` onto `support` with smooth ARAP, Poisson, or harmonic falloff.

    By default, `point["stiffness"]` damps point motion by `1 - stiffness`.
    A value of 1 pins the point. Set `respect_stiffness=False` to ignore the field.

    Select contacts with `region` or `points` (omitting both conforms all referenced vertices). `offset_m` is one
    distance, one for each point of the geometry, or one for each of `points` where those are IDs. `support` is
    read at its current step (`At`) by default so recipes can follow with `connect.bind` and `connect.follow`
    without cycles. Preserves quads, UV seams, hard normals, `morph/*`, and optional `point["rest"]`.
    See also: `deform.resolve_clearance`, `surface.clearance`, `surface.surface_settle`.

    >>> from kata.core.value import Geometry
    >>> patch = Geometry.polygons([[0, 0, 0.1], [1, 0, 0.1], [0, 1, 0.1]], [0, 1, 2])
    >>> floor = Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [0, 1, 2, 3], 4)
    >>> out, report = surface_conform(patch, floor, offset_m=0.01)
    >>> round(float(out.point["position"][0, 2]), 4), report["penetrating"]
    (0.01, 0)
    """
    if falloff not in _CONFORM_FALLOFFS:
        message = f"unknown falloff {falloff!r}; expected 'arap', 'poisson' or 'harmonic'"
        raise ValueError(message)
    if falloff_m is not None:
        fm = float(falloff_m)
        if not math.isfinite(fm) or fm <= 0.0:
            message = "falloff_m must be finite and positive"
            raise ValueError(message)
        falloff_m = fm
    if iterations < 0:
        message = f"iterations must be non-negative, got {iterations}"
        raise ValueError(message)
    ids = None if points is None else selection.point_ids(geometry, points, label="points")
    # An offset for every point of the geometry is in the order of its table, whatever is selected.
    if points is not None and np.ndim(offset_m) == 1 and len(np.asarray(offset_m)) != len(geometry.point["id"]):
        ids, offset_m = selection.point_ids_of(geometry, points, offset_m, label="points")
    contact_ids = _resolve_conform_contacts(geometry, region, ids)
    mesh = packing.from_geometry(geometry)
    offsets = _resolve_conform_offsets(geometry, mesh["point_ids"], offset_m, ids)
    support_mesh = packing.from_geometry(support)
    if support_region is not None:
        support_mesh["regions"] = {support_region: selection.region_triangles(support, support_region)}
    moved, report = native.surface_conform(
        mesh,
        support_mesh,
        contact_ids=contact_ids,
        support_region=support_region,
        offsets=offsets,
        falloff=falloff,
        falloff_m=falloff_m,
        iterations=iterations,
        enforce_clearance=enforce_clearance,
        transport=transport,
        update_rest=update_rest,
        respect_stiffness=respect_stiffness,
        folds=_folds_dict(folds),
        gap=gap,
    )
    return packing.to_geometry(moved, geometry.whole), report


def _validate_nonnegative_float(name: str, value: float) -> float:
    if isinstance(value, bool | np.bool_):
        message = f"{name} must be a real number, not bool"
        raise TypeError(message)
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        message = f"{name} must be finite and non-negative, got {value}"
        raise ValueError(message)
    return val


def _validate_clearance_params(
    clearance_m: float,
    falloff_m: float,
    smooth_iters: int,
    max_shift_m: float | None,
) -> tuple[float, float, int, float | None]:
    c_val = _validate_nonnegative_float("clearance_m", clearance_m)
    f_val = _validate_nonnegative_float("falloff_m", falloff_m)
    if isinstance(smooth_iters, bool | np.bool_) or not isinstance(smooth_iters, int | np.integer) or smooth_iters < 0:
        message = f"smooth_iters must be a non-negative integer, got {smooth_iters!r}"
        raise ValueError(message)
    cap_val: float | None = None
    if max_shift_m is not None:
        if isinstance(max_shift_m, bool | np.bool_):
            message = "max_shift_m must be a real number, not bool"
            raise TypeError(message)
        cap = float(max_shift_m)
        if not math.isfinite(cap) or cap <= 0.0:
            message = f"max_shift_m must be finite and positive, got {max_shift_m}"
            raise ValueError(message)
        cap_val = cap
    return c_val, f_val, int(smooth_iters), cap_val


def _collect_obstacle_arg(
    obstacles: Geometry | Sequence[Geometry] | Mapping[str, Geometry] | None,
) -> list[Geometry]:
    if obstacles is None:
        return []
    if isinstance(obstacles, Geometry):
        return [obstacles]
    if isinstance(obstacles, Mapping):
        return [require_geometry(obstacles[key], f"obstacles[{key!r}]") for key in sorted(obstacles)]
    if isinstance(obstacles, Sequence) and not isinstance(obstacles, str | bytes | bytearray):
        return [require_geometry(val, f"obstacles[{idx}]") for idx, val in enumerate(obstacles)]
    message = f"obstacles must be a Geometry, sequence, or mapping of Geometry; got {type(obstacles).__name__}"
    raise TypeError(message)


def _collect_obstacles(
    obstacles: Geometry | Sequence[Geometry] | Mapping[str, Geometry] | None,
    more_obstacles: Mapping[str, Geometry],
) -> list[Geometry]:
    collected = _collect_obstacle_arg(obstacles)
    collected.extend(require_geometry(more_obstacles[name], f"obstacle {name!r}") for name in sorted(more_obstacles))
    if not collected:
        message = "resolve_clearance requires at least one obstacle geometry"
        raise ValueError(message)
    return collected


def _pack_obstacle_meshes(obstacles: Sequence[Geometry]) -> list[dict[str, Any]]:
    packed: list[dict[str, Any]] = []
    for obs in obstacles:
        if not packing.has_faces(obs):
            continue
        unsplit = obs.replace(corner={name: None for name in obs.corner if name != "point"})
        packed.append(packing.from_geometry(unsplit))
    return packed


@register(id="resolve_clearance", parallel=True, point_sources=points_from("geometry"))
def resolve_clearance(  # noqa: PLR0913
    geometry: Geometry,
    obstacles: Geometry | Sequence[Geometry] | Mapping[str, Geometry] | None = None,
    *,
    clearance_m: float = 0.002,
    falloff_m: float = 0.015,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    smooth_iters: int = 3,
    max_shift_m: float | None = None,
    update_rest: bool = False,
    **more_obstacles: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Push overlapping layers clear of obstacles and report remaining vertex and face crossings.

    For clothes or hair that clip through the skin.
    Accepts a single `Geometry`, a sequence or mapping of `Geometry` objects via `obstacles`, and/or named
    obstacle slots via keyword arguments (for multi-obstacle `Character` recipes). Uses per-obstacle Parry3D
    BVHs to resolve all obstacles simultaneously without double-pushing, propagates smooth harmonic falloff
    across `falloff_m` with `smooth_iters` clearance-guarded smoothing passes, carries normals, morphs and
    optional `rest`, and preserves zero-weight vertices bit-for-bit. `weights` accepts a dense 1D array in `[0, 1]`
    or a `{"ids", "weights"}` mapping directly from `sculpt.soft_select()`.

    Nearby sheets stacked along the push share the largest displacement before weighting. Different weights,
    pinned points and `max_shift_m` can limit clearance. An open obstacle uses local winding with limited reach
    behind it. Cap the openings for a global inside/outside test.

    `penetrating_after` counts active vertices. A coarse face can still cut through an obstacle with all
    vertices clear. `crossing_pairs_after` counts crossing polygon pairs across the full output, per obstacle
    and summed. `self_crossing_pairs_before`, `self_crossing_pairs_after` and `self_crossing_pairs_introduced`
    distinguish existing crossings from new pairs. Locate them with `mesh.intersecting_faces` or
    `mesh.intersecting_faces_diff` using `touch=0`. Pass `folds["faces"]["rest"]` or the corresponding morph
    entry to `mesh.locate`. Polygon IDs repeat once per affected triangle in the order of `folds["kinds"]`.
    For inverted or collapsed triangles, try a longer falloff or a smaller shift.
    See also: `surface.clearance`, `deform.surface_conform`, `surface.surface_settle`.

    >>> from kata.core.value import Geometry
    >>> patch = Geometry.polygons(
    ...     [[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]],
    ...     [[0, 1, 2, 3]],
    ...     4,
    ... )
    >>> floor = Geometry.polygons(
    ...     [[-1, -1, 0.01], [1, -1, 0.01], [1, 1, 0.01], [-1, 1, 0.01]],
    ...     [[0, 1, 2, 3]],
    ...     4,
    ... )
    >>> out, report = resolve_clearance(patch, floor, clearance_m=0.002)
    >>> report["penetrating_after"], round(float(out.point["position"][0, 2]), 3)
    (0, 0.012)
    """
    c_val, f_val, s_iters, cap_val = _validate_clearance_params(clearance_m, falloff_m, smooth_iters, max_shift_m)
    obstacle_list = _collect_obstacles(obstacles, more_obstacles)
    dense_w, missing_w = _resolve_cage_deform_weights(geometry, weights, region, ids)

    mesh = packing.from_geometry(geometry)
    mesh_weights: NDArray[np.float64] | None = None
    if dense_w is not None:
        point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
        if len(point_ids) == 0:
            mesh_weights = np.empty(0, dtype=np.float64)
        else:
            order = np.argsort(point_ids)
            rows = order[np.searchsorted(point_ids, mesh["point_ids"], sorter=order)]
            mesh_weights = np.asarray(dense_w[rows], dtype=np.float64)

    obs_meshes = _pack_obstacle_meshes(obstacle_list)
    moved, report = native.resolve_clearance(
        mesh,
        obs_meshes,
        clearance_m=c_val,
        falloff_m=f_val,
        weights=mesh_weights,
        smooth_iters=s_iters,
        max_shift_m=cap_val,
        update_rest=update_rest,
    )
    if missing_w:
        report = {
            **report,
            "warnings": [*list(report.get("warnings", ())), f"{len(missing_w)} weighted point(s) no longer exist"],
        }
    return packing.to_geometry(moved, geometry.whole), report


_RELAX_MODES = frozenset({"laplacian", "equalize", "isotropic"})
_RELAX_BOUNDARIES = frozenset({"fix", "slide", "free"})
_RELAX_TRANSPORTS = frozenset({"surface", "vertex"})
_SLIDE_KEYS = frozenset({"ids", "plane", "curve", "target_region", "closed"})
_PLANE_SHAPE = (2, 3)
_CURVE_NDIM = 2
_MIN_CURVE_POINTS = 2
_COORD_COLS = 3
_EDGE_PAIR_COLS = 2
_MIN_POLY_CORNERS = 3
_MAX_CORNER_ANGLE_DEG = 180.0


def _as_real_array(raw: Any, label: str) -> NDArray[np.float64]:
    arr = np.asarray(raw)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        message = f"{label} must be a numeric array, got dtype {arr.dtype}"
        raise TypeError(message)
    return arr.astype(np.float64, copy=False)


def _validate_real_param(
    name: str,
    value: Any,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    val = float(value)
    if not math.isfinite(val):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    if lo is not None and (val <= lo if strict_lo else val < lo):
        op = ">" if strict_lo else ">="
        message = f"{name} must be {op} {lo}, got {value!r}"
        raise ValueError(message)
    if hi is not None and val > hi:
        message = f"{name} must be <= {hi}, got {value!r}"
        raise ValueError(message)
    return val


def _validate_relax_params(  # noqa: PLR0913
    *,
    iterations: int,
    step: float,
    mode: str,
    max_aspect: float,
    corner_angle_deg: float,
    boundary: str,
    max_slide_m: float | None,
    min_normal_dot: float,
    transport: str,
    update_rest: bool,
) -> tuple[int, float, float, float, float | None, float, bool]:
    if isinstance(iterations, bool | np.bool_) or not isinstance(iterations, int | np.integer) or iterations < 0:
        message = f"iterations must be a non-negative integer, got {iterations!r}"
        raise ValueError(message)
    step_val = selection.validate_unit_float(step, "step")
    if mode not in _RELAX_MODES:
        message = f"unknown mode {mode!r}; expected 'laplacian', 'equalize' or 'isotropic'"
        raise ValueError(message)
    aspect_val = _validate_real_param("max_aspect", max_aspect, lo=1.0)
    corner_val = _validate_real_param("corner_angle_deg", corner_angle_deg, lo=0.0, hi=_MAX_CORNER_ANGLE_DEG)
    if boundary not in _RELAX_BOUNDARIES:
        message = f"unknown boundary {boundary!r}; expected 'fix', 'slide' or 'free'"
        raise ValueError(message)
    cap_val = None if max_slide_m is None else _validate_real_param("max_slide_m", max_slide_m, lo=0.0, strict_lo=True)
    dot_val = _validate_real_param("min_normal_dot", min_normal_dot, lo=-1.0, hi=1.0)
    if transport not in _RELAX_TRANSPORTS:
        message = f"unknown transport {transport!r}; expected 'surface' or 'vertex'"
        raise ValueError(message)
    if not isinstance(update_rest, bool | np.bool_):
        message = f"update_rest must be a bool, got {type(update_rest).__name__}"
        raise TypeError(message)
    return int(iterations), step_val, aspect_val, corner_val, cap_val, dot_val, bool(update_rest)


def _parse_plane_slide(idx: int, entry: Mapping[str, Any], resolved_ids: list[int]) -> dict[str, Any]:
    if "closed" in entry:
        message = f"slides[{idx}]: 'closed' is only valid for 'curve' constraints"
        raise ValueError(message)
    plane = _as_real_array(entry["plane"], f"slides[{idx}]['plane']")
    if plane.shape != _PLANE_SHAPE or not bool(np.isfinite(plane).all()):
        message = f"slides[{idx}]['plane'] must be finite [origin, normal] with shape (2, 3)"
        raise ValueError(message)
    norm = float(np.linalg.norm(plane[1]))
    if norm <= UNIT_EPS:
        message = f"slides[{idx}]['plane'] normal must be nonzero"
        raise ValueError(message)
    return {
        "kind": "plane",
        "ids": resolved_ids,
        "origin": plane[0].tolist(),
        "normal": (plane[1] / norm).tolist(),
    }


def _parse_curve_slide(idx: int, entry: Mapping[str, Any], resolved_ids: list[int]) -> dict[str, Any]:
    raw_closed = entry.get("closed", False)
    if not isinstance(raw_closed, bool | np.bool_):
        message = f"slides[{idx}]['closed'] must be a bool"
        raise TypeError(message)
    closed = bool(raw_closed)
    curve = _as_real_array(entry["curve"], f"slides[{idx}]['curve']")
    if curve.ndim != _CURVE_NDIM or curve.shape[0] < _MIN_CURVE_POINTS or curve.shape[1] != _COORD_COLS:
        message = f"slides[{idx}]['curve'] must have shape (K, 3) with K >= 2, got {curve.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(curve).all()):
        message = f"slides[{idx}]['curve'] points must be finite"
        raise ValueError(message)
    diffs = np.diff(curve, axis=0)
    total_len = float(np.linalg.norm(diffs, axis=1).sum())
    if closed:
        total_len += float(np.linalg.norm(curve[0] - curve[-1]))
    if total_len <= UNIT_EPS:
        message = f"slides[{idx}]['curve'] must have positive total length"
        raise ValueError(message)
    return {
        "kind": "curve",
        "ids": resolved_ids,
        "points": curve.tolist(),
        "closed": closed,
    }


def _parse_target_region_slide(
    target: Geometry,
    idx: int,
    entry: Mapping[str, Any],
    resolved_ids: list[int],
) -> dict[str, Any]:
    if "closed" in entry:
        message = (
            f"slides[{idx}]: 'closed' is inferred from 'target_region' topology and is only valid for literal "
            "'curve' constraints"
        )
        raise ValueError(message)
    poly, closed = selection.region_edge_polyline(
        target,
        entry["target_region"],
        label=f"slides[{idx}]['target_region']",
    )
    return {
        "kind": "curve",
        "ids": resolved_ids,
        "points": poly.tolist(),
        "closed": closed,
    }


def _parse_slide_entry(
    geometry: Geometry,
    target: Geometry,
    idx: int,
    entry: Any,
    seen_ids: set[int],
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        message = f"slides[{idx}] must be a mapping, got {type(entry).__name__}"
        raise TypeError(message)
    unknown = sorted(set(entry) - _SLIDE_KEYS)
    if unknown:
        message = f"slides[{idx}] has unknown key(s): {unknown}"
        raise ValueError(message)
    if "ids" not in entry:
        message = f"slides[{idx}] must contain 'ids'"
        raise ValueError(message)
    kinds = [key for key in ("plane", "curve", "target_region") if key in entry]
    if len(kinds) != 1:
        message = f"slides[{idx}] must specify exactly one of 'plane', 'curve', or 'target_region'"
        raise ValueError(message)
    rows, _ = selection.lookup_ids(
        geometry.point["id"],
        selection.point_ids(geometry, entry["ids"], label=f"slides[{idx}]['ids']", allow_face_regions=True),
        name=f"slides[{idx}]['ids']",
        label="slide point",
        allow_empty=True,
        require_unique=True,
    )
    resolved_ids = [int(pid) for pid in geometry.point["id"][rows].tolist()]
    overlap = seen_ids.intersection(resolved_ids)
    if overlap:
        message = f"point ID(s) appear in multiple slide constraints: {sorted(overlap)[:8]}"
        raise ValueError(message)
    seen_ids.update(resolved_ids)
    kind = kinds[0]
    if kind == "plane":
        return _parse_plane_slide(idx, entry, resolved_ids)
    if kind == "curve":
        return _parse_curve_slide(idx, entry, resolved_ids)
    return _parse_target_region_slide(target, idx, entry, resolved_ids)


def _resolve_relax_slides(
    geometry: Geometry,
    target: Geometry,
    slides: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if slides is None:
        return None
    if isinstance(slides, str | bytes | bytearray) or not isinstance(slides, Sequence):
        message = f"slides must be a sequence of constraint mappings, got {type(slides).__name__}"
        raise TypeError(message)
    seen_ids: set[int] = set()
    return [_parse_slide_entry(geometry, target, idx, entry, seen_ids) for idx, entry in enumerate(slides)]


def _mesh_weights_for_rows(
    geometry: Geometry,
    mesh_point_ids: NDArray[np.uint64],
    dense_w: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    if dense_w is None:
        return None
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(point_ids) == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(point_ids)
    rows = order[np.searchsorted(point_ids, mesh_point_ids, sorter=order)]
    return np.asarray(dense_w[rows], dtype=np.float64)


def _polygon_edge_set(geometry: Geometry) -> set[tuple[int, int]]:
    if not packing.has_faces(geometry):
        return set()
    corners = np.asarray(geometry.corner["point"], dtype=np.int64)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    edges: set[tuple[int, int]] = set()
    offset = 0
    for size in sizes.tolist():
        if size >= _MIN_POLY_CORNERS:
            poly = corners[offset : offset + size].tolist()
            for i in range(size):
                u, v = poly[i], poly[(i + 1) % size]
                if u != v:
                    edges.add((u, v) if u < v else (v, u))
        offset += size
    return edges


def _face_region_boundary_edges(geometry: Geometry, face_mask: NDArray[np.bool_]) -> set[tuple[int, int]]:
    if not packing.has_faces(geometry):
        return set()
    corners = np.asarray(geometry.corner["point"], dtype=np.int64)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    in_edges: set[tuple[int, int]] = set()
    out_edges: set[tuple[int, int]] = set()
    offset = 0
    for size, inside in zip(sizes.tolist(), face_mask.tolist(), strict=True):
        if size >= _MIN_POLY_CORNERS:
            poly = corners[offset : offset + size].tolist()
            bucket = in_edges if inside else out_edges
            for i in range(size):
                u, v = poly[i], poly[(i + 1) % size]
                if u != v:
                    bucket.add((u, v) if u < v else (v, u))
        offset += size
    return in_edges & out_edges


def _collect_edge_table_pairs(
    geometry: Geometry,
    poly_edges: set[tuple[int, int]],
    mask: NDArray[np.bool_],
) -> set[tuple[int, int]]:
    edge_pts = np.asarray(geometry.edge["point"], dtype=np.int64)
    pairs: set[tuple[int, int]] = set()
    for (u_raw, v_raw), keep in zip(edge_pts.tolist(), mask.tolist(), strict=True):
        if keep and u_raw != v_raw:
            key = (u_raw, v_raw) if u_raw < v_raw else (v_raw, u_raw)
            if key in poly_edges:
                pairs.add(key)
    return pairs


def _resolve_feature_regions(
    geometry: Geometry,
    poly_edges: set[tuple[int, int]],
    feature_regions: Sequence[str] | None,
) -> set[tuple[int, int]]:
    if feature_regions is None:
        return set()
    if isinstance(feature_regions, str | bytes | bytearray) or not isinstance(feature_regions, Sequence):
        message = f"feature_regions must be a sequence of region names, got {type(feature_regions).__name__}"
        raise TypeError(message)
    selected: set[tuple[int, int]] = set()
    for idx, raw_name in enumerate(feature_regions):
        if not isinstance(raw_name, str):
            message = f"feature_regions[{idx}] must be a str, got {type(raw_name).__name__}"
            raise TypeError(message)
        name = raw_name.removeprefix(selection.REGION_PREFIX)
        if not name:
            message = f"feature_regions[{idx}] must be a non-empty region name"
            raise ValueError(message)
        key = f"{selection.REGION_PREFIX}{name}"
        in_edge = "point" in geometry.edge and key in geometry.edge
        in_face = key in geometry.face
        if not in_edge and not in_face:
            edge_known = selection.region_names(geometry.edge)
            face_known = selection.region_names(geometry.face)
            hint = selection.did_you_mean(name, [*edge_known, *face_known])
            message = f"no feature region {name!r}{hint}; edge regions: {edge_known}, face regions: {face_known}"
            raise ValueError(message)
        if in_edge:
            selected |= _collect_edge_table_pairs(geometry, poly_edges, np.asarray(geometry.edge[key], dtype=bool))
        if in_face:
            selected |= _face_region_boundary_edges(geometry, np.asarray(geometry.face[key], dtype=bool))
    return selected


def _parse_id_pairs(
    pairs: Sequence[Sequence[int]] | NDArray[Any],
    *,
    name: str,
) -> NDArray[np.uint64]:
    if isinstance(pairs, str | bytes | bytearray | Mapping):
        message = f"{name} must be a sequence or (E, 2) array of point-ID pairs, got {type(pairs).__name__}"
        raise TypeError(message)
    if isinstance(pairs, np.ndarray):
        if pairs.size == 0 and pairs.shape in ((0,), (0, _EDGE_PAIR_COLS)):
            return np.empty((0, _EDGE_PAIR_COLS), dtype=np.uint64)
        if pairs.ndim != _EDGE_PAIR_COLS or pairs.shape[1] != _EDGE_PAIR_COLS:
            message = f"{name} must have shape (E, 2), got {pairs.shape}"
            raise ValueError(message)
        flat = packing.parse_uint64_ids(pairs.ravel(), name=name, allow_empty=True)
        return flat.reshape(-1, _EDGE_PAIR_COLS)
    if not isinstance(pairs, Sequence):
        message = f"{name} must be a sequence or (E, 2) array of point-ID pairs, got {type(pairs).__name__}"
        raise TypeError(message)
    if len(pairs) == 0:
        return np.empty((0, _EDGE_PAIR_COLS), dtype=np.uint64)
    flat_items: list[Any] = []
    for idx, pair in enumerate(pairs):
        if isinstance(pair, str | bytes | bytearray | Mapping) or not isinstance(pair, Sequence | np.ndarray):
            message = f"{name}[{idx}] must be a [point_id_a, point_id_b] pair"
            raise TypeError(message)
        if len(pair) != _EDGE_PAIR_COLS:
            message = f"{name}[{idx}] must have length 2, got {len(pair)}"
            raise ValueError(message)
        flat_items.extend((pair[0], pair[1]))
    flat = packing.parse_uint64_ids(flat_items, name=name, allow_empty=True)
    return flat.reshape(-1, _EDGE_PAIR_COLS)


def _parse_explicit_feature_edges(
    geometry: Geometry,
    poly_edges: set[tuple[int, int]],
    feature_edges: str | Sequence[Sequence[int]] | NDArray[Any] | None,
) -> set[tuple[int, int]]:
    if feature_edges is None:
        return set()
    id_pairs = _parse_id_pairs(selection.edge_ids(geometry, feature_edges, label="feature_edges"), name="feature_edges")
    if len(id_pairs) == 0:
        return set()
    rows, _ = selection.lookup_ids(
        geometry.point["id"],
        id_pairs.ravel(),
        name="feature_edges",
        label="feature edge point",
        allow_empty=True,
    )
    row_pairs = rows.reshape(-1, _EDGE_PAIR_COLS)
    selected: set[tuple[int, int]] = set()
    for idx, ((pid_a, pid_b), (r_a, r_b)) in enumerate(zip(id_pairs.tolist(), row_pairs.tolist(), strict=True)):
        if r_a == r_b:
            message = f"feature_edges[{idx}] endpoints must be distinct, got {pid_a}"
            raise ValueError(message)
        key = (r_a, r_b) if r_a < r_b else (r_b, r_a)
        if key not in poly_edges:
            message = f"feature_edges[{idx}] ({pid_a}, {pid_b}) is not a polygon edge of geometry"
            raise ValueError(message)
        selected.add(key)
    return selected


def _resolve_feature_edges(
    geometry: Geometry,
    *,
    preserve_creases: bool,
    preserve_seams: bool,
    feature_edges: str | Sequence[Sequence[int]] | NDArray[Any] | None,
    feature_regions: Sequence[str] | None,
) -> NDArray[np.uint64] | None:
    if not isinstance(preserve_creases, bool | np.bool_):
        message = f"preserve_creases must be a bool, got {type(preserve_creases).__name__}"
        raise TypeError(message)
    if not isinstance(preserve_seams, bool | np.bool_):
        message = f"preserve_seams must be a bool, got {type(preserve_seams).__name__}"
        raise TypeError(message)
    if not preserve_creases and not preserve_seams and feature_edges is None and feature_regions is None:
        return None
    poly_edges = _polygon_edge_set(geometry)
    selected: set[tuple[int, int]] = set()
    if preserve_creases and "point" in geometry.edge and "crease" in geometry.edge:
        creases = np.asarray(geometry.edge["crease"], dtype=np.float64)
        selected |= _collect_edge_table_pairs(geometry, poly_edges, np.isfinite(creases) & (creases > 0.0))
    if preserve_seams and "point" in geometry.edge and "seam" in geometry.edge:
        selected |= _collect_edge_table_pairs(geometry, poly_edges, np.asarray(geometry.edge["seam"], dtype=bool))
    selected |= _resolve_feature_regions(geometry, poly_edges, feature_regions)
    selected |= _parse_explicit_feature_edges(geometry, poly_edges, feature_edges)
    if not selected:
        return None
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    ordered = sorted(selected)
    return np.array([[point_ids[u], point_ids[v]] for u, v in ordered], dtype=np.uint64)


@register(id="surface_relax", point_sources=points_from("geometry"))
def surface_relax(  # noqa: PLR0913
    geometry: Geometry,
    target: Geometry,
    *,
    target_region: str | None = None,
    iterations: int = 10,
    step: float = 0.4,
    mode: Literal["laplacian", "equalize", "isotropic"] = "laplacian",
    mirror: bool = False,
    max_aspect: float = 3.5,
    fixed: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    slides: Sequence[Mapping[str, Any]] | None = None,
    preserve_creases: bool = False,
    preserve_seams: bool = False,
    feature_edges: str | Sequence[Sequence[int]] | NDArray[Any] | None = None,
    feature_regions: Sequence[str] | None = None,
    corner_angle_deg: float = 45.0,
    boundary: Literal["fix", "slide", "free"] = "fix",
    max_slide_m: float | None = None,
    min_normal_dot: float = 0.2,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    transport: Literal["surface", "vertex"] = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Relax `geometry` along `target` with optional X=0 symmetry and 1D feature-curve locks, preserving attributes.

    By default, `point["stiffness"]` damps each relaxation step by `1 - stiffness`.
    A value of 1 pins the point. Set `respect_stiffness=False` to ignore the field.

    `mirror=True` pairs the input across X=0 within 1% of the mean edge length, as in `subd_fit`.
    Each step averages the two projected positions and puts midline points on X=0. A pin on either side
    holds the pair and the higher stiffness applies to both. Hard pins, including fixed boundaries and
    pinned feature endpoints, require exact input symmetry. Use symmetric targets and slides to keep
    the averaged positions on them.

    `mode` selects the tangential step objective:
    - `"laplacian"` (default): polygon 1-ring uniform Laplacian (excluding triangulation diagonals on quads
      and n-gons).
    - `"equalize"`: clamped-anisotropic Knupp TMOP (`mu_2`) quad shape optimization that preserves intentional
      elongated quads up to `max_aspect` (default `3.5`) while reducing corner skew toward `0` deg and pulling
      high-aspect slivers down toward `max_aspect`. Non-quad polygons blend with scale-matched Laplacian.
    - `"isotropic"`: isotropic Knupp TMOP (`W = I`) driving quads toward `1:1` orthogonal squares.

    Every mode projects steps into each vertex's active constraint manifold, re-projects onto `target` with a
    normal-alignment cone guard (`min_normal_dot`, preventing opposite-side snaps on thin slabs or adjacent
    parts), and applies per-step triangle fold backtracking. Reports include `quad_aspect_max_before/after`,
    `quad_skew_max_deg_before/after` (`0.0` when no quad faces exist), `feature_vertices_sliding`,
    `feature_vertices_pinned`, and `feature_max_curve_deviation_m`.

    1D feature-curve sliding lock keeps tagged feature edges strictly on their original 1D polylines while
    allowing smooth interior vertices (`deg == 2`, bend angle `< corner_angle_deg`, default `45.0`) to slide
    tangentially along the curve and relax adjacent quads; endpoints (`deg == 1`), junctions (`deg >= 3`),
    sharp corners (`bend >= corner_angle_deg`), and transverse plane-slide intersections stay 0D pinned.
    Select feature edges with any combination of:
    - `preserve_creases=True`: lock polygon edges where `edge["crease"] > 0`
    - `preserve_seams=True`: lock polygon edges where `edge["seam"]` is true
    - `feature_edges`: explicit `[point_id_a, point_id_b]` pairs
    - `feature_regions`: region names matching `edge["region/<name>"]` and/or boundary edges of
      `face["region/<name>"]`

    Both `ids` and `fixed` take set selectors as in `shape.fair`, e.g. `ids={"exclude": ["rim"]}`.

    Pin vertices bit-for-bit with `fixed` (stable point IDs or names of lines and landmarks; takes precedence over
    `slides`, feature curves, and `boundary`). Constrain subsets to slide along planes or target polylines via `slides`,
    a list of mappings with:
    - plane slide: `{"ids": [...], "plane": [origin, normal]}` (e.g. `[[0, 0, 0], [1, 0, 0]]` for `X=0` midline)
    - curve slide: `{"ids": [...], "curve": [[x, y, z], ...], "closed": False}`
    - target-region curve slide: `{"ids": [...], "target_region": "<name>"}` (bare `<name>` or
      `'region/<name>'` extracting an unbranched open chain or closed loop from `target.edge["region/<name>"]`)
    `boundary` controls open polygon boundary loops not in `fixed`, `slides`, or feature curves: `"fix"`
    (default, pins loops), `"slide"` (slides along boundary tangent and re-projects onto target
    boundary/surface), or `"free"`. Optionally localize with at most one of `ids` (as `fixed`), `region`, or `weights`
    (dense 1D array in `[0, 1]` or `{"ids", "weights"}`). Preserves quads, UV seams, `normal`,
    `shading_normal`, `outline_normal`, `tangent` (keeping `.w`), `uv*`, `color`, `morph/*`, `skin_*`, and
    optional `rest`.
    See also: `deform.surface_conform`, `shape.fair`.

    >>> from kata.core.value import Geometry
    >>> xs = [0.0, 0.1, 0.6, 1.0]
    >>> pts = [[x, y, 0.0] for y in xs for x in xs]
    >>> quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    >>> grid = Geometry.polygons(pts, quads, 4)
    >>> plane = Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    >>> out, report = surface_relax(grid, plane, iterations=15, step=0.4)
    >>> report["edge_length_cv_after"] < report["edge_length_cv_before"]
    True
    """
    require_geometry(target, "target")
    if not isinstance(mirror, bool):
        message = "mirror must be a bool"
        raise TypeError(message)
    iters, step_val, aspect_val, corner_val, cap_val, dot_val, upd_rest = _validate_relax_params(
        iterations=iterations,
        step=step,
        mode=mode,
        max_aspect=max_aspect,
        corner_angle_deg=corner_angle_deg,
        boundary=boundary,
        max_slide_m=max_slide_m,
        min_normal_dot=min_normal_dot,
        transport=transport,
        update_rest=update_rest,
    )
    fixed_ids: NDArray[np.uint64] | None = None
    if fixed is not None:
        fixed_rows, _ = selection.lookup_ids(
            geometry.point["id"],
            selection.point_ids(geometry, fixed, label="fixed", allow_face_regions=True),
            name="fixed",
            label="fixed point",
            allow_empty=True,
            require_unique=True,
        )
        fixed_ids = np.asarray(geometry.point["id"][fixed_rows], dtype=np.uint64)
    resolved_slides = _resolve_relax_slides(geometry, target, slides)
    resolved_features = _resolve_feature_edges(
        geometry,
        preserve_creases=preserve_creases,
        preserve_seams=preserve_seams,
        feature_edges=feature_edges,
        feature_regions=feature_regions,
    )
    dense_w, missing_w = _resolve_cage_deform_weights(geometry, weights, region, ids)

    mesh = packing.from_geometry(geometry)
    mesh_weights = _mesh_weights_for_rows(geometry, mesh["point_ids"], dense_w)
    target_mesh = packing.from_geometry(target)
    if target_region is not None:
        target_mesh["regions"] = {target_region: selection.region_triangles(target, target_region)}

    moved, report = native.surface_relax(
        mesh,
        target_mesh,
        target_region=target_region,
        iterations=iters,
        step=step_val,
        mode=mode,
        mirror=mirror,
        max_aspect=aspect_val,
        fixed=fixed_ids,
        slides=resolved_slides,
        feature_edges=resolved_features,
        corner_angle_deg=corner_val,
        boundary=boundary,
        max_slide_m=cap_val,
        min_normal_dot=dot_val,
        weights=mesh_weights,
        transport=transport,
        update_rest=upd_rest,
        respect_stiffness=respect_stiffness,
        folds=_folds_dict(folds),
        gap=gap,
    )
    if missing_w:
        report = {
            **report,
            "warnings": [*list(report.get("warnings", ())), f"{len(missing_w)} weighted point(s) no longer exist"],
        }
    return packing.to_geometry(moved, geometry.whole), report


_RELIEF_GROUP_KEYS = frozenset(
    {
        "obstacles",
        "thickness_m",
        "reach_m",
        "blend_m",
        "smooth_radius_m",
        "bending_weight",
        "relief_strength",
        "preserve_silhouette",
        "silhouette_radius_m",
        "inward_scale",
        "weight",
    }
)


def _validate_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        message = f"{name} must be finite and positive, got {value}"
        raise ValueError(message)
    return val


def _validate_optional_nonnegative_float(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        message = f"{name} must be finite and non-negative, got {value}"
        raise ValueError(message)
    return val


def _validate_relief_group_config(raw: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    thickness = _validate_nonnegative_float(f"{prefix}thickness_m", raw["thickness_m"])
    reach = _validate_positive_float(f"{prefix}reach_m", raw["reach_m"])
    if reach < thickness:
        message = f"{prefix}reach_m ({reach}) must be >= {prefix}thickness_m ({thickness})"
        raise ValueError(message)
    blend = _validate_nonnegative_float(f"{prefix}blend_m", raw["blend_m"])
    smooth_radius = _validate_nonnegative_float(f"{prefix}smooth_radius_m", raw["smooth_radius_m"])
    bending = selection.validate_unit_float(raw["bending_weight"], f"{prefix}bending_weight")
    strength = _validate_nonnegative_float(f"{prefix}relief_strength", raw["relief_strength"])
    preserve = selection.validate_unit_float(raw["preserve_silhouette"], f"{prefix}preserve_silhouette")
    raw_sil = raw["silhouette_radius_m"]
    sil_radius = None if raw_sil is None else _validate_positive_float(f"{prefix}silhouette_radius_m", raw_sil)
    if preserve > 0.0 and smooth_radius == 0.0 and sil_radius is None:
        message = (
            f"{prefix}preserve_silhouette > 0 with {prefix}smooth_radius_m == 0.0 requires an explicit "
            f"{prefix}silhouette_radius_m (or set {prefix}preserve_silhouette=0.0)"
        )
        raise ValueError(message)
    inward = _validate_nonnegative_float(f"{prefix}inward_scale", raw["inward_scale"])
    weight = _validate_nonnegative_float(f"{prefix}weight", raw["weight"])
    return {
        "thickness_m": thickness,
        "reach_m": reach,
        "blend_m": blend,
        "smooth_radius_m": smooth_radius,
        "bending_weight": bending,
        "relief_strength": strength,
        "preserve_silhouette": preserve,
        "silhouette_radius_m": sil_radius,
        "inward_scale": inward,
        "weight": weight,
    }


def _resolve_group_obstacles(
    raw: Any,
    idx: int,
    more_obstacles: Mapping[str, Geometry],
    used_named: set[str],
) -> list[Geometry]:
    label = f"groups[{idx}]['obstacles']"
    if isinstance(raw, str):
        if raw not in more_obstacles:
            known = sorted(more_obstacles)
            message = f"{label} references unknown obstacle {raw!r}; given: {known}"
            raise ValueError(message)
        used_named.add(raw)
        return [require_geometry(more_obstacles[raw], f"obstacle {raw!r}")]
    if isinstance(raw, Geometry):
        return [raw]
    if isinstance(raw, Mapping):
        found = [require_geometry(raw[key], f"{label}[{key!r}]") for key in sorted(raw)]
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        found = []
        for pos, item in enumerate(raw):
            if isinstance(item, str):
                if item not in more_obstacles:
                    known = sorted(more_obstacles)
                    message = f"{label}[{pos}] references unknown obstacle {item!r}; given: {known}"
                    raise ValueError(message)
                used_named.add(item)
                found.append(require_geometry(more_obstacles[item], f"obstacle {item!r}"))
            else:
                found.append(require_geometry(item, f"{label}[{pos}]"))
    else:
        message = f"{label} must be a Geometry, name, sequence, or mapping; got {type(raw).__name__}"
        raise TypeError(message)
    if not found:
        message = f"{label} must contain at least one obstacle geometry"
        raise ValueError(message)
    return found


def _parse_relief_group_entry(
    idx: int,
    entry: Any,
    more_obstacles: Mapping[str, Geometry],
    defaults: Mapping[str, Any],
    used_named: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(entry, Mapping):
        message = f"groups[{idx}] must be a mapping, got {type(entry).__name__}"
        raise TypeError(message)
    unknown = sorted(set(entry) - _RELIEF_GROUP_KEYS)
    if unknown:
        message = f"groups[{idx}] has unknown key(s): {unknown}"
        raise ValueError(message)
    if "obstacles" not in entry:
        message = f"groups[{idx}] must contain 'obstacles'"
        raise ValueError(message)
    group_obs = _resolve_group_obstacles(entry["obstacles"], idx, more_obstacles, used_named)
    merged = dict(defaults) | {"weight": 1.0} | {k: v for k, v in entry.items() if k != "obstacles"}
    cfg = _validate_relief_group_config(merged, f"groups[{idx}].")
    return _pack_obstacle_meshes(group_obs), cfg


def _resolve_relief_groups(
    obstacles: Geometry | Sequence[Geometry] | Mapping[str, Geometry] | None,
    groups: Sequence[Mapping[str, Any]] | None,
    more_obstacles: Mapping[str, Geometry],
    defaults: Mapping[str, Any],
) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    if groups is None:
        collected = _collect_obstacle_arg(obstacles)
        collected.extend(
            require_geometry(more_obstacles[name], f"obstacle {name!r}") for name in sorted(more_obstacles)
        )
        if not collected:
            message = "envelope_relief requires at least one obstacle geometry or non-empty groups"
            raise ValueError(message)
        cfg = _validate_relief_group_config(dict(defaults) | {"weight": 1.0}, "")
        return [(_pack_obstacle_meshes(collected), cfg)]

    if obstacles is not None:
        message = "pass either obstacles or groups, not both"
        raise ValueError(message)
    if isinstance(groups, str | bytes | bytearray) or not isinstance(groups, Sequence):
        message = f"groups must be a sequence of mappings, got {type(groups).__name__}"
        raise TypeError(message)
    if len(groups) == 0:
        message = "groups must contain at least one group mapping"
        raise ValueError(message)

    used_named: set[str] = set()
    resolved = [
        _parse_relief_group_entry(idx, entry, more_obstacles, defaults, used_named) for idx, entry in enumerate(groups)
    ]
    unused = sorted(set(more_obstacles) - used_named)
    if unused:
        message = f"unused obstacle keyword(s) with groups: {unused}"
        raise ValueError(message)
    return resolved


@register(id="envelope_relief", parallel=True, point_sources=points_from("geometry"))
def envelope_relief(  # noqa: PLR0913
    geometry: Geometry,
    obstacles: Geometry | Sequence[Geometry] | Mapping[str, Geometry] | None = None,
    *,
    groups: Sequence[Mapping[str, Any]] | None = None,
    thickness_m: float = 0.006,
    reach_m: float = 0.025,
    blend_m: float = 0.008,
    smooth_radius_m: float = 0.016,
    bending_weight: float = 0.35,
    relief_strength: float = 0.6,
    preserve_silhouette: float = 1.0,
    silhouette_radius_m: float | None = None,
    inward_scale: float = 0.5,
    max_outward_m: float | None = 0.006,
    max_inward_m: float | None = 0.004,
    min_clearance_m: float | None = 0.0015,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    update_rest: bool = True,
    **more_obstacles: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Transfer smooth, silhouette-preserving relief from enclosed or nearby obstacle layers onto `geometry`.

    Accepts either flat obstacle inputs (`obstacles` and/or `**more_obstacles`) or per-layer `groups`
    (`[{"obstacles": ..., "smooth_radius_m": ..., "blend_m": ..., "thickness_m": ..., "weight": ...}, ...]`,
    where `"obstacles"` holds geometries or string names referencing `**more_obstacles` for recipe replay).
    Each group computes overlap-capped top-2 `C^2` cubic smooth-min signed distances within `reach_m`,
    filters the raw height offset with a matrix-free blended membrane + thin-plate screened biharmonic
    operator (`smooth_radius_m`, `bending_weight`), optionally removes broad silhouette inflation via
    band-pass filtering (`preserve_silhouette`, `silhouette_radius_m`), and sums asymmetric outward/inward
    displacements along welded smooth normals. Clamps by `max_outward_m`/`max_inward_m`, optionally guards
    minimum obstacle clearance (`min_clearance_m`), preserves zero-weight vertices bit-for-bit, and carries
    quads, UV seams, normals, tangents, morphs, `region/*`, `skin_*`, and optional `rest`.
    See also: `deform.resolve_clearance`, `deform.surface_conform`, `shape.fair`.

    >>> from kata.core.value import Geometry
    >>> xs = [-0.04, -0.02, 0.0, 0.02, 0.04]
    >>> pts = [[x, y, 0.0] for y in xs for x in xs]
    >>> quads = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    >>> sheet = Geometry.polygons(pts, quads, 4)
    >>> bar = Geometry.polygons(
    ...     [
    ...         [-0.01, -0.02, -0.02], [0.01, -0.02, -0.02], [0.01, 0.02, -0.02], [-0.01, 0.02, -0.02],
    ...         [-0.01, -0.02, -0.001], [0.01, -0.02, -0.001], [0.01, 0.02, -0.001], [-0.01, 0.02, -0.001],
    ...     ],
    ...     [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5]],
    ...     4,
    ... )
    >>> out, report = envelope_relief(sheet, bar, preserve_silhouette=0.0)
    >>> report["groups_evaluated"], report["penetrating_after"], bool(out.point["position"][12, 2] > 0.0)
    (1, 0, True)
    """
    if not isinstance(update_rest, bool | np.bool_):
        message = f"update_rest must be a bool, got {type(update_rest).__name__}"
        raise TypeError(message)
    out_cap = _validate_optional_nonnegative_float("max_outward_m", max_outward_m)
    in_cap = _validate_optional_nonnegative_float("max_inward_m", max_inward_m)
    min_clear = _validate_optional_nonnegative_float("min_clearance_m", min_clearance_m)

    defaults = {
        "thickness_m": thickness_m,
        "reach_m": reach_m,
        "blend_m": blend_m,
        "smooth_radius_m": smooth_radius_m,
        "bending_weight": bending_weight,
        "relief_strength": relief_strength,
        "preserve_silhouette": preserve_silhouette,
        "silhouette_radius_m": silhouette_radius_m,
        "inward_scale": inward_scale,
    }
    packed_groups = _resolve_relief_groups(obstacles, groups, more_obstacles, defaults)
    dense_w, missing_w = _resolve_cage_deform_weights(geometry, weights, region, ids)

    mesh = packing.from_geometry(geometry)
    mesh_weights = _mesh_weights_for_rows(geometry, mesh["point_ids"], dense_w)
    moved, report = native.envelope_relief(
        mesh,
        packed_groups,
        max_outward_m=out_cap,
        max_inward_m=in_cap,
        min_clearance_m=min_clear,
        weights=mesh_weights,
        update_rest=bool(update_rest),
    )
    if missing_w:
        report = {
            **report,
            "warnings": [*list(report.get("warnings", ())), f"{len(missing_w)} weighted point(s) no longer exist"],
        }
    return packing.to_geometry(moved, geometry.whole), report


_RBF_KERNELS = frozenset({"thin_plate", "biharmonic", "wendland"})


def _align_same_topology(
    source: Geometry,
    target: Geometry,
) -> tuple[NDArray[np.float32], NDArray[np.uint32], NDArray[np.intp] | None]:
    src_pos = np.asarray(source.point["position"], dtype=np.float32)
    counts = [(len(g.point["id"]), len(g.face.get("size", ()))) for g in (source, target)]
    message = (
        "source and target need the same points and faces, in other places only; source has {} points and {} faces, "
        "target {} and {}. Put transfer_morphs before the steps that add or cut edges, such as inset, ring_insert or "
        "subd_evaluate: they carry morphs along"
    ).format(*counts[0], *counts[1])
    if counts[0] != counts[1] or not counts[0][1]:
        raise ValueError(message)
    src_tris = np.asarray(packing.triangles(source), dtype=np.uint32)
    dst_tris = np.asarray(packing.triangles(target), dtype=np.uint32)
    if np.array_equal(src_tris, dst_tris):
        return src_pos, dst_tris, None

    dst_ids = target.point["id"]
    src_rows, found = selection.match_ids(source.point["id"], dst_ids)
    if bool(found.all()) and len(np.unique(src_rows)) == len(dst_ids) and src_tris.shape == dst_tris.shape:
        inv = np.empty(len(dst_ids), dtype=np.uint32)
        inv[src_rows] = np.arange(len(dst_ids), dtype=np.uint32)
        if np.array_equal(inv[src_tris], dst_tris):
            return np.asarray(src_pos[src_rows], dtype=np.float32), dst_tris, src_rows
    raise ValueError(message)


def _resolve_transfer_morph_names(source: Geometry, morphs: Sequence[str] | None) -> list[str]:
    available = sorted(col.removeprefix(packing.MORPH) for col in source.point if col.startswith(packing.MORPH))
    if morphs is None:
        return available
    if isinstance(morphs, str | bytes | bytearray) or not isinstance(morphs, Sequence):
        message = f"morphs must be a sequence of morph names, got {type(morphs).__name__}"
        raise TypeError(message)
    known = set(available)
    chosen: list[str] = []
    seen: set[str] = set()
    for idx, raw in enumerate(morphs):
        if not isinstance(raw, str):
            message = f"morphs[{idx}] must be a str, got {type(raw).__name__}"
            raise TypeError(message)
        name = raw.removeprefix(packing.MORPH)
        if name not in known:
            message = f"no morph {raw!r} on source; available: {available}"
            raise ValueError(message)
        if name not in seen:
            seen.add(name)
            chosen.append(name)
    return chosen


def _resolve_contact_pair_rows(
    target: Geometry,
    contact_pairs: Sequence[Sequence[int]] | NDArray[Any] | None,
) -> NDArray[np.uint64] | None:
    if contact_pairs is None:
        return None
    id_pairs = _parse_id_pairs(contact_pairs, name="contact_pairs")
    if len(id_pairs) == 0:
        return None
    rows, _ = selection.lookup_ids(
        target.point["id"],
        id_pairs.ravel(),
        name="contact_pairs",
        label="contact point",
        allow_empty=True,
    )
    row_pairs = rows.reshape(-1, _EDGE_PAIR_COLS).astype(np.uint64)
    for idx, (r_a, r_b) in enumerate(row_pairs.tolist()):
        if r_a == r_b:
            message = f"contact_pairs[{idx}] endpoints must be distinct"
            raise ValueError(message)
    return row_pairs


@register(id="transfer_morphs", point_sources=points_from("target"))
def transfer_morphs(  # noqa: PLR0913
    source: Geometry,
    target: Geometry,
    *,
    morphs: Sequence[str] | None = None,
    anchor_ids: str | Sequence[int] | NDArray[np.uint64] | None = None,
    contact_pairs: Sequence[Sequence[int]] | NDArray[Any] | None = None,
    regularization: float = 1e-6,
    zero_threshold: float = 1e-7,
) -> tuple[Geometry, dict[str, Any]]:
    """Refit the mouth shapes, blinks and other morphs of one character to another shape of the same mesh.

    A morph is how far each point goes, so after `surface.subd_fit` pulls a cage into another face its morphs are still
    those of the old one: too wide a mouth, a jaw that opens past the chin. Give the cage before the pull as `source`
    and the pulled one as `target`, before any step that changes its points:

        c = c.apply(surface.subd_fit, "face/cage", id="pull", cage="start/cage", settings=her_curves)
        c = c.apply(deform.transfer_morphs, "face/cage", source="start/cage", target=At("face/cage", "pull"))

    Each part of the surface turns and stretches as it did on `source`, on the proportions of `target`. Morphs are
    replaced by name. Look at each at full weight, and check it with `mesh.intersecting_faces`: a smaller head has less
    room behind the lips. Teeth and a tongue that `connect.follow` brings along keep their own morphs.
    See also: `shape.morph`, for a shape made for this face, `subd_fit`, to redraw one by curves.

    Computes frame-covariant per-triangle deformation gradients from each source morph and solves the
    target Poisson normal equations `A^T W A x = A^T W b`, assembling the target SPD operator once across
    all morphs. Preserves `target` rest positions, polygons, UVs, normals, skin weights and regions
    untouched while writing transferred `morph/*` point columns. Pin vertices via stable `anchor_ids`
    (omitting pins globally static vertices automatically per connected component) and preserve closing
    gaps across paired point IDs with `contact_pairs`.

    >>> import numpy as np
    >>> from kata.core.value import Geometry
    >>> src = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    >>> src = src.replace(point={"morph/lift": np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.2], [0, 0, 0]], np.float32)})
    >>> dst = src.replace(point={"position": src.point["position"] * 2.0, "morph/lift": None})
    >>> out, report = transfer_morphs(src, dst)
    >>> report["morph_count"], round(float(out.point["morph/lift"][2, 2]), 4)
    (1, 0.4)
    """
    require_geometry(source, "source")
    require_geometry(target, "target")
    reg_val = _validate_nonnegative_float("regularization", regularization)
    zero_val = _validate_nonnegative_float("zero_threshold", zero_threshold)
    src_pos, dst_tris, src_perm = _align_same_topology(source, target)
    morph_names = _resolve_transfer_morph_names(source, morphs)

    anchor_rows: NDArray[np.uint64] | None = None
    if anchor_ids is not None:
        rows, _ = selection.lookup_ids(
            target.point["id"],
            selection.point_ids(target, anchor_ids, label="anchor_ids"),
            name="anchor_ids",
            label="anchor point",
            allow_empty=True,
            require_unique=True,
        )
        anchor_rows = rows.astype(np.uint64)
    pair_rows = _resolve_contact_pair_rows(target, contact_pairs)

    src_deltas: list[NDArray[np.float32]] = []
    for name in morph_names:
        raw = np.asarray(source.point[packing.MORPH + name], dtype=np.float32)
        src_deltas.append(raw if src_perm is None else np.asarray(raw[src_perm], dtype=np.float32))

    dst_pos = np.asarray(target.point["position"], dtype=np.float32)
    transferred, report = native.transfer_morphs(
        src_pos,
        dst_pos,
        dst_tris,
        src_deltas,
        anchor_rows=anchor_rows,
        contact_pairs=pair_rows,
        regularization=reg_val,
        zero_threshold=zero_val,
    )
    report = {**report, "morphs": morph_names}
    if not transferred:
        return target, report
    updated = {packing.MORPH + name: deltas for name, deltas in zip(morph_names, transferred, strict=True)}
    return target.replace(point=updated), report


def _parse_landmark_array(raw: ArrayLike, label: str) -> NDArray[np.float64]:
    arr = _as_real_array(raw, label)
    if arr.ndim != _CURVE_NDIM or arr.shape[1] != _COORD_COLS:
        message = f"{label} must have shape (K, 3); got {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(arr).all()):
        message = f"{label} must be finite"
        raise ValueError(message)
    return arr


@register(id="rbf_warp", parallel=True)
def rbf_warp(  # noqa: PLR0913
    geometry: Geometry | Skeleton,
    source_points: ArrayLike,
    target_points: ArrayLike,
    *,
    kernel: Literal["thin_plate", "biharmonic", "wendland"] = "thin_plate",
    smoothing: float = 0.0,
    support_radius: float | None = None,
    carry_morphs: bool = True,
    update_rest: bool = True,
    respect_stiffness: bool = True,
) -> tuple[Geometry | Skeleton, dict[str, Any]]:
    """Warp a `Geometry` or `Skeleton` with a 3D sparse-landmark RBF + affine spatial warp.

    By default, `point["stiffness"]` damps point motion by `1 - stiffness`.
    A value of 1 pins the point. Set `respect_stiffness=False` to ignore the field.

    Solves the saddle-point RBF + affine system mapping `source_points` `(K, 3)` to `target_points` `(K, 3)`
    (`K >= 4` non-coplanar, distinct points). Supports `"thin_plate"` (`r^2 ln r`), `"biharmonic"` (`-r`),
    and compactly supported `"wendland"` (`(1 - r/R)_+^4 (4r/R + 1)` with optional `support_radius`).
    For `Geometry`, carries `morph/*` deltas via `F(p + delta) - F(p)` when `carry_morphs=True`, updates
    `point["rest"]` when `update_rest=True`, and transforms normals via `J^{-T}` and tangents via `J`.
    For `Skeleton`, warps joint world positions and recomputes local translations and inverse bind matrices.

    >>> from kata.core.value import Geometry
    >>> pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> dst = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> g = Geometry.polygons([[0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]], [0, 1, 2])
    >>> out, report = rbf_warp(g, pts, dst)
    >>> round(float(out.point["position"][0, 0]), 4), report["landmark_count"]
    (1.0, 4)
    """
    if kernel not in _RBF_KERNELS:
        message = f"unknown kernel {kernel!r}; expected 'thin_plate', 'biharmonic' or 'wendland'"
        raise ValueError(message)
    smooth_val = _validate_nonnegative_float("smoothing", smoothing)
    radius_val = None if support_radius is None else _validate_positive_float("support_radius", support_radius)
    if kernel != "wendland" and radius_val is not None:
        message = f"support_radius is only valid for kernel='wendland', not {kernel!r}"
        raise ValueError(message)
    if not isinstance(carry_morphs, bool | np.bool_):
        message = f"carry_morphs must be a bool, got {type(carry_morphs).__name__}"
        raise TypeError(message)
    if not isinstance(update_rest, bool | np.bool_):
        message = f"update_rest must be a bool, got {type(update_rest).__name__}"
        raise TypeError(message)

    src = _parse_landmark_array(source_points, "source_points")
    dst = _parse_landmark_array(target_points, "target_points")
    if src.shape != dst.shape:
        message = f"source_points {src.shape} and target_points {dst.shape} must have the same shape"
        raise ValueError(message)

    if isinstance(geometry, Geometry):
        moved, report = native.rbf_warp_mesh(
            packing.from_geometry(geometry),
            src,
            dst,
            kernel=kernel,
            smoothing=smooth_val,
            support_radius=radius_val,
            carry_morphs=bool(carry_morphs),
            update_rest=bool(update_rest),
            respect_stiffness=respect_stiffness,
        )
        return packing.to_geometry(moved, geometry.whole), report
    if isinstance(geometry, Skeleton):
        rig, report = native.rbf_warp_skeleton(
            packing.from_skeleton(geometry),
            src,
            dst,
            kernel=kernel,
            smoothing=smooth_val,
            support_radius=radius_val,
        )
        updated = dict(geometry.joint) | {"translation": rig["translations"], "inverse_bind": rig["inverse_binds"]}
        return Skeleton(geometry.names, updated), report
    message = f"geometry must be a Geometry or Skeleton, got {type(geometry).__name__}"
    raise TypeError(message)


def _seed_rows(geometry: Geometry, name: str, seed: Any) -> NDArray[np.intp]:
    label = f"seeds[{name!r}]"
    ids = geometry.point["id"]
    wanted = selection.point_ids(geometry, seed, label=label, allow_face_regions=True, landmark_support=True)
    rows, _ = selection.lookup_ids(ids, wanted, name=label, allow_empty=False, allow_scalar=True)
    # Every row sharing the stable ID belongs to the selection, even without position welding.
    return np.flatnonzero(np.isin(ids, ids[rows]))


def _check_handles(items: Mapping[str, Any]) -> None:
    if not isinstance(items, Mapping) or not items:
        message = "give a non-empty mapping of handle names to seeds"
        raise ValueError(message)
    for name in items:
        if not isinstance(name, str) or not name.strip():
            message = "handle names must be non-empty strings"
            raise ValueError(message)


def _solve_weights(
    geometry: Geometry, seeds: Mapping[str, Any], mode: str, geodesic_band_m: float | None, *, weld: bool
) -> tuple[NDArray[np.float32], list[str]]:
    if not isinstance(weld, bool | np.bool_):
        message = "weld must be a bool"
        raise TypeError(message)
    if mode not in ("harmonic", "voronoi"):
        message = f"unknown mode {mode!r}, expected 'harmonic' or 'voronoi'"
        raise ValueError(message)
    if mode == "voronoi":
        if geodesic_band_m is not None:
            message = "geodesic_band_m applies only to harmonic weights"
            raise ValueError(message)
        geodesic_band_m = math.inf
    elif geodesic_band_m is not None:
        geodesic_band_m = _validate_positive_float("geodesic_band_m", geodesic_band_m)
    if len(geometry.face.get("size", ())) == 0 or "point" not in geometry.corner:
        message = "geodesic weights need a polygon surface"
        raise ValueError(message)
    mesh = {
        "positions": geometry.point["position"],
        "point_ids": geometry.point["id"],
        "indices": packing.triangles(geometry),
        "polygon_sizes": geometry.face["size"],
    }
    groups = [(name, _seed_rows(geometry, name, seed).tolist()) for name, seed in seeds.items()]
    return native.geodesic_weights(mesh, groups, weld=weld, geodesic_band_m=geodesic_band_m)


@query(id="geodesic_weights")
def geodesic_weights(
    geometry: Geometry,
    seeds: Mapping[str, Any],
    *,
    mode: Literal["harmonic", "voronoi"] = "harmonic",
    geodesic_band_m: float | None = None,
    weld: bool = True,
) -> dict[str, Any]:
    """Compute surface weights for handles named by the caller, one column per handle.

    A seed is a face region or edge line (with or without `region/`), a landmark, or stable point IDs.
    To move a landmark exactly, all corners with positive barycentric weight are seeded.
    The float32 `weights` rows follow `ids` in point order and columns follow `handles`.
    Each seeded component sums to one per row. Unseeded components have zero rows and a warning.
    `weld=True` connects exactly coincident points for the solve, including split UV seams.

    Harmonic weights interpolate the seeds with a clamped cotangent Laplacian. A positive
    `geodesic_band_m` pins points within that surface distance to their closest seed.
    `mode="voronoi"` pins the whole surface to the nearest seeds without interpolation.
    If degeneracy prevents exact surface tracing, the band uses edge distances and reports a warning.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> geodesic_weights(g, {"a": [1], "b": [2]})["weights"].tolist()
    [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]]
    """
    _check_handles(seeds)
    weights, warnings = _solve_weights(geometry, seeds, mode, geodesic_band_m, weld=weld)
    return {"handles": list(seeds), "ids": geometry.point["id"], "weights": weights, "warnings": warnings}


def _pose_array(raw: Any, label: str) -> NDArray[np.float64]:
    if any(isinstance(v, bool | np.bool_) for v in np.asarray(raw, dtype=object).flat):
        message = f"{label} needs numeric coordinates, got a boolean"
        raise TypeError(message)
    values = _as_real_array(raw, label)
    if not np.isfinite(values).all():
        message = f"{label} must be finite"
        raise ValueError(message)
    return values


def _pose_matrix(raw: Any, label: str) -> dict[str, Any]:
    matrix = _pose_array(raw, label)
    r = matrix[:3, :3] if matrix.shape == (4, 4) else None
    if (
        r is None
        or not np.array_equal(matrix[3], [0, 0, 0, 1])
        or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=RIGID_ROTATION_TOL)
        or np.linalg.det(r) <= 0
    ):
        message = f"{label} must be a rigid 4x4 matrix without reflection, scale or shear"
        raise ValueError(message)
    return {"rotation": rotation_quaternion(r), "translation": matrix[:3, 3]}


def _pose_rotation(label: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    rotations = spec.keys() & {"turn", "rotation", "matrix"}
    if not rotations:
        return {}
    if len(rotations) > 1:
        message = f"{label} takes only one of turn, rotation or matrix"
        raise ValueError(message)
    key = next(iter(rotations))
    raw = spec[key]
    if key == "matrix" or (key == "turn" and not isinstance(raw, Mapping)):
        if "pivot" in spec or "translation" in spec:
            message = f"{label} cannot combine a 4x4 matrix with a separate pivot or translation"
            raise ValueError(message)
        return _pose_matrix(raw, label)
    if isinstance(raw, Mapping):
        return {"rotation": normalize_turn(f"{label}.{key}", raw)}
    rotation = _pose_array(raw, label)
    if rotation.shape not in ((3,), (4,)):
        message = f"{label}.rotation needs XYZ degrees or an XYZW quaternion"
        raise ValueError(message)
    return {"rotation": rotation}


def _pose_transform(name: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    label = f"handles[{name!r}]"
    out = _pose_rotation(label, spec)
    for key in ("translation", "pivot"):
        if key in spec:
            vector = _pose_array(spec[key], f"{label}.{key}")
            if vector.shape != (3,):
                message = f"{label}.{key} must have three coordinates"
                raise ValueError(message)
            out[key] = vector
    return out


def _other_seed(geometry: Geometry, name: str, seed: Any) -> Any:
    if isinstance(seed, str) and (other := mesh_mirror.swap_side_name(seed)) != seed:
        return other
    positions = geometry.point["position"]
    reflected = positions[_seed_rows(geometry, name, seed)].copy()
    reflected[:, 0] *= -1
    remap = native.position_remap(np.vstack([positions, reflected]))
    matches = remap[len(positions) :]
    if np.any(matches >= len(positions)):
        message = f"mirror found no exact reflected point for {name!r}, give the other side's seeds explicitly"
        raise ValueError(message)
    return geometry.point["id"][np.isin(remap[: len(positions)], matches)]


def _pose_handles(
    geometry: Geometry, handles: Mapping[str, Mapping[str, Any]], *, mirror: bool
) -> dict[str, dict[str, Any]]:
    _check_handles(handles)
    items: dict[str, dict[str, Any]] = {}
    for name, spec in handles.items():
        if not isinstance(spec, Mapping) or ("region" in spec) == ("ids" in spec):
            message = f"handles[{name!r}] needs exactly one of region or ids"
            raise ValueError(message)
        if unknown := spec.keys() - {"region", "ids", "turn", "matrix", "pivot", "translation", "rotation"}:
            message = f"handles[{name!r}] has unknown fields {sorted(unknown)}"
            raise ValueError(message)
        if "region" in spec and not isinstance(spec["region"], str):
            message = f"handles[{name!r}].region must be a name"
            raise TypeError(message)
        items[name] = {"seed": spec.get("region", spec.get("ids")), "transform": _pose_transform(name, spec)}
    if not mirror:
        return items

    def reflect(item: Mapping[str, Any], name: str) -> dict[str, Any]:
        other = mesh_mirror.swap_side_name(name)
        seed = items[other]["seed"] if other in items else _other_seed(geometry, name, item["seed"])
        return {"seed": seed, "transform": {**item["transform"], "reflected": True}}

    mesh_mirror.need_sides(items)
    return mesh_mirror.both_sides(items, "seed", reflect).items


@register(id="harmonic_pose", parallel=True)
def harmonic_pose(  # noqa: PLR0913
    geometry: Geometry,
    handles: Mapping[str, Mapping[str, Any]],
    *,
    mirror: bool = False,
    update_normals: bool = True,
    weld: bool = True,
    mode: Literal["harmonic", "voronoi"] = "harmonic",
    geodesic_band_m: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Re-pose an unrigged surface with harmonic handle weights and dual quaternion skinning.

    Give each handle a `region` (face region, line, or landmark) or stable point `ids`.
    Omit motion to anchor those points. A `turn` uses an axis and degrees or Euler degrees
    (`x`, `y`, `z` applied in that order). Rotate about `pivot` (default model origin), then
    add `translation` in metres. Alternatively use `rotation` (XYZ degrees or XYZW quaternion)
    or a rigid row-major 4x4 `matrix` applied to column vectors. A 4x4 matrix in `matrix` or
    `turn` supplies the full transform, so omit `pivot` and `translation`.

    `mirror=True` requires at least one handle name with a side, such as `tip.L`. It reflects
    the handle across X=0, swaps side names in regions and looks up IDs at exactly reflected positions.
    See `geodesic_weights` for the seed, welding and band rules. Unseeded components stay put.
    `update_normals` turns normals, tangents, morphs and hinges with the same local rotations as the points.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> moved, report = harmonic_pose(g, {"fixed": {"ids": [0]}, "tip": {"ids": [1], "turn": {"z": 90}}})
    >>> moved.point["position"][1].round(5).tolist()
    [0.0, 1.0, 0.0]
    """
    if not isinstance(mirror, bool | np.bool_) or not isinstance(update_normals, bool | np.bool_):
        message = "mirror and update_normals must be booleans"
        raise TypeError(message)
    items = _pose_handles(geometry, handles, mirror=mirror)
    seeds = {name: item["seed"] for name, item in items.items()}
    weights, warnings = _solve_weights(geometry, seeds, mode, geodesic_band_m, weld=weld)
    positions, rotations, max_move = native.dqs_deform(
        geometry.point["position"],
        [item["transform"] for item in items.values()],
        weights,
        update_normals=update_normals,
    )
    point: dict[str, Any] = {}
    corner: dict[str, Any] = {}
    if update_normals:
        point, corner = move.by_rotations(geometry, rotations.astype(np.float64))
    return geometry.replace(point={"position": positions} | point, corner=corner), {
        "handles": list(items),
        "max_move_m": max_move,
        "min_weight": float(weights.min()),
        "max_weight": float(weights.max()),
        "warnings": warnings,
    }
