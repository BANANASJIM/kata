"""Skin weights, posed samples and surface errors."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native


def _matrices(skeleton: Skeleton, rest: Skeleton | None) -> NDArray[Any]:
    world = native.world_matrices(packing.from_skeleton(skeleton))
    inverse = skeleton.joint["inverse_bind"]
    if rest is not None:
        order = [rest.names.index(name) for name in skeleton.names]
        inverse = np.linalg.inv(native.world_matrices(packing.from_skeleton(rest))[order])
    return np.asarray(world @ inverse)


@register(id="pose_skin", live=("skeleton",))
def pose_skin(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    morphs: Mapping[str, float] | None = None,
    part: str | None = None,
    rest: Skeleton | None = None,
    bake: bool = False,
) -> Geometry:
    """Apply morphs before skinning with an already posed skeleton. Bake also carries morph directions.

    The `part` filter matches the `slot` key in pose morphs from `rig_pose` and `expression_mix`.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> pose_skin(g, s).point["position"].shape
    (1, 3)
    """
    if pose is not None and morphs is not None:
        message = "Choose pose or morphs"
        raise ValueError(message)
    active = dict(morphs or {})
    if pose is not None:
        for bind in pose.value.get("morphs", ()):
            name = bind["morph"]
            if part is None or bind["slot"] == part:
                active[name] = active.get(name, 0.0) + bind["weight"]
    mesh = native.pose_skin(packing.from_geometry(geometry), _matrices(skeleton, rest), active, bake=bake)
    return packing.to_geometry(mesh, geometry.whole)


def _faces(g: Geometry, region: str | None) -> NDArray[Any]:
    faces = packing.triangle_faces(g)
    if region is None:
        return np.arange(len(faces))
    return np.flatnonzero(g.face["region/" + region][faces])


def _mesh(g: Geometry) -> dict[str, Any]:
    return packing.surface(g) | {"point_ids": g.point["id"]}


@query(id="closest_points")
def closest_points(geometry: Geometry, points: ArrayLike, *, region: str | None = None) -> dict[str, NDArray[Any]]:
    """Closest points and barycentric coordinates. Triangle rows index packing.triangles.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> closest_points(g, [[0,0,1]])["distance"].tolist()
    [1.0]
    """
    return native.closest_points(_mesh(geometry), points, _faces(geometry, region))


def _weighted(
    g: Geometry, columns: dict[str, Any], *, whole: Mapping[str, Any] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    point = {name: columns.pop(name) for name in ("skin_joint", "skin_weight")}
    return g.replace(point=point, whole=whole or {}), {"point_ids": g.point["id"].tolist(), **columns}


def _check_joint_palette(geometry: Geometry, skeleton: Skeleton, *, partial: bool) -> None:
    if (
        partial
        and "skin_joint" in geometry.point
        and "joints" in geometry.whole
        and tuple(geometry.whole["joints"]) != skeleton.names
    ):
        message = "Cannot preserve untouched skin rows from a different joint palette"
        raise ValueError(message)


@register(id="transfer_weights")
def transfer_weights(
    geometry: Geometry, source: Geometry, *, region: str | None = None, limit: int = 4
) -> tuple[Geometry, dict[str, Any]]:
    """Interpolate the source skin at the closest point of each target vertex, propagating or clearing whole["joints"].

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> source = g.replace(point={"skin_joint":[[0]]*3,"skin_weight":[[1.]]*3})
    >>> transfer_weights(g,source)[1]["dropped"] == [0.0, 0.0, 0.0]
    True
    """
    whole = {"joints": tuple(source.whole["joints"]) if "joints" in source.whole else None}
    return _weighted(
        geometry,
        native.transfer_weights(_mesh(source), geometry.point["position"], _faces(source, region), limit),
        whole=whole,
    )


@register(id="skin_paint")
def skin_paint(geometry: Geometry, skeleton: Skeleton | None = None, *, rows: Sequence[Mapping[str, Any]]) -> Geometry:
    """Replace rows by stable ID. Use joint names with a skeleton (setting whole["joints"]) or indices without one.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> skin_paint(g,rows=[{"point":0,"weights":{"1":2}}]).point["skin_weight"].tolist()
    [[1.0]]
    """
    ids = geometry.point["id"]
    width = max(
        [
            geometry.point["skin_joint"].shape[1] if "skin_joint" in geometry.point else 0,
            *(len(row["weights"]) for row in rows),
        ]
    )
    if width == 0:
        return geometry
    joints = np.zeros((len(ids), width), np.uint16)
    weights = np.zeros_like(joints, dtype=np.float32)
    for name, out in (("skin_joint", joints), ("skin_weight", weights)):
        if name in geometry.point:
            old = geometry.point[name]
            out[:, : old.shape[1]] = old
    seen = set()
    overwritten = np.zeros(len(ids), dtype=bool)
    for row in rows:
        key = row["point"]
        selected = ids == key
        values = row["weights"]
        if skeleton is not None:
            indices = np.array([skeleton.names.index(j) for j in values])
        else:
            indices = np.array([int(j) for j in values])
            if (indices < 0).any() or (indices > np.iinfo(joints.dtype).max).any():
                message = "Supply joint indices that fit uint16"
                raise ValueError(message)
        w = np.asarray(list(values.values()), np.float32)
        if key in seen or not selected.any() or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            message = f"Supply each existing point once with nonnegative weights and positive mass: {key}"
            raise ValueError(message)
        seen.add(key)
        overwritten |= selected
        order = np.lexsort((indices, -w))
        order = order[w[order] > 0]
        joints[selected] = weights[selected] = 0
        joints[selected, : len(order)] = indices[order]
        weights[selected, : len(order)] = w[order] / w[order].sum()
    whole: dict[str, Any] = {}
    if skeleton is not None:
        _check_joint_palette(geometry, skeleton, partial=bool(~overwritten.all()))
        whole["joints"] = skeleton.names
    return geometry.replace(point={"skin_joint": joints, "skin_weight": weights}, whole=whole)


@register(id="skin_compress")
def skin_compress(
    geometry: Geometry, *, limit: int = 4, rest: Skeleton | None = None, **poses: Skeleton
) -> tuple[Geometry, dict[str, Any]]:
    """Rank influences and measure the loss at each supplied pose.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> compressed, report = skin_compress(g, limit=1)  # doctest: +SKIP
    """
    rows = native.skin_compress(_mesh(geometry), limit)
    result, report = _weighted(geometry, rows)
    errors = []
    for name, skeleton in poses.items():
        before, after = (pose_skin(g, skeleton, rest=rest).point["position"] for g in (geometry, result))
        delta = np.linalg.norm(before - after, axis=1)
        errors.append(
            {
                "name": name,
                "errors_m": delta.tolist(),
                "p95_m": float(np.percentile(delta, 95)),
                "max_m": float(delta.max()),
                "worst_point_id": int(geometry.point["id"][delta.argmax()]),
            }
        )
    return result, report | {"pose_errors": errors}


@register(id="skin_sample")
def skin_sample(
    target: Data | Geometry,
    skeleton: Skeleton | None = None,
    *,
    rest: Skeleton | None = None,
    matrices: Mapping[str, ArrayLike] | None = None,
    importance: ArrayLike | None = None,
) -> Data:
    """Pair solver or posed point IDs and positions with named skin transforms.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> import numpy as np
    >>> skin_sample(g, matrices={"a":np.eye(4)}).arrays["id"].tolist()
    [0]
    """
    source = target.point if isinstance(target, Geometry) else target.arrays
    arrays = {key: source[key] for key in ("id", "position")}
    if skeleton is not None and matrices is None:
        names = list(skeleton.names)
        arrays["matrices"] = _matrices(skeleton, rest)
    elif matrices and skeleton is None and rest is None:
        names = list(matrices)
        arrays["matrices"] = np.asarray(list(matrices.values()), np.float32)
        if (
            arrays["matrices"].shape != (len(names), 4, 4)
            or not np.isfinite(arrays["matrices"]).all()
            or not np.allclose(arrays["matrices"][:, 3], [0, 0, 0, 1], rtol=0, atol=float(np.finfo(np.float32).eps))
        ):
            message = "Supply affine 4 by 4 matrices"
            raise ValueError(message)
    else:
        message = "Supply a posed skeleton with optional rest or explicit matrices"
        raise ValueError(message)
    if importance is not None:
        weights = np.asarray(importance, np.float32)
        if weights.shape != arrays["id"].shape or not np.isfinite(weights).all() or not np.all(weights > 0):
            message = "Supply positive importance per point"
            raise ValueError(message)
        arrays["importance"] = weights
    return Data({"names": names}, arrays)


def _order(g: Geometry, target: Geometry | Data) -> NDArray[Any]:
    ids = target.point["id"] if isinstance(target, Geometry) else target.arrays["id"]
    index = {int(key): i for i, key in enumerate(ids)}
    if len(index) != len(ids) or not np.isin(g.point["id"], ids).all():
        message = "Target needs one row per stable point ID"
        raise ValueError(message)
    return np.asarray([index[int(key)] for key in g.point["id"]], dtype=np.intp)


def _frame(
    g: Geometry, s: Skeleton, sample: Data, *, fit: bool
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any] | None]:
    order = _order(g, sample)
    arrays = sample.arrays
    joints = [sample.value["names"].index(name) for name in s.names]
    return (
        arrays["matrices"][joints],
        arrays["position"][order],
        arrays["importance"][order] if fit and "importance" in arrays else None,
    )


@register(id="skin_fit")
def skin_fit(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str],
    prior_m: float = 0.0,
    limit: int = 4,
    region: str | None = None,
    strain: Mapping[str, Any] | None = None,
    **samples: Data,
) -> tuple[Geometry, dict[str, Any]]:
    """Fit weights to named skin samples (setting whole["joints"]), optionally within a face region.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> from kata.algorithms.skin import skin_sample
    >>> fitted, report = skin_fit(g,s,joints=["a"],bind=skin_sample(g,s))  # doctest: +SKIP
    """
    if len(set(joints)) != len(joints):
        message = "Supply distinct candidate joints"
        raise ValueError(message)
    selection = None
    if region is not None:
        selection = np.unique(geometry.point["id"][packing.triangles(geometry)[_faces(geometry, region)]]).tolist()
    seed = strain.get("seed") if strain else None
    settings = {
        "candidates": [skeleton.names.index(j) for j in joints],
        "limit": limit,
        "prior_m": prior_m,
        "selection": selection,
        "strain": dict(strain) if strain else None,
        "seed": None if seed is None else [skeleton.names.index(j) for j in seed],
    }
    _check_joint_palette(geometry, skeleton, partial=region is not None)
    mesh, report = native.skin_fit(
        _mesh(geometry), [_frame(geometry, skeleton, v, fit=True) for v in samples.values()], settings
    )
    return (
        geometry.replace(
            point={"skin_joint": mesh["joints"], "skin_weight": mesh["weights"]},
            whole={"joints": skeleton.names},
        ),
        report,
    )


@register(id="skin_correctives")
def skin_correctives(
    geometry: Geometry, skeleton: Skeleton, *, mask: ArrayLike | None = None, **samples: Data
) -> tuple[Geometry, dict[str, Any]]:
    """Store each inverse-skinned residual as a morph named after its sample.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> from kata.algorithms.skin import skin_sample
    >>> corrected, report = skin_correctives(g,s,lift=skin_sample(g,s))  # doctest: +SKIP
    """
    if not samples or any(not name or packing.MORPH + name in geometry.point for name in samples):
        message = "Supply samples with new, nonempty morph names"
        raise ValueError(message)
    if mask is not None:
        coefficients = np.asarray(mask)
        if coefficients.shape != geometry.point["id"].shape or not np.all((coefficients >= 0) & (coefficients <= 1)):
            message = "Supply one mask weight in [0,1] per point"
            raise ValueError(message)
    point = {}
    for name, sample in samples.items():
        matrices, positions, _ = _frame(geometry, skeleton, sample, fit=False)
        point[packing.MORPH + name] = native.skin_correctives(_mesh(geometry), matrices, positions, mask)
    return geometry.replace(point=point), {"morphs": list(samples)}


def _positions(g: Geometry, value: Geometry | Data | ArrayLike) -> ArrayLike:
    if isinstance(value, (Geometry, Data)):
        arrays = value.point if isinstance(value, Geometry) else value.arrays
        return np.asarray(arrays["position"][_order(g, value)])
    return value


@query(id="skin_report")
def skin_report(
    geometry: Geometry,
    positions: Geometry | Data | ArrayLike,
    reference: Geometry | Data | ArrayLike,
    *,
    region: str | None = None,
) -> dict[str, Any]:
    """Measure point errors, stretch, surface gradients and bending against a reference.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> report = skin_report(g,g,g)  # doctest: +SKIP
    """
    return native.skin_report(
        _mesh(geometry), _positions(geometry, positions), _positions(geometry, reference), _faces(geometry, region)
    )
