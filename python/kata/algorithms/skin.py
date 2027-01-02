"""Skin weights: bind, copy, smooth, paint, fit to poses, correct and measure."""

import itertools
import operator
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal, NamedTuple, NotRequired, Required, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.arguments import (
    AT_LEAST_ZERO,
    Finite,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UnitInterval,
)
from kata.core.value import Data, Geometry, Skeleton
from kata.geometry import reach, transfer
from kata.kernels import native, pose_driver
from kata.kernels import skin as skin_kernel
from kata.kernels import spring as spring_kernel
from kata.kernels import strands as strand_kernel
from kata.kernels.cage import split_components
from kata.kernels.mesh import extract as mesh_extract
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import sides as mesh_sides

_INFLUENCES = 4
_PackedLimit = Annotated[int, Range(ge=1, le=_INFLUENCES)]
_FitIterations = Annotated[int, Range(ge=0, le=np.iinfo(np.int32).max)]
_NormalAngle = Annotated[float, Range(ge=0, le=180)]
_ON_EDGE = 1e-3
# An upper arm and the chest are three joints apart, and their skin is pinched in the armpit.
_BENDS_WITH = 3
_WORST_TRANSFERS = 16
_DROP_WARNING = 0.10
_FEW = 8
_WHOLE_EPS = 1e-3
_AHEAD = 1e3
_NO_WAY = 1e-3
# How far a line may lie from its joint, in widths of the line.
_FAR_WIDTHS = 0.5
# A bone with this share of a point holds it.
_HELD = 0.3
# The most of a tip that its root joint may have where the strand shall move.
_TIP_HELD = 0.2
# How far cards may sink into the skin without a word.
_INSIDE_M = 0.004
_TRIAL_TURNS = {
    "turn to the left": ([0, 1, 0], 45),
    "turn to the right": ([0, 1, 0], -45),
    "down": ([1, 0, 0], 30),
    "up": ([1, 0, 0], -25),
    "over to the left": ([0, 0, 1], -25),
    "over to the right": ([0, 0, 1], 25),
    # A turn of 45 degrees and then 20 up, as one.
    "up to the left": ([-0.387, 0.908, 0.16], 49),
    "up to the right": ([-0.387, -0.908, -0.16], 49),
}


def _matrices(skeleton: Skeleton, rest: Skeleton | None) -> NDArray[Any]:
    rest_rig = None if rest is None else packing.from_skeleton(rest)
    return skin_kernel.skin_matrices(packing.from_skeleton(skeleton), rest_rig)


def _faces(g: Geometry, region: str | None) -> NDArray[Any]:
    return np.arange(len(packing.triangles(g))) if region is None else selection.region_triangles(g, region)


def _mesh(g: Geometry) -> dict[str, Any]:
    return packing.surface(g) | {"point_ids": g.point["id"]}


def _weighted(g: Geometry, columns: dict[str, Any], *, whole: Mapping[str, Any] | None = None) -> Geometry:
    point = {name: columns.pop(name) for name in ("skin_joint", "skin_weight")}
    return g.replace(point=point, whole=whole or {})


def _transfer_result(
    geometry: Geometry, columns: dict[str, Any], whole: Mapping[str, Any]
) -> tuple[Geometry, dict[str, Any]]:
    result = _weighted(geometry, columns, whole=whole)
    distances = columns.pop("distances")
    worst = np.argsort(-distances, kind="stable")[:_WORST_TRANSFERS]
    return result, {
        **columns,
        "p95_distance_m": float(np.percentile(distances, 95)) if distances.size else 0.0,
        "max_distance_m": float(distances.max(initial=0.0)),
        "worst_point_ids": geometry.point["id"][worst].tolist(),
    }


def _with_skin(geometry: Geometry, skeleton: Skeleton, joints: Any, weights: Any) -> Geometry:
    return geometry.replace(point={"skin_joint": joints, "skin_weight": weights}, whole={"joints": skeleton.names})


def _check_joint_palette(geometry: Geometry, skeleton: Skeleton, *, partial: bool) -> None:
    joints = geometry.whole.get("joints")
    if partial and "skin_joint" in geometry.point and joints is not None and tuple(joints) != skeleton.names:
        message = (
            "Cannot preserve untouched skin rows from a different joint palette; "
            "call skin.extend_joints(geometry, skeleton) or rig.retarget(...) first"
        )
        raise ValueError(message)


def _order(g: Geometry, target: Geometry | Data) -> NDArray[Any]:
    ids = target.point["id"] if isinstance(target, Geometry) else target.arrays["id"]
    return skin_kernel.order_by_id(g.point["id"], ids, packing.rows_by_id(ids))


def _frame(
    g: Geometry, s: Skeleton, sample: Data, *, fit: bool, inherit: set[int] | None = None
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any] | None]:
    order, arrays = _order(g, sample), sample.arrays
    matrices = skin_kernel.aligned_matrices(
        s.names, s.joint["parent"], sample.value["names"], arrays["matrices"], inherit=inherit or ()
    )
    imp = arrays["importance"][order] if fit and "importance" in arrays else None
    return matrices, arrays["position"][order], imp


def _prepare_pose_skin(geometry: Geometry, skeleton: Skeleton) -> tuple[Geometry, Mapping[str, Any]]:
    has_joint = "skin_joint" in geometry.point
    has_weight = "skin_weight" in geometry.point
    if not has_joint and not has_weight:
        return geometry, geometry.whole
    if has_joint != has_weight:
        message = "geometry must carry both skin_joint and skin_weight, or neither"
        raise ValueError(message)
    raw_joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    raw_weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    joints, weights = skin_kernel.skin_rows(geometry.point["id"], raw_joints, raw_weights)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        skin_kernel.validate_unique_palette(local_names)
        remapped = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
        out_joints = remapped[:, 0] if raw_joints.ndim == 1 else remapped
        working = (
            geometry if np.array_equal(out_joints, raw_joints) else geometry.replace(point={"skin_joint": out_joints})
        )
        out_whole = (
            geometry.whole if local_names == skeleton.names else (dict(geometry.whole) | {"joints": skeleton.names})
        )
        return working, out_whole
    cleaned = skin_kernel.clean_unpaletted_joints(joints, weights, len(skeleton.names))
    if cleaned is None:
        return geometry, geometry.whole
    out_cleaned = cleaned[:, 0] if raw_joints.ndim == 1 else cleaned
    return geometry.replace(point={"skin_joint": out_cleaned}), geometry.whole


@register(id="pose_skin", live=("skeleton",), parallel=True)
def pose_skin(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    morphs: Mapping[str, Finite] | None = None,
    part: str | None = None,
    rest: Skeleton | None = None,
    bake: bool = False,
) -> Geometry:
    """Deform a skinned mesh with a posed skeleton, its morphs applied first.

    Apply morphs before skinning with an already posed skeleton. Bake also carries morph directions.
    Authored normals and tangents turn with the morphed surface.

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
    pose_morphs = None if pose is None else pose.value.get("morphs", ())
    active = skin_kernel.collect_active_morphs(morphs, pose_morphs, part)
    return _pose_skin(geometry, skeleton, rest=rest, active=active, bake=bake)


def _pose_skin(
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    rest: Skeleton | None = None,
    active: Mapping[str, float] | None = None,
    bake: bool = False,
) -> Geometry:
    working, out_whole = _prepare_pose_skin(geometry, skeleton)
    # A cage has hundreds of named lines, and nothing in them moves. Handed to Rust they take over a gigabyte.
    plain = working.replace(edge=dict.fromkeys(working.edge))
    mesh = native.pose_skin(packing.from_geometry(plain), _matrices(skeleton, rest), active or {}, bake=bake)
    return packing.to_geometry(mesh, out_whole).replace(edge=working.edge)


class _Attachment(NamedTuple):
    name: str
    ids: NDArray[Any]
    samples: NDArray[Any]
    edges: NDArray[Any] | None


def _line_coverage(samples: NDArray[Any], edges: NDArray[Any], distances: NDArray[Any], tolerance: float) -> float:
    """Fraction of the line within tolerance, interpolating distance on each half of an edge."""
    lengths = np.linalg.norm(samples[edges[:, 0]] - samples[edges[:, 1]], axis=1)
    if not lengths.sum():
        message = "cannot measure coverage of a zero-length line"
        raise ValueError(message)
    ends = distances[edges]
    middle = distances[-len(edges) :, None]
    low, high = np.minimum(ends, middle), np.maximum(ends, middle)
    share = np.divide(tolerance - low, high - low, out=(high <= tolerance).astype(float), where=high > low)
    return float(np.average(share.clip(0, 1).mean(axis=1), weights=lengths))


@query(id="attachment_gaps")
def attachment_gaps(
    geometries: Mapping[str, Geometry],
    attachments: Mapping[str, tuple[str, str | Sequence[int] | selection.Selector, str | tuple[str, str]]],
    *,
    tolerance_m: NonNegative,
) -> dict[str, Any]:
    """Find floating straps, rings and trim by checking the gaps at their attachment points or edges.

    Give each attachment a name and a triple (part, points, support). Select stable point IDs, a landmark,
    a named line or a face region on the part. The support is a mesh name or (mesh name, face region).
    On the same mesh, give (mesh name, face region) so the part cannot match itself. Points
    welded to that support region still count as contact. Free ends outside the selection are ignored.

    Each record gives unsigned vertex-to-surface distances in metres. For a ring that needs contact
    anywhere, check `min_m`. For a whole edge, `off_ids` lists points beyond the tolerance and `max_m`
    gives the largest gap. `point_ids`, `distance_m` and support `face_ids` correspond row by row.
    For named lines only, the extrema also include edge midpoints. `coverage` estimates the share
    of the length within tolerance by linear interpolation between those samples and the vertices.
    `worst_point_m` is the furthest sample. Use `mesh.intersecting_pairs` separately for crossings.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0], [1,0,0], [0,1,0]], [0,1,2])
    >>> tab = g.replace(point={"position": g.point["position"] + [0,0,0.004]})
    >>> links = {"pin": ("tab", [0], "belt")}
    >>> attachment_gaps({"tab": tab, "belt": g}, links, tolerance_m=0.001)["pin"]["off_ids"]
    [0]
    """
    groups: defaultdict[tuple[str, str | None], list[_Attachment]] = defaultdict(list)
    for name, (part, points, support) in attachments.items():
        g = geometries[part]
        target, region = (support, None) if isinstance(support, str) else support
        if region is None and geometries[target] is g:
            message = f"{name}: for a support on the same mesh, give ({target!r}, region)"
            raise ValueError(message)
        ids = selection.point_ids(g, points, label=name, allow_face_regions=True)
        rows, _ = selection.lookup_ids(g.point["id"], ids, name=name, allow_empty=False)
        selected = g.point["id"][rows]
        samples = g.point["position"][rows]
        edges = None
        if isinstance(points, str) and selection.region_name(points) in selection.region_names(g.edge):
            edges = packing.id_rows(selected, np.asarray(selection.edge_ids(g, points), dtype=np.uint64))
            samples = np.vstack([samples, samples[edges].mean(axis=1)])
        groups[target, region].append(_Attachment(name, selected, samples, edges))

    result = {}
    for (target, region), links in groups.items():
        hit = _closest_points(geometries[target], np.vstack([link.samples for link in links]), region=region)
        start = 0
        for name, selected, samples, edges in links:
            distances = hit["distance"][start : start + len(samples)]
            vertices = distances[: len(selected)]
            result[name] = {
                "min_m": float(distances.min()),
                "max_m": float(distances.max()),
                "worst_point_m": samples[distances.argmax()].tolist(),
                "point_ids": selected,
                "distance_m": vertices,
                "face_ids": hit["face"][start : start + len(selected)],
                "off_ids": selected[vertices > tolerance_m].tolist(),
            }
            if edges is not None:
                result[name]["coverage"] = _line_coverage(samples, edges, distances, tolerance_m)
            start += len(samples)
    return result


@query(id="closest_points")
def closest_points(  # noqa: PLR0913
    geometry: Geometry,
    points: ArrayLike,
    *,
    region: str | None = None,
    normals: ArrayLike | None = None,
    max_angle_deg: _NormalAngle | None = None,
    max_distance_m: NonNegative | None = None,
) -> dict[str, NDArray[Any]]:
    """Measure the distance or gap between two meshes, as of hat and head, or how far points stand off a surface.

    Find the nearest surface points and stable face IDs, optionally filtering by normal and distance.

    Each row gives the closest XYZ `point`, `distance`, `signed_distance`, stable polygon `face` ID (uint64),
    and the original fan `triangle` row (uint32) with its `barycentric` weights, even within a `region`.
    `signed_distance` takes its sign from the nearest surface before normal filtering. It is positive outside
    and negative inside a closed surface. On an open surface the sign follows winding, with NaN at the open
    rim or where coincident faces point both ways.

    Give `points` and optional `normals` as (N, 3) arrays. For an empty batch use shape (0, 3), e.g.
    `np.empty((0, 3))`. Exact contact at the stored float32 coordinates has zero distance, even when
    reconstructing the projected foot would introduce roundoff.

    Supply one finite nonzero XYZ `normals` vector per query to search for a face whose winding normal lies
    within `max_angle_deg` (0 to 180 degrees, default 90 with normals). `max_distance_m` limits the search
    with or without normals. Both limits are inclusive. The boolean `matched` mask is all true without filters.
    Check it before indexing. Misses have NaN floating values and the maximum unsigned value in each index column.

    To see how far a model is from a reference, and whether it is in or out, colour the model by it: red out, blue in,
    white where they meet, gray where the reference ends.

        reference = round_facets(mesh.combine(face=face, neck=neck)[0])[0]
        off = closest_points(reference, head.point["position"])["signed_distance"]
        look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-0.002, 0.002]}
        kata.render({"head": head.replace(point={"off": off})}, camera, look=look)

    Check outward winding with `{"cull": "back"}`. For a thin double wall, pass normals to find the side
    you mean even when the other wall is nearer.

    See also: `attachment_gaps`, `surface.round_facets`, `mesh.ray_hits`, `Picture.points_at`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> found = closest_points(g, [[0.2, 0.2, 1], [0.2, 0.2, -1], [2, 0, 0]])
    >>> found["distance"].tolist(), found["signed_distance"].tolist()
    ([1.0, 1.0, 1.0], [1.0, -1.0, nan])
    >>> hits = closest_points(g, [[0.2, 0.2, 0.001]], normals=[[0, 0, 1]], max_angle_deg=60, max_distance_m=0.002)
    >>> hits["face"][hits["matched"]].tolist()
    [0]
    """
    return _closest_points(
        geometry, points, region=region, normals=normals, max_angle_deg=max_angle_deg, max_distance_m=max_distance_m
    )


def _closest_points(  # noqa: PLR0913
    geometry: Geometry,
    points: ArrayLike,
    *,
    region: str | None = None,
    normals: ArrayLike | None = None,
    max_angle_deg: float | None = None,
    max_distance_m: float | None = None,
) -> dict[str, NDArray[Any]]:
    mesh = _mesh(geometry) | {"polygon_sizes": geometry.face["size"], "face_ids": geometry.face["id"]}
    return native.closest_points(
        mesh,
        points,
        _faces(geometry, region),
        normals=normals,
        max_angle_deg=max_angle_deg,
        max_distance_m=max_distance_m,
    )


def _followed(skeleton: Skeleton, drivers: Data | Mapping[str, Any] | None) -> NDArray[np.intp]:
    """For each joint the one that stands for it: itself, or what a driven joint follows most."""
    out = np.arange(len(skeleton.names))
    if drivers is None:
        return out
    plain = drivers.to_plain() if isinstance(drivers, Data) else dict(drivers)
    rules = pose_driver.joint_rules(plain)
    for joint, row in native.carriers(packing.from_skeleton(skeleton), rules).items():
        out[joint] = max(row, key=operator.itemgetter(1))[0]
    return out


class _Depth(NamedTuple):
    """How far a point lies inside, where it is, the joints of it and of what it lies in, and all points inside."""

    metres: float
    at: list[float]
    joints: tuple[int, int]
    within: NDArray[np.bool_]


def _bones_of(skeleton: Skeleton, geometry: Geometry) -> NDArray[np.intp]:
    """The joint that each point goes with most."""
    working, _ = _prepare_pose_skin(geometry, skeleton)
    joints, weights = skin_kernel.skin_rows(
        working.point["id"], working.point["skin_joint"], working.point["skin_weight"]
    )
    return np.asarray(joints[np.arange(len(joints)), weights.argmax(axis=1)], dtype=np.intp)


class _Skin(NamedTuple):
    """A posed skin, and the joint that stands for each point."""

    surface: dict[str, Any]
    skeleton: Skeleton
    bone: NDArray[np.intp]
    net: mesh_sides.Net

    def deepest(self, inner: NDArray[np.bool_], crossing: NDArray[Any]) -> _Depth | None:
        """How far the points of one side go into the other side, in the patch that begins where the skins cross."""
        places, triangles = self.surface["positions"], self.surface["indices"]
        others = ~inner[triangles].any(axis=1)
        if not others.any():
            return None
        room = places[triangles[others]].reshape(-1, 3)
        points = np.flatnonzero(inner & ((places >= room.min(axis=0)) & (places <= room.max(axis=0))).all(axis=1))
        if not len(points):
            return None
        hit = native.closest_points(self.surface, places[points], np.flatnonzero(others))
        cut = np.zeros(len(places), dtype=bool)
        cut[np.intersect1d(triangles[others], triangles[~others])] = True
        sure = (hit["barycentric"] * ~cut[triangles[hit["triangle"]]]).sum(axis=1) >= _ON_EDGE
        depth = np.zeros(len(places))
        depth[points] = np.where(sure, -hit["signed_distance"], 0)
        within = mesh_sides.grown_within(self.net, depth > 0, crossing)
        depth[~within] = 0
        point = int(depth.argmax())
        if not depth[point] > 0:
            return None
        into = triangles[hit["triangle"][np.searchsorted(points, point)]]
        joints = int(self.bone[point]), int(self.bone[into[0]])
        return _Depth(float(depth[point]), places[point].tolist(), joints, within)

    def crossing(self, crossing: NDArray[Any], fold_m: float) -> tuple[dict[str, Any], NDArray[np.bool_]]:
        """What to tell of a place where the skins cross, and the points that lie inside there."""
        first, second = mesh_sides.two_sides(crossing, self.bone)
        side, apart = mesh_sides.nearer(self.net, first, second)
        found = [self.deepest(side == each, np.unique(crossing)) for each in (0, 1)]
        nothing = np.zeros(len(side), dtype=bool)
        at = self.surface["positions"][first].mean(axis=0).tolist()
        graze = _Depth(0.0, at, (int(self.bone[first[0]]), int(self.bone[second[0]])), nothing)
        best = max((depth for depth in found if depth), default=graze, key=lambda depth: depth.metres)
        a, b = best.joints
        holds = (
            a == b or a in _ancestors(self.skeleton, b)[:_BENDS_WITH] or b in _ancestors(self.skeleton, a)[:_BENDS_WITH]
        )
        entry = {
            "joints": (self.skeleton.names[a], self.skeleton.names[b]),
            "deepest_m": best.metres,
            "at": best.at,
            "fold": apart <= fold_m and holds,
            "faces": 0,
            "others": [],
        }
        return entry, best.within


@query(id="limb_crossings")
def limb_crossings(
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    drivers: Data | Mapping[str, Any] | None = None,
    fold_m: NonNegative = 0.05,
) -> list[dict[str, Any]]:
    """Check whether a posed body cuts into itself: where a hand or arm clips the body or penetrates a torso or limb.

        posed = kata.posed(c, turns=turns)
        for found in skin.limb_crossings(posed["body/skin"], c["skeleton"], drivers=c["drivers"]):
            print(found["joints"], found["deepest_m"], found["at"], found["fold"])

    `geometry` is the skin in the pose. There is one entry for each place where it passes through itself. `joints` are
    the one that goes in and the one it goes into, where it is deepest, `deepest_m` how far in, and `at` where. `others`
    take part as well, and `faces` counts the pairs of crossing triangles.

    `fold` tells that the skin is only pinched where it bends, as inside an elbow, behind a knee or in an armpit: one of
    the joints holds the other, and the skin leads from one side to the other within `fold_m`. Finished characters have
    that as well, and only what you see counts. Folds come last. Fingers that go into each other are no fold.

    With `drivers`, twist and helper joints count as the joints that they follow.
    """
    surface = packing.surface(geometry)
    triangles = surface["indices"]
    rows = native.intersecting_faces(surface["positions"], triangles)["crossing"]
    if not len(rows):
        return []
    bone = _followed(skeleton, drivers)[_bones_of(skeleton, geometry)]
    skin = _Skin(surface, skeleton, bone, mesh_sides.net(surface["positions"], triangles))
    found: list[dict[str, Any]] = []
    regions: list[NDArray[np.bool_]] = []
    for pairs in sorted(mesh_sides.patches(triangles, rows), key=len, reverse=True):
        crossing = triangles[pairs]
        names = {int(joint) for joint in np.unique(bone[crossing[..., 0]])}
        if len(names) < 2:  # noqa: PLR2004
            continue
        # A hand that is deep in the belly crosses its skin in several rings, and that is one place.
        known = next((at for at, region in enumerate(regions) if region[crossing].any()), None)
        if known is None:
            entry, region = skin.crossing(crossing, fold_m)
            found.append(entry)
            regions.append(region)
        entry = found[-1] if known is None else found[known]
        entry["faces"] += len(pairs)
        entry["others"] = sorted({*entry["others"], *(skeleton.names[joint] for joint in names)} - {*entry["joints"]})
    return sorted(found, key=lambda each: (each["fold"], -each["deepest_m"]))


@register(id="transfer_weights", point_sources=points_from("geometry"))
def transfer_weights(  # noqa: PLR0913
    geometry: Geometry,
    source: Geometry,
    *,
    region: str | None = None,
    limit: _PackedLimit = _INFLUENCES,
    method: Literal["robust", "closest"] = "robust",
    max_distance_ratio: NonNegative = 0.05,
    max_normal_angle_deg: _NormalAngle = 30.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Copy skin weights from one mesh to another, as from the body to its clothes.

    Interpolate source skin weights onto `geometry`, propagating or clearing `whole["joints"]`.

    With `method="robust"` (default), applies distance (`max_distance_ratio` of target bbox diagonal) and
    normal-angle (`max_normal_angle_deg`) confidence gating, solves harmonic (`L w = 0`) cotangent-Laplacian
    inpainting from confident vertices, and prunes/normalizes every row to unit sum. Compose with
    `skin.smooth_weights` if additional smoothing is desired. Pass `method="closest"` for direct closest-surface
    barycentric interpolation.
    The report counts confident, inpainted and fallback vertices (all direct matches count as confident).
    `p95_distance_m`, `max_distance_m` and `worst_point_ids` describe the original closest-surface distances,
    largest first. `max_dropped_weight` gives the largest loss from pruning.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> source = g.replace(point={"skin_joint":[[0]]*3,"skin_weight":[[1.]]*3})
    >>> transfer_weights(g,source)[1]["confident_vertices"]
    3
    """
    whole = {"joints": tuple(source.whole["joints"]) if "joints" in source.whole else None}
    if method == "closest":
        transferred = native.transfer_weights(_mesh(source), geometry.point["position"], _faces(source, region), limit)
        return _transfer_result(geometry, transferred, whole)
    transferred = native.transfer_weights_robust(
        _mesh(source),
        np.asarray(geometry.point["position"], dtype=np.float32),
        np.asarray(packing.triangles(geometry), dtype=np.uint32),
        _faces(source, region),
        limit,
        max_distance_ratio=max_distance_ratio,
        max_normal_angle_deg=max_normal_angle_deg,
    )
    return _transfer_result(geometry, transferred, whole)


def _isolated_groups(
    table: Mapping[str, Mapping[str, Any]],
    moved: NDArray[np.int32],
    groups: list[int],
    isolate_by: str,
    masks: Mapping[Any, NDArray[np.bool_]],
) -> tuple[NDArray[np.int32], list[list[int]]]:
    key = f"{isolate_by}s"
    if any(key not in row for row in table.values()):
        message = f"isolate_by={isolate_by!r} needs a rig.cluster_chains table with {key}"
        raise ValueError(message)
    isolated = np.full_like(moved, -1)
    of_chain: list[list[int]] = [[] for _ in groups]
    number = 0
    for label, mask in sorted(masks.items(), key=lambda pair: -int(pair[1].sum())):
        for group in np.unique(moved[mask & (moved >= 0)]):
            owners = [i for i, row in enumerate(table.values()) if groups[i] == group and label in row[key]]
            if owners:
                isolated[mask & (moved == group)] = number
                for i in owners:
                    of_chain[i].append(number)
                number += 1
    if not number:
        message = f"isolate_by={isolate_by!r} found no matching {key} on the geometry and chains"
        raise ValueError(message)
    return isolated, of_chain


def _held_by(geometry: Geometry, skeleton: Skeleton, joint: str) -> Geometry:
    shape = (len(geometry.point["id"]), 1)
    row = skin_kernel.joint_index(skeleton.names, joint)
    return _with_skin(geometry, skeleton, np.full(shape, row, np.uint16), np.ones(shape, np.float32))


def _chain_groups(
    geometry: Geometry, table: Mapping[str, Mapping[str, Any]], isolate_by: Literal["region", "structure"] | None
) -> tuple[NDArray[np.int32], list[list[int]], list[str]]:
    """Which strands' chains move each point, the same number for each chain, and the strands that none does."""
    faces = "point" in geometry.corner and len(geometry.face.get("size", ())) > 0
    elements = geometry.face if faces else geometry.edge
    here = [name for name in selection.authored_regions(geometry, elements) if name not in strand_kernel.SIDES]
    points = len(geometry.point["position"])

    def on(strands: Sequence[str]) -> NDArray[np.bool_]:
        mask = np.zeros(points, dtype=bool)
        for name in strands:
            if faces:
                mask |= selection.region_point_mask(geometry, name)
            else:
                mask[geometry.edge["point"][np.asarray(geometry.edge[selection.REGION_PREFIX + name], bool)]] = True
        return mask

    entries: list[Any] = []
    for row in table.values():
        if (strands := row.get("strands")) not in entries:
            entries.append(strands)
    moved = np.full(points, -1, dtype=np.int32)
    for group, strands in enumerate(entries):
        moved[on(selection.names_like(strands or (), here)[0])] = group
    if None in entries:
        moved[moved < 0] = entries.index(None)
    elif not (moved >= 0).any():
        fix = (
            "bind the cards that carry those names"
            if here
            else ("leave `strands` out in rig.cluster_chains to move all of a mesh that names none, such as a skirt")
        )
        message = f"the chains move {entries}, and this geometry has the strands {here}; {fix}"
        raise ValueError(message)
    groups = [entries.index(row.get("strands")) for row in table.values()]
    of_chain = [[group] for group in groups]
    if isolate_by is not None:
        masks: Mapping[Any, NDArray[np.bool_]] = (
            strand_kernel.structure_masks(geometry.point, geometry.corner, geometry.face, geometry.edge)
            if isolate_by == "structure"
            else {name: on([name]) for name in here}
        )
        moved, of_chain = _isolated_groups(table, moved, groups, isolate_by, masks)
    return moved, of_chain, [name for name in here if not (moved[on([name])] >= 0).any()]


def _strand_lines(geometry: Geometry) -> strand_kernel.Lines | None:
    """The rings of cards, which know how far along their strand each point lies."""
    if "curve_u" not in geometry.point or not len(geometry.face.get("size", ())):
        return None
    names = [name for name in selection.authored_regions(geometry, geometry.face) if name not in strand_kernel.SIDES]
    return strand_kernel.lines(
        geometry.point["position"],
        geometry.point["curve_u"],
        geometry.corner["point"],
        geometry.face["size"],
        strand=geometry.face.get("curve_index", np.zeros(len(geometry.face["size"]), dtype=np.int32)),
        regions={name: geometry.face[selection.REGION_PREFIX + name] for name in names},
        inner=geometry.face.get(f"{selection.REGION_PREFIX}inner"),
    )


def _held_tips(made: strand_kernel.Lines, bound: Geometry, root: int) -> list[str]:
    """Strands that a chain moves, and whose tips stay with its root joint all the same."""
    ends = np.setdiff1d(made.edge[:, 1], made.edge[:, 0])
    first = made.member[np.unique(made.ring, return_index=True)[1][ends]]
    joints, weights = bound.point["skin_joint"][first], bound.point["skin_weight"][first]
    share = np.where(joints == root, weights, 0).sum(axis=1)
    held = np.zeros(len(made.position), dtype=bool)
    held[ends[(share > _TIP_HELD) & (share < 1)]] = True
    return sorted(name for name, mask in made.region.items() if held[made.edge[mask, 1]].any())


def _stiff_strands(
    made: strand_kernel.Lines, bound: Geometry, skeleton: Skeleton, table: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Strands with fewer rings than their chain has bones: they can only bend at a ring."""
    at = dict(zip(skeleton.names, native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3], strict=True))
    bone = np.full(len(skeleton.names), np.inf)
    for row in table.values():
        for joint, after in itertools.pairwise(row["joints"][:-1]):
            bone[skeleton.names.index(joint)] = np.linalg.norm(at[after] - at[joint])
    first = made.member[np.unique(made.ring, return_index=True)[1]]
    held = np.where(bound.point["skin_weight"][first] > _HELD, bone[bound.point["skin_joint"][first]], np.inf).min(
        axis=1
    )
    step = np.linalg.norm(np.diff(made.position[made.edge], axis=1)[:, 0], axis=1)
    coarse = step > held[made.edge].min(axis=1)
    return sorted(name for name, mask in made.region.items() if (coarse & mask).any())


type SeamSelection = bool | str | ArrayLike | Mapping[str, Any]


@register(id="bind_chains")
def bind_chains(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    chains: Data | Mapping[str, Any] | Sequence[Sequence[str]],
    root_joint: str | None = None,
    isolate_by: Literal["structure", "region"] | None = None,
    metric: Literal["euclidean", "geodesic"] = "euclidean",
    weld_seams: SeamSelection | None = None,
    falloff_m: Positive = 0.04,
    root_blend_m: NonNegative = 0.03,
    smooth_iters: NonNegativeInt = 2,
    max_influences: PositiveInt = _INFLUENCES,
    ids: str | Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Skin hair, ribbons or a skirt by distance to chains of bones, weighting each strand to its own chain only.

    Bind strands to chains of joints, optionally isolating weights by region or structure.

    `chains` is the table that `rig.cluster_chains` makes. Every strand goes with the chains of its entry and with no
    other, so locks that lie side by side do not pull at each other. Strands the table does not name stay with
    `root_joint`, which is the parent of the chains unless given, and `report["still"]` lists them. With an empty
    table, as for short hair, all do. Bind each part of the hair with the same table.

    Within an entry, `isolate_by="region"` restricts binding and smoothing to the named members of each chain.
    `"structure"` uses matching `curve_structure` IDs instead. Points without a match stay with the parent. The report
    warns when truncation drops more than 10% of a point's weight.

    It goes by the distance to a bone. Fingers, toes, elbows and knees take weight from what lies close by and bulge:
    bind those with `bind_lines`, at the lines where they bend.

    Lists of joints instead of the table, `[["c0", "c1", "c_end"]]` or `{"tail": [...]}`, move every point by whatever
    chain is near.

    Cards of `hair.hair_cards` are weighed ring by ring from the middle of each, so they bend and do not shear or turn
    over. Other meshes are weighed point by point. Use `metric="geodesic"` on pleated skirts, capes, and slit garments
    to measure distance along surface connectivity so weights never bleed across narrow 3D slits or folded pleats.
    Weights fall off over `falloff_m` from the bones, pass into `root_joint` over `root_blend_m` from where the chain
    begins, and are smoothed `smooth_iters` times along the mesh.

    `weld_seams` chooses seams as in `skin_compress`, even with Euclidean distances and no smoothing. Without
    existing weights the border shape alone decides. Isolated groups stay separate. Each card ring moves
    as one even where its centre coincides with another ring.

    `ids` (stable, or names of lines and landmarks), `region` or `weights` bind a part of the points. Copies on a
    seam use the smallest selection weight among them. An unselected copy holds them all fixed. The seam counts
    include only groups bound here.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> chain = [("root", [0, 1, 0]), ("c0", [0, 0.9, 0]), ("c1", [0, 0.7, 0]), ("c_leaf", [0, 0.6, 0])]
    >>> s = append_chains(chains=[chain])
    >>> g = Geometry.polygons([[0, 0.9, 0], [0.05, 0.9, 0], [0, 0.7, 0]], [0, 1, 2])
    >>> out, report = bind_chains(g, s, chains=[["c0", "c1", "c_leaf"]], root_joint="root")
    >>> out.point["skin_weight"].sum(axis=1).round(5).tolist(), report["bound_points"]
    ([1.0, 1.0, 1.0], 3)
    """
    table = strand_kernel.rows(chains.value if isinstance(chains, Data) else chains)
    parents = {row["parent"] for row in table.values() if "parent" in row}
    if root_joint is None:
        if len(parents) != 1:
            message = f"root_joint is needed, as the chains hang below {sorted(parents) or 'no joint they name'}"
            raise ValueError(message)
        (root_joint,) = parents
    partial = ids is not None or region is not None or weights is not None
    if isinstance(chains, Data) and not table and not partial:
        elements = geometry.face if len(geometry.face.get("size", ())) else geometry.edge
        here = [name for name in selection.authored_regions(geometry, elements) if name not in strand_kernel.SIDES]
        return _held_by(geometry, skeleton, root_joint), {"still": here, "chains": 0, "warnings": []}
    _check_joint_palette(geometry, skeleton, partial=partial)
    mask_weights, _ = selection.resolve_point_weights(
        geometry, ids=ids, region=region, weights=weights, default_all=False
    )
    point_groups = chain_groups = None
    still: list[str] = []
    if isolate_by is not None or any("strands" in row for row in table.values()):
        point_groups, chain_groups, still = _chain_groups(geometry, table, isolate_by)

    position = geometry.point["position"]
    corners = np.asarray(geometry.corner.get("point", ()), dtype=np.uint32)
    sizes = np.asarray(geometry.face.get("size", ()), dtype=np.uint32)
    rings = None
    if made := _strand_lines(geometry):
        position, links, rings = strand_kernel.sections(made, position)
        corners, sizes = links.reshape(-1), np.full(len(links), 2, dtype=np.uint32)
    joints = geometry.point.get("skin_joint")
    weights_before = geometry.point.get("skin_weight")
    if joints is not None and weights_before is not None:
        joints, weights_before = skin_kernel.influence_rows(joints, weights_before)
    out_joints, out_weights, report = native.bind_chains(
        position,
        corners,
        sizes,
        packing.from_skeleton(skeleton),
        chains=[row["joints"] for row in table.values()],
        root_joint=root_joint,
        falloff_m=falloff_m,
        root_blend_m=root_blend_m,
        smooth_iters=smooth_iters,
        max_influences=max_influences,
        mask_weights=mask_weights,
        existing_joints=joints,
        existing_weights=weights_before,
        point_groups=point_groups,
        chain_groups=chain_groups,
        metric=metric,
        cut=_seam_mask(geometry, weld_seams),
        rings=rings,
    )
    bound = _with_skin(geometry, skeleton, out_joints, out_weights)
    told = []
    if (dropped := report["max_dropped_weight"]) > _DROP_WARNING:
        told.append(
            f"Keeping {max_influences} influences dropped up to {dropped:.1%} of a point's weight. "
            "Reduce falloff_m, isolate strands or increase max_influences"
        )
    if made and (stiff := _stiff_strands(made, bound, skeleton, table)):
        told.append(
            f"too few rings to bend with their bones: {', '.join(stiff)}; give their curves more points "
            "(steps of surface.surface_grid_curves, or curve.curve_resample), or their chain fewer joints"
        )
    if made and (held := _held_tips(made, bound, skeleton.names.index(root_joint))):
        told.append(
            f"the chain begins so near the tips of {', '.join(held)} that they stay with {root_joint}; give their "
            "entry a lower `start`, or a smaller root_blend_m here"
        )
    report.update(still=still, warnings=told)
    _report_seams(geometry, report, named=weld_seams is not None)
    return bound, report


type Turns = Mapping[str, Mapping[str, Any]]


def _bare(geometry: Geometry) -> Geometry:
    """Points, faces and weights alone, which is all that posing and measuring take."""
    kept = {
        key: geometry.point[key] for key in ("id", "position", "skin_joint", "skin_weight") if key in geometry.point
    }
    whole = {key: geometry.whole[key] for key in ("joints",) if key in geometry.whole}
    face = {key: geometry.face[key] for key in ("id", "size")}
    return Geometry(kept, {"point": geometry.corner["point"]}, face, {}, whole)


@dataclass
class _Contact:
    points: NDArray[Any]
    depth: NDArray[np.float64]
    triangle: NDArray[Any]


def _depth(strands: Geometry, body: Mapping[str, Geometry], pose: Skeleton) -> dict[str, _Contact]:
    """Where and how far under each part the strands are in this pose."""
    points = _pose_skin(strands, pose).point["position"]
    contacts = {}
    for name, part in body.items():
        hit = _closest_points(_pose_skin(part, pose), points)
        contacts[name] = _Contact(points, np.fmax(-hit["signed_distance"], 0.0), hit["triangle"])
    return contacts


def _contact_location(
    part: Geometry, pose: Skeleton, colliders: Mapping[str, Any], contact: _Contact, index: int
) -> dict[str, Any]:
    at = contact.points[index]
    triangle = contact.triangle[index]
    face = packing.triangle_faces(part)[triangle]
    regions = [name for name in selection.region_names(part.face) if part.face[selection.REGION_PREFIX + name][face]]
    tags = part.whole.get("part_tags", ())
    region = min(
        regions, key=lambda name: (int(part.face[selection.REGION_PREFIX + name].sum()), name in tags), default=None
    )
    worlds = dict(zip(pose.names, native.world_matrices(packing.from_skeleton(pose)), strict=True))
    gaps = spring_kernel.clearances(worlds, colliders, at)
    collider = min(gaps, key=lambda name: abs(gaps[name][0]), default=None)
    joint = None
    if "skin_joint" in part.point:
        vertices = packing.triangles(part)[triangle]
        palette = part.whole.get("joints", pose.names)
        influences = part.point["skin_joint"][vertices][part.point["skin_weight"][vertices] > 0]
        candidates = [palette[j] for j in np.unique(influences)]
        joint = min(candidates, key=lambda name: float(np.linalg.norm(worlds[name][:3, 3] - at)), default=None)
    return {"at": at.tolist(), "collider": collider, "region": region, "joint": joint}


def _trial_poses(table: Mapping[str, Mapping[str, Any]]) -> dict[str, Turns]:
    parents = {row["parent"] for row in table.values() if "parent" in row}
    if len(parents) != 1:
        message = f"poses are needed, as the chains hang below {sorted(parents) or 'no joint they name'}"
        raise ValueError(message)
    (parent,) = parents
    return {name: {parent: {"axis": axis, "degrees": degrees}} for name, (axis, degrees) in _TRIAL_TURNS.items()}


def _trial_moments(
    skeleton: Skeleton,
    springs: Mapping[str, Any],
    poses: Mapping[str, Turns],
    over_s: float,
    drivers: Mapping[str, Any],
) -> Iterator[tuple[str, str, Skeleton]]:
    """Each pose as the body stops in it after `over_s` seconds, and when the springs have come to rest."""
    rest = packing.from_skeleton(skeleton)
    swing = {"dt": 1 / 60, "over_s": over_s, "at_s": over_s}
    for name, turns in poses.items():
        end = native.pose_skeleton(rest, turns, None, None, drivers, bake=False)
        for when, (rig, _) in (
            ("as it stops", native.spring_swing(rest, end, springs, swing)),
            ("at rest", native.spring_settle(end, springs, {})),
        ):
            joint = dict(skeleton.joint) | {key: rig[field] for key, field in packing.JOINT_FIELDS.items()}
            yield name, when, Skeleton(skeleton.names, joint)


@register(id="strand_trial", live=("strands", "skeleton", "spring_bones", "chains", "drivers"))
def strand_trial(  # noqa: PLR0913
    strands: Geometry,
    skeleton: Skeleton,
    *,
    spring_bones: Data | Mapping[str, Any],
    chains: Data | Mapping[str, Any],
    poses: Mapping[str, Turns] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    over_s: NonNegative = 0.2,
    **body: Geometry,
) -> tuple[Data, dict[str, Any]]:
    """Check whether hair or a skirt goes into the body when the character moves: try its springs in several poses.

    Try the springs in several poses and locate the deepest penetration of each chain in world space.

    Springs keep the joints of a chain out of the colliders. The cards around them are wider, and a body has more shape
    than its colliders, so this measures the cards against the skin. `strands` are bound with `bind_chains`, `chains`
    is the table of `rig.cluster_chains`, `skeleton` stands at rest, and each part of the `body` is given by a name:
    `head=..., body=...`.

    Penetration, or clipping: hair that intersects the shoulders, a skirt that a leg comes through.

    Without `poses` the joint the chains hang from turns 45 degrees to each side, 30 down, 25 up, 25 over to each side
    and 20 up after a turn to each side. Others are given as
    `{"kick": {"thigh.L": {"axis": [1, 0, 0], "degrees": -60}}}`, which a skirt needs. Each is looked at twice: where
    the body stops after moving there in `over_s` seconds, and where the strands come to rest.

    Only what gets deeper than it was modelled counts. `report["inside"]` has the worst of each chain, with `depth_m`,
    the `part`, the `pose` and `when`. `at` is the posed strand point in world space. The report names the closest
    `collider` surface, the smallest `region` of the closest body face and the nearest `joint` influencing that
    triangle, each None when unavailable. The value has the depth in every pose. As a step it
    tells again whenever the hair changes. What helps: a collider for the place, chains nearer to it, a larger
    `hit_radius`, or fewer strands there.

    >>> from kata.algorithms.rig import append_chains, spring_bones
    >>> from kata.algorithms.skin import bind_chains, strand_trial
    >>> from kata.core.value import Geometry
    >>> pivots = {"neck": [0, 1, 0], "head": [0, 1, 0], "a": [0, 1, -0.1], "b": [0, 0.6, -0.1]}
    >>> s = append_chains(chains=[list(pivots.items())])
    >>> table = {"lock": {"joints": ["a", "b"], "parent": "head"}}
    >>> lock = Geometry.polygons([[-0.01, 1, -0.1], [0.01, 1, -0.1], [0, 0.6, -0.1]], [0, 1, 2])
    >>> back = Geometry.polygons([[-1, 0, -0.05], [-1, 0.9, -0.05], [1, 0.9, -0.05], [1, 0, -0.05]], [0, 1, 2, 3], 4)
    >>> on = {"skin_joint": [[0]] * 4, "skin_weight": [[1.0]] * 4}
    >>> bound, _ = bind_chains(lock, s, chains=table)
    >>> springs, _ = spring_bones(s, chains=table)
    >>> _, report = strand_trial(bound, s, spring_bones=springs, chains=table, torso=back.replace(point=on))
    >>> report["warnings"][0]
    'strands get into the body: lock 128 mm into torso (up, at rest)'
    """
    if not body:
        message = "strand_trial needs the parts of the body the strands shall stay out of, as body=..., head=..."
        raise ValueError(message)
    table = strand_kernel.rows(chains.value if isinstance(chains, Data) else chains)
    springs = spring_bones.to_plain() if isinstance(spring_bones, Data) else dict(spring_bones)
    driver_map = {} if drivers is None else (drivers.to_plain() if isinstance(drivers, Data) else dict(drivers))
    chain_of = np.full(len(skeleton.names), -1)
    for number, row in enumerate(table.values()):
        chain_of[[skin_kernel.joint_index(skeleton.names, joint) for joint in row["joints"]]] = number
    still = [name for name, part in body.items() if "skin_joint" not in part.point]
    strands, surfaces = _bare(strands), {name: _bare(part) for name, part in body.items()}
    ready = _prepare_pose_skin(strands, skeleton)[0]
    # The chain that has the most of a point, however much its root joint has.
    of_joint = chain_of[ready.point["skin_joint"]]
    share = np.where(of_joint >= 0, ready.point["skin_weight"], 0)
    moved = np.take_along_axis(of_joint, share.argmax(axis=1)[:, None], axis=1)[:, 0]
    modelled = _depth(strands, surfaces, skeleton)

    depths: dict[str, dict[str, Any]] = {}
    inside: dict[str, dict[str, Any]] = {}
    moments = list(_trial_moments(skeleton, springs, poses or _trial_poses(table), over_s, driver_map))
    with ThreadPoolExecutor(max_workers=8) as pool:
        measured = list(pool.map(lambda moment: _depth(strands, surfaces, moment[2]), moments))
    locations: dict[str, tuple[Skeleton, _Contact, int]] = {}
    for (name, when, pose), deep_in in zip(moments, measured, strict=True):
        for part, contact in deep_in.items():
            sunk = contact.depth - modelled[part].depth
            for number, chain in enumerate(table):
                if (deep := float(sunk[moved == number].max(initial=0.0))) <= _INSIDE_M:
                    continue
                depths.setdefault(name, {}).setdefault(when, {}).setdefault(part, {})[chain] = deep
                if deep > inside.get(chain, {}).get("depth_m", 0.0):
                    inside[chain] = {"depth_m": deep, "part": part, "pose": name, "when": when}
                    locations[chain] = (pose, contact, int(np.argmax(np.where(moved == number, sunk, 0.0))))
    for chain, (pose, contact, index) in locations.items():
        entry = inside[chain]
        entry.update(_contact_location(body[entry["part"]], pose, springs.get("colliders", {}), contact, index))
    worst = sorted(inside.items(), key=lambda item: -item[1]["depth_m"])
    lines = [f"{c} {1000 * r['depth_m']:.0f} mm into {r['part']} ({r['pose']}, {r['when']})" for c, r in worst]
    told = [f"strands get into the body: {'; '.join(lines)}"] if lines else []
    if still:
        told.append(
            f"no weights, so they stand still in every pose: {', '.join(still)}; skin.transfer_weights gives some"
        )
    return Data(depths), {"inside": inside, "warnings": told}


class Blend(TypedDict, total=False):
    """A wide blend for `bind_lines`, as at a shoulder, a hip or a spine, where no one line is the place that bends.

    The joint has all past the closed line `all_past`. Before it, its share falls to nothing along the surface, over
    `widths` times the width of that line, so that it suits a large and a small body alike, or up to the points of
    `none_at`: lines, face regions, landmarks or IDs, however far they are. Give either, or both where one side is to
    blend less far, as under an arm. Points of `none_at` past the line do not count.

    A joint can have the line of a joint above it, as an upper arm and its collarbone: it takes all past the line, and
    each blends before it in its own way.
    """

    all_past: Required[str | Sequence[str] | selection.Row]
    widths: Positive
    none_at: str | Sequence[str | int] | selection.Selector | selection.Row


def _beyond(
    geometry: Geometry, links: mesh_extract.FaceLinks, joint: str, line: NDArray[np.intp], toward: NDArray[Any]
) -> NDArray[np.bool_]:
    """The points past a closed line of point row pairs, on the side of it that `toward` points to, with the line."""
    try:
        far = mesh_extract.mask_past_line(transfer.tables(geometry), links, line, toward)
    except ValueError as err:
        message = f"lines[{joint!r}]: {err}; a joint bends at a line that goes all the way round"
        raise ValueError(message) from err
    points = np.zeros(len(geometry.point["id"]), dtype=bool)
    points[geometry.corner["point"][np.repeat(far, geometry.face["size"])]] = True
    points[line] = True
    return points


def _held_shares(geometry: Geometry, skeleton: Skeleton) -> tuple[NDArray[np.float64], list[str]]:
    """The skin weights a geometry has, a column per joint and one in all per point, and what to know of them."""
    shares = np.zeros((len(geometry.point["id"]), len(skeleton.names)))
    if "skin_joint" not in geometry.point:
        return shares, []
    _check_joint_palette(geometry, skeleton, partial=True)
    rows = np.arange(len(shares))[:, None]
    np.add.at(shares, (rows, geometry.point["skin_joint"]), geometry.point["skin_weight"])
    whole, ids = shares.sum(axis=1), geometry.point["id"]
    if not whole.any():
        return shares, []
    if len(bare := ids[whole <= 0]):
        message = (
            f"{len(bare)} points have no weight on any joint, such as {bare[:_FEW].tolist()}, and the others have; "
            "paint those too, or bind before painting"
        )
        raise ValueError(message)
    off, told = np.flatnonzero(np.abs(whole - 1) > _WHOLE_EPS), []
    if len(off):
        such = f"{whole[off[0]]:.3g} at point {ids[off[0]]}"
        told.append(f"the weights of {len(off)} points summed to other than 1, such as {such}, and count as whole")
    return shares / whole[:, None], told


def _bones(skeleton: Skeleton, joint: int) -> NDArray[np.float64]:
    """The bones that meet at a joint, `(B, 2, 3)`: on to its children or straight ahead, and its parent."""
    at = native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3].astype(np.float64)
    parents = skeleton.joint["parent"]
    here, above = at[joint], at[parents[joint]] if parents[joint] >= 0 else None
    ends = list(at[np.flatnonzero(parents == joint)])
    if above is not None:
        ends = [*(ends or [here + _AHEAD * (here - above)]), above]
    if not ends:
        message = f"lines[{skeleton.names[joint]!r}]: this joint has no parent and no child, so no way that it bends"
        raise ValueError(message)
    return np.array([[here, end] for end in ends])


def _toward(skeleton: Skeleton, joint: int) -> NDArray[np.float64]:
    """The way a joint leads, of length one: to the middle of its children, or for the last of a chain on ahead."""
    bones = _bones(skeleton, joint)
    on = bones[:-1] if skeleton.joint["parent"][joint] >= 0 else bones
    ways = on[:, 1] - on[:, 0]
    way, longest = ways.mean(axis=0), np.linalg.norm(ways, axis=1).max()
    if not np.linalg.norm(way) > _NO_WAY * longest:
        message = (
            f"lines[{skeleton.names[joint]!r}]: this joint leads nowhere: its bones have no length or point opposite "
            "ways, so nothing says which side of the line is its own; move it, or give lines to its children instead"
        )
        raise ValueError(message)
    return np.asarray(way / np.linalg.norm(way))


def _ancestors(skeleton: Skeleton, joint: int) -> list[int]:
    """The joints above one, its parent first."""
    found = []
    while (joint := int(skeleton.joint["parent"][joint])) >= 0:
        found.append(joint)
    return found


def _blend(geometry: Geometry, line: NDArray[np.intp], beyond: NDArray[np.bool_], rows: int) -> NDArray[np.float64]:
    """The share of each point past a line: half on it, and a smooth step over `rows` rows on both sides."""
    steps = np.full(len(beyond), rows + 1)
    steps[line] = 0
    a, b = skin_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])
    ends, others = np.concatenate([a, b]), np.concatenate([b, a])
    for _ in range(rows):
        np.minimum.at(steps, ends, steps[others] + 1)
    ramp = 0.5 + 0.5 * np.where(beyond, steps, -steps) / (rows + 1)
    return np.asarray(ramp * ramp * (3 - 2 * ramp), dtype=np.float64)


@dataclass(frozen=True)
class _Bend:
    joint: int
    label: str
    line: NDArray[np.intp]
    beyond: NDArray[np.bool_]
    share: NDArray[np.float64]
    helper: int | None = None
    wide: bool = False


def _given(bend: _Bend) -> list[tuple[int, NDArray[np.float64]]]:
    """What a bend gives to its joint, and to the helper that turns half as far: half of it half way."""
    if bend.helper is None:
        return [(bend.joint, bend.share)]
    return [(bend.joint, bend.share**2), (bend.helper, 2 * bend.share * (1 - bend.share))]


def _apart_from_each_other(level: Sequence[_Bend]) -> list[_Bend]:
    """Bends side by side, such as two fingers, without the share of one in what lies past the line of another."""
    inner = []
    for bend in level:
        inside = bend.beyond.copy()
        inside[bend.line] = False
        inner.append(inside)
    taken = np.any(inner, axis=0)
    return [replace(bend, share=np.where(taken & ~own, 0, bend.share)) for bend, own in zip(level, inner, strict=True)]


def _wide_share(
    geometry: Geometry, name: str, blend: Mapping[str, Any], line: NDArray[np.intp], beyond: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """The share of each point before a line, falling over a width and up to points that have none."""
    if unknown := blend.keys() - Blend.__annotations__.keys():
        message = f"lines[{name!r}] has unknown fields {sorted(unknown)}; a blend takes {list(Blend.__annotations__)}"
        raise ValueError(message)
    ramp = np.ones(len(beyond))
    if "widths" in blend:
        seeds = geometry.point["position"][np.unique(line)]
        away = np.where(beyond, 0, reach.distance_along(geometry, np.unique(line)))
        ramp = np.clip(1 - away / (blend["widths"] * reach.width(seeds)), 0, 1)
    if "none_at" in blend:
        none = _free_points(geometry, name, blend["none_at"], beyond)
        ramp = np.minimum(ramp, _harmonic_share(geometry, beyond, none))
    return np.asarray(ramp * ramp * (3 - 2 * ramp), dtype=np.float64)


def _harmonic_share(geometry: Geometry, beyond: NDArray[np.bool_], none: NDArray[np.intp]) -> NDArray[np.float64]:
    """The share of each point between those past a line and those that have none, as even as the surface allows."""
    groups = [("all", np.flatnonzero(beyond).tolist()), ("none", none.tolist())]
    mesh = {
        "positions": geometry.point["position"],
        "point_ids": geometry.point["id"],
        "indices": packing.triangles(geometry),
        "polygon_sizes": geometry.face["size"],
    }
    weights, _ = native.geodesic_weights(mesh, groups, weld=True, geodesic_band_m=None)
    return np.asarray(weights, dtype=np.float64)[:, 0]


def _free_points(geometry: Geometry, name: str, given: Any, beyond: NDArray[np.bool_]) -> NDArray[np.intp]:
    label = f"lines[{name!r}]['none_at']"
    wanted = selection.point_ids(geometry, given, label=label, allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], wanted, label=label, allow_empty=False)
    before = np.asarray(rows[~beyond[rows]], dtype=np.intp)
    if not len(before):
        message = f"{label} lies past the line of this joint, where it has all; take points before the line"
        raise ValueError(message)
    return before


def _blend_of(name: str, given: Any, rows: int | Mapping[str, int]) -> Mapping[str, Any]:
    """What was given for a joint as a `Blend`, which has nothing but its line if only that was given."""
    fields = Blend.__annotations__.keys()
    if not isinstance(given, Mapping) or not given.keys() & fields:
        return {"all_past": given}
    if "all_past" not in given:
        message = f"lines[{name!r}] gives {sorted(given)} without all_past, the line that the blend leads to"
        raise ValueError(message)
    if not isinstance(rows, int) and name in rows and len(given) > 1:
        message = f"rows are for a hinge, and lines[{name!r}] is a wide blend; its width is in widths and none_at"
        raise ValueError(message)
    return given


def _bends(
    geometry: Geometry,
    skeleton: Skeleton,
    lines: Mapping[str, str | Sequence[str] | selection.Row | Blend],
    rows: int | Mapping[str, int],
    helpers: Mapping[str, str],
) -> dict[str, _Bend]:
    if not isinstance(rows, int) and (strange := rows.keys() - lines.keys()):
        message = f"rows are for {sorted(strange)}, which have no line here; lines are for {list(lines)}"
        raise ValueError(message)
    follows = {source: skin_kernel.joint_index(skeleton.names, name) for name, source in helpers.items()}
    if unknown := follows.keys() - lines.keys():
        message = f"helpers follow {sorted(unknown)}, which have no line here; lines are for {list(lines)}"
        raise ValueError(message)
    links = mesh_extract.face_links(transfer.tables(geometry))
    found = {}
    for name, given in lines.items():
        joint = skin_kernel.joint_index(skeleton.names, name)
        blend = _blend_of(name, given, rows)
        past = blend["all_past"]
        ids, closed = selection.chain_ids(geometry, past, label=f"lines[{name!r}]")
        line = transfer.pairs_along(packing.id_rows(geometry.point["id"], np.asarray(ids, np.uint64)), closed=closed)
        beyond = _beyond(geometry, links, name, line, _toward(skeleton, joint))
        wide = len(blend) > 1
        if wide:
            share = _wide_share(geometry, name, blend, line, beyond)
        else:
            share = _blend(geometry, line, beyond, rows.get(name, 1) if isinstance(rows, Mapping) else rows)
        label = past if isinstance(past, str) else " + ".join(map(str, past))
        if selection.is_row(past):
            label = f"{past['rows']} rows from {past['beside']}"
        found[name] = _Bend(joint, label, np.unique(line), beyond, share, follows.get(name), wide)
    return found


def _ahead(geometry: Geometry, skeleton: Skeleton, bend: _Bend) -> tuple[float, float]:
    """How far the middle of a line lies beyond its joint along the bone, and how wide the line is."""
    ring = geometry.point["position"][bend.line].astype(np.float64)
    middle = ring.mean(axis=0)
    ahead = (middle - _bones(skeleton, bend.joint)[0, 0]) @ _toward(skeleton, bend.joint)
    return float(ahead), reach.width(ring)


def _odd_lines(geometry: Geometry, skeleton: Skeleton, bends: Mapping[str, _Bend]) -> list[str]:
    """Lines that do not fit their joints: out of the order of the chain, not around the bone, or far from the joint."""
    told, far = [], []
    for name, bend in bends.items():
        above = next((up for row in _ancestors(skeleton, bend.joint) if (up := skeleton.names[row]) in bends), None)
        same = above is not None and np.array_equal(bend.beyond, bends[above].beyond)
        if same and not bend.wide:
            told.append(
                f"{name}: its line {bend.label} is that of {above} above it in the skeleton, so the two share what "
                "lies past it; give each the line where it bends"
            )
        elif above is not None and not same and (bend.beyond & ~bends[above].beyond).any():
            told.append(
                f"{name}: its line {bend.label} is not past {bends[above].label}, the line of {above} above it in the "
                "skeleton; look whether the two are swapped"
            )
        if not (bend.share > 0.5).any():  # noqa: PLR2004
            told.append(
                f"{name}: nothing lies past its line {bend.label}, which is on an open edge of the mesh, so it only "
                "moves that edge by half; take a line further in"
            )
        middle = geometry.point["position"][bend.line].astype(np.float64).mean(axis=0)
        ahead, width = _ahead(geometry, skeleton, bend)
        off = skin_kernel.distance_to_segments(middle, _bones(skeleton, bend.joint))
        # The line of a wide blend lies out on the limb, where the bone has room to pass beside its middle.
        if off > (width if bend.wide else width / 2):
            told.append(
                f"{name}: its line {bend.label} does not go round its bone, which passes {off * 1000:.1f} mm from the "
                f"middle of a line {width * 1000:.1f} mm wide; look whether it is the line of another joint"
            )
        elif abs(ahead) > _FAR_WIDTHS * width and not bend.wide:
            side = "beyond" if ahead > 0 else "before"
            far.append(f"{name} {abs(ahead) * 1000:.1f} mm {side}, {abs(ahead) / width:.1f} widths of {bend.label}")
    if far:
        told.append(
            f"lines that lie far from where their joint turns: {'; '.join(far)}. The skin bulges and pinches there "
            "when the joint bends; take or name a line that goes round the joint"
        )
    return told


def _before_lines(skeleton: Skeleton, bends: Mapping[str, _Bend]) -> int:
    """The joint for the points before every line: the parent of the first joints that have one."""
    joints = {bend.joint for bend in bends.values()}
    ways = {bend.joint: _ancestors(skeleton, bend.joint) for bend in bends.values()}
    first = {joint: way for joint, way in ways.items() if not joints & set(way)}
    parents = {way[0] if way else -1 for way in first.values()}
    if len(parents) == 1 and -1 not in parents:
        return parents.pop()
    names = skeleton.names
    under = ", ".join(f"{names[joint]} is under {names[way[0]] if way else 'nothing'}" for joint, way in first.items())
    shared = [up for up in next(iter(first.values())) if all(up in way for way in first.values())]
    # Below the joint they share, each needs a line where its branch leaves.
    branches = {([joint, *way][way.index(shared[0])]) for joint, way in first.items()} - joints if shared else set()
    advice = (
        f"Give {' and '.join(sorted(names[row] for row in branches))} a line too, for {names[shared[0]]} to take what "
        "lies before, or paint"
        if shared
        else "Paint"
    )
    message = (
        f"no one joint is above all to take the points before the lines: {under}. {advice} every point first with "
        "skin_paint, and bind_lines goes over it"
    )
    raise ValueError(message)


def _apart(geometry: Geometry, bends: Mapping[str, _Bend]) -> list[dict[str, int]]:
    """The pieces of the mesh, not joined to the rest by faces, that no line is on."""
    near = np.concatenate([bend.line for bend in bends.values()])
    pieces = split_components(len(geometry.point["id"]), packing.triangles(geometry))
    return [
        {"points": len(piece), "point": int(geometry.point["id"][piece[0]])}
        for piece, _ in pieces
        if not np.isin(piece, near).any()
    ]


@register(id="bind_lines")
def bind_lines(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    lines: Mapping[str, str | Sequence[str] | selection.Row | Blend],
    rows: NonNegativeInt | Mapping[str, NonNegativeInt] = 1,
    helpers: Mapping[str, str] | None = None,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Make skin weights for a body, a hand or a sleeve, from the lines where it bends: fingers, elbow, knee, spine.

    `lines` gives each joint the closed line across which it bends. What lies past the line goes with the joint, or
    with one whose line lies further out:

        bind_lines(body, skeleton, lines={"shin.L": "knee.L", "foot.L": "ankle.L"}, rows={"shin.L": 3}, mirror=True)

    For a body of Kata, the shared recipe `rig.body` has all of these lines: `c.use(library.get("rig.body"), id="rig")`.

    - **A hinge, such as a knee or a finger joint:** the name of a line, or a row beside one, `{"beside": "elbow.L",
      "rows": 2, "toward": "biceps.L"}`. The points of the line go halfway, and `rows` rows on both sides blend.
    - **A shoulder, a hip, a knuckle or a spine,** which blends over a wide area before the line: a `Blend`, such as
      `{"all_past": "thigh_root.L", "none_at": ["hip.L", "spine"]}`, or with `"widths": 1.2`.
    - **`helpers`,** as given to `rig.helper_joints`, takes up to half of the blend of the joint it follows, so that the
      bend keeps its thickness.
    - **`mirror=True`** does the other side as well, by the `.L` and `.R` in names.

    Call it once for each part, from the trunk outward, so that one can be changed without the others: points before
    every line keep the weights they had, or without any go to the parent of the first joints. To change a part, revise
    its step. A second call for the same joint goes on top of the first, whose blend stays.

    Weights follow the mesh and not the distance to a bone, and what is past a line takes nothing of the joint beside
    it, so a thumb stays out of the next finger. A joint that no line goes round gets nothing, such as the first bone of
    a thumb: give it its points with `skin_paint` and `smooth_weights`. Weights stay through pulls, subdivision and
    mirroring: bind the cage once.

    A line belongs where the joint turns. The report has `ahead_m`, how far each line lies from its joint along the
    bone, below 0 before it, `past`, how many points each joint leads, and `apart`, the pieces that no line is on, such
    as a nail of its own, by size and the ID of a point. It warns of a line more than half its width from its joint, not
    past the line of the joint above, or not around the bone of its joint.
    See also: `mesh.find_lines`, for the lines there are, `mesh.tag_region`, to name one, `bind_chains`, which goes by
    distance, for hair and cloth.
    `look={"shader": "attribute", "attribute": "weight/<joint>"}` shows the weights of a joint.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.algorithms.surface import surface_loft
    >>> square = [[1, 0], [0, -1], [-1, 0], [0, 1]]
    >>> def ring(y):
    ...     return {"order": [*"abcd"], "controls": {k: [x, y, z] for k, (x, z) in zip("abcd", square)}, "closed": True}
    >>> sleeve, _ = surface_loft({f"r{y}": ring(y) for y in range(5)}, [f"r{y}" for y in range(5)], columns=4, rows=1)
    >>> s = append_chains(chains=[[("arm", [0, 0, 0]), ("hand", [0, 2, 0])]])
    >>> bound, report = bind_lines(sleeve, s, lines={"hand": "r2"})
    >>> hand = (bound.point["skin_joint"] * bound.point["skin_weight"]).sum(axis=1).reshape(5, -1)[:, 0]
    >>> [round(float(share), 2) for share in hand]
    [0.0, 0.16, 0.5, 0.84, 1.0]
    """
    if not lines:
        message = "give lines as {joint: name of the line where it bends}"
        raise ValueError(message)
    helpers = helpers or {}
    if mirror:
        mesh_mirror.need_sides(lines)
        lines, helpers = (mesh_mirror.swap_sides(given) | dict(given) for given in (lines, helpers))
        if not isinstance(rows, int):
            rows = {mesh_mirror.swap_side_name(name): count for name, count in rows.items()} | dict(rows)
    bends = _bends(geometry, skeleton, lines, rows, helpers)
    warnings = _odd_lines(geometry, skeleton, bends)
    shares, told = _held_shares(geometry, skeleton)
    warnings += told
    apart = _apart(geometry, bends)
    if not shares.any():
        rest = _before_lines(skeleton, bends)
        shares[:, rest] = 1.0
        if apart:
            pieces = ", ".join(f"{piece['points']} points at {piece['point']}" for piece in apart[:_FEW])
            warnings.append(
                f"{len(apart)} piece(s) that no line is on went whole to {skeleton.names[rest]}: {pieces}; take their "
                "weights from what they lie on with skin.transfer_weights, or paint them"
            )
    # The shape says which line lies further out, not the skeleton: twist joints stand beside the hand they lead to.
    levels: defaultdict[int, list[_Bend]] = defaultdict(list)
    for bend in bends.values():
        inside = [other for other in bends.values() if not (bend.beyond & ~other.beyond).any()]
        above = _ancestors(skeleton, bend.joint)
        levels[
            sum(bool((other.beyond & ~bend.beyond).any()) or (bend.wide and other.joint in above) for other in inside)
        ].append(bend)
    for _, level in sorted(levels.items()):
        given = [pair for bend in _apart_from_each_other(level) for pair in _given(bend)]
        joints, taken = [joint for joint, _ in given], np.stack([share for _, share in given], axis=1)
        whole = taken.sum(axis=1, keepdims=True)
        shares *= np.maximum(1 - whole, 0)
        shares[:, joints] += taken / np.maximum(whole, 1)
    joint_rows, weights = skin_kernel.strongest(shares, _INFLUENCES)
    past = {name: int((bend.share > 0.5).sum()) for name, bend in bends.items()}  # noqa: PLR2004
    ahead = {name: _ahead(geometry, skeleton, bend)[0] for name, bend in bends.items()}
    report = {"past": past, "ahead_m": ahead, "apart": apart} | ({"warnings": warnings} if warnings else {})
    return _with_skin(geometry, skeleton, joint_rows, weights), report


@register(id="bind_rigid")
def bind_rigid(geometry: Geometry, skeleton: Skeleton, *, joint: str, region: str | None = None) -> Geometry:
    """Attach a hard part, such as an earring, armor or a button, fully to one bone.

    Bind all points (or those in `region`) rigidly with weight 1.0 to a single named `joint`.

    When `region` is omitted, sets single-column skin weights across the whole geometry and stamps
    `whole["joints"] = skeleton.names`. When `region` is given, overwrites only vertices incident to
    `face["region/<region>"]` and preserves untouched vertices bit-for-bit.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("root", [0, 0, 0]), ("tip", [1, 0, 0])]])
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> bound = bind_rigid(g, s, joint="tip")
    >>> bound.point["skin_joint"].tolist(), bound.point["skin_weight"].tolist()
    ([[1], [1], [1]], [[1.0], [1.0], [1.0]])
    """
    skin_kernel.validate_skeleton_palette(skeleton.names)
    idx = skin_kernel.joint_index(skeleton.names, joint)
    mask = None if region is None else selection.region_point_mask(geometry, region)
    if mask is not None and not mask.any():
        message = f"region {region!r} has no vertices"
        raise ValueError(message)
    if mask is None or mask.all():
        return _held_by(geometry, skeleton, joint)
    if "skin_joint" not in geometry.point or "skin_weight" not in geometry.point:
        message = f"region {region!r} leaves {int((~mask).sum())} point(s) unbound, bind the whole geometry first"
        raise ValueError(message)
    _check_joint_palette(geometry, skeleton, partial=True)
    joints, weights = skin_kernel.bind_rigid_rows(geometry.point, mask, idx, len(skeleton.names))
    return _with_skin(geometry, skeleton, joints, weights)


def _expand_paint_rows(geometry: Geometry, rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    expanded: list[Mapping[str, Any]] = []
    for idx, row in enumerate(rows):
        point = row["point"]
        if isinstance(point, int | np.integer) and not isinstance(point, bool | np.bool_):
            expanded.append(row)
            continue
        label = f"rows[{idx}]['point']"
        if isinstance(point, str):
            resolved = selection.point_ids(geometry, point, label=label, allow_face_regions=True)
        elif isinstance(point, Sequence | np.ndarray) and not isinstance(point, bytes | bytearray):
            seq = (
                point.tolist()
                if isinstance(point, np.ndarray) and point.ndim == 1 and point.dtype.kind in {"U", "O"}
                else point
            )
            raw = selection.point_ids(geometry, seq, label=label, allow_face_regions=True)
            resolved = [int(pid) for pid in packing.parse_uint64_ids(raw, name=label, allow_empty=False).tolist()]
        else:
            expanded.append(row)
            continue
        weights = row["weights"]
        expanded.extend({"point": int(pid), "weights": weights} for pid in resolved)
    return expanded


@register(id="skin_paint")
def skin_paint(geometry: Geometry, skeleton: Skeleton | None = None, *, rows: Sequence[Mapping[str, Any]]) -> Geometry:
    """Set skin weights by hand: which bones chosen points belong to, and how much.

    Replace rows by stable ID. Use joint names with a skeleton (setting whole["joints"]) or indices without one.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> skin_paint(g,rows=[{"point":0,"weights":{"1":2}}]).point["skin_weight"].tolist()
    [[1.0]]
    """
    ids = geometry.point["id"]
    joint_index = {name: i for i, name in enumerate(skeleton.names)} if skeleton is not None else None
    old_skin = (geometry.point.get("skin_joint"), geometry.point.get("skin_weight"))
    expanded_rows = _expand_paint_rows(geometry, rows)
    painted = skin_kernel.paint_weights(
        len(ids), packing.rows_by_id(ids), expanded_rows, old_skin=old_skin, joint_index=joint_index
    )
    if painted is None:
        return geometry
    joints, weights, overwritten_all = painted
    if skeleton is None:
        return geometry.replace(point={"skin_joint": joints, "skin_weight": weights})
    _check_joint_palette(geometry, skeleton, partial=not overwritten_all)
    return _with_skin(geometry, skeleton, joints, weights)


@register(id="extend_joints")
def extend_joints(geometry: Geometry, skeleton: Skeleton) -> Geometry:
    """Update the bone list of a skinned mesh after joints were added to its skeleton; the weights stay as they are.

    Remap `point["skin_joint"]` and set `whole["joints"]` to match `skeleton.names` without altering weights.

    >>> from kata.algorithms.rig import append_chains
    >>> s1 = append_chains(chains=[[("root", [0, 0, 0])]])
    >>> s2 = append_chains(chains=[[("extra", [0, 1, 0]), ("root", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0]], []).replace(
    ...     point={"skin_joint": [[0]], "skin_weight": [[1.0]]}, whole={"joints": s1.names}
    ... )
    >>> out = extend_joints(g, s2)
    >>> out.whole["joints"], out.point["skin_joint"].tolist()
    (('extra', 'root'), [[1]])
    """
    has_joint, has_weight = "skin_joint" in geometry.point, "skin_weight" in geometry.point
    skin_kernel.validate_extend_skin(has_joint=has_joint, has_weight=has_weight, names=skeleton.names)
    w = {"joints": skeleton.names}
    if not has_joint:
        return geometry if geometry.whole.get("joints") == skeleton.names else geometry.replace(whole=w)
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        skin_kernel.validate_unique_palette(local_names)
        remapped = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
        if local_names == skeleton.names and np.array_equal(remapped, joints):
            return geometry
        return geometry.replace(point={"skin_joint": remapped}, whole=w)
    cleaned = skin_kernel.clean_unpaletted_joints(joints, weights, len(skeleton.names))
    return geometry.replace(whole=w) if cleaned is None else geometry.replace(point={"skin_joint": cleaned}, whole=w)


def _smooth_selection(
    geometry: Geometry, ids: str | ArrayLike | Mapping[str, Any] | None, region: str | None
) -> NDArray[np.bool_]:
    if ids is not None and region is not None:
        message = "Choose ids or region"
        raise ValueError(message)
    point_ids = geometry.point["id"]
    if ids is not None:
        wanted = packing.parse_uint64_ids(selection.point_ids(geometry, ids), name="ids", allow_empty=True)
        return skin_kernel.select_point_ids(len(point_ids), packing.rows_by_id(point_ids), wanted)
    if region is None:
        return np.ones(len(point_ids), dtype=bool)
    return skin_kernel.select_region_points(
        len(point_ids), geometry.corner["point"], geometry.face["size"], selection.region_face_mask(geometry, region)
    )


@register(id="smooth_weights")
def smooth_weights(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    ids: str | ArrayLike | None = None,
    region: str | None = None,
    iterations: NonNegativeInt = 3,
    relax: UnitInterval = 0.5,
    limit: PositiveInt = _INFLUENCES,
    weld_seams: SeamSelection | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth skin weights that are jagged or change too abruptly. The copies of a point on a seam stay together.

    `weld_seams` and the seam counts and warnings follow `skin_compress`. Leave it unset to join matching
    cuts whose weights agree. Pass `False` to smooth each side separately, `True` for all matching borders, or
    give the points on both sides of the cuts to join. Unselected points and their seam copies stay fixed.
    Neither the topology nor the UVs change.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4).replace(
    ...     point={"skin_joint": [[0], [1], [0], [1]], "skin_weight": [[1.0]] * 4}, whole={"joints": s.names}
    ... )
    >>> out, report = smooth_weights(g, s, ids=[0], iterations=1, relax=0.5)
    >>> out.point["skin_weight"][0].tolist()
    [0.5, 0.5]
    """
    params = skin_kernel.SmoothParams(iterations, relax, limit)
    _check_joint_palette(geometry, skeleton, partial=True)
    original = skin_kernel.validate_smooth_skin(
        geometry.point.get("skin_joint"), geometry.point.get("skin_weight"), len(skeleton.names)
    )
    selected = _smooth_selection(geometry, ids, region)
    topology = (
        np.asarray(geometry.corner.get("point", ()), dtype=np.uint32),
        np.asarray(geometry.face.get("size", ()), dtype=np.uint32),
    )
    seams = native.skin_seams(geometry.point["position"], topology, original, _seam_mask(geometry, weld_seams))
    smoothed, report = skin_kernel.smooth_skin_weights(original, selected, topology, params, seams)
    _report_seams(geometry, report, named=weld_seams is not None)
    if smoothed is None:
        return (geometry if "joints" in geometry.whole else geometry.replace(whole={"joints": skeleton.names})), report
    return _with_skin(geometry, skeleton, smoothed[0], smoothed[1]), report


def _seam_mask(geometry: Geometry, weld_seams: SeamSelection | None) -> list[bool] | None:
    if weld_seams is None:
        return None
    if isinstance(weld_seams, bool):
        return [weld_seams] * len(geometry.point["id"])
    mask = _smooth_selection(geometry, weld_seams, None)
    return list(map(bool, mask))


def _report_seams(geometry: Geometry, report: dict[str, Any], *, named: bool) -> None:
    undecided = report.pop("undecided")
    report["seams_undecided"] = [int(geometry.point["id"][row]) for row, _ in undecided]
    if undecided:
        report.setdefault("warnings", []).append(_undecided_seams(geometry, undecided, named=named))


def _undecided_seams(geometry: Geometry, undecided: Sequence[tuple[int, float]], *, named: bool) -> str:
    row, apart = max(undecided, key=operator.itemgetter(1))
    place = ", ".join(f"{1000 * x:.0f}" for x in geometry.point["position"][row])
    if named:
        return (
            f"{len(undecided)} points lie on the border of a seam of which `weld_seams` has only one side, such as "
            f"near ({place}) mm. The two sides are processed separately. Give the points on both sides"
        )
    return (
        f"{len(undecided)} points lie on borders that meet and differ in weight, most near ({place}) mm, by "
        f"{apart:.0%}. The two sides are processed separately. If the borders are a seam, it may open when "
        "posed: pass weld_seams=True, or the points on seams if not all are. If they only touch, as lips do, pass "
        "weld_seams=False"
    )


@register(id="skin_compress")
def skin_compress(
    geometry: Geometry,
    *,
    limit: _PackedLimit = _INFLUENCES,
    min_weight: Annotated[float, Range(ge=0, lt=1)] = 0.0,
    weld_seams: SeamSelection | None = None,
    rest: Skeleton | None = None,
    **poses: Skeleton,
) -> tuple[Geometry, dict[str, Any]]:
    """Limit how many bones a vertex follows, such as at most 4 for a game engine, and measure what it costs.

    Rank influences and measure the loss at each supplied pose.

    A seam in an imported mesh, such as a UV seam, has a copy of each of its points on either side. They need one row
    of weights, or the seam opens when posed. Closed lips lie on each other in the same way and need their own. Where
    faces continue into the mouth there is no cut to join. Where two borders meet, up to 1e-5 m apart, faces pointing
    nearly opposite ways count as separate layers unless a cut continues through the fold. A matching border on
    the same layer takes precedence over one on a facing layer. On a cut the copies share weights if they
    agree to 1%. Where they differ more the sides are processed separately and `warnings` says where.
    Set `weld_seams=True` to join all matching borders or `False` to keep them all separate. To join just some,
    give the points on both sides as IDs, as the name of a line or landmark, or as a selector such as
    `{"exclude": ["lips"]}`. Face regions do not select points here.

    After summing duplicate joints, discard shares of the total below `min_weight` (in [0, 1)).
    Keep the strongest joint if all positive shares fall below the cutoff. Ties favor smaller
    joint IDs. Normalize the remaining top `limit` weights.

    `mass` is each point's original total and `dropped` is its original weight on joints absent
    from the output. `seam_groups_welded` and `seam_vertices_welded` count shared groups and
    their members, and `seams_undecided` lists the IDs that `warnings` is about. Positions and topology stay unchanged.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> compressed, report = skin_compress(g, limit=1)  # doctest: +SKIP
    """
    report = native.skin_compress(_mesh(geometry), limit, min_weight=min_weight, cut=_seam_mask(geometry, weld_seams))
    result = _weighted(geometry, report)
    report["point_ids"] = geometry.point["id"].tolist()
    _report_seams(geometry, report, named=weld_seams is not None)
    errors = [
        skin_kernel.pose_error_stats(
            name,
            geometry.point["id"],
            _pose_skin(geometry, skeleton, rest=rest).point["position"],
            _pose_skin(result, skeleton, rest=rest).point["position"],
        )
        for name, skeleton in poses.items()
    ]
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
    """Store a posed shape with its joint transforms, as an example for `skin_fit`, `skin_correctives` and others.

    Pair solver or posed point IDs and positions with named skin transforms.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> import numpy as np
    >>> skin_sample(g, matrices={"a":np.eye(4)}).arrays["id"].tolist()
    [0]
    """
    source = target.point if isinstance(target, Geometry) else target.arrays
    arrays = {key: source[key] for key in ("id", "position")}
    if skeleton is not None and matrices is None:
        names, arrays["matrices"] = list(skeleton.names), _matrices(skeleton, rest)
    elif matrices and skeleton is None and rest is None:
        names, arrays["matrices"] = skin_kernel.validate_explicit_matrices(matrices)
    else:
        message = "Supply a posed skeleton with optional rest or explicit matrices"
        raise ValueError(message)
    if importance is not None:
        arrays["importance"] = skin_kernel.validate_importance(importance, arrays["id"].shape)
    return Data({"names": names}, arrays)


class SkinBending(TypedDict):
    length_m: Positive
    normal_weight: NonNegative


class SkinStrain(TypedDict):
    length_m: Positive
    ceiling_m: Positive
    target: Positive
    ratio: tuple[Positive, Positive]
    passes: Sequence[PositiveInt]
    bending: NotRequired[SkinBending | None]
    seed: NotRequired[Sequence[str] | None]
    settle_m: NotRequired[Positive | None]


@register(id="skin_fit")
def skin_fit(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str],
    prior_m: NonNegative = 0.0,
    limit: _PackedLimit = _INFLUENCES,
    region: str | None = None,
    strain: SkinStrain | None = None,
    **samples: Data,
) -> tuple[Geometry, dict[str, Any]]:
    """Solve skin weights so that the bones reproduce given poses, sculpted or from a simulation or scan.

    Fit weights to named skin samples (setting whole["joints"]), optionally within a face region.

    In `strain`, `ceiling_m` must be at least `length_m`, `ratio` must span 1 and `passes` must be nonempty.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> from kata.algorithms.skin import skin_sample
    >>> fitted, report = skin_fit(g,s,joints=["a"],bind=skin_sample(g,s))  # doctest: +SKIP
    """
    selection = None
    if region is not None:
        selection = np.unique(geometry.point["id"][packing.triangles(geometry)[_faces(geometry, region)]]).tolist()
    opts = skin_kernel.SkinFitOptions(limit, prior_m, selection, strain)
    settings = skin_kernel.prepare_skin_fit_settings(skeleton.names, joints, opts)
    _check_joint_palette(geometry, skeleton, partial=region is not None)
    frames = [_frame(geometry, skeleton, v, fit=True) for v in samples.values()]
    mesh, report = native.skin_fit(_mesh(geometry), frames, settings)
    return _with_skin(geometry, skeleton, mesh["joints"], mesh["weights"]), report


def _build_bone_fit_submesh(
    geometry: Geometry, skeleton: Skeleton, region: str | None, prior_lock: float
) -> skin_kernel.BoneFitSubmesh:
    partial = region is not None
    reg_tris = None
    if region is not None:
        reg_tris = _faces(geometry, region)
    sub_pts, region_local, sub_tris, lock_w = skin_kernel.extract_submesh(
        packing.triangles(geometry), len(geometry.point["id"]), reg_tris, prior_lock, region
    )
    _check_joint_palette(geometry, skeleton, partial=partial)
    orig_skin = (geometry.point.get("skin_joint"), geometry.point.get("skin_weight"))
    raw_j, raw_w = orig_skin
    local_joints = geometry.whole.get("joints")
    if raw_j is not None and raw_w is not None and local_joints is not None and tuple(local_joints) != skeleton.names:
        j_arr, w_arr = np.asarray(raw_j, dtype=np.uint16), np.asarray(raw_w, dtype=np.float32)
        raw_j = packing.remap_skin_joints(j_arr, w_arr, tuple(local_joints), skeleton.names, "geometry")
    sub_j, sub_w = skin_kernel.prepare_submesh_skin(
        (raw_j, raw_w), len(skeleton.names), sub_pts, region_local, partial=partial
    )
    rest_sub = np.asarray(geometry.point["position"][sub_pts], dtype=np.float64)
    return skin_kernel.BoneFitSubmesh(
        sub_pts, rest_sub, sub_tris, region_local, lock_w, sub_j, sub_w, orig_skin, is_regional=partial
    )


def _build_bone_fit_outputs(
    skeleton: Skeleton,
    spec: skin_kernel.BoneFitSpec,
    samples: Mapping[str, Data],
    frames_mats_full: NDArray[np.float64],
    fit_res: skin_kernel.BoneFitSolved,
) -> tuple[dict[str, Data], dict[str, Any]]:
    patched = skin_kernel.patch_all_frames(
        frames_mats_full, fit_res.solved_mats, fit_res.active_indices, spec.free_indices
    )
    out_samples: dict[str, Data] = {}
    local_transforms: dict[str, dict[str, dict[str, list[float]]]] = {}
    warnings: list[str] = []
    meta = {"names": list(skeleton.names), "fitted_joints": list(spec.joints)}
    for (sample_name, sample), mats_out in zip(samples.items(), patched, strict=True):
        trans, rot = packing.local_rigid_trs(skeleton, mats_out)
        local_transforms[sample_name] = skin_kernel.format_local_transforms(spec.joints, spec.free_indices, trans, rot)
        out_arrays, warn = skin_kernel.build_sample_arrays(sample_name, sample.arrays, mats_out)
        if warn is not None:
            warnings.append(warn)
        out_samples[sample_name] = Data(meta, out_arrays)
    report: dict[str, Any] = {**fit_res.report, "local_transforms": local_transforms}
    if all_warnings := warnings + fit_res.warnings:
        report["warnings"] = all_warnings
    return out_samples, report


@register(id="fit_bone_transforms")
def fit_bone_transforms(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str],
    candidates: Sequence[str] | None = None,
    region: str | None = None,
    fit_weights: bool = True,
    limit: Annotated[int, Range(ge=1, le=np.iinfo(np.int32).max)] = _INFLUENCES,
    iterations: _FitIterations = 30,
    transform_iterations: _FitIterations = 5,
    weight_iterations: _FitIterations = 3,
    smooth: NonNegative = 1e-4,
    smooth_step: NonNegative = 1.0,
    affine: NonNegative = 10.0,
    affine_norm: Positive = 4.0,
    prior_lock: UnitInterval = 0.0,
    **samples: Data,
) -> tuple[dict[str, Geometry | Data], dict[str, Any]]:
    """Solve bone motion from deformed or animated vertices: the joint transforms, and weights, that reproduce them.

    Fit rigid relative transforms for free joints and optional sparse skinning weights.

    Locked joints keep their input sample transforms. Zero-weight free joints are cold-start seeded
    using Voronoi + Gaussian falloff when `fit_weights=True`, or refused when `fit_weights=False`.
    Newly added free joints absent from an input sample inherit their parent joint's initial matrix.
    When `region` is given, a 1-ring locked boundary preserves outer vertices bit-for-bit.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> g = g.replace(point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3})
    >>> from kata.algorithms.skin import skin_sample
    >>> out, report = fit_bone_transforms(g, s, joints=["a"], iterations=1, rest=skin_sample(g, s))
    >>> report["rmse_m"] < 1e-5
    True
    """
    solver_params = {
        "iterations": iterations,
        "transform_iterations": transform_iterations,
        "weight_iterations": weight_iterations,
        "limit": limit,
        "fit_weights": fit_weights,
        "weights_smooth": smooth,
        "weights_smooth_step": smooth_step,
        "trans_affine": affine,
        "trans_affine_norm": affine_norm,
        "prior_lock": prior_lock,
    }
    spec = skin_kernel.prepare_bone_fit_spec(skeleton.names, joints, candidates, list(samples), solver_params)
    submesh = _build_bone_fit_submesh(geometry, skeleton, region, prior_lock)
    free_set = set(spec.free_indices)
    frames_mats_full, frames_pos_sub = skin_kernel.stack_frame_arrays(
        [_frame(geometry, skeleton, sample, fit=True, inherit=free_set) for sample in samples.values()], submesh.sub_pts
    )
    rig_dict = packing.from_skeleton(skeleton)
    solved = skin_kernel.run_bone_fit(rig_dict, submesh, (frames_mats_full, frames_pos_sub), spec)
    updated_geo = (
        _with_skin(geometry, skeleton, solved.out_skin[0], solved.out_skin[1])
        if solved.out_skin is not None
        else (geometry if "joints" in geometry.whole else geometry.replace(whole={"joints": skeleton.names}))
    )
    out_samples, report = _build_bone_fit_outputs(skeleton, spec, samples, frames_mats_full, solved)
    return {"geometry": updated_geo, **out_samples}, report


@register(id="skin_correctives")
def skin_correctives(
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    mask: ArrayLike | None = None,
    base_morphs: Mapping[str, Finite] | Mapping[str, Mapping[str, Finite]] | None = None,
    # Keep the scalar type: NumPy rounds a Python float to the precision of the displacement array.
    threshold_m: Annotated[int | float, AT_LEAST_ZERO] = 0.0,
    **samples: Data,
) -> tuple[Geometry, dict[str, Any]]:
    """Fix a joint that loses volume when bent, such as an elbow: corrective morphs that repair the skin in each pose.

    Store each inverse-skinned residual as a morph named after its sample.

    Optional `base_morphs` applies existing morphs before solving residuals (either a flat
    `{morph: weight}` mapping for all samples or `{sample: {morph: weight}}` per sample).
    Deltas with Euclidean magnitude below `threshold_m` are zeroed.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> from kata.algorithms.skin import skin_sample
    >>> corrected, report = skin_correctives(g,s,lift=skin_sample(g,s))  # doctest: +SKIP
    """
    skin_kernel.validate_corrective_names(geometry.point.keys(), samples.keys(), packing.MORPH)
    _check_joint_palette(geometry, skeleton, partial=True)
    inputs = skin_kernel.CorrectiveInputs(mask, geometry.point["id"].shape, base_morphs)
    base = skin_kernel.prepare_corrective_base_morphs(geometry.point.keys(), samples.keys(), packing.MORPH, inputs)
    mesh = _mesh(geometry)
    raw_deltas: dict[str, NDArray[np.float32]] = {}
    for name, sample in samples.items():
        matrices, positions, _ = _frame(geometry, skeleton, sample, fit=False)
        raw_deltas[name] = native.skin_correctives(mesh, matrices, positions, mask, base[name] or None)
    point, report = skin_kernel.summarize_correctives(raw_deltas, threshold_m, packing.MORPH)
    return geometry.replace(point=point), report


def _positions(g: Geometry, value: Geometry | Data | ArrayLike) -> ArrayLike:
    if not isinstance(value, Geometry | Data):
        return value
    return np.asarray((value.point if isinstance(value, Geometry) else value.arrays)["position"][_order(g, value)])


@query(id="skin_report")
def skin_report(
    geometry: Geometry,
    positions: Geometry | Data | ArrayLike,
    reference: Geometry | Data | ArrayLike,
    *,
    region: str | None = None,
) -> dict[str, Any]:
    """Measure how far posed skin is off its reference: errors, stretching, folding.

    Measure point errors, stretch, surface gradients and bending against a reference.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> report = skin_report(g,g,g)  # doctest: +SKIP
    """
    return native.skin_report(
        _mesh(geometry), _positions(geometry, positions), _positions(geometry, reference), _faces(geometry, region)
    )
