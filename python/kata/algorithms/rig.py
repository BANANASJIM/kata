"""Skeletons: add, join, pose and retarget bones, springs, colliders, helper and twist bones."""

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, NamedTuple, Required, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.arguments import (
    AT_LEAST_ZERO,
    UNIT,
    Finite,
    NonNegative,
    Positive,
    PositiveInt,
    Range,
    UnitInterval,
    Vec3,
    real,
)
from kata.core.value import Data, Geometry, Skeleton
from kata.geometry import move
from kata.kernels import follow as follow_kernel
from kata.kernels import limb as limb_kernel
from kata.kernels import loose as loose_kernel
from kata.kernels import native
from kata.kernels import pose_driver as pose_driver_kernel
from kata.kernels import skin as skin_kernel
from kata.kernels import spring as spring_kernel
from kata.kernels import strands as strand_kernel
from kata.kernels.geometry import normalize_turn, rotation_quaternion
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.skin import helpers as helper_kernel

type Settings = Mapping[str, Any]
_MAT_SIZE = 4
_MIN_CHAIN_JOINTS = 2
_AXES = 3
_ROLL_AXES = ("X", "Y", "Z")
_CHAIN_JOINTS = 5
# A chain this close to a strand is not in the empty space beside it.
_REACHES_M = 0.02
# Strands that leave no wider opening round a chain than this enclose it, as in a hollow tail.
_ALL_ROUND_DEG = 150.0
_SHOWN = 4
# A collider that lost more than this to make room for a chain no longer stands for the body.
_SHRUNK = 0.7
# Colliders that are looked for and not asked for have at least this share of the size of the body, which leaves out
# fingers.
_SMALL = 0.0125
_REST_SHIFT_M = 0.003
# A chain this much nearer to one limb than to the other goes with that one alone.
_SAME_LIMB_M = 0.01
# The outer side of cloth with thickness. A panel of the same name keeps it, and then the side has the longer one.
_FRONTS = ("shell.front", "front")
_MORPH_ACTIVE_EPS = 1e-9
# A limb whose middle joint is this share of its length off the line says which way it bends.
_STRAIGHT_SHARE = 0.02
_HALF = 0.5
_NO_TURN_DEG = 1e-3


def _columns(skeleton: Skeleton) -> Settings:
    return packing.from_skeleton(skeleton) if skeleton.names else {"names": []}


def _updated(s: Skeleton, rig: Settings) -> Skeleton:
    return Skeleton(s.names, dict(s.joint) | {key: rig[field] for key, field in packing.JOINT_FIELDS.items()})


@query(id="world_matrices")
def world_matrices(skeleton: Skeleton) -> NDArray[np.float32]:
    """Get where each joint is in the model: its world matrix, in joint order.

    >>> from kata.algorithms.rig import append_chains
    >>> world_matrices(append_chains(chains=[[("a", [0, 0, 0])]])).shape
    (1, 4, 4)
    """
    return _world_matrices(skeleton)


def _world_matrices(skeleton: Skeleton) -> NDArray[np.float32]:
    return native.world_matrices(_columns(skeleton))


@query(id="joint_frames")
def joint_frames(
    skeleton: Skeleton | None = None,
    *,
    joints: Settings | None = None,
    transforms: Settings | None = None,
    targets: Sequence[Settings] | None = None,
) -> dict[str, Any]:
    """Get where joints are in a pose, or solve how a limb reaches a target, without changing the skeleton.

    Solve transforms and reach targets from a skeleton or explicit joint frames.

    Each frame has a pivot and optional parent and axes. The solution includes model-space
    matrices, positions in metres and the residual distance to each reach target.

    >>> from kata.algorithms.rig import append_chains
    >>> joint_frames(append_chains(chains=[[("a", [0, 0, 0])]]))["joints"]["a"]["pivot"]
    [0.0, 0.0, 0.0]
    """
    if (skeleton is None) == (joints is None):
        message = "Give a skeleton or explicit joints"
        raise ValueError(message)
    return native.joint_frames(
        None if skeleton is None else _columns(skeleton), joints, transforms or {}, targets or ()
    )


@register(id="rig_pose")
def rig_pose(skeleton: Skeleton, *, couplings: Settings, controls: Settings) -> Data:
    """Turn control values, such as for an eye or a finger, into joint turns and morph weights by coupling grids.

    Sample two-axis coupling grids and apply their glide constraints.

    Each control supplies a pair of coordinates. Its coupling defines the bind pair, two
    grids and a chain of joint names, axes and angle triples in degrees, first axis varying
    fastest. The result holds joint turns and any driven morph weights.
    Each driven morph identifies its geometry with `slot`, as expected by `pose_skin`.

    >>> from kata.algorithms.rig import append_chains
    >>> rig_pose(append_chains(chains=[[("a", [0, 0, 0])]]), couplings={}, controls={}).value["name"]
    ''
    """
    raw = native.coupling(_columns(skeleton), couplings, controls)
    if "morphs" in raw:
        raw = {
            **raw,
            "morphs": [
                {"slot": bind["part"], "morph": bind["morph"], "weight": bind["weight"]} for bind in raw["morphs"]
            ],
        }
    return Data(raw)


class Anchor(TypedDict, total=False):
    """A place for a joint, such as `{"points": ["body", "knee.L"]}`, the middle of a line of the part `body`.

    Give one of these, and it moves along when that part changes:
    - `points`: the middle of a named line, face region or landmark, of IDs, of a selector such as
      `{"intersect": ["a", "b"]}` for where two lines cross, or of a row `{"beside": "elbow.L", "rows": 2, "toward":
      "biceps.L"}`. With `toward`, a direction, and `share` it lies that share of the way out to the farthest point
      there, as a knee that turns in front of the middle of the leg.
    - `center`: the middle of a whole part. `landmark`: the exact place of one. `joint`: where a joint is.
    - `point`: a fixed place in the model, which does not move along.
    - `mix`: other anchors with weights that sum to one, for a place between them.
    """

    points: tuple[str, str | Sequence[int | str] | selection.Selector | selection.Row]
    toward: Sequence[float]
    share: float
    center: str
    landmark: tuple[str, str]
    joint: str
    point: Sequence[float]
    mix: "Sequence[tuple[Anchor, float]]"


def _check_anchor(spec: Anchor | Settings, refs: Mapping[str, Geometry], pivots: Settings) -> None:
    ways = {"point", "joint", "mix", "center", "points", "landmark"}
    if len(spec.keys() & ways) != 1 or spec.keys() - ways - {"toward", "share"}:
        message = f"an anchor takes one of {sorted(ways)}, got {sorted(spec)}"
        raise ValueError(message)
    if ("toward" in spec) != ("share" in spec) or ("toward" in spec and "points" not in spec):
        message = f"an anchor takes toward and share together, with points, got {sorted(spec)}"
        raise ValueError(message)
    if "toward" in spec and not np.linalg.norm(spec["toward"]) > 0:
        message = f"toward is a direction, such as [0, 0, 1] for the front, got {list(spec['toward'])}"
        raise ValueError(message)
    if "joint" in spec and spec["joint"] not in pivots:
        message = f"an anchor is at joint {spec['joint']!r}, which is not there yet; joints so far: {list(pivots)}"
        raise ValueError(message)
    for way in ("points", "landmark"):
        if way in spec and (isinstance(spec[way], str) or len(spec[way]) != 2):  # noqa: PLR2004
            message = f'{way} takes the part and what is on it, as ["body", "elbow.L"], got {spec[way]!r}'
            raise ValueError(message)
    given = spec["center"] if "center" in spec else spec.get("points", spec.get("landmark", (None,)))[0]
    if given is not None and given not in refs:
        message = f"an anchor is on {given!r}, which is not given; give that part by keyword, as {given}=..."
        raise ValueError(message)


def _middle(spec: Settings, geometry: Geometry) -> NDArray[np.float64]:
    """The middle of some points of a part, or a share of the way from there to the farthest of them in a direction."""
    ref, wanted = spec["points"]
    ids = selection.point_ids(geometry, wanted, label=f"points of {ref!r}", allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], ids, allow_empty=False)
    places = np.asarray(geometry.point["position"][rows], float)
    middle = places.mean(axis=0)
    if "toward" not in spec:
        return np.asarray(middle)
    way = np.asarray(spec["toward"], float) / np.linalg.norm(spec["toward"])
    return np.asarray(middle + spec["share"] * ((places - middle) @ way).max() * way)


def _on_part(spec: Settings, refs: Mapping[str, Geometry]) -> NDArray[np.float64]:
    if "points" in spec:
        return _middle(spec, refs[spec["points"][0]])
    if "center" in spec:
        g = refs[spec["center"]]
        triangles = packing.triangles(g)
        if not len(triangles):
            message = "An anchor center needs faces"
            raise ValueError(message)
        return np.asarray(g.point["position"][np.unique(triangles)], float).mean(axis=0)
    ref, key = spec["landmark"]
    g = refs[ref]
    marks = g.whole.get("landmarks", {})
    if key not in marks:
        message = f"{ref!r} has no landmark {key!r}{selection.did_you_mean(key, marks)}; landmarks: {sorted(marks)}"
        raise ValueError(message)
    (anchor,) = packing.anchor_rows(g, [g.whole["landmarks"][key]])
    corners = np.asarray(g.point["position"][packing.triangles(g)[anchor["face"]]], float)
    return np.asarray(anchor["barycentric"], float) @ corners


def _anchor(spec: Anchor | Settings, refs: Mapping[str, Geometry], pivots: Settings) -> NDArray[np.float64]:
    _check_anchor(spec, refs, pivots)
    if "point" in spec:
        return np.asarray(spec["point"], float)
    if "joint" in spec:
        return np.asarray(pivots[spec["joint"]], float)
    if "mix" in spec:
        points, weights = zip(*spec["mix"], strict=True)
        if not np.isclose(sum(weights), 1):
            message = "Anchor weights must sum to one"
            raise ValueError(message)
        return np.asarray(weights, float) @ np.stack([_anchor(point, refs, pivots) for point in points])
    return _on_part(spec, refs)


type _Joint = str | tuple[str, Sequence[float] | Anchor]


def _other_side(place: Any) -> Any:
    """An anchor for the joint of the other side: other names, and directions and places across x = 0."""
    if not isinstance(place, Mapping):
        return [-place[0], *place[1:]]
    if "mix" in place:
        return {"mix": [[_other_side(part), weight] for part, weight in place["mix"]]}
    flat = {key: _other_side(place[key]) for key in ("point", "toward") if key in place}
    return (
        mesh_mirror.swap_sides({k: v for k, v in place.items() if k not in {*flat, "share"}})
        | flat
        | ({"share": place["share"]} if "share" in place else {})
    )


def _both_sides(chains: Sequence[Sequence[_Joint]]) -> list[Sequence[_Joint]]:
    names = [joint if isinstance(joint, str) else joint[0] for chain in chains for joint in chain]
    mesh_mirror.need_sides(names)
    out = list(chains)
    for chain in chains:
        other = [
            mesh_mirror.swap_side_name(joint)
            if isinstance(joint, str)
            else (mesh_mirror.swap_side_name(joint[0]), _other_side(joint[1]))
            for joint in chain
        ]
        made = [joint[0] for joint in other if not isinstance(joint, str)]
        if not set(made) & set(names):
            out.append(other)
        elif clash := sorted(set(made) - {name for name in made if mesh_mirror.swap_side_name(name) == name}):
            message = f"mirror: {clash[0]!r} is given for both sides, or its chain has joints without a side"
            raise ValueError(message)
    return out


@register(id="append_chains")
def append_chains(
    skeleton: Skeleton | None = None,
    *,
    parent: str | None = None,
    chains: Sequence[Sequence[str | tuple[str, Sequence[float] | Anchor]]],
    mirror: bool = False,
    **refs: Geometry,
) -> Skeleton:
    """Rig a body, to make a character move: give it a skeleton, or add bones. `rig.body` does all for a body of Kata.

    Each joint is a name and a place in the model: `[x, y, z]`, or an `Anchor` on a part given by keyword, such as the
    middle of the line where the part bends. A chain hangs under `parent`, or under the joint it begins with:

        spine = [("pelvis", {"points": ["body", ["hip.L", "hip.R"]]}), ("neck", {"points": ["body", "neck"]})]
        leg = ["pelvis", ("thigh.L", {"points": ["body", "thigh_root.L"]}), ("shin.L", {"points": ["body", "knee.L"]})]
        rig.append_chains(chains=[spine, leg], mirror=True, body=body)

    These lines are on `body.start`. `mesh.find_lines` tells which lines a mesh has near a place.

    Joints with anchors go to the right places on every body that has those lines, and move when its shape changes.
    `mirror=True` makes the chains of the other side from those of one, by the `.L` and `.R` in names.
    To make a character on a body of Kata move, do not build its bones: the shared recipe `rig.body` gives it the
    skeleton, the weights and the rest, with `c.use(library.get("rig.body"), id="rig")`.
    See also: `skin.bind_lines`, for weights from the same lines, `twist_chain` and `rig_refit`.

    >>> s = append_chains(chains=[[("root", [0, 0, 0]), ("a", [0, 1, 0])], ["root", ("b", [0, 2, 0])]])
    >>> s.names, s.joint["parent"].tolist()
    (('root', 'a', 'b'), [-1, 0, 0])
    """
    pivots = {} if skeleton is None else dict(zip(skeleton.names, _world_matrices(skeleton)[:, :3, 3], strict=True))
    for chain in _both_sides(chains) if mirror else chains:
        start = chain[0] if chain and isinstance(chain[0], str) else parent
        placed = []
        for joint in chain[1:] if chain and chain[0] is start else chain:
            if isinstance(joint, str):
                message = f"{joint!r} has no place; only the first of a chain can be the name of a joint that is there"
                raise TypeError(message)
            name, at = joint
            pivots[name] = _anchor(at, refs, pivots) if isinstance(at, Mapping) else np.asarray(at, float)
            placed.append((name, pivots[name]))
        skeleton = _append_chains(skeleton, parent=start, chains=[[(name, at.tolist()) for name, at in placed]])
    return Skeleton() if skeleton is None else skeleton


def _append_chains(
    skeleton: Skeleton | None, *, parent: str | None, chains: Sequence[Sequence[tuple[str, Sequence[float]]]]
) -> Skeleton:
    names = () if skeleton is None else skeleton.names
    index = None if parent is None else skin_kernel.joint_index(names, parent)
    return packing.appended_skeleton(
        skeleton, native.append_chains(_columns(skeleton) if skeleton is not None else None, index, chains)
    )


@register(id="attach_joints")
def attach_joints(  # noqa: PLR0913
    skeleton: Skeleton,
    branch: Skeleton,
    *,
    joint: str | None = None,
    overlap: Literal["refuse", "merge", "replace"] = "refuse",
    transform: ArrayLike | None = None,
    include_siblings: Sequence[str] = (),
) -> tuple[Skeleton, dict[str, Any]]:
    """Join two skeletons: hang the bones of one, such as a head rig, below a joint of the other.

    Hang a branch skeleton's joints below `joint`, or union two disjoint-root skeletons when `joint is None`.

    For a piece rigged with a skeleton of its own (such as a head with `eye.L`/`eye.R`, or a limb with twist joints):
    - `joint=None` unions disjoint-root skeletons, refusing duplicate joint names.
    - `overlap` controls branch joints below `joint` that already exist in `skeleton`: `"refuse"` (default) raises,
      `"merge"` keeps existing joints in `skeleton` and appends non-overlapping descendants, and `"replace"` updates
      overlapping joints from `branch`.
    - `transform` applies a rigid or similarity 4x4 matrix (such as `mesh.stitch_seam`'s `report["transform"]`) to
      attached branch pivots/frames and recomputes their `inverse_bind` matrices. A placement requiring local
      shear under a scaled parent is rejected.
    - `include_siblings` lists glob patterns for sibling joints under `joint`'s parent in `branch` (such as
      `["twist.forearm.L.*"]`) to attach beside `joint` under `joint`'s parent in `skeleton`.

    Returns the assembled skeleton and a report of joint changes and warnings. Use `merge_drivers` on that skeleton
    to bring over the branch's rotation drivers.

    >>> from kata.algorithms.rig import append_chains, world_matrices
    >>> body = append_chains(chains=[[("neck", [0, 1, 0]), ("head", [0, 1.5, 0])]])
    >>> eyes = append_chains(chains=[[("head", [0, 0, 0]), ("eye", [0, 0.1, 0.1])]])
    >>> whole, _ = attach_joints(body, eyes, joint="head")
    >>> whole.names, world_matrices(whole)[-1][:3, 3].round(3).tolist()
    (('neck', 'head', 'eye'), [0.0, 1.600000023841858, 0.10000000149011612])
    """
    opts = skin_kernel.AttachOptions(
        joint=joint, overlap=overlap, transform=transform, include_siblings=include_siblings
    )
    names, cols, report = skin_kernel.attach_skeleton_tables(_skeleton_arrays(skeleton), _skeleton_arrays(branch), opts)
    whole = Skeleton(names, cols)
    rebind = set(report["added"] if transform is not None else report.get("siblings_added", ()))
    rebind.update(report.get("replaced", ()))
    if rebind:
        rows = [i for i, name in enumerate(names) if name in rebind]
        binds = whole.joint["inverse_bind"].copy()
        binds[rows] = np.linalg.inv(_world_matrices(whole)[rows])
        whole = Skeleton(names, cols | {"inverse_bind": binds})
    return whole, report


def _skeleton_arrays(skeleton: Skeleton) -> skin_kernel.SkeletonArrays:
    if not skeleton.names:
        return skin_kernel.SkeletonArrays((), {}, np.empty((0, _MAT_SIZE, _MAT_SIZE)))
    columns = packing.to_skeleton(_columns(skeleton)).joint
    return skin_kernel.SkeletonArrays(skeleton.names, columns, _world_matrices(skeleton).astype(np.float64))


@register(id="merge_drivers")
def merge_drivers(
    skeleton: Skeleton,
    branch_drivers: Data | Settings,
    *,
    drivers: Data | Settings | None = None,
    overlap: Literal["refuse", "merge", "replace"] = "refuse",
) -> tuple[Data, dict[str, Any]]:
    """Keep the twist and roll drivers of the added bones when two skeletons were joined by `attach_joints`.

    Merge a branch's rotation drivers into the drivers of the assembled skeleton after `attach_joints`.

    Start with `drivers` or an empty set. Skip branch entries whose driven or source joint is absent and report
    each skip in `warnings`. For duplicate joints, `"refuse"` raises, `"merge"` keeps the existing driver and warns
    if the entries differ, and `"replace"` takes the branch driver. The report lists accepted names in `drivers_added`.

    The final drivers must reference known joints and form an acyclic dependency graph.

    >>> from kata.algorithms.rig import append_chains, twist_chain
    >>> arm = append_chains(chains=[[("elbow", [0, 0, 0]), ("wrist", [1, 0, 0])]])
    >>> twist = twist_chain(arm, "elbow", "wrist", count=1)
    >>> merged, report = merge_drivers(twist["skeleton"], twist["drivers"])
    >>> report["drivers_added"]
    ['twist.elbow.01']
    """
    merged, report = skin_kernel.merge_drivers(
        skeleton.names,
        {} if drivers is None else _unwrap_plain_mapping(drivers, "drivers"),
        _unwrap_plain_mapping(branch_drivers, "branch_drivers"),
        overlap,
    )
    if merged:
        # Use the pose engine's driver schema and dependency order before storing a recipe value.
        native.pose_skeleton(_columns(skeleton), {}, None, None, merged, bake=False)
    return Data(merged), report


class ChainSpec(TypedDict, total=False):
    """One kind of strands that move, for `rig.cluster_chains`."""

    strands: str | Sequence[str]
    count: int
    joints: int
    start: float


class _StrandLines(NamedTuple):
    """Points and edges from root to tip, how wide the strands are there, and the edges of each name."""

    position: NDArray[np.float32]
    width: NDArray[np.float64]
    edge: NDArray[np.uint32]
    region: dict[str, NDArray[np.bool_]]
    structure: NDArray[np.int32]


def _strand_lines(curves: Geometry) -> _StrandLines:
    """The lines of curves, or those through the middle of cards."""
    structure = strand_kernel.structures(curves.point, curves.corner, curves.face, curves.edge)
    if "curve_u" in curves.point and len(curves.face.get("size", ())):
        names = [name for name in selection.authored_regions(curves, curves.face) if name not in strand_kernel.SIDES]
        made = strand_kernel.lines(
            curves.point["position"],
            curves.point["curve_u"],
            curves.corner["point"],
            curves.face["size"],
            strand=curves.face.get("curve_index", np.zeros(len(curves.face["size"]), dtype=np.int32)),
            regions={name: curves.face[f"{selection.REGION_PREFIX}{name}"] for name in names},
            inner=curves.face.get(f"{selection.REGION_PREFIX}inner"),
        )
        rings = np.full(len(made.position), -1, dtype=np.int32)
        rings[made.ring] = structure[made.member]
        return _StrandLines(made.position, made.width, made.edge, made.region, rings)
    if "point" not in curves.edge or len(curves.edge["point"]) == 0:
        message = "curves needs edges that run from root to tip, or cards of hair.hair_cards"
        raise ValueError(message)
    names = selection.authored_regions(curves, curves.edge)
    return _StrandLines(
        np.asarray(curves.point["position"], dtype=np.float32),
        np.asarray(curves.point.get("curve_width", np.zeros(len(curves.point["position"]))), dtype=np.float64),
        np.asarray(curves.edge["point"], dtype=np.uint32),
        {name: np.asarray(curves.edge[f"{selection.REGION_PREFIX}{name}"], dtype=bool) for name in names},
        structure,
    )


def _names_of_curves(made: _StrandLines, curves: Sequence[NDArray[np.intp]], asked: Sequence[str]) -> list[str]:
    """What each curve is called: the name with the fewest edges that holds all of its own, one `asked` for first."""
    row_of = {(int(a), int(b)): row for row, (a, b) in enumerate(made.edge)}
    by_size = sorted(made.region, key=lambda name: (int(made.region[name].sum()), name not in asked, name))

    def name_of(curve: NDArray[np.intp]) -> str:
        rows = [row_of[pair] for pair in itertools.pairwise(curve.tolist())]
        return next((name for name in by_size if made.region[name][rows].all()), "unnamed")

    return [name_of(curve) for curve in curves]


def _between_bunches(chain: str, row: Mapping[str, Any], names: Sequence[str]) -> str | None:
    """A chain that stands for bunches of strands which lie apart hangs in the empty space between them."""
    if len(row["groups"]) == 1 or row["nearest_m"] <= _REACHES_M or row["opening_deg"] < _ALL_ROUND_DEG:
        return None
    bunches = [" ".join(dict.fromkeys(names[k] for k in group)) for group in row["groups"]]
    shown = " | ".join(bunches[:_SHOWN]) + (f" | {len(bunches) - _SHOWN} more" if len(bunches) > _SHOWN else "")
    return (
        f"{chain} hangs between strands that lie apart, {1000 * row['nearest_m']:.0f} mm from the nearest: {shown}, "
        f"{1000 * row['gap_m']:.0f} mm between them. Give each bunch an entry of its own, or the entry a larger count"
    )


def _strands_of_chains(
    chains: Mapping[str, ChainSpec], regions: Mapping[str, NDArray[np.bool_]], edges: int
) -> tuple[dict[str, NDArray[np.bool_]], list[str]]:
    """The edges each entry moves, and the strands that none does."""
    if not chains:
        message = 'chains is empty: say what moves, such as {"tail": {"strands": "tail*"}}'
        raise ValueError(message)
    if len(rest := [name for name, spec in chains.items() if "strands" not in spec]) > 1:
        message = f"only one of {rest} can go without strands and take what the others leave"
        raise ValueError(message)
    masks: dict[str, NDArray[np.bool_]] = {}
    for name, spec in chains.items():
        if unknown := sorted(set(spec) - ChainSpec.__annotations__.keys()):
            message = f"chain {name!r} has unknown keys {unknown}; it takes {sorted(ChainSpec.__annotations__)}"
            raise ValueError(message)
        found, missed = selection.names_like(spec.get("strands", ()), regions)
        if missed:
            near = selection.did_you_mean(missed[0], regions)
            message = f"chain {name!r}: no strand is named {missed[0]!r}{near}; the strands are {sorted(regions)}"
            raise ValueError(message)
        mask = np.any([regions[strand] for strand in found], axis=0) if found else np.zeros(edges, dtype=bool)
        for other, earlier in masks.items():
            if (earlier & mask).any():
                both = [strand for strand in found if (regions[strand] & earlier).any()]
                message = f"chains {other!r} and {name!r} both move {both}; a strand goes with one of them"
                raise ValueError(message)
        masks[name] = mask
    moved = np.any(list(masks.values()), axis=0)
    if rest:
        masks[rest[0]] = ~moved
        return masks, []
    return masks, [strand for strand, mask in regions.items() if not (mask & moved).any()]


def _runs(edge: NDArray[np.uint32]) -> list[NDArray[np.intp]]:
    """The points of each strand from root to tip."""
    after = dict(edge.tolist())
    roots = sorted(after.keys() - set(after.values()))
    out = []
    for root in roots:
        run = [root]
        while run[-1] in after:
            run.append(after[run[-1]])
        out.append(np.asarray(run, dtype=np.intp))
    return out


def _held_surface(on: Geometry, parent: str) -> Geometry:
    """The part of a body that goes with `parent`, or all of it without weights."""
    if "skin_joint" not in on.point or parent not in on.whole.get("joints", ()):
        return on
    share = (on.point["skin_weight"] * (on.point["skin_joint"] == on.whole["joints"].index(parent))).sum(axis=1)
    faces = (
        np.minimum.reduceat(share[on.corner["point"]], np.r_[0, np.cumsum(on.face["size"], dtype=np.intp)[:-1]]) > _HALF
    )
    if not faces.any():
        return on
    corners = on.corner["point"][np.repeat(faces, on.face["size"])]
    return Geometry.polygons(on.point["position"], corners, on.face["size"][faces])


def _loose_chains(  # noqa: PLR0913
    lines: _StrandLines, on: Geometry, skeleton: Skeleton, *, parent: str, most: int, prefix: str
) -> tuple[dict[str, Skeleton | Data], dict[str, Any]]:
    """Chains for the strands that hang free of `on`, each along the middle of a bunch."""
    surface = _held_surface(on, parent)
    pivot = _world_matrices(skeleton)[skin_kernel.joint_index(skeleton.names, parent), :3, 3]
    used = np.unique(surface.corner["point"])
    size = float(np.median(np.linalg.norm(surface.point["position"][used] - pivot, axis=1)))
    runs = _runs(lines.edge)
    faces = np.arange(len(packing.triangles(surface)))
    gaps = native.closest_points(packing.from_geometry(surface), lines.position, faces)["distance"]
    places = [lines.position[run].astype(np.float64) for run in runs]
    found, still = loose_kernel.bunches(places, [gaps[run] for run in runs], size, most)
    names = _names_of_curves(lines, runs, ())
    if "unnamed" in names:
        message = "the strands need names to choose those that swing: name their guides, or give `chains`"
        raise ValueError(message)
    table: dict[str, Any] = {}
    told: dict[str, Any] = {}
    for bunch in found:
        strands = [names[k] for k in bunch.strands]
        chain = strands[0].split("/")[0]
        along = np.arange(len(bunch.line) - 1, dtype=np.uint32)
        raw, (row,) = native.cluster_chains(
            bunch.line.astype(np.float32),
            [0.0] * len(bunch.line),
            np.stack([along, along + 1], axis=1),
            _columns(skeleton),
            parent,
            count=1,
            joints_per_chain=bunch.joints,
            name=f"{prefix}.{chain}",
            symmetry_axis=None,
            start=0.0,
            structures=None,
        )
        skeleton = packing.appended_skeleton(skeleton, raw)
        kept = {int(lines.structure[runs[k][0]]) for k in bunch.strands} - {-1}
        table[chain] = {"joints": row["joints"], "parent": parent, "strands": strands} | {
            "regions": sorted(strands),
            "structures": sorted(kept),
        }
        told[chain] = {"strands": sorted(strands), "curve_count": len(strands), "length_m": row["length_m"]}
    warnings = [] if found else [f"no strand hangs free of {parent}, so none swings"]
    still_names = sorted(names[k] for k in still)
    report = {"chains": told, "still": still_names, "warnings": warnings}
    return {"skeleton": skeleton, "chains": Data(table)}, report


@register(id="cluster_chains")
def cluster_chains(  # noqa: PLR0913
    curves: Geometry,
    skeleton: Skeleton,
    *,
    parent: str,
    chains: Mapping[str, ChainSpec] | None = None,
    on: Geometry | None = None,
    most: PositiveInt = 16,
    prefix: str = "spring.hair",
    symmetry_axis: Literal["x", "y", "z"] | None = "x",
) -> tuple[dict[str, Skeleton | Data], dict[str, Any]]:
    """Choose which locks of hair, ribbons or parts of a skirt move, and make a chain of bones for each.

    `curves` are curves that run from root to tip, or the finished cards of `hair.hair_cards`, joined with
    `mesh.combine` where they lie in several slots. Strands have the names they were cut or drawn with.

    **Without `chains` it chooses by itself**: give `on`, the skin that the strands grow on. What hangs free of the skin
    of `parent` swings, in bunches of strands that run side by side, `most` of them at most. The rest stays. The value
    `chains` has what was chosen, to change and give back.

    `chains` says which of them move, and everything it does not name stays with `parent`. Part tags added by
    `mesh.combine` are excluded from strand names. Short members of a `curve_structure` contribute only along their
    span.

    - `strands`: names, where `*` stands for anything: `"tail*.L"`, `["a.*", "b.*"]`. One entry may leave it out and
      take what the others leave.
    - `count`: over how many chains side by side they are shared out, by where they lie; 1 unless given. One for a
      tail or a braid that moves as a whole, several for a wide sheet of hair.
    - `start`: the share of their length, from the root, that stays with `parent`: 0.4 where a fringe lies on the
      forehead and only its ends swing, 0 for a tail, about where long hair leaves the skull.
    - `joints`: how many joints a chain has, 5 unless given, and a bare one at its end.

    The table `chains` it returns names the joints of every chain and what they move. Keep it in a slot and read it
    `Live` in `skin.bind_chains`, `rig.fit_colliders` and `rig.spring_bones`, and all of them follow the strands.
    Joints are called `{prefix}.tail.01` to `{prefix}.tail.end`, or `{prefix}.back.L.1.01` where an entry has several
    chains: with `symmetry_axis` those of one side never take strands of the other, and mirrored ones share a number.

    The report counts each chain's curves in `curve_count`, lists unique `strands` and says on which `side` they lie,
    `both` where one chain serves two sides, and how far the farthest of them is from it, `farthest_m`. `still` names
    the strands that do not move. It warns of a chain that hangs between bunches of strands that lie apart, as when a
    name is there on both sides.

    >>> from kata.algorithms.hair import hair_guides
    >>> from kata.algorithms.rig import append_chains
    >>> head = append_chains(chains=[[("head", [0, 1, 0])]])
    >>> locks = {n: {"points": [[x, 1.1, 0], [x, .8, 0]], "width": .02} for n, x in (("a", .1), ("b", .12), ("top", 0))}
    >>> moves = {"side": {"strands": "[ab]"}}
    >>> out, report = cluster_chains(hair_guides(guides=locks), head, parent="head", chains=moves)
    >>> out["skeleton"].names[1], out["chains"].value["side"]["joints"][-1], report["still"]
    ('spring.hair.side.01', 'spring.hair.side.end', ['top'])
    """
    lines = _strand_lines(curves)
    if chains is None:
        if on is None:
            message = "give chains, or on: the skin that the strands grow on, to choose those that hang free of it"
            raise ValueError(message)
        return _loose_chains(lines, on, skeleton, parent=parent, most=most, prefix=prefix)
    masks, still = _strands_of_chains(chains, lines.region, len(lines.edge))
    table: dict[str, Any] = {}
    told: dict[str, Any] = {}
    warnings: list[str] = []
    for name, spec in chains.items():
        patterns = spec.get("strands", ())
        asked = selection.names_like(patterns, lines.region)[0]
        if ignored := selection.names_like(patterns, curves.whole.get("part_tags", ()))[0]:
            warnings.append(f"{name} excludes part tags {ignored} from strand selection")
        points, compact = np.unique(lines.edge[masks[name]], return_inverse=True)
        raw, made = native.cluster_chains(
            lines.position[points],
            lines.width[points].tolist(),
            compact.reshape(-1, 2).astype(np.uint32),
            _columns(skeleton),
            parent,
            count=spec.get("count", 1),
            joints_per_chain=spec.get("joints", _CHAIN_JOINTS),
            name=f"{prefix}.{name}",
            symmetry_axis=symmetry_axis,
            start=spec.get("start", 0.0),
            structures=lines.structure[points].tolist(),
        )
        skeleton = packing.appended_skeleton(skeleton, raw)
        for row in made:
            chain = row["name"].removeprefix(f"{prefix}.")
            members = [points[curve].astype(np.intp) for curve in row["curves"]]
            names = _names_of_curves(lines, members, asked)
            structures = {int(lines.structure[line[0]]) for line in members}
            regions = sorted(set(names))
            table[chain] = {
                "joints": row["joints"],
                "parent": parent,
                "strands": spec.get("strands"),
                "regions": regions,
                "structures": sorted(structures - {-1}),
            }
            told[chain] = {"strands": regions, "curve_count": len(members)} | {
                key: row[key] for key in ("side", "length_m", "farthest_m")
            }
            warnings += filter(None, [_between_bunches(chain, row, names)])
        if len(made) < spec.get("count", 1):
            warnings.append(f"{name} has {len(made)} chains and not {spec['count']}: that is all its strands give")
    return {"skeleton": skeleton, "chains": Data(table)}, {"chains": told, "still": still, "warnings": warnings}


_MIN_FACE_CORNERS = 2
_MIN_CLOSED_LOOP = 3
_PLANAR_EIG_MIN = 1e-8
_PLANAR_EIG_RATIO = 0.15
_PLANE_DOWN_MIN = 0.35
_PLANE_FLIP_DOT = -0.1
_PROXIMAL_BAND_FRAC = 0.15
_PROXIMAL_FALLBACK_FRAC = 0.10
_DRAPE_EDGE_MAX_DOT = 0.7
_VEC_EPS = 1e-12


def _face_edges(verts: Sequence[int]) -> Iterable[tuple[int, int]]:
    sz = len(verts)
    for i in range(sz):
        u, v = verts[i], verts[(i + 1) % sz]
        if u != v:
            yield (u, v) if u < v else (v, u)


def _selected_face_components(
    geometry: Geometry, face_mask: NDArray[np.bool_]
) -> tuple[list[tuple[list[int], dict[tuple[int, int], int]]], set[tuple[int, int]]]:
    corners = np.asarray(geometry.corner["point"], dtype=np.int64)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    sel_faces: list[list[int]] = []
    unsel_edges: set[tuple[int, int]] = set()
    cursor = 0
    for is_sel, sz_raw in zip(face_mask.tolist(), sizes.tolist(), strict=True):
        sz = int(sz_raw)
        face_verts = [int(v) for v in corners[cursor : cursor + sz].tolist()]
        cursor += sz
        if sz < _MIN_FACE_CORNERS:
            continue
        if is_sel:
            sel_faces.append(face_verts)
        else:
            unsel_edges.update(_face_edges(face_verts))
    return _group_face_components(sel_faces), unsel_edges


def _group_face_components(sel_faces: list[list[int]]) -> list[tuple[list[int], dict[tuple[int, int], int]]]:
    vert_to_faces: dict[int, list[int]] = {}
    for fi, verts in enumerate(sel_faces):
        for v in verts:
            vert_to_faces.setdefault(v, []).append(fi)
    seen = [False] * len(sel_faces)
    components: list[tuple[list[int], dict[tuple[int, int], int]]] = []
    for start in range(len(sel_faces)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        comp_verts: set[int] = set()
        comp_edges: dict[tuple[int, int], int] = {}
        while stack:
            verts = sel_faces[stack.pop()]
            comp_verts.update(verts)
            for edge in _face_edges(verts):
                comp_edges[edge] = comp_edges.get(edge, 0) + 1
            for v in verts:
                for nb_fi in vert_to_faces[v]:
                    if not seen[nb_fi]:
                        seen[nb_fi] = True
                        stack.append(nb_fi)
        components.append((sorted(comp_verts), comp_edges))
    return components


def _trace_boundary_path(badj: dict[int, list[int]], used: set[tuple[int, int]], start: int, nxt: int) -> list[int]:
    used.add((start, nxt) if start < nxt else (nxt, start))
    path = [start, nxt]
    prev, curr = start, nxt
    while curr != start:
        cand = next(
            (nb for nb in badj.get(curr, ()) if nb != prev and ((curr, nb) if curr < nb else (nb, curr)) not in used),
            None,
        )
        if cand is None:
            break
        used.add((curr, cand) if curr < cand else (cand, curr))
        path.append(cand)
        prev, curr = curr, cand
    if len(path) >= _MIN_CLOSED_LOOP and path[-1] == start:
        path.pop()
    return path


def _trace_open_boundary_loops(sel_edge_counts: dict[tuple[int, int], int]) -> list[list[int]]:
    badj: dict[int, list[int]] = {}
    for (u, v), count in sel_edge_counts.items():
        if count == 1:
            badj.setdefault(u, []).append(v)
            badj.setdefault(v, []).append(u)
    for nbs in badj.values():
        nbs.sort()
    used: set[tuple[int, int]] = set()
    loops: list[list[int]] = []

    # Trace open boundary paths from degree-1 endpoints first so open arcs are never split.
    for start in sorted(badj):
        if len(badj[start]) == 1:
            nxt = badj[start][0]
            if ((start, nxt) if start < nxt else (nxt, start)) not in used:
                loops.append(_trace_boundary_path(badj, used, start, nxt))

    # Trace remaining closed cycles.
    for start in sorted(badj):
        loops.extend(
            _trace_boundary_path(badj, used, start, nxt)
            for nxt in badj[start]
            if ((start, nxt) if start < nxt else (nxt, start)) not in used
        )
    return loops


def _infer_single_loop_drape_dir(
    pts: NDArray[np.float64], comp_verts: list[int], parent_pos: NDArray[np.float64]
) -> NDArray[np.float64]:
    comp_pts = pts[comp_verts]
    comp_center = comp_pts.mean(axis=0)
    diff = comp_center - parent_pos
    norm = float(np.linalg.norm(diff))
    d_parent = diff / norm if norm > _VEC_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if len(comp_verts) < _MIN_CLOSED_LOOP:
        return d_parent
    centered = comp_pts - comp_center
    cov = (centered.T @ centered) / float(len(comp_verts))
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[1]) > _PLANAR_EIG_MIN and float(eigvals[0]) < _PLANAR_EIG_RATIO * float(eigvals[1]):
        n_plane = eigvecs[:, 0]
        down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        down_in_plane = down - n_plane * float(np.dot(down, n_plane))
        down_len = float(np.linalg.norm(down_in_plane))
        if down_len > _PLANE_DOWN_MIN:
            direction = down_in_plane / down_len
            if float(np.dot(direction, d_parent)) < _PLANE_FLIP_DOT:
                direction = -direction
            return direction
        parent_in_plane = d_parent - n_plane * float(np.dot(d_parent, n_plane))
        p_len = float(np.linalg.norm(parent_in_plane))
        if p_len > _VEC_EPS:
            return parent_in_plane / p_len
    return d_parent


def _proximal_arc_from_single_loop(
    pts: NDArray[np.float64], comp_verts: list[int], loop_verts: list[int], parent_pos: NDArray[np.float64]
) -> list[int]:
    n = len(loop_verts)
    if n < _MIN_FACE_CORNERS:
        return list(loop_verts)
    drape_dir = _infer_single_loop_drape_dir(pts, comp_verts, parent_pos)
    loop_pts = pts[loop_verts]
    proj = (loop_pts - parent_pos) @ drape_dir
    comp_proj = (pts[comp_verts] - parent_pos) @ drape_dir
    s_min = float(proj.min())
    span = max(float(comp_proj.max() - comp_proj.min()), 1e-6)
    tol = s_min + _PROXIMAL_BAND_FRAC * span

    edge_ok: list[bool] = []
    for i in range(n):
        j = (i + 1) % n
        edge_vec = loop_pts[j] - loop_pts[i]
        elen = float(np.linalg.norm(edge_vec))
        edir = edge_vec / elen if elen > _VEC_EPS else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        near_top = float(proj[i]) <= tol and float(proj[j]) <= tol
        edge_ok.append(near_top and abs(float(np.dot(edir, drape_dir))) < _DRAPE_EDGE_MAX_DOT)

    if all(edge_ok):
        return list(loop_verts)

    first_false = edge_ok.index(False)
    best_start, best_len = 0, 0
    run_start, run_len = 0, 0
    for step in range(1, n + 1):
        idx = (first_false + step) % n
        if edge_ok[idx]:
            if run_len == 0:
                run_start = idx
            run_len += 1
            if run_len > best_len:
                best_len = run_len
                best_start = run_start
        else:
            run_len = 0

    if best_len > 0:
        return [loop_verts[(best_start + k) % n] for k in range(best_len + 1)]

    tight = s_min + _PROXIMAL_FALLBACK_FRAC * span
    return [v for v, s in zip(loop_verts, proj.tolist(), strict=True) if s <= tight]


def _loop_rank_key(pts: NDArray[np.float64], parent_pos: NDArray[np.float64], lp: list[int]) -> tuple[float, float]:
    return (float(np.linalg.norm(pts[lp] - parent_pos, axis=1).mean()), -float(pts[lp, 1].mean()))


def _face_region_root_loop_vertices(
    geometry: Geometry, region_name: str, parent_pos: NDArray[np.float64]
) -> list[int] | None:
    face_mask = selection.region_face_mask(geometry, region_name)
    if not np.any(face_mask):
        return []
    if np.all(face_mask):
        return None
    components, unsel_edges = _selected_face_components(geometry, face_mask)
    pts = np.asarray(geometry.point["position"], dtype=np.float64)
    chosen_verts: set[int] = set()
    for comp_verts, comp_edge_counts in components:
        frontier_edges = {edge: 1 for edge in comp_edge_counts if edge in unsel_edges}
        if frontier_edges:
            frontier_loops = _trace_open_boundary_loops(frontier_edges)
            if frontier_loops:
                # When a selected band has multiple parallel frontiers (e.g. top and bottom edges of a
                # mid-skirt ring), keep only the distal drape-facing frontier bordering the hanging lower sheet.
                best_frontier = max(frontier_loops, key=lambda lp: _loop_rank_key(pts, parent_pos, lp))
                chosen_verts.update(best_frontier)
            continue
        loops = _trace_open_boundary_loops(comp_edge_counts)
        if not loops:
            chosen_verts.update(comp_verts)
        elif len(loops) >= _MIN_FACE_CORNERS:
            best_loop = min(loops, key=lambda lp: _loop_rank_key(pts, parent_pos, lp))
            chosen_verts.update(best_loop)
        else:
            chosen_verts.update(_proximal_arc_from_single_loop(pts, comp_verts, loops[0], parent_pos))
    if not chosen_verts:
        return _region_point_indices(geometry, region_name)
    return sorted(chosen_verts)


def _resolve_root_loop_vertices(
    geometry: Geometry,
    root_loop: str | Sequence[int] | None,
    parent_pos: NDArray[np.float64],
) -> list[int] | None:
    if root_loop is None:
        return None
    if isinstance(root_loop, str):
        key = f"{selection.REGION_PREFIX}{root_loop}"
        if key in geometry.edge and "point" in geometry.edge:
            mask = np.asarray(geometry.edge[key], dtype=bool)
            pts = np.unique(geometry.edge["point"][mask])
            return [int(v) for v in pts.tolist()]
        if key in geometry.point:
            mask = np.asarray(geometry.point[key], dtype=bool)
            return [int(v) for v in np.flatnonzero(mask).tolist()]
        if key in geometry.face:
            return _face_region_root_loop_vertices(geometry, root_loop, parent_pos)
        available = sorted(
            set(selection.region_names(geometry.edge))
            | set(selection.region_names(geometry.point))
            | set(selection.region_names(geometry.face))
        )
        hint = selection.did_you_mean(root_loop, available)
        message = f"unknown root_loop region {root_loop!r}{hint}; available regions: {available}"
        raise ValueError(message)
    if isinstance(root_loop, bytes | bytearray) or not isinstance(root_loop, Sequence | np.ndarray):
        message = f"root_loop must be a region name, sequence of point IDs, or None; got {type(root_loop).__name__}"
        raise TypeError(message)
    rows, _ = selection.lookup_ids(
        geometry.point["id"],
        root_loop,
        name="root_loop",
        label="point",
        allow_empty=False,
        require_unique=False,
    )
    return [int(r) for r in np.unique(rows).tolist()]


def _front_sheet(geometry: Geometry) -> Geometry:
    """The outer side of cloth with thickness, as of `surface.surface_shell`. Its rims are where the sheet ends."""
    outer = next((name for name in _FRONTS if selection.REGION_PREFIX + name in geometry.face), None)
    if outer is None:
        return geometry
    faces = np.asarray(geometry.face[selection.REGION_PREFIX + outer], dtype=bool)
    corners = geometry.corner["point"][np.repeat(faces, geometry.face["size"])]
    used, compact = np.unique(corners, return_inverse=True)
    return Geometry.polygons(
        geometry.point["position"][used],
        compact.astype(np.uint32),
        geometry.face["size"][faces],
        point_ids=geometry.point["id"][used],
    )


def _with_followers(
    skeleton: Skeleton, table: Mapping[str, dict[str, Any]], limbs: Sequence[str], prefix: str
) -> Skeleton:
    """Hang each chain on a joint of its own at its root, for `follow_driver` to turn, and note the limb it is near."""
    worlds = dict(zip(skeleton.names, _world_matrices(skeleton).astype(np.float64), strict=True))
    for chain, row in table.items():
        place = np.mean([worlds[joint][:3, 3] for joint in row["joints"]], axis=0)
        near = {limb: float(np.linalg.norm(place - worlds[limb][:3, 3])) for limb in limbs}
        least = min(near.values())
        # A chain in the middle goes with both limbs.
        row["limbs"] = [limb for limb in limbs if near[limb] < least + _SAME_LIMB_M]
        name = f"{prefix}.{chain}.follow"
        root = worlds[row["joints"][0]][:3, 3]
        skeleton = _append_chains(skeleton, parent=row["parent"], chains=[[(name, root.tolist())]])
        skeleton = _hung_on(skeleton, row["joints"][0], name)
        row["follow"] = name
    return skeleton


def _hung_on(skeleton: Skeleton, joint: str, parent: str) -> Skeleton:
    """A skeleton with one joint below another, in the same place."""
    row, above = skeleton.names.index(joint), skeleton.names.index(parent)
    worlds = _world_matrices(skeleton).astype(np.float64)
    local = np.linalg.inv(worlds[above]) @ worlds[row]
    columns = {key: np.array(skeleton.joint[key]) for key in ("parent", "translation", "rotation")}
    columns["parent"][row] = above
    columns["translation"][row] = local[:3, 3]
    columns["rotation"][row] = rotation_quaternion(local[:3, :3])
    return Skeleton(skeleton.names, dict(skeleton.joint) | columns)


@register(id="sheet_chains")
def sheet_chains(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    parent: str,
    chains: PositiveInt = 8,
    bones_per_chain: PositiveInt = 4,
    root_loop: str | Sequence[int] | None = None,
    prefix: str = "spring.sheet",
    mirror: bool = True,
    symmetry_axis: Literal["x", "y", "z"] = "x",
    start: Annotated[float, Range(ge=0, lt=1)] = 0.0,
    follow: Sequence[str] = (),
) -> tuple[dict[str, Skeleton | Data], dict[str, Any]]:
    """Add swinging bones to a skirt, a coat tail or a cape: chains of joints along its mesh, for `spring_bones`.

    Extract symmetry-paired radial/columnar spring-bone chains from a polygon garment sheet mesh.

    Traces drape centerlines from `root_loop` (a named edge/point/face region, a sequence of stable point IDs,
    or `None` to auto-detect the open boundary loop closest to `parent`) to the free hem while strictly
    respecting open slits and boundaries (never bridging across a skirt or coat slit). Cloth with thickness of
    `surface.surface_shell` is taken by its outer side.

    - `chains`: number of chains around the sheet (`>= 1`). With `mirror=True` and an even count, chains are
      paired symmetrically across `symmetry_axis` (`{prefix}.L.1`, `{prefix}.R.1`, ...) with exact symmetry.
    - `bones_per_chain`: active spring bones per chain (`>= 1`, plus a terminal `.end` leaf at the hem).
    - `follow`: limbs that lift the sheet, `["thigh.L", "thigh.R"]` for a skirt. Springs and colliders alone let a
      raised thigh come through. Each chain then hangs on a joint `{prefix}.{chain}.follow` at its root, and
      `follow_driver` turns these with the limbs.
    - Each joint is authored with a right-handed local frame whose `+Y` axis points down the drape direction,
      `+Z` points outward from the sheet surface, and `+X` runs circumferentially along the hem.

    Returns `({"skeleton": ..., "chains": Data(...)}, report)`, with the same `chains` table as
    `cluster_chains`, for `skin.bind_chains(..., metric="geodesic")`, `rig.fit_colliders(clear=...)`,
    `rig.spring_bones` and `skin.strand_trial`.

    >>> from kata.algorithms.rig import append_chains, sheet_chains
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("pelvis", [0.0, 1.0, 0.0])]])
    >>> pts = [[-0.2, 1.0, 0.1], [0.0, 1.0, 0.1], [0.2, 1.0, 0.1], [-0.2, 0.6, 0.1], [0.0, 0.6, 0.1], [0.2, 0.6, 0.1]]
    >>> cape = Geometry.polygons(pts, [[0, 3, 4, 1], [1, 4, 5, 2]], 4)
    >>> out, rep = sheet_chains(cape, s, parent="pelvis", chains=2, bones_per_chain=2, root_loop=[0, 1, 2])
    >>> sorted(out["chains"].value), rep["symmetric"]
    (['L', 'R'], True)
    """
    if not isinstance(prefix, str) or not prefix:
        message = "prefix must be a nonempty string"
        raise ValueError(message)
    if "point" not in geometry.corner or len(geometry.face.get("size", ())) == 0:
        message = "sheet_chains requires a polygon mesh with faces"
        raise ValueError(message)

    if root_loop is None:
        geometry = _front_sheet(geometry)
    parent_pos = np.zeros(3, dtype=np.float64)
    if parent in skeleton.names:
        parent_pos = np.asarray(_world_matrices(skeleton)[skeleton.names.index(parent), :3, 3], dtype=np.float64)
    root_vertices = _resolve_root_loop_vertices(geometry, root_loop, parent_pos)
    raw, made, meta = native.sheet_chains(
        geometry.point["position"],
        np.asarray(geometry.corner["point"], dtype=np.uint32),
        np.asarray(geometry.face["size"], dtype=np.uint32),
        _columns(skeleton),
        parent,
        chains=chains,
        bones_per_chain=bones_per_chain,
        prefix=prefix,
        mirror=mirror,
        symmetry_axis=symmetry_axis,
        start=start,
        root_vertices=root_vertices,
    )
    out_skeleton = packing.appended_skeleton(skeleton, raw)
    table: dict[str, Any] = {}
    told: dict[str, Any] = {}
    for row in made:
        chain_key = row["name"].removeprefix(f"{prefix}.")
        table[chain_key] = {
            "joints": row["joints"],
            "parent": parent,
            "side": row["side"],
            "length_m": row["length_m"],
        }
        told[chain_key] = {
            "joints": len(row["joints"]),
            "side": row["side"],
            "length_m": row["length_m"],
            "vertex_count": row["vertex_count"],
        }
    warnings: list[str] = []
    if mirror and not meta["symmetric"]:
        warnings.append(
            f"mirror=True requested on an asymmetric sheet across {symmetry_axis!r}=0; "
            "chains were extracted without enforcing bilateral symmetry"
        )
    report = {
        "chains": told,
        "chain_count": len(made),
        "symmetric": meta["symmetric"],
        "slit_count": meta["slit_count"],
        "root_vertex_count": meta["root_vertex_count"],
        "warnings": warnings,
    }
    for limb in follow:
        skin_kernel.joint_index(skeleton.names, limb)
    if follow:
        out_skeleton = _with_followers(out_skeleton, table, follow, prefix)
    return {"skeleton": out_skeleton, "chains": Data(table)}, report


def _region_point_indices(geometry: Geometry, region_name: str) -> list[int]:
    face_mask = selection.region_face_mask(geometry, region_name)
    tris = packing.triangles(geometry)
    tri_faces = packing.triangle_faces(geometry)
    sel_tris = tris[face_mask[tri_faces]]
    if len(sel_tris) == 0:
        return []
    return [int(v) for v in np.unique(sel_tris)]


def _subsets_from_mapping(
    geometry: Geometry,
    skeleton: Skeleton,
    mapping: Mapping[str, str | Sequence[int]],
) -> dict[str, list[int]]:
    point_ids = geometry.point["id"]
    subsets: dict[str, list[int]] = {}
    for joint_name, target in mapping.items():
        skin_kernel.joint_index(skeleton.names, joint_name)
        if isinstance(target, str):
            subsets[joint_name] = _region_point_indices(geometry, target)
        else:
            rows, _ = selection.lookup_ids(
                point_ids,
                target,
                name=f"joints[{joint_name!r}]",
                label="point",
                allow_empty=True,
                require_unique=False,
            )
            subsets[joint_name] = [int(r) for r in np.unique(rows)]
    return subsets


def _subsets_from_skin(
    geometry: Geometry,
    skeleton: Skeleton,
    target_names: list[str],
    min_weight: float,
) -> dict[str, list[int]]:
    target_indices = {skeleton.names.index(name): name for name in target_names}
    joints_arr = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights_arr = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        joints_arr = packing.remap_skin_joints(joints_arr, weights_arr, local_names, skeleton.names, "geometry")
    subsets: dict[str, list[int]] = {name: [] for name in target_names}
    for vi, (row_j, row_w) in enumerate(zip(joints_arr.tolist(), weights_arr.tolist(), strict=True)):
        for ji, w in zip(row_j, row_w, strict=True):
            if w > 0.0 and w >= min_weight and ji in target_indices:
                subsets[target_indices[ji]].append(vi)
    return subsets


def _subsets_from_voronoi(
    geometry: Geometry,
    skeleton: Skeleton,
    target_names: list[str],
) -> dict[str, list[int]]:
    if not target_names or not skeleton.names:
        return {}
    all_pivots = _world_matrices(skeleton)[:, :3, 3].astype(np.float64)
    pts = np.asarray(geometry.point["position"], dtype=np.float64)
    dists = np.linalg.norm(pts[:, None, :] - all_pivots[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    wanted = set(target_names)
    subsets: dict[str, list[int]] = {name: [] for name in target_names}
    for vi, col in enumerate(nearest.tolist()):
        jname = skeleton.names[col]
        if jname in wanted:
            subsets[jname].append(vi)
    return subsets


def _subsets_from_skin_or_voronoi(
    geometry: Geometry,
    skeleton: Skeleton,
    requested: Sequence[str] | None,
    min_weight: float,
) -> dict[str, list[int]]:
    if requested is not None:
        target_names = [str(name) for name in requested]
        for name in target_names:
            skin_kernel.joint_index(skeleton.names, name)
    else:
        target_names = list(skeleton.names)

    if "skin_joint" in geometry.point and "skin_weight" in geometry.point:
        subsets = _subsets_from_skin(geometry, skeleton, target_names, min_weight)
    else:
        subsets = _subsets_from_voronoi(geometry, skeleton, target_names)
    return {name: idxs for name, idxs in subsets.items() if idxs} if requested is None else subsets


def _joint_subsets(
    geometry: Geometry,
    skeleton: Skeleton,
    joints: Sequence[str] | Mapping[str, str | Sequence[int]] | None,
    regions: Mapping[str, str] | None,
    min_weight: float,
) -> dict[str, list[int]]:
    if regions is not None:
        if isinstance(joints, Mapping):
            message = "pass either a joints mapping or regions, not both"
            raise ValueError(message)
        subsets = _subsets_from_mapping(geometry, skeleton, regions)
        if extra := [name for name in joints or () if name not in subsets]:
            subsets |= _subsets_from_skin_or_voronoi(geometry, skeleton, extra, min_weight)
        return subsets
    if isinstance(joints, Mapping):
        return _subsets_from_mapping(geometry, skeleton, joints)
    return _subsets_from_skin_or_voronoi(geometry, skeleton, joints, min_weight)


def _twist_shares(count: int, weights: Sequence[float] | None) -> NDArray[np.float64]:
    if weights is None:
        return np.arange(1, count + 1) / (count + 1)
    if len(weights) != count:
        message = f"weights needs one value per joint, got {len(weights)} for {count}"
        raise ValueError(message)
    return np.asarray(weights, dtype=np.float64)


def _twist_axis(line: NDArray[np.float64], axis: Literal["X", "Y", "Z"] | None) -> int:
    if axis is None:
        return int(np.argmax(np.abs(line)))
    if axis in _ROLL_AXES:
        return _ROLL_AXES.index(axis)
    message = f"axis must be one of {_ROLL_AXES} or None, got {axis!r}"
    raise ValueError(message)


def _proximal_twist_chain(  # noqa: PLR0913
    skeleton: Skeleton,
    parent: str,
    child: str,
    *,
    above: int,
    below: int,
    base_prefix: str,
    names: list[str],
    shares: NDArray[np.float64],
    axis: Literal["X", "Y", "Z"] | None,
    drivers: dict[str, Any],
) -> tuple[Skeleton, dict[str, Any]]:
    worlds = _world_matrices(skeleton)
    start, end = worlds[[above, below], :3, 3]
    offset_world = end - start
    length = float(np.linalg.norm(offset_world))
    if length == 0.0:
        message = f"{parent!r} and {child!r} share a pivot, so there is no line to twist about"
        raise ValueError(message)
    grand = int(skeleton.joint["parent"][above])
    grand_name = None if grand < 0 else skeleton.names[grand]
    grand_rot = np.eye(3, dtype=np.float64) if grand < 0 else np.asarray(worlds[grand, :3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(grand_rot, axis=0)
    grand_rot = grand_rot / np.where(col_norms > 0.0, col_norms, 1.0)
    line_grand = grand_rot.T @ (offset_world / length)
    line_grand = line_grand / np.linalg.norm(line_grand)
    along = _twist_axis(line_grand, axis)
    sign = 1.0 if line_grand[along] >= 0.0 else -1.0
    aim_axis = f"{'Positive' if sign > 0.0 else 'Negative'}{_ROLL_AXES[along]}"
    near = np.zeros(3, dtype=np.float64)
    near[along] = sign
    arc = np.append(np.cross(near, line_grand), 1.0 + float(near @ line_grand))
    q_anchor = arc / np.linalg.norm(arc)
    q_anchor_inv = np.array([-q_anchor[0], -q_anchor[1], -q_anchor[2], q_anchor[3]], dtype=np.float64)

    swing_name = f"{base_prefix}.swing"
    frame_name = f"{base_prefix}.frame"
    with_anchor = _append_chains(
        skeleton,
        parent=grand_name,
        chains=[[(swing_name, start.tolist()), (frame_name, start.tolist())]],
    )
    rotation = with_anchor.joint["rotation"].copy()
    bind = with_anchor.joint["inverse_bind"].copy()
    rotation[-2] = q_anchor
    rotation[-1] = q_anchor_inv
    turned_anchor = Skeleton(with_anchor.names, dict(with_anchor.joint) | {"rotation": rotation})
    bind[-2:] = np.linalg.inv(_world_matrices(turned_anchor)[-2:])
    anchored = Skeleton(turned_anchor.names, dict(turned_anchor.joint) | {"inverse_bind": bind})

    steps = np.arange(1, len(names) + 1)[:, None] / (len(names) + 1)
    grown = _append_chains(
        anchored,
        parent=frame_name,
        chains=[[(name, at)] for name, at in zip(names, (start + steps * (end - start)).tolist(), strict=True)],
    )
    tw_rot = grown.joint["rotation"].copy()
    tw_bind = grown.joint["inverse_bind"].copy()
    tw_rot[-len(names) :] = q_anchor
    turned_grown = Skeleton(grown.names, dict(grown.joint) | {"rotation": tw_rot})
    tw_bind[-len(names) :] = np.linalg.inv(_world_matrices(turned_grown)[-len(names) :])
    final_skel = Skeleton(turned_grown.names, dict(turned_grown.joint) | {"inverse_bind": tw_bind})

    drivers[swing_name] = {"source": child, "weight": 1.0, "aim": aim_axis}
    drivers |= {
        name: {"source": parent, "weight": float(share), "roll": _ROLL_AXES[along]}
        for name, share in zip(names, shares, strict=True)
    }
    return final_skel, drivers


def _twisted(  # noqa: PLR0913
    skeleton: Skeleton,
    parent: str,
    child: str,
    shares: NDArray[np.float64],
    *,
    prefix: str | None,
    axis: Literal["X", "Y", "Z"] | None,
    drivers: dict[str, Any],
    mode: Literal["distal", "proximal"],
) -> tuple[Skeleton, dict[str, Any]]:
    above, below = (skin_kernel.joint_index(skeleton.names, name) for name in (parent, child))
    if skeleton.joint["parent"][below] != above:
        message = f"{child!r} must be a direct child of {parent!r}"
        raise ValueError(message)
    base_prefix = prefix or f"twist.{parent}"
    count = len(shares)
    names = [f"{base_prefix}.{i:02d}" for i in range(1, count + 1)]
    if mode == "proximal":
        return _proximal_twist_chain(
            skeleton,
            parent,
            child,
            above=above,
            below=below,
            base_prefix=base_prefix,
            names=names,
            shares=shares,
            axis=axis,
            drivers=drivers,
        )

    offset = np.asarray(skeleton.joint["translation"][below], dtype=np.float64)
    length = float(np.linalg.norm(offset))
    if length == 0.0:
        message = f"{parent!r} and {child!r} share a pivot, so there is no line to twist about"
        raise ValueError(message)
    line = offset / length
    along = _twist_axis(line, axis)
    # Roll about an axis and about its opposite is the same turn, so the nearer end of the axis goes on the line.
    near = np.copysign(np.eye(3)[along], line[along])
    arc = np.append(np.cross(near, line), 1.0 + near @ line)

    start, end = _world_matrices(skeleton)[[above, below], :3, 3]
    steps = np.arange(1, count + 1)[:, None] / (count + 1)
    grown = _append_chains(
        skeleton,
        parent=parent,
        chains=[[(name, at)] for name, at in zip(names, (start + steps * (end - start)).tolist(), strict=True)],
    )
    rotation, bind = grown.joint["rotation"].copy(), grown.joint["inverse_bind"].copy()
    rotation[-count:] = arc / np.linalg.norm(arc)
    turned = Skeleton(grown.names, dict(grown.joint) | {"rotation": rotation})
    bind[-count:] = np.linalg.inv(_world_matrices(turned)[-count:])
    drivers |= {
        name: {"source": child, "weight": float(share), "roll": _ROLL_AXES[along]}
        for name, share in zip(names, shares, strict=True)
    }
    return Skeleton(turned.names, dict(turned.joint) | {"inverse_bind": bind}), drivers


@register(id="twist_chain")
def twist_chain(  # noqa: PLR0913
    skeleton: Skeleton,
    parent: str,
    child: str,
    *,
    count: PositiveInt = 2,
    prefix: str | None = None,
    axis: Literal["X", "Y", "Z"] | None = None,
    weights: Sequence[UnitInterval] | None = None,
    base: Data | Settings | None = None,
    mode: Literal["distal", "proximal"] = "distal",
    mirror: bool = False,
) -> dict[str, Skeleton | Data]:
    """Add twist bones, so that a forearm, upper arm or thigh does not collapse like a candy wrapper when it turns.

    Add evenly spaced twist joints from `parent` to its child joint, with VRM-1.0-valid roll/aim drivers.

    The joints are named `{prefix}.01` and on from the parent, with `twist.{parent}` as the default prefix.
    - `mode="distal"` (default, e.g. forearm -> hand): places twist joints under `parent` beside `child`, each taking
      its share in `weights` of `child`'s roll about the segment line.
    - `mode="proximal"` (e.g. upper_arm -> forearm, thigh -> shin): places a swing-only anchor `{prefix}.swing` under
      `parent`'s parent (aimed at `child` with `weight=1.0`) and hangs the twist joints under it, each taking its
      `[0, 1]` share of `parent`'s roll with zero negative weights.

    Give the skeleton in its rest pose. Pass `base` to add to the drivers of an earlier call, and the drivers to
    `pose_skeleton` or an export. `mirror=True` does the other side too. Skin the segment to the new joints afterwards
    with `skin.bind_lines`. In `proximal` mode the root of the limb goes to `{prefix}.frame`, which turns with `parent`
    but does not roll, and the far end to `parent` itself.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("forearm", [0, 0, 0]), ("hand", [3, 0, 0])]])
    >>> out = twist_chain(s, "forearm", "hand")
    >>> out["skeleton"].names[2:], out["drivers"].value["twist.forearm.01"]["roll"]
    (('twist.forearm.01', 'twist.forearm.02'), 'X')
    """
    if mirror:
        mesh_mirror.need_sides([parent])
    sides = [(parent, child, prefix)]
    if mirror:
        swapped = [None if name is None else mesh_mirror.swap_side_name(name) for name in sides[0]]
        sides.append((str(swapped[0]), str(swapped[1]), swapped[2]))
    drivers = {} if base is None else dict(_unwrap_plain_mapping(base, "base"))
    for above, below, named in sides:
        skeleton, drivers = _twisted(
            skeleton, above, below, _twist_shares(count, weights), prefix=named, axis=axis, drivers=drivers, mode=mode
        )
    return {"skeleton": skeleton, "drivers": Data(drivers)}


@register(id="helper_joints")
def helper_joints(
    skeleton: Skeleton,
    *,
    helpers: Mapping[str, str],
    share: UnitInterval = 0.5,
    mirror: bool = False,
    base: Data | Settings | None = None,
) -> dict[str, Skeleton | Data]:
    """Keep an elbow, knee, hip or shoulder from getting thin when it bends: helper bones that turn half as far.

    `helpers` gives each new joint the one it follows, such as `{"corrective.shin.L": "shin.L"}`. It sits where that
    joint is, beside it under the same parent, and takes `share` of its turn. Skin between two bones sinks in towards
    the joint as it bends. Given to the helper, it keeps its distance: pass the same names as `helpers` of
    `skin.bind_lines`. `mirror=True` makes those of the other side too.

    The result has the `skeleton` and its `drivers`. Give these to `pose_skeleton`. They reach VRM files as rotation
    constraints. Pass `base` to add to the drivers of an earlier call, as of `twist_chain`. For helpers that also move,
    or do more in some directions than in others, see `fit_pose_driver`.

    >>> from kata.algorithms.rig import append_chains, pose_skeleton
    >>> leg = append_chains(chains=[[("thigh", [0, 2, 0]), ("shin", [0, 1, 0]), ("foot", [0, 0, 0])]])
    >>> out = helper_joints(leg, helpers={"corrective.shin": "shin"})
    >>> out["skeleton"].names[3], out["drivers"].value["corrective.shin"]["weight"]
    ('corrective.shin', 0.5)
    """
    drivers = {} if base is None else _unwrap_plain_mapping(base, "base")
    if mirror:
        mesh_mirror.need_sides(helpers)
        helpers = mesh_mirror.swap_sides(helpers) | dict(helpers)
    drivers |= {name: {"source": source, "weight": float(share), "roll": None} for name, source in helpers.items()}
    return {"skeleton": _helper_joints(skeleton, helpers), "drivers": Data(drivers)}


def _helper_joints(skeleton: Skeleton, helpers: Mapping[str, str]) -> Skeleton:
    """A skeleton with a joint beside each source, in the same place and stance."""
    places = _world_matrices(skeleton)[:, :3, 3]
    parents = skeleton.joint["parent"]
    grown = skeleton
    for name, source in helpers.items():
        row = skin_kernel.joint_index(skeleton.names, source)
        if (above := int(parents[row])) < 0:
            message = f"{source!r} has no parent, so nothing bends there"
            raise ValueError(message)
        grown = _append_chains(grown, parent=skeleton.names[above], chains=[[(name, places[row].tolist())]])
    joint = dict(grown.joint)
    if helpers:
        rotation, bind = joint["rotation"].copy(), joint["inverse_bind"].copy()
        rows = [grown.names.index(source) for source in helpers.values()]
        rotation[-len(rows) :], bind[-len(rows) :] = rotation[rows], bind[rows]
        joint |= {"rotation": rotation, "inverse_bind": bind}
    return Skeleton(grown.names, joint)


@register(id="fit_colliders")
def fit_colliders(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str] | Mapping[str, str | Sequence[int]] | None = None,
    regions: Mapping[str, str] | None = None,
    kind: Literal["auto", "sphere", "capsule"] = "auto",
    margin_m: NonNegative = 0.005,
    max_colliders_per_joint: PositiveInt = 1,
    capsule_aspect: Annotated[float, Range(gt=1)] = 1.35,
    min_weight: UnitInterval = 0.25,
    clear: Data | Mapping[str, Any] | Sequence[Sequence[str]] | None = None,
    max_shrink_ratio: UnitInterval | None = None,
    base: Data | Mapping[str, Any] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Keep hair and skirts from entering the body when they bounce: spheres and capsules on its bones (colliders).

    Fit tight VRM-1.0-compatible sphere and capsule colliders in joint-local frames.

    `clear` names chains that hang free where they are now: the table of `rig.cluster_chains`. With it and without
    `joints` or `regions`, every joint whose skin the chains can get to has a collider, save for fingers and the like,
    which are in `report["small"]`. Where they get to none, as short hair does, `report["note"]` says so. Wide hair
    beside the arms is pushed far aside by their colliders with the smallest turn of the head. To let it follow
    closely, name `joints` without the arms.
    A collider that reaches any of their joints is made smaller, until `margin_m` is left between them. A ball round a
    head always sticks out of the skull somewhere, and would push away the hair that lies there. `report["cleared"]`
    has the radii before, and a warning tells of one that lost much of its size.
    `base` holds the colliders of an earlier call, of the head say, to add those of the body to.

    Associates mesh vertices with skeleton joints via explicit `regions` (`{joint: region_name}`), an explicit
    `joints` mapping (`{joint: region_name | [point_ids]}`), a `joints` sequence using skin weights (`>= min_weight`)
    or nearest-joint assignment when unskinned, or `None` to fit every weighted joint. Computes exact local-space
    offsets, tails, and radii relative to each joint's world transform.

    Returns `(Data(spring_bones), report)` where `Data.value` matches the `VRMC_springBone` 1.0 schema consumed
    directly by `kata.export_vrm(..., spring_bones=...)` and `simulate.spring_settle`.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    >>> g = Geometry.polygons(
    ...     [[0.05, 1.0, 0.0], [-0.05, 1.0, 0.0], [0.0, 1.05, 0.0], [0.0, 0.95, 0.0]],
    ...     [[0, 1, 2], [0, 2, 3]],
    ... )
    >>> cols, report = fit_colliders(g, s, joints=["root"], kind="sphere", margin_m=0.005)
    >>> report["sphere_count"], "root_col" in cols.value["colliders"]
    (1, True)
    """

    joint_subsets = _joint_subsets(geometry, skeleton, joints, regions, float(min_weight))
    table = {} if clear is None else strand_kernel.rows(clear.value if isinstance(clear, Data) else clear)
    if by_reach := bool(table) and joints is None and regions is None:
        joint_subsets = _joints_in_reach(geometry, skeleton, joint_subsets, table)
        if not joint_subsets:
            nothing = {"colliders": {}, "collider_groups": {}} if base is None else _unwrap_plain_mapping(base, "base")
            told = {"collider_count": 0, "per_collider": {}, "cleared": {}, "clear_offenders": {}, "warnings": []}
            return Data(nothing), told | {"note": "the chains do not reach this body, so no collider is added"}
    parsed_groups = None if groups is None else {str(k): [str(j) for j in v] for k, v in groups.items()}
    sb_dict, report = native.fit_colliders(
        geometry.point["position"],
        _columns(skeleton),
        joint_subsets,
        kind=kind,
        margin_m=float(margin_m),
        max_colliders_per_joint=int(max_colliders_per_joint),
        capsule_aspect=float(capsule_aspect),
        groups=parsed_groups,
    )
    report["cleared"] = {}
    report["clear_offenders"] = {}
    if by_reach:
        least = _SMALL * float(np.ptp(geometry.point["position"], axis=0).max())
        small = [name for name, row in report["per_collider"].items() if row["radius_m"] < least]
        report["small"] = sorted(sb_dict["colliders"][name]["joint"] for name in small)
        _without_colliders(sb_dict, report, small)
    if table:
        _clear_chains(sb_dict, report, skeleton, table, margin_m, max_shrink_ratio=max_shrink_ratio)
    if base is not None:
        before = _unwrap_plain_mapping(base, "base")
        sb_dict = spring_kernel.merge_spring_bones(
            base_spring_bones=before, colliders=_renamed(sb_dict, before.get("colliders", {}))
        )
    return Data(sb_dict), report


def _renamed(sb: Mapping[str, Any], taken: Iterable[str]) -> dict[str, Any]:
    """The colliders under names that are free: a joint can have one of the head and one of the body."""
    names: dict[str, str] = {}
    for name in sb["colliders"]:
        tries = (name if k == 1 else f"{name}.{k}" for k in itertools.count(1))
        names[name] = next(free for free in tries if free not in {*taken, *names.values()})
    return {
        "colliders": {names[name]: row for name, row in sb["colliders"].items()},
        "collider_groups": {group: [names[name] for name in rows] for group, rows in sb["collider_groups"].items()},
    }


def _joints_in_reach(
    geometry: Geometry, skeleton: Skeleton, subsets: Mapping[str, list[int]], table: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[int]]:
    """The joints whose skin the chains can get to, their own left out."""
    at = dict(zip(skeleton.names, _world_matrices(skeleton)[:, :3, 3].astype(np.float64), strict=True))
    own = {joint for row in table.values() for joint in row["joints"]}
    near = np.zeros(len(geometry.point["position"]), dtype=bool)
    for row in table.values():
        line = np.array([at[joint] for joint in row["joints"]])
        length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        near |= np.linalg.norm(geometry.point["position"] - line[0], axis=1) <= length
    return {joint: rows for joint, rows in subsets.items() if joint not in own and near[rows].any()}


def _without_colliders(sb: Mapping[str, Any], report: dict[str, Any], names: Iterable[str]) -> None:
    for name in names:
        for table in (sb["colliders"], report["per_collider"]):
            del table[name]
        for group, members in sb["collider_groups"].items():
            sb["collider_groups"][group] = [member for member in members if member != name]
    kinds = [row["shape"]["kind"] for row in sb["colliders"].values()]
    report |= {
        "collider_count": len(kinds),
        "sphere_count": kinds.count("sphere"),
        "capsule_count": kinds.count("capsule"),
        "joints_fitted": [j for j in report["joints_fitted"] if j in {c["joint"] for c in sb["colliders"].values()}],
    }


def _collect_clear_offenders(
    sb: Mapping[str, Any],
    skeleton: Skeleton,
    table: Mapping[str, Mapping[str, Any]],
    margin_m: float,
) -> dict[str, list[tuple[float, str, str]]]:
    worlds = dict(zip(skeleton.names, _world_matrices(skeleton), strict=True))
    offenders: dict[str, list[tuple[float, str, str]]] = {}
    for chain_name, row in table.items():
        for joint in row["joints"][1:]:
            skin_kernel.joint_index(skeleton.names, joint)
            for name, (gap, _) in spring_kernel.clearances(worlds, sb["colliders"], worlds[joint][:3, 3]).items():
                if gap < margin_m:
                    offenders.setdefault(name, []).append((float(gap), str(chain_name), str(joint)))
    for hits in offenders.values():
        hits.sort(key=lambda item: (item[0], item[1], item[2]))
    return offenders


def _clear_chains(  # noqa: PLR0913
    sb: Mapping[str, Any],
    report: dict[str, Any],
    skeleton: Skeleton,
    table: Mapping[str, Mapping[str, Any]],
    margin_m: float,
    *,
    max_shrink_ratio: float | None = None,
) -> None:
    """Shrink radius-based colliders to clear chains, reporting per-chain offenders and enforcing shrink caps."""
    inside = []
    for name, hits in _collect_clear_offenders(sb, skeleton, table, margin_m).items():
        shape = sb["colliders"][name]["shape"]
        if "radius" not in shape:
            report["clear_offenders"][name] = [
                {"chain": cname, "joint": jname, "gap_m": gap, "clamped": True} for gap, cname, jname in hits
            ]
            continue
        gap, chain_name, joint = hits[0]
        before = float(shape["radius"])
        desired = before + gap - margin_m
        min_radius = before * (1.0 - max_shrink_ratio) if max_shrink_ratio is not None else -math.inf
        clamped = max_shrink_ratio is not None and desired < min_radius
        radius = max(desired, min_radius) if clamped else desired
        report["clear_offenders"][name] = [
            {
                "chain": cname,
                "joint": jname,
                "gap_m": g,
                "clamped": bool(max_shrink_ratio is not None and (before + g - margin_m) < min_radius),
            }
            for g, cname, jname in hits
        ]
        if radius <= 0.0:
            inside.append(name)
            report["warnings"].append(f"{name} is left out: {joint} hangs in the middle of it")
            continue
        if radius < before:
            report["cleared"][name] = before
            shape["radius"] = report["per_collider"][name]["radius_m"] = radius
        if clamped:
            bad_chains = sorted({cname for g, cname, _ in hits if (before + g - margin_m) < radius})
            report["warnings"].append(
                f"{name} clamped shrink from {1000 * before:.0f} to {1000 * radius:.0f} mm "
                f"(max_shrink_ratio={max_shrink_ratio:.2f}); offending chains {bad_chains} ({chain_name}:{joint})"
            )
        elif radius < _SHRUNK * before:
            report["warnings"].append(
                f"{name} went from {1000 * before:.0f} to {1000 * radius:.0f} mm to clear {joint}, and no longer keeps "
                "other strands out there; see where that chain hangs, start it lower or leave it out of `clear`"
            )
    _without_colliders(sb, report, inside)


def _unwrap_plain_mapping(raw: Data | Mapping[str, Any], label: str) -> dict[str, Any]:
    if isinstance(raw, Data):
        if not isinstance(raw.value, Mapping):
            message = f"{label} Data must wrap a mapping, got {type(raw.value).__name__}"
            raise TypeError(message)
        return dict(raw.to_plain())
    if isinstance(raw, Mapping):
        return dict(raw)
    message = f"{label} must be a Data or mapping, got {type(raw).__name__}"
    raise TypeError(message)


def _validate_spring_bones_against_skeleton(skeleton: Skeleton, sb: Mapping[str, Any]) -> None:
    for col_name, col in sb.get("colliders", {}).items():
        if isinstance(col, Mapping) and "joint" in col:
            skin_kernel.joint_index(skeleton.names, str(col["joint"]), label=f"collider {col_name!r}")
    for idx, spring in enumerate(sb.get("springs", ())):
        joints = spring.get("joints", ())
        if len(joints) < _MIN_CHAIN_JOINTS:
            message = f"spring[{idx}] must contain at least {_MIN_CHAIN_JOINTS} joints; got {len(joints)}"
            raise ValueError(message)
        for entry in joints:
            skin_kernel.joint_index(skeleton.names, str(entry["joint"]), label=f"spring[{idx}]")
        center = spring.get("center")
        if center is not None:
            skin_kernel.joint_index(skeleton.names, str(center), label=f"spring[{idx}].center")


def _points_of_joints(strands: Geometry) -> dict[str, NDArray[np.float32]]:
    """The points each joint moves more than any other does."""
    main = np.take_along_axis(strands.point["skin_joint"], strands.point["skin_weight"].argmax(axis=1)[:, None], axis=1)
    names = strands.whole["joints"]
    return {names[joint]: strands.point["position"][main[:, 0] == joint] for joint in np.unique(main)}


def _rest_warnings(shift: Mapping[str, float], pushed: Mapping[str, str]) -> list[str]:
    """What an engine will show at rest instead of the shape that was modelled."""
    moved = {name: far for name, far in shift.items() if far > _REST_SHIFT_M}
    told = []
    if sinks := {name: far for name, far in moved.items() if name not in pushed}:
        far = ", ".join(f"{name} {1000 * shift_m:.0f} mm" for name, shift_m in sinks.items())
        told.append(f"gravity pulls these out of shape at rest: {far}; less gravity_power or more stiffness_force")
    if into := {name: far for name, far in moved.items() if name in pushed}:
        far = ", ".join(f"{name} {1000 * shift_m:.0f} mm off {pushed[name]}" for name, shift_m in into.items())
        told.append(
            f"colliders push these out of shape at rest: {far}; rig.fit_colliders(clear=chains) leaves them room"
        )
    return told


_NonNegativeProfile = Annotated[spring_kernel.Profiles, AT_LEAST_ZERO]


@register(id="spring_bones", live=("skeleton", "chains", "colliders", "strands"))
def spring_bones(  # noqa: PLR0913
    skeleton: Skeleton | None = None,
    *,
    chains: Data | Mapping[str, Any] | Sequence[Sequence[str]] | None = None,
    colliders: Data | Mapping[str, Any] | None = None,
    strands: Geometry | None = None,
    base: Data | Mapping[str, Any] | None = None,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    stiffness_force: _NonNegativeProfile | None = None,
    drag_force: Annotated[spring_kernel.Profiles, UNIT] | None = None,
    gravity_power: _NonNegativeProfile | None = None,
    gravity_dir: Vec3 = (0.0, -1.0, 0.0),
    hit_radius: _NonNegativeProfile | None = None,
    limits: spring_kernel.LimitProfiles | None = None,
    center: str | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Make hair, skirts, ears or a tail sway, bounce and jiggle in a game engine: springs on chains of joints.

    `chains` is the table of `rig.cluster_chains`, or names with their joints; `colliders` are those of
    `rig.fit_colliders`. The value is what `VRMC_springBone` 1.0 has. In the slot `spring_bones` it is exported, and
    `simulate.spring_settle` and `simulate.spring_swing` show what it does.

    Each of the four numbers is one for all, a pair from root to tip, one for each joint, or a mapping by the names of
    chains, `{"tail*": 0.4, "fringe*": (2, 1)}`; chains it does not name keep the default:

    - `stiffness_force` (1): how hard a chain is pulled back to the shape it was modelled in. Below 0.5 is loose.
    - `drag_force` (0.4): how fast a swing dies down, 0 to 1.
    - `gravity_power` (0): the pull along `gravity_dir`. Without it a style hangs at rest as it was modelled; with it
      hair hangs down when the head tips, and sinks at rest too.
    - `hit_radius` (0.02 m, or what there is room for at rest): how far the joints keep from colliders. Give the bound
      `strands`, and it reaches as far towards the body as the cards around the joint do, up to 0.06 m.

    `limits` keeps joints from bending far: `{"kind": "cone", "angle": 30}` lets them go 30 degrees to all sides,
    `"hinge"` to the front and back only. `"angle": [25, 50]` goes from root to tip. One for all, one for each joint,
    or a mapping by the names of chains.

    `center` names a joint whose own motion does not make the chains swing. `base` holds springs and colliders to add
    these to, first of the hair, then of a skirt, and each part keeps to its own colliders. Without anything the value
    is empty, for a first `base`.

    Give the `skeleton` in its rest pose: the names are checked against it, the report has `rest_shift_m`, how far each
    chain moves from its modelled shape as soon as the springs work, and a warning says why.

    >>> from kata.algorithms.rig import append_chains, spring_bones
    >>> s = append_chains(chains=[[("root", [0, 1, 0]), ("c0", [0, 0.9, 0]), ("c1", [0.1, 0.7, 0])]])
    >>> sb, rep = spring_bones(s, chains={"strand": ["c0", "c1"]}, stiffness_force=(1.2, 0.4), center="root")
    >>> round(rep["rest_shift_m"]["strand"], 6), [j["stiffness"] for j in sb.value["springs"][0]["joints"]]
    (0.0, [1.2, 0.4])
    """
    if chains is None and center is not None:
        message = "center can only be set when building springs from chains"
        raise ValueError(message)
    worlds = None if skeleton is None else dict(zip(skeleton.names, _world_matrices(skeleton), strict=True))
    around = None if strands is None else _points_of_joints(strands)
    sb = spring_kernel.merge_spring_bones(
        chains=chains.value if isinstance(chains, Data) else chains,
        base_spring_bones=None if base is None else _unwrap_plain_mapping(base, "base"),
        colliders=None if colliders is None else _unwrap_plain_mapping(colliders, "colliders"),
        collider_groups=collider_groups,
        stiffness_force=stiffness_force,
        drag_force=drag_force,
        gravity_power=gravity_power,
        gravity_dir=gravity_dir,
        hit_radius=hit_radius,
        limits=limits,
        center=center,
        worlds=worlds,
        around=around,
    )
    report: dict[str, Any] = {
        "springs": len(sb["springs"]),
        "spring_joints": sum(len(s.get("joints", ())) for s in sb["springs"]),
        "colliders": len(sb["colliders"]),
        "collider_groups": sorted(sb["collider_groups"]),
        "warnings": [],
    }
    if skeleton is not None and worlds is not None:
        _validate_spring_bones_against_skeleton(skeleton, sb)
        if sb["springs"]:
            _, settled = native.spring_settle(_columns(skeleton), sb, {})
            report["rest_shift_m"] = settled["displacement_m"]
            report["warnings"] = _rest_warnings(settled["displacement_m"], spring_kernel.pushed_at_rest(sb, worlds))
    return Data(sb), report


@register(id="rig_refit")
def rig_refit(skeleton: Skeleton, *, anchors: Mapping[str, Anchor], **refs: Geometry) -> Skeleton:
    """Fit a skeleton to another body: put each joint at the landmarks, centers or lines where it belongs.

    All anchors are resolved before any joint moves. Joints that are not named stay where they are in the model.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> rig_refit(s, anchors={"a": {"point": [1, 0, 0]}}).joint["translation"].tolist()
    [[1.0, 0.0, 0.0]]
    """
    rest = _world_matrices(skeleton)[:, :3, 3]
    pivots = dict(zip(skeleton.names, rest, strict=True))
    shifts = np.zeros_like(rest)
    for name, spec in anchors.items():
        i = skin_kernel.joint_index(skeleton.names, name)
        shifts[i] = _anchor(spec, refs, pivots) - rest[i]
    return _updated(skeleton, native.refit(_columns(skeleton), shifts))


@register(id="prune_joints")
def prune_joints(skeleton: Skeleton, *, keep: Sequence[str]) -> Skeleton:
    """Remove unused bones: keep only the named joints, where they are in the model.

    Keep named joints in hierarchy order while preserving model-space frames.

    >>> from kata.algorithms.rig import append_chains
    >>> prune_joints(append_chains(chains=[[("a", [0, 0, 0])]]), keep=[]).names
    ()
    """
    out = packing.to_skeleton(native.prune(_columns(skeleton), keep))
    rows = [skeleton.names.index(name) for name in out.names]
    joint = dict(out.joint)
    if "inherit_scale" in skeleton.joint:
        joint["inherit_scale"] = skeleton.joint["inherit_scale"][rows]
    if "follow" in skeleton.joint:
        indices = {old: new for new, old in enumerate(rows)}
        joint["follow"] = [indices.get(i, -1) for i in skeleton.joint["follow"][rows]]
    return Skeleton(out.names, joint)


@register(id="rename_joints")
def rename_joints(skeleton: Skeleton, *, names: Mapping[str, str]) -> Skeleton:
    """Rename bones to match an engine, VRM or Mixamo, without changing anything else.

    >>> from kata.algorithms.rig import append_chains
    >>> rename_joints(append_chains(chains=[[("a", [0, 0, 0])]]), names={"a": "b"}).names
    ('b',)
    """
    renamed = tuple(names.get(n, n) for n in skeleton.names)
    if names.keys() - set(skeleton.names) or len(set(renamed)) != len(renamed):
        message = "Unknown joint or duplicate joint name"
        raise ValueError(message)
    return Skeleton(renamed, skeleton.joint)


@register(id="retarget")
def retarget(
    geometry: Geometry, source: Skeleton, target: Skeleton, *, joints: Mapping[str, str] | None = None
) -> Geometry:
    """Keep skin weights when the skeleton is simplified or swapped: move them to its joints, by name or a mapping.

    Merge weights onto the nearest mapped ancestor and replace the skin palette.

    Omit joints to match names. An explicit mapping lists all retained source joints
    and their target names. A weighted joint needs a match or a mapped ancestor.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> g = g.replace(point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3}, whole={"joints": ["a"]})
    >>> retarget(g, s, s).whole["joints"]
    ('a',)
    """
    skin = native.retarget(
        geometry.point,
        _columns(source),
        _columns(target),
        geometry.whole["joints"],
        joints,
    )
    return geometry.replace(point=skin, whole={"joints": target.names})


type AxisName = Literal["x", "y", "z"]


class Turn(TypedDict):
    """A turn about an axis (`[x, y, z]` or `"x"`, `"y"`, `"z"`) in degrees, on top of what its parents do."""

    axis: Sequence[float] | AxisName
    degrees: float


class EulerTurn(TypedDict, total=False):
    """Angles in degrees about `x`, `y`, `z` (`R_z * R_y * R_x`, X then Y then Z). Give one or more."""

    x: float
    y: float
    z: float


type Rotation = Turn | Sequence[float]


class Move(TypedDict, total=False):
    """What `transforms` does to a joint: `move` in metres and `rotation`, a `Turn`, XYZ degrees or a quaternion."""

    move: Vec3
    rotation: Rotation
    local: bool
    near: Turn


class Reach(TypedDict, total=False):
    """A chain of two bones that puts its `end` joint `at` a place, its `middle` joint bent toward `pole`."""

    middle: Required[str]
    end: Required[str]
    at: Required[Vec3]
    pole: Required[Vec3]
    normal: Vec3
    orient: Rotation


def _normalize_turns(skeleton: Skeleton, turns: Mapping[str, Any], drivers: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(turns, Mapping):
        message = "turns must map joint names to axis-angle or Euler turns"
        raise TypeError(message)
    normalized: dict[str, Any] = {}
    for name, turn in turns.items():
        if name not in skeleton.names:
            hint = selection.did_you_mean(name, skeleton.names)
            message = f"turns: no joint {name!r} in the skeleton{hint}; it has {list(skeleton.names)}"
            raise ValueError(message)
        if name in drivers:
            message = f"turns: {name!r} is moved by its driver; turn {drivers[name]['source']!r}, which it follows"
            raise ValueError(message)
        normalized[name] = normalize_turn(f"turns[{name!r}]", turn)
    return normalized


def _pose_from_sample(skeleton: Skeleton, sample: Data, *, bake: bool) -> Skeleton:
    if not isinstance(sample.value, Mapping) or "names" not in sample.value or "matrices" not in sample.arrays:
        message = "sample must supply value['names'] and arrays['matrices']"
        raise ValueError(message)
    matrices = skin_kernel.aligned_matrices(
        skeleton.names, skeleton.joint["parent"], sample.value["names"], sample.arrays["matrices"]
    )
    translations, rotations = packing.local_rigid_trs(skeleton, matrices)
    joint = dict(skeleton.joint) | {"translation": translations, "rotation": rotations}
    posed = Skeleton(skeleton.names, joint)
    if bake and skeleton.names:
        return _updated(posed, native.pose_skeleton(_columns(posed), {}, None, None, {}, bake=True))
    return posed


@register(id="pose_skeleton")
def pose_skeleton(  # noqa: PLR0913
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    sample: Data | None = None,
    turns: Mapping[str, Turn | EulerTurn] | None = None,
    space: Literal["model", "local"] = "model",
    transforms: Mapping[str, Move] | None = None,
    targets: Sequence[Reach] | None = None,
    drivers: Data | Settings | None = None,
    bake: bool = False,
    mirror: bool = False,
) -> Skeleton:
    """Pose a character: raise an arm or bend a joint by degrees, reach a target with a hand (IK), or take a pose.

    Pose a skeleton with model or local turns, transforms, reach targets, a rig pose or a fitted sample.

    Give each joint in `turns` an axis and an angle in degrees, such as `{"axis": "x", "degrees": 60}`. The axis
    can be `"x"`, `"y"`, `"z"` or a nonzero direction vector. For Euler angles, give one or more of `x`, `y`, `z`
    in degrees. The rotation applies X, then Y, then Z (`R_z * R_y * R_x`) regardless of key order.

    The default `space="model"` uses the model axes at rest. Use `space="local"` to curl a chain around the
    individual joint axes shown by `joint_frames(skeleton)`. Each parent carries its children along. For example,
    `turns={"finger.01": {"x": 45}, "finger.02": {"x": 60}}` bends both joints around their own X axes in local
    space. With model axes, `mirror=True` turns the joints of the other side alike, by the `.L` and `.R` in names:
    `turns={"upper_arm.L": {"z": 57}}` raises both arms. A joint that has turns of its own keeps them.

    Combine `transforms` for joint movement and rotation (optionally `local=True` per joint) with `targets` to place
    the end of an arm or leg. Each `move` is a displacement in metres. With `local=True`, both `move` and
    `rotation` use the joint's rest axes before its own turn. A `pose` from `eval_pose_driver` supplies these
    transforms for the primary joints and helpers. Twist drivers apply afterwards. Scale changes are unsupported. A
    `sample` reconstructs local rigid joint transforms from relative skinning matrices, preserving rest scale. Use
    `bake=True` to make the pose the new rest.
    See also: `skin.pose_skin`, `pose_rigid`, `joint_frames`.

    >>> from kata.algorithms.rig import append_chains, world_matrices
    >>> s = append_chains(chains=[[("arm", [0, 0, 0]), ("hand", [1, 0, 0])]])
    >>> up = pose_skeleton(s, turns={"arm": {"axis": [0, 0, 1], "degrees": 90}})
    >>> float(world_matrices(up)[1, 1, 3].round(3))
    1.0
    >>> tilted = pose_skeleton(s, turns={"arm": {"z": 90}}, bake=True)
    >>> bent = pose_skeleton(tilted, turns={"arm": {"y": -90}}, space="local")
    >>> float(world_matrices(bent)[1, 2, 3].round(3))
    1.0
    """
    if mirror:
        if turns is None or space != "model":
            message = "mirror takes turns about model axes; give those, or write out both sides"
            raise ValueError(message)
        turns = mesh_mirror.turns_of_both_sides(turns)
    return _pose_skeleton(
        skeleton,
        pose=pose,
        sample=sample,
        turns=turns,
        space=space,
        transforms=transforms,
        targets=targets,
        drivers=drivers,
        bake=bake,
    )


def _plain_moves(transforms: Mapping[str, Settings] | None) -> dict[str, Settings] | None:
    """Transforms whose rotations may be turns, as for `turns`, beside quaternions and angles."""
    if transforms is None:
        return None
    return {
        name: dict(change) | {"rotation": normalize_turn(f"transforms[{name!r}]['rotation']", change["rotation"])}
        if isinstance(change.get("rotation"), Mapping)
        else change
        for name, change in transforms.items()
    }


def _pose_skeleton(  # noqa: PLR0913
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    sample: Data | None = None,
    turns: Mapping[str, Turn | EulerTurn] | None = None,
    space: Literal["model", "local"] = "model",
    transforms: Mapping[str, Move] | None = None,
    targets: Sequence[Reach] | None = None,
    drivers: Data | Settings | None = None,
    bake: bool = False,
) -> Skeleton:
    sources = (pose is not None, sample is not None, turns is not None, transforms is not None or targets is not None)
    if sum(sources) > 1:
        message = "Choose one of pose, sample, turns or transforms and targets"
        raise ValueError(message)
    if space != "model" and turns is None:
        message = "space='local' applies to turns. In transforms, set 'local' to True on each joint"
        raise ValueError(message)
    driven = {} if drivers is None else _unwrap_plain_mapping(drivers, "drivers")
    if driven.get("kind") == pose_driver_kernel.POSE_DRIVER:
        message = "drivers is a pose driver from fit_pose_driver; give what eval_pose_driver makes of it as pose"
        raise ValueError(message)
    if sample is not None:
        if driven:
            message = "pose_skeleton does not support drivers with sample"
            raise ValueError(message)
        return _pose_from_sample(skeleton, sample, bake=bake)
    if pose is not None:
        data = _unwrap_plain_mapping(pose, "pose")
        turns = data.get("joints")
        transforms = data.get("transforms") or None
        if turns and transforms:
            message = "A pose supplies either joints or transforms"
            raise ValueError(message)
    if transforms and any("scale" in transform for transform in transforms.values()):
        message = "pose_skeleton does not support scale transforms"
        raise ValueError(message)
    if transforms and (overlap := sorted(driven.keys() & transforms.keys())):
        message = f"transforms cannot move joints controlled by drivers: {overlap}"
        raise ValueError(message)
    resolved = _normalize_turns(skeleton, {} if turns is None else turns, driven)
    return _updated(
        skeleton,
        native.pose_skeleton(
            _columns(skeleton), resolved, _plain_moves(transforms), targets, driven, bake=bake, space=space
        ),
    )


class Touch(TypedDict, total=False):
    """Where the end of a limb goes, such as a palm on the waist: `{"at": "waist.L", "toward": [1, 0, 0]}`.

    - `at`: a place `[x, y, z]`, or the name of a line, a landmark or a face region of the body in the pose, or a
      selector. Of a line, `toward` takes the point farthest in that direction, and without it the middle counts.
    - `touch`: the part of the hand or foot that lies there, such as the face region `palm.L`. It is laid flat on the
      skin, and `gap_m` keeps it off. Without it the joint itself goes to the place.
    - `along`: where the hand or foot then points, such as `[0, -1, 0]` for fingers that hang down.
    - `pole`: where the elbow or knee points, such as `[1, 0, -1]` for an elbow out and back.
    - `bends`: where it points as the limb begins to bend from the rest, for joints without standard names.
    """

    at: Required[str | Sequence[float] | selection.Row | selection.Selector]
    toward: Sequence[float]
    touch: str | Sequence[int | str] | selection.Selector
    along: Sequence[float]
    pole: Sequence[float]
    gap_m: float
    bends: Sequence[float]


class _Limb(NamedTuple):
    """The joints of a limb, and where they are at rest."""

    rows: tuple[int, int, int]
    rest: NDArray[np.float64]

    def bends(self, names: Sequence[str], given: Sequence[float] | None) -> NDArray[np.float64]:
        """Where the joint in the middle points at rest: as given, as its name says, or where the limb is bent to."""
        start, middle, end = self.rest
        if given is None:
            given = native.protocol()["skeleton"]["limb_bends"].get(names[self.rows[1]])
        if given is not None:
            return np.asarray(given, dtype=np.float64)
        out = limb_kernel.across(middle - start, limb_kernel.unit(end - start))
        if out is None or (middle - start) @ out < _STRAIGHT_SHARE * np.linalg.norm(end - start):
            message = f"{names[self.rows[2]]}: the limb is straight at rest; give bends, where its middle points then"
            raise ValueError(message)
        return out


def _limb(skeleton: Skeleton, name: str) -> _Limb:
    end = skin_kernel.joint_index(skeleton.names, name)
    parents = skeleton.joint["parent"]
    middle = int(parents[end])
    start = int(parents[middle]) if middle >= 0 else -1
    if start < 0 or parents[start] < 0:
        message = f"{name!r} is not the end of a limb: it needs two joints above it that bend, and one that holds them"
        raise ValueError(message)
    rows = (start, middle, end)
    return _Limb(rows, _world_matrices(skeleton)[list(rows), :3, 3].astype(np.float64))


def _below(parents: NDArray[Any], joint: int) -> NDArray[np.bool_]:
    """Which joints a joint carries, itself among them."""
    out = np.arange(len(parents)) == joint
    while True:
        grown = out | ((parents >= 0) & out[parents])
        if np.array_equal(grown, out):
            return np.asarray(out)
        out = grown


def _check_touch(name: str, touch: Any) -> None:
    takes = sorted(Touch.__annotations__)
    if not isinstance(touch, Mapping):
        message = (
            f"reaches[{name!r}] is a mapping with at, such as {{'at': {touch!r}}}; kata.spec('Touch') has the rest"
        )
        raise TypeError(message)
    if "at" not in touch or touch.keys() - Touch.__annotations__.keys():
        message = f"reaches[{name!r}] needs at and takes {takes}, got {sorted(touch)}"
        raise ValueError(message)


def _carried(geometry: Geometry, posed: Skeleton) -> Geometry:
    """A skin whose joints are those of the skeleton, in its pose."""
    matrices = skin_kernel.skin_matrices(packing.from_skeleton(posed), None)
    mesh = native.pose_skin(packing.from_geometry(geometry), matrices, {}, bake=False)
    return packing.to_geometry(mesh, geometry.whole)


class _Place(NamedTuple):
    """A place on the body in a pose, and the way out of the skin there."""

    at: NDArray[np.float64]
    out: NDArray[np.float64]


def _place(body: Geometry, touch: Touch, own: NDArray[np.bool_], name: str) -> _Place:
    """Where a limb goes, on the skin that is not its `own`."""
    at, places = touch["at"], body.point["position"].astype(np.float64)
    if isinstance(at, str | Mapping):
        ids = selection.point_ids(body, at, label=f"{name}: at", allow_face_regions=True)
        rows, _ = selection.lookup_ids(body.point["id"], ids, allow_empty=False)
        spot = places[rows].mean(axis=0)
        if "toward" in touch:
            spot = places[rows][np.argmax(places[rows] @ np.asarray(touch["toward"], dtype=np.float64))]
    else:
        spot = np.asarray(at, dtype=np.float64)
        if "touch" not in touch:
            return _Place(spot, np.zeros(_AXES))
    triangles = packing.triangles(body)
    others = np.flatnonzero(~own[triangles].any(axis=1))
    if not len(others):
        message = f"{name}: the skin belongs to this limb alone, so there is nothing of the body to touch"
        raise ValueError(message)
    hit = native.closest_points(packing.surface(body), spot[None].astype(np.float32), others)
    corner = places[triangles[int(hit["triangle"][0])]]
    out = limb_kernel.unit(np.cross(corner[1] - corner[0], corner[2] - corner[0]))
    return _Place(np.asarray(hit["point"][0], dtype=np.float64) if isinstance(at, str | Mapping) else spot, out)


@query(id="reach_turns")
def reach_turns(  # noqa: PLR0913
    skeleton: Skeleton,
    geometry: Geometry,
    *,
    reaches: Mapping[str, Touch],
    turns: Mapping[str, Turn | EulerTurn] | None = None,
    drivers: Data | Settings | None = None,
    mirror: bool = False,
) -> tuple[dict[str, Turn | EulerTurn], dict[str, Any]]:
    """Put a hand or a foot on a place, such as hands on hips or crossed arms: get the turns of its limb.

    `kata.reach` does this for a whole character. `geometry` is the skin at rest. `reaches` gives for each hand or foot
    where it goes, as a `Touch`:

        turns, report = rig.reach_turns(
            skeleton, body, reaches={"hand.L": {"at": "waist.L", "toward": [1, 0, 0], "touch": "palm.L"}}
        )

    `turns` is the rest of the pose, such as a bent back or a raised collarbone. Places on the body are those in this
    pose, after the limbs named before. The result has all turns together, in degrees about the axes of the model. Give
    it to `kata.posed`, or change a turn first. `mirror=True` does both sides alike.

    `report["limbs"]` has for each hand or foot how far it stays from its place (`short_m`), and how far the elbow or
    knee bends (`bend_deg`). `skin.limb_crossings` tells what then passes into the body.
    """
    found = dict(turns or {})
    wanted = dict(reaches)
    if mirror:
        found = mesh_mirror.turns_of_both_sides(found) if found else found
        mesh_mirror.need_sides(wanted)
        wanted = {mesh_mirror.swap_side_name(k): _touch_of_other_side(v) for k, v in wanted.items()} | wanted
    joints, weights = _resolve_skinned_arrays(geometry, skeleton)
    working = geometry.replace(point={"skin_joint": joints, "skin_weight": weights}, whole={"joints": skeleton.names})
    rest = _world_matrices(skeleton).astype(np.float64)
    parents = skeleton.joint["parent"]
    limbs: dict[str, dict[str, Any]] = {}
    for name, touch in wanted.items():
        _check_touch(name, touch)
        limb = _limb(skeleton, name)
        start, middle, end = limb.rows
        for row in limb.rows:
            found.pop(skeleton.names[row], None)
        own = (weights * _below(parents, start)[joints]).sum(axis=1) > _HALF
        posed = _pose_skeleton(skeleton, turns=found, drivers=drivers)
        worlds = _world_matrices(posed).astype(np.float64)
        place = _place(_carried(working, posed), touch, own, name)
        goal, hand = place.at, None
        if "touch" in touch:
            forearm = worlds[end, :3, 3] - worlds[middle, :3, 3]
            hand, arm = _laid(geometry, skeleton, touch, place, (name, end, forearm))
            goal = place.at + place.out * touch.get("gap_m", 0.0) - arm
        held = worlds[parents[start], :3, :3] @ rest[parents[start], :3, :3].T
        bends = limb.bends(skeleton.names, touch.get("bends"))
        pole = np.asarray(touch["pole"], dtype=np.float64) if "pole" in touch else held @ bends
        if limb_kernel.across(pole, goal - worlds[start, :3, 3]) is None:
            message = f"{name}: pole points along the limb, so it does not tell where the joint in the middle goes"
            raise ValueError(message)
        target: Reach = {
            "middle": skeleton.names[middle],
            "end": name,
            "at": goal.tolist(),
            "pole": (worlds[start, :3, 3] + pole).tolist(),
            "normal": (held @ np.cross(bends, limb.rest[1] - limb.rest[0])).tolist(),
        }
        bent = _world_matrices(_pose_skeleton(posed, targets=[target])).astype(np.float64)
        for row in (start, middle):
            whole = bent[row, :3, :3] @ rest[row, :3, :3].T
            found[skeleton.names[row]] = _as_turn(held.T @ whole)
            held = whole
        if hand is not None:
            found[name] = _as_turn(held.T @ hand)
        bones = np.diff(bent[list(limb.rows), :3, 3], axis=0)
        cos = limb_kernel.unit(bones[0]) @ limb_kernel.unit(bones[1])
        limbs[name] = {
            "at": goal.tolist(),
            "short_m": float(np.linalg.norm(bent[end, :3, 3] - goal)),
            "bend_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))),
        }
    far = {name: each["short_m"] for name, each in limbs.items() if each["short_m"] > _REST_SHIFT_M}
    report: dict[str, Any] = {"limbs": limbs}
    if far:
        told = ", ".join(f"{name} by {short * 100:.0f} cm" for name, short in far.items())
        report["warnings"] = [
            f"out of reach: {told}; move the place, or bend the back or raise the collarbone in turns"
        ]
    return found, report


@query(id="turns_from")
def turns_from(
    rest: Skeleton, skeleton: Skeleton, *, turns: Mapping[str, Turn | EulerTurn], drivers: Data | Settings | None = None
) -> dict[str, Turn]:
    """Make the same pose look right on a copy with another rest, such as an exported VRM file, which rests in a T.

    `turns` count from `rest`, the skeleton they were made for. The result counts from the rest of `skeleton`, and puts
    each joint the same way. `kata.posed(..., rest=...)` does this by itself. Joints that only `skeleton` has go with
    their parents. `drivers` are those of `skeleton`: what they move is left out.

    >>> from kata.algorithms.rig import append_chains, pose_skeleton
    >>> down = append_chains(chains=[[("arm", [0, 0, 0]), ("hand", [0, -1, 0])]])
    >>> level = pose_skeleton(down, turns={"arm": {"z": 90}}, bake=True)
    >>> round(turns_from(down, level, turns={"arm": {"z": 120}})["arm"]["degrees"])
    30
    """
    wanted = _world_matrices(_pose_skeleton(rest, turns=turns))[:, :3, :3].astype(np.float64)
    here = _world_matrices(skeleton)[:, :3, :3].astype(np.float64)
    driven = {} if drivers is None else _unwrap_plain_mapping(drivers, "drivers")
    parents, there = skeleton.joint["parent"], {name: row for row, name in enumerate(rest.names)}
    whole: dict[int, NDArray[np.float64]] = {-1: np.eye(3)}
    found: dict[str, Turn] = {}

    def carried(row: int) -> NDArray[np.float64]:
        if row not in whole:
            held, name = carried(int(parents[row])), skeleton.names[row]
            whole[row] = held
            if name in there and name not in driven:
                whole[row] = wanted[there[name]] @ np.linalg.inv(here[row])
                turn = _as_turn(held.T @ whole[row])
                if turn["degrees"] > _NO_TURN_DEG:
                    found[name] = turn
        return whole[row]

    for row in range(len(skeleton.names)):
        carried(row)
    return found


def _as_turn(matrix: NDArray[np.float64]) -> Turn:
    """A rotation as an axis and degrees."""
    way = pose_driver_kernel.quat_log(rotation_quaternion(matrix))
    angle = float(np.linalg.norm(way))
    return {"axis": (way / angle).tolist() if angle > 0 else [1.0, 0.0, 0.0], "degrees": math.degrees(angle)}


def _touch_of_other_side(touch: Touch) -> Touch:
    """What a limb of the other side does alike."""
    directions = {"toward", "along", "pole", "bends"} | (set() if isinstance(touch["at"], str | Mapping) else {"at"})
    out: dict[str, Any] = {}
    for key, value in touch.items():
        out[key] = [-value[0], *value[1:]] if key in directions else mesh_mirror.swap_sides(value)  # type: ignore[index]
    return out  # type: ignore[return-value]


def _laid(
    geometry: Geometry,
    skeleton: Skeleton,
    touch: Touch,
    place: _Place,
    hand: tuple[str, int, NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """How a hand turns to lie flat at a place, and the way from its joint to the middle of what touches there."""
    name, end, forearm = hand
    places = geometry.point["position"].astype(np.float64)
    ids = selection.point_ids(geometry, touch["touch"], label=f"{name}: touch", allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], ids, allow_empty=False)
    triangles = packing.triangles(geometry)
    flat = triangles[np.isin(triangles, rows).all(axis=1)]
    if not len(flat):
        message = f"{name}: touch needs faces, such as the face region of a palm or a sole"
        raise ValueError(message)
    at = places[flat]
    face = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])
    out = limb_kernel.unit(face.sum(axis=0))
    middle = np.average(at.mean(axis=1), axis=0, weights=np.linalg.norm(face, axis=1))
    middle = middle + out * ((places[rows] - middle) @ out).max()
    joint = _world_matrices(skeleton)[:, :3, 3].astype(np.float64)
    on = joint[skeleton.joint["parent"] == end]
    length = limb_kernel.unit((on.mean(axis=0) if len(on) else middle) - joint[end])
    along = np.asarray(touch["along"], dtype=np.float64) if "along" in touch else forearm
    turn = limb_kernel.turn_between((out, length), (-place.out, along))
    return turn, turn @ (middle - joint[end])


@register(id="pose_rigid", live=("skeleton",), parallel=True)
def pose_rigid(geometry: Geometry, skeleton: Skeleton, *, joint: str, rest: Skeleton | None = None) -> Geometry:
    """Move a prop or another hard part along with a bone, where it has no weights.

    Move a rigid geometry from a rest frame or the joint's bind frame.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> pose_rigid(g, s, joint="a").point["position"].shape
    (3, 3)
    """
    i = skin_kernel.joint_index(skeleton.names, joint)
    inverse = (
        skeleton.joint["inverse_bind"][i]
        if rest is None
        else np.linalg.inv(_world_matrices(rest)[skin_kernel.joint_index(rest.names, joint, label="rest skeleton")])
    )
    m = _world_matrices(skeleton)[i] @ inverse
    return move.by_matrix(geometry, m[:3, :3], m[:3, 3])


def _sample_local_trs(
    skeleton: Skeleton,
    sample: Data | Skeleton,
    label: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(sample, Data):
        if "matrices" in sample.arrays:
            sample = _pose_from_sample(skeleton, sample, bake=False)
        elif isinstance(sample.value, Mapping) and sample.value.keys() & {"joints", "transforms", "morphs"}:
            sample = _pose_skeleton(skeleton, pose=sample)
        else:
            message = f"{label} must carry skin sample matrices or pose joints, transforms or morphs"
            raise ValueError(message)
    if not isinstance(sample, Skeleton):
        message = f"{label} must be a Data or Skeleton, got {type(sample).__name__}"
        raise TypeError(message)
    if not skeleton.names:
        return np.empty((0, _AXES)), np.empty((0, _MAT_SIZE))
    index = {name: i for i, name in enumerate(sample.names)}
    if missing := set(skeleton.names) - index.keys():
        message = f"{label} is missing joint(s) {sorted(missing)}"
        raise ValueError(message)
    order = [index[name] for name in skeleton.names]
    if not np.array_equal(sample.joint["scale"][order], skeleton.joint["scale"]):
        message = f"{label} changes joint scale, which pose drivers do not support"
        raise ValueError(message)
    return (
        np.asarray(sample.joint["translation"], dtype=np.float64)[order],
        np.asarray(sample.joint["rotation"], dtype=np.float64)[order],
    )


def _sample_columns(samples: Sequence[str], rows: Mapping[str, Mapping[str, float]], label: str) -> set[str]:
    if unknown := sorted(set(rows) - set(samples)):
        message = f"{label} references unknown sample(s) {unknown}, samples are {list(samples)}"
        raise ValueError(message)
    columns = set()
    for sample, row in rows.items():
        if not isinstance(row, Mapping):
            message = f"{label}[{sample!r}] must map names to numbers"
            raise TypeError(message)
        for name in row:
            if not isinstance(name, str) or not name:
                message = f"{label} needs nonempty names"
                raise ValueError(message)
            columns.add(name)
    return columns


def _sample_pose_morphs(sample: Data | Skeleton) -> dict[str, float]:
    if not isinstance(sample, Data) or not isinstance(sample.value, Mapping):
        return {}
    found: dict[str, float] = {}
    for bind in sample.value.get("morphs", ()):
        name = str(bind["morph"])
        found[name] = found.get(name, 0.0) + real(bind["weight"], f"weight of {name!r}")
    return found


def _parse_morph_targets(
    resolved_samples: Mapping[str, Data | Skeleton],
    morphs: Sequence[str],
    morph_weights: Mapping[str, Mapping[str, float]] | None,
) -> tuple[list[str], NDArray[np.float64]]:
    sample_names = list(resolved_samples)
    weights = morph_weights or {}
    explicit_morphs = _sample_columns(sample_names, weights, "morph_weights")
    morph_list = list(morphs) or sorted(explicit_morphs)
    if len(set(morph_list)) != len(morph_list):
        message = "morphs must contain unique names"
        raise ValueError(message)
    if not morph_list:
        return [], np.zeros((len(sample_names), 0), dtype=np.float64)
    pose_morphs = {s_name: _sample_pose_morphs(sample) for s_name, sample in resolved_samples.items()}
    known = explicit_morphs | {m for row in pose_morphs.values() for m in row} | set(sample_names)
    if missing := [m for m in morph_list if m not in known]:
        message = (
            f"morph(s) {missing} do not match any sample name, pose morph entry, or morph_weights entry; "
            f"samples are {sample_names}"
        )
        raise ValueError(message)
    table = np.zeros((len(sample_names), len(morph_list)), dtype=np.float64)
    for i, name in enumerate(sample_names):
        row = pose_morphs[name]
        row.update(weights.get(name, {}))
        table[i] = [row.get(morph, float(name == morph)) for morph in morph_list]
    return morph_list, table


def _validate_driver_joints(
    skeleton: Skeleton,
    driver_joints: Sequence[str],
    driven_joints: Sequence[str],
) -> tuple[list[str], list[int], list[str], list[int]]:
    driver_list, driven_list = list(driver_joints), list(driven_joints)
    if len(set(driver_list)) != len(driver_list):
        message = "driver_joints must contain unique joint names"
        raise ValueError(message)
    if len(set(driven_list)) != len(driven_list):
        message = "driven_joints must contain unique joint names"
        raise ValueError(message)
    if overlap := sorted(set(driver_list) & set(driven_list)):
        message = f"driver_joints and driven_joints must be disjoint; overlap: {overlap}"
        raise ValueError(message)
    driver_idx = [skin_kernel.joint_index(skeleton.names, name) for name in driver_list]
    driven_idx = [skin_kernel.joint_index(skeleton.names, name) for name in driven_list]
    return driver_list, driver_idx, driven_list, driven_idx


def _lengths(skeleton: Skeleton, joints: Sequence[int]) -> NDArray[np.float64]:
    """The way each joint leads to its children, of length one, in its own frame."""
    parents, offsets = skeleton.joint["parent"], skeleton.joint["translation"].astype(np.float64)
    ways = []
    for joint in joints:
        on = offsets[parents == joint]
        way = on.mean(axis=0) if len(on) else np.zeros(_AXES)
        if not (size := float(np.linalg.norm(way))) > 0:
            message = f"roll=False needs a joint that leads somewhere, and {skeleton.names[joint]!r} has no child away"
            raise ValueError(message)
        ways.append(way / size)
    return np.array(ways, dtype=np.float64)


@register(id="fit_pose_driver")
def fit_pose_driver(  # noqa: PLR0913
    skeleton: Skeleton,
    *,
    driver_joints: Sequence[str],
    driven_joints: Sequence[str] = (),
    morphs: Sequence[str] = (),
    samples: Mapping[str, Data | Skeleton] | None = None,
    scalar_controls: Mapping[str, Mapping[str, Finite]] | None = None,
    morph_weights: Mapping[str, Mapping[str, Finite]] | None = None,
    kernel: Literal["wendland", "thin_plate", "multiquadric"] = "wendland",
    radius: Positive | None = None,
    regularization: NonNegative = 1e-4,
    clamp_morphs: bool = True,
    roll: bool = True,
    **named_samples: Data | Skeleton,
) -> tuple[Data, dict[str, Any]]:
    """Change the shape as a joint bends, such as a thicker thigh: morphs and helper bones driven by the pose.

    Fit a pose-space RBF driver over scattered training poses and optional scalar controls.

    The driver learns local movement and rotation for `driven_joints` and weights for `morphs`.
    It uses rest-relative rotation vectors in radians for `driver_joints` and optional
    `scalar_controls={sample: {control: value}}`. Use scalar controls to distinguish samples with the same
    rotations. Missing controls default to zero. The rest pose stays pinned even with regularization.

    With `roll=False` only the way each driver joint points counts, and not how far it is turned about its own length.
    A shoulder needs this, or its shapes fade as soon as the arm rolls.

    A morph has weight one in the sample of the same name and zero elsewhere. Pose morph bindings override
    these defaults, and `morph_weights={sample: {morph: weight}}` takes precedence over both. Evaluation
    clamps weights to [0, 1] by default. The report includes training and leave-one-out errors.

    Samples may be passed as `samples={name: value, ...}` or as keyword slot inputs in a recipe.
    Each sample may be a skin sample `Data` (from `skin.fit_bone_transforms` or `skin.skin_sample`),
    a posed `Skeleton` (from `pose_skeleton`), or a pose `Data`.

    >>> from kata.algorithms.rig import append_chains, fit_pose_driver, pose_skeleton
    >>> s = append_chains(chains=[[("root", [0, 0, 0]), ("hinge", [1, 0, 0]), ("helper", [1, 0.2, 0])]])
    >>> bent = pose_skeleton(s, turns={"hinge": {"axis": [0, 0, 1], "degrees": 90}})
    >>> drv, rep = fit_pose_driver(s, driver_joints=["hinge"], driven_joints=["helper"], samples={"bend": bent})
    >>> rep["training_error"]["rest_rotation_deg"] == 0.0
    True
    """
    if samples is not None and named_samples:
        message = "pass either samples={...} or keyword samples, not both"
        raise ValueError(message)
    return _fit_pose_driver(
        skeleton,
        dict(samples) if samples is not None else dict(named_samples),
        driver_joints=driver_joints,
        driven_joints=driven_joints,
        morphs=morphs,
        scalar_controls=scalar_controls,
        morph_weights=morph_weights,
        kernel=kernel,
        radius=radius,
        regularization=regularization,
        clamp_morphs=clamp_morphs,
        roll=roll,
    )


def _fit_pose_driver(  # noqa: PLR0913
    skeleton: Skeleton,
    resolved_samples: Mapping[str, Data | Skeleton],
    *,
    driver_joints: Sequence[str],
    driven_joints: Sequence[str] = (),
    morphs: Sequence[str] = (),
    scalar_controls: Mapping[str, Mapping[str, Finite]] | None = None,
    morph_weights: Mapping[str, Mapping[str, Finite]] | None = None,
    kernel: Literal["wendland", "thin_plate", "multiquadric"] = "wendland",
    radius: float | None = None,
    regularization: float = 1e-4,
    clamp_morphs: bool = True,
    roll: bool = True,
) -> tuple[Data, dict[str, Any]]:
    if not resolved_samples:
        message = "fit_pose_driver needs at least one training sample"
        raise ValueError(message)
    driver_list, driver_idx, driven_list, driven_idx = _validate_driver_joints(skeleton, driver_joints, driven_joints)
    sample_names = list(resolved_samples)
    control_rows = scalar_controls or {}
    control_names = sorted(_sample_columns(sample_names, control_rows, "scalar_controls"))
    control_table = np.asarray(
        [[control_rows.get(name, {}).get(key, 0.0) for key in control_names] for name in sample_names], dtype=np.float64
    )
    if not driver_list and not control_names:
        message = "provide at least one driver joint or scalar control"
        raise ValueError(message)
    morph_list, morph_table = _parse_morph_targets(resolved_samples, morphs, morph_weights)
    if not driven_list and not morph_list:
        message = "provide at least one driven joint or morph"
        raise ValueError(message)

    rest_trans_all, rest_rots_all = _sample_local_trs(skeleton, skeleton, "rest")
    rest_driver_rots = rest_rots_all[driver_idx]
    rest_driven_trans = rest_trans_all[driven_idx]
    rest_driven_rots = rest_rots_all[driven_idx]

    axes = None if roll else _lengths(skeleton, driver_idx)
    feat_rows: list[NDArray[np.float64]] = []
    target_rows: list[NDArray[np.float64]] = []
    for row_idx, (s_name, sample) in enumerate(resolved_samples.items()):
        s_trans, s_rots = _sample_local_trs(skeleton, sample, label=f"sample {s_name!r}")
        feat_rows.append(
            pose_driver_kernel.encode_driver_feature(rest_driver_rots, s_rots[driver_idx], control_table[row_idx], axes)
        )
        target_rows.append(
            pose_driver_kernel.encode_driven_target(
                rest_driven_trans, rest_driven_rots, s_trans[driven_idx], s_rots[driven_idx], morph_table[row_idx]
            )
        )
    fit_inputs = pose_driver_kernel.DriverFitInputs(
        sample_names=tuple(sample_names),
        features=np.stack(feat_rows, axis=0),
        targets=np.stack(target_rows, axis=0),
        rest_trans=rest_driven_trans,
        rest_rots=rest_driven_rots,
        driven_joints=tuple(driven_list),
        morphs=tuple(morph_list),
    )
    fit_opts = pose_driver_kernel.RbfOptions(
        kernel=kernel,
        radius=radius,
        regularization=regularization,
        clamp_morphs=clamp_morphs,
    )
    fitted, center_names, metrics = pose_driver_kernel.fit_driver(fit_inputs, fit_opts)
    settings = {
        "driver_joints": driver_list,
        "driven_joints": driven_list,
        "morphs": morph_list,
        "controls": control_names,
        "kernel": fitted.kernel,
        "radius": fitted.radius,
        "regularization": fitted.regularization,
    }
    driver_data = Data(
        {
            **settings,
            "kind": "pose_driver",
            "wendland_exp": fitted.wendland_exp,
            "clamp_morphs": fitted.clamp_morphs,
            "sample_names": center_names,
            "roll": roll,
        },
        {
            "centers": fitted.centers,
            "weights": fitted.weights,
            "poly_basis": fitted.poly_basis,
            "poly_coeffs": fitted.poly_coeffs,
        },
    )
    report = {**settings, "samples": sample_names, "warnings": [], **metrics}
    return driver_data, report


def _around(skeleton: Skeleton, limb: str, place: NDArray[np.float64]) -> float:
    """Where a place lies round a limb that hangs down: degrees from its front, outwards."""
    worlds = _world_matrices(skeleton)[:, :3, 3].astype(np.float64)
    pivot = worlds[skin_kernel.joint_index(skeleton.names, limb)]
    parent = worlds[skeleton.joint["parent"][skeleton.names.index(limb)]]
    side = 1.0 if pivot[0] >= parent[0] else -1.0
    return math.degrees(math.atan2(side * (place[0] - pivot[0]), place[2] - pivot[2]))


@register(id="follow_driver")
def follow_driver(
    skeleton: Skeleton,
    *,
    chains: Data | Settings,
    limbs: Sequence[str],
    ways: Mapping[str, Sequence[UnitInterval]] | None = None,
    amount: NonNegative = 1.0,
) -> tuple[Data, dict[str, Any]]:
    """Make a skirt or a coat go along with the legs, so that a raised knee or sitting down does not go through it.

    Each chain that `sheet_chains(follow=...)` hung near `limbs` turns with them by a share, which depends on where the
    chain is and on the way the limb goes: in front it goes up with the thigh and stays when the leg goes back, behind
    it is the other way round. Springs then add the swing on top. Call it once for each leg, `limbs=["thigh.L"]`, and if
    a chain hangs in the middle once for both, `limbs=["thigh.L", "thigh.R"]`, which takes the larger of the two.

    `ways` replaces the shares of a way: `{"up": [...]}` with one for each place in `report["places"]`, which are
    degrees from the front of the limb, outwards. `report["ways"]` has those in use. `amount` times all of them.

    The value is a pose driver like those of `fit_pose_driver`. Any slot will do: `kata.posed` finds it. Files have no
    place for one. There each chain takes one share for all ways, that of a raised thigh, and the export tells so.

    >>> from kata.algorithms.rig import append_chains, follow_driver, pose_skeleton, sheet_chains
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("pelvis", [0, 1, 0]), ("thigh.L", [0.1, 0.9, 0]), ("shin.L", [0.1, 0.5, 0])]])
    >>> panel = Geometry.polygons([[0, 1, 0.1], [0.2, 1, 0.1], [0.2, 0.6, 0.1], [0, 0.6, 0.1]], [0, 3, 2, 1], 4)
    >>> out, _ = sheet_chains(panel, s, parent="pelvis", chains=1, root_loop=[0, 1], follow=["thigh.L"])
    >>> driver, report = follow_driver(out["skeleton"], chains=out["chains"], limbs=["thigh.L"])
    >>> report["chains"]["L"]["up"]
    0.88
    """
    rows = strand_kernel.rows(chains.value if isinstance(chains, Data) else chains)
    table = follow_kernel.table(ways)
    worlds = _world_matrices(skeleton)[:, :3, 3].astype(np.float64)
    mine = {name: row for name, row in rows.items() if list(row.get("limbs", ())) == list(limbs)}
    report: dict[str, Any] = {
        "chains": {},
        "places": list(follow_kernel.PLACES),
        "ways": {name: list(way[2]) for name, way in table.items()},
        "warnings": [],
    }
    if not mine:
        return Data({}), report
    share: dict[tuple[str, str, str], float] = {}
    for name, row in mine.items():
        place = np.mean([worlds[skeleton.names.index(joint)] for joint in row["joints"]], axis=0)
        for limb in limbs:
            around = _around(skeleton, limb, place)
            for way, (_, _, at) in table.items():
                share[name, limb, way] = min(amount * follow_kernel.shares(at, around), 1.0)
        report["chains"][name] = {way: round(max(share[name, limb, way] for limb in limbs), 2) for way in table}
    poses: dict[str, dict[str, Any]] = {}
    for way, (forward, outward, _) in table.items():
        moves = [(limb,) for limb in limbs] + ([tuple(limbs)] if len(limbs) > 1 else [])
        for moved in moves:
            turns: dict[str, Any] = {}
            for limb in moved:
                pivot = worlds[skeleton.names.index(limb)][0]
                parent = worlds[skeleton.joint["parent"][skeleton.names.index(limb)]][0]
                axis = follow_kernel.turn(forward, outward, 1.0 if pivot >= parent else -1.0)
                degrees = float(np.linalg.norm(axis))
                turns[limb] = {"axis": (axis / degrees).tolist(), "degrees": degrees}
            for name, row in mine.items():
                lead = max(moved, key=lambda limb, name=name, way=way: share[name, limb, way])
                turns[row["follow"]] = turns[lead] | {"degrees": turns[lead]["degrees"] * share[name, lead, way]}
            poses[f"{way}.{'.'.join(moved)}"] = turns
    driven = [row["follow"] for row in mine.values()]
    samples = {name: _pose_skeleton(skeleton, turns=turns) for name, turns in poses.items()}
    driver, fitted = _fit_pose_driver(
        skeleton, samples, driver_joints=list(limbs), driven_joints=driven, kernel="thin_plate", roll=False
    )
    one = {
        row["follow"]: {"source": limbs[0], "weight": share[name, limbs[0], follow_kernel.ONE_WAY], "roll": None}
        for name, row in mine.items()
    }
    report["training_error"] = fitted["training_error"]
    return Data(dict(driver.value) | {"constraints": one}, driver.arrays), report


def _unpack_pose_driver(driver: Data) -> tuple[pose_driver_kernel.FittedDriver, Mapping[str, Any]]:
    meta = driver.value if isinstance(driver, Data) else None
    if not isinstance(meta, Mapping) or meta.get("kind") != "pose_driver":
        message = "driver must be a pose driver Data returned by rig.fit_pose_driver"
        raise ValueError(message)
    if not {"driver_joints", "driven_joints", "morphs", "controls", "sample_names"} <= meta.keys():
        message = "incomplete pose driver, supply the Data returned by rig.fit_pose_driver"
        raise ValueError(message)
    try:
        fitted = pose_driver_kernel.FittedDriver(
            kernel=meta["kernel"],
            radius=meta["radius"],
            regularization=meta["regularization"],
            wendland_exp=meta["wendland_exp"],
            clamp_morphs=meta["clamp_morphs"],
            centers=driver.arrays["centers"],
            weights=driver.arrays["weights"],
            poly_basis=driver.arrays["poly_basis"],
            poly_coeffs=driver.arrays["poly_coeffs"],
        )
    except KeyError as error:
        message = f"pose driver is missing {error}"
        raise ValueError(message) from error
    return fitted, meta


def _driver_input(
    skeleton: Skeleton,
    pose: Data | Skeleton | None,
    turns: Mapping[str, Turn | EulerTurn] | None,
    space: Literal["model", "local"],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if turns is not None or space != "model":
        pose = _pose_skeleton(skeleton, turns=turns, space=space)
    return _sample_local_trs(skeleton, skeleton if pose is None else pose, "pose")


@register(id="eval_pose_driver")
def eval_pose_driver(  # noqa: PLR0913
    skeleton: Skeleton,
    driver: Data,
    *,
    turns: Mapping[str, Turn | EulerTurn] | None = None,
    space: Literal["model", "local"] = "model",
    pose: Data | Skeleton | None = None,
    controls: Mapping[str, Finite] | None = None,
    clamp_morphs: bool | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Get what a pose driver from `fit_pose_driver` does in a pose: helper joint transforms and morph weights.

    Evaluate a fitted pose driver at arbitrary `turns` or `pose` and scalar `controls`.

    Use axis-angle or XYZ Euler `turns` in the same `space` as `pose_skeleton`. Alternatively, give a posed
    skeleton, skin sample or pose as `pose`. The returned pose stores one mapping of rest-relative `transforms`.
    Pass `pose_data` directly into `pose_skeleton(skeleton, pose=pose_data)`
    to apply both primary turns and driven rigid helper transforms, and into `skin.pose_skin(..., pose=pose_data)`
    or `kata.posed(..., pose=pose_data)` to apply driven morph weights. The report includes nearest training
    sample distance, convex-hull distance, and a warning whenever querying outside the training convex hull.

    >>> from kata.algorithms.rig import append_chains, eval_pose_driver, fit_pose_driver, pose_skeleton
    >>> s = append_chains(chains=[[("root", [0, 0, 0]), ("hinge", [1, 0, 0]), ("helper", [1, 0.2, 0])]])
    >>> bent = pose_skeleton(s, turns={"hinge": {"axis": [0, 0, 1], "degrees": 90}})
    >>> drv, _ = fit_pose_driver(s, driver_joints=["hinge"], driven_joints=["helper"], samples={"bend": bent})
    >>> evaluated, rep = eval_pose_driver(s, drv, turns={"hinge": {"axis": [0, 0, 1], "degrees": 45}})
    >>> rep["extrapolating"], "hinge" in evaluated.value["transforms"]
    (False, True)
    """
    if turns is not None and pose is not None:
        message = "Choose turns or pose, not both"
        raise ValueError(message)
    fitted, meta = _unpack_pose_driver(driver)
    driver_joints, driven_joints = meta["driver_joints"], meta["driven_joints"]
    morph_names, control_names = meta["morphs"], meta["controls"]
    driver_idx = [skin_kernel.joint_index(skeleton.names, name) for name in driver_joints]
    driven_idx = [skin_kernel.joint_index(skeleton.names, name) for name in driven_joints]

    given_controls = controls or {}
    if unknown := sorted(set(given_controls) - set(control_names)):
        message = f"unknown control(s) {unknown}; driver controls are {control_names}"
        raise ValueError(message)
    control_vals = np.array(
        [given_controls.get(name, 0.0) for name in control_names],
        dtype=np.float64,
    )
    if isinstance(turns, Mapping) and (overlap := sorted(set(turns) & set(driven_joints))):
        message = f"turns cannot directly drive driven joint(s) {overlap}"
        raise ValueError(message)
    rest_t, rest_q = _sample_local_trs(skeleton, skeleton, "rest")
    translations, rotations = _driver_input(skeleton, pose, turns, space)
    axes = None if meta.get("roll", True) else _lengths(skeleton, driver_idx)
    query_feat = pose_driver_kernel.encode_driver_feature(rest_q[driver_idx], rotations[driver_idx], control_vals, axes)
    raw_target = pose_driver_kernel.eval_rbf(fitted, query_feat)
    translations[driven_idx], rotations[driven_idx], pred_morphs = pose_driver_kernel.decode_driven_outputs(
        raw_target,
        rest_t[driven_idx],
        rest_q[driven_idx],
        clamp_morphs=fitted.clamp_morphs if clamp_morphs is None else clamp_morphs,
    )
    transforms = pose_driver_kernel.diff_transforms(
        _columns(skeleton),
        translations,
        rotations,
        native.world_matrices,
    )
    base_morphs = (
        [b for b in pose.value.get("morphs", ()) if b["morph"] not in morph_names] if isinstance(pose, Data) else []
    )
    driven_morph_binds = [
        {"morph": name, "weight": float(w)}
        for name, w in zip(morph_names, pred_morphs, strict=True)
        if abs(float(w)) > _MORPH_ACTIVE_EPS
    ]
    out_morphs = [*base_morphs, *driven_morph_binds]
    prox = pose_driver_kernel.query_proximity(fitted.centers, meta["sample_names"], query_feat)
    warnings = []
    if prox.extrapolating:
        warnings.append(
            f"Query lies outside the training convex hull (distance {prox.hull_distance:.4f}, "
            f"nearest sample {prox.nearest_sample!r} at {prox.nearest_distance:.4f}). "
            "Add training samples spanning this pose for interpolation."
        )
    pose_data = Data(
        {
            "name": "pose_driver",
            "transforms": transforms,
            "morphs": out_morphs,
            "controls": {name: float(val) for name, val in zip(control_names, control_vals, strict=True)},
        }
    )
    report: dict[str, Any] = {
        "nearest_sample": prox.nearest_sample,
        "nearest_distance": prox.nearest_distance,
        "hull_distance": prox.hull_distance,
        "extrapolating": prox.extrapolating,
        "driven_joints": list(driven_joints),
        "morph_weights": {name: float(w) for name, w in zip(morph_names, pred_morphs, strict=True)},
        "warnings": warnings,
    }
    return pose_data, report


def _resolve_skinned_arrays(geometry: Geometry, skeleton: Skeleton) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    if "skin_joint" not in geometry.point or "skin_weight" not in geometry.point:
        message = "propose_helpers requires skinned geometry with point['skin_joint'] and point['skin_weight']"
        raise ValueError(message)
    joints, weights = skin_kernel.skin_rows(
        geometry.point["id"], geometry.point["skin_joint"], geometry.point["skin_weight"]
    )
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        skin_kernel.validate_unique_palette(local_names)
        joints = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
    else:
        cleaned = skin_kernel.clean_unpaletted_joints(joints, weights, len(skeleton.names))
        if cleaned is not None:
            joints = cleaned
    return joints, weights


def _stack_helper_samples(
    geometry: Geometry,
    skeleton: Skeleton,
    samples: Mapping[str, Data],
    weighted_joints: set[int],
) -> tuple[tuple[str, ...], NDArray[np.float64], NDArray[np.float64]]:
    mats_list = []
    pos_list = []
    inherit = set(range(len(skeleton.names))) - weighted_joints
    for name, sample in samples.items():
        if (
            not isinstance(sample, Data)
            or not isinstance(sample.value, Mapping)
            or "names" not in sample.value
            or not {"matrices", "id", "position"} <= sample.arrays.keys()
        ):
            message = f"sample {name!r} needs joint names, matrices, id and position from skin_sample"
            raise ValueError(message)
        ids, positions = sample.arrays["id"], sample.arrays["position"]
        if positions.shape != (len(ids), _AXES) or not np.isfinite(positions).all():
            message = f"sample {name!r} needs one finite position per point ID"
            raise ValueError(message)
        order = skin_kernel.order_by_id(geometry.point["id"], ids, packing.rows_by_id(ids))
        mats_list.append(
            skin_kernel.aligned_matrices(
                skeleton.names,
                skeleton.joint["parent"],
                sample.value["names"],
                sample.arrays["matrices"],
                inherit=inherit,
            )
        )
        pos_list.append(positions[order])
    return tuple(samples), np.stack(mats_list, dtype=np.float64), np.stack(pos_list, dtype=np.float64)


@register(id="propose_helpers")
def propose_helpers(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    max_helpers: PositiveInt = 4,
    min_error_m: NonNegative = 0.002,
    symmetry_axis: Literal["x", "y", "z"] | None = "x",
    region: str | None = None,
    **samples: Data,
) -> tuple[Skeleton, dict[str, Any]]:
    """Suggest and add extra helper bones where bending looks bad, as at an elbow, knee or hip.

    Propose and append helper joints where linear blend skinning residuals exceed `min_error_m`.

    Evaluates current LBS vertex error across all `samples`, clusters error peaks above `min_error_m`
    via farthest-point seeding (symmetrized across `symmetry_axis` when set, naming
    `helper.<parent>.<k>.L`/`.R` or `helper.<parent>.<k>`), parents each helper under its cluster's
    dominant existing skinned joint at the error-weighted centroid, and returns the extended
    `Skeleton` ready for `skin.extend_joints` and `skin.fit_bone_transforms`.

    >>> from kata.algorithms.rig import append_chains, propose_helpers
    >>> from kata.algorithms.skin import bind_rigid, skin_sample
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("root", [0, 0, 0])]])
    >>> g = bind_rigid(Geometry.polygons([[0, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 1, 2]), s, joint="root")
    >>> moved = g.replace(point={"position": g.point["position"] + [0, 0, 0.05]})
    >>> _, rep = propose_helpers(g, s, max_helpers=1, min_error_m=0.01, symmetry_axis=None, load=skin_sample(moved, s))
    >>> [entry["name"] for entry in rep["added"]]
    ['helper.root.0']
    """
    if not samples:
        message = "propose_helpers needs at least one skin_sample Data"
        raise ValueError(message)
    skin_joint, skin_weight = _resolve_skinned_arrays(geometry, skeleton)
    region_mask = None
    if region is not None:
        region_mask = selection.region_point_mask(geometry, region)
        if not bool(region_mask.any()):
            message = f"region {region!r} has no vertices"
            raise ValueError(message)
    weighted_joints = {int(j) for j in np.unique(skin_joint[skin_weight > 0.0])}
    sample_names, frames_mats, frames_pos = _stack_helper_samples(geometry, skeleton, samples, weighted_joints)
    edges = (
        skin_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])
        if packing.has_faces(geometry)
        else (np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp))
    )
    cluster_inputs = helper_kernel.HelperClusterInputs(
        rest_pos=np.asarray(geometry.point["position"], dtype=np.float64),
        skin_joint=skin_joint,
        skin_weight=skin_weight,
        joint_names=skeleton.names,
        sample_names=sample_names,
        frames_mats=frames_mats,
        frames_pos=frames_pos,
        edges=edges,
        region_mask=region_mask,
    )
    proposals, summary = helper_kernel.propose_helper_clusters(
        cluster_inputs,
        max_helpers=int(max_helpers),
        min_error_m=min_error_m,
        symmetry_axis=symmetry_axis,
    )
    extended = skeleton
    added: list[dict[str, Any]] = []
    for prop in proposals:
        extended = _append_chains(extended, parent=prop.parent, chains=[[(prop.name, list(prop.pivot))]])
        added.append(
            {
                "name": prop.name,
                "parent": prop.parent,
                "pivot": list(prop.pivot),
                "peak_error_m": prop.peak_error_m,
                "vertex_count": prop.vertex_count,
            }
        )
    return extended, {"added": added, **summary}
