"""Swept strands, such as cards of hair: their rings, the lines through their middles, and their chains."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = Path("assets/hair.json")
_HAIR_FILE = (_ROOT if (_ROOT / _CONFIG).is_file() else _ROOT.parent) / _CONFIG
CONFIG = json.loads(_HAIR_FILE.read_text(encoding="utf-8"))
ROW = json.loads(_HAIR_FILE.with_name("row_defaults.json").read_text(encoding="utf-8"))

# Points of one ring have the same place along their strand, but for what is lost in storing and mixing it.
_SAME_PLACE = 1e-6
# The regions of every card for its two walls, which name no strand.
SIDES = frozenset({"inner", "outer"})


# Most corners of the outline of an end, as `curve_cut` holds it.
CUT_CORNERS = 6
_PAIR = 2


def outline(cut: Any) -> list[list[float]]:
    """The corners of the outline of an end, from left to right as seen from outside."""
    try:
        corners = np.asarray(cut, dtype=np.float64)
    except (TypeError, ValueError):
        corners = np.empty(0)
    if corners.ndim == _PAIR and corners.shape[1] == _PAIR and _PAIR <= len(corners) <= CUT_CORNERS:
        across, along = corners.T
        if across[0] == 0 and across[-1] == 1 and (np.diff(across) > 0).all() and ((along > 0) & (along <= 1)).all():
            return [[float(x), float(y)] for x, y in corners]
    message = (
        f"`cut` takes 2 to {CUT_CORNERS} corners [share of the width, share of the length] from left to right, the "
        "first at width 0, the last at 1 and the lengths above 0 and up to 1, such as [[0, 1], [1, 0.9]] for an end "
        f"cut aslant, not {cut!r}"
    )
    raise ValueError(message)


def outlined(items: Mapping[str, Mapping[str, Any] | None]) -> dict[str, dict[str, Any] | None]:
    """The strips or guides by name, each `cut` checked."""
    out: dict[str, dict[str, Any] | None] = {}
    for name, item in items.items():
        out[name] = None if item is None else dict(item)
        if isinstance(item, Mapping) and item.get("cut") is not None:
            try:
                out[name] = {**item, "cut": outline(item["cut"])}
            except ValueError as error:
                message = f"{name}: {error}"
                raise ValueError(message) from None
    return out


def turned(cut: Sequence[Sequence[float]]) -> list[list[float]]:
    """The outline of an end in a mirror."""
    return [[1 - across, along] for across, along in reversed(cut)]


def structures(
    point: Mapping[str, NDArray[Any]],
    corner: Mapping[str, NDArray[Any]],
    face: Mapping[str, NDArray[Any]],
    edge: Mapping[str, NDArray[Any]],
) -> NDArray[np.int32]:
    """Structure of each point, with -1 for points outside any structure."""
    if "curve_structure" in point:
        return np.asarray(point["curve_structure"], dtype=np.int32)
    result = np.full(len(point["position"]), -1, dtype=np.int32)
    if "curve_structure" in face:
        points, label = corner["point"], np.repeat(face["curve_structure"], face["size"])
    elif "curve_structure" in edge:
        points, label = edge["point"].reshape(-1), np.repeat(edge["curve_structure"], 2)
    else:
        return result
    # A face or an edge outside any structure says nothing about its points.
    known = label >= 0
    result[points[known]] = label[known]
    return result


def structure_masks(
    point: Mapping[str, NDArray[Any]],
    corner: Mapping[str, NDArray[Any]],
    face: Mapping[str, NDArray[Any]],
    edge: Mapping[str, NDArray[Any]],
) -> dict[int, NDArray[np.bool_]]:
    labels = structures(point, corner, face, edge)
    return {int(label): labels == label for label in np.unique(labels) if label >= 0}


class Lines(NamedTuple):
    """Lines through the middles of strands: a point for each ring, and edges that run from root to tip.

    `ring` is the ring of each `member`, a point of the mesh. A point where strands are grown together, as on the crown
    of a canopy, is a member of a ring of each. `width` is how far a ring reaches across.
    """

    ring: NDArray[np.intp]
    member: NDArray[np.intp]
    position: NDArray[np.float32]
    width: NDArray[np.float64]
    edge: NDArray[np.uint32]
    region: dict[str, NDArray[np.bool_]]


def _polygon_edges(corners: NDArray[Any], sizes: NDArray[Any]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The two points of every side of every polygon, and the polygon it belongs to."""
    corners, sizes = np.asarray(corners, dtype=np.intp), np.asarray(sizes, dtype=np.intp)
    first = np.cumsum(sizes) - sizes
    face = np.repeat(np.arange(len(sizes)), sizes)
    here = np.arange(len(corners))
    follow = np.where(here + 1 < (first + sizes)[face], here + 1, first[face])
    return np.stack((corners, corners[follow]), axis=1), face


def _joined(count: int, pairs: NDArray[np.intp]) -> NDArray[np.intp]:
    """A number for each point, the same for all that `pairs` join."""
    label = np.arange(count)
    while True:
        low = label[pairs].min(axis=1)
        if np.array_equal(low, label[pairs[:, 0]]) and np.array_equal(low, label[pairs[:, 1]]):
            return np.asarray(np.unique(label, return_inverse=True)[1], dtype=np.intp)
        for side in (0, 1):
            np.minimum.at(label, pairs[:, side], low)


def _walls_joined(
    ring: NDArray[np.intp],
    at: NDArray[Any],
    outer: NDArray[np.bool_],
    inner: NDArray[np.bool_],
) -> NDArray[np.intp]:
    """Rings with the two walls of a shell as one: a strand grown into its neighbors on both sides has no rim to join
    them. `at` has the position and the place along the strand of each member, `outer` and `inner` its wall."""
    count = np.bincount(ring)
    middle = np.stack([np.bincount(ring, column) / count for column in at.T], axis=1)
    walls = [np.bincount(ring, mask) > 0 for mask in (outer, inner)]
    alone, beside = np.flatnonzero(walls[1] & ~walls[0]), np.flatnonzero(walls[0] & ~walls[1])
    into = np.arange(len(count))
    for lone in alone:
        near = beside[np.abs(middle[beside, 3] - middle[lone, 3]) <= _SAME_PLACE]
        if len(near):
            into[lone] = near[np.linalg.norm(middle[near, :3] - middle[lone, :3], axis=1).argmin()]
    return np.asarray(np.unique(into[ring], return_inverse=True)[1], dtype=np.intp)


def lines(  # noqa: PLR0913
    position: NDArray[Any],
    along: NDArray[Any],
    corners: NDArray[Any],
    sizes: NDArray[Any],
    *,
    strand: NDArray[Any],
    regions: Mapping[str, NDArray[Any]],
    inner: NDArray[Any] | None = None,
) -> Lines:
    """The lines of strands whose points know how far `along` they lie, 0 to 1. `strand` is the number of each face's
    strand, `regions` are masks of the faces, and `inner` is the mask of the inner wall."""
    owned = np.stack((np.asarray(corners, dtype=np.intp), np.repeat(np.asarray(strand, dtype=np.intp), sizes)), axis=1)
    members, corner = np.unique(owned, axis=0, return_inverse=True)
    member = members[:, 0]
    pairs, face = _polygon_edges(corner.reshape(-1), sizes)
    step = np.diff(along[member[pairs]], axis=1)[:, 0]
    ring = _joined(len(member), pairs[np.abs(step) <= _SAME_PLACE])
    if inner is not None and inner.any():
        wall = np.repeat(np.asarray(inner, dtype=bool), sizes)
        outside, inside = (np.bincount(corner.reshape(-1), mask, len(member)) > 0 for mask in (~wall, wall))
        ring = _walls_joined(ring, np.c_[position[member], along[member]], outside, inside)
    count = np.bincount(ring)[:, None]
    middle = np.stack([np.bincount(ring, position[member, axis]) for axis in range(3)], axis=1) / count
    width = np.zeros(len(middle))
    np.maximum.at(width, ring, 2 * np.linalg.norm(position[member] - middle[ring], axis=1))
    across = ring[pairs[:, 0]] != ring[pairs[:, 1]]
    directed = np.where((step > 0)[:, None], pairs, pairs[:, ::-1])
    edge, which = np.unique(ring[directed[across]], axis=0, return_inverse=True)
    region = {
        name: np.bincount(which.reshape(-1), np.asarray(mask, dtype=bool)[face[across]], len(edge)) > 0
        for name, mask in regions.items()
    }
    return Lines(ring, member, middle.astype(np.float32), width, edge.astype(np.uint32), region)


def sections(made: Lines, position: NDArray[Any]) -> tuple[NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]]:
    """The centre for each point, links to the next ring, and the ring ID that determines its weights.

    So all points of a ring get the same weights. Where strands are grown together a point counts for itself.
    """
    alone = np.bincount(made.member, minlength=len(position))[made.member] == 1
    at = np.array(position, dtype=np.float32)
    rings = np.arange(len(position), dtype=np.uint32) + len(made.position)
    rings[made.member[alone]] = made.ring[alone]
    at[made.member[alone]] = made.position[made.ring[alone]]
    order = np.argsort(made.ring, kind="stable")
    count = np.bincount(made.ring)
    of_ring = np.split(made.member[order], np.cumsum(count)[:-1])
    links = [np.stack(np.meshgrid(*(of_ring[r] for r in pair), indexing="ij"), -1).reshape(-1, 2) for pair in made.edge]
    edges = np.concatenate(links).astype(np.uint32) if links else np.empty((0, 2), np.uint32)
    return at, edges, rings


def rows(chains: Mapping[str, Any] | Sequence[Sequence[str]]) -> dict[str, dict[str, Any]]:
    """The table of chains that `rig.cluster_chains` makes, or lists of joints read as one."""
    if isinstance(chains, str | bytes | bytearray) or not isinstance(chains, Mapping | Sequence):
        message = "chains must be the table of rig.cluster_chains, a mapping of names to joints or a list of such lists"
        raise TypeError(message)
    named = chains.items() if isinstance(chains, Mapping) else ((f"chain_{k}", row) for k, row in enumerate(chains))
    table: dict[str, dict[str, Any]] = {}
    for name, row in named:
        if isinstance(row, Mapping) and "joints" not in row:
            message = (
                f"chain {name!r} has no joints but {sorted(row)}: this is not the table of chains. rig.cluster_chains "
                "returns it as `chains` beside the skeleton; its report only tells about them"
            )
            raise ValueError(message)
        joints = row["joints"] if isinstance(row, Mapping) else row
        if isinstance(joints, str | bytes | bytearray) or not isinstance(joints, Sequence):
            message = f"chain {name!r} must be a sequence of joint names, got {type(joints).__name__}"
            raise TypeError(message)
        table[str(name)] = {**(row if isinstance(row, Mapping) else {}), "joints": [str(joint) for joint in joints]}
    return table
