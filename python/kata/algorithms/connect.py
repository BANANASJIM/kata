"""Fasten parts to others and carry them along: muscles on bones, buttons on a shirt."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import register
from kata.core.arguments import UNIT, Finite, NonNegative, NonNegativeInt, Positive, UnitInterval
from kata.core.value import Data, Geometry
from kata.kernels import native
from kata.kernels.mesh.meet import sources_before_meet
from kata.kernels.mesh.topology import polygon_adjacency

_ORDERED_CONNECTION_KEYS = ("support_ids", "bary", "positions_m")
_MEET_TIE_EPS = 1e-9
_MIN_MEET_POINTS = 2


class BindConnectionSpec(TypedDict, total=False):
    """One driven-to-support attachment group inside `connect.bind`."""

    id: Required[str]
    support: Required[str]
    point_ids: Required[str | Sequence[int | str]]
    kind: Literal["stick", "pivot", "slide"]
    weight: Annotated[float | Sequence[float], UNIT]
    morphs: Sequence[str] | Mapping[str, Any]
    support_ids: Sequence[Sequence[int]] | NDArray[np.uint64] | None
    bary: Sequence[Sequence[float]] | NDArray[np.floating[Any]] | None
    positions_m: Sequence[Sequence[float]] | NDArray[np.floating[Any]] | None
    keep_offset: bool


class BindMeetSpec(TypedDict, total=False):
    """Post-placement seam closure between two ordered stable point-ID lines."""

    id: str
    a: Required[str | Sequence[int | str]]
    b: Required[str | Sequence[int | str]]
    at: UnitInterval
    gap_m: Finite
    fade_m: NonNegative
    morph: str | None


class BindPolicySpec(TypedDict, total=False):
    """Whole-geometry response policy for `connect.bind`."""

    mode: Literal["soft", "rigid", "rigid_per_shell", "translate"]
    primary: str | None
    meets: Sequence[BindMeetSpec]
    fixed: str | Sequence[int | str]
    group_attr: str | None
    scale_mode: Literal["none", "uniform"]


class BindCoverSpec(TypedDict, total=False):
    """Surface coverage capture settings for `connect.bind`."""

    supports: Required[Sequence[str]]
    reach_m: Required[Positive]
    fat_m: NonNegative
    point_ids: str | Sequence[int | str] | None
    fixed: str | Sequence[int | str]
    patches: Mapping[str, Mapping[str, Any]]
    smooth: NonNegativeInt
    details: bool


def _is_value_sequence(raw: Any) -> bool:
    return isinstance(raw, Sequence | np.ndarray) and not isinstance(raw, str | bytes | bytearray)


def _guard_ordered_connection_fields(resolved: Mapping[str, Any], raw_ids: Any, label: str) -> None:
    if not selection.has_names(raw_ids):
        return
    for key in _ORDERED_CONNECTION_KEYS:
        if resolved.get(key) is not None:
            message = (
                f"{label}: a name does not say in which order its points come, so {key!r} cannot be paired with "
                f"{raw_ids!r}; pass explicit ordered point_ids"
            )
            raise ValueError(message)


def _resolve_connection(driven: Geometry, entry: Any, idx: int) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    resolved = dict(entry)
    if "point_ids" not in resolved:
        return resolved
    raw_ids = resolved["point_ids"]
    label = f"connections[{idx}]['point_ids']"
    _guard_ordered_connection_fields(resolved, raw_ids, label)
    weight = resolved.get("weight")
    if _is_value_sequence(weight):
        ids, expanded_w = selection.point_ids_of(driven, raw_ids, weight, label=label, allow_face_regions=True)
        resolved["point_ids"] = ids
        resolved["weight"] = expanded_w.tolist() if isinstance(expanded_w, np.ndarray) else expanded_w
    else:
        resolved["point_ids"] = selection.point_ids(driven, raw_ids, label=label, allow_face_regions=True)
    morphs = resolved.get("morphs")
    if isinstance(morphs, Mapping):
        resolved_morphs = dict(morphs)
        for m_name, m_val in morphs.items():
            if _is_value_sequence(m_val):
                _, expanded_m = selection.point_ids_of(
                    driven,
                    raw_ids,
                    m_val,
                    label=f"connections[{idx}]['morphs'][{m_name!r}]",
                    allow_face_regions=True,
                )
                resolved_morphs[m_name] = expanded_m.tolist() if isinstance(expanded_m, np.ndarray) else expanded_m
        resolved["morphs"] = resolved_morphs
    return resolved


def _resolve_meet_side(driven: Geometry, raw: Any, label: str) -> tuple[Any, bool]:
    if not selection.has_names(raw):
        return raw, False
    ids, closed = selection.chain_ids(driven, raw, label=label)
    if closed:
        message = (
            f"{label}: meet lines must be open chains, but {raw!r} is a closed loop; "
            "list explicit ordered point IDs or split the loop"
        )
        raise ValueError(message)
    return ids, True


def _line_endpoints(driven: Geometry, ids: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    if not _is_value_sequence(ids) or len(ids) < _MIN_MEET_POINTS:
        return None
    ends = (ids[0], ids[-1])
    if any(isinstance(pid, bool | np.bool_) or not isinstance(pid, int | np.integer) or int(pid) < 0 for pid in ends):
        return None
    rows, found = selection.match_ids(driven.point["id"], [int(ends[0]), int(ends[1])])
    if not bool(found.all()):
        return None
    pos = np.asarray(driven.point["position"], dtype=np.float64)
    return pos[rows[0]], pos[rows[1]]


def _align_meet_directions(
    driven: Geometry,
    item: dict[str, Any],
    *,
    a_named: bool,
    b_named: bool,
    idx: int,
) -> None:
    if not (a_named or b_named) or "a" not in item or "b" not in item:
        return
    ends_a = _line_endpoints(driven, item["a"])
    ends_b = _line_endpoints(driven, item["b"])
    if ends_a is None or ends_b is None:
        return
    a0, a1 = ends_a
    b0, b1 = ends_b
    same = float(np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1))
    flipped = float(np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0))
    if abs(same - flipped) <= _MEET_TIE_EPS * max(1.0, same, flipped):
        message = (
            f"policy['meets'][{idx}]: cannot infer whether named lines 'a' and 'b' run in the same direction "
            f"(endpoint distance sum is tied at {same:.6g} m); pass explicit ordered point IDs"
        )
        raise ValueError(message)
    if flipped < same:
        side = "b" if b_named else "a"
        item[side] = list(reversed(item[side]))


def _resolve_meet(driven: Geometry, meet: Any, idx: int) -> Any:
    if not isinstance(meet, Mapping):
        return meet
    item = dict(meet)
    a_named = False
    b_named = False
    if "a" in item:
        item["a"], a_named = _resolve_meet_side(driven, item["a"], f"policy['meets'][{idx}]['a']")
    if "b" in item:
        item["b"], b_named = _resolve_meet_side(driven, item["b"], f"policy['meets'][{idx}]['b']")
    _align_meet_directions(driven, item, a_named=a_named, b_named=b_named, idx=idx)
    return item


def _resolve_policy(driven: Geometry, policy: Any) -> Any:
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        return policy
    resolved = dict(policy)
    if "fixed" in resolved and resolved["fixed"] is not None:
        resolved["fixed"] = selection.point_ids(
            driven, resolved["fixed"], label="policy['fixed']", allow_face_regions=True
        )
    meets = resolved.get("meets")
    if isinstance(meets, Sequence) and not isinstance(meets, str | bytes | bytearray):
        resolved["meets"] = [_resolve_meet(driven, meet, idx) for idx, meet in enumerate(meets)]
    return resolved


def _resolve_cover(driven: Geometry, cover: Any) -> Any:
    if cover is None or not isinstance(cover, Mapping):
        return cover
    resolved = dict(cover)
    if "point_ids" in resolved and resolved["point_ids"] is not None:
        resolved["point_ids"] = selection.point_ids(
            driven, resolved["point_ids"], label="cover['point_ids']", allow_face_regions=True
        )
    if "fixed" in resolved and resolved["fixed"] is not None:
        resolved["fixed"] = selection.point_ids(
            driven, resolved["fixed"], label="cover['fixed']", allow_face_regions=True
        )
    return resolved


@register(id="bind")
def bind(
    driven: Geometry,
    *,
    connections: Sequence[BindConnectionSpec | Mapping[str, Any]] | None = None,
    policy: BindPolicySpec | Mapping[str, Any] | None = None,
    cover: BindCoverSpec | Mapping[str, Any] | None = None,
    **supports: Geometry,
) -> Data:
    """Fasten a part to what it sits on, as a muscle to bones or a button to a shirt, for `follow` to carry it along.

    Capture how `driven` sits on its supports; `follow` reads the binding. Each support goes by a name.

    `connections` is a list, each {id, support: a support's name, point_ids: stable IDs of driven points,
    kind: stick (default) | pivot | slide, weight: 0 to 1 or one per point, morphs}. A stick point keeps its
    place on its triangle; a pivot follows where its place moves without turning with it; a slide keeps its
    distance to the surface and is free along it. Without cover, omitted links stick all points to each support.
    Each captured point has an `anchor` with the support's stable polygon `face_id` for `mesh.locate` and
    `barycentric` weights on `triangle_row` in the support's full fan table at bind time. Sliding references
    also use that row at capture. Replay finds the three corners by their stable point IDs in `keys`.

    `policy` is {mode: soft (default) | rigid | rigid_per_shell | translate, primary: a connection id,
    meets: [{id, a, b, at, gap_m, fade_m}], group_attr, scale_mode}: how the whole geometry answers, and lines
    of its own points to bring together afterwards. In soft mode policy.fixed pins the listed stable point IDs.
    In rigid_per_shell mode each connected shell (or integer group from `group_attr`) solves an independent
    orthonormal SO(3) rigid frame; `scale_mode="none"|"uniform"` applies to `rigid` and `rigid_per_shell`:
    with `uniform` a part grows with its support, and its distance from it too, as hair on a head that was scaled.
    `cover` is {supports: [names], reach_m, ...}: points within reach of those surfaces stay on them.

    >>> from kata.core.value import Geometry
    >>> mesh = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> capture = bind(mesh, base=mesh, cover={"supports":["base"], "reach_m":0.1})
    >>> len(capture.value["connections"])
    0
    """
    if connections is None and cover is not None:
        resolved_connections: list[Any] = []
    elif connections is None:
        ids = [int(point) for point in driven.point["id"]]
        resolved_connections = [{"id": name, "support": name, "point_ids": ids} for name in supports]
    else:
        resolved_connections = [_resolve_connection(driven, entry, idx) for idx, entry in enumerate(connections)]
    spec = {
        "connections": resolved_connections,
        "policy": _resolve_policy(driven, policy),
        "cover": _resolve_cover(driven, cover),
    }
    meshes = {name: packing.from_geometry(support) for name, support in supports.items()}
    return Data(native.connect_bind(packing.from_geometry(driven), meshes, spec))


def _rigid_groups(driven: Geometry, name: str) -> dict[int, int]:
    mesh = packing.from_geometry(driven)
    column = mesh["attributes"][name]
    ids = mesh["point_ids"]
    groups = column["values"].ravel()
    if column["level"] == "point":
        return dict(zip(ids.tolist(), groups.tolist(), strict=True))
    # A face group owns a point by majority of incident corners, with ties going to the smaller group.
    votes: dict[int, Counter[int]] = defaultdict(Counter)
    corners = driven.point["id"][driven.corner["point"]]
    for pid, group in zip(corners.tolist(), np.repeat(groups, driven.face["size"]).tolist(), strict=True):
        votes[pid][group] += 1
    return {pid: min(counts, key=lambda group: (-counts[group], group)) for pid, counts in votes.items()}


def _influences(driven: Geometry, policy: Mapping[str, Any], wanted: set[int], pins: set[int]) -> set[int]:
    """Which captured points can carry motion to these outputs under the binding policy."""
    if not wanted or not pins:
        return set()
    ids = driven.point["id"]
    links = packing.triangles(driven) if "size" in driven.face and len(driven.face["size"]) else driven.edge["point"]
    if policy["mode"] in ("translate", "rigid"):
        return pins if wanted.intersection(ids[links].ravel().tolist()) else set()
    if group := policy.get("group_attr"):
        groups = _rigid_groups(driven, group)
        selected = {groups[pid] for pid in wanted if pid in groups}
        return {pid for pid in pins if groups.get(pid) in selected}
    soft = policy["mode"] == "soft"
    fixed = set(policy["fixed"])
    seen = wanted - fixed
    if not seen or (soft and seen <= pins):
        return seen
    neighbors = polygon_adjacency(ids[links].tolist())
    return _connected_points(neighbors, seen, fixed, pins if soft else set()) & pins


def _connected_points(neighbors: Mapping[int, set[int]], seeds: set[int], fixed: set[int], stops: set[int]) -> set[int]:
    """Walk across free points. Fixed points block propagation and attached points end a soft path."""
    seen = set(seeds)
    pending = list(seeds - stops)
    while pending:
        for pid in neighbors.get(pending.pop(), set()) - seen - fixed:
            seen.add(pid)
            if pid not in stops:
                pending.append(pid)
    return seen


def _before_meets(arguments: Mapping[str, Any], report: Mapping[str, Any], wanted: set[int]) -> set[int]:
    """Each meet uses the positions left by earlier ones for both pairing and fade distance."""
    driven = arguments["driven"]
    mesh = packing.from_geometry(driven)
    supports = {
        name: packing.from_geometry(g) for name, g in arguments.items() if name != "driven" and isinstance(g, Geometry)
    }
    cover = _resolve_cover(driven, arguments.get("cover"))
    binding = arguments["binding"].value
    policy = binding["policy"]
    meets = policy["meets"]
    for i in reversed(range(len(meets))):
        if not report["meets"][i]["faded"] and wanted.isdisjoint(meets[i]["a"]) and wanted.isdisjoint(meets[i]["b"]):
            continue
        prefix = {**binding, "policy": {**policy, "meets": meets[:i]}}
        before, _ = native.connect_follow(mesh, supports, prefix, cover)
        wanted = sources_before_meet(before, meets[i], wanted)
    return wanted


def _bound_sources(
    arguments: Mapping[str, Any], report: Mapping[str, Any], rows: Mapping[int, int]
) -> dict[str, set[int]]:
    wanted = set(rows.values())
    sources = {"driven": wanted}
    driven = arguments["driven"]
    binding = arguments["binding"].value
    policy = binding["policy"]
    if policy["meets"]:
        wanted = _before_meets(arguments, report, wanted)
        sources["driven"].update(wanted)
    primary = policy["primary"]
    attached = {pid for group in binding["connections"] for pid, _ in group["points"]}
    covered = _cover_sources(arguments, attached) if binding["cover"] and primary in (None, "cover") else {}
    if policy["mode"] == "soft":
        # Coverage replaces the soft result at free sites after the attachment solve.
        relevant = _influences(driven, policy, wanted - covered.keys(), attached) | (wanted & covered.keys())
    else:
        relevant = _influences(driven, policy, wanted, attached | covered.keys())
    for point in relevant & covered.keys():
        name, corners = covered[point]
        sources.setdefault(name, set()).update(corners)
    for connection in binding["connections"]:
        if primary is not None and connection["id"] != primary:
            continue
        weight = connection.get("weight", 1)
        amounts = dict(weight) if isinstance(weight, Sequence) else {}
        support = sources.setdefault(connection["support"], set())
        for point, sample in connection["points"]:
            if point in relevant and (amounts.get(point, weight) or connection.get("morphs")):
                support.update(sample["keys"])
    return sources


def _cover_sources(arguments: Mapping[str, Any], attached: set[int]) -> dict[int, tuple[str, Sequence[int]]]:
    binding = arguments["binding"].value
    settings, capture = binding["cover"]
    overrides = _resolve_cover(arguments["driven"], arguments.get("cover")) or {}
    fixed = set(overrides.get("fixed", settings["fixed"])) | set(binding["policy"]["fixed"])
    return {
        site["point_id"]: (capture["supports"][site["support"]], site["corners"])
        for site in capture["sites"]
        if site["point_id"] not in attached and site["point_id"] not in fixed
    }


@register(id="follow", live=("supports",), point_sources=_bound_sources)
def follow(
    driven: Geometry, binding: Data, *, cover: Any = None, respect_stiffness: bool = True, **supports: Geometry
) -> tuple[Geometry, dict[str, Any]]:
    """Make a part move with what `bind` fastened it to, once that changed: trim with cloth, hair with the head.

    `driven` is the geometry the binding was captured on, so this step comes right after the bind on the driven
    slot. The supports go by the names the bind gave them and are read live. Morphs of the supports that the
    connections name come along as morphs of `driven`.

    A support may have changed its faces since the bind, as by `inset`, `ring_insert` or an edit elsewhere on it: each
    driven point goes with the three points of the support that it stood on, found by stable ID. A warning counts those
    whose face was cut. It is refused where such a point is gone, and where the support was mirrored: mirror `driven`
    as well instead. Each entry in `attachment.slide_landings` names the current `support`, the stable polygon
    `face_id` on it and the current `triangle_row`. If no triangle touches any of a sliding point's three
    captured corners, bind again on the edited support.

    Override fat_m, patches, fixed, smooth or details in cover to adjust the captured coverage. Fat changes are
    relative to the original binding. In soft mode, `point["stiffness"]` blends harmonic motion toward the
    best rigid transform of each shell (the bind frame for fixed shells) and reduces cover displacement.
    Set `respect_stiffness=False` for full deformation. Rigid placement modes ignore the field.

    >>> from kata.algorithms.connect import bind
    >>> from kata.core.value import Geometry
    >>> mesh = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> capture = bind(mesh, base=mesh)
    >>> raised = mesh.replace(point={"position":mesh.point["position"] + [0,0,1]})
    >>> moved, report = follow(mesh, capture, base=raised)
    >>> float(moved.point["position"][0,2])
    1.0
    """
    moved, report = native.connect_follow(
        packing.from_geometry(driven),
        {name: packing.from_geometry(support) for name, support in supports.items()},
        binding.value,
        _resolve_cover(driven, cover),
        respect_stiffness=respect_stiffness,
    )
    return packing.to_geometry(moved, driven.whole), report
