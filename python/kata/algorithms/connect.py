"""Making one geometry follow others."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict

import numpy as np

from kata.core import packing, selection
from kata.core.algorithm import register
from kata.core.value import Data, Geometry
from kata.kernels import native


class BindConnectionSpec(TypedDict, total=False):
    """One driven-to-support attachment group inside `connect.bind`."""

    id: Required[str]
    support: Required[str]
    point_ids: Required[str | Sequence[int | str]]
    kind: Literal["stick", "pivot", "slide"]
    weight: float | Sequence[float]
    morphs: Sequence[str] | Mapping[str, Any]


class BindMeetSpec(TypedDict, total=False):
    """Post-placement seam closure between two ordered stable point-ID lines."""

    id: str
    a: Required[str | Sequence[int | str]]
    b: Required[str | Sequence[int | str]]
    at: float
    gap_m: float
    fade_m: float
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
    reach_m: Required[float]
    fat_m: float
    point_ids: str | Sequence[int | str] | None
    fixed: str | Sequence[int | str]
    patches: Mapping[str, Mapping[str, Any]]
    smooth: int
    details: bool


def _is_value_sequence(raw: Any) -> bool:
    return isinstance(raw, Sequence | np.ndarray) and not isinstance(raw, str | bytes | bytearray)


def _resolve_connection(driven: Geometry, entry: Any, idx: int) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    resolved = dict(entry)
    if "point_ids" not in resolved:
        return resolved
    raw_ids = resolved["point_ids"]
    label = f"connections[{idx}]['point_ids']"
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


def _resolve_meet(driven: Geometry, meet: Any, idx: int) -> Any:
    if not isinstance(meet, Mapping):
        return meet
    item = dict(meet)
    if "a" in item:
        item["a"] = selection.chain_ids(driven, item["a"], label=f"policy['meets'][{idx}]['a']")[0]
    if "b" in item:
        item["b"] = selection.chain_ids(driven, item["b"], label=f"policy['meets'][{idx}]['b']")[0]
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
    """Capture how `driven` sits on its supports; `follow` reads the binding. Each support goes by a name.

    `connections` is a list, each {id, support: a support's name, point_ids: stable IDs of driven points,
    kind: stick (default) | pivot | slide, weight: 0 to 1 or one per point, morphs}. A stick point keeps its
    place on its triangle; a pivot follows where its place moves without turning with it; a slide keeps its
    distance to the surface and is free along it. Without cover, omitted links stick all points to each support.
    `policy` is {mode: soft (default) | rigid | rigid_per_shell | translate, primary: a connection id,
    meets: [{id, a, b, at, gap_m, fade_m}], group_attr, scale_mode}: how the whole geometry answers, and lines
    of its own points to bring together afterwards. In soft mode policy.fixed pins the listed stable point IDs.
    In rigid_per_shell mode each connected shell (or integer group from `group_attr`) solves an independent
    orthonormal SO(3) rigid frame; `scale_mode="none"|"uniform"` applies to `rigid` and `rigid_per_shell`.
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


@register(id="follow", live=("supports",))
def follow(
    driven: Geometry, binding: Data, *, cover: Any = None, **supports: Geometry
) -> tuple[Geometry, dict[str, Any]]:
    """Carry `driven` with its supports from where the binding captured them.

    `driven` is the geometry the binding was captured on, so this step comes right after the bind on the driven
    slot. The supports go by the names the bind gave them and are read live. Morphs of the supports that the
    connections name come along as morphs of `driven`.

    A support may have changed its faces since the bind, as by `inset`, `ring_insert` or an edit elsewhere on it: each
    driven point goes with the three points of the support that it stood on, found by stable ID. A warning counts those
    whose face was cut. It is refused where such a point is gone, and where the support was mirrored: mirror `driven`
    as well instead.

    Override fat_m, patches, fixed, smooth or details in cover to adjust the captured coverage. Fat changes are
    relative to the original binding.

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
    )
    return packing.to_geometry(moved, driven.whole), report
