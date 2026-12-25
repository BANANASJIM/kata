"""Making one geometry follow others."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict

from kata.core import packing
from kata.core.algorithm import register
from kata.core.value import Data, Geometry
from kata.kernels import native


class BindConnectionSpec(TypedDict, total=False):
    """One driven-to-support attachment group inside `connect.bind`."""

    id: Required[str]
    support: Required[str]
    point_ids: Required[Sequence[int]]
    kind: Literal["stick", "pivot", "slide"]
    weight: float | Sequence[float]
    morphs: Sequence[str] | Mapping[str, Any]


class BindMeetSpec(TypedDict, total=False):
    """Post-placement seam closure between two ordered stable point-ID lines."""

    id: str
    a: Required[Sequence[int]]
    b: Required[Sequence[int]]
    at: float
    gap_m: float
    fade_m: float
    morph: str | None


class BindPolicySpec(TypedDict, total=False):
    """Whole-geometry response policy for `connect.bind`."""

    mode: Literal["soft", "rigid", "rigid_per_shell", "translate"]
    primary: str | None
    meets: Sequence[BindMeetSpec]
    fixed: Sequence[int]
    group_attr: str | None
    scale_mode: Literal["none", "uniform"]


class BindCoverSpec(TypedDict, total=False):
    """Surface coverage capture settings for `connect.bind`."""

    supports: Required[Sequence[str]]
    reach_m: Required[float]
    fat_m: float
    point_ids: Sequence[int] | None
    fixed: Sequence[int]
    patches: Mapping[str, Mapping[str, Any]]
    smooth: int
    details: bool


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
        connections = []
    if connections is None:
        ids = [int(point) for point in driven.point["id"]]
        connections = [{"id": name, "support": name, "point_ids": ids} for name in supports]
    spec = {"connections": connections, "policy": policy or {}, "cover": cover}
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
        cover,
    )
    return packing.to_geometry(moved, driven.whole), report
