"""Making one geometry follow others."""

from typing import Any

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Data, Geometry


@register(id="bind")
def bind(
    driven: Geometry,
    *,
    connections: Any = None,
    policy: Any = None,
    cover: Any = None,
    **supports: Geometry,
) -> Data:
    """Capture how `driven` sits on its supports; `follow` reads the binding. Each support goes by a name.

    `connections` is a list, each {id, support: a support's name, point_ids: stable IDs of driven points,
    kind: stick (default) | pivot | slide, weight: 0 to 1 or one per point, morphs}. A stick point keeps its
    place on its triangle; a pivot follows where its place moves without turning with it; a slide keeps its
    distance to the surface and is free along it. None connects every point to each support, as stick.
    `policy` is {mode: soft (default) | rigid | translate, primary: a connection id, meets: [{id, a, b, at,
    gap_m, fade_m}]}: how the whole geometry answers, and lines of its own points to bring together afterwards.
    `cover` is {supports: [names], reach_m, ...}: points within reach of those surfaces stay on them.
    """
    if connections is None:
        ids = [int(point) for point in driven.point["id"]]
        connections = [{"id": name, "support": name, "point_ids": ids} for name in supports]
    spec = {"connections": connections, "policy": policy or {}, "cover": cover}
    meshes = {name: packing.from_geometry(support) for name, support in supports.items()}
    return Data(native.connect_bind(packing.from_geometry(driven), meshes, spec))


@register(id="follow", live=("supports",))
def follow(driven: Geometry, binding: Data, **supports: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Carry `driven` with its supports from where the binding captured them.

    `driven` is the geometry the binding was captured on, so this step comes right after the bind on the driven
    slot. The supports go by the names the bind gave them and are read live. Morphs of the supports that the
    connections name come along as morphs of `driven`.
    """
    moved, report = native.connect_follow(
        packing.from_geometry(driven),
        {name: packing.from_geometry(support) for name, support in supports.items()},
        binding.value,
    )
    return packing.to_geometry(moved, driven.whole), report
