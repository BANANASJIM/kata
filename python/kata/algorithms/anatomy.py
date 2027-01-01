"""Measure a body or head, and give an imported character standard names."""

from collections.abc import Iterator, Mapping
from typing import Any

from kata.core import packing
from kata.core.algorithm import query
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native


def _anchors(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if {"face", "part", "barycentric"} <= value.keys():
            yield value
        else:
            for child in value.values():
                yield from _anchors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _anchors(child)


@query(id="anatomy")
def anatomy(  # noqa: PLR0913
    parts: Mapping[str, Geometry],
    *,
    standard: Mapping[str, Any],
    target: str = "head",
    skeleton: Skeleton | None = None,
    expressions: Data | None = None,
    hints: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure a body or head, as how long its legs are for its height: landmarks, proportions, sections, girths.

    Read landmarks, curves, sections and anthropometric measurements on the supplied parts in rest space.

    Pass `target="head"` for face extraction or `target="body"` for body anthropometrics (neck-to-ankle height N,
    Leg/N, ShJ/N, WHR, HipW/N, bust projection, torso and limb circumferences, A-pose arm angle, and open-loop
    cuff metrics). Supply `skeleton` (or `hints={"joints": ...}`) to anchor joint-based body measurements.

    >>> standard = {"schema": 1, "targets": {}, "scale": "", "overlay": {}}
    >>> try:
    ...     anatomy({}, standard=standard)
    ... except ValueError as error:
    ...     print(str(error).strip())
    no target head; targets:
    """
    surfaces = {path.removeprefix("part/"): g for path, g in parts.items()}
    meshes = {path: packing.marked_mesh(g) for path, g in surfaces.items()}
    morphs = {path: mesh["morphs"] for path, mesh in meshes.items()}
    merged_hints: dict[str, Any] = dict(hints or {})
    if skeleton is not None:
        world = native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3].astype(float).tolist()
        skel_joints = dict(zip(skeleton.names, world, strict=True))
        merged_hints["joints"] = {**skel_joints, **dict(merged_hints.get("joints") or {})}
    report = native.anatomy_extract(
        meshes,
        standard,
        target,
        packing.morph_bindings(expressions.value, morphs) if expressions else {},
        merged_hints,
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for anchor in _anchors(report):
        grouped.setdefault(anchor["part"], []).append(anchor)
    for path, anchors in grouped.items():
        packing.polygon_anchors(surfaces[path], anchors)
    return report


@query(id="annotate")
def annotate(
    parts: Mapping[str, Geometry],
    skeleton: Skeleton | None = None,
    mapping: Data | None = None,
    *,
    source: str | None = None,
    rest: bool = True,
) -> tuple[dict[str, Geometry | Skeleton | Data], dict[str, Any]]:
    """Prepare an imported character: standard names for its joints, parts, landmarks and expressions.

    Standardize imported parts and return external-read keys plus the annotation report.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]])
    >>> values, report = annotate({"part/mesh": g}, rest=False)
    >>> "mapping" in values
    True
    """
    original = {path.removeprefix("part/"): g for path, g in parts.items()}
    out = native.annotate(
        {path: packing.marked_mesh(g) for path, g in original.items()},
        packing.from_skeleton(skeleton) if skeleton else None,
        mapping.value if mapping else {},
        source,
        rest=rest,
    )
    report = out["report"]
    binds = out["mapping"].pop("expressions", {})
    values: dict[str, Geometry | Skeleton | Data] = {
        "mapping": Data(out["mapping"]),
        "expression": Data(packing.expression_poses(binds, "part/")),
    }
    if out["skeleton"] is not None:
        values["skeleton"] = packing.to_skeleton(out["skeleton"])
    for row in report["parts"]:
        path = row["path"]
        values[f"part/{path}"] = packing.marked_geometry(out["parts"][path], original[row["from"]].whole)
    return values, report
