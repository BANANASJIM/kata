"""Read anatomy and standardize imported parts."""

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
def anatomy(
    parts: Mapping[str, Geometry],
    *,
    standard: Mapping[str, Any],
    target: str = "head",
    expressions: Data | None = None,
    hints: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read landmarks, curves and measurements on the supplied parts in rest space.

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
    report = native.anatomy_extract(
        meshes,
        standard,
        target,
        packing.morph_bindings(expressions.value, morphs) if expressions else {},
        hints or {},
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
    """Standardize imported parts and return external-read keys plus the annotation report.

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
