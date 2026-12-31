"""Restore an input part's numbering from the face order retained through a weld."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables


def numbering(mesh: MeshTables) -> dict[str, Any]:
    """One incident corner locates a point even when welding changed its row and ID."""
    used, first = np.unique(mesh.corner["point"], return_index=True)
    return {
        "points": mesh.point["id"][used].tolist(),
        "faces": mesh.face["id"].tolist(),
        "sizes": mesh.face["size"].tolist(),
        "first": first.tolist(),
    }


def ordered_points(corners: NDArray[Any], first: NDArray[Any]) -> NDArray[np.intp]:
    """Check that the recorded corners still locate each point exactly once."""
    _, found = np.unique(corners, return_index=True)
    if not np.array_equal(np.sort(first), np.sort(found)):
        message = "part topology changed since the weld. Extract by region to keep the current IDs"
        raise ValueError(message)
    return np.asarray(corners[first], dtype=np.intp)


def restore(tables: dict[str, Any], record: Mapping[str, Any], report: dict[str, Any]) -> None:
    """Permute the surviving point columns together, including both kinds of point references."""
    point, face, whole = tables["point"], tables["face"], tables["whole"]
    if not np.array_equal(face["size"], record["sizes"]):
        message = "part faces changed since the weld. Extract by region to keep the current IDs"
        raise ValueError(message)
    rows = ordered_points(tables["corner"]["point"], np.asarray(record["first"], dtype=np.intp))
    remap = np.argsort(rows).astype(np.uint32)
    for element in ("corner", "edge"):
        if "point" in tables[element]:
            tables[element]["point"] = remap[tables[element]["point"]]
    tables["point"] = {name: column[rows] for name, column in point.items()}
    report["source_point_ids"] = tables["point"]["id"].tolist()
    report["source_face_ids"] = face["id"].tolist()
    tables["point"]["id"] = np.asarray(record["points"], dtype=np.uint64)
    face["id"] = np.asarray(record["faces"], dtype=np.uint64)
    if marks := whole.get("landmarks"):
        ids = dict(zip(report["source_face_ids"], record["faces"], strict=True))
        whole["landmarks"] = {key: {**m, "face": ids[m["face"]]} for key, m in marks.items()}
    _restore_regions(tables, record)


def _restore_regions(tables: dict[str, Any], record: Mapping[str, Any]) -> None:
    """Remove what this weld and the other parts brought, so that parts can be attached again under the same names."""
    whole = tables["whole"]
    foreign = {name for other in whole["part_ids"].values() for name in other["regions"]}
    for name in foreign.difference(record["regions"]):
        tables["edge"].pop(name, None)
        tables["face"].pop(name, None)
    for new, old in record.get("renamed", {}).items():
        for element in ("edge", "face"):
            if new in tables[element]:
                tables[element][old] = tables[element].pop(new)
    tags = record["tags"]
    for name in whole.pop("part_tags"):
        if name not in tags:
            tables["face"].pop(f"region/{name}", None)
    records = whole.pop("part_ids")
    if tags:
        whole["part_tags"] = tags
        if inherited := {name: records[name] for name in tags if name in records}:
            whole["part_ids"] = inherited
