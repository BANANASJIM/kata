"""Build, seat and transfer motion to surface layers."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Geometry


@register(id="layer_strip")
def layer_strip(driver: Geometry, *, rows: Sequence[Mapping[str, Any]]) -> tuple[Geometry, dict[str, Any]]:
    """Join landmark curves into a UV strip. Each row gives curve, one or per-mark offsets and v.
    The report supplies explicit driver anchors for layer_transfer.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> marks = {f"rim.{i}":dict(face=0,triangle=0,barycentric=b) for i,b in enumerate([[1,0,0],[0,1,0]])}
    >>> strip, report = layer_strip(g.replace(whole={"landmarks":marks}),
    ...     rows=[dict(curve="rim", offsets=[[0,v,0]], v=v) for v in (0,1)])
    >>> len(report["anchors"])
    4
    """
    mesh, anchors = native.layer_strip(packing.surface(driver), rows)
    faces = packing.triangle_faces(driver)
    starts = packing.triangle_starts(driver)
    for anchor in anchors:
        row = anchor["face"]
        face = faces[row]
        anchor.update(face=int(driver.face["id"][face]), triangle=int(row - starts[face]))
    return packing.to_geometry(mesh), {"anchors": anchors}


@register(id="layer_seat")
def layer_seat(  # noqa: PLR0913
    geometry: Geometry,
    driver: Geometry,
    *,
    axis: Sequence[float],
    clearance: float = 0.0,
    base: str | None = None,
    pins: Mapping[str, int] | None = None,
    tolerance: float = 0.0,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Seat a rigid base region along the outward axis on a driver region.
    Pins map names to stable point IDs and constrain tilt.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> seated, report = layer_seat(g,g,axis=[0,0,1],clearance=1)
    >>> float(seated.point["position"][0,2])
    1.0
    """
    pin_rows = {}
    if pins:
        rows = {int(point_id): row for row, point_id in enumerate(geometry.point["id"])}
        for name, point_id in pins.items():
            if point_id not in rows:
                message = f"pin {name} references unknown point ID {point_id}"
                raise ValueError(message)
            pin_rows[name] = rows[point_id]
    settings = {"axis": axis, "clearance": clearance, "base": base, "pins": pin_rows, "tolerance": tolerance}
    positions, report = native.layer_seat(packing.surface(geometry), packing.surface(driver), settings, region)
    corner = {}
    if "normal" in geometry.corner:
        corner["normal"] = native.vertex_normals(positions, packing.triangles(geometry))[geometry.corner["point"]]
    return geometry.replace(point={"position": positions}, corner=corner), {"pins": report}


@register(id="layer_transfer")
def layer_transfer(  # noqa: PLR0913
    geometry: Geometry,
    driver: Geometry,
    *,
    anchors: Sequence[Mapping[str, Any]] | None = None,
    region: str | None = None,
    keep_skin: bool = False,
    morphs: Sequence[str] | None = None,
    responses: Mapping[str, Any] | None = None,
) -> Geometry:
    """Sample skin and selected morphs at stable face anchors or nearest points in a driver region.
    Responses give one or per-point displacement vectors per name.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> layer = layer_transfer(g,g,responses={"lift":[[0,0,1]]})
    >>> layer.point["morph/response.lift"].shape
    (3, 3)
    """
    if anchors is not None and region is not None:
        message = "anchors and region are mutually exclusive"
        raise ValueError(message)
    source = packing.surface(driver)
    if morphs is not None:
        missing = set(morphs) - source["morphs"].keys()
        if missing:
            message = f"unknown driver morphs {sorted(missing)}"
            raise ValueError(message)
        source["morphs"] = {k: source["morphs"][k] for k in morphs}
    rows = None if anchors is None else packing.anchor_rows(driver, anchors)
    mesh = native.layer_transfer(packing.surface(geometry), source, keep_skin=keep_skin, anchors=rows, region=region)
    changes = {packing.MORPH + k: v for k, v in mesh["morphs"].items()}
    if not keep_skin:
        changes.update(skin_joint=mesh["joints"], skin_weight=mesh["weights"])
    for name, values in (responses or {}).items():
        key = f"morph/response.{name}"
        if key in changes:
            message = f"response conflicts with inherited {key}"
            raise ValueError(message)
        changes[key] = np.broadcast_to(np.asarray(values, dtype=np.float32), geometry.point["position"].shape)
    return geometry.replace(point=changes)
