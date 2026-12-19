"""Kata's own Rust: the one place the native module is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

type Mesh = Mapping[str, Any]
CHANNELS = ("color", "depth", "normal", "position")
MESH = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs", "joints", "weights")
SKELETON = ("names", "parents", "translations", "rotations", "scales", "inverse_binds")


def _attribute(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    values = np.asarray(spec["values"])
    return {**spec, "values": values.astype(np.int32)} if values.dtype == np.bool_ else spec


def _part(mesh: Mesh) -> Any:
    """The native mesh of a dict of its fields; morphs are displacement arrays by name."""
    morphs = {name: _kata.Morph(delta) for name, delta in mesh.get("morphs", {}).items()}
    attributes = {name: _attribute(spec) for name, spec in mesh.get("attributes", {}).items()}
    return _kata.Part(**{**mesh, "morphs": morphs, "attributes": attributes})


def _mesh(part: Any) -> dict[str, Any]:
    """The fields of a native mesh as a dict that `_part` takes back."""
    specs = part.attribute_specs
    return {name: getattr(part, name) for name in MESH} | {
        "morphs": {name: morph.positions for name, morph in part.morphs.items()},
        "attributes": {
            name: {"values": values} | {key: specs[name][key] for key in ("level", "carry", "edges")}
            for name, values in part.attributes.items()
        },
    }


def _skeleton(rig: Mapping[str, Any]) -> Any:
    """The native skeleton of a dict of its fields."""
    return _kata.Skeleton(**rig)


def _rig(skeleton: Any) -> dict[str, Any]:
    """The fields of a native skeleton as a dict that `_skeleton` takes back."""
    return {name: getattr(skeleton, name) for name in SKELETON}


def normals(positions: NDArray[Any], triangles: NDArray[Any]) -> NDArray[Any]:
    """The smooth unit normal of each point."""
    return _kata.kernel_normals(_kata.Part(positions, triangles))


def connect_bind(driven: Mesh, supports: Mapping[str, Mesh], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Capture how `driven` sits on named supports; the result goes back to `connect_follow` as it is."""
    return _kata.kernel_connect_bind(_part(driven), {name: _part(mesh) for name, mesh in supports.items()}, spec)


def connect_follow(
    driven: Mesh, supports: Mapping[str, Mesh], binding: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`driven` where the supports now carry it, with the morphs it inherits from them."""
    part, report = _kata.kernel_connect_follow(
        _part(driven), {name: _part(mesh) for name, mesh in supports.items()}, binding
    )
    return _mesh(part), report


def soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Mesh]) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact, by Stark."""
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()})


def render(meshes: Mapping[str, Mesh], camera: Any = None, size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Draw meshes from a camera.

    Gives the channels `color`, `depth`, `normal`, `position` and `id` (row of `names`, triangle) as arrays, the
    camera as plain data, and the color picture as PNG bytes.
    """
    names = list(meshes)
    parts = {f"p{index:04}": _part(meshes[name]) for index, name in enumerate(names)}
    drawn = _kata.kernel_render(parts, camera, size=size, channels=[*CHANNELS, "id"])
    channels = {name: getattr(drawn, name) for name in (*CHANNELS, "id")}
    return {"names": names, "camera": drawn.camera.to_dict(), "png": drawn.png("color"), **channels}


def import_file(file: str | Path, *, mmd_unit_meters: float | None = None) -> dict[str, Any]:
    """Read an external 3D file (glTF/GLB, VRM, FBX, PMX) into plain mesh, rig, image and material dicts."""
    raw = _kata.kernel_import(file, mmd_unit_meters=mmd_unit_meters)
    return {
        "parts": {name: (_mesh(part), part.material) for name, part in raw["parts"].items()},
        "skeleton": None if raw["skeleton"] is None else _rig(raw["skeleton"]),
        "materials": raw["materials"],
        "images": raw["images"],
        "mapping": raw["mapping"],
        "drivers": raw["drivers"],
        "report": raw["report"],
    }
