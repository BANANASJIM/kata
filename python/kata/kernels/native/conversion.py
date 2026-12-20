from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping


type Mesh = Mapping[str, Any]
CHANNELS = ("color", "depth", "normal", "position")
MESH = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs", "joints", "weights")
SKELETON = ("names", "parents", "translations", "rotations", "scales", "inverse_binds")
SKELETON_OPTIONAL = ("inherit_scales", "follows")


def _attribute(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    # The native subdivision reader requires Majority for point sharpness.
    if spec.get("carry") == "keep_id":
        spec = {**spec, "carry": "majority"}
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
    data = {name: getattr(skeleton, name) for name in SKELETON}
    for name in SKELETON_OPTIONAL:
        val = getattr(skeleton, name)
        if val is not None:
            data[name] = val
    return data


def _optional_skeleton(rig: Mapping[str, Any] | None) -> _kata.Skeleton | None:
    return _skeleton(rig) if rig is not None and rig["names"] else None
