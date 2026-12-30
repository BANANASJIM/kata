"""Geometry and Skeleton as the plain arrays numeric kernels take, and back.

`from_geometry()` splits points at differing corner values such as UV seams and hard normals.
Split rows share the original stable ID. Native fields carry standard columns, `morphs` carries
`morph/<name>`, and `attributes` carries other columns with their element level and transfer rule.
Columns of several elements can share a name: `column()` finds the one of an element, and `vertex_floats()` those that
vertex buffers hold.
The caller retains whole attributes.

`surface()` keeps unsplit point rows and packs regions, landmarks, morphs and skin for topology
and deformation kernels.
"""

from __future__ import annotations

from kata.core.packing.expression import expression_poses, morph_bindings
from kata.core.packing.ids import EDGE_PAIR, id_rows, parse_uint64_ids, rows_by_id, split_uint64_ids
from kata.core.packing.material import image_bindings
from kata.core.packing.mesh import (
    FIELDS,
    HINGE,
    MORPH,
    column,
    from_geometry,
    in_state,
    is_step,
    lines,
    marked_geometry,
    marked_mesh,
    proximity_targets,
    selection_mesh,
    surface,
    to_geometry,
    vertex_floats,
)
from kata.core.packing.skeleton import (
    JOINT_FIELDS,
    OPTIONAL_JOINT_FIELDS,
    appended_skeleton,
    from_skeleton,
    local_rigid_trs,
    remap_skin_joints,
    to_skeleton,
)
from kata.core.packing.topology import (
    anchor_rows,
    fan,
    flip_winding,
    has_faces,
    polygon_anchors,
    polygon_topology_digest,
    triangle_faces,
    triangle_starts,
    triangles,
    triangles_if_any,
)
from kata.core.packing.volume import (
    from_volume,
    surface_positions_digest,
    surface_topology_digest,
    volume_cells,
    volume_connectivity,
)

__all__ = [
    "EDGE_PAIR",
    "FIELDS",
    "HINGE",
    "JOINT_FIELDS",
    "MORPH",
    "OPTIONAL_JOINT_FIELDS",
    "anchor_rows",
    "appended_skeleton",
    "column",
    "expression_poses",
    "fan",
    "flip_winding",
    "from_geometry",
    "from_skeleton",
    "from_volume",
    "has_faces",
    "id_rows",
    "image_bindings",
    "in_state",
    "is_step",
    "lines",
    "local_rigid_trs",
    "marked_geometry",
    "marked_mesh",
    "morph_bindings",
    "parse_uint64_ids",
    "polygon_anchors",
    "polygon_topology_digest",
    "proximity_targets",
    "remap_skin_joints",
    "rows_by_id",
    "selection_mesh",
    "split_uint64_ids",
    "surface",
    "surface_positions_digest",
    "surface_topology_digest",
    "to_geometry",
    "to_skeleton",
    "triangle_faces",
    "triangle_starts",
    "triangles",
    "triangles_if_any",
    "vertex_floats",
    "volume_cells",
    "volume_connectivity",
]
