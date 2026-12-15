"""Export evaluated Z-Anatomy meshes in the neutral Kata frame. Run with Blender from the repository root."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.anatomy.atlas import inventory, profile, segments

out = Path(sys.argv[sys.argv.index("--") + 1])
spec = profile()
objects = {obj.name: obj for obj in bpy.data.objects if obj.type == "MESH" and obj.data.polygons}
layers = inventory(spec, {name: {c.name for c in obj.users_collection} for name, obj in objects.items()})
depsgraph = bpy.context.evaluated_depsgraph_get()
arrays = {}
metadata = {}
for name in sorted(set().union(*layers.values())):
    source = objects[name].evaluated_get(depsgraph)
    mesh = source.to_mesh()
    try:
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            msg = f"No evaluated faces for {name}"
            raise ValueError(msg)
        metadata[name] = {
            "parent": source.parent.name if source.parent else None,
            "materials": [slot.name for slot in source.material_slots],
        }
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        world = np.asarray(source.matrix_world)
        points = vertices @ world[:3, :3].T + world[:3, 3]
        arrays[name + "/v"] = (points[:, [0, 2, 1]] * [1, 1, -1]).astype(np.float32)
        arrays[name + "/f"] = faces
        if len(source.material_slots) > 1:
            indices = np.empty(len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("material_index", indices)
            arrays[name + "/material"] = indices
    finally:
        source.to_mesh_clear()

index = {"layers": layers, "segments": segments(spec), "objects": metadata}
out.mkdir(parents=True)
np.savez_compressed(out / "meshes.npz", **arrays)
(out / "inventory.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
