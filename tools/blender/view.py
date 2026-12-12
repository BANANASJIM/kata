import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np
from bpy.types import Material, Object

SETTINGS = json.loads(Path(__file__).with_name("view.json").read_text(encoding="utf-8"))


def material(name: str, rgba: list[float]) -> Material:
    found = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    found.diffuse_color = rgba
    return found


def colour(obj: Object) -> None:
    palette = SETTINGS["palette"]
    key = next((prefix for prefix in palette["parts"] if obj.name.startswith(prefix)), "default")
    obj.data.materials.clear()
    obj.data.materials.append(material(key, palette["parts"][key]))
    regions = obj.get("kata", {}).get("regions", {})
    for slot, (region, rgba) in enumerate(palette["regions"].items(), start=1):
        obj.data.materials.append(material(region, rgba))
        for face in regions.get(region, []):
            obj.data.polygons[face].material_index = slot


def wire(obj: Object) -> None:
    copy = obj.copy()
    copy.data = obj.data
    bpy.context.collection.objects.link(copy)
    modifier = copy.modifiers.new("wire", "WIREFRAME")
    modifier.thickness = SETTINGS["wire"]["thickness"]
    modifier.use_replace = True
    copy.data = obj.data.copy()
    copy.data.materials.clear()
    copy.data.materials.append(material("wire", SETTINGS["wire"]["colour"]))


def pose(armature: Object, rotations: dict[str, list[float]]) -> None:
    for name, (x, y, z, degrees) in rotations.items():
        bone = armature.pose.bones[name]
        rest = bone.bone.matrix_local.to_quaternion()
        turn = mathutils.Quaternion(mathutils.Vector((x, y, z)).normalized(), math.radians(degrees))
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = rest.inverted() @ turn @ rest


def frame(panel: dict[str, Any], armature: Object, meshes: list[Object]) -> tuple[mathutils.Vector, float]:
    target = panel.get("frame", "body")
    if target == "body":
        corners = [obj.matrix_world @ mathutils.Vector(c) for obj in meshes for c in obj.bound_box]
        low = mathutils.Vector([min(c[i] for c in corners) for i in range(3)])
        high = mathutils.Vector([max(c[i] for c in corners) for i in range(3)])
        return (low + high) / 2, max(high - low) * SETTINGS["margin"]
    bone = armature.pose.bones[target["bone"]]
    center = armature.matrix_world @ bone.head + mathutils.Vector(target.get("offset", [0.0, 0.0, 0.0]))
    return center, target["scale"]


def camera(panel: dict[str, Any], center: mathutils.Vector, scale: float) -> None:
    data = bpy.data.cameras.new("camera")
    data.type = "ORTHO"
    data.ortho_scale = scale
    cam = bpy.data.objects.new("camera", data)
    bpy.context.collection.objects.link(cam)
    yaw, pitch = (math.radians(a) for a in SETTINGS["views"][panel.get("view", "front")])
    distance = SETTINGS["distance"]
    offset = mathutils.Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    cam.location = center + offset * distance
    cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam


def render(panel: dict[str, Any], size: list[int]) -> np.ndarray:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=panel["glb"])
    objects = list(bpy.data.objects)
    armature = next(obj for obj in objects if obj.type == "ARMATURE")
    for obj in objects:
        obj.hide_render = obj.type == "MESH" and "kata" not in obj
    meshes = [obj for obj in objects if obj.type == "MESH" and "kata" in obj]
    for obj in meshes:
        if any(obj.name.startswith(prefix) for prefix in panel.get("hide", [])):
            obj.hide_render = True
            continue
        colour(obj)
        keys = obj.data.shape_keys
        for name, value in panel.get("morphs", {}).items():
            if keys and name in keys.key_blocks:
                keys.key_blocks[name].value = value
        if panel.get("wire") and obj.name == "body":
            wire(obj)
    pose(armature, panel.get("pose", {}))
    bpy.context.view_layer.update()
    camera(panel, *frame(panel, armature, meshes))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x, scene.render.resolution_y = size
    shading = scene.display.shading
    shading.light, shading.color_type = "STUDIO", "MATERIAL"
    shading.show_cavity = True
    shading.show_object_outline = True
    scene.render.film_transparent = False
    scene.world = bpy.data.worlds.new("world")
    scene.world.color = SETTINGS["background"]
    shading.background_type = "WORLD"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "panel.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path))
        return np.array(image.pixels[:]).reshape(size[1], size[0], 4)


def main() -> None:
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1 if "--" in sys.argv else 1]).read_text(encoding="utf-8"))
    size, columns = job["size"], job["columns"]
    panels = [render(panel, size) for panel in job["panels"]]
    rows = -(-len(panels) // columns)
    sheet = np.ones((rows * size[1], columns * size[0], 4))
    for index, pixels in enumerate(panels):
        row, column = divmod(index, columns)
        sheet[(rows - 1 - row) * size[1] : (rows - row) * size[1], column * size[0] : (column + 1) * size[0]] = pixels
    out = bpy.data.images.new("sheet", columns * size[0], rows * size[1])
    out.pixels[:] = sheet.ravel()
    out.filepath_raw = job["out"]
    out.file_format = "PNG"
    out.save()


main()
