import json
import sys
from pathlib import Path

import bpy

source = Path(sys.argv[sys.argv.index("--") + 1])
result = bpy.ops.import_scene.vrm(filepath=str(source))
armature = next(obj for obj in bpy.data.objects if obj.type == "ARMATURE")
humanoid = armature.data.vrm_addon_extension.vrm1.humanoid.human_bones
bones = {name.value: bone.node.bone_name for name, bone in humanoid.human_bone_name_to_human_bone().items()}
report = {
    "result": sorted(result),
    "armatures": sum(obj.type == "ARMATURE" for obj in bpy.data.objects),
    "meshes": sum(obj.type == "MESH" for obj in bpy.data.objects),
    "bones": len(armature.data.bones),
    "humanoid": {name: bone for name, bone in bones.items() if bone},
    "materials": len(bpy.data.materials),
    "mtoon": sum(bool(m.vrm_addon_extension.mtoon1.enabled) for m in bpy.data.materials),
}
sys.stdout.write(f"KATA_REPORT {json.dumps(report)}\n")
