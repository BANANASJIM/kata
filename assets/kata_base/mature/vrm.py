import json
from pathlib import Path
from typing import Any

import kata
from kata_base.mature import Base, adapt
from kata_base.mature.rig import RULES, Rest


def shading(character: kata.Character, vrm: dict[str, Any]) -> kata.Character:
    materials = character.materials
    for item in vrm.get("materialProperties", []):
        name = item["name"]
        color = item.get("vectorProperties", {}).get("_ShadeColor")
        textures = item.get("textureProperties", {})
        if name not in materials or color is None or textures.get("_ShadeTexture") != textures.get("_MainTex"):
            continue
        toon = {"shadeColorFactor": color[:3]}
        texture = materials[name].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if texture:
            toon["shadeMultiplyTexture"] = texture
        if "_ShadeToony" in item.get("floatProperties", {}):
            toon["shadingToonyFactor"] = item["floatProperties"]["_ShadeToony"]
        character = character.with_material(name, materials[name] | {"mtoon": toon})
    return character


def groups(root: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    extensions = root["extensions"]
    if "VRMC_vrm" in extensions:
        presets = extensions["VRMC_vrm"].get("expressions", {}).get("preset", {})
        return {name: value.get("morphTargetBinds", []) for name, value in presets.items()}
    result = {}
    aliases = RULES["vrm0_presets"].raw()
    for item in extensions["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
        preset = item.get("presetName", "unknown")
        if preset == "unknown":
            preset = item["name"].casefold()
        name = aliases.get(preset, preset)
        if name in RULES["expressions"]:
            result[name] = [
                {"node": i, "index": bind["index"], "weight": bind["weight"] / 100}
                for bind in item.get("binds", [])
                for i, node in enumerate(root["nodes"])
                if node.get("mesh") == bind["mesh"]
            ]
    return result


def mapping(character: kata.Character, root: dict[str, Any]) -> dict[str, Any]:
    extensions = root["extensions"]
    nodes = root["nodes"]
    if "VRMC_vrm" in extensions:
        human = extensions["VRMC_vrm"]["humanoid"]["humanBones"]
    else:
        human = {
            b["bone"].replace("ThumbProximal", "ThumbMetacarpal").replace("ThumbIntermediate", "ThumbProximal"): b
            for b in extensions["VRM"]["humanoid"]["humanBones"]
        }
    names = {key: nodes[entry["node"]].get("name") for key, entry in human.items()}
    joints = set(character.skeleton.names) if character.skeleton else set()
    bones = {bone: name for bone, name in names.items() if name in joints}
    expressions = {}
    for name, binds in groups(root).items():
        targets = []
        for bind in binds:
            node = nodes[bind["node"]]
            mesh = root["meshes"][node["mesh"]]
            prefix = kata.part_path(node.get("name") or mesh.get("name") or f"node{bind['node']}")
            paths = character.parts(prefix)
            if len(mesh["primitives"]) == 1 and prefix in paths:
                paths = [prefix]
            for path in paths:
                morphs = character.part(path).morphs
                if bind["index"] < len(morphs):
                    morph = list(morphs)[bind["index"]]
                    targets.append({"part": path, "morph": morph, "weight": bind["weight"]})
        if targets:
            expressions[name] = targets
    return {"bones": bones, "expressions": expressions}


def load_vrm(path: Path, *, rest: Rest = "A") -> tuple[Base, kata.Report]:
    character, report = kata.load(path)
    with path.open("rb") as stream:
        stream.seek(12)
        length = int.from_bytes(stream.read(4), "little")
        stream.seek(20)
        root = json.loads(stream.read(length))
    shaded = shading(character, root["extensions"].get("VRM", {}))
    return adapt(shaded, rest=rest, mapping=mapping(character, root)), report
