import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

import numpy as np

import kata
from kata_base.geometry import F, heads
from kata_base.manifest import load

RULES = load(Path(__file__).with_name("rig.json"))
type Rest = Literal["A", "T"]


def key(name: str) -> str:
    return re.sub(r"[ _-]", "", unicodedata.normalize("NFKC", name).casefold())


def humanoid(names: list[str]) -> dict[str, str]:
    joints = {key(re.sub(r"_0\d+$", "", n.rsplit(":", 1)[-1])): n for n in names}
    joints.update({key(n): n for n in names})
    choices = RULES["center"].raw().copy()
    for side, tags in RULES["sides"].raw().items():
        for bone, patterns in RULES["paired"].raw().items():
            choices[side + bone] = [f"J_Bip_{tags['s']}_{bone}", *(p.format(side=side, **tags) for p in patterns)]
    result: dict[str, str] = {}
    for bone, aliases in choices.items():
        for name in [bone, *aliases]:
            if key(name) in joints and joints[key(name)] not in result.values():
                result[bone] = joints[key(name)]
                break
    return result


def expressions(character: kata.Character) -> dict[str, list[dict[str, Any]]]:
    targets: dict[str, list[dict[str, Any]]] = {}
    for path in character.parts():
        for name, morph in character.part(path).morphs.items():
            if not morph.positions.any() and (morph.normals is None or not morph.normals.any()):
                continue
            token = key(re.sub(r"^.*(?=Fcl_)", "", name, flags=re.IGNORECASE))
            targets.setdefault(token, []).append({"part": path, "morph": name, "weight": 1.0})
    result = {}
    for preset, aliases in RULES["expressions"].raw().items():
        for name in [preset, *aliases]:
            if key(name) in targets:
                result[preset] = targets[key(name)]
                break
    return result


def face_forward(character: kata.Character, bones: dict[str, str]) -> kata.Character:
    skeleton = character.skeleton
    if skeleton is None:
        return character
    points = heads(character)
    for pair in ("UpperArm", "UpperLeg", "Eye"):
        left, right = bones.get("left" + pair), bones.get("right" + pair)
        if left and right:
            if points[left][0] >= points[right][0]:
                break
            roots = np.flatnonzero(skeleton.parents < 0)
            translations = skeleton.translations.copy()
            translations[roots] *= [-1, 1, -1]
            turn = {"axis": [0, 1, 0], "degrees": 180}
            pose = {"name": "face_forward", "joints": {skeleton.names[i]: turn for i in roots}}
            return kata.pose(character.with_skeleton(skeleton.replace(translations=translations)), pose)
    return character


def aim(vector: F, target: F) -> dict[str, Any]:
    axis = np.cross(vector, target)
    length = np.linalg.norm(axis)
    degrees = np.degrees(np.arctan2(length, vector @ target))
    return {"axis": (axis / length).tolist() if length else [0, 0, 1], "degrees": float(degrees)}


def arm_pose(character: kata.Character, bones: dict[str, str], rest: Rest, start: str, end: str) -> dict[str, Any]:
    points = heads(character)
    angle = np.radians(RULES["arm_degrees"].f(rest))
    turns = {}
    for side, sign in (("left", 1), ("right", -1)):
        a, b = bones.get(side + start), bones.get(side + end)
        if a and b:
            target = np.array([sign * np.cos(angle), -np.sin(angle), 0.0])
            turns[a] = aim(points[b] - points[a], target)
    return {"name": rest, "joints": turns}


def normalize(character: kata.Character, bones: dict[str, str], rest: Rest) -> kata.Character:
    forward = face_forward(character, bones)
    upper = kata.pose(forward, arm_pose(forward, bones, rest, "UpperArm", "LowerArm"))
    return kata.bake_rest_pose(upper, arm_pose(upper, bones, rest, "LowerArm", "Hand"))
