from dataclasses import dataclass
from typing import Any

import numpy as np

import kata
from kata_base.geometry import F, Index, heads
from kata_base.mature.face import annotate_face
from kata_base.mature.parts import body_marks, body_regions, classify, compact, influences, joint_regions
from kata_base.mature.rig import Rest, expressions, humanoid, normalize


@dataclass(frozen=True)
class Base:
    character: kata.Character
    mapping: dict[str, Any]

    def parts(self, role: str) -> list[str]:
        return [
            path
            for path in self.character.parts()
            if (source := self.character.part(path).source)
            and source["op"] == "adapt"
            and source["params"]["role"] == role
        ]


def annotate(
    part: kata.Part, params: dict[str, Any], regions: dict[str, Index], points: dict[str, F], opened: kata.Part
) -> kata.Part:
    role = params["role"]
    marks = body_marks(part, regions, points) if role == "body" and regions else {}
    if role == "face":
        regions, marks = annotate_face(part, points, opened)
    regions.update({name: faces.astype(np.int64) for name, faces in part.regions.items()})
    return part.replace(source={"op": "adapt", "params": params}, regions=regions, landmarks=marks | part.landmarks)


def adapt(
    character: kata.Character,
    *,
    rest: Rest = "A",
    roles: dict[str, str] | None = None,
    mapping: dict[str, Any] | None = None,
) -> Base:
    skeleton = character.skeleton
    if skeleton is None:
        msg = "a base needs a skeleton"
        raise ValueError(msg)
    mapping = mapping or {}
    bones = humanoid(skeleton.names) | mapping.get("bones", {})
    original = character
    for path in original.parts():
        character = character.with_part(path, compact(original.part(path)))
    character = normalize(character, bones, rest)
    presets = expressions(character) | mapping.get("expressions", {})
    opened = kata.pose(character, {"name": "aa", "morphs": presets.get("aa", [])})
    world = heads(character)
    points = {bone: world[joint] for bone, joint in bones.items()}
    groups = joint_regions(skeleton, bones)
    names = skeleton.names
    for path in character.parts():
        part = character.part(path)
        ids = influences(part)
        role, confidence, evidence = classify(path, part, [names[i] for i in np.unique(ids)], points)
        if roles and path in roles:
            role, confidence, evidence = roles[path], "high", "override"
        params = {
            "role": role,
            "confidence": confidence,
            "evidence": evidence,
            "rest": rest,
            "source": original.part(path).source,
        }
        regions = body_regions(part, ids, groups, points) if role in {"body", "clothing"} else {}
        character = character.with_part(path, annotate(part, params, regions, points, opened.part(path)))
    return Base(character, {"bones": bones, "expressions": presets})
