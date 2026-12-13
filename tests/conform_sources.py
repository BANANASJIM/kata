import json
import struct
from pathlib import Path
from typing import Any

import kata
from tests.test_local import gltf_json, vrm_humanoid

EDGES = json.loads((Path(__file__).parent / "data" / "conform-edges.json").read_text())


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, fmt: str) -> tuple[Any, ...]:
        values = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return values

    def skip(self, count: int) -> None:
        self.at += count

    def text(self, codec: str) -> str:
        (length,) = self.take("i")
        self.at += length
        return self.data[self.at - length : self.at].decode(codec, errors="replace")


def skip_geometry(r: Reader, codec: str, sizes: tuple[int, ...]) -> None:
    extra_uv, vertex, texture, _, bone = sizes[1:6]
    for _ in range(4):
        r.text(codec)
    for _ in range(r.take("i")[0]):
        r.skip(32 + 16 * extra_uv)
        kind = r.take("B")[0]
        r.skip({0: bone, 1: 2 * bone + 4, 2: 4 * bone + 16, 3: 2 * bone + 40, 4: 4 * bone + 16}[kind] + 4)
    r.skip(r.take("i")[0] * vertex)
    for _ in range(r.take("i")[0]):
        r.text(codec)
    for _ in range(r.take("i")[0]):
        r.text(codec)
        r.text(codec)
        r.skip(16 + 12 + 4 + 12 + 1 + 16 + 4 + 2 * texture + 1)
        shared = r.take("B")[0]
        r.skip(1 if shared else texture)
        r.text(codec)
        r.skip(4)


def bone_names(r: Reader, codec: str, bone: int) -> list[str]:
    names = []
    for _ in range(r.take("i")[0]):
        names.append(r.text(codec))
        r.text(codec)
        r.skip(12 + bone + 4)
        (flags,) = r.take("H")
        r.skip(bone if flags & 1 else 12)
        r.skip(bone + 4 if flags & 0x300 else 0)
        r.skip(12 if flags & 0x400 else 0)
        r.skip(24 if flags & 0x800 else 0)
        r.skip(4 if flags & 0x2000 else 0)
        if flags & 0x20:
            r.skip(bone + 8)
            for _ in range(r.take("i")[0]):
                r.skip(bone)
                r.skip(24 if r.take("B")[0] else 0)
    return names


def skip_morphs(r: Reader, codec: str, offsets: dict[int, int], fallback: int, frame: tuple[int, int]) -> None:
    for _ in range(r.take("i")[0]):
        r.text(codec)
        r.text(codec)
        _, kind = r.take("BB")
        r.skip(r.take("i")[0] * offsets.get(kind, fallback))
    for _ in range(r.take("i")[0]):
        r.text(codec)
        r.text(codec)
        r.skip(1)
        for _ in range(r.take("i")[0]):
            r.skip(frame[r.take("B")[0] != 0])


def pmx_physics_bones(path: Path) -> set[str]:
    r = Reader(path.read_bytes())
    r.skip(8)
    (count,) = r.take("B")
    sizes = r.take(f"{count}B")
    codec = "utf-16-le" if sizes[0] == 0 else "utf-8"
    vertex, material, bone, morph, rigid = sizes[2], sizes[4], sizes[5], sizes[6], sizes[7]
    skip_geometry(r, codec, sizes)
    names = bone_names(r, codec, bone)
    offsets = {0: morph + 4, 1: vertex + 12, 2: bone + 28, 8: material + 113, 9: morph + 4, 10: rigid + 25}
    skip_morphs(r, codec, offsets, vertex + 16, (bone, morph))
    physics = set()
    for _ in range(r.take("i")[0]):
        r.text(codec)
        r.text(codec)
        (owner,) = r.take({1: "b", 2: "h", 4: "i"}[bone])
        r.skip(1 + 2 + 1 + 36 + 20)
        if r.take("B")[0] != 0 and owner >= 0:
            physics.add(names[owner])
    return physics


def vrm_spring_nodes(root: dict[str, Any]) -> set[str]:
    nodes = root["nodes"]
    extensions = root["extensions"]
    if "VRMC_springBone" in extensions:
        springs = extensions["VRMC_springBone"]["springs"]
        return {nodes[joint["node"]]["name"] for spring in springs for joint in spring["joints"]}
    stack = [b for group in extensions["VRM"]["secondaryAnimation"]["boneGroups"] for b in group["bones"]]
    found = set()
    while stack:
        node = stack.pop()
        found.add(nodes[node]["name"])
        stack.extend(nodes[node].get("children", []))
    return found


def standard_mapping(bones: dict[str, str], springs: set[str], joints: list[str]) -> dict[str, Any]:
    names = EDGES["joints"]["names"]
    mapped = {names[key]: joint for key, joint in bones.items() if key in names}
    present = sorted(springs & set(joints))
    return {"bones": mapped | {f"spring.{i:03d}": joint for i, joint in enumerate(present)}}


def source_springs(source: Path) -> set[str]:
    return pmx_physics_bones(source) if source.suffix.lower() == ".pmx" else vrm_spring_nodes(gltf_json(source))


def vrm_mapping(file: Path, character: kata.Character) -> dict[str, Any]:
    assert character.skeleton is not None
    return standard_mapping(vrm_humanoid(gltf_json(file)), source_springs(file), character.skeleton.names)


def annotate(character: kata.Character) -> kata.Character:
    rules = EDGES["parts"]
    for number, path in enumerate(character.parts()):
        part = character.part(path)
        role = (part.source or {}).get("params", {}).get("role")
        target = rules["roles"].get(role)
        if role == "eye":
            lower = path.lower()
            name = next((key for key in ("eye_white", "extra") if any(f in lower for f in rules[key])), "iris")
            target = rules["eye"][name]
        if target:
            character = character.without_part(path).with_part(f"{target}.p{number}", part)
    return character
