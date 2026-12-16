import json
import os
import struct
import subprocess
from base64 import b64decode
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import kata

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
VRM_FILES = sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")) if "KATA_LOCAL_VRM_DIR" in os.environ else []
POSES = {
    "schema": 2,
    "poses": [{"name": "rest"}, {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}}],
}


def data(name: str) -> Any:  # noqa: ANN401
    return json.loads((Path(__file__).parent / "data" / f"{name}.json").read_text())


def gltf_json(file: Path) -> dict[str, Any]:
    raw = file.read_bytes()
    (length,) = struct.unpack_from("<I", raw, 12)
    root: dict[str, Any] = json.loads(raw[20 : 20 + length])
    return root


def unchanged(diff: kata.Diff) -> bool:
    return not (diff.created or diff.changed or diff.removed)


def anchored(part: kata.Part, base: kata.Part) -> np.ndarray:
    """Where a part's recorded anchors place its points on a surface."""
    face, weights = part.attributes["_ANCHOR"][:, 0].astype(int), part.attributes["_ANCHOR"][:, 1:]
    a, b, c = corners = base.positions[base.indices[face]].transpose(1, 0, 2)
    edge = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
    normal = np.cross(edge, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    axes = np.stack([edge, np.cross(normal, edge), normal])
    return np.asarray(
        np.einsum("nk,knd->nd", weights, corners) + np.einsum("nk,knd->nd", part.attributes["_OFFSET"], axes)
    )


def crossed(sample_glb: Path) -> kata.Character:
    character, _ = kata.load(sample_glb)
    tail = character.part("hair.tail")
    upright = [[0.04, 1.45, -0.05], [0.04, 1.45, 0.05], [0.04, 1.65, -0.05], [0.04, 1.65, 0.05]]
    return character.with_part("hair.tail", tail.replace(positions=upright))


PNG = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==")
TOOLS = Path(__file__).parent.parent / "tools"

JOINTS = {
    "pelvis": ("Hips", None, [0.0, 1.0, 0.0]),
    "spine": ("Spine", "pelvis", [0.0, 0.2, 0.0]),
    "upper_chest": ("UpperChest", "spine", [0.0, 0.1, 0.0]),
    "head": ("Head", "spine", [0.0, 0.5, 0.0]),
    "upper_arm.L": ("UpperArm.L", "spine", [0.2, 0.4, 0.0]),
    "forearm.L": ("LowerArm.L", "upper_arm.L", [0.3, 0.0, 0.0]),
    "hand.L": ("Hand.L", "forearm.L", [0.3, 0.0, 0.0]),
    "upper_arm.R": ("UpperArm.R", "spine", [-0.2, 0.4, 0.0]),
    "forearm.R": ("LowerArm.R", "upper_arm.R", [-0.3, 0.0, 0.0]),
    "hand.R": ("Hand.R", "forearm.R", [-0.3, 0.0, 0.0]),
    "thigh.L": ("Thigh.L", "pelvis", [0.1, -0.05, 0.0]),
    "shin.L": ("Shin.L", "thigh.L", [0.0, -0.45, 0.0]),
    "foot.L": ("Foot.L", "shin.L", [0.0, -0.45, 0.0]),
    "thigh.R": ("Thigh.R", "pelvis", [-0.1, -0.05, 0.0]),
    "shin.R": ("Shin.R", "thigh.R", [0.0, -0.45, 0.0]),
    "foot.R": ("Foot.R", "shin.R", [0.0, -0.45, 0.0]),
}
BONES = {bone: joint for bone, (joint, _, _) in JOINTS.items() if bone != "upper_chest"}
META = {"name": "Synthetic", "authors": ["tests"]}

MATERIAL = {
    "pbrMetallicRoughness": {"baseColorFactor": [1, 0.9, 0.8, 1], "baseColorTexture": {"image": "albedo"}},
    "doubleSided": True,
    "toon": {
        "channels": {
            "shade": {"value": [0.6, 0.5, 0.5], "texture": {"image": "albedo"}},
            "shadow_bias": {"texture": {"image": "albedo"}, "scale": 0.5},
            "outline.color": {"value": [0, 0, 0]},
        },
        "outline": {"mode": "hull", "width": 2, "unit": "world_mm"},
    },
}


def humanoid(joints: dict[str, tuple[str, str | None, list[float]]] = JOINTS) -> kata.Character:
    names = [joint for joint, _, _ in joints.values()]
    parents = [-1 if parent is None else list(joints).index(parent) for _, parent, _ in joints.values()]
    offsets = np.array([offset for _, _, offset in joints.values()], dtype=np.float32)
    world = offsets.copy()
    for index, parent in enumerate(parents):
        if parent >= 0:
            world[index] += world[parent]
    binds = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    skeleton = kata.Skeleton(names, parents, offsets, [[0, 0, 0, 1]] * len(names), [[1, 1, 1]] * len(names), binds)
    face = kata.Part(
        positions=[[0, 1.6, 0], [0.1, 1.6, 0], [0, 1.7, 0], [0.1, 1.7, 0]],
        indices=[[0, 1, 2], [2, 1, 3]],
        uvs=[[0, 0], [1, 0], [0, 1], [1, 1]],
        joints=[[names.index("Head"), 0, 0, 0]] * 4,
        weights=[[1, 0, 0, 0]] * 4,
        morphs={"blink": kata.Morph([[0, -0.01, 0]] * 4)},
        attributes={"_face_source": [[1.0]] * 4},
        regions={"scalp": [0]},
        material="skin",
    )
    return (
        kata.Character()
        .with_skeleton(skeleton)
        .with_image("albedo", PNG, "image/png")
        .with_material("skin", MATERIAL)
        .with_part("head.face", face)
    )


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def validate(file: Path) -> dict[str, Any]:
    result = run(["node", str(TOOLS / "vrm-validator" / "validate.mjs"), str(file)])
    report: dict[str, Any] = json.loads(result.stdout)
    assert result.returncode == 0, [m for m in report["issues"]["messages"] if m["severity"] == 0]
    return report


def window(image: kata.Render, x: int, y: int, width: int, height: int) -> kata.Camera:
    """The camera of these pixels of a picture."""
    across, down = image.size
    return image.camera.replace(crop=[x / across, y / down, width / across, height / down])


def fit(  # noqa: PLR0913
    character: kata.Character,
    direction: Sequence[float] = (0, 0),
    part: str = "*",
    *,
    margin: float = 0.05,
    aspect: float = 1,
    fov: float | None = None,
) -> kata.Camera:
    """A camera tight round the bounding box of a part, to count pixels by."""
    paths = {path for path in character.parts() if part in ("*", path) or path.startswith(f"{part}.")}
    points = np.concatenate([rows for path, rows in kata.evaluate(character).items() if path in paths])
    low, high = points.min(0), points.max(0)
    side = kata.frame(character, direction)
    across, up, deep = np.abs(side.view[:3, :3]) @ (high - low)
    tall = max(up, across / aspect) * (1 + margin)
    lens = {"height": tall} if fov is None else {"fov": fov}
    away = np.linalg.norm(high - low) / 2 if fov is None else deep / 2 + tall / 2 / np.tan(np.radians(fov) / 2)
    middle = (low + high) / 2
    return kata.camera(position=middle + side.view[2, :3] * away, look_at=middle, up=side.up, aspect=aspect, **lens)
