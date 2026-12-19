import json
import os
import struct
import subprocess
from base64 import b64decode
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from kata.kernels import native

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
VRM_FILES = sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")) if "KATA_LOCAL_VRM_DIR" in os.environ else []


def data(name: str) -> Any:  # noqa: ANN401
    return json.loads((Path(__file__).parent / "data" / f"{name}.json").read_text())


def local_data(name: str) -> Any:  # noqa: ANN401
    """Values measured on named characters, kept out of the repo: a test_data entry of the KATA_LOCAL_INDEX file."""
    if "KATA_LOCAL_INDEX" not in os.environ:
        return None
    listed = kata.resources()["resources"]
    found = [entry for entry in listed if (entry["kind"], entry["name"], entry["exists"]) == ("test_data", name, True)]
    return json.loads(Path(found[0]["path"]).read_text()) if found else None


def gltf_json(file: Path) -> dict[str, Any]:
    raw = file.read_bytes()
    (length,) = struct.unpack_from("<I", raw, 12)
    root: dict[str, Any] = json.loads(raw[20 : 20 + length])
    return root


REST: dict[str, Any] = {"name": "rest"}


def resolved(character: kata.Character, mapping: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The bundled poses whose joints and expressions this character has."""
    known = mapping or character.mapping
    return [
        pose
        for pose in kata.data("poses")["poses"]
        if pose.get("bones", {}).keys() <= known.get("bones", {}).keys()
        and pose.get("expressions", {}).keys() <= known.get("expressions", {}).keys()
    ]


def meetings(
    character: kata.Character,
    poses: Sequence[dict[str, Any]] = (REST,),
    mapping: dict[str, Any] | None = None,
    *,
    of: set[str] | None = None,
) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    """intersecting_faces of every two parts and within each part where any meet, by pose and the two paths.

    `of` keeps the pairs with one of these parts.
    """
    faces = {path: part.indices for path in character.parts() if len((part := character.part(path)).indices)}
    pairs = [pair for pair in combinations_with_replacement(faces, 2) if of is None or of.intersection(pair)]

    def met(pose: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
        points = kata.evaluate(kata.pose(character, pose, mapping))
        box = {path: (points[path].min(0), points[path].max(0)) for path in faces}
        found = {}
        for a, b in pairs:
            if (box[a][0] > box[b][1]).any() or (box[b][0] > box[a][1]).any():
                continue
            other = () if a == b else (points[b], faces[b])
            hits = native.intersecting_faces(points[a], faces[a], *other)
            if any(map(len, hits.values())):
                found[pose["name"], a, b] = hits
        return found

    with ThreadPoolExecutor() as pool:
        return {at: hits for found in pool.map(met, poses) for at, hits in found.items()}


def crossings(
    character: kata.Character,
    poses: Sequence[dict[str, Any]] = (REST,),
    mapping: dict[str, Any] | None = None,
) -> dict[tuple[str, str, str], np.ndarray]:
    """The face pairs of `meetings` that cross."""
    found = meetings(character, poses, mapping)
    return {at: hits["crossing"] for at, hits in found.items() if len(hits["crossing"])}


def folded(character: kata.Character, path: str) -> int:
    """How many face pairs of one part cross, however shallow."""
    part = character.part(path)
    return len(native.intersecting_faces(part.positions, part.indices, touch=0)["crossing"])


def sheets_part(grids: dict[str, Any]) -> kata.Part:
    """Wrap the new `native.sheets` kernel as a legacy Part stamped for legacy `freeform` tests."""
    built = native.sheets(grids)
    morphs = {name: kata.Morph(m["positions"], m["normals"]) for name, m in built["morphs"].items()}
    return kata.Part(
        built["positions"],
        built["indices"],
        point_ids=built["point_ids"],
        face_ids=built["face_ids"],
        uvs=built["uvs"],
        normals=built["normals"],
        regions=built["regions"],
        morphs=morphs,
        recipe=[{"op": "sheets", "params": {"charts": built["charts"]}}],
    )


def drifts(
    character: kata.Character, poses: Sequence[dict[str, Any]], mapping: dict[str, Any] | None = None
) -> dict[tuple[str, str, str], float]:
    """How far, in meters, rigid attachments leave their joint where that exceeds their tolerance."""
    assert character.skeleton is not None
    names = character.skeleton.names
    found = {}
    for pose in poses:
        shape: dict[str, Any] = {key: pose[key] for key in ("name", "expressions", "morphs") if key in pose}
        before, after = (kata.pose(character, p, mapping) for p in (shape, pose))
        was, now = kata.evaluate(before), kata.evaluate(after)
        carry = kata.world_matrices(after) @ np.linalg.inv(kata.world_matrices(before).astype(np.float64))
        for rigid in character.relations.get("rigid_attachments", []):
            path, part = rigid["part"], character.part(rigid["part"])
            rows = np.unique(part.indices[part.regions[rigid["region"]]]) if rigid.get("region") else slice(None)
            turn = carry[names.index(rigid["joint"])]
            off = np.linalg.norm(now[path][rows] - was[path][rows] @ turn[:3, :3].T - turn[:3, 3], axis=1).max()
            if off > rigid["tolerance"]:
                found[pose["name"], path, rigid["joint"]] = float(off)
    return found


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
    if not (TOOLS / "vrm-validator" / "node_modules" / "vrm-validator").is_dir():
        pytest.skip("the VRM validator is not installed: run `pixi run vrm-validator` first")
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


def strips() -> kata.Character:
    positions: list[list[int]] = []
    triangles = []
    for z, (left, right) in enumerate([(0, 2), (1, 3), (5, 7), (3, 4)]):
        i = len(positions)
        positions.extend([[left, -1, z], [right, -1, z], [right, 1, z], [left, 1, z]])
        triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    part = kata.Part(positions, triangles, regions={"outer": [5, 4]}, face_ids=np.arange(8) + 10)
    return kata.Character().with_part("skin", part)
