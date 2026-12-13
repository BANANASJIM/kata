import re
from pathlib import Path

import numpy as np

import kata
from kata_base.geometry import F, Index
from kata_base.manifest import load
from kata_base.mature.rig import RULES
from kata_base.vocabulary import Anchor, anchor

PARTS = load(Path(__file__).with_name("parts.json"))
type Classification = tuple[str, str, str]


def compact(part: kata.Part) -> kata.Part:
    joints = part.joints
    if joints is not None and part.weights is not None:
        joints = np.where(part.weights > 0, joints, 0)
    used, indices = np.unique(part.indices, return_inverse=True)
    if len(used) == len(part.positions):
        return part.replace(joints=joints, source=part.source)
    return part.replace(
        positions=part.positions[used],
        indices=indices.reshape(part.indices.shape),
        normals=None if part.normals is None else part.normals[used],
        uvs=None if part.uvs is None else part.uvs[used],
        joints=None if joints is None else joints[used],
        weights=None if part.weights is None else part.weights[used],
        attributes={name: values[used] for name, values in part.attributes.items()},
        morphs={
            name: kata.Morph(m.positions[used], None if m.normals is None else m.normals[used])
            for name, m in part.morphs.items()
        },
        source=part.source,
    )


def influences(part: kata.Part) -> Index:
    if part.joints is None or part.weights is None:
        return np.empty(0, dtype=np.int64)
    return part.joints[np.arange(len(part.positions)), part.weights.argmax(axis=1)].astype(np.int64)


def classify(path: str, part: kata.Part, joints: list[str], points: dict[str, F]) -> Classification:
    for source, value in (("material", part.material), ("path", path)):
        for role, pattern in PARTS["names"].raw().items():
            if value and re.search(pattern, value, re.IGNORECASE):
                return role, "high", source
    for role, pattern in PARTS["joints"].raw().items():
        if any(re.search(pattern, joint, re.IGNORECASE) for joint in joints):
            return role, "medium", "skin joints"
    if {"leftEye", "rightEye"} <= points.keys() and len(part.positions):
        cfg = PARTS["geometry"]
        span = points["leftEye"][0] - points["rightEye"][0]
        width, height, _ = np.ptp(part.positions, axis=0)
        w_min, w_max = span * cfg.v("face_width_in_eye_spans")
        h_min, h_max = span * cfg.v("face_height_in_eye_spans")
        low, high = part.positions[:, 1].min(), part.positions[:, 1].max()
        if w_min < width < w_max and h_min < height < h_max and low < points["leftEye"][1] < high:
            return "face", "medium", "eye bounds"
    if re.search("body", part.material or path, re.IGNORECASE) or (
        len(part.positions) and np.ptp(part.positions[:, 1]) >= PARTS["geometry"].f("min_skin_span")
    ):
        return "body", "low", "possible mixed surface"
    return "unknown", "low", "unrecognized"


def joint_regions(skeleton: kata.Skeleton, bones: dict[str, str]) -> dict[str, Index]:
    names, parents = skeleton.names, skeleton.parents
    human = {names.index(name): bone for bone, name in bones.items()}
    groups: dict[str, list[int]] = {}
    for i in range(len(names)):
        joint = i
        while joint >= 0 and joint not in human:
            joint = int(parents[joint])
        if joint not in human:
            continue
        bone = human[joint]
        suffix = ""
        for side, tags in RULES["sides"].raw().items():
            if bone.startswith(side):
                bone, suffix = bone.removeprefix(side), "." + tags["s"]
        for region, pattern in PARTS["regions"].raw().items():
            if re.fullmatch(pattern, bone):
                groups.setdefault(region + suffix, []).append(i)
    return {k: np.array(v, dtype=np.int64) for k, v in groups.items()}


def body_regions(part: kata.Part, ids: Index, groups: dict[str, Index], points: dict[str, F]) -> dict[str, Index]:
    if not len(ids):
        return {}
    out = {}
    for name, joints in groups.items():
        selected = np.isin(ids, joints)[part.indices]
        if name == "scalp":
            if "leftEye" not in points:
                continue
            selected &= part.positions[part.indices, 1] >= points["leftEye"][1]
        hits = np.flatnonzero(selected.sum(axis=1) > selected.shape[1] / 2)
        if len(hits):
            out[name] = hits
    return out


def body_marks(part: kata.Part, regions: dict[str, Index], points: dict[str, F]) -> dict[str, Anchor]:
    result = {}
    faces = part.indices.astype(np.int64)
    for side, tags in RULES["sides"].raw().items():
        for name, bone in PARTS["landmarks"].raw().items():
            target = points.get(side + bone)
            if target is None:
                continue
            idx = int(np.linalg.norm(part.positions - target, axis=1).argmin())
            if np.linalg.norm(part.positions[idx] - target) <= PARTS["geometry"].f("landmark_radius"):
                result[name + "." + tags["s"]] = anchor(faces, idx)
    if "scalp" in regions:
        scalp = faces[regions["scalp"]].ravel()
        result["crown"] = anchor(faces, int(scalp[part.positions[scalp, 1].argmax()]))
    return result
