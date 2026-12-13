import numpy as np

import kata
from kata_base.geometry import F, Index
from kata_base.manifest import Data
from kata_base.mature.parts import PARTS
from kata_base.vocabulary import Anchor, anchor, chain

RULES = PARTS["loops"]


def feature(loop: F, center: F, width: float) -> str | None:
    x, y, _ = (loop.mean(axis=0) - center) / width
    w, h, _ = np.ptp(loop, axis=0) / width
    low, high = RULES.v("eye_width")
    short, tall = RULES.v("eye_height")
    if low <= w <= high and short <= h <= tall and abs(y) < RULES.f("eye_offset") and abs(x) > w / 2:
        return "eye.L" if x > 0 else "eye.R"
    low, high = RULES.v("mouth_width")
    near, far = RULES.v("mouth_offset")
    if low <= w <= high and near <= -y <= far and abs(x) < w / 2:
        return "mouth"
    return None


def find_loops(part: kata.Part, points: F, center: F, width: float) -> dict[str, Index]:
    loops: dict[str, Index] = {}
    for boundary in kata.boundary_loops(points, part.indices):
        loop = boundary.astype(np.int64)
        name = feature(points[loop], center, width)
        if name and len(loop) >= part.indices.shape[1] and (name not in loops or len(loop) > len(loops[name])):
            loops[name] = loop
        if np.ptp(points[loop, 0]) > width * RULES.f("hairline_min_width"):
            loop = np.roll(loop, -points[loop, 1].argmin())
            front = loop[points[loop, 1] > center[1] + width * RULES.f("hairline_rise")]
            if len(front):
                loops["hairline"] = front if points[front[0], 0] < points[front[-1], 0] else front[::-1]
    return loops


def annotate_face(
    part: kata.Part, joints: dict[str, F], opened: kata.Part
) -> tuple[dict[str, Index], dict[str, Anchor]]:
    if not {"leftEye", "rightEye"} <= joints.keys() or not len(part.positions):
        return {}, {}
    center = (joints["leftEye"] + joints["rightEye"]) / 2
    points = part.positions.astype(np.float64)
    width = float(np.ptp(points[:, 0]))
    if not width:
        return {}, {}
    loops = find_loops(part, points, center, width)
    if not {"eye.L", "eye.R", "mouth"} <= loops.keys():
        return {}, {}
    faces = part.indices.astype(np.int64)
    regions = {"face": np.arange(len(faces), dtype=np.int64)}
    vertices = {}
    for name, loop in loops.items():
        if name == "hairline":
            vertices.update({f"hairline.{i:02d}": int(v) for i, v in enumerate(loop)})
            continue
        region = "lips" if name == "mouth" else name.replace("eye.", "eyelid.")
        regions[region] = np.flatnonzero(np.isin(faces, loop).any(axis=1))
        reference = points - center
        if name == "mouth":
            reference[:, 1] = opened.positions[:, 1]
        for side in ("upper", "lower"):
            rule = RULES[side]
            if name == "mouth":
                rule = Data({"from": "left", "side": side})
            ids = chain(loop, reference, rule)
            vertices.update({f"{name}.{side}.{i:02d}": int(v) for i, v in enumerate(ids)})
            ends = ("R", "L") if name == "mouth" else ("inner", "outer")
            vertices[f"{name}.{ends[0]}"] = int(ids[0])
            vertices[f"{name}.{ends[1]}"] = int(ids[-1])
    mid = np.abs(points[:, 0] - center[0]) < width * RULES.f("nose_width")
    nose = np.flatnonzero(mid & (points[:, 1] <= center[1]) & (points[:, 1] > points[loops["mouth"], 1].max()))
    if len(nose):
        vertices["nose.tip"] = int(nose[points[nose, 2].argmax()])
    vertices["chin"] = int(points[:, 1].argmin())
    return regions, {name: anchor(faces, v) for name, v in vertices.items()}
