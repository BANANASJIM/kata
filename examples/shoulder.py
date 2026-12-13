"""Build an editable shoulder template from mapped A-pose skin. All lengths below use half the shoulder span."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import kata

type Array = NDArray[np.float64]
type Faces = NDArray[np.uint32]
type Definition = dict[str, Any]

SKIN = "body.skin"
CAP_CEILING = 0.69
CAP_BAND = 0.05
SIDES = {"L": 1, "R": -1}


@dataclass(frozen=True)
class Profile:
    """Art direction in the local shoulder frame. Keep some of the input slope across different builds."""

    height: float = 0.362
    retain: float = 0.38
    spread: float = 0.052
    trapezius: float = 0.085
    clavicle: float = 0.044
    scapula: float = 0.075
    deltoid: float = 0.046
    axilla: float = 0.013
    socket_depth: float = 0.35
    collar_depth: float = 0.205
    smoothing: int = 9


def frame(character: kata.Character) -> tuple[Array, float, Array]:
    rig = character.skeleton
    if rig is None:
        msg = "Supply rigged A-pose skin with clavicle, upper_arm and chest bones"
        raise ValueError(msg)
    bones = character.mapping["bones"]
    world = kata.world_matrices(character).astype(float)

    def endpoints(bone: str) -> Array:
        keys = [f"{bone}.{side}" for side in SIDES]
        return world[[rig.names.index(bones.get(key, key)) for key in keys], :3, 3]

    upper = endpoints("upper_arm")
    left, right = upper
    span = float(left[0] - right[0])
    if span <= 0:
        msg = "Turn the A-pose to face +Z with upper_arm.L at +X"
        raise ValueError(msg)
    axis = (endpoints("forearm") - upper) / (span / 2)
    if not np.all(np.linalg.norm(axis, axis=1)):
        msg = "Upper arm and forearm origins must be distinct"
        raise ValueError(msg)
    return (left + right) / 2, span / 2, axis


def step(x: Array, start: float, end: float) -> Array:
    t = ((x - start) / (end - start)).clip(0, 1)
    return np.asarray(t * t * (3 - 2 * t))


def bell(x: Array, center: float | Array, width: float) -> Array:
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def fair(points: Array, faces: Faces, mask: Array, steps: int) -> Array:
    """Relax along the one-ring with clamped cotangent weights, including the parameter columns."""
    i, j, k = (np.roll(faces, n, axis=1).ravel() for n in range(3))
    u, v = points[i, :3] - points[k, :3], points[j, :3] - points[k, :3]
    area = np.linalg.norm(np.cross(u, v), axis=1)
    cot = (u * v).sum(1) / np.maximum(area, np.finfo(float).eps)
    i, j = np.r_[i, j], np.r_[j, i]
    weight = np.tile(cot, 2).clip(0.03, 5)
    weight /= np.bincount(i, weight)[i]
    use = mask[i] > 0
    i, j, weight = i[use], j[use], weight[use]
    for _ in range(steps):
        shift = np.zeros_like(points)
        np.add.at(shift, i, (points[j] - points[i]) * weight[:, None])
        points += mask[:, None] * shift
    return points


def silhouette(x: Array, y: Array, faces: Faces, samples: Array) -> Array:
    """Intersect projected edges with vertical lines. Share the higher envelope across both shoulders."""
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    keep = (y[i] < CAP_CEILING) & (y[j] < CAP_CEILING) & (x[i] < samples[-1])
    i, j = i[keep], j[keep]

    def height(at: float) -> float:
        crossed = (x[i] <= at) & (x[j] > at)
        a, b = i[crossed], j[crossed]
        return float((y[a] + (y[b] - y[a]) * (at - x[a]) / (x[b] - x[a])).max(initial=-np.inf))

    top = np.array([height(s) for s in samples])
    hit = np.isfinite(top)
    if not hit.any():
        msg = "No shoulder contour in the upper-arm frame"
        raise ValueError(msg)
    return np.asarray(np.interp(samples, samples[hit], top[hit]))


def contour(x: Array, y: Array, faces: Faces, style: Profile) -> tuple[Array, Array, Array, float]:
    """Join an exponential neck slope and a soft hinge over the arm, then fade the correction into the shaft."""
    samples = np.arange(0.33, 2.1, 0.025)
    top = silhouette(x, y, faces, samples)
    height = style.height + style.retain * (float(np.interp(1, samples, top)) - style.height)
    neck = np.exp(-3.65 * (samples - 0.5))
    cap = height + neck * style.trapezius - 0.090 * np.logaddexp(0, (samples - 1.18) / 0.084)
    delta = np.convolve(np.pad(cap - top, 2, mode="edge"), [0.08, 0.24, 0.36, 0.24, 0.08], mode="valid")
    lift = step(x, 0.26, 0.61) * step(x, 2.32, 1.24) * step(y - np.interp(x, samples, top), -1.04, -0.10)
    lift *= step(y, 0.87, 0.6)
    return np.interp(x, samples, delta) * lift, lift, np.interp(x, samples, neck) * lift, height


def relief(x: Array, y: Array, nz: Array, height: float) -> dict[str, Array]:
    return {
        "scapula": bell(x, 0.64, 0.23) * bell(y, -0.19 + 0.50 * (x - 0.55), 0.22) * step(-nz, 0, 0.6),
        "deltoid": bell(x, 1.24, 0.24) * bell(y, height - 0.35, 0.29),
        "axilla": bell(x, 1.02, 0.22) * bell(y, -0.51, 0.22),
    }


def shape(q: Array, faces: Faces, free: Array, style: Profile) -> tuple[Array, dict[str, Array]]:
    x, y, _ = q.T
    width = step(abs(x), 0.32, 1.1) * step(abs(x), 2.12, 1.32) * step(y, -0.95, -0.22) * step(y, 0.78, 0.39)
    width *= free * np.sign(x)
    u = abs(x + width * style.spread)
    correction, lift, neck, height = contour(u, y, faces, style)
    v = y + correction * free
    normals = kata.vertex_normals(q, faces).astype(float)
    forms = relief(u, v, normals[:, 2], height)
    mask = free * step(y, 0.72, 0.42) * step(y, -1.26, -0.67) * step(u, 2.4, 1.66)
    columns = {key: normals * (field * mask)[:, None] for key, field in forms.items()}
    rest = q.copy()
    rest[:, 0] += width * style.spread
    rest[:, 1] = v
    for key, column in columns.items():
        rest += getattr(style, key) * column
    columns["spread"] = width[:, None] * [1, 0, 0]
    columns["lift"] = (lift * free)[:, None] * [0, 1, 0]
    columns["trapezius"] = (neck * free)[:, None] * [0, 1, 0]
    relax = 0.24 * bell(abs(x), 1.25, 0.58) * bell(y, -0.22, 0.55) + 0.32 * bell(u, 0.47, 0.35) * bell(v, 0.18, 0.27)
    relax += 0.29 * forms["axilla"] + 0.08 * forms["deltoid"]
    values = fair(np.column_stack([rest, *columns.values()]), faces, relax * mask, style.smoothing)
    surface, *basis = np.hsplit(values, 1 + len(columns))
    delta = dict(zip(columns, basis, strict=True))
    delta["clavicle"] = collar_column(surface, faces, height, mask)
    surface += delta["clavicle"] * style.clavicle
    result = fair(np.column_stack([surface, *delta.values()]), faces, 0.42 * mask, 2)
    rest, *basis = np.hsplit(result, len(delta) + 1)
    return rest, dict(zip(delta, basis, strict=True))


def collar_column(surface: Array, faces: Faces, height: float, mask: Array) -> Array:
    x, y, _ = surface.T
    x = abs(x)
    normal = kata.vertex_normals(surface, faces).astype(float)
    front = step(normal[:, 2], 0, 0.54)
    ridge = height - 0.28 + 0.28 * x - 0.105 * x * x
    relief = bell(y, ridge, 0.099) - 0.21 * bell(y, ridge - 0.14, 0.095)
    notch = bell(x, 0, 0.073) * bell(y, height - 0.31, 0.098)
    weight = relief * step(x, 0.025, 0.19) * step(x, 1.03, 0.8) - 0.62 * notch
    return normal * (weight * front * mask)[:, None]


def anchors(character: kata.Character, style: Profile, definition: Definition) -> kata.Character:
    """Sample opposing faces through each pivot. Save material coordinates so they travel with subsequent edits."""
    origin, scale, _ = frame(character)
    mesh = character.part(SKIN)
    x, y, _ = ((mesh.positions - origin) / scale).T
    marks = mesh.landmarks
    targets = definition.setdefault("joint_anchors", {})
    rays = np.array([[0, 0, 1], [0, 0, -1]])
    socket = 1 + style.spread
    for side, sign in SIDES.items():
        band = np.flatnonzero((abs(sign * x - socket) < CAP_BAND) & (y < CAP_CEILING))
        if not band.size:
            msg = f"No cap above upper_arm.{side}, adjust spread"
            raise ValueError(msg)
        peak = band[y[band].argmax()]
        top = y[peak]
        face, corner = np.argwhere(mesh.indices == peak)[0]
        marks[f"girdle.acromion.{side}"] = (int(face), tuple(np.eye(3)[corner]))
        for bone, lateral, depth, front in (
            ("upper_arm", socket, style.socket_depth, 0.5),
            ("clavicle", 0.115, style.collar_depth, 0.65),
        ):
            center = origin + scale * np.array([sign * lateral, top - depth, 0])
            plane = {"origin": center.tolist(), "normal": [1, 0, 0], "rays": rays.tolist()}
            hits = kata.surface_section(character, SKIN, plane)["radii"]
            if not all(hits):
                msg = f"Open section at {bone}.{side}, adjust spread or pivot depth"
                raise ValueError(msg)
            surface = center + rays * np.array([row[0] for row in hits])[:, None]
            hit = kata.closest_points(character, SKIN, surface)
            mix = []
            for i, (label, fraction) in enumerate([("front", front), ("back", 1 - front)]):
                name = f"{bone}.{label}.{side}"
                marks[name] = (int(hit["face"][i]), tuple(hit["barycentric"][i]))
                mix.append([{"landmark": [SKIN, name]}, fraction])
            targets[f"{bone}.{side}"] = {"mix": mix}
    measures = definition.setdefault("measures", {})
    measures["girdle.acromion_span_m"] = {"span": [{"landmark": [SKIN, f"girdle.acromion.{side}"]} for side in SIDES]}
    measures["girdle.socket_span_m"] = {"span": [{"joint": f"upper_arm.{side}"} for side in SIDES]}
    return character.with_part(SKIN, mesh.replace(landmarks=marks))


def weights(character: kata.Character, free: Array) -> kata.Part:
    """Broader arm transition on the compressing side, chest support under the axilla."""
    origin, scale, _ = frame(character)
    mesh = character.part(SKIN)
    rig = character.skeleton
    if mesh.joints is None or mesh.weights is None or rig is None:
        msg = "Supply skinned body geometry"
        raise ValueError(msg)
    joints, values = mesh.joints.copy(), mesh.weights.copy()
    lateral, y, _ = ((mesh.positions - origin) / scale).T
    bones = character.mapping["bones"]
    for side, sign in SIDES.items():
        x = lateral * sign
        arm = 1 / (1 + np.exp(-(3.4 + 1.3 * step(y, 0.22, -0.18)) * (x + 0.08 * y - 1.08)))
        collar = step(x, 0.16, 0.7) * step(y, -0.88, -0.07)
        fade = free * step(x, 0.22, 0.54) * step(x, 2.10, 1.32) * step(y, -0.99, -0.36) * step(y, 0.65, 0.36)
        ids = fade > 0
        dense = np.zeros((ids.sum(), len(rig.names)), np.float32)
        np.add.at(dense, (np.arange(ids.sum())[:, None], joints[ids]), values[ids] * (1 - fade[ids, None]))
        for key, amount in (
            ("chest", (1 - collar) * (1 - arm)),
            (f"clavicle.{side}", collar * (1 - arm)),
            (f"upper_arm.{side}", arm),
        ):
            dense[:, rig.names.index(bones.get(key, key))] += (amount * fade)[ids]
        joints[ids], values[ids] = kata.pack_weights(dense)
    return mesh.replace(joints=joints, weights=values)


def template(character: kata.Character, style: Profile = Profile()) -> kata.Character:
    origin, scale, axes = frame(character)
    mesh = character.part(SKIN)
    faces = mesh.indices
    free = np.ones(len(mesh.positions))
    for loop in kata.boundary_loops(mesh.positions, faces):
        free[loop] = 0
    local = (mesh.positions - origin) / scale
    along = np.zeros(len(local))
    for axis, sign in zip(axes, SIDES.values(), strict=True):
        half = local[:, 0] * sign > 0
        along[half] = (local[half] - [sign, 0, 0]) @ axis / (axis @ axis)
    free *= step(along, 0.9, 0.33)
    new, columns = shape(local, faces, free, style)
    positions = (mesh.positions + (new - local) * scale).astype(np.float32)
    normals = kata.vertex_normals(positions, faces)
    if mesh.normals is not None:
        fixed = (free == 0) | np.all(positions == mesh.positions, axis=1)
        normals[fixed] = mesh.normals[fixed]
    source = mesh.source
    definition: Definition = (
        source["params"]
        if source and source["op"] == "param_template"
        else {
            "kind": "body",
            "controls": {},
            "steps": 4,
            "radius_m": scale * 0.15,
        }
    )
    morphs = mesh.morphs
    for key, column in columns.items():
        name = f"girdle.{key}"
        morphs["param." + name] = kata.Morph(column * scale)
        definition["controls"][name] = {
            "unit": "half shoulder span",
            "region": "shoulder",
            "kind": "position" if key in {"lift", "spread"} else "relief",
            "default": 0,
            "range": [-0.025, 0.025],
            "penalty_m": scale * 0.2,
        }
    shaped = character.with_part(SKIN, mesh.replace(positions=positions, normals=normals, morphs=morphs))
    marked = anchors(shaped, style, definition)
    fitted = kata.rig_refit(marked, definition["joint_anchors"])
    skin = weights(fitted, free)
    return fitted.with_part(SKIN, skin.replace(source={"op": "param_template", "params": definition}))


def quat(turn: Definition) -> Array:
    axis = np.asarray(turn["axis"], dtype=float)
    if not np.linalg.norm(axis):
        msg = "Rotation axis cannot be zero"
        raise ValueError(msg)
    half = np.radians(turn["degrees"]) / 2
    return np.asarray([*(axis / np.linalg.norm(axis) * np.sin(half)), np.cos(half)])


def product(first: Array, second: Array) -> Definition:
    u, v = first[:3], second[:3]
    vector = first[3] * v + second[3] * u + np.cross(u, v)
    length = np.linalg.norm(vector)
    angle = 2 * np.arctan2(length, first[3] * second[3] - u @ v)
    return {"axis": (vector / length).tolist() if length else [1, 0, 0], "degrees": float(np.degrees(angle))}


def share_swing(character: kata.Character, pose: Definition, lift: float = 0.22, reach: float = 0.16) -> Definition:
    """Recruit the clavicle for elevation and protraction without changing upper arm world rotation."""
    bones = dict(pose.get("bones", {}))
    _, _, axes = frame(character)
    for arm, (side, sign) in zip(axes, SIDES.items(), strict=True):
        key, collar = f"upper_arm.{side}", f"clavicle.{side}"
        if key not in bones:
            continue
        turn = quat(bones[key])
        rest = arm / np.linalg.norm(arm)
        v = turn[:3]
        end = rest + 2 * np.cross(v, turn[3] * rest + np.cross(v, rest))
        up, forward = np.arcsin(end[1:].clip(-1, 1))
        forward -= np.arcsin(rest[2])
        up -= max(0, np.arcsin(rest[1]))
        axis = sign * np.array([0, -reach * max(0, forward), lift * max(0, up)])
        angle = np.linalg.norm(axis)
        if angle:
            extra = quat({"axis": axis, "degrees": np.degrees(angle)})
            base = quat(bones[collar]) if collar in bones else np.array([0.0, 0.0, 0.0, 1.0])
            # Adjacent turns are rest-world deltas. C * Q * inverse(Q) * A preserves C * A.
            bones[collar] = product(base, extra)
            bones[key] = product(extra * [-1, -1, -1, 1], turn)
    return pose | {"bones": bones}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skin", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    file = args.directory / "template.glb"
    template(kata.load(args.skin)[0]).save(file)
    kata.param_generate(file).save(args.directory / "base.glb")


if __name__ == "__main__":
    main()
