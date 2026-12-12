import numpy as np

import kata
from kata_base.geometry import F, Index, dense_weights
from kata_base.humanoid import worlds
from kata_base.manifest import Data

type Anchor = tuple[int, tuple[float, float, float]]


def anchor(faces: Index, vertex: int) -> Anchor:
    face = int(np.flatnonzero((faces == vertex).any(1))[0])
    weights = [0.0, 0.0, 0.0]
    weights[int(np.flatnonzero(faces[face] == vertex)[0])] = 1.0
    return face, (weights[0], weights[1], weights[2])


def joint_points(character: kata.Character) -> dict[str, F]:
    skeleton = character.skeleton
    return {} if skeleton is None else dict(zip(skeleton.names, worlds(skeleton)[:, :3, 3], strict=True))


def point(rule: Data, joints: dict[str, F]) -> F:
    return joints[rule.s("near")] + (rule.v("offset") if "offset" in rule else 0.0)


def regions(part: kata.Part, rules: Data, names: list[str]) -> dict[str, Index]:
    if part.joints is None or part.weights is None:
        return {}
    dense = dense_weights(part.joints, part.weights.astype(np.float64), len(names))
    faces = part.indices.astype(np.int64)
    out = {}
    for name in rules:
        rule = rules[name]
        share = dense[:, [names.index(j) for j in rule.names("joints")]].sum(1)
        out[name] = np.flatnonzero(share[faces].mean(1) >= rule.f("min"))
    return out


def welded(part: kata.Part) -> tuple[Index, Index]:
    _, index = np.unique(np.round(part.positions, 6), axis=0, return_inverse=True)
    index = index.ravel()
    return index, index[part.indices.astype(np.int64)]


def boundary_loops(faces: Index) -> list[Index]:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    reverse = {(int(b), int(a)) for a, b in edges}
    following = {int(a): int(b) for a, b in edges if (int(a), int(b)) not in reverse}
    loops = []
    while following:
        start, step = following.popitem()
        loop = [start]
        while step != start:
            loop.append(step)
            step = following.pop(step)
        loops.append(np.array(loop))
    return loops


def chain(loop: Index, points: F, rule: Data) -> Index:
    x = points[loop, 0]
    ends = (
        [int(np.argmin(np.abs(x))), int(np.argmax(np.abs(x)))]
        if rule.s("from") == "inner"
        else [int(np.argmin(x)), int(np.argmax(x))]
    )
    a, b = ends
    first = np.roll(loop, -a)[: (b - a) % len(loop) + 1]
    second = np.roll(loop, -b)[: (a - b) % len(loop) + 1][::-1]
    upper, lower = (first, second) if points[first, 1].mean() >= points[second, 1].mean() else (second, first)
    return upper if rule.s("side") == "upper" else lower


def correspondences(part: kata.Part, rules: Data, joints: dict[str, F]) -> dict[str, Index]:
    index, faces = welded(part)
    first = np.full(index.max() + 1, -1)
    first[index[::-1]] = np.arange(len(index))[::-1]
    points = np.zeros((index.max() + 1, 3))
    points[index] = part.positions
    loops = boundary_loops(faces)
    out = {}
    for name in rules:
        rule = rules[name]
        target = point(rule, joints)
        loop = min(loops, key=lambda loop: float(np.linalg.norm(points[loop].mean(0) - target)))
        out[name] = first[chain(loop, points, rule)]
    return out


def annotate(character: kata.Character, manifest: Data) -> kata.Character:
    spec = manifest["vocabulary"]
    path = spec.s("part")
    part = character.part(path)
    joints = joint_points(character)
    names = list(joints)
    faces = part.indices.astype(np.int64)
    marks = {}
    for name in spec["landmarks"]:
        target = point(spec["landmarks"][name], joints)
        marks[name] = anchor(faces, int(np.linalg.norm(part.positions - target, axis=1).argmin()))
    for name, ids in correspondences(part, spec["correspondences"], joints).items():
        for k, vertex in enumerate(ids):
            marks[f"{name}.{k:02d}"] = anchor(faces, int(vertex))
    return character.with_part(path, part.replace(regions=regions(part, spec["regions"], names), landmarks=marks))
