import numpy as np

import kata
from kata_base.geometry import F, dense_weights, top4


def kept(skeleton: kata.Skeleton, keep: set[str]) -> list[int]:
    missing = sorted(keep - set(skeleton.names))
    if missing:
        msg = f"bones {missing} are not in the skeleton; bones: {', '.join(skeleton.names)}"
        raise ValueError(msg)
    return [index for index, name in enumerate(skeleton.names) if name in keep]


def owner(parents: list[int], index: int, keep: set[int]) -> int:
    while index not in keep:
        index = parents[index]
    return index


def worlds(skeleton: kata.Skeleton) -> F:
    out = np.zeros((len(skeleton.names), 4, 4))
    for index, parent in enumerate(skeleton.parents):
        local = trs(skeleton.translations[index], skeleton.rotations[index], skeleton.scales[index])
        out[index] = local if parent < 0 else out[parent] @ local
    return out


def trs(t: F, q: F, s: F) -> F:
    x, y, z, w = q
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    out = np.eye(4)
    out[:3, :3] = rotation * s
    out[:3, 3] = t
    return out


def quaternion(m: F) -> F:
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([x, y, z, w])


def prune(character: kata.Character, keep: set[str]) -> kata.Character:
    skeleton = character.skeleton
    if skeleton is None:
        msg = "the character has no skeleton to prune"
        raise ValueError(msg)
    indices = kept(skeleton, keep)
    parents = [int(p) for p in skeleton.parents]
    survivors = set(indices)
    target = [owner(parents, index, survivors) for index in range(len(parents))]
    new_index = {old: new for new, old in enumerate(indices)}
    world = worlds(skeleton)
    new_parents = [-1 if parents[i] < 0 else new_index[owner(parents, parents[i], survivors)] for i in indices]
    locals_ = [
        world[i] if p < 0 else np.linalg.inv(world[indices[p]]) @ world[i]
        for i, p in zip(indices, new_parents, strict=True)
    ]
    pruned = kata.Skeleton(
        [skeleton.names[i] for i in indices],
        new_parents,
        [m[:3, 3] for m in locals_],
        [quaternion(m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)) for m in locals_],
        [np.linalg.norm(m[:3, :3], axis=0) for m in locals_],
        skeleton.inverse_binds[indices],
    )
    merge = np.zeros((len(parents), len(indices)))
    merge[np.arange(len(parents)), [new_index[t] for t in target]] = 1.0
    result = character
    for path in character.parts():
        part = character.part(path)
        if part.joints is None or part.weights is None:
            continue
        dense = dense_weights(part.joints, part.weights.astype(np.float64), len(parents)) @ merge
        joints, weights = top4(dense)
        result = result.with_part(path, part.replace(joints=joints, weights=weights))
    return result.with_skeleton(pruned)
