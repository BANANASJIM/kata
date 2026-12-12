import numpy as np

import kata
from kata_base.geometry import F, dense_weights, unit, vertex_normals
from kata_base.humanoid import worlds
from kata_base.manifest import Data, Params, curve


def scales(manifest: Data, params: Params, names: list[str]) -> tuple[F, F]:
    length, girth = np.ones(len(names)), np.ones(len(names))
    bones = manifest["retarget"]["bones"]
    for pattern in bones:
        spec = bones[pattern]
        targets = (
            [pattern.format(side=side) for side in manifest["retarget"].names("sides")]
            if "{side}" in pattern
            else [pattern]
        )
        for name in targets:
            index = names.index(name)
            for param in spec:
                for factor, values in (("length", length), ("girth", girth)):
                    if factor in spec[param]:
                        values[index] *= curve(spec[param][factor], params[param])
    return length, girth


def axes(heads: F, parents: list[int]) -> F:
    out = np.zeros_like(heads)
    for child, parent in enumerate(parents):
        if parent >= 0:
            out[parent] += heads[child] - heads[parent]
    leaf = np.linalg.norm(out, axis=1) == 0
    out[leaf] = heads[leaf] - heads[np.maximum(parents, 0)][leaf]
    return unit(out)


def frames(length: F, girth: F, direction: F) -> F:
    along = direction[:, :, None] * direction[:, None, :]
    return length[:, None, None] * along + girth[:, None, None] * (np.eye(3) - along)


def reshape(character: kata.Character, manifest: Data, params: Params) -> kata.Character:
    skeleton = character.skeleton
    if skeleton is None:
        msg = "retarget needs a skeleton"
        raise ValueError(msg)
    parents = [int(p) for p in skeleton.parents]
    heads = worlds(skeleton)[:, :3, 3]
    length, girth = scales(manifest, params, skeleton.names)
    shape = frames(length, girth, axes(heads, parents))
    moved = heads.copy()
    for index, parent in enumerate(parents):
        if parent >= 0:
            moved[index] = moved[parent] + shape[parent] @ (heads[index] - heads[parent])
    parts = {path: character.part(path) for path in character.parts()}
    placed = {path: deform(part, heads, moved, shape) for path, part in parts.items()}
    top = max(float(points[:, 1].max()) for points, _ in placed.values())
    factor = params[manifest["retarget"].s("height")] / top
    moved *= factor
    result = character
    for path, (points, morphs) in placed.items():
        part = parts[path]
        new_points = points * factor
        result = result.with_part(
            path,
            part.replace(
                positions=new_points,
                normals=None if part.normals is None else normals_like(part, new_points),
                morphs={name: kata.Morph(delta * factor, part.morphs[name].normals) for name, delta in morphs.items()},
            ),
        )
    local = moved - np.where(np.array(parents)[:, None] >= 0, moved[parents], 0.0)
    binds = np.tile(np.eye(4), (len(parents), 1, 1))
    binds[:, :3, 3] = -moved
    return result.with_skeleton(skeleton.replace(translations=local, inverse_binds=binds))


def deform(part: kata.Part, heads: F, moved: F, shape: F) -> tuple[F, dict[str, F]]:
    points = part.positions.astype(np.float64)
    if part.joints is None or part.weights is None:
        return points, {name: m.positions.astype(np.float64) for name, m in part.morphs.items()}
    dense = dense_weights(part.joints, part.weights.astype(np.float64), len(heads))
    linear = np.einsum("vb,bij->vij", dense, shape)
    out = dense @ moved + np.einsum("vij,vj->vi", linear, points) - np.einsum("vb,bij,bj->vi", dense, shape, heads)
    morphs = {name: np.einsum("vij,vj->vi", linear, m.positions.astype(np.float64)) for name, m in part.morphs.items()}
    return out, morphs


def normals_like(part: kata.Part, points: F) -> F:
    welded, index = np.unique(np.round(part.positions, 6), axis=0, return_inverse=True)
    faces = index.ravel()[part.indices.astype(np.int64)]
    positions = np.zeros((len(welded), 3))
    positions[index.ravel()] = points
    return vertex_normals(positions, faces)[index.ravel()]
