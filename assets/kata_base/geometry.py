import numpy as np
from numpy.typing import NDArray

import kata

type F = NDArray[np.float64]
type Index = NDArray[np.int64]
type B = NDArray[np.bool_]


def unit(v: F) -> F:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0)


def split_seams(faces: Index, corners: F) -> tuple[Index, Index, F]:
    keys = np.column_stack([faces.reshape(-1).astype(np.float64), corners.reshape(-1, 2)])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1, 3), unique[:, 0].astype(np.int64), unique[:, 1:]


def dense_weights(joints: NDArray[np.uint16], weights: F, count: int) -> F:
    out = np.zeros((len(joints), count))
    np.add.at(out, (np.arange(len(joints))[:, None], joints.astype(np.int64)), weights)
    return out


def heads(character: kata.Character) -> dict[str, F]:
    skeleton = character.skeleton
    names = [] if skeleton is None else skeleton.names
    return dict(zip(names, kata.world_matrices(character)[:, :3, 3].astype(np.float64), strict=True))
