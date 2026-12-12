import numpy as np
from numpy.typing import NDArray

type F = NDArray[np.float64]
type Index = NDArray[np.int64]


def unit(v: F) -> F:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0)


def vertex_normals(points: F, faces: Index) -> F:
    face_normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    return unit(normals)


def split_seams(faces: Index, corners: F) -> tuple[Index, Index, F]:
    keys = np.column_stack([faces.reshape(-1).astype(np.float64), corners.reshape(-1, 2)])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1, 3), unique[:, 0].astype(np.int64), unique[:, 1:]


def top4(dense: F) -> tuple[Index, F]:
    dense = np.pad(dense, ((0, 0), (0, max(0, 4 - dense.shape[1]))))
    joints = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    values = np.clip(np.take_along_axis(dense, joints, axis=1), 0.0, None)
    return np.where(values > 0, joints, 0), values / values.sum(1, keepdims=True)


def dense_weights(joints: NDArray[np.uint16], weights: F, count: int) -> F:
    out = np.zeros((len(joints), count))
    np.add.at(out, (np.arange(len(joints))[:, None], joints.astype(np.int64)), weights)
    return out
