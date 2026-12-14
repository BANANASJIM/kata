"""Prescribe rigid boundary motion. Predict interior steps by harmonic extension."""

from collections.abc import Callable

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized

from .specimen import DATA, MM, Array, Config, Groups

MOTION = DATA["motion"]


def curve(angle: float, name: str) -> float:
    return float(np.interp(angle, MOTION["degrees"], MOTION[name]))


def rotate(angle: float) -> Array:
    s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def linked(points: Array, pins: Groups, head: Array, angle: float, girdle: Config) -> Array:
    joints = girdle["joints_mm"]
    base = np.array(joints["sternal"])
    ac = np.array(joints["acromion"])
    center = head + joints["head_offset"]
    samples = MOTION["degrees"]
    clavicle = rotate(float(np.interp(angle, samples, girdle["clavicle"])))
    scapula = rotate(float(np.interp(angle, samples, girdle["scapula"])))
    offset = (ac - base) @ clavicle + base
    goal = points.copy()
    ids = pins["clavicle.L"]
    goal[ids] = (points[ids] - base) @ clavicle + base
    ids = pins["scapula.L"]
    goal[ids] = (points[ids] - ac) @ scapula + offset
    for name in ["upper_arm.L", "elbow"]:
        ids = pins[name]
        goal[ids] = (points[ids] - center) @ rotate(angle - samples[0]) + (center - ac) @ scapula + offset
    return goal


def targets(points: Array, pins: Groups, head: Array, angle: float) -> Array:
    rest = MOTION["degrees"][0]
    shift = np.array([curve(angle, "head_shift_mm"), curve(angle, "head_lift_mm"), curve(angle, "head_forward_mm")])
    goal = points.copy()
    for group in ["upper_arm.L", "elbow"]:
        ids = pins[group]
        goal[ids] = (points[ids] - head) @ rotate(angle - rest) + head + shift
    origin = np.array(DATA["solids_mm"]["clavicle.L"][0][:3])
    ids = pins["clavicle.L"]
    goal[ids] = (points[ids] - origin) @ rotate(curve(angle, "clavicle")) + origin
    ids = pins["scapula.L"]
    pivot = np.array(MOTION["pivot_mm"])
    goal[ids] = (points[ids] - pivot) @ rotate(curve(angle, "scapula")) + pivot + shift * MOTION["scapula_follow"]
    return goal


def extension(points: Array, cells: Array, pins: Groups) -> Callable[[Array], Array]:
    prescribed = np.concatenate(list(pins.values()))
    free = np.setdiff1d(np.arange(len(points)), prescribed)
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    grad = np.linalg.inv(edges) @ np.column_stack((-np.ones(3), np.eye(3)))
    stiffness = grad.transpose(0, 2, 1) @ grad * np.linalg.det(edges)[:, None, None]
    row, col = np.broadcast_arrays(cells[:, :, None], cells[:, None, :])
    mat = coo_matrix((stiffness.ravel(), (row.ravel(), col.ravel())), shape=(len(points),) * 2).tocsc()
    solve = factorized(mat[free][:, free])

    def predict(delta: Array) -> Array:
        delta[free] = solve(-(mat[free][:, prescribed] @ delta[prescribed]))
        return delta / MM

    return predict
