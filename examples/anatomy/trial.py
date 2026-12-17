"""Compare the same material skin on coarse, refined and independent controls."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import kata

from .motion import MOTION, rotate
from .specimen import DATA, MM, Array, Config, skin_part


def sample(skin: kata.Part, level: int) -> tuple[kata.Part, csr_matrix]:
    view, info = kata.subd_evaluate(skin, level, derivatives=True)
    jac = info["jacobian"]
    return view, csr_matrix((jac["weights"], jac["indices"], jac["offsets"]))


def refine(quads: Array) -> tuple[Array, csr_matrix]:
    """One uniform Catmull-Clark step, with smooth open boundaries."""
    n = int(quads.max()) + 1
    a = quads.ravel()
    b = np.roll(quads, -1, axis=1).ravel()
    pairs, e, count = np.unique(np.sort(np.stack((a, b), axis=1)), axis=0, return_inverse=True, return_counts=True)
    edge = e.reshape(quads.shape) + n
    face = np.arange(len(quads)) + n + len(pairs)
    result = np.stack((quads, edge, np.broadcast_to(face[:, None], quads.shape), np.roll(edge, 1, axis=1)), axis=2)
    corners = np.repeat(quads, 4, axis=0).ravel()
    boundary = pairs[count == 1]
    inside = np.ones(n)
    inside[boundary] = 0
    degree = np.bincount(a, minlength=n)
    d = inside[a] / degree[a] ** 2
    # Face centroids, edge points, then the old points: (F + 2R + (valence - 3)P) / valence inside.
    entries = [
        (np.repeat(face, 4), a, np.full(len(a), 0.25)),
        (np.repeat(edge.ravel(), 4), corners, np.repeat((count[e.ravel()] > 1) / 16, 4)),
        (np.repeat(np.arange(len(pairs)) + n, 2), pairs.ravel(), np.repeat(0.5 / count, 2)),
        (np.arange(n), np.arange(n), np.where(inside, 1 - 2 / degree, 0.75)),
        (a, b, d),
        (np.repeat(a, 4), corners, np.repeat(d / 4, 4)),
        (boundary.ravel(), boundary[:, ::-1].ravel(), np.full(boundary.size, 0.125)),
    ]
    row, col, weight = map(np.concatenate, zip(*entries, strict=True))
    return result.reshape(-1, 4), csr_matrix((weight, (row, col)))


def configure(
    skin: kata.Part, settings: Config, mode: str, level: int
) -> tuple[kata.Part, kata.Part, csr_matrix | None]:
    view, basis = sample(skin, level)
    if mode == "coarse":
        settings["level"] = level
        return skin, view, None
    if mode == "free":
        cage = view
        lift = basis
        settings["level"] = 0
    else:
        quads, lift = refine(skin.indices.reshape(-1, 6)[:, [0, 1, 2, 5]].astype(np.int64))
        cage = skin_part((lift @ skin.positions) * MM, quads)
        settings["level"] = level - 1
        refined, _ = sample(cage, level - 1)
        distance, order = cKDTree(view.positions).query(refined.positions)
        np.testing.assert_allclose(distance, 0, atol=np.finfo(np.float32).eps)
        basis = basis[order]
        view = refined
    settings["anchors"] = [list(zip(r.indices.tolist(), r.data.tolist(), strict=True)) for r in basis]
    return cage, view, lift


def contacts(skin: kata.Part, view: kata.Part, head: Array, probe: Config) -> list[tuple[list[int], float, float]]:

    source = kata.subd_evaluate(skin, DATA["coarse_level"])[0].positions * MM
    arm = np.where((source[:, 0] > probe["arm_x"]) & (source[:, 1] < probe["arm_y"]))[0]
    wall = np.where((source[:, 0] < probe["wall_x"]) & (source[:, 1] < probe["wall_y"]))[0]
    lowered = (source[arm] - head) @ rotate(probe["press_deg"] - MOTION["degrees"][0]) + head
    near = cKDTree(source[wall]).query_ball_point(lowered, probe["search_mm"])
    _, match = cKDTree(view.positions * MM).query(source)
    return [
        ([int(match[i]), int(match[wall[j]])], probe["gap_mm"] / MM, probe["stiffness"])
        for i, group in zip(arm, near, strict=True)
        for j in group
    ]
