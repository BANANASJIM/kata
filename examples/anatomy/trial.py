"""Compare the same material skin on coarse, refined and independent controls."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import kata
from kata.body._cage import Refine

from .motion import MOTION, rotate
from .specimen import DATA, MM, Array, Config, skin_part


def sample(skin: kata.Part, level: int) -> tuple[kata.Part, csr_matrix]:
    view, info = kata.subd_evaluate(skin, level, derivatives=True)
    jac = info["jacobian"]
    return view, csr_matrix((jac["weights"], jac["indices"], jac["offsets"]))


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
        step = Refine(skin.indices.reshape(-1, 6)[:, [0, 1, 2, 5]].astype(np.int64))
        row, col, w = step.stencil()
        lift = csr_matrix((w, (row, col)))
        cage = skin_part((lift @ skin.positions) * MM, step.result)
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
