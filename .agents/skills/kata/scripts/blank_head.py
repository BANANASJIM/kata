"""A hat maker's head, made by code: no eyes, mouth slit or ears. Stands in where you have no start head yet.

Metres. The chin is at y = 0, the face looks along +Z, the character's left is +X.
"""

from collections.abc import Callable

import numpy as np

import kata
from common import ease, near
from kata.algorithms import mesh, topology

Places = np.ndarray
Move = Callable[[Places], Places]

CENTRE = np.array([0.0, 103.0, -18.0])
HALF = np.array([73.0, 103.0, 88.0])
RINGS = {"brow": 0.58, "eyes": 0.48, "nose": 0.36, "mouth": 0.22}  # share of the height of the grid


def _features(p: Places) -> Places:
    """From an egg to a plain face, in millimetres."""
    x, y, z = p.T
    low = ease((92 - y) / 92)
    back = ease((88 - y) / 76)
    p = np.stack([x * (1 - 0.30 * low), y, np.where(z < 0, z * (1 - 0.5 * back), z + 9 * low)], 1)
    p[:, 2] -= 9 * ease((p[:, 2] - 46) / 26) * ease((y - 25) / 30)  # a flatter face
    for at, reach, by in (
        ((0, 56, 66), (8, 9, 26), (0, 0, 17)),  # nose
        ((0, 74, 64), (8, 16, 26), (0, 0, 8)),
        ((33, 84, 54), (17, 10, 24), (0, 0, -7)),  # eye hollows
        ((-33, 84, 54), (17, 10, 24), (0, 0, -7)),
        ((0, 34, 58), (16, 6, 22), (0, 0, 5)),  # lips
        ((0, 8, 46), (18, 11, 28), (0, 0, 10)),  # chin
    ):
        p = p + near(p, at, reach) * by
    return p


def blank_head(size: int = 7, *, move: Move | None = None) -> kata.Geometry:
    """A closed quad cage with an open neck and named lines. `move` takes (n, 3) places to places, in metres.

    `size` sets the squares from the midline to the side. Lines: `profile` down the middle of the face, `outline` over
    the top from side to side, the rings in `RINGS`, `neck_ring`. Region: `cranium`, where hair grows.
    """
    counts = np.array([2 * size, 2 * size, 2 * size])
    grid = np.stack(np.meshgrid(*[np.arange(n + 1) for n in counts], indexing="ij"), -1)
    shell = ((grid == 0) | (grid == counts)).any(-1)
    number = np.full(shell.shape, -1)
    number[shell] = np.arange(shell.sum())
    at = grid[shell]
    way = np.tan((at / counts * 2 - 1) * np.pi / 4)
    p = _features(CENTRE + HALF * way / (abs(way) ** 2.3).sum(1)[:, None] ** (1 / 2.3)) / 1000

    faces = []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, counts[axis]):
            sheet = np.moveaxis(number, axis, 0)[side]
            sheet = sheet if a < b else sheet.T
            quads = np.stack([sheet[:-1, :-1], sheet[1:, :-1], sheet[1:, 1:], sheet[:-1, 1:]], -1).reshape(-1, 4)
            faces.append(quads if side else quads[:, ::-1])
    q = np.concatenate(faces)
    middle = at[q].mean(1)
    under = (middle[:, 1] == 0) & (abs(middle[:, 0] - size) < 0.55 * size) & (middle[:, 2] < 1.15 * size)
    q = q[~(under & (middle[:, 2] > 0.25 * size))]
    used, corner = np.unique(q, return_inverse=True)
    p, at = p[used], at[used]
    cage = kata.Geometry.polygons(p, corner.ravel(), 4)

    ids = cage.point["id"]
    rim = mesh.boundary_loops(cage)[0]
    row = {int(i): k for k, i in enumerate(ids)}
    edge = p[[row[int(i)] for i in rim]]
    turn = np.arctan2(edge[:, 0], edge[:, 2] - edge[:, 2].mean())
    steps = []
    for y, wide, deep, z in (
        (0.001, 0.031, 0.036, -0.033),
        (-0.018, 0.029, 0.031, -0.039),
        (-0.042, 0.031, 0.032, -0.044),
    ):
        steps.append((np.stack([wide * np.sin(turn), 0 * turn + y, z + deep * np.cos(turn)], 1) - edge).tolist())
    cage, _ = topology.roll_in(cage, vertices=rim, offsets=steps, region="neck")

    lines = {"neck_ring": [*(loop := mesh.boundary_loops(cage)[0]), loop[0]]}
    front = (at[:, 0] == size) & ((at[:, 2] == counts[2]) | (at[:, 1] == counts[1]))
    lines["profile"] = ids[front][np.lexsort((-at[front, 2], at[front, 1]))].tolist()
    over = (at[:, 2] == size) & (at[:, 1] > size)
    lines["outline"] = ids[over][np.argsort(np.arctan2(at[over, 0] - size, at[over, 1]))].tolist()
    for name, height in RINGS.items():
        level = at[:, 1] == round(height * counts[1])
        around = np.argsort(np.arctan2(at[level, 0] - size, at[level, 2] - size))
        loop = ids[level][around].tolist()
        lines[name] = [*loop, loop[0]]
    for name, line in lines.items():
        cage, _ = mesh.tag_region(cage, name, line=line)
    place = cage.point["position"].astype(float)
    if move is not None:
        cage = cage.replace(point={"position": move(place).astype("f")})
    centre = place[cage.corner["point"].reshape(-1, 4)].mean(1)
    hair = centre[:, 1] > np.interp(centre[:, 2], [-0.1, -0.03, 0.03, 0.06], [0.035, 0.085, 0.145, 0.165])
    out: kata.Geometry = cage.replace(face={"region/cranium": hair})
    return out


def blank_asset(library: kata.Library) -> kata.Asset:
    """A blank head put into a library, to start a recipe from."""
    return library.add(
        "head.blank", blank_head(), kind="geometry", source="blank_head.py", author="Kata", license="CC0-1.0"
    )
