"""Draw `docs/images/recompute.png` again: `python tools/dev/recompute_figure.py`.

One recipe with a short and with a long bone. The muscle follows, and the ring made by hand on it stays.
"""

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import kata
from kata.algorithms import connect, shape, source

OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "recompute.png"
SIDES = 48
SIZE = (300, 800)
MUSCLE_FROM, MUSCLE_LONG = 0.045, 0.17
RING_AT, RING_WIDE, RING_HIGH = 0.150, 0.006, 0.0045
LOOK = {
    "background": [1, 1, 1],
    "msaa": True,
    "materials": {
        "material/bone": {"open_pbr": {"base_color": [0.86, 0.82, 0.72]}},
        "material/muscle": {"open_pbr": {"base_color": [0.70, 0.27, 0.24]}},
    },
    "assign": {"body/bone": "material/bone", "body/muscle": "material/muscle"},
}


def turned(radius: NDArray[Any], height: NDArray[Any], shift: NDArray[Any]) -> kata.Geometry:
    """A closed solid with a round section at each height, its middle moved sideways by `shift`."""
    around = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    x = shift[:, None] + radius[:, None] * np.cos(around)
    y = np.broadcast_to(height[:, None], x.shape)
    points = np.stack([x, y, radius[:, None] * np.sin(around)], axis=-1).reshape(-1, 3)
    rows = np.arange(len(points)).reshape(-1, SIDES)
    after = np.roll(rows, -1, axis=1)
    sides = np.stack([rows[:-1], rows[1:], after[1:], after[:-1]], axis=-1).reshape(-1, 4)
    corners = np.concatenate([sides.ravel(), rows[0], rows[-1][::-1]])
    return kata.Geometry.polygons(points, corners, [4] * len(sides) + [SIDES] * 2)


def bone() -> kata.Geometry:
    along = np.linspace(0, 1, 60)
    ends = 0.013 * np.exp(-(((along - 0.05) / 0.06) ** 2)) + 0.011 * np.exp(-(((along - 0.95) / 0.06) ** 2))
    radius = (0.010 + ends) * np.sqrt(1 - (2 * along - 1) ** 16) + 0.001
    return turned(radius, 0.26 * along, np.zeros_like(along))


def muscle() -> kata.Geometry:
    along = np.linspace(0, 1, 48)
    belly = np.sin(np.pi * along).clip(0) ** 0.8
    return turned(0.018 * belly + 0.0015, MUSCLE_FROM + MUSCLE_LONG * along, 0.004 + 0.030 * belly)


def stretch(factor: float) -> list[list[float]]:
    return [[1, 0, 0, 0], [0, factor, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def arm(folder: str) -> kata.Character:
    library = kata.Library(folder)
    c = kata.Character(library, cache=None)
    for name, made in (("bone", bone()), ("muscle", muscle())):
        asset = library.add(name, made, kind="geometry", source=__file__, author="Kata", license="GPL-3.0-or-later")
        c = c.apply(source.load, f"body/{name}", value=asset)
    c = c.apply(connect.bind, "bind/muscle", id="bind", driven="body/muscle", bone="body/bone")
    c = c.apply(shape.transform, "body/bone", id="length", matrix=stretch(1))
    bound = kata.At("bind/muscle", "bind")
    c = c.apply(connect.follow, "body/muscle", id="follow", binding=bound, bone=kata.Live("body/bone"))
    point = kata.core.value.require_geometry(c["body/muscle"], "body/muscle").point
    raised = RING_HIGH * np.exp(-(((point["position"][:, 1] - RING_AT) / RING_WIDE) ** 2))
    near = raised > RING_HIGH / 100
    outward = np.outer(raised[near], [0, 0, 1]).tolist()
    return c.apply(shape.offset, "body/muscle", id="ring", ids=point["id"][near].tolist(), delta=outward)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        short = arm(folder)
        long = short.revise("length", matrix=stretch(1.3))
        print(long.receipt)  # noqa: T201
        after = kata.render(long, [25, 8], look=LOOK, size=SIZE)
        before = kata.render(short, after.camera, look=LOOK, size=SIZE)
    pictures = [picture.images["color"].pixels for picture in (before, after)]
    kata.write_image(kata.Image(np.concatenate(pictures, axis=1)), OUT)
