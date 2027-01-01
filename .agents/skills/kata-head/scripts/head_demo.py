"""Pull the base head of Kata onto another face, change one place, and look. Needs no files of yours.

    python head_demo.py out

The reference is the base head with other proportions, as bare triangles. With a model of your own, give its skin to
`reference` instead.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import kata
from head_kit import CAGE, SKIN, THREE, adjust, ease, geometry, near, reference, reshape, start
from head_match import match
from kata.algorithms import mesh, surface

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, bare_triangles

EYE = np.array([0.037, 0.081, 0.03])


def outside(head: kata.Geometry) -> kata.Geometry:
    """A head without the lining of the mouth, which no reference shows."""
    out: kata.Geometry
    out, _ = mesh.extract_faces(head, faces={"exclude": ["mouth_inside"]})
    return out


def someone_else(library: kata.Library) -> kata.Geometry:
    """A longer face with taller eyes, a narrower jaw, a smaller mouth and a fuller back of the head."""

    def move(x: np.ndarray) -> np.ndarray:
        low = ease((0.075 - x[:, 1:2]) / 0.075)
        x = x * (1 - low * [0.16, 0, 0]) - low * [0, 0.008, 0]
        x = x + ease(x[:, :1] / 0.02) * near(x, EYE, (0.03, 0.022, 0.03)) * (x - EYE) * [0.06, 0.24, 0]
        x = x + near(x, (0, 0.056, 0.068), (0.012, 0.014, 0.02)) * [0, 0.003, -0.003]
        x = x * (1 - near(x, (0, 0.03, 0.045), (0.025, 0.012, 0.03)) * [0.2, 0, 0])
        return np.asarray(x + near(x, (0, 0.12, -0.11), (0.08, 0.06, 0.05)) * [0, 0, -0.01])

    smooth, _ = surface.subd_evaluate(geometry(reshape(start(library), move), CAGE), level=1)
    return bare_triangles(outside(smooth))


def make(library: kata.Library) -> tuple[kata.Geometry, kata.Character, kata.Character]:
    """The reference, the base head pulled onto it, and that head with a stronger chin."""
    ref = reference({"part/face": someone_else(library)}, {"part/face": None})
    head = match(ref, library)
    return ref, head, adjust(head, lambda x: x + near(x, (0, 0, 0.031), (0.02, 0.016, 0.03)) * [0, -0.002, 0.005])


def main(out: Path) -> None:
    """Save the head as a recipe and the two pictures to judge it by."""
    out.mkdir(parents=True, exist_ok=True)
    library = kata.Library(BASE)
    base = outside(geometry(start(library), SKIN))
    ref, head, chin = make(library)
    kata.save(chin, out / "head.kata", cache="none")
    mine, stronger = (outside(geometry(c, SKIN)) for c in (head, chin))
    views = THREE | {"back": (150, 10)}
    first = kata.sheet({"base": base, "ref": ref, "mine": mine}, views, overlay=("ref", "mine"), size=(360, 400))
    first.save(out / "match.png")
    gap = first.report.value["overlay"]["whole"]["forward"]
    print(f"95% of the surface lies within {gap['p95_m'] * 1000:.2f} mm")
    pair = {"before": mine, "chin": stronger}
    kata.sheet(pair, THREE, overlay=("before", "chin"), size=(360, 400)).save(out / "chin.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
