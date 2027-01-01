"""Pull the head of Nelly onto the face of Changli, change one place, and look. Needs no files of yours.

    python head_demo.py out

Both heads come with Kata. Changli is the reference here, as bare triangles without names or lines, like a model from
elsewhere. With a model of your own, give its skin to `reference` instead.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import kata
from head_kit import CAGE, SKIN, THREE, adjust, geometry, near, reference, start
from head_match import match
from kata.algorithms import mesh, skin, surface

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, bare_triangles

START, GOAL, RESULT = "start: Nelly", "goal: Changli", "result"
EARS = ("ear.L", "ear_back.L")


def outside(head: kata.Geometry, *without: str) -> kata.Geometry:
    """A head without the lining of the mouth, which no reference shows, and without other regions."""
    out: kata.Geometry
    out, _ = mesh.extract_faces(head, faces={"exclude": ["mouth_inside", *without]})
    return out


def someone_else(library: kata.Library) -> kata.Geometry:
    """The skin of Changli as bare triangles."""
    smooth, _ = surface.subd_evaluate(geometry(start(library, "head.start_changli"), CAGE), level=1)
    return bare_triangles(outside(smooth))


def make(library: kata.Library) -> tuple[kata.Geometry, kata.Character, kata.Character]:
    """The reference, Nelly pulled onto it, and that head with a longer chin.

    Nelly keeps the folds of her ears. Those of Changli are plain and stand at another angle.
    """
    ref = reference({"part/face": someone_else(library)}, {"part/face": None})
    head = match(ref, library, free=EARS)
    return ref, head, adjust(head, lambda x: x + near(x, (0, 0, 0.031), (0.02, 0.016, 0.03)) * [0, -0.004, 0.002])


def main(out: Path) -> None:
    """Save the head as a recipe and the two pictures to judge it by."""
    out.mkdir(parents=True, exist_ok=True)
    library = kata.Library(BASE)
    nelly = outside(geometry(start(library), SKIN))
    ref, head, chin = make(library)
    kata.save(chin, out / "head.kata", cache="none")
    mine, longer = (outside(geometry(c, SKIN)) for c in (head, chin))
    rows = {START: nelly, GOAL: ref, RESULT: mine}
    first = kata.sheet(rows, THREE | {"back": (150, 10)}, overlay=(GOAL, RESULT), size=(360, 400))
    first.save(out / "match.png")
    face = outside(geometry(head, SKIN), *EARS, *(name.replace(".L", ".R") for name in EARS))
    far = skin.closest_points(ref, face.point["position"])["distance"]
    print(f"95% of the head without its ears lies within {np.percentile(far, 95) * 1000:.2f} mm")
    pair = {"before": mine, "longer chin": longer}
    kata.sheet(pair, THREE, overlay=("before", "longer chin"), size=(360, 400)).save(out / "chin.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
