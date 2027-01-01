"""Pull a plain head onto another one, change one place, and look. Needs no files: both heads are made by code.

    python head_demo.py out

The reference here is a second blank head with other proportions, as bare triangles. With a model of your own, put its
skin in its place.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import kata
from head_kit import CAGE, SKIN, THREE, adjust, ease, geometry, keep_curves, near
from kata.algorithms import source, surface

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from blank_head import blank_asset, blank_head
from common import bare_triangles


def someone_else() -> kata.Geometry:
    """A longer face, a narrower jaw, a smaller nose and a fuller back of the head, without lines or names."""

    def move(x: np.ndarray) -> np.ndarray:
        low = ease((0.09 - x[:, 1:2]) / 0.09)
        x = x * (1 - low * [0.16, 0, 0]) - low * [0, 0.008, 0]
        x = x + near(x, (0, 0.056, 0.08), (0.012, 0.012, 0.03)) * [0, 0.004, -0.005]
        return np.asarray(x + near(x, (0, 0.12, -0.1), (0.07, 0.05, 0.05)) * [0, 0, -0.009])

    smooth, _ = surface.subd_evaluate(blank_head(9, move=move), level=1)
    return bare_triangles(smooth)


def make(library: Path) -> tuple[kata.Geometry, kata.Character, kata.Character]:
    """The reference, the head pulled onto it, and that head with a stronger chin."""
    ref = someone_else()
    shelf = kata.Library(library)
    blank = blank_asset(shelf)
    head = kata.Character(shelf).apply(source.load, CAGE, id="start", value=blank)
    head = head.apply(surface.subd_evaluate, SKIN, id="skin", cage=kata.Live(CAGE), level=2)
    laid, report = surface.subd_fit(
        geometry(head, CAGE), ref, settings={"mirror": True, "regions": {"neck": {"weight": 0}}}
    )
    print("on the reference:", *report["warnings"] or ["no warnings"])
    head = keep_curves(head, laid)
    return ref, head, adjust(head, lambda x: x + near(x, (0, 0.0, 0.045), (0.02, 0.016, 0.03)) * [0, -0.002, 0.005])


def main(out: Path) -> None:
    """Save the head as a recipe and the two pictures to judge it by."""
    out.mkdir(parents=True, exist_ok=True)
    ref, head, chin = make(out / "library")
    kata.save(chin, out / "head.kata", cache="none")
    views = THREE | {"back": (150, 10)}
    first = kata.sheet({"ref": ref, "mine": geometry(head, SKIN)}, views, overlay=("ref", "mine"), size=(360, 400))
    first.save(out / "match.png")
    gap = first.report.value["overlay"]["whole"]["forward"]
    worst = [round(v * 1000) for v in gap["at"]]
    print(f"95% of the surface lies within {gap['p95_m'] * 1000:.2f} mm. The worst place is {worst} mm, in the neck")
    pair = {"before": geometry(head, SKIN), "chin": geometry(chin, SKIN)}
    kata.sheet(pair, THREE, overlay=("before", "chin"), size=(360, 400)).save(out / "chin.png")
    again = kata.open(out / "head.kata", kata.Library(out / "library"), cache=False)
    print("opened again, steps that cannot run:", list(again.pending))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
