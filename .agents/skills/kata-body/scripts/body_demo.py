"""Pull the hand, the foot and the body of Kata onto the body of Feixiao, and look. Needs no files of yours.

    python body_demo.py out hand foot
    python body_demo.py out body

Feixiao comes with Kata, too. She is the reference here, as bare triangles with a few joints, like a model from
elsewhere. With a model of your own, give its skin and the names of its joints instead.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import kata
from body_match import fit_body
from body_place import center, marks_of
from kata.algorithms import surface
from part_fit import body_library, fit_limb
from take_ref import bare_triangles, geometry, reference

WRIST = ("wrist", "index", "middle", "little")
ANKLE = ("ankle", "toe")
CUFF = 38.5  # mm from the opening of a hand to its wrist
GOAL = "goal: Feixiao"
NAMES = {"hand": "start: hand.start", "foot": "start: foot.start", "body": "start: Daffodill"}
SHOWN = {"hand": "start/cage", "foot": "foot/cage.L", "body": "body/cage"}
VIEWS: dict[str, dict[str, Any]] = {
    "hand": {"back": (0, 0), "side": (90, 0), "palm": (165, 15)},
    "foot": {"toes": (0, 42), "side": (90, 0), "sole": (-15, -65)},
    "body": {"front": (0, 0), "side": (90, 0), "back": (180, 0), "turned": (40, 10)},
}


def opened(name: str, library: kata.Library) -> kata.Character:
    """A recipe of a library."""
    return kata.Character(library).use(library.get(name), id="start")


def someone_else(library: kata.Library) -> tuple[dict[str, Any], dict[str, Any]]:
    """A model as `kata.io.external.read` would give it, and the middle of its neck and the top of its leg gap, in m."""
    c = opened("body.start_feixiao", library)
    body, hand, foot = (geometry(c, slot) for slot in ("body/torso", "hand/start/cage", "foot/foot/cage.L"))
    marks = marks_of(body)
    along = marks["wrist"] - center(body, "elbow.L")
    joints = {
        "wrist": marks["wrist"] + CUFF * along / np.linalg.norm(along),
        **{k: center(hand, f"{k}_root.L") for k in WRIST[1:]},
        "ankle": marks["ankle"],
        "toe": center(foot, "foot_ball.L"),
        **{k: center(body, f"{k}.L") for k in ("elbow", "knee")},
    }
    smooth, _ = surface.subd_evaluate(geometry(c, "body/cage"), level=1)
    model = {"part/skin": bare_triangles(smooth), "joints": {k: p / 1000 for k, p in joints.items()}}
    return model, {"neck": tuple(marks["neck"] / 1000), "arch": float(marks["arch"][1] / 1000)}


def make(kind: str, library: kata.Library) -> tuple[kata.Geometry, kata.Character, dict[str, Any]]:
    """The reference skin, our "hand", "foot" or "body" fitted to it, and the report."""
    model, marks = someone_else(library)
    hand = reference(model, {0: None}, wrist=WRIST)
    foot = reference(model, {0: None}, ankle=ANKLE)
    if kind == "body":
        ref = reference(model, {0: None})
        c, report = fit_body(
            ref, library, start="body.start", hand=("hand.start", hand), foot=("foot.start", foot), **marks
        )
    else:
        ref = {"hand": hand, "foot": foot}[kind]
        c, report = fit_limb(f"{kind}.start", ref, library)
    return ref.mesh, c, report


def main(out: Path, kinds: list[str]) -> None:
    """Fit each, save the recipe, and draw it beside the reference."""
    out.mkdir(parents=True, exist_ok=True)
    library = body_library(out / "library")
    for kind in kinds:
        ref, c, report = make(kind, library)
        kata.save(c, out / f"{kind}.kata", cache="none")
        skin = geometry(c, "body/skin" if kind == "body" else "skin")
        regions = report.get("regions")
        start, _ = surface.subd_evaluate(geometry(opened(f"{kind}.start", library), SHOWN[kind]), level=2)
        rows = {NAMES[kind]: start, GOAL: ref, "result": skin}
        board = kata.sheet(rows, VIEWS[kind], overlay=(GOAL, "result"), size=(360, 440), regions=regions)
        board.save(out / f"{kind}.png")
        gap = board.report.value["overlay"]
        gap = (gap["regions"]["measured"] if regions else gap["whole"])["forward"]
        print(f"{kind}: clean {report['clean']}, 95% of the surface lies within {gap['p95_m'] * 1000:.2f} mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("kinds", nargs="*", default=["hand", "foot", "body"], metavar="hand | foot | body")
    args = parser.parse_args()
    main(args.out, args.kinds)
