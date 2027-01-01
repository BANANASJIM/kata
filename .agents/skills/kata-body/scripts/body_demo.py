"""Fit the neutral hand, foot and body to another body, and look. Needs no files: the reference is made by code.

    python body_demo.py out hand foot
    python body_demo.py out body

The reference is the neutral mannequin with other proportions, as bare triangles with a few joints. With a model of your
own, give its skin and the names of its joints instead.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import kata
from body_match import fit_body
from body_place import center, marks_of
from kata.algorithms import mesh, surface
from part_fit import body_library, fit_limb
from pose_branches import Array, moved, xyz
from take_ref import bare_triangles, ease, geometry, reference

WRIST = ("wrist", "index", "middle", "little")
ANKLE = ("ankle", "toe")
CUFF = 38.5  # mm from the wrist of hand.neutral up the forearm
VIEWS: dict[str, dict[str, Any]] = {
    "hand": {"back": (0, 0), "side": (90, 0), "palm": (165, 15)},
    "foot": {"toes": (0, 42), "side": (90, 0), "sole": (-15, -65)},
    "body": {"front": (0, 0), "side": (90, 0), "back": (180, 0), "turned": (40, 10)},
}


def _other_hand(p: Array) -> Array:
    """Longer fingers, bent a little more towards the palm."""
    beyond = np.maximum(0, p[:, 1] - 70)
    return np.asarray(p * [0.96, 1, 1] + np.stack([0 * beyond, 0.08 * beyond, -(beyond**2) / 900], 1))


def _other_body(p: Array) -> Array:
    """Longer legs, a narrower waist and a different stance from the side."""
    x, y, _ = p.T
    waist = 0.12 * np.exp(-(((y - 1040) / 80) ** 2)) * ease((180 - abs(x)) / 40)
    sway = 8 * np.sin((y - 200) / 1200 * np.pi)
    return np.stack([x * (1 - waist), y + 110 * ease(y / 760), p[:, 2] + sway], 1)


def someone_else(library: kata.Library) -> tuple[dict[str, Any], dict[str, Any]]:
    """A model as `kata.io.external.read` would give it, and the middle of its neck and the top of its leg gap, in m."""
    body, hand, foot = (library.get(f"{k}.neutral").content for k in ("body", "hand", "foot"))
    marks = marks_of(body)
    wrist, ankle = marks["wrist"], marks["ankle"]
    along = wrist - center(body, "elbow.L")
    along /= np.linalg.norm(along)
    thumb = np.cross(along, np.cross([0.0, 0.0, 1.0], along))
    axes = np.stack([thumb, along, np.cross(thumb, along)])
    origin = wrist + CUFF * along

    def in_world(p: Array) -> Array:
        return np.asarray(_other_hand(p) @ axes + origin)

    cuff = center(foot, "foot_cuff.L")
    stand = (xyz(foot) - cuff * [1, 0, 1]) * [0.94, ankle[1] / cuff[1], 1] + ankle * [1, 0, 1]
    parts = {"body": body, "hand.L": moved(hand, in_world(xyz(hand))), "foot.L": moved(foot, stand)}
    whole, _ = mesh.combine(stitch="body", mirror=True, order=list(parts), **parts)
    smooth, _ = surface.subd_evaluate(whole, level=1)
    skin = bare_triangles(moved(smooth, _other_body(xyz(smooth))))

    roots = {k: in_world(center(hand, f"{k}_root.L")[None])[0] for k in WRIST[1:]}
    joints = {"wrist": origin, **roots, "ankle": ankle, "toe": ankle + np.array([0, -80, 110])}
    joints |= {k: center(body, f"{k}.L") for k in ("elbow", "knee")}
    joints = {k: _other_body(p[None])[0] / 1000 for k, p in joints.items()}
    neck, arch = (_other_body(marks[k][None])[0] / 1000 for k in ("neck", "arch"))
    return {"part/skin": skin, "joints": joints}, {"neck": tuple(neck), "arch": float(arch[1])}


def make(kind: str, library: kata.Library) -> tuple[kata.Geometry, kata.Character, dict[str, Any]]:
    """The reference skin, our "hand", "foot" or "body" fitted to it, and the report."""
    model, marks = someone_else(library)
    hand = reference(model, {0: None}, wrist=WRIST)
    foot = reference(model, {0: None}, ankle=ANKLE)
    if kind == "body":
        ref = reference(model, {0: None})
        c, report = fit_body(ref, library, hand=("hand.neutral", hand), foot=("foot.neutral", foot), **marks)
    else:
        ref = {"hand": hand, "foot": foot}[kind]
        c, report = fit_limb(f"{kind}.neutral", ref, library)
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
        board = kata.sheet(
            {"ref": ref, "mine": skin}, VIEWS[kind], overlay=("ref", "mine"), size=(360, 440), regions=regions
        )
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
