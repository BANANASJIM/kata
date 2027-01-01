"""Draft a pleated skirt by hand, bring it near a reference, put it on the base body of Kata, and move one pleat.

    python cloth_demo.py out

Needs no files of yours: the reference is a skirt made by code, as bare triangles. With a model of your own, put the
outside of one garment in its place, look at it from all sides, and write your own numbers into `LEVELS`, `FOLDS` and
`HEM`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import kata
from cloth import Recipe, Rules, approach, build, encode, panels

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, geometry

# The draft, as one would read it off a picture with a grid: metres, degrees from the front
LEVELS = [  # from waist to hem: share of the way down, half width, half depth, middle in depth, depth of folds
    (0.0, 0.105, 0.092, 0.022, 0.000),
    (0.15, 0.140, 0.120, 0.018, 0.002),
    (0.4, 0.170, 0.150, 0.013, 0.005),
    (0.7, 0.195, 0.172, 0.006, 0.010),
    (1.0, 0.215, 0.190, 0.000, 0.017),
]
WAIST = 1.15
HEM = [(0, 0.80), (90, 0.78), (180, 0.76)]  # height of the hem at the front, the side and the back
FOLDS = [0, 42, 80, 120, 162]  # where the cloth stands out, the same on both sides
COLUMNS = 37  # of each half
ROWS = 15
PLEAT = 26  # the front column on a fold, moved in the second picture
VIEWS = {"front": (0, 0), "turn": (50, 12), "back": (180, 0), "hem": (20, -50)}
LOOK = {"shader": "clay", "cull": "none"}  # the reference is a single sheet, so show both its sides


def someone_else() -> kata.Geometry:
    """A flared skirt with nine pleats, longer at the back."""
    around = 144
    turn = np.arange(around) * 2 * np.pi / around
    down = np.linspace(0, 1, 30)[:, None]
    fold = 0.018 * np.cos(9 * turn) * down**1.5
    wide, deep = 0.105 + 0.11 * down**0.6 + fold, 0.09 + 0.1 * down**0.6 + fold
    height = 1.15 - 0.35 * down - 0.02 * down * (1 - np.cos(turn))
    rows = np.stack([wide * np.sin(turn), height, 0.022 * (1 - down) + deep * np.cos(turn)], -1)
    i = np.arange(len(rows) * around).reshape(-1, around)
    a, b, c, d = i[:-1], i[1:], np.roll(i, -1, 1)[1:], np.roll(i, -1, 1)[:-1]
    faces = np.stack([a, b, c, a, c, d], -1)
    return kata.Geometry.polygons(rows.reshape(-1, 3), faces.ravel(), 3)


def half(angles: np.ndarray) -> np.ndarray:
    """The rows of one panel from the numbers above. This alone is already a skirt, without any reference."""
    down = np.linspace(0, 1, ROWS)[:, None]
    wide, deep, middle, fold = (np.interp(down, *np.array(LEVELS).T[[0, k]]) for k in (1, 2, 3, 4))
    side = np.degrees(np.abs((angles + np.pi) % (2 * np.pi) - np.pi))
    wave = np.cos(np.pi * np.interp(side, FOLDS, 2 * np.arange(len(FOLDS))))
    height = WAIST + down * (np.interp(side, *np.array(HEM).T) - WAIST)
    x, z = (wide + fold * wave) * np.sin(angles), middle + (deep + fold * wave) * np.cos(angles)
    return np.stack([x, height, z], -1)


def follow(ref: kata.Geometry) -> Recipe:
    """The draft sewn at both sides, brought near the reference, and read back from its own surface."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, COLUMNS)
    rules: Rules = {
        "front": {"reverse": True, "stitch": [["pleat", 1.5, ["c", PLEAT]]]},
        "back": {"sew": [[["c", j], "front", ["c", j]] for j in (0, -1)]},
    }
    g, ids = panels({"front": half(angles), "back": half(np.pi - angles)}, rules)
    g = approach(g, ref)
    return {"panels": encode(g, ids, rules, names={PLEAT: "pleat"}), "thickness_mm": 0.8, "trim": {"roll_mm": 1.0}}


def base_body() -> kata.Geometry:
    """The skin of the body that comes with Kata."""
    library = kata.Library(BASE)
    return geometry(kata.Character(library).use(library.get("body.start"), id="start"), "body/skin")


def main(out: Path) -> None:
    """Save the recipe before and after, and the pictures to judge them by."""
    out.mkdir(parents=True, exist_ok=True)
    ref = someone_else()
    recipe = follow(ref)
    (out / "skirt.json").write_text(json.dumps(recipe))
    body = base_body()
    first = build(json.loads((out / "skirt.json").read_text()), body)
    board = kata.sheet({"ref": ref, "mine": first}, VIEWS, overlay=("ref", "mine"), size=(360, 320), look=LOOK)
    board.save(out / "skirt.png")
    gap = board.report.value["overlay"]["whole"]["forward"]
    print(f"95% of the surface lies within {gap['p95_m'] * 1000:.2f} mm, the cloth itself is 0.8 mm thick")

    curve = recipe["panels"]["front"]["lines"]["pleat"]["curve"]
    hem = curve["controls"][curve["order"][-1]]
    hem[0], hem[2] = hem[0] + 0.010, hem[2] + 0.012
    (out / "pleat.json").write_text(json.dumps(recipe))
    pair = {"first": first, "pleat": build(recipe, body)}
    kata.sheet(pair, VIEWS, overlay=("first", "pleat"), size=(360, 320)).save(out / "pleat.png")
    views = {"front": (0, 0), "turn": (45, 5), "side": (90, 0), "back": (180, 0)}
    kata.sheet({"worn": {"body": body, "skirt": first}}, views, size=(360, 480)).save(out / "worn.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
