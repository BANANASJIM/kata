"""Give a body of Kata a skeleton and weights, and look at it in some poses. Needs no files of yours.

    python rig_demo.py out
    python rig_demo.py out body.start_feixiao

`out` gets `poses.png`, the recipe `body.kata`, and `body.vrm` and `body.glb`.
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

import kata
from kata.algorithms import skin

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, geometry

Turns = dict[str, dict[str, Any]]

# Turns of the left side, in degrees, from the rest: arms 57 degrees below level, palms to the thighs, legs straight.
ARMS_SIDE: Turns = {"clavicle.L": {"z": 5}, "upper_arm.L": {"z": 52}}
ARMS_UP: Turns = {"clavicle.L": {"z": 28}, "upper_arm.L": {"z": 101}}
ARMS_FORWARD: Turns = {"clavicle.L": {"y": -14}, "upper_arm.L": {"axis": [-0.87, -0.42, 0.26], "degrees": 78}}
ELBOWS_BENT: Turns = {"forearm.L": {"axis": [-0.84, -0.55, 0], "degrees": 120}}
PALMS_TURNED: Turns = {"hand.L": {"axis": [0.56, -0.83, 0], "degrees": 85}}
LEGS_FORWARD: Turns = {"thigh.L": {"x": -90}, "shin.L": {"x": 90}}
SQUAT: Turns = {
    "thigh.L": {"axis": [-0.99, -0.1, 0.08], "degrees": 108},
    "shin.L": {"x": 128},
    "foot.L": {"x": -22},
    **{joint: {"x": 8} for joint in ("spine", "chest", "upper_chest")},
}
KNEEL: Turns = {"thigh.L": {"x": -65}, "shin.L": {"x": 150}, "foot.L": {"x": 45}}
TIPTOE: Turns = {"foot.L": {"x": 38}, "toes.L": {"x": -38}}
BEND_AND_TWIST: Turns = {joint: {"x": 12, "y": 13} for joint in ("spine", "chest", "upper_chest")}


def fingers(degrees: float, side: str = "L") -> Turns:
    """Bend the four fingers of a hand: 20 rests on something round, 80 is a fist."""
    sign = 1 if side == "L" else -1
    return {
        f"finger.{side}.{finger}.0{joint}": {"axis": [-0.18, -0.05 * sign, -0.98 * sign], "degrees": degrees * share}
        for finger in ("index", "middle", "ring", "little")
        for joint, share in ((1, 1), (2, 1.2), (3, 0.75))
    }


FIST: Turns = fingers(80) | {
    f"finger.L.thumb.0{joint}": {"axis": [0.78, -0.07, -0.63], "degrees": degrees}
    for joint, degrees in ((1, 22), (2, 32), (3, 48))
}

THUMB_AWAY: Turns = {"finger.L.thumb.01": {"axis": [0.78, -0.07, -0.63], "degrees": -25}}  # from the palm

# Hands on a place of the body: where, which part of the hand, where its fingers and the elbow point.
HANDS_ON_HIPS = {
    "hand.L": {
        "at": "navel.L",
        "toward": [1, 0, -0.2],
        "touch": "palm.L",
        "along": [-0.3, -0.5, 0.8],
        "pole": [1, 0, -1],
        "gap_m": 0.008,
    }
}
HANDS_ON_KNEES = {
    "hand.L": {
        "at": "knee.L",
        "toward": [0.3, 0.6, 1],
        "touch": "palm.L",
        "along": [0, -0.6, 0.8],
        "pole": [1, 0, -0.3],
    }
}
ARMS_CROSSED = {
    "hand.L": {
        "at": "rib.R",
        "toward": [-0.75, 0, 0.66],
        "touch": "palm.L",
        "along": [-1, 0.1, -0.6],
        "pole": [0.9, -1, 0.3],
        "gap_m": 0.01,
    },
    "hand.R": {  # over the left arm, which was placed before it
        "at": {"beside": "elbow.L", "rows": 4, "toward": "biceps.L"},
        "toward": [1, 0.1, 0.8],
        "touch": "palm.R",
        "along": [0.6, 0.5, -0.5],
        "pole": [-0.7, -0.8, 2],
        "gap_m": 0.03,
    },
}

POSES: dict[str, Turns] = {
    "arms to the side, palms turned": ARMS_SIDE | PALMS_TURNED,
    "arms up, on tiptoe": ARMS_UP | TIPTOE,
    "squat, arms forward": SQUAT | ARMS_FORWARD,
    "kneeling, elbows bent, fists": KNEEL | ELBOWS_BENT | FIST,
    "bent and twisted": BEND_AND_TWIST,
}
VIEWS = {"turned": (35, 8), "side": (90, 0), "behind": (150, 8)}


def rigged(body: str, library: kata.Library) -> kata.Character:
    """A body of the library with the skeleton and weights of `rig.body`."""
    c = kata.Character(library).use(library.get(body), id="body")
    return c.use(library.get("rig.body"), id="rig")


def in_pose(c: kata.Character, turns: Turns) -> kata.Geometry:
    """The skin of a body in a pose, both sides alike."""
    sides = any(".L" in joint for joint in turns)
    return geometry(kata.posed(c, turns=turns, mirror=sides), "body/skin")


def with_hands_on(c: kata.Character, hands: dict[str, Any], turns: Turns, *, mirror: bool) -> kata.Geometry:
    """The skin of a body with its hands on a place, and what of it passes into something."""
    found, report = kata.reach(c, hands, turns=turns, mirror=mirror)
    for warning in report.get("warnings", ()):
        print(warning)
    body = geometry(kata.posed(c, turns=found), "body/skin")
    bones, drivers = c["skeleton"], c["drivers"]
    if not isinstance(bones, kata.Skeleton) or not isinstance(drivers, kata.Data):
        return body
    for crossing in skin.limb_crossings(body, bones, drivers=drivers):
        if not crossing["fold"]:
            print(f"  {' in '.join(crossing['joints'])}: {crossing['deepest_m'] * 1000:.0f} mm deep")
    return body


def main() -> None:
    """Rig a body, show it in every pose and export it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("body", nargs="?", default="body.start")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", kata.StepWarning)
    c = rigged(args.body, kata.Library(BASE))
    shown = {name: in_pose(c, turns) for name, turns in POSES.items()}
    at_ease: Turns = {"clavicle.L": {"z": 4}} | fingers(14) | THUMB_AWAY
    shown["hands on hips"] = with_hands_on(c, HANDS_ON_HIPS, at_ease, mirror=True)
    forward: Turns = {"clavicle.L": {"y": -10}, "clavicle.R": {"y": 22}}
    shown["arms crossed"] = with_hands_on(c, ARMS_CROSSED, forward | fingers(8) | fingers(18, "R"), mirror=False)
    kata.sheet(shown, VIEWS, size=(420, 460)).save(args.out / "poses.png")
    kata.save(c, args.out / "body.kata", cache="none")
    (args.out / "body.vrm").write_bytes(kata.export_vrm(c, meta={"name": "Body", "authors": ["Kata"]})[0])
    (args.out / "body.glb").write_bytes(kata.export_glb(c)[0])
    print(f"Look at {args.out / 'poses.png'}")


if __name__ == "__main__":
    main()
