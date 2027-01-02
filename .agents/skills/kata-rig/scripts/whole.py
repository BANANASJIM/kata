"""Put a head with its hair and eyes on a body, make all of it move, and look at it in some poses.

    python whole.py out
    python whole.py out body.start_feixiao head.start_nelly

`out` gets `poses.png`, the recipe `character.kata`, and `character.vrm` and `character.glb`.
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np

import kata
from kata.algorithms import mesh

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, geometry
from rig_demo import ARMS_UP, BEND_AND_TWIST, Turns

LOOK_DOWN: Turns = {"neck": {"x": 15}, "head": {"x": 25}}
LOOK_UP: Turns = {"neck": {"x": -15}, "head": {"x": -25}}
LOOK_LEFT: Turns = {"neck": {"y": 25}, "head": {"y": 40}}
HEAD_TO_THE_SIDE: Turns = {"neck": {"z": -12}, "head": {"z": -18}}

POSES: dict[str, Turns] = {
    "at rest": {},
    "looks down": LOOK_DOWN,
    "looks up": LOOK_UP,
    "looks to the left": LOOK_LEFT,
    "head to the side": HEAD_TO_THE_SIDE,
    "arms up, looks to the left": ARMS_UP | LOOK_LEFT,
    "bent and twisted, looks down": BEND_AND_TWIST | LOOK_DOWN,
}


def whole(character: kata.Character) -> kata.Character:
    """Rig a character that holds a body, a head and what was made on that head, each as it came from its recipe.

    The head goes onto the neck, and every part that has no weights yet goes along and turns with it. Another stage of
    the same head, such as the smooth skin that the hair was drawn on, is hidden.
    """
    library = character.library
    made = character.use(library.get("rig.character"), id="rig")
    head, parts = geometry(made, "head/placed").point["id"], loose(made)
    stages = [slot for slot, part in parts.items() if np.isin(head, part.point["id"]).all()]
    hide = [(mesh.set_deliver, slot, {"id": f"{slot}/hidden", "deliver": False}) for slot in stages]
    return made.apply_steps([*hide, *(on_head(library, slot) for slot in parts if slot not in stages)])


def on_head(library: kata.Library, slot: str) -> tuple[kata.Asset, dict[str, Any]]:
    """What `apply_steps` takes to put a part on the head and let it turn along."""
    return library.get("rig.on_head"), {"id": f"{slot}/on_head", "prefix": f"{slot}/", "outer": {"part": slot}}


def loose(character: kata.Character) -> dict[str, kata.Geometry]:
    """The finished parts that have no weights, so that no joint moves them, by slot."""
    return {name: part for name, part in in_pose(character, {}).items() if "skin_joint" not in part.point}


def in_pose(
    character: kata.Character, turns: Turns, springs: Literal["rest", "off"] | dict[str, float] = "rest"
) -> dict[str, kata.Geometry]:
    """The finished parts of a character in a pose. Turns of the left side alone count for both."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)  # of parts without weights
        one_side = any(".L" in joint for joint in turns) and not any(".R" in joint for joint in turns)
        parts = kata.posed(character, turns=turns, mirror=one_side, springs=springs)
    return {name: part for name, part in parts.items() if isinstance(part, kata.Geometry) and len(part.face["size"])}


def main() -> None:
    """Make a whole character, show it in every pose and export it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("body", nargs="?", default="body.start")
    parser.add_argument("head", nargs="?", default="hair.start_changli", help="a head, or a hairstyle with its head")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", kata.StepWarning)
    library = kata.Library(BASE)
    c = kata.Character(library).use(library.get(args.body), id="body").use(library.get(args.head), id="head")
    c = whole(c)
    shown = {name: in_pose(c, turns) for name, turns in POSES.items()}
    views = {"front": (0, 0), "turned": (35, 8), "side": (90, 0), "behind": (150, 8)}
    face = geometry(c, "head/placed").point["position"].mean(axis=0)
    kata.sheet(shown, views, target=face.tolist(), height_m=0.8, size=(420, 420)).save(args.out / "poses.png")
    kata.save(c, args.out / "character.kata", cache="none")
    about = {"name": "Character", "authors": ["Kata"]}
    (args.out / "character.vrm").write_bytes(kata.export_vrm(c, meta=about)[0])
    (args.out / "character.glb").write_bytes(kata.export_glb(c)[0])
    print(f"Look at {args.out / 'poses.png'}")


if __name__ == "__main__":
    main()
