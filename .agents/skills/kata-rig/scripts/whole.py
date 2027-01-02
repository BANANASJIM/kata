"""Put a head with its hair and eyes on a body, make all of it move, and look at it in some poses.

    python whole.py out
    python whole.py out body.start_feixiao head.start_nelly

`out` gets `poses.png`, the recipe `character.kata`, and `character.vrm` and `character.glb`.
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path
from typing import Any, Literal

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
    the same head, such as the smooth skin that the hair was drawn on, is hidden. Several layers of hair become one
    part, `hair/all`, and their long locks swing. Call it again after you add a part to the head or put in another head,
    and the new parts go along too. Make eyes that turn afterwards, on `body/skin` and the skeleton that this makes.
    """
    library = character.library
    if all(entry.id != "rig" for entry in character.recipe.entries):
        _check(character)
        character = character.use(library.get("rig.character"), id="rig")
    head, parts = _regions(geometry(character, "head/placed")), loose(character)
    stages = [slot for slot, part in parts.items() if head <= _regions(part)]
    hide = [(mesh.set_deliver, slot, {"id": f"{slot}/hidden", "deliver": False}) for slot in stages]
    character = character.apply_steps([*hide, *(on_head(library, slot) for slot in parts if slot not in stages)])
    hair = [slot for slot, part in parts.items() if "curve_u" in part.point]
    return swing(character, hair) if hair else character


def swing(character: kata.Character, layers: list[str]) -> kata.Character:
    """Hang what is long and free in these layers of hair on springs, as one part: `hair/all`, then `hair/all.2`.

    A lock that goes through several layers swings as one. The layers are hidden. One alone stays in its own slot.
    """
    steps: list[Any] = []
    slot = layers[0]
    if len(layers) > 1:
        free = itertools.chain(["hair/all"], (f"hair/all.{k}" for k in itertools.count(2)))
        slot = next(name for name in free if name not in character.values)
        parts = {layer.replace("/", "_"): kata.At(layer) for layer in layers}
        steps.append((mesh.combine, slot, {"id": slot, "tag_parts": False, **parts}))
        steps += [(mesh.set_deliver, layer, {"id": f"{layer}/hidden", "deliver": False}) for layer in layers]
    strands = {"id": f"{slot}/swing", "prefix": slot, "outer": {"part": slot}}
    return character.apply_steps([*steps, (character.library.get("rig.strands"), strands)])


def _check(character: kata.Character) -> None:
    """Tell what to do when the recipe cannot work on a character."""
    for slot, sort, line in (("body/cage", "body", "collar.L"), ("start/cage", "head", "ear_floor.L")):
        part = character.values.get(slot)
        if not isinstance(part, kata.Geometry) or f"region/{line}" not in part.edge:
            message = (
                f"whole() needs a {sort} of Kata in the slot {slot}: {sort}.start, or one that was made from it. It "
                "closes the neck along points that no other mesh has. Join another mesh with mesh.combine and rig it "
                "with skin.bind_lines"
            )
            raise ValueError(message)
    if "skeleton" in character.values:
        message = (
            "there is a skeleton already, and whole() makes one that takes its place. Leave out rig.body, which "
            "whole() does as well, and make eyes afterwards, with face=At('body/skin') and skeleton=At('skeleton')"
        )
        raise ValueError(message)


def _regions(part: kata.Geometry) -> set[str]:
    return {name for name in part.face if name.startswith("region/")}


def on_head(library: kata.Library, slot: str) -> tuple[kata.Asset, dict[str, Any]]:
    """What `apply_steps` takes to put a part on the head and let it turn along."""
    return library.get("rig.on_head"), {"id": f"{slot}/on_head", "prefix": slot, "outer": {"part": slot}}


def loose(character: kata.Character) -> dict[str, kata.Geometry]:
    """The finished parts that have no weights, so that no joint moves them, by slot."""
    return {name: part for name, part in _finished(character, {}).items() if "skin_joint" not in part.point}


def in_pose(
    character: kata.Character, turns: Turns, springs: Literal["rest", "off"] | dict[str, float] = "rest"
) -> dict[str, kata.Geometry]:
    """The finished parts of a character in a pose. Turns of the left side alone count for both arms and legs.

    `springs` is that of `kata.posed`: `{"over_s": 0.25}` shows hair and cloth in full swing, as the move ends.
    """
    parts = _finished(character, turns, springs)
    if left := [name for name, part in parts.items() if "skin_joint" not in part.point]:
        message = (
            f"no joint moves {', '.join(left)}: they stay where they were made. If that was on the head, call "
            "whole() again and they go along. skin.transfer_weights gives clothes the weights of the body"
        )
        warnings.warn(message, kata.StepWarning, stacklevel=2)
    return parts


def _finished(
    character: kata.Character, turns: Turns, springs: Literal["rest", "off"] | dict[str, float] = "rest"
) -> dict[str, kata.Geometry]:
    alike = any(".L" in joint for joint in turns) and not any(".R" in joint for joint in turns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)  # of parts without weights
        parts = kata.posed(character, turns=turns, mirror=alike, springs=springs)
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
