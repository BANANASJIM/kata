"""Open the ponytail of Changli, look at it layer by layer, and turn up one lock of the fringe.

    python hair_demo.py out

Needs no files of yours: head and hair come with Kata.
"""

import argparse
import sys
from pathlib import Path

import kata
from kata.algorithms import surface
from lines import inspect_locks, read_lock, revise_lock, shift

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, geometry

LAYERS = ("inner", "middle", "outer", "fine")
LOOK = {"shader": "clay", "normals": "shape", "cull": "back"}
HEAD = {  # close to the head, which is small beside the tail
    name: kata.orbit_camera((0, 0.09, -0.03), azimuth_deg=yaw, elevation_deg=pitch, height_m=0.3)
    for name, (yaw, pitch) in {"front": (0, 0), "turn": (40, 5), "side": (90, 0), "back": (160, 10)}.items()
}


def opened() -> kata.Character:
    """The head in `head/skin`, and each layer in `hair/<layer>`."""
    library = kata.Library(BASE)
    return kata.Character(library).use(library.get("hair.start_changli"), id="style")


def worn(c: kata.Character, *layers: str) -> dict[str, kata.Geometry]:
    """The head with these layers, to draw."""
    return {"skin": geometry(c, "head/skin"), **{name: geometry(c, f"hair/{name}") for name in layers}}


def turned_up(c: kata.Character) -> kata.Character:
    """The lock in the middle of the fringe, its tip swept to the side."""
    lock = read_lock(c, "outer", "heart")
    a, b, t = shift((lock["A"], lock["B"], lock["T"]), [(0.35, 0, 0, 0), (0.7, 12, 1, 3), (1, 34, 12, 2)])
    return revise_lock(c, "outer", "heart", A=a, B=b, T=t)


def main(out: Path) -> None:
    """Save the recipe, the checks, and the pictures to judge it by."""
    out.mkdir(parents=True, exist_ok=True)
    c = opened()
    kata.sheet({"Changli": worn(c, *LAYERS)}, {"front": (0, 0), "turn": (40, 5), "side": (90, 0)}, look=LOOK).save(
        out / "whole.png"
    )
    stages = {f"+ {name}": worn(c, *LAYERS[: i + 1]) for i, name in enumerate(LAYERS)}
    kata.sheet(stages, HEAD, look=LOOK, size=(360, 360)).save(out / "layers.png")

    layers = worn(c, *LAYERS)
    head = layers.pop("skin")
    bare = surface.coverage_raycast(head, layers, region="cranium", max_distance_m=0.3)
    notes = inspect_locks(head, layers)
    (out / "checks.txt").write_text("\n".join(notes) + "\n")
    print(
        f"{bare['uncovered_count']} of {bare['total_count']} places of the scalp show; {len(notes)} notes in checks.txt"
    )
    swept = turned_up(c)
    kata.save(swept, out / "swept.kata", cache="none")
    pair = {"before": worn(c, *LAYERS), "one lock moved": worn(swept, *LAYERS)}
    kata.sheet(pair, {k: HEAD[k] for k in ("front", "turn")}, look=LOOK, size=(460, 460)).save(out / "swept.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
