"""Draw a short bob in four layers on a plain head, save it, and sweep one lock of the fringe aside. Needs no files.

    python hair_demo.py out

With a head of your own, give its skin to `draw` and set `CENTER`, `HAIRLINE` and the heights to fit it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import kata
from kata.algorithms import source, surface
from lines import Lock, Scalp, apply_layer, emerge, inspect_locks, read_lock, revise_lock, root_warnings, shift, stroke

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from blank_head import blank_asset
from common import geometry

CENTER = np.array([0.0, 112.0, -20.0])  # inside the skull, mm
HAIRLINE = [(0, 32), (35, 27), (60, 10), (80, -8), (105, -22), (140, -36), (180, -45)]  # azimuth, elevation
LAYERS = ("inner", "middle", "outer", "fine")
LOOK = {"shader": "clay", "normals": "shape", "cull": "none"}
VIEWS = {"front": (0, 0), "turn": (40, 5), "side": (90, 0), "back": (160, 10), "above": (20, 60)}


def _both(name: str, side: int) -> str:
    return f"{name}.{'L' if side > 0 else 'R'}"


def _parting(s: Scalp, back: float, lean: float, lift: float) -> np.ndarray:
    """A place beside the parting, `back` degrees from the front over the top, `lean` degrees to the left of it.

    Roots lie along this line. If they all start at one point of the crown, it looks like a star from above.
    """
    b, a = np.radians((back, lean))
    x, y, z = np.sin(a), np.cos(a) * np.sin(b), np.cos(a) * np.cos(b)
    return s.on(float(np.degrees(np.arctan2(x, z))), float(np.degrees(np.arcsin(y))), lift)


def inner(s: Scalp) -> dict[str, Lock]:
    """Short locks close to the head, so that no skin shows between the others, and one along the parting."""
    along = [_parting(s, back, 0, 1) for back in (58, 75, 92, 109, 126)]
    locks = {"parting": stroke(along, 22, 2, along[0] - CENTER)}
    for side in (1, -1):
        for i, (a, e) in enumerate(s.hairline(13, side)):
            root = _parting(s, 72 + 2.5 * i, side * (1 + 2 * (i % 3)), 0.5)
            path = [root, *(s.on(a, e + (74 - e) * t, 3) for t in (0.64, 0.44, 0.22, 0)), s.on(a, e - 7, 2)]
            lock = stroke(path, 36, 4, root - CENTER, bias=0.2 * (-1) ** i)
            locks[_both(f"cap{i:02}", side)] = s.clear(lock, 1.5)
    return locks


def middle(s: Scalp) -> dict[str, Lock]:
    """The mass of the bob: wide locks from the parting over the ears and round the back, ends turned in."""
    locks = {}
    for side in (1, -1):
        for i, a in enumerate((66, 84, 103, 122, 141, 160, 177)):
            end = (8, -2, -8, -12, -14, -15, -16)[i] + 4 * (i % 2)
            az = side * a
            path = [
                _parting(s, 68 + 5.5 * i, side * (3 + 2 * (i % 2)), 1),
                s.on(az * 0.97, 56, 8),
                s.on(az, 30, 10 + i % 2),
                s.on(az, 4, 12),
                s.fall(az, 70, 13),
                s.fall(az + side * 2, 32, 10),
                s.fall(az - side * 5, end, 0),
            ]
            lock = stroke(path, 42, 8, path[0] - CENTER, bias=0.3 * (-1) ** i, roll=[0, 4, -5, 6])
            locks[_both(f"side{i}", side)] = emerge(lock, 0.04, 0.2)
    return locks


def outer(s: Scalp) -> dict[str, Lock]:
    """What gives the front its face: the fringe, and a long lock before each ear."""
    locks = {}
    fringe = (
        (-44, 88, 26),
        (-27, 80, 27),
        (-9, 76, 25),
        (9, 83, 24),
        (25, 77, 27),
        (43, 86, 26),
    )  # azimuth, tip, width
    for i, (a, tip, wide) in enumerate(fringe):
        root = _parting(s, 78 - 4 * (i % 2), 3 + 0.16 * a, 2)
        path = [root, s.on(a * 0.9, 58, 9), s.on(a, 36, 12), s.on(a, 12, 11), s.on(a * 0.97, -6, 9)]
        path.append(np.array([path[-1][0] * 0.94, tip, path[-1][2] - 2]))
        locks[f"fringe{i}"] = stroke(path, wide, 7, root - CENTER, bias=[-0.2, 0.3 * (-1) ** i, 0.1], roll=[0, 5, -6])
    for side in (1, -1):
        root = _parting(s, 72, side * 9, 1)
        path = [root, s.on(side * 52, 52, 9), s.on(side * 58, 24, 13), s.on(side * 60, -4, 13)]
        path += [s.fall(side * 61, 62, 12), s.fall(side * 60, 30, 9), s.fall(side * 52, 4, 3)]
        locks[_both("front", side)] = stroke(path, 30, 8, root - CENTER, bias=0.25 * side, roll=[0, 6, -4, 10])
    return locks


def fine(s: Scalp) -> dict[str, Lock]:
    """A few thin locks that leave the big ones, not the same on both sides."""
    out = [0, 0.4, 1]
    path = [s.on(4, 84, -1), s.on(12, 84, 16), s.on(30, 76, 22), s.on(44, 62, 19)]
    locks = {"loop": stroke(path, 4, 1.6, out, spacing=3)}
    for name, a, tip in (("thread0", -18, 70), ("thread1", 17, 72), ("thread2", 35, 76)):
        path = [s.on(a * 0.9, 50, 12), s.on(a, 30, 16), s.on(a, 8, 15), s.on(a * 1.05, -8, 11)]
        path.append(np.array([path[-1][0], tip, path[-1][2] - 1]))
        locks[name] = stroke(path, 5, 1.8, out)
    for name, az, tip in (("tip0", 74, -6), ("tip1", -70, -2)):
        path = [s.fall(az, 74, 13), s.fall(az * 1.02, 50, 16), s.fall(az * 1.04, 22, 15), s.fall(az * 1.1, tip, 12)]
        locks[name] = stroke(path, 7, 2.4, [np.sign(az), 0, 0.4])
    return locks


def draw(head: kata.Geometry) -> dict[str, dict[str, Lock]]:
    """All layers, from the head outwards."""
    s = Scalp(head, CENTER, HAIRLINE)
    return {"inner": inner(s), "middle": middle(s), "outer": outer(s), "fine": fine(s)}


def make(library: Path) -> tuple[kata.Character, dict[str, dict[str, Lock]]]:
    """A character with the head in `head/skin` and each layer in `hair/<layer>`, and the lines it was made from."""
    shelf = kata.Library(library)
    blank = blank_asset(shelf)
    c = kata.Character(shelf).apply(source.load, "start/cage", id="start", value=blank)
    c = c.apply(surface.subd_evaluate, "head/skin", id="skin", cage=kata.Live("start/cage"), level=2)
    groups = draw(geometry(c, "head/skin"))
    for name, locks in groups.items():
        c = apply_layer(c, name, locks)
    return c, groups


def worn(c: kata.Character, *layers: str) -> dict[str, kata.Geometry]:
    """The head with these layers, to draw."""
    return {"skin": geometry(c, "head/skin"), **{name: geometry(c, f"hair/{name}") for name in layers}}


def main(out: Path) -> None:
    """Save the recipe, the checks, and the pictures to judge it by."""
    out.mkdir(parents=True, exist_ok=True)
    c, groups = make(out / "library")
    kata.save(c, out / "bob.kata", cache="none")
    layers = worn(c, *LAYERS)
    head = layers.pop("skin")
    bare = surface.coverage_raycast(head, layers, region="cranium", max_distance_m=0.3)
    notes = [*root_warnings(groups), *inspect_locks(head, layers)]
    (out / "checks.txt").write_text("\n".join(notes) + "\n")
    print(
        f"{bare['uncovered_count']} of {bare['total_count']} places of the scalp show; {len(notes)} notes in checks.txt"
    )
    stages = {f"+ {name}": worn(c, *LAYERS[: i + 1]) for i, name in enumerate(LAYERS)}
    kata.sheet(stages, VIEWS, look=LOOK, size=(300, 330)).save(out / "layers.png")

    lock = read_lock(c, "outer", "fringe2")
    a, b, t = shift((lock["A"], lock["B"], lock["T"]), [(0.45, 0, 0, 0), (0.75, 7, 0, 2), (1, 20, 6, 0)])
    swept = revise_lock(c, "outer", "fringe2", A=a, B=b, T=t)
    kata.save(swept, out / "swept.kata", cache="none")
    pair = {"bob": worn(c, *LAYERS), "swept": worn(swept, *LAYERS)}
    kata.sheet(pair, {"front": (0, 0), "turn": (40, 5)}, look=LOOK, size=(420, 460)).save(out / "swept.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
