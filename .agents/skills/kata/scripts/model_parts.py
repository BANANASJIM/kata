"""Look into a model file and take the pieces you want to compare with. In memory only: nothing here saves them."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import kata
from common import known
from kata.algorithms import mesh, shape, skin
from kata.io import external

Model = Mapping[str, Any]
Numbers = int | str | Sequence[int | str] | None
Choice = Mapping[str | int, Numbers]
FRONT_TO_SIDE = {"front": (0, 0), "45": (45, 0), "side": (90, 0)}


def load(file: str | Path | Model) -> Model:
    """Read a model with `kata.io.external.read` and stand it upright if its +Z is up. Passes a read model through."""
    if isinstance(file, Mapping):
        return file
    values = dict(external.read(file)[0])
    parts: dict[str, Any] = {k: g for k, g in values.items() if k.startswith("part/")}
    x = np.concatenate([g.point["position"] for g in parts.values()])
    if np.ptp(x[:, 2]) > np.ptp(x[:, 1]):
        turn = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
        values |= {k: shape.transform(g, matrix=turn) for k, g in parts.items()}
    return values


def list_pieces(
    file: str | Path | Model, part: str | None = None, *, seams: bool = False, picture: str | Path | None = None
) -> None:
    """Print the parts of a model, or the pieces of one part, with their extent in mm.

    `seams` cuts where points are doubled and names the pieces s0, s1, ... Copy the numbers into `take` or `reference`.
    `picture` also draws them, each with its number.
    """
    parts = {k: g for k, g in load(file).items() if k.startswith("part/")}

    def show(label: str, faces: int, low: Sequence[float], high: Sequence[float]) -> None:
        a, b = (np.round(np.asarray(v) * 1000).astype(int).tolist() for v in (low, high))
        print(f"{label}: {faces} faces, from {a} to {b} mm")

    if part is None:
        for name, g in parts.items():
            x = g.point["position"]
            show(name, len(g.face["id"]), x.min(0), x.max(0))
    else:
        whole, parts = parts[known(part, parts, "part")], {}
        for row in mesh.pieces(whole, split_seams=seams):
            label = f"{'s' if seams else ''}{row['piece']}"
            show(label, row["faces"], row["min_m"], row["max_m"])
            if picture:
                parts[label], _ = mesh.extract_faces(whole, pieces=row["piece"], split_seams=seams)
    if picture:
        marked = {k: g.replace(face={f"region/{k}": np.ones(len(g.face["id"]), bool)}) for k, g in parts.items()}
        look = {"shader": "polygroup", "names": "*"}
        kata.sheet({"pieces": marked}, FRONT_TO_SIDE, look=look, size=(800, 800)).save(picture)


def pick(g: kata.Geometry, numbers: Numbers) -> list[kata.Geometry]:
    """Pieces of one mesh: numbers of `list_pieces`, "s0" and so on if it was asked for `seams`, None for all."""
    if numbers is None:
        return [g]
    groups: dict[bool, list[int]] = {}
    for number in [numbers] if isinstance(numbers, (int, str)) else numbers:
        groups.setdefault(str(number).startswith("s"), []).append(int(str(number).removeprefix("s")))
    return [mesh.extract_faces(g, pieces=ids, split_seams=seams)[0] for seams, ids in groups.items()]


def take(model: Model, choice: Choice) -> Iterator[tuple[str, kata.Geometry]]:
    """The chosen pieces with the name of their part. `choice`: {part: pieces, as for `pick`}.

    A part is its name or its number among the parts. Parts with a skeleton come in the pose of the file.
    """
    parts = [k for k in model if k.startswith("part/")]
    for key, numbers in choice.items():
        name = parts[key] if isinstance(key, int) and 0 <= key < len(parts) else known(str(key), parts, "part")
        g = model[name]
        if "skeleton" in model and "skin_joint" in g.point:
            g = skin.pose_skin(g, model["skeleton"])
        for piece in pick(g, numbers):
            yield name, piece
