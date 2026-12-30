"""Draw the README pictures again: `python tools/dev/readme_figures.py INPUTS [NAME ...]`.

`recipe` runs the first Python block of the README and needs no input. The others read models that are not in this
repository. INPUTS holds `head.vrm` (a head with expressions), `hair.glb` and `library/`, a Kata Library with `head` (a
cage), `head.curves` (the curves it was fitted to) and `reference` (the game mesh to compare with).
"""

from __future__ import annotations

import math
import os
import re
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kata
from kata.algorithms import shape, surface

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
FONT = ROOT / "assets" / "fonts" / "DejaVuSansMono-Bold.ttf"
INK, DIM, ACCENT, PAPER = "#e8ecf4", "#93a0b8", "#7fd4f5", (22, 26, 36)
BACKGROUND = [channel / 255 for channel in PAPER]
GAP = 12
HAIR = [[0.98, 0, 0, 0], [0, 0.98, 0, -1.4981], [0, 0, 0.98, -0.026], [0, 0, 0, 1]]
FRAME = {"target": [0, 0.094, -0.04], "height_m": 0.245}
FAR_MM = 5
HEAT = {"shader": "attribute", "attribute": "moved_mm", "range": [0, FAR_MM]}

type Values = dict[str, Any]


def shot(values: Values, size: tuple[int, int], view: dict[str, Any], *, scale: int = 2, **look: object) -> Image.Image:
    """One picture on the common background, drawn `scale` times as large and reduced."""
    camera = kata.orbit_camera(
        view["target"], aspect=size[0] / size[1], **{k: v for k, v in view.items() if k != "target"}
    )
    big = (size[0] * scale, size[1] * scale)
    drawn = kata.render(values, camera, look={"background": BACKGROUND, "msaa": True, **look}, size=big)
    return Image.fromarray(np.asarray(drawn.images["color"].pixels)[..., :3]).resize(size, Image.Resampling.LANCZOS)


def text(image: Image.Image, at: tuple[int, int], words: str, *, fill: str = INK, anchor: str = "la") -> None:
    ImageDraw.Draw(image).text(at, words, font=ImageFont.truetype(FONT, 18), fill=fill, anchor=anchor)


def save(image: Image.Image, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / f"{name}.webp", quality=88, method=6)


def geometry(values: Values) -> Values:
    return {name: value for name, value in values.items() if isinstance(value, kata.Geometry)}


@cache
def character(folder: Path) -> tuple[Values, dict[str, Any]]:
    """The head and the hair in one frame, and what each expression of the head moves."""
    head, _ = kata.io.external.read(folder / "head.vrm")
    hair, _ = kata.io.external.read(folder / "hair.glb")
    values = {
        name: value
        for source in (head, hair)
        for name, value in source.items()
        if name.startswith(("material/", "image/"))
    }
    values |= geometry(head) | {f"hair/{k}": shape.transform(v, matrix=HAIR) for k, v in geometry(hair).items()}
    return values, head["mapping"].to_plain()["expressions"]


def morphs(expressions: dict[str, Any], name: str) -> dict[str, float]:
    moves = expressions[name]
    return {move["morph"]: move["weight"] for move in (moves if isinstance(moves, list) else moves["morphs"])}


def skin(cage: kata.Geometry, level: int = 3) -> kata.Geometry:
    """The outside of the head, without the lining of the mouth."""
    smooth, _ = surface.subd_evaluate(cage, level=level)
    faces = np.asarray(smooth.corner["point"]).reshape(-1, 4)[~np.asarray(smooth.face["region/mouth_inside"], bool)]
    kept, corners = np.unique(faces, return_inverse=True)
    return kata.Geometry.polygons(np.asarray(smooth.point["position"])[kept].tolist(), corners.ravel().tolist(), 4)


def hero(folder: Path) -> None:
    """The head from three sides in three looks, cut along slanted lines."""
    values, table = character(folder)
    (width, height), band, lean = (1600, 800), 330, 60
    view = {"target": [0, 0.107, -0.01], "height_m": 0.25}
    smile = morphs(table, "mouth.smile")
    canvas = Image.new("RGB", (width, height), PAPER)
    canvas.paste(shot(values, (760, height), view, shader="toon", lighting="character", morphs=smile), (420, 0))
    for look, side in (({"shader": "polygroup", "group_by": "component"}, -1), ({"shader": "clay"}, 1)):
        edge, near = width * (side > 0), width // 2 + side * band
        outline = [(edge, 0), (near + lean, 0), (near - lean, height), (edge, height)]
        mask = Image.new("L", (width, height))
        ImageDraw.Draw(mask).polygon(outline, fill=255)
        turned = Image.new("RGB", (width, height), PAPER)
        around = {**view, "azimuth_deg": 28 * side, "height_m": 0.27, "target": [0, 0.114, -0.02]}
        turned.paste(shot(values, (700, height), around, morphs=smile, **look), (980 if side > 0 else -80, 0))
        canvas.paste(turned, mask=mask)
        ImageDraw.Draw(canvas).line(outline[1:3], fill=PAPER, width=GAP)
    save(canvas, "hero")


def compare(folder: Path) -> None:
    library = kata.Library(folder / "library")
    rows = {
        "GAME MODEL": library.get("reference").content,
        "KATA": skin(library.get("head").content),
    }
    views = [0, 45, 90, 180]
    cell, margin = 400, 44
    canvas = Image.new("RGB", (cell * len(views), (cell + margin) * len(rows)), PAPER)
    for row, (name, mesh) in enumerate(rows.items()):
        top = row * (cell + margin)
        text(canvas, (20, top + 14), name, fill=ACCENT if row else INK)
        for column, azimuth in enumerate(views):
            drawn = shot({"skin": mesh}, (cell, cell), {**FRAME, "azimuth_deg": azimuth}, shader="clay", cull="back")
            canvas.paste(drawn, (column * cell, top + margin))
    save(canvas, "compare")


def moved(curves: dict[str, Any], name: str, offset: Callable[[float], NDArray[Any]]) -> dict[str, Any]:
    """One curve with each control shifted by `offset(share of the way along)`, in metres."""
    goal = curves[name]
    names = goal["curve"]["order"]
    controls = {
        control: (np.asarray(goal["curve"]["controls"][control]) + offset(i / (len(names) - 1))).tolist()
        for i, control in enumerate(names)
    }
    line = {key: value for key, value in goal["curve"].items() if key != "tangents"} | {"controls": controls}
    return {name: {**goal, "curve": line}}


def edit(folder: Path) -> None:
    library = kata.Library(folder / "library")
    cage, curves = library.get("head").content, library.get("head.curves").content.to_plain()
    edits = {
        "start": None,
        "eye_upper": moved(
            curves, "eye_upper.L", lambda u: np.array([0, 0.0055, -0.001]) * math.sin(math.pi * u) ** 1.5
        ),
        "jaw_edge": moved(
            curves, "jaw_edge.L", lambda u: np.array([0.007, 0, 0]) * math.sin(math.pi * max(0, u - 0.2) / 0.8)
        ),
        "mid_nose": moved(curves, "mid_nose", lambda u: np.array([0, 0.001, 0.005]) * (1 - u)),
    }
    before = skin(cage)
    cell, margin = 400, 44
    canvas = Image.new("RGB", (cell * len(edits), (cell + margin) * 2), PAPER)
    for column, (name, goal) in enumerate(edits.items()):
        after = before
        if goal is not None:
            settings = {"curves": goal, "mirror": True, "reach_m": 0.03, "keep_morphs": False}
            fitted, report = surface.subd_fit(cage, settings=settings)
            print(name, report.get("warnings", []))  # noqa: T201
            after = skin(fitted)
        distance = np.linalg.norm(after.point["position"] - before.point["position"], axis=1) * 1000
        after = after.replace(point={"moved_mm": distance.astype(np.float32)})
        view = {**FRAME, "azimuth_deg": 45}
        clay = shot({"skin": after}, (cell, cell), view, shader="clay", cull="back")
        canvas.paste(clay, (column * cell, margin))
        text(canvas, (column * cell + 20, 14), name if goal is None else f"move {name}", fill=ACCENT if goal else INK)
        if goal is None:
            text(canvas, (20, cell + margin + 40), "distance moved", fill=DIM)
            ramp(canvas, (20, cell + margin + 76), 220)
        else:
            canvas.paste(
                shot({"skin": after}, (cell, cell), view, cull="back", **HEAT), (column * cell, cell + margin * 2)
            )
    save(canvas, "edit")


def ramp(canvas: Image.Image, at: tuple[int, int], width: int) -> None:
    """The colour scale of the distances, drawn by the renderer itself."""
    along = np.linspace(0, 1, 33)
    points = [[x, y, 0.0] for x in along for y in (0.0, 0.1)]
    quads = [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(along) - 1)]
    bar = kata.Geometry.polygons(points, quads, 4)
    bar = bar.replace(point={"moved_mm": (np.repeat(along, 2) * FAR_MM).astype(np.float32)})
    view = {"target": [0.5, 0.05, 0], "height_m": 0.1}
    canvas.paste(shot({"bar": bar}, (width, width // 10), view, **HEAT), at)
    text(canvas, (at[0], at[1] + 30), "0", fill=DIM)
    text(canvas, (at[0] + width, at[1] + 30), f"{FAR_MM} mm", fill=DIM, anchor="ra")


def looks(folder: Path) -> None:
    values, _ = character(folder)
    cage = kata.Library(folder / "library").get("head").content
    close = {"target": [0.036, 0.086, 0], "height_m": 0.046}
    body = {"target": [0, 0.088, -0.02], "height_m": 0.27, "azimuth_deg": 24}
    bare = {**FRAME, "azimuth_deg": 45}
    smooth = skin(cage)
    cells: list[tuple[str, Values, dict[str, Any], dict[str, Any]]] = [
        ("toon", values, body, {"shader": "toon", "lighting": "character"}),
        ("polygroup", values, body, {"shader": "polygroup", "group_by": "component"}),
        ("uv_checker", values, body, {"shader": "uv_checker", "checker_tiles": 24}),
        ("wireframe", {"skin": skin(cage, 1)}, bare, {"shader": "clay", "wireframe": True, "cull": "back"}),
        ("matcap", {"skin": smooth}, bare, {"shader": "matcap", "cull": "back"}),
        (
            "cage + point IDs",
            {"cage": cage, "skin": smooth},
            close,
            {"shader": "clay", "cage": "cage", "cull": "back", "scale": 1},
        ),
    ]
    cell, margin, across = 520, 44, 3
    canvas = Image.new("RGB", (cell * across + GAP * (across - 1), (cell + margin) * 2), PAPER)
    for i, (name, shown, view, look) in enumerate(cells):
        left, top = i % across * (cell + GAP), i // across * (cell + margin)
        canvas.paste(shot(shown, (cell, cell), view, **look), (left, top + margin))
        text(canvas, (left + 20, top + 14), name)
    save(canvas, "looks")


def expressions(folder: Path) -> None:
    values, table = character(folder)
    names = ["neutral", "eye.blink", "happy", "surprised", "angry", "mouth.aa"]
    cell, margin = 266, 40
    canvas = Image.new("RGB", (cell * len(names), cell + margin), PAPER)
    view = {"target": [0, 0.064, 0], "height_m": 0.155}
    for column, name in enumerate(names):
        drawn = shot(values, (cell, cell), view, shader="toon", lighting="character", morphs=morphs(table, name))
        canvas.paste(drawn, (column * cell, margin))
        text(canvas, (column * cell + cell // 2, 12), name, anchor="ma")
    save(canvas, "expressions")


def recipe(_: Path) -> None:
    """Run the README example as it stands there, then draw every slot before and after its edit."""
    block = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    if block is None:
        sys.exit("README.md has no Python block")
    ran: dict[str, Any] = {}
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        exec(compile(block[1], "README.md", "exec"), ran)  # noqa: S102
        os.chdir(here)
    slots = {"guide": "guide", "strands": "weave", "hair/tail": "mesh"}
    states = [ran["c"], ran["fishtail"], ran["swung"]]
    (width, height), margin = (525, 230), 40
    view = {"target": [0.0, 0.25, 0.02], "height_m": 0.245, "azimuth_deg": 20, "roll_deg": 90}
    canvas = Image.new("RGB", ((width + GAP) * len(slots) - GAP, (height + margin) * len(states)), PAPER)
    for row, state in enumerate(states):
        for column, (slot, step) in enumerate(slots.items()):
            left, top = column * (width + GAP), row * (height + margin)
            canvas.paste(shot({slot: state[slot]}, (width, height), view, shader="clay"), (left, top + margin))
            again = row and step in state.receipt.recomputed
            words = slot if not row else f"{slot}: {'ran again' if again else 'reused'}"
            text(canvas, (left + 20, top + 12), words, fill=ACCENT if again else DIM if row else INK)
    save(canvas, "recipe")


FIGURES = {f.__name__: f for f in (hero, compare, edit, looks, expressions, recipe)}

if __name__ == "__main__":
    for chosen in sys.argv[2:] or FIGURES:
        FIGURES[chosen](Path(sys.argv[1]))
