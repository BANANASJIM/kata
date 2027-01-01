"""Draw the README pictures again: `python tools/dev/readme_figures.py INPUTS [NAME ...]`.

`base` draws the models in `library/`, `braid` and `recipe` run the Python in the README. They need no input. The others
read models that are not in this repository. INPUTS holds `head.vrm`, a head with eyes and colors, and `library/`, a
Kata Library with the cages `start` and FACES, the curves `haniel.curves`, and `reference`, the game mesh that `nelly`
is compared with.
"""

from __future__ import annotations

import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kata
from kata.algorithms import surface

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
FONT = ROOT / "assets" / "fonts" / "DejaVuSansMono-Bold.ttf"
INK, DIM, ACCENT, PAPER = "#e8ecf4", "#93a0b8", "#ff9a4d", (22, 26, 36)
BACKGROUND = [channel / 255 for channel in PAPER]
FAR_MM = 5
HEAT = {"shader": "attribute", "attribute": "moved_mm", "range": [0, FAR_MM]}
FRAME = {"target": [0, 0.1, -0.035], "height_m": 0.25}
SIDE = 42  # degrees; the far ear does not show through the open eye
START_TINT = (1.08, 1.08, 1.08)
FACES = {
    "nelly": (1.08, 0.86, 0.80),
    "haniel": (0.84, 0.95, 1.08),
    "ashley": (1.08, 0.97, 0.71),
    "pelica": (0.80, 1.03, 0.91),
    "terara": (0.95, 0.86, 1.08),
    "changli": (1.08, 0.82, 0.93),
}
LINES = ("mid_", "eye_upper", "eye_lower", "mouth_upper", "mouth_lower", "across_brow_high", "across_crown")
NEAR_LINES = ("jaw_edge.L", "ear_rim_front.L", "ear_rim_back.L", "ear_front.L", "ray_corner.L", "side_1.L")

type Values = dict[str, Any]


def picture(values: Values, size: tuple[int, int], view: dict[str, Any], scale: int, **look: Any) -> kata.view.Picture:  # noqa: ANN401
    fields = {key: value for key, value in view.items() if key != "target"}
    camera = kata.orbit_camera(view["target"], aspect=size[0] / size[1], **fields)
    return kata.render(values, camera, look={"background": BACKGROUND, **look}, size=(size[0] * scale, size[1] * scale))


def reduced(pixels: NDArray[Any], size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(pixels[..., :3]).resize(size, Image.Resampling.LANCZOS)


def shot(values: Values, size: tuple[int, int], view: dict[str, Any], *, scale: int = 2, **look: object) -> Image.Image:
    """One picture on the common background, drawn `scale` times as large and reduced."""
    drawn = picture(values, size, view, scale, msaa=True, **look)
    return reduced(np.asarray(drawn.images["color"].pixels), size)


def text(image: Image.Image, at: tuple[int, int], words: str, *, fill: str = INK, size: int = 24) -> None:
    ImageDraw.Draw(image).text(at, words, font=ImageFont.truetype(FONT, size), fill=fill)


def save(image: Image.Image, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / f"{name}.webp", quality=88, method=6)


def cages(folder: Path) -> Callable[[str], Any]:
    library = kata.Library(folder / "library")
    return lambda name: library.get(name).content


def skin(cage: kata.Geometry, level: int = 3) -> kata.Geometry:
    """The outside of the head, without the lining of the mouth."""
    smooth, _ = surface.subd_evaluate(cage, level=level)
    faces = np.asarray(smooth.corner["point"]).reshape(-1, 4)[~np.asarray(smooth.face["region/mouth_inside"], bool)]
    kept, corners = np.unique(faces, return_inverse=True)
    return kata.Geometry.polygons(np.asarray(smooth.point["position"])[kept], corners.reshape(-1, 4), 4)


def named_lines(cage: kata.Geometry, width: float) -> kata.Geometry:
    """Some of the named lines of a cage, just off its smooth surface."""
    smooth, _ = surface.subd_evaluate(cage, level=3)
    edges = np.asarray(smooth.edge["point"]).reshape(-1, 2)
    chosen = np.zeros(len(edges), bool)
    for key, on in smooth.edge.items():
        name = key.removeprefix("region/")
        if name != key and (name.startswith(LINES) or name in NEAR_LINES):
            chosen |= np.asarray(on, bool)
    places = np.asarray(smooth.point["position"], float)
    quads = np.asarray(smooth.corner["point"]).reshape(-1, 4)
    corners = places[quads]
    turned = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    normals = np.zeros_like(places)
    for column in quads.T:
        np.add.at(normals, column, turned)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    kept, ends = np.unique(edges[chosen], return_inverse=True)
    return kata.Geometry(
        point={
            "id": np.arange(len(kept)),
            "position": (places[kept] + normals[kept] * 0.0004).astype(np.float32),
            "curve_width": np.full(len(kept), width, np.float32),
        },
        edge={"point": ends.reshape(-1, 2)},
        whole={"deliver": False},
    )


def tinted(cage: kata.Geometry, size: tuple[int, int], tint: tuple[float, ...], line: NDArray[Any]) -> Image.Image:
    """Clay in a color of its own, with the named lines over it."""
    parts = {"skin": skin(cage), "lines": named_lines(cage, 0.001)}
    drawn = picture(parts, size, {**FRAME, "height_m": 0.262, "azimuth_deg": SIDE}, 3, shader="clay", cull="back")
    part = np.asarray(drawn.images["id"].pixels)[..., 0]
    pixels = np.asarray(drawn.images["color"].pixels)[..., :3] * np.array(tint)
    pixels[part < 0] = PAPER
    pixels[part == list(drawn.shown).index("lines")] = line
    return reduced(pixels.clip(0, 255).astype(np.uint8), size)


def hero(folder: Path) -> None:
    """The start head, and the faces it was pulled into."""
    cage = cages(folder)
    (width, height), first, across = (380, 440), 460, 3
    canvas = Image.new("RGB", (first + width * across, height * 2), PAPER)
    start = tinted(cage("start"), (380, height), START_TINT, np.array([255, 130, 60]))
    canvas.paste(start, (0, height // 2))
    ImageDraw.Draw(canvas).polygon([(400, height - 26), (400, height + 26), (440, height)], fill=ACCENT)
    for i, (name, tint) in enumerate(FACES.items()):
        drawn = tinted(cage(name), (width, height), tint, np.array(tint) * 95)
        canvas.paste(drawn, (first + i % across * width, i // across * height))
    save(canvas, "hero")


def base(_: Path) -> None:
    """What comes with Kata: heads above, a hand, a foot and bodies below, and the hair beside them."""
    library = kata.Library(ROOT / "library")

    def made(name: str) -> kata.Character:
        return kata.Character(library).use(library.get(name), id="start")

    upper = [
        tinted(made(f"head.start_{name}")["start/cage"], (533, 440), START_TINT, np.array([255, 130, 60]))
        for name in ("nelly", "haniel", "changli")
    ]
    hair = made("hair.start_changli")
    worn = {slot: hair[slot] for slot in ("head/skin", "hair/inner", "hair/middle", "hair/outer", "hair/fine")}
    view = {"target": [0.07, -0.39, -0.235], "height_m": 1.28, "azimuth_deg": SIDE}
    style = shot(worn, (480, 960), view, shader="clay", normals="shape", cull="back")

    lower = []
    limbs = {
        ("hand.start", "start/cage"): {"target": [0, 0.065, 0], "azimuth_deg": 30},
        ("foot.start", "foot/cage.L"): {"target": [0, 0.055, 0.075], "azimuth_deg": 50, "elevation_deg": 15},
    }
    for (name, slot), view in limbs.items():
        smooth, _ = surface.subd_evaluate(made(name)[slot], level=2)
        lower.append(shot({"skin": smooth}, (275, 520), view | {"height_m": 0.42}, shader="clay", cull="back"))
    for name in ("body.start", "body.start_zhuang", "body.start_feixiao"):
        view = {"target": [0, 0.745, 0], "height_m": 1.7, "azimuth_deg": 25}
        lower.append(shot({"skin": made(name)["body/skin"]}, (350, 520), view, shader="clay", cull="back"))

    canvas = Image.new("RGB", (1600 + style.width, style.height), PAPER)
    canvas.paste(style, (1600, 0))
    for top, images in ((0, upper), (440, lower)):
        left = 0
        for image in images:
            canvas.paste(image, (left, top))
            left += image.width
    save(canvas, "base")


def compare(folder: Path) -> None:
    cage = cages(folder)
    cell, margin = 480, 52
    canvas = Image.new("RGB", (cell * 3, (cell + margin) * 2), PAPER)
    for row, (name, mesh) in enumerate({"GAME MODEL": cage("reference"), "KATA": skin(cage("nelly"))}.items()):
        top = row * (cell + margin)
        text(canvas, (20, top + 14), name, fill=ACCENT if row else INK)
        for column, azimuth in enumerate((0, 45, 90)):
            view = {"target": [0, 0.098, -0.035], "height_m": 0.236, "azimuth_deg": azimuth}  # ends above both necks
            drawn = shot({"skin": mesh}, (cell, cell), view, shader="clay", cull="back")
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
    cage = cages(folder)
    head, curves = cage("haniel"), cage("haniel.curves").to_plain()
    edits = {
        "before": None,
        "lower the eyelid": moved(
            curves, "eye_upper.L", lambda u: np.array([0, -0.006, 0.001]) * math.sin(math.pi * u) ** 1.5
        ),
        "widen the jaw": moved(
            curves, "jaw_edge.L", lambda u: np.array([0.006, 0, 0]) * math.sin(math.pi * max(0, u - 0.2) / 0.8)
        ),
    }
    before = skin(head)
    cell, margin = 480, 52
    canvas = Image.new("RGB", (cell * len(edits), (cell + margin) * 2 - margin), PAPER)
    view = {**FRAME, "azimuth_deg": SIDE}
    for column, (name, goal) in enumerate(edits.items()):
        left = column * cell
        text(canvas, (left + 20, 14), name, fill=ACCENT if goal else INK)
        if goal is None:
            canvas.paste(shot({"skin": before}, (cell, cell), view, shader="clay", cull="back"), (left, margin))
            scale(canvas, (60, cell + margin + 190), 340)
            continue
        settings = {"curves": goal, "mirror": True, "reach_m": 0.03, "keep_morphs": False}
        fitted, report = surface.subd_fit(head, settings=settings)
        print(name, report.get("warnings", []))  # noqa: T201
        after = skin(fitted)
        distance = np.linalg.norm(after.point["position"] - before.point["position"], axis=1) * 1000
        after = after.replace(point={"moved_mm": distance.astype(np.float32)})
        canvas.paste(shot({"skin": after}, (cell, cell), view, shader="clay", cull="back"), (left, margin))
        canvas.paste(shot({"skin": after}, (cell, cell), view, cull="back", **HEAT), (left, cell + margin))
    save(canvas, "edit")


def scale(canvas: Image.Image, at: tuple[int, int], width: int) -> None:
    """The colors of the distances, drawn by the renderer itself."""
    along = np.linspace(0, 1, 33)
    points = [[x, y, 0.0] for x in along for y in (0.0, 0.1)]
    quads = [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(along) - 1)]
    bar = kata.Geometry.polygons(points, quads, 4)
    bar = bar.replace(point={"moved_mm": (np.repeat(along, 2) * FAR_MM).astype(np.float32)})
    text(canvas, (at[0], at[1] - 44), "how far it moved")
    canvas.paste(shot({"bar": bar}, (width, width // 10), {"target": [0.5, 0.05, 0], "height_m": 0.1}, **HEAT), at)
    text(canvas, (at[0], at[1] + 44), "0", fill=DIM)
    text(canvas, (at[0] + width - 60, at[1] + 44), f"{FAR_MM} mm", fill=DIM)


def looks(folder: Path) -> None:
    head = cages(folder)("haniel")
    bare = {**FRAME, "azimuth_deg": SIDE}
    close = {"target": [0.034, 0.08, 0], "height_m": 0.055}
    cells: dict[str, Any] = {
        "clay": shot({"skin": skin(head)}, (480, 480), bare, shader="clay", cull="back"),
        "wireframe": shot({"skin": skin(head, 1)}, (480, 480), bare, shader="clay", wireframe=True, cull="back"),
        "numbered points": shot(
            {"cage": head, "skin": skin(head)}, (480, 480), close, scale=1, shader="clay", cage="cage", cull="back"
        ),
    }
    canvas = Image.new("RGB", (480 * len(cells), 480 + 52), PAPER)
    for column, (name, drawn) in enumerate(cells.items()):
        canvas.paste(drawn, (column * 480, 52))
        text(canvas, (column * 480 + 20, 14), name)
    save(canvas, "looks")


def eyes(folder: Path) -> None:
    """Close, because the head they sit in is an older study."""
    values, _ = kata.io.external.read(folder / "head.vrm")
    shown = {
        name: value
        for name, value in values.items()
        if isinstance(value, kata.Geometry) or name.startswith(("material/", "image/"))
    }
    view = {"target": [0, 0.082, 0], "height_m": 0.052}
    save(shot(shown, (1440, 560), view, shader="toon", lighting="character"), "eyes")


def ran() -> dict[str, Any]:
    """What the Python in the README leaves behind, run as it stands there; its pictures as `images`."""
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    names: dict[str, Any] = {}
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "library").symlink_to(ROOT / "library")
        os.chdir(folder)
        for block in blocks:
            exec(compile(block, "README.md", "exec"), names)  # noqa: S102
        os.chdir(here)
        names["images"] = {file.stem: Image.open(file).convert("RGB") for file in Path(folder).glob("*.png")}
    return names


def braid(_: Path) -> None:
    """The picture that the first example saves."""
    save(ran()["images"]["braid"].resize((360, 360), Image.Resampling.LANCZOS), "braid")


def recipe(_: Path) -> None:
    """Every slot of the longer example, before and after its edits."""
    names = ran()
    slots = {"line": "draw", "strands": "weave", "hair": "mesh"}
    (width, height), margin = (480, 210), 46
    view = {"target": [0.02, 0.25, 0], "height_m": 0.25, "roll_deg": 90}
    states = [names["c"], names["fishtail"], names["bent"]]
    canvas = Image.new("RGB", (width * len(slots), (height + margin) * len(states)), PAPER)
    for row, state in enumerate(states):
        for column, (slot, step) in enumerate(slots.items()):
            left, top = column * width, row * (height + margin)
            canvas.paste(shot({slot: state[slot]}, (width, height), view, shader="clay"), (left, top + margin))
            again = row and step in state.receipt.recomputed
            words = f"{slot}: {'made again' if again else 'kept'}" if row else slot
            text(canvas, (left + 20, top + 12), words, fill=ACCENT if again else DIM if row else INK)
    save(canvas, "recipe")


FIGURES = {f.__name__: f for f in (hero, base, edit, compare, looks, eyes, braid, recipe)}

if __name__ == "__main__":
    for chosen in sys.argv[2:] or FIGURES:
        FIGURES[chosen](Path(sys.argv[1]))
