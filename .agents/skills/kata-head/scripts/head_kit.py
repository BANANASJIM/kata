"""Open a start head, move its curves, take the skin of a reference head, and aim the camera.

Metres; +Y is up, the face looks along +Z, the character's left is +X. `reference` puts the bottom of the chin at
(0, 0, 0.031), where the start heads have it, so one camera serves both.
"""

import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, shape, surface, topology

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import distances, ease, geometry, known, near
from model_parts import Choice, Model, load, take

Move = Callable[[np.ndarray], np.ndarray]
Curves = dict[str, dict[str, Any]]
CAGE, SKIN = "start/cage", "head/skin"
CHIN = (0, 0, 0.031)
THREE = {"front": (0, 0), "45": (45, 0), "side": (90, 0)}
VIEWS = {**THREE, "back 45": (135, 0), "below": (30, -35), "above": (30, 35)}


def start(library: kata.Library, name: str = "head.start_nelly") -> kata.Character:
    """A character with a start head of a library: the cage in CAGE, the smooth head in SKIN.

    What the start itself warns of is known and left out here; `Character.earlier_warnings` has it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        head = kata.Character(library).use(library.get(name), id="start")
        smooth = kata.algorithm.from_asset(library.get("head.skin"))
        return head.apply(smooth, SKIN, id="skin", cage=kata.Live(CAGE), level=3)


# ---- change the shape


def move_curves(curves: Mapping[str, Any], move: Move) -> Curves:
    """Curves taken along by `move`, a function from (n, 3) places to (n, 3) places."""
    out = {}
    for name, line in curves.items():
        curve = line["curve"]
        x = np.array([curve["controls"][k] for k in curve["order"]], float)
        new = {**curve, "controls": dict(zip(curve["order"], move(x).tolist(), strict=True))}
        if curve.get("tangents") is not None:  # directions, so they turn with the place they start from
            ends, step = x[[0, -1]], 0.01 * np.array(curve["tangents"])
            new["tangents"] = ((move(ends + step) - move(ends)) / 0.01).tolist()
        out[name] = {**line, "curve": new}
    return out


def reshape(character: kata.Character, move: Move, name: str = "head.start_nelly") -> kata.Character:
    """The start head `name` with all its lines moved by `move`. Begins from the start each time, never adds up."""
    shared = character.library.get(name)
    pull = next(entry for entry in shared.content["entries"] if entry.get("algorithm") == "subd_fit")
    settings = dict(pull["parameters"]["settings"])
    settings["curves"] = move_curves(settings["curves"], move)
    return character.replace("start", shared, changes=[{"revise": pull["id"], "parameters": {"settings": settings}}])


def adjust(character: kata.Character, move: Move, step: str = "match") -> kata.Character:
    """A matched head with a place moved by hand: `move` takes (n, 3) places to places.

    It moves the curves of that step, so calls add up and the recipe grows no longer.
    """
    entries = {e.id: e for e in character.recipe.entries}
    entry = entries[known(step, entries, "step")]
    settings = dict(entry.parameters["settings"])
    settings["curves"] = move_curves(settings["curves"], move)
    return character.revise(step, settings=settings)


def keep_curves(
    character: kata.Character,
    laid: kata.Geometry,
    *,
    step: str = "match",
    tolerance_m: float | dict[str, float] | None = None,
) -> kata.Character:
    """Put `laid`, the cage of the character pulled onto a reference, into its recipe as curves of our own surface."""
    settings: dict[str, Any] = {"mirror": True}
    found = surface.subd_curves(laid, start=geometry(character, CAGE), settings=settings, tolerance_m=tolerance_m)
    print(len(found["curves"]), "curves read back,", *found["warnings"] or ["nothing lost"])
    return character.apply(surface.subd_fit, CAGE, id=step, settings={**settings, "curves": found["curves"]})


# ---- the skin of a reference head, to look at and to measure; never saved


def _chin(face: kata.Geometry) -> np.ndarray:
    x = face.point["position"]
    middle = x[abs(x[:, 0]) < 1e-3]
    if not len(middle):
        msg = "the first part misses the midline. Choose all the skin across the nose and chin"
        raise ValueError(msg)
    tip = middle[middle[:, 2].argmax()]  # of the nose
    below = middle[(middle[:, 2] > tip[2] - 0.045) & (middle[:, 1] < tip[1]) & (middle[:, 1] > tip[1] - 0.08)]
    if not len(below):
        msg = "no chin below the nose. Include the lower face in the first part, with the same seams"
        raise ValueError(msg)
    chin: np.ndarray = below[below[:, 1].argmin()]
    return chin


def reference(file: str | Path | Model, skin: Choice, *, neck: float = 0.045) -> kata.Geometry:
    """The skin of a head, both sides of each ear included. `skin`: {part: pieces}, as for `take`, face first.

    The nose and chin are found on the first part. Anything more than `neck` below the chin is left out.
    """
    skins = [mesh.weld(piece)[0] for _, piece in take(load(file), skin)]
    chin = _chin(skins[0])
    kept = {}
    for k, part in enumerate(skins):
        y = part.point["position"][part.corner["point"], 1]
        lowest = np.minimum.reduceat(y, np.r_[0, np.cumsum(part.face["size"].astype(int))[:-1]])
        cut = mesh.extract_faces(part, faces=part.face["id"][lowest > chin[1] - neck])[0]
        kept[f"p{k}"] = kata.Geometry.polygons(cut.point["position"], cut.corner["point"], cut.face["size"])
    whole = kept["p0"]
    if len(kept) > 1:
        whole, _ = mesh.combine(**kept, tag_parts=False, weld_tolerance_m=2e-5, validate_seams=False)
    whole, _ = surface.round_facets(whole)
    move = [[1, 0, 0, 0], [0, 1, 0, CHIN[1] - chin[1]], [0, 0, 1, CHIN[2] - chin[2]], [0, 0, 0, 1]]
    placed: kata.Geometry = shape.transform(whole, matrix=move)
    return placed.replace(whole={"moved": move})


def dress(file: str | Path | Model, ref: kata.Geometry, begins: str = "part/hair") -> dict[str, kata.Geometry]:
    """What the reference wears, {part: geometry} for all parts whose name begins so, moved as `ref` was."""
    move = [[float(v) for v in row] for row in ref.whole["moved"]]
    return {k: shape.transform(g, matrix=move) for k, g in load(file).items() if k.startswith(begins)}


# ---- look

Aim = tuple[tuple[float, float, float], float, dict[str, tuple[float, float]]]
CLOSE: dict[str, Aim] = {  # middle of the picture on the start heads, its height, and from where to look
    "eye": ((0.036, 0.075, 0.03), 0.055, {"front": (0, 0), "45": (45, 0), "above": (30, 35)}),
    "mouth": ((0, 0.03, 0.042), 0.045, {"front": (0, 0), "45": (45, 0), "side": (90, 0)}),
    "nose": ((0, 0.055, 0.045), 0.05, {"front": (0, 0), "45": (45, 0), "side": (90, 0)}),
    "ear": ((0.065, 0.06, -0.02), 0.075, {"front": (0, 0), "side": (90, 0), "back 45": (135, 0)}),
    "jaw": ((0.01, 0.025, 0.0), 0.12, {"70": (70, 0), "below": (30, -35), "back 45": (135, 0)}),
}


def close_views(*parts: str) -> dict[str, Any]:
    """Detail cameras to add to the views of `kata.sheet`, as in `THREE | close_views("eye", "ear side")`."""
    cameras = {}
    for request in parts:
        part, _, view = request.partition(" ")
        at, height, views = CLOSE[known(part, CLOSE, "close view")]
        for name in [view] if view else views:
            yaw, pitch = views[known(name, views, f"view of the {part}")]
            cameras[f"{part} {name}"] = kata.orbit_camera(at, azimuth_deg=yaw, elevation_deg=pitch, height_m=height)
    return cameras


def line_points(character: kata.Character, name: str) -> np.ndarray:
    """The places along a named line of the cage, on the smooth head, in its order."""
    skin, _ = surface.subd_evaluate(character[CAGE], level=3)
    at = dict(zip(skin.point["id"].tolist(), skin.point["position"], strict=True))
    return np.array([at[i] for i in topology.trace_loop(skin, name)["point_ids"]])


def draw_lines(
    character: kata.Character, names: str | Sequence[str], camera: dict[str, Any], *, size: int = 1400
) -> kata.Picture:
    """The named lines of the cage on the smooth head, each in its colour and with its name, where they show."""
    skin, _ = surface.subd_evaluate(character[CAGE], level=3)
    lines = [f"head:{name}" for name in ([names] if isinstance(names, str) else names)]
    look = {"shader": "clay", "cull": "back", "msaa": True, "names": lines}
    return kata.render({"head": skin}, camera, look=look, size=(size, size))


__all__ = [
    "CAGE",
    "CHIN",
    "SKIN",
    "THREE",
    "VIEWS",
    "adjust",
    "close_views",
    "distances",
    "draw_lines",
    "dress",
    "ease",
    "geometry",
    "keep_curves",
    "line_points",
    "move_curves",
    "near",
    "reference",
    "reshape",
    "start",
]
