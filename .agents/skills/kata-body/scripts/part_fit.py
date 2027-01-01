"""Pull a start hand or foot onto a reference. Only curves of our own surface go into the recipe."""

from pathlib import Path
from typing import Any

import numpy as np

import kata
import pose_curves
from kata.algorithms import source, surface, topology
from pose_branches import Sections
from pose_fit import prepare_fit, pull
from pose_inspect import inspect_fit, safe_change
from pose_metrics import audit, tip_coverage
from pose_steer import steer
from take_ref import Reference, geometry

NEUTRAL = Path(__file__).resolve().parents[1] / "library"
SLOTS = {"hand": "start/cage", "foot": "foot/cage.L"}
WEBS = [[13, 247], [358, 357], [250, 6], [75, 74], [74, 76]]  # edges between the fingers of hand.neutral


def body_library(folder: str | Path, *more: str | Path) -> kata.Library:
    """Your own library in `folder`, with the neutral parts of this skill and any other libraries behind it.

    The code that rebuilds a part from its curves goes into `folder`, so recipes made here open with these folders.
    """
    library = kata.Library(folder, *more, NEUTRAL)
    library.add(
        "body.curves",
        Path(pose_curves.__file__).read_text(encoding="utf-8"),
        kind="algorithm",
        source="pose_curves.py of the kata-body skill",
        author="The Kata authors",
        license="GPL-3.0-or-later",
        extra={"entry": "replay", "live": ["cage", "guides"]},
    )
    return library


def load_neutral(c: kata.Character, kind: str, slot: str, step: str) -> kata.Character:
    """Put the neutral body, hand or foot into a slot."""
    c = c.apply(source.load, slot, id=step, value=c.library.get(f"{kind}.neutral"))
    if kind == "hand":
        c = c.apply(topology.crease, slot, id=f"{step}_webs", cage=slot, edges=WEBS, sharpness=0.52)
    return c


def draw(c: kata.Character, slot: str, guides: str, part: kata.Geometry, ids: tuple[str, str]) -> kata.Character:
    """Two steps: the curves of `part`, and the cage in `slot` rebuilt from them."""
    network = kata.algorithm.from_asset(c.library.get("body.curves"))
    c = c.apply(surface.curve_set, guides, id=ids[0], curves=pose_curves.drawing(part))
    return c.apply(network, slot, id=ids[1], cage=kata.At(slot), guides=kata.Live(guides))


def starter(start: str | Path, library: kata.Library) -> tuple[kata.Character, str]:
    """A start as a character, and whether it is a hand or a foot.

    `start` is "hand.neutral" or "foot.neutral", a recipe of your library that fills the same slots, or a `.kata` that
    `fit_limb` made before.
    """
    if str(start).endswith(".kata"):
        c = kata.open(start, library)
        return c, next(kind for kind, slot in SLOTS.items() if slot in c.values)
    kind = str(start).split(".")[0]
    asset = library.get(str(start))
    if asset.kind == "recipe":
        return kata.Character(library).use(asset, id="start"), kind
    c = load_neutral(kata.Character(library), kind, SLOTS[kind], "start")
    return draw(c, SLOTS[kind], f"{kind}/curves", geometry(c, SLOTS[kind]), ("drawing", "pull")), kind


def lay(start: str | Path, ref: Reference | kata.Geometry, library: kata.Library) -> tuple[str, Any, Sections, Any]:
    """Which limb it is, its cage laid on the reference, the digits found there, and a report."""
    model, kind = starter(start, library)
    hand = kind == "hand"
    target = ref.mesh if isinstance(ref, Reference) else ref
    guess, goal, report = prepare_fit(geometry(model, SLOTS[kind]), target, hand=hand)
    cage, fit = pull(guess, goal, hand=hand)
    report.update(warnings=fit["warnings"], folded_face_ids=fit["folded_face_ids"])
    cage, report["rollback"] = safe_change(guess, cage)
    if not hand:
        aligned = steer(cage, goal)
        if inspect_fit(aligned)["clean"]:
            cage = aligned
    return kind, cage, goal, report


def fit_limb(
    start: str | Path, ref: Reference | kata.Geometry, library: kata.Library
) -> tuple[kata.Character, dict[str, Any]]:
    """A start hand or foot pulled onto `ref`, as a character with the curves in `<kind>/curves`, and a report.

    All distances in the report are taken on the surface rebuilt from the recipe.
    """
    kind, cage, goal, report = lay(start, ref, library)
    slot = SLOTS[kind]
    c = load_neutral(kata.Character(library), kind, slot, "start")
    c = draw(c, slot, f"{kind}/curves", cage, ("drawing", "pull"))
    c = c.apply(surface.subd_evaluate, "skin", id="skin", cage=kata.Live(slot), level=2)
    rebuilt, skin = geometry(c, slot), geometry(c, "skin")
    moved = np.linalg.norm(rebuilt.point["position"] - cage.point["position"], axis=1)
    report.update(start=str(start), replay_mm=float(moved.max()) * 1000)
    report.update(inspect_fit(rebuilt, skin))
    report.update(audit(skin, goal.g), **tip_coverage(skin, goal.g, goal))
    return c, report
