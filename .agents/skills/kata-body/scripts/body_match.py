"""Pull a start body, hands and feet onto a reference as one recipe. Only curves of our own surface go into it."""

from pathlib import Path
from typing import Any

import numpy as np

import kata
from body_clothed import place_clothed
from body_place import Marks, center, place
from body_solve import solve
from body_surface import coverage, kept_plain, unevenness
from body_trim import detect_trim
from kata.algorithms import mesh, surface
from part_fit import SLOTS, draw, lay, load_neutral, starter
from pose_branches import Array, moved, vertices, xyz
from pose_fit import prepare_corners
from pose_inspect import MEASURE, inspect_fit, safe_change
from take_ref import Reference, geometry, known

Limb = tuple[str | Path, Reference]


def _limb(kind: str, spec: Limb, library: kata.Library) -> tuple[kata.Geometry, dict[str, Any]]:
    """The fitted limb in the frame of the body. One that is saved already, or has no skin to follow, keeps its pose."""
    start, ref = spec
    if np.linalg.det(ref.axes) < 0:
        message = "Use a left-side frame for the mirrored body."
        raise ValueError(message)
    if str(start).endswith(".kata") or ref.skin is None:
        model, actual = starter(start, library)
        cage, info = geometry(model, SLOTS[actual]), {"source": str(start)}
    else:
        actual, cage, _, info = lay(start, ref, library)
    if actual != kind:
        message = f"Expected a {kind}, received a {actual}"
        raise ValueError(message)
    p = ref.world(cage.point["position"]) * 1000
    return moved(cage, prepare_corners(p, vertices(cage))), info  # some corners close when rounded to float32 there


def _torso(start: str, library: kata.Library) -> kata.Geometry:
    """A start body without hands and feet: a mesh of the library, or what a recipe of it has in `body/torso`."""
    asset = library.get(start)
    if asset.kind != "recipe":
        own: kata.Geometry = asset.content
        return own
    return geometry(kata.Character(library).use(asset, id="start"), "body/torso")


def _build(parts: dict[str, kata.Geometry], library: kata.Library) -> kata.Character:
    """The recipe: each part drawn in curves, all welded and made smooth."""
    c = kata.Character(library)
    slots = {}
    for key, part in parts.items():
        kind = key.split(".")[0]
        slot = f"{kind}/cage"
        c = load_neutral(c, kind, slot, f"{kind}_start")
        c = draw(c, slot, f"{kind}/curves", part, (f"{kind}_lines", f"{kind}_fit"))
        slots[key] = kata.At(slot, f"{kind}_fit")
    c = c.apply(mesh.combine, "body/whole", id="join", order=list(parts), stitch="body", mirror=True, **slots)
    return c.apply(surface.subd_evaluate, "body/skin", id="smooth", cage=kata.Live("body/whole"), level=2)


def _measured(v: kata.Geometry, ref: Reference, marks: Marks, hand: Reference, foot: Reference) -> Array:
    """Which points of the result had skin to follow. The right hand and foot are mirrored, so they had none."""
    p = xyz(v)
    seen = (coverage(ref, p) == MEASURE) & ~kept_plain(p, marks["arch"][1], marks["neck"])
    faces = vertices(v)
    for key, limb in (("hand", hand), ("foot", foot)):
        for side in "LR":
            if side == "R" or limb.skin is None:
                seen[faces[v.face[f"region/{key}.{side}"]]] = False
    return np.asarray(seen)


def fit_body(  # noqa: PLR0913
    ref: Reference,
    library: kata.Library,
    *,
    hand: Limb,
    foot: Limb,
    neck: tuple[float, float, float],
    arch: float,
    start: str = "body.neutral",
    elbow: str | None = None,
    knee: str | None = None,
    thickness_m: float = 0.00165,
) -> tuple[kata.Character, dict[str, Any]]:
    """A whole body on `ref`, smooth in `body/skin`, with its curves in `body/curves`, `hand/curves`, `foot/curves`.

    `hand` and `foot`: a start and the left limb taken with `reference(..., wrist=...)` or `ankle=`. `neck`: the middle
    of the neck opening; `arch`: the height of the top of the gap between the legs; both in metres, feet at 0.
    `start`: `body.neutral`, or a recipe of a whole body such as `body.start`. What clothes hide keeps its form. Where
    `ref` has clothes, name its left `elbow` and `knee` joint. `thickness_m`: how far under them the skin lies.
    `report["regions"]` tells the measured points from the inferred ones.
    """
    if not (np.isfinite(thickness_m) and thickness_m >= 0):
        message = "Use a nonnegative shell thickness in metres."
        raise ValueError(message)
    if ref.skin is None:
        message = "No measured skin. Mark at least one exposed region."
        raise ValueError(message)
    bend_names = {key: name for key, name in (("elbow", elbow), ("knee", knee)) if name is not None}
    dressed = bool(ref.mesh.face["region/limit"].any())
    if dressed and len(bend_names) < 2:
        message = "Name the left elbow and knee joint: under clothes nothing else shows where they are."
        raise ValueError(message)
    h, hand_report = _limb("hand", hand, library)
    f, foot_report = _limb("foot", foot, library)
    marks = {
        "wrist": center(h, "hand_cuff.L"),
        "ankle": center(f, "foot_cuff.L"),
        "neck": np.asarray(neck) * 1000,
        "arch": np.array([0, arch * 1000, 0]),
    }
    bends = {key: ref.joints[known(name, ref.joints, "joint")] * 1000 for key, name in bend_names.items()}
    ref, trimmed = detect_trim(ref, marks["neck"][1])
    own = _torso(start, library)
    placed = place_clothed(own, ref, marks | bends, 1000 * thickness_m) if dressed else place(own, ref.mesh, marks)
    core, checks = solve(placed, ref, own, marks, h, thickness=1000 * thickness_m)
    core, checks["rollback"] = safe_change(placed, core, mirror=True)
    p = xyz(core)
    hidden = (coverage(ref, p) != MEASURE) & (coverage(ref, p * [-1, 1, 1]) != MEASURE)
    checks["hidden_shape"] = unevenness(p, xyz(own), vertices(own), hidden)
    c = _build({"body": core, "hand.L": h, "foot.L": f}, library)
    v = geometry(c, "body/skin")
    seen = _measured(v, ref, marks, hand[1], foot[1])
    whole = geometry(c, "body/whole")
    checks |= {f"{key}_off_mm": float(np.linalg.norm(center(whole, key + ".L") - at)) for key, at in bends.items()}
    report = inspect_fit(whole, v) | {
        "surface_checks": checks,
        "hand": hand_report,
        "foot": foot_report,
        "join": c.report("join"),
        "trim_faces": trimmed,
        "regions": {"measured": seen, "inferred": ~seen},
    }
    return c, report
