"""Prescribe a boundary trajectory on the same rest cage at every step."""

import argparse
import json
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import kata

from .bundles import bundles
from .materials import tissues
from .motion import MOTION, curve, extension, linked, targets
from .specimen import DATA, MM, Array, Config, Domain, mesh_domain, surface
from .trial import configure, contacts

FRONT, BACK = DATA["front"], DATA["back"]
PAIR = [FRONT, BACK]
CASES = {
    "refined": ("refined", []),
    "fine": ("free", []),
    "guarded": ("refined", PAIR),
    "two_refined": ("refined", PAIR),
    "two_free": ("free", PAIR),
    "dense": ("dense", []),
    "two": ("coarse", PAIR),
    "front": ("coarse", [FRONT]),
    "rear": ("coarse", [BACK]),
    "local": ("coarse", [FRONT + BACK]),
    "all": ("coarse", [FRONT + BACK + DATA["arm"]]),
    **dict.fromkeys(("shared", "wide", "supported", "tight", "passive", "no_gravity", "no_contact"), ("coarse", [])),
}
WAYPOINTS = [*MOTION["samples"], DATA["axilla"]["press_deg"]]


def sequence() -> Iterator[float]:
    yield WAYPOINTS[0]
    for a, b in pairwise(WAYPOINTS):
        count = int(np.ceil(abs(b - a) / MOTION["step_deg"]))
        yield from np.linspace(a, b, count + 1)[1:].tolist()


def prepare(
    case: str, directory: Path, atlas: Config | None = None, girdle: Config | None = None
) -> tuple[Domain, Config, kata.Part, csr_matrix | None]:
    mode, released = CASES[case]
    cut = DATA["extended_cut"] if case in {"wide", "supported"} else DATA["torso_cut"]
    domain = mesh_domain(cut, atlas)
    assignment = None
    if girdle:
        labels, fibers, routes = bundles(domain, girdle["routes_mm"])
        (directory / "bundles.json").write_text(json.dumps(routes))
        assignment = labels, fibers
    skin = domain.skin
    points, cells, model = tissues(domain, released, assignment, guarded=case == "guarded")
    model["rigid_faces"] = {name: faces.tolist() for name, faces in domain.bones.items()}
    model["skin"] = model["skin"].copy()
    if case == "supported":
        boundary = surface(DATA["torso_cut"])[0][0, 1]
        domain.pins["section"] = np.union1d(domain.pins["section"], np.flatnonzero(points[:, 1] <= boundary))
    if case == "tight":
        model["solver"] = {**model["solver"], "tolerance_n": model["solver"]["tolerance_n"] * DATA["tight_factor"]}
    level = DATA["coarse_level"] if mode == "coarse" else DATA["fine_level"]
    cage, view, lift = configure(skin, model["skin"], "coarse" if mode == "dense" else mode, level)
    if case != "no_contact":
        model["skin"]["contacts"] = contacts(skin, view, domain.head, DATA["axilla"])
    np.savez(
        directory / "rest.npz",
        nodes=points,
        cells=cells,
        elbow=domain.pins["elbow"],
        head=domain.head,
        axis=domain.axis,
        origin=domain.origin,
        ref=view.positions,
        faces=view.indices,
        allow_pickle=False,
        **domain.bones,
    )
    (directory / "system.json").write_text(json.dumps(model))
    return domain._replace(nodes=points, cells=cells, skin=cage), model, view, lift


def record(directory: Path, edit: kata.Edit, view: kata.Part, angle: float, log: list[Config]) -> Array:
    result = edit.receipt["equilibrium"]
    fields = {name: block.pop("strain") for name, block in result["blocks"].items()}
    jac = np.vstack(list(fields.values()))[:, 0]
    tag = str(len(log))
    np.savez(
        directory / (tag + ".npz"),
        state=result["state"],
        p=result["skin_m"],
        base=result["anchors_m"],
        gaps=result["contact_gaps_m"],
        **result["patch_offsets_m"],
        **fields,
    )
    log.append(
        {
            "angle": angle,
            "step": tag,
            "blocks": result["blocks"],
            "crossings": kata.intersecting_faces(result["skin_m"], view.indices)["crossing"].tolist(),
            "geometry": result["geometry"],
            "j": [float(jac.min()), float(jac.max())],
            **result["progress"],
        }
    )
    if angle in WAYPOINTS:
        edit.save(directory / (tag + ".glb"))
    (directory / "log.json").write_text(json.dumps(log))
    if not result["progress"]["converged"]:
        msg = f"Unbalanced load at {angle} degrees, inspect {directory / 'log.json'}"
        raise RuntimeError(msg)
    return np.array(result["state"])


def run(directory: Path, case: str, atlas: Config | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    girdle = json.loads(Path(__file__).with_name("girdle.json").read_text()) if atlas else None
    domain, model, view, lift = prepare(case, directory, atlas, girdle)
    points = domain.nodes
    path = DATA["skin_path"]
    ch = kata.Character().with_part(path, domain.skin)
    predict = extension(points, domain.cells, domain.pins)
    state: Array = np.vstack((points / MM, domain.skin.positions))
    prev = points
    before = None
    last = older = WAYPOINTS[0]
    pending = list(sequence())
    log: list[Config] = []
    while pending:
        angle = pending.pop(0)
        goal = (
            linked(points, domain.pins, domain.head, angle, girdle)
            if girdle
            else targets(points, domain.pins, domain.head, angle)
        )
        delta = np.zeros_like(state) if before is None else (state - before) * ((angle - last) / (last - older))
        move = predict(goal - prev - delta[: len(points)] * MM)
        skin_move = move[: len(domain.skin.positions)] if lift is None else lift @ move[: lift.shape[1]]
        start = state + delta + np.vstack((move, skin_move))
        model["blocks"]["deltoid"]["stretch"] = 1 if case == "passive" else curve(angle, "deltoid_stretch")
        load = {
            "gravity": [0, 0, 0] if case == "no_gravity" else DATA["gravity"],
            "pins": {k: [[int(i), (goal[i] / MM).tolist()] for i in ids] for k, ids in domain.pins.items()},
            "start": start.tolist(),
        }
        try:
            edit = kata.tissue_solve(ch, path, model, load)
        except kata.KataError as error:
            if "inverted initial" not in str(error) or abs(angle - last) < MOTION["minimum_step"]:
                raise
            pending[:0] = [(angle + last) / 2, angle]
            continue
        before = state if angle != last else None
        older, last = last, angle
        state = record(directory, edit, view, angle, log)
        prev = goal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--anatomy", type=Path)
    options = parser.parse_args()
    run(options.output, options.case, json.loads(options.anatomy.read_text()) if options.anatomy else None)
