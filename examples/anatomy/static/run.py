"""Assemble the standard body and solve from rest."""

import argparse
import json
from pathlib import Path

import numpy as np

import kata
from examples.anatomy.specimen import DATA, MM, Config
from kata import body

from .bones import DESIGN, centers
from .fill import domain
from .regions import partition


def assemble(base: Config, layers: list[Config], volume: float) -> tuple[kata.Character, Config, Config]:
    ch = kata.body_surface(body.generate(base, level=DESIGN["level"]), layers=layers).value
    part = ch.part(body.SKIN)
    rows = centers(base)
    xyz, cells, pins, solids = domain(part, rows, volume)
    nodes = xyz / MM
    system = {
        "nodes": nodes.tolist(),
        "blocks": partition(part, rows, xyz, cells),
        "rigid_faces": {key: faces.tolist() for key, faces in solids.items()},
        "patches": {},
        "skin": {**DATA["skin"], **DESIGN["skin"]},
        "solver": {**DATA["solver"], **DESIGN["solver"]},
    }
    load = {
        "pins": {name: list(zip(ids.tolist(), nodes[ids].tolist(), strict=True)) for name, ids in pins.items()},
        "fixed_controls": pins["neck"][:-1].tolist(),
        "gravity": DATA["gravity"],
    }
    return ch, system, load


def generate(out: Path, recipe: Config, volume: float) -> None:
    base = body.compose(recipe.get("base", {}))
    ch, system, load = assemble(base, recipe.get("layers", []), volume)
    edit = kata.tissue_solve(ch, body.SKIN, system, load)
    eq = edit.receipt["equilibrium"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "equilibrium.json").write_text(json.dumps(eq))
    if not (eq["progress"]["converged"] and eq["geometry"]["valid"]):
        msg = f"Inspect progress and geometry in {out / 'equilibrium.json'}"
        raise ValueError(msg)
    edit.value.save(out / "cage.glb")
    saved = kata.load(out / "cage.glb")[0]
    view, _ = kata.subd_evaluate(saved.part(body.SKIN), system["skin"]["level"])
    surface = kata.Character().with_skeleton(saved.skeleton, {body.SKIN: view}).with_mapping(saved.mapping)
    surface.save(out / "body.glb")
    result = kata.load(out / "body.glb")[0].part(body.SKIN)
    np.testing.assert_array_equal(result.positions, view.positions)
    np.testing.assert_allclose(result.positions, eq["skin_m"], atol=np.finfo(np.float32).eps)
    report = {
        "progress": eq["progress"],
        "rigid_solids": len(system["rigid_faces"]),
        "blocks": len(system["blocks"]),
        "cells": sum(len(v["cells"]) for v in system["blocks"].values()),
        "controls": len(saved.part(body.SKIN).positions),
        "samples": len(view.positions),
        "soft_mass_kg": eq["mass_kg"],
        "force_imbalance_n": (
            np.sum(list(eq["reactions_n"].values()), axis=0)
            + eq["skin_reaction_n"]
            + np.array(load["gravity"]) * eq["mass_kg"]
        ).tolist(),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--max-cell-mm3", type=float, default=DESIGN["max_cell_mm3"])
    args = parser.parse_args()
    generate(args.output, json.loads(args.recipe.read_text()) if args.recipe else {}, args.max_cell_mm3)
