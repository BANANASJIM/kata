"""Solving for where soft bodies rest."""

from typing import Any

import numpy as np

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Data, Geometry

MODULI = {"solid": ("soft_moduli_pa", "mu_pa", "kappa_pa"), "membrane": ("soft_moduli_n_m", "tension_n_m", "area_n_m")}


@register(id="soften")
def soften(geometry: Geometry, *, material: Any, reset: bool = False) -> Geometry:
    """Make a geometry a soft body: store its material, and its shape now as the rest shape if it has none.

    `material` is {kind: membrane, tension_n_m, area_n_m} (in-plane shear and area moduli), {kind: solid, mu_pa,
    kappa_pa} (shear and bulk moduli) or {kind: rigid}. `reset` takes the shape now as a new rest shape.
    """
    rest = geometry.point["position"] if reset or "rest" not in geometry.point else geometry.point["rest"]
    return geometry.replace(point={"rest": rest}, whole={"soft": material})


def _body(geometry: Geometry) -> dict[str, Any]:
    # Stark rejects seam copies; drop corner attributes so packing keeps one row per point.
    unsplit = geometry.replace(corner={name: None for name in geometry.corner if name != "point"})
    body = packing.from_geometry(unsplit)
    soft = geometry.whole.get("soft", {"kind": "rigid"})
    if soft["kind"] != "rigid":
        name, first, second = MODULI[soft["kind"]]
        moduli = {"values": [[soft[first], soft[second]]], "level": "part"}
        body["attributes"] |= {"soft_rest_m": body["attributes"].pop("rest"), name: moduli}
    return body


@register(id="soft_solve")
def soft_solve(
    *,
    bodies: Any,
    iterations: int,
    tolerance_n: float,
    contacts: Any = (),
    threads: int | None = None,
    **parts: Geometry,
) -> tuple[dict[str, Data], dict[str, Any]]:
    """Balance soft bodies in quasi-static equilibrium, with frictionless contact between listed pairs.

    Each geometry goes by a name and is soft or rigid as `soften` left it; its points start where they are and
    its rest shape is its `rest`. `bodies` maps each name to {fixed: stable point IDs held where they are,
    thickness_m: contact cushion, bending_nm, guide_n_m, loads_n: {point ID: force XYZ}, volume}; `contacts` is
    pairs of names. Gives, per name, a Data with the `id` and resting `position` of each point; `place` writes
    one back to a geometry. The report tells whether the solve converged.
    """
    settings = {"bodies": bodies, "contacts": list(contacts), "iterations": iterations, "tolerance_n": tolerance_n}
    meshes = {name: _body(part) for name, part in parts.items()}
    solved = native.soft_solve(settings | ({} if threads is None else {"threads": threads}), meshes)
    rested = {
        name: Data(
            arrays={"id": meshes[name]["point_ids"], "position": np.asarray(body["positions_m"], dtype=np.float32)}
        )
        for name, body in solved["bodies"].items()
    }
    return rested, {key: item for key, item in solved.items() if key != "bodies"}
