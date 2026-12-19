"""Solving for where soft bodies rest."""

from typing import Any

import numpy as np

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry
from kata.kernels import native

MODULI = {"solid": ("soft_moduli_pa", "mu_pa", "kappa_pa"), "membrane": ("soft_moduli_n_m", "tension_n_m", "area_n_m")}


@register(id="soften")
def soften(geometry: Geometry, *, material: Any, reset: bool = False) -> Geometry:
    """Make a geometry a soft body: store its material, and its shape now as the rest shape if it has none.

    `material` is {kind: membrane, tension_n_m, area_n_m} (in-plane shear and area moduli), {kind: solid, mu_pa,
    kappa_pa} (shear and bulk moduli) or {kind: rigid}. `reset` takes the shape now as a new rest shape.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> "rest" in soften(g, material={"kind":"rigid"}).point
    False
    """
    native.soft_material(material)
    if material["kind"] == "rigid":
        return geometry.replace(point={"rest": None}, whole={"soft": material})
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


@query(id="measure_rest")
def measure_rest(geometry: Geometry) -> dict[str, Any]:
    """Measure rest extent and closed volume in metres and cubic metres, or explain unmeasured volume.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> measure_rest(g)["extent_m"]
    [1.0, 1.0, 0.0]
    """
    return native.measure_rest(_body(geometry))


@register(id="soft_solve")
def soft_solve(  # noqa: PLR0913
    *,
    bodies: Any,
    iterations: int,
    tolerance_n: float,
    contacts: Any = (),
    pair_friction: Any = (),
    seams: Any = (),
    threads: int | None = None,
    start: Data | None = None,
    **parts: Geometry,
) -> tuple[dict[str, Data], dict[str, Any]]:
    """Balance soft bodies in quasi-static equilibrium, with contact between listed pairs.

    Each geometry goes by a name and is soft or rigid as `soften` left it; its points start where they are and
    its rest shape is its `rest`. `bodies` maps each name to {fixed: stable point IDs held where they are,
    thickness_m: contact cushion, bending_nm, guide_n_m, loads_n: {point ID: force XYZ}, volume}; `contacts` is
    pairs of names. Supply one friction coefficient per pair in pair_friction or omit for frictionless contact.
    Each seam gives bodies (two names), pairs of stable point IDs, stiffness in N/m and tolerance in metres.
    Gives, per name, a Data with the `id` and resting `position` of each point; `place` writes
    one back to a geometry. The report tells whether the solve converged.
    Each result stores interior nodes in arrays and body, volume_ratio, peak_m and rest_digest in value.
    Pass one result as start to continue that body. Other bodies start at their current positions.

    >>> from kata.core.value import Geometry
    >>> from kata.algorithms.simulate import soften
    >>> sheet = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> film = soften(sheet, material=dict(kind="membrane", tension_n_m=2, area_n_m=5))
    >>> posed_film = film.replace(point={"position": film.point["position"] + [0,0,.01]})
    >>> poses = {"bodies": {"film": {"fixed": [0, 1]}}, "iterations": 50, "tolerance_n": 1e-6}
    >>> first, _ = soft_solve(**poses, film=film)  # doctest: +SKIP
    >>> second, _ = soft_solve(**poses, film=posed_film, start=first["film"])  # doctest: +SKIP
    """
    settings: dict[str, Any] = {
        "bodies": bodies,
        "contacts": list(contacts),
        "pair_friction": list(pair_friction),
        "seams": list(seams),
        "iterations": iterations,
        "tolerance_n": tolerance_n,
    }
    if start is not None:
        settings["start"] = {
            start.value["body"]: {
                "positions_m": start.arrays["position"],
                "interior_m": start.arrays["interior"],
                "rest_digest": start.value["rest_digest"],
            }
        }
    meshes = {name: _body(part) for name, part in parts.items()}
    solved = native.soft_solve(settings | ({} if threads is None else {"threads": threads}), meshes)
    rested = {
        name: Data(
            value={"body": name} | {key: body[key] for key in ("volume_ratio", "peak_m", "rest_digest")},
            arrays={
                "interior": np.asarray(body["interior_m"], dtype=np.float64).reshape(-1, 3),
                "id": meshes[name]["point_ids"],
                "position": np.asarray(body["positions_m"], dtype=np.float32),
            },
        )
        for name, body in solved["bodies"].items()
    }
    return rested, {key: item for key, item in solved.items() if key != "bodies"}
