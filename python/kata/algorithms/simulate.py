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


@register(id="soft_state")
def soft_state(**states: Data) -> Data:
    """Bundle named results from `soft_solve` into one `start` value for a later solve.

    Pass each result under its original body name. In a recipe each argument reads a result slot.
    The bundle keeps the body metadata in `value["bodies"]` and the position and interior arrays
    under each name.

    >>> from kata.core.value import Data
    >>> saved = Data(value={"body": "a", "rest_digest": None}, arrays={"position": [[0, 0, 0]], "interior": []})
    >>> sorted(soft_state(a=saved).arrays)
    ['a/interior', 'a/position']
    """
    bodies = {}
    arrays = {}
    for name, state in states.items():
        body = state.value["body"]
        if name != body:
            msg = f"state {name!r} belongs to body {body!r}"
            raise ValueError(msg)
        bodies[name] = state.value
        for key in ("position", "interior"):
            arrays[f"{name}/{key}"] = state.arrays[key]
    return Data(value={"bodies": bodies}, arrays=arrays)


def _start_payload(start: Data) -> dict[str, dict[str, Any]]:
    if not isinstance(start, Data):
        msg = "start must be one solve result or a bundle made with soft_state"
        raise TypeError(msg)
    bundled = "bodies" in start.value
    bodies = start.value["bodies"] if bundled else {start.value["body"]: start.value}
    payload = {}
    for name, metadata in bodies.items():
        prefix = f"{name}/" if bundled else ""
        payload[name] = {
            "positions_m": start.arrays[f"{prefix}position"],
            "interior_m": start.arrays[f"{prefix}interior"],
            "rest_digest": metadata["rest_digest"],
        }
    return payload


@register(id="soft_solve")
def soft_solve(  # noqa: PLR0913
    *,
    bodies: Any,
    iterations: int,
    tolerance_n: float,
    contacts: Any = (),
    audit_contacts: Any = (),
    pair_friction: Any = (),
    seams: Any = (),
    threads: int | None = None,
    start: Data | None = None,
    **parts: Geometry,
) -> tuple[dict[str, Data], dict[str, Any]]:
    """Balance soft bodies in quasi-static equilibrium, with contact between listed pairs.

    Each geometry has a name and the material and rest shape set by `soften`. The `bodies` entry for each
    name can specify `fixed` (stable point IDs held at their current positions), `guide_n_m`, `loads_n`
    (point ID to force XYZ) and `thickness_m` (contact cushion). Each seam gives two body names, pairs
    of stable point IDs, stiffness in N/m and tolerance in metres.

    For a solid, `volume.cell_moduli_pa` can override the material with one [mu_pa, kappa_pa] per cell.
    Add a surface membrane with `surface_moduli_n_m={"tension_n_m": ..., "area_n_m": ...}`.
    Membranes can specify `tri_rest` per triangle. On solids and membranes, explicit `hinges` override
    `bending_nm`. Each entry in `segments` gives a, b, rest_m, stiffness_n_m and tension_only. Segment
    indices start at zero with surface points followed by interior nodes.

    List colliding name pairs in `contacts`, with one optional `pair_friction` coefficient per pair.
    Use `audit_contacts` for extra crossing and distance checks without contact forces. The geometry report
    lists each checked pair in `distances`. Each witness gives the original triangle indices at the
    minimum gap. Self pairs exclude triangles sharing a corner and can have no minimum or witness.
    `active_pairs` counts face pairs within the summed cushion for contacts and is zero for audits.

    Each result stores id, position and interior arrays plus body, volume_ratio, peak_m and rest_digest.
    Use `place` to write positions to a geometry. Pass one result or a `soft_state` bundle as `start`
    to continue those bodies. Others start at their current positions. Check progress for convergence.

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
        "audit_contacts": list(audit_contacts),
        "pair_friction": list(pair_friction),
        "seams": list(seams),
        "iterations": iterations,
        "tolerance_n": tolerance_n,
    }
    if start is not None and (payload := _start_payload(start)):
        settings["start"] = payload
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
