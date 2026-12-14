"""Author closed nail plates on the settled surface through surface_panels."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import kata
from examples.anatomy.specimen import MM, Array, Config
from kata import body

DESIGN = json.loads(Path(__file__).with_name("nails.json").read_text())


def unit(v: Array) -> Array:
    return np.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True))


def plate(rings: Array, profile: list[float], thickness: float) -> tuple[Array, Array]:
    width, length = profile
    centers = rings.mean(1)
    along = unit(centers[-1] - centers[0])
    across = unit(np.cross(rings[1, 0] - centers[1], along))
    dorsal = np.cross(along, across)
    extent = np.linalg.norm(centers[-1] - centers[0])
    half = np.ptp(rings[1] @ across) * width / 2
    s, t = np.meshgrid(np.linspace(-1, 1, DESIGN["columns"]), np.linspace(0, 1, DESIGN["rows"]))
    start = 1 - length + length * DESIGN["root_radius"] * s**2
    stop = 1 - DESIGN["tip_radius"] * s**4
    u = half * s * (1 - DESIGN["taper"] * (2 * t - 1) ** 4)
    v = extent * (start + (stop - start) * t)
    height = (rings[1, 0] - centers[1]) @ dorsal
    guesses = centers[0] + u[..., None] * across + v[..., None] * along + height * dorsal
    # Round the plate transversely and lift the free edge off the distal pulp.
    lift = np.maximum(0, (t - 1) / DESIGN["free_edge"] + 1) ** 2
    relief = thickness * (DESIGN["crown"] * (1 - s**2) + lift)
    return guesses, relief


def plates(skin: kata.Part, base: Config, spec: Config) -> Config:
    cage = body.build(body.Form(**base["form"]))
    ids = dict(zip(cage.names, range(len(cage.names)), strict=True))
    mirror = dict(zip(cage.paired, range(len(ids), len(ids) + len(cage.paired)), strict=True))
    v = skin.positions.astype(float) * MM
    thickness = spec["thickness_mm"]
    panels = {}
    for name, profile in spec["digits"].items():
        rows = np.array([[i for key, i in ids.items() if key.startswith(f"{name}.{r}.")] for r in spec["stations"]])
        for side, indices in [("L", rows), ("R", np.vectorize(mirror.__getitem__)(rows))]:
            panels[f"{name}.{side}"] = plate(v[indices], profile, thickness)
    guesses, relief = map(np.stack, zip(*panels.values(), strict=True))
    nearest = kata.closest_points(v, skin.indices, guesses.reshape(-1, 3))
    tri = skin.indices[nearest["face"]]
    normal = unit(np.einsum("ij,ijk->ik", nearest["barycentric"], np.asarray(skin.normals)[tri]))
    distance = relief.ravel() + thickness + DESIGN["clearance_mm"]
    surface = nearest["point"] + normal * distance[:, None]
    sigma = DESIGN["smoothing"]
    surface = gaussian_filter(surface.reshape(guesses.shape), (0, sigma, sigma, 0), mode="nearest")
    return {
        name: {"rows": (points / MM).tolist()}
        for name, points in zip(panels, surface.reshape(guesses.shape), strict=True)
    }


def dress(surface: kata.Character, base: Config) -> kata.Character:
    skin = surface.part(body.SKIN)
    positions = [skin.positions]
    faces = [skin.indices]
    for region in ("hand", "foot"):
        spec = DESIGN[region]
        pattern = {"panels": plates(skin, base, spec), "thickness": spec["thickness_mm"] / MM}
        surface = kata.surface_panels(surface, "nails." + region, pattern).value
        part = surface.part("nails." + region)
        faces.append(part.indices + sum(map(len, positions)))
        positions.append(part.positions)
    if len(kata.intersecting_faces(np.vstack(positions), np.vstack(faces))["crossing"]):
        msg = "Nail plate crossing. Check digit widths and the dorsal clearances."
        raise ValueError(msg)
    return surface
