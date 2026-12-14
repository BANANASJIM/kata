"""Rest face in Kata's anatomy frame. Raster samples retain their source triangles."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

import kata

type Array = NDArray[np.float64]
type Mask = NDArray[np.bool_]
type Record = dict[str, Any]

# Pixel centres in E. Leave room below the chin and above the brow.
PPU = 200
WIDTH, HEIGHT = 440, 340
TOP = 1.65
_MIN_DEPTH = -0.5
_MIN_FACING = 0.25
X, T = np.meshgrid((np.arange(WIDTH) + 0.5 - WIDTH / 2) / PPU, TOP - (np.arange(HEIGHT) + 0.5) / PPU)


def _largest(indices: NDArray[np.uint32]) -> NDArray[np.intp]:
    """Connected by vertex index. Welding first can join the skin to eyelashes and teeth."""
    if not indices.size:
        msg = "Select a face part with triangles"
        raise ValueError(msg)
    labels = np.arange(int(indices.max()) + 1)
    while True:
        old = labels.copy()
        low = labels[indices].min(axis=1)
        for column in indices.T:
            np.minimum.at(labels, column, low)
        labels = labels[labels]
        if np.array_equal(labels, old):
            break
    islands = labels[indices[:, 0]]
    return np.flatnonzero(islands == np.bincount(islands).argmax())


def _isolate(character: kata.Character, path: str) -> tuple[kata.Character, NDArray[np.intp]]:
    part = character.part(path)
    faces = _largest(part.indices)
    lookup = {int(source): i for i, source in enumerate(faces)}
    marks = {k: (lookup[i], w) for k, (i, w) in part.landmarks.items() if i in lookup}
    # Only this temporary triangle subset loses the original polygon grouping.
    mesh = part.replace(indices=part.indices[faces], polygon_sizes=None, landmarks=marks, regions={})
    return character.with_part(path, mesh), faces


def _unit(v: Array) -> Array:
    return v / np.maximum(1e-15, np.linalg.norm(v, axis=-1, keepdims=True))


def angle(a: Array, b: Array) -> Array:
    """Chord length is well conditioned around zero, including for identical meshes."""
    return np.degrees(2 * np.arcsin(np.minimum(1, np.linalg.norm(a - b, axis=-1) / 2)))


def _box(a: Array, radius: int, axis: int) -> Array:
    v = a.swapaxes(0, axis)
    # A clipped box sum. The final normalization of the vector handles missing samples.
    i = np.arange(len(v))
    total = np.concatenate((np.zeros_like(v[:1]), np.cumsum(v, axis=0)))
    return (total[np.minimum(len(v), i + radius + 1)] - total[np.maximum(0, i - radius)]).swapaxes(0, axis)


def _blur(normals: Array, radius: int) -> Array:
    for _ in range(3):
        normals = _box(_box(normals, radius, 1), radius, 0)
    return _unit(normals)


def _stencil(valid: Mask, step: int, axis: int) -> Mask:
    # Neither a missing eye nor the opposite side of a cut should contribute a tangent.
    return np.equal(_box(valid.astype(float), step, axis), 2 * step + 1)


def _bands(normal: Array, valid: Mask) -> tuple[Array, Array, Array]:
    """Two perpendicular sections per pixel. Missing sections remain NaN."""
    fine, broad = _blur(normal, 2), _blur(normal, 7)
    ripple, turn = [], []
    for axis in (0, 1):
        short, long = 8, 12
        middle = _unit(np.roll(fine, short, axis) + np.roll(fine, -short, axis))
        deviation = angle(fine, middle)
        swing = angle(np.roll(broad, long, axis), np.roll(broad, -long, axis))
        ripple.append(np.where(_stencil(valid, short, axis), deviation, np.nan))
        turn.append(np.where(_stencil(valid, long, axis), swing, np.nan))
    return broad, np.stack(ripple, -1), np.stack(turn, -1)


def render(mesh: kata.Character, yaw: float = 0) -> kata.Render:
    radians = np.radians(yaw)
    return kata.render(
        mesh,
        {"base": "front", "margin": 0, "direction": [np.sin(radians), 0, np.cos(radians)]},
        size=(WIDTH, HEIGHT),
        radius=HEIGHT / (2 * PPU),
        at=[0, TOP - HEIGHT / (2 * PPU), 0],
        channels=["id", "depth", "normal"],
        backend="cpu",
    )


@dataclass
class Face:
    """Reusable measurements of one static shell, independent of all comparisons."""

    anatomy: Record
    source: kata.Character
    source_faces: dict[str, NDArray[np.intp]]
    mesh: kata.Character
    native: kata.Character
    front: kata.Render
    depth: Array
    valid: Mask
    broad: Array
    ripple: Array
    turn: Array

    def anchor(self, col: int, row: int) -> Record | None:
        """The exact original part, triangle, barycentrics and rest point at one pixel."""
        hit = kata.pick(self.front, [[col, row]])["hits"][0]
        if hit is None:
            return None
        part = hit["path"]
        anchor = hit["anchor"]
        face = self.source_faces[part][anchor["face"]]
        scale = self.anatomy["scale"]
        world = np.array(hit["point"]) @ scale["axes"] * scale["e"] + scale["origin"]
        original = anchor | {"face": int(face)}
        address = kata.address(self.source, part, original)
        return {**address, "part": part, **original, "at": hit["point"], "position": world.tolist()}

    def registration(self) -> Record:
        return {
            **self.anatomy["scale"],
            "parts": {k: len(v) for k, v in self.source_faces.items()},
            "unknown": {k: v["unknown"] for k, v in self.anatomy["curves"].items() if "unknown" in v},
        }


def _meshes(
    character: kata.Character, paths: Sequence[str], scale: Record
) -> tuple[kata.Character, kata.Character, dict[str, Array]]:
    """Use identical positions for both lighting passes and geometric normals for the grazing mask."""
    mesh, native = kata.Character(), kata.Character()
    triangles = {}
    axes = np.array(scale["axes"]).T
    for path in paths:
        part = character.part(path)
        xyz = (part.positions - scale["origin"]) @ axes / scale["e"]
        indices = part.indices
        a, b, c = xyz[indices].transpose(1, 0, 2)
        triangles[path] = _unit(np.cross(b - a, c - a))
        normals = kata.vertex_normals(xyz, indices)
        mesh = mesh.with_part(path, kata.Part(xyz, indices, normals=normals))
        stored = normals if part.normals is None else part.normals @ axes
        native = native.with_part(path, kata.Part(xyz, indices, normals=stored))
    return mesh, native, triangles


def _grid_standard() -> Record:
    standard = kata.anatomy_standard()
    for definition in standard["targets"]["head"]["curves"].values():
        kind = next(iter(definition["kind"].values()))
        if isinstance(kind, dict):
            kind["step"] = 1 / PPU
    return standard


def _register(
    character: kata.Character,
    parts: Sequence[str] | None,
    hints: Mapping[str, Any] | None,
    *,
    largest: bool,
) -> tuple[kata.Character, Record, dict[str, NDArray[np.intp]]]:
    source: dict[str, NDArray[np.intp]] = {}
    if largest:
        if parts is None:
            parts = kata.anatomy(character)["parts"]
        for path in parts:
            character, source[path] = _isolate(character, path)
    report = kata.anatomy(character, parts=parts, hints=hints, standard=_grid_standard())
    paths = report["parts"]
    if not largest:
        source = {path: np.arange(len(character.part(path).indices)) for path in paths}
    scale = report["scale"]
    if "unknown" in scale:
        msg = f"Cannot register {paths}. {scale['unknown']}."
        if not largest:
            msg += " For merged materials try largest=True on the skin part."
        raise ValueError(msg)
    return character, report, source


def sample(
    character: kata.Character,
    *,
    parts: Sequence[str] | None = None,
    hints: Mapping[str, Any] | None = None,
    largest: bool = False,
) -> Face:
    """Measure upright +Z skin. Set largest for an imported part containing separate overlay islands.

    Parts and hints follow kata.anatomy. The optional island selection is per part and uses
    triangle count. Neither skinning nor a pose, material or supplied normal affects the scores.
    """
    original = character
    character, report, source = _register(character, parts, hints, largest=largest)
    paths, scale = report["parts"], report["scale"]
    mesh, native, triangles = _meshes(character, paths, scale)
    front = render(mesh)
    data = front.channels
    ids = data["id"]
    flat = np.zeros((*T.shape, 3))
    for i, key in enumerate(front.parts):
        hit = ids[..., 0] == i
        flat[hit] = triangles[key][ids[..., 1][hit]]
    depth = float(front.project([[0, 0, 0]])[0, 2]) - data["depth"].astype(float)
    # Suppress rear skin through openings and near-tangent rays. Compare outlines separately.
    valid = (ids[..., 0] >= 0) & (depth > _MIN_DEPTH) & (flat[..., 2] > _MIN_FACING)
    broad, ripple, turn = _bands(np.where(valid[..., None], data["normal"], 0).astype(float), valid)
    return Face(
        report, original, source, mesh, native, front, np.where(valid, depth, np.nan), valid, broad, ripple, turn
    )


def partial_profile(face: Face) -> Array:
    """Keep the usable stations when a lip opening interrupts anatomy's complete profile."""
    limits = kata.anatomy_standard()["targets"]["head"]["curves"]["profile"]["kind"]["profile"]
    t = np.arange(round(limits["from"] * PPU), round(limits["to"] * PPU) + 1) / PPU
    z = np.full_like(t, np.nan)
    for path in face.mesh.parts():
        part = face.mesh.part(path)
        triangles = part.positions[part.indices].astype(float)
        opposite = np.roll(triangles, 1, axis=1)
        crosses = (triangles[..., 0] > 0) != (opposite[..., 0] > 0)
        a, b = triangles[crosses], opposite[crosses]
        # Each intersected triangle yields two edge hits on x=0. Interpolate only
        # inside that segment. Empty stations and slopes crossing them stay absent.
        ends = a + (b - a) * (a[:, :1] / (a[:, :1] - b[:, :1]))
        for start, end in ends.reshape(-1, 2, 3):
            hit = (start[1] <= t) != (end[1] <= t)
            if hit.any():
                weight = (t[hit] - start[1]) / (end[1] - start[1])
                z[hit] = np.fmax(z[hit], start[2] + weight * (end[2] - start[2]))
    return np.column_stack([t, z])
