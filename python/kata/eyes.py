"""Build skinned eye layers from annotated openings. Run python -m kata.eyes --help."""

import argparse
import json
import math
import sys
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

import kata
from kata._eye_design import (
    SIDES,
    Array,
    Contour,
    Design,
    Glint,
    Indices,
    Opening,
    fit_front,
    lid_motion,
    openings,
    socket_field,
    standalone,
)
from kata._eye_paint import swatch
from kata._orbit import Orbit, orbit

__all__ = [
    "Contour",
    "Design",
    "Glint",
    "Orbit",
    "build",
    "fit_front",
    "gaze",
    "generate",
    "measure",
    "orbit",
    "projection",
    "socket_field",
    "visible_pixels",
    "with_radius",
]

_MOVING = {"iris", "pupil", "highlight"}
# Linear base colors for a build without painted materials.
_COLORS = {
    "pupil": (0.012, 0.009, 0.036),
    "highlight": (1, 1, 1),
    "lid": (0.75, 0.45, 0.42),
    "lashes": (0.052, 0.024, 0.038),
    "line": (0.37, 0.18, 0.18),
}


@dataclass
class _Patch:
    xyz: Array
    triangles: Indices
    uv: Array
    # Corresponding face vertices, -1 denotes a fixed point in head or eye space.
    drivers: Indices
    small: Array | None = None
    smooth: Array | None = None


def _strip(rows: int, cols: int, *, closed: bool = False) -> Indices:
    i = np.arange((rows - 1) * cols).reshape(-1, cols)
    j = np.roll(i, -1, axis=1)
    if not closed:
        i, j = i[:, :-1], j[:, :-1]
    a, b = i.ravel(), j.ravel()
    return np.vstack((np.c_[a, b, b + cols], np.c_[a, b + cols, a + cols]))


def _disk(steps: int, rings: int) -> tuple[Array, Indices]:
    theta = np.arange(steps) * (math.tau / steps)
    rim = np.c_[np.cos(theta), np.sin(theta)]
    points = np.vstack([np.zeros((1, 2)), *[rim * (k / rings) for k in range(1, rings + 1)]])
    i = np.arange(steps) + 1
    fan = np.c_[np.zeros_like(i), i, np.roll(i, -1)]
    return points, np.vstack([fan, _strip(rings, steps, closed=True)[:, ::-1] + 1])


class _Eye:
    """Model in an outward, up, forward frame. Fit the depth plane once at rest."""

    def __init__(self, positions: Array, tris: Indices, opening: Opening, design: Design) -> None:
        self.o, self.d = opening, design
        rim = positions[opening.ring]
        self.center = (rim.min(0) + rim.max(0)) / 2
        self.scale = opening.width * np.array([opening.sign, 1, 1])
        self.xyz = (positions - self.center) / self.scale
        local = (np.abs(self.xyz) < 1).all(axis=1)
        self.skin = self.xyz[tris[local[tris].any(axis=1)]]
        x, y, z = self.xyz[opening.ring].T
        self.plane = np.linalg.lstsq(np.c_[np.ones_like(x), x, y], z, rcond=None)[0]

    def surface(self, xy: Array) -> Array:
        return np.asarray(self.plane[0] + xy @ self.plane[1:])

    def optics(self, role: str, glint: Glint | None = None) -> _Patch:
        d = self.d
        uv, faces = _disk(48, 7) if role == "iris" else _disk(32, 3)
        # UV and highlight placement share a front-view frame across both eyes.
        u, v = uv.T
        unit = uv
        if glint is not None:
            unit = uv * [glint.rx, glint.ry] + [glint.x, glint.y]
        elif role == "pupil":
            unit = np.c_[u * (1 + d.pupil_taper * np.minimum(v, 0)), v]
            unit *= [d.pupil_width / d.iris_width, d.pupil_height / d.iris_height]
        lift = {"iris": 0.0, "pupil": 0.006, "highlight": d.glint_lift}[role]

        def place(coords: Array) -> Array:
            xy = coords * [self.o.sign * d.iris_width / 2, d.iris_height / 2] + [d.iris_out, d.iris_up]
            z = self.surface(xy) - d.iris_depth + d.concavity * (coords**2).sum(1) + lift
            # Keep the center fixed while controlling how much iris is
            # foreshortened in the far eye, independently of the socket.
            z += (d.iris_wrap - 1) * ((xy - [d.iris_out, d.iris_up]) @ self.plane[1:])
            return np.asarray(np.c_[xy, z])

        small = place(unit * 0.55) if role == "pupil" else None
        return _Patch(place(unit), faces, uv * [0.495, -0.495] + 0.5, np.full(len(uv), -1), small)

    def socket(self, *, wall: bool) -> _Patch:
        rim = self.xyz[self.o.ring]
        lip = rim - [0, 0, self.d.lid_depth]
        lip[:, :2] *= 1 - self.d.lid_inset
        n = len(rim)
        if wall:
            vertices = np.vstack((rim, lip))
            tri = _strip(2, n, closed=True)
            drivers = np.tile(self.o.ring, 2)
        else:
            # Flare behind the lip to give the rotating iris room to travel.
            rows = [lip]
            # Ellipsoidal cap in the fitted plane. The anatomical aperture
            # clips a larger globe, independent of the aspect ratio of the lids.
            axes = np.maximum(np.max(np.abs(rim[:, :2]), axis=0) * 1.26, [0.6, 0.45])
            for radius in np.linspace(self.d.sclera_flare, 0.12, 9):
                xy = rim[:, :2] * radius
                rho2 = np.sum((xy / axes) ** 2, axis=1)
                sag = np.sqrt(np.maximum(0, 1 - rho2))
                z = self.surface(xy) - self.d.sclera_depth + self.d.sclera_bulge * sag
                rows.append(np.c_[xy, z])
            center = self.plane[0] - self.d.sclera_depth + self.d.sclera_bulge
            vertices = np.vstack([*rows, [0, 0, center]])
            last = len(vertices) - 1
            i = np.arange(last - n, last)
            tri = np.vstack((_strip(len(rows), n, closed=True), np.c_[i, np.roll(i, -1), np.full(n, last)]))
            drivers = np.full(len(vertices), -1)
            drivers[:n] = self.o.ring
        uv = vertices[:, :2] * [0.65, -0.8] + 0.5
        return _Patch(vertices, tri[:, ::-1], uv, drivers)

    def drape(self, points: Array, clearance: float = 0.008) -> Array:
        """Do not bury the strip in the brow ridge of a steep socket."""
        if not len(self.skin):
            return points
        a, b, c = self.skin.transpose(1, 0, 2)
        ex, ey, ez = (b - a).T
        fx, fy, fz = (c - a).T
        det = ex * fy - ey * fx
        dx = points[:, 0, None] - a[:, 0]
        dy = points[:, 1, None] - a[:, 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            u, v = (dx * fy - dy * fx) / det, (dy * ex - dx * ey) / det
            depth = a[:, 2] + u * ez + v * fz
        top = np.where((u >= 0) & (v >= 0) & (u + v <= 1), depth, -np.inf).max(axis=1)
        points[:, 2] = np.maximum(points[:, 2], top + clearance)
        return points

    def ribbon(self, *, lower: bool = False, fold: bool = False) -> _Patch:
        d = self.d
        ids = self.o.lower if lower else self.o.upper
        # Cubic B-spline samples, with the same linear map on every morph.
        sample = np.linspace(0, len(ids) - 1, 4 * len(ids) - 3)
        distance = np.abs(sample[:, None] - np.arange(len(ids)))
        basis = np.where(distance < 1, 4 - 6 * distance**2 + 3 * distance**3, np.maximum(0, 2 - distance) ** 3)
        basis /= basis.sum(1, keepdims=True)
        basis[[0, -1]] = np.eye(len(ids))[[0, -1]]
        arc = basis @ self.xyz[ids]
        if fold:
            # End the crease before it would cross the wing.
            keep = slice(1, max(4, round(len(arc) * 0.72)))
            arc, basis = arc[keep], basis[keep]
        span = np.linalg.norm(np.diff(arc[:, :2], axis=0), axis=1)
        t = np.r_[0.0, np.cumsum(span)] / span.sum()
        if lower:
            # Leave the tear duct bare instead of trailing a subpixel line.
            first = min(int(np.searchsorted(t, 0.145)), len(t) - 2)
            arc, basis, t = arc[first:], basis[first:], t[first:]
        tangent = np.gradient(arc[:, :2], axis=0)
        cross = tangent[:, ::-1] * [-1, 1] * (-1 if lower else 1)
        cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-9)
        taper = np.maximum(0.01, np.sin(np.pi * t)) ** 0.56
        # The outer canthus continues onto the lower rim. Soften the
        # nasal end and keep the lower accent close to the waterline.
        corner = np.exp(-(((1 - t) / 0.116) ** 2))
        width = d.lower_liner if lower else d.liner
        start = -(0.38 if lower else 0.62) * width * taper
        if fold:
            width = d.fold_width
            start = d.liner * (0.13 + 0.56 * t) + d.fold_gap * taper
        end = start + width * taper * (0.59 + t)
        if lower:
            width_scale = 0.37 + 0.76 * np.exp(-(((t - 0.44) / 0.146) ** 2))
            start *= width_scale
            end = end * width_scale + d.wing * 0.74 * corner
        elif not fold:
            end += d.wing * 0.74 * corner
        rows = []
        clearance = 0.002 if lower else 0.011
        for f, lift in ((0, 1.0), (0.55, 1.8), (1, 1.0)):
            delta = cross * (start + f * (end - start))[:, None]
            if fold:
                delta[:, 0] *= 0.36
            xy = arc[:, :2] + delta
            z = arc[:, 2] + delta @ self.plane[1:] + clearance * lift
            rows.append(np.c_[xy, z])
        xyz = self.drape(np.vstack(rows), clearance)
        if fold:
            # Hold one smooth depth profile across the thread. A pointwise
            # projection alone traces every facet of the brow in profile.
            depth = xyz[:, 2].reshape(3, -1)
            peak = depth.max(axis=0)
            polynomial = np.polynomial.Polynomial.fit(t, peak, deg=min(3, len(t) - 1))(t)
            depth[:] = polynomial + np.max(peak - polynomial)
        uv = np.c_[np.tile(t, 3), np.repeat([0.99, 0.5, 0.01], len(t))]
        tris = _strip(3, len(t))
        return _Patch(xyz, tris[:, ::-1] if lower else tris, uv, ids, smooth=np.tile(basis, (3, 1)))

    def wing(self, ribbon: _Patch, *, lower: bool = False) -> _Patch:
        """Anchor each pair of roots to the curved liner, including during closure."""
        edge = ribbon.xyz.reshape(3, -1, 3)[1]
        t = ribbon.uv[: len(edge), 0]
        size = self.d.lower_wing if lower else self.d.wing
        ids = ribbon.drivers
        basis = ribbon.smooth
        if basis is None:
            msg = "Wing needs a smooth upper edge"
            raise ValueError(msg)
        points: list[Array] = []
        weights, faces = [], []
        blades = (
            (0.958, 0.042, 1.23, 0.12),
            (0.888, 0.045, 1.32, 0.52),
            (0.753, 0.032, 0.91, 0.94),
        )
        if lower:
            blades = ((0.75, 0.039, 1.0, -0.35), (0.665, 0.031, 0.68, -0.4), (0.59, 0.023, 0.49, -0.51))
        for at, span, length, height in blades:
            i, j = np.searchsorted(t, [at - span, at + span])
            j = min(j, len(edge) - 1)
            i = min(i, j - 1)
            root = (edge[i] + edge[j]) / 2
            count = len(points)
            for k in range(5):
                f = k / 4
                # Taper towards the tip and curl up away from the roots.
                xy = size * f * np.array([length, height * (0.54 + 0.46 * f)])
                for index in (i, j):
                    taper = (1 - f) ** 1.65
                    delta = np.r_[xy, xy @ self.plane[1:] + 0.012 * f]
                    points.append(root + (edge[index] - root) * taper + delta)
                    weights.append(basis[index] * taper + (basis[i] + basis[j]) * (1 - taper) / 2)
                if k:
                    a = count + 2 * k
                    faces.extend([[a - 2, a - 1, a], [a, a - 1, a + 1]])
            points.pop()
            weights.pop()
            faces.pop()
        uv = np.tile([[0.82, 0.36], [0.88, 0.61]] * 4 + [[0.97, 0.5]], (3, 1))
        triangles = np.array(faces)
        if lower:
            uv[:, 1] *= 0.5
            triangles = triangles[:, ::-1]
        return _Patch(self.drape(np.array(points)), triangles, uv, ids, smooth=np.array(weights))

    def shadow(self) -> _Patch:
        """Bridge the two lid chains at matching arc fractions, following closure."""
        upper, lower = self.o.upper, self.o.lower
        ids = np.r_[upper, lower]
        u = np.linspace(0.01, 0.99, 49)

        def basis(chain: Indices) -> Array:
            length = np.linalg.norm(np.diff(self.xyz[chain, :2], axis=0), axis=1)
            t = np.r_[0.0, np.cumsum(length)] / length.sum()
            return np.column_stack([np.interp(u, t, row) for row in np.eye(len(chain))])

        top, bottom = basis(upper), basis(lower)
        weights = np.vstack([np.c_[top * (1 - f), bottom * f] for f in (0.0, self.d.lid_shadow)])
        points = weights @ self.xyz[ids]
        points[:, 2] -= self.d.lid_depth * 0.8
        uv = np.c_[np.tile(u, 2), np.repeat([0.01, 0.99], len(u))]
        return _Patch(points, _strip(2, len(u))[:, ::-1], uv, ids, smooth=weights)

    def ink(self) -> dict[str, list[_Patch]]:
        lashes = [self.ribbon()]
        if self.d.lower_liner:
            lower = self.ribbon(lower=True)
            # Weld the outer cut in space. Both ends already share the
            # same skin vertex, so this stays shut under every morph.
            upper = lashes[0].xyz.reshape(3, -1, 3)
            bottom = lower.xyz.reshape(3, -1, 3)
            joint = (upper[:, -1] + bottom[:, -1]) / 2
            joint[:, 2] = np.maximum(upper[:, -1, 2], bottom[:, -1, 2])
            upper[:, -1] = bottom[:, -1] = joint
            lashes.append(lower)
            if self.d.lower_wing:
                lashes.append(self.wing(lower, lower=True))
        if self.d.wing:
            lashes.append(self.wing(lashes[0]))
        result = {"lashes": lashes}
        if self.d.fold_width:
            result["line"] = [self.ribbon(fold=True)]
        return result

    def patches(self, roles: set[str]) -> dict[str, list[_Patch]]:
        result = {}
        if "sclera" in roles:
            result["sclera"] = [self.socket(wall=False)]
            result["lid"] = [self.socket(wall=True)]
            if self.d.lid_shadow:
                result["lid_shadow"] = [self.shadow()]
        if "iris" in roles:
            result["iris"] = [self.optics("iris")]
            result["pupil"] = [self.optics("pupil")]
            if self.d.glints:
                result["highlight"] = [self.optics("highlight", g) for g in self.d.glints]
        if "lashes" in roles:
            result.update(self.ink())
        for role, patches in result.items():
            for patch in patches:
                patch.xyz = self.center + patch.xyz * self.scale
                if patch.small is not None:
                    patch.small = self.center + patch.small * self.scale
                if self.o.sign < 0 and role not in _MOVING:
                    patch.triangles = patch.triangles[:, ::-1]
        return result


def _joint(c: kata.Character, name: str) -> int:
    sk = c.skeleton
    target = c.mapping.get("bones", {}).get(name, name)
    if sk is None or target not in sk.names:
        msg = f"Expected a mapped {name} joint"
        raise ValueError(msg)
    return sk.names.index(target)


def _follow(
    face: kata.Part,
    patches: list[_Patch],
    joints: NDArray[np.uint16],
    weights: NDArray[np.float32],
) -> dict[str, kata.Morph]:
    """Transfer both skin and expression deltas through the same curve basis."""
    offsets: dict[str, Array] = {}
    skin, mass = face.joints, face.weights
    start = 0
    for patch in patches:
        ids = patch.drivers
        rows = np.arange(start, start + len(patch.xyz))
        start += len(patch.xyz)
        if patch.smooth is None:
            rows, ids = rows[ids >= 0], ids[ids >= 0]
        if not len(ids):
            continue
        if skin is not None and mass is not None:
            if patch.smooth is None:
                joints[rows], weights[rows] = skin[ids], mass[ids]
            else:
                active, inverse = np.unique(skin[ids], return_inverse=True)
                dense = np.zeros((len(ids), len(active)))
                np.add.at(dense, (np.arange(len(ids))[:, None], inverse.reshape(skin[ids].shape)), mass[ids])
                packed, weights[rows] = kata.pack_weights(patch.smooth @ dense)
                joints[rows] = active[packed]
        for name, morph in face.morphs.items():
            delta = morph.positions[ids]
            if delta.any():
                if name not in offsets:
                    offsets[name] = np.zeros((len(joints), 3))
                offsets[name][rows] = delta if patch.smooth is None else patch.smooth @ delta
    return {name: kata.Morph(delta) for name, delta in offsets.items()}


def _part(c: kata.Character, role: str, pair: list[list[_Patch]], material: str, widths: dict[str, float]) -> kata.Part:
    patches = [patch for group in pair for patch in group]
    xyz = np.vstack([patch.xyz for patch in patches])
    joints = np.zeros((len(xyz), 4), dtype=np.uint16)
    weights = np.zeros_like(joints, dtype=np.float32)
    weights[:, 0] = 1
    start = count = 0
    faces = []
    regions = {}
    landmarks = {}
    for side, group in zip(SIDES, pair, strict=True):
        joint = _joint(c, f"eye.{side}" if role in _MOVING else "head")
        first = count
        if role in _MOVING:
            landmarks[f"eye.{side}.{role}.center"] = (first, (1.0, 0.0, 0.0))
        for patch in group:
            faces.append(start + patch.triangles)
            joints[start : start + len(patch.xyz), 0] = joint
            start += len(patch.xyz)
            count += len(patch.triangles)
        regions[f"eye.{side}.{role}"] = np.arange(first, count)
    triangles = np.vstack(faces)
    morphs = _follow(c.part("head.face"), patches, joints, weights)
    if role in _MOVING:
        # Give a rotated rim clearance under the descending lid.
        for side in SIDES:
            offsets = np.zeros_like(xyz)
            side_vertices = joints[:, 0] == _joint(c, f"eye.{side}")
            offsets[side_vertices, 2] = -0.065 * widths[side]
            morphs[f"retract.{side}"] = kata.Morph(offsets)
    if role == "pupil":
        small = np.vstack([patch.small for patch in patches if patch.small is not None])
        morphs["eye.pupil_small"] = kata.Morph(small - xyz)
    return kata.Part(
        xyz,
        triangles,
        normals=kata.vertex_normals(xyz, triangles),
        uvs=np.vstack([patch.uv for patch in patches]),
        joints=joints,
        weights=weights,
        regions=regions,
        landmarks=landmarks,
        morphs=morphs,
        material=material,
    )


def _material(c: kata.Character, role: str, source: str | None, reveal: float) -> kata.Character:
    """Clone per role so shared skin, hair and eye atlases retain their other uses."""
    if source is not None:
        if source not in c.materials:
            msg = f"Missing {role} material {source}. Add it with with_material before building eyes"
            raise ValueError(msg)
        mat = c.materials[source]
    elif role in {"iris", "sclera", "lid_shadow"}:
        image = "eyes." + role
        c = c.with_image(image, swatch(role), "image/png")
        mat = {"pbrMetallicRoughness": {"baseColorTexture": {"image": image}}}
    else:
        mat = {"pbrMetallicRoughness": {"baseColorFactor": [*_COLORS[role], 1.0]}}
    mat["doubleSided"] = True
    if role == "lid_shadow":
        mat["alphaMode"] = "BLEND"
    layer = role if role in {"sclera", "iris", "highlight", "lid_shadow"} else "lashes"
    toon = mat.setdefault("toon", {})
    toon["class"] = "eye"
    channels = toon.setdefault("channels", {})
    channels["eye.layer"] = {"value": layer}
    channels["eye.see_through_hair"] = {"value": reveal}
    return c.with_material("eyes." + role, mat)


def _reveal(c: kata.Character, d: Design) -> kata.Character:
    if not (d.brow_reveal or d.lash_reveal):
        return c
    for path in c.parts("hair") + c.parts("brow"):
        part = c.part(path)
        if part.material is None:
            continue
        name = "eyes." + path
        if path.startswith("brow"):
            if not d.brow_reveal:
                continue
            c = _material(c, path, part.material, d.brow_reveal)
        else:
            mat = c.materials[part.material]
            mat.setdefault("toon", {}).setdefault("channels", {})["hair_occluder"] = {"value": True}
            c = c.with_material(name, mat)
        c = c.with_part(path, part.replace(material=name))
    return c


def _expressions(c: kata.Character, layers: dict[str, set[str]], *, optics: bool) -> kata.Character:
    mapping = c.mapping
    expressions = mapping.setdefault("expressions", {})
    for controls in expressions.values():
        additions = [
            {**bind, "part": path}
            for bind in controls
            if bind["part"] == "head.face"
            for path, names in layers.items()
            if bind["morph"] in names
        ]
        controls.extend(additions)
    for key, binds in expressions.items():
        if optics and key.startswith(("eye.blink", "eye.wink", "eye.smile", "eye.half")):
            sides = [key[-1]] if key[-1] in SIDES else SIDES
            binds.extend(
                {"part": path, "morph": f"retract.{side}", "weight": 0.5 if key == "eye.half" else 1.0}
                for path in c.parts("eye")
                if path.removeprefix("eye.") in _MOVING
                for side in sides
            )
    if (layers or optics) and "eye.half" not in expressions and "eye.blink" in expressions:
        expressions["eye.half"] = [
            {**bind, "weight": 0.5 * bind.get("weight", 1.0)} for bind in expressions["eye.blink"]
        ]
    if "eye.half" in expressions and "eye.blink_arc" in expressions:
        half = expressions["eye.half"]
        half.extend(bind for bind in expressions["eye.blink_arc"] if bind not in half)
    if optics:
        expressions.setdefault("eye.pupil_small", []).append(
            {"part": "eye.pupil", "morph": "eye.pupil_small", "weight": 1.0}
        )
    return c.with_mapping(mapping)


_DEFAULT = Design()
_GROUPS = {"shape": set(), "optics": _MOVING, "socket": {"sclera", "lid", "lid_shadow"}, "ink": {"lashes", "line"}}


def generate(upper: ArrayLike, lower: ArrayLike, design: Design = _DEFAULT, *, side: str = "L") -> dict[str, kata.Part]:
    """Make a single unskinned eye from two 3D rim curves in meters, facing +Z.

    Give both corners on both chains, inner to outer. Use the returned meshes
    and UVs directly, or supply your own rig and materials. No face is required.
    """
    xyz, rim = standalone(upper, lower, side, design)
    eye = _Eye(xyz, np.empty((0, 3), dtype=np.intp), rim, design)
    groups = eye.patches({role for group in _GROUPS.values() for role in group})
    result = {}
    for role, patches in groups.items():
        points = np.vstack([patch.xyz for patch in patches])
        starts = np.cumsum([0, *[len(patch.xyz) for patch in patches[:-1]]])
        faces = np.vstack([patch.triangles + i for patch, i in zip(patches, starts, strict=True)])
        result[role] = kata.Part(
            points,
            faces,
            normals=kata.vertex_normals(points, faces),
            uvs=np.vstack([patch.uv for patch in patches]),
            regions={f"eye.{side}.{role}": np.arange(len(faces))},
        )
    return result


def _remove_layers(character: kata.Character, roles: set[str]) -> kata.Character:
    def selected(path: str) -> bool:
        parts = path.split(".")[1:]
        if parts and parts[0] in (*SIDES, "pair"):
            parts = parts[1:]
        return bool(parts and parts[0] in roles)

    replaced = {path for path in character.parts("eye") if selected(path)}
    relations = character.relations
    if "rigid_attachments" in relations:
        relations["rigid_attachments"] = [
            item for item in relations["rigid_attachments"] if item["part"] not in replaced
        ]
        character = character.with_relations(relations)
    for path in sorted(replaced):
        character = character.without_part(path)
    return character


def build(
    character: kata.Character,
    design: Design = _DEFAULT,
    *,
    materials: Mapping[str, str] | None = None,
    groups: Collection[str] = tuple(_GROUPS),
) -> kata.Character:
    """Replace standard eye parts on a mapped rest head. Keep the source for absolute edits.

    Material overrides map layer names to existing material IDs. Iris, pupil and
    each glint take their own centered disk UV. No artwork is read from old eyes.
    """
    if not groups or set(groups) - _GROUPS.keys():
        msg = f"Choose eye groups from {list(_GROUPS)}"
        raise ValueError(msg)
    roles = {role for group in groups for role in _GROUPS[group]}
    materials = materials or {}
    if unknown := set(materials) - roles:
        msg = f"Unknown eye layers: {sorted(unknown)}"
        raise ValueError(msg)
    if "shape" in groups and (design.contour or design.socket_depth or design.outer_depth):
        character, _ = kata.deform(character, field=socket_field(character, design))
    if "shape" in groups and (design.blink_arc or design.lower_lift):
        character = lid_motion(character, design)
    if not roles:
        return character
    face = character.part("head.face")
    rims = openings(face)
    positions = face.positions.astype(np.float64)
    pair = [_Eye(positions, face.indices.astype(np.intp), o, design).patches(roles) for o in rims]
    character = _remove_layers(character, roles)
    layers = {}
    for role in pair[0]:
        character = _material(character, role, materials.get(role), design.lash_reveal if role == "lashes" else 0)
        part = _part(character, role, [group[role] for group in pair], "eyes." + role, {o.side: o.width for o in rims})
        path = "eye." + role
        source = {
            "op": "eyes.build",
            "params": {"design": asdict(design), "groups": sorted(groups), "materials": dict(materials)},
        }
        character = character.with_part(path, part.replace(recipe=source))
        if role not in _MOVING:
            layers[path] = set(part.morphs)
    result = _expressions(character, layers, optics="optics" in groups)
    return _reveal(result, design) if "ink" in groups else result


def _iris(character: kata.Character, side: str) -> tuple[Array, Array]:
    """Read a generated or imported disk, with a box fallback for missing center marks."""
    key = f"eye.{side}.iris"
    for path in character.parts("eye"):
        part = character.part(path)
        region = part.regions.get(key)
        if region is None and path != key:
            continue
        faces = part.indices
        xyz = part.positions.astype(float)
        points = xyz[np.unique(faces if region is None else faces[region])]
        if anchor := part.landmarks.get(key + ".center"):
            index, weights = anchor
            center = np.asarray(weights) @ xyz[faces[index]]
        else:
            center = (points.min(0) + points.max(0)) / 2
        return center, points
    msg = f"Expected {key} as a part or triangle region"
    raise ValueError(msg)


def measure(character: kata.Character) -> dict[str, dict[str, float]]:
    """Read the rest model. Lengths are in horizontal opening widths unless suffixed _m."""
    face = character.part("head.face")
    xyz = face.positions.astype(float)
    world = kata.world_matrices(character)
    result = {}
    for o in openings(face):
        rim = xyz[o.ring]
        center, iris = _iris(character, o.side)
        pivot = world[_joint(character, f"eye.{o.side}"), :3, 3]
        surface = np.linalg.lstsq(np.c_[rim[:, :2], np.ones(len(rim))], rim[:, 2], rcond=None)[0]
        recede = np.r_[center[:2], 1] @ surface - center[2]
        local = (center - (rim.max(0) + rim.min(0)) / 2) / o.width
        result[o.side] = {
            "width_m": o.width,
            "height": float(np.ptp(rim[:, 1]) / o.width),
            "corner_recess": float((rim[0, 2] - xyz[o.upper[-1], 2]) / o.width),
            "iris_width": float(np.ptp(iris[:, 0]) / o.width),
            "iris_height": float(np.ptp(iris[:, 1]) / o.width),
            "iris_out": float(local[0] * o.sign),
            "iris_up": float(local[1]),
            "iris_depth": float(recede / o.width),
            "radius": float(np.linalg.norm(center - pivot) / o.width),
        }
    return result


def with_radius(character: kata.Character, radius: float) -> kata.Character:
    """Place the eye pivots behind each iris along its fitted opening normal.

    Radius is in horizontal opening widths. Keep the rest skin and all other
    joint world transforms fixed. Any additional eye-weighted meshes will
    also turn around the new pivots.
    """
    sk = character.skeleton
    if sk is None or not math.isfinite(radius) or radius <= 0:
        msg = "Adjusting eye pivots needs a skeleton and positive finite radius"
        raise ValueError(msg)
    world = kata.world_matrices(character).astype(float)
    moved = world.copy()
    face = character.part("head.face")
    for o in openings(face):
        center, _ = _iris(character, o.side)
        ring = face.positions[o.ring].astype(float)
        slope = np.linalg.lstsq(np.c_[ring[:, :2], np.ones(len(ring))], ring[:, 2], rcond=None)[0]
        normal = np.r_[-slope[:2], 1]
        joint = _joint(character, f"eye.{o.side}")
        moved[joint, :3, 3] = center - normal / np.linalg.norm(normal) * radius * o.width
    translations = sk.translations.copy()
    binds = sk.inverse_binds.copy()
    for index, parent in enumerate(sk.parents):
        delta = moved[index, :3, 3] - world[index, :3, 3]
        if np.any(delta):
            binds[index] = np.linalg.solve(moved[index], world[index] @ binds[index])
        if parent >= 0:
            delta -= moved[parent, :3, 3] - world[parent, :3, 3]
            delta = np.linalg.solve(world[parent, :3, :3], delta)
        translations[index] += delta
    return character.with_skeleton(sk.replace(translations=translations, inverse_binds=binds))


def gaze(
    character: kata.Character, yaw: float = 0, pitch: float = 0, *, blink: float = 0, follow: float = 0.6
) -> dict[str, Any]:
    """Make an editable Kata pose. Degrees toward +X and +Y, with vertical lid tracking.

    Drive the head's own blink and wide shapes. Scale tracking by the predicted
    iris travel relative to the measured opening and fade it out at full blink.
    """
    world = kata.world_matrices(character)
    bones = {}
    travel = []
    face = character.part("head.face")
    for o in openings(face):
        name = f"eye.{o.side}"
        matrix = world[_joint(character, name)]
        if yaw or pitch:
            axis = np.linalg.solve(matrix[:3, :3], [-pitch, yaw, 0])
            bones[name] = {"axis": (axis / np.linalg.norm(axis)).tolist(), "degrees": math.hypot(yaw, pitch)}
        center, _ = _iris(character, o.side)
        height = np.ptp(face.positions[o.ring, 1])
        if height:
            travel.append((center[2] - matrix[2, 3]) * math.sin(math.radians(pitch)) / height)
    shift = float(np.mean(travel)) * follow if travel else 0.0
    expressions = {}
    if blink or shift < 0:
        expressions["eye.blink"] = blink + (1 - blink) * min(1, max(0, -shift))
    if shift > 0 and "eye.wide" in character.mapping.get("expressions", {}):
        expressions["eye.wide"] = (1 - blink) * min(1, shift * 2)
    controls = character.mapping.get("expressions", {})
    if "eye.lower_lift" in controls and pitch > 0 and blink < 1:
        expressions["eye.lower_lift"] = (1 - blink) * min(1, pitch / 10) * follow
    if "eye.blink_arc" in controls and 0 < blink < 1:
        expressions["eye.blink_arc"] = 4 * blink * (1 - blink)
    return {"name": "gaze", "bones": bones, "expressions": expressions}


def _masks(character: kata.Character, render: kata.Render) -> dict[str, NDArray[np.bool_]]:
    ids = render.channels["id"]
    result: dict[str, NDArray[np.bool_]] = {}
    for index, path in enumerate(render.parts):
        if path.startswith(("eye.", "brow")):
            selected = ids[:, :, 0] == index
            hits = ids[:, :, 1][selected]
            regions = character.part(path).regions
            for region, triangles in regions.items():
                if region not in result:
                    result[region] = np.zeros_like(selected)
                mask = result[region]
                mask[selected] = np.isin(hits, triangles)
            # A side-specific mesh can have its own subregions, e.g. an
            # artist's iris with a separate triangle selection for the limbus.
            if not regions or (path.startswith(("eye.L.", "eye.R.")) and path not in regions):
                result[path] = selected
    return result


def visible_pixels(character: kata.Character, render: kata.Render) -> dict[str, int]:
    """Count frontmost ID pixels per eye region, excluding translucent overlay passes."""
    return {name: int(mask.sum()) for name, mask in _masks(character, render).items()}


def projection(character: kata.Character, render: kata.Render) -> dict[str, dict[str, int | None]]:
    """Measure visible opening and central sclera bands in the ID pass.

    Includes glints and pupil in the visible iris. A hidden iris yields unknown
    bands. Hair, eyelids and other occluders stop the contiguous white count.
    """
    masks = _masks(character, render)
    empty = np.zeros(render.channels["id"].shape[:2], dtype=bool)
    result = {}
    for side in SIDES:
        prefix = f"eye.{side}."
        iris = np.logical_or.reduce([masks.get(prefix + key, empty) for key in _MOVING])
        white = masks.get(prefix + "sclera", empty)
        y, x = np.nonzero(iris)
        opened = np.nonzero((iris | white).any(axis=0))[0]
        upper = lower = None
        if x.size:
            col = int(np.median(x))
            line = y[x == col]
            if line.size:
                upper = int(np.cumprod(white[: line.min(), col][::-1]).sum())
                lower = int(np.cumprod(white[line.max() + 1 :, col]).sum())
        result[side] = {
            "iris_px": int(x.size),
            "sclera_px": int(white.sum()),
            "width_px": int(np.ptp(opened)) + 1 if opened.size else 0,
            "upper_white_px": upper,
            "lower_white_px": lower,
        }
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--design", type=Path, help="JSON overrides for " + json.dumps(asdict(Design())))
    parser.add_argument("--annotate", action="store_true", help="Find landmarks and mappings on a normalized base")
    parser.add_argument("--groups", nargs="+", choices=list(_GROUPS), default=list(_GROUPS))
    parser.add_argument("--radius", type=float, help="Place eye pivots this many opening widths behind the iris")
    parser.add_argument("--materials", type=Path, help="JSON layer to source material ID map")
    args = parser.parse_args()
    source = kata.load(args.source)[0]
    if args.annotate:
        source = kata.annotate(source, rest=False)
    d = Design.from_dict(json.loads(args.design.read_text())) if args.design else Design()
    materials = json.loads(args.materials.read_text()) if args.materials else None
    built = build(source, d, groups=args.groups, materials=materials)
    if args.radius is not None:
        built = with_radius(built, args.radius)
    built.save(args.out)
    sys.stdout.write(
        json.dumps(
            {
                "design": asdict(d),
                "warnings": d.warnings(),
                "measures": measure(built) if "optics" in args.groups else None,
                "triangles": {p: len(built.part(p).indices) for p in built.parts("eye")},
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    _main()
