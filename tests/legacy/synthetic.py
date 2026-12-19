"""Small generated characters for testing algorithms without a bundled base."""

import math
from typing import Any

import numpy as np

from kata import legacy as kata

Anchor = tuple[int, tuple[float, float, float]]
Joints = dict[str, tuple[str | None, list[float]]]
SIDES = (("L", 1.0), ("R", -1.0))
RING = 12
AIMS = {aim["joint"]: aim for aim in kata.data("standard")["rest"]["aims"]}
ARM = math.radians(AIMS["upper_arm.L"]["down"])
SPREAD = math.radians(AIMS["thigh.L"]["out"])


def turned(points: np.ndarray, *, turn: bool) -> np.ndarray:
    return points * np.array([-1.0, 1.0, -1.0]) if turn else points


def skeleton(joints: Joints, *, turn: bool = False) -> kata.Skeleton:
    names = list(joints)
    parents = [names.index(parent) if parent else -1 for parent, _ in joints.values()]
    world = turned(np.array([position for _, position in joints.values()]), turn=turn)
    local = world - np.where(np.array(parents)[:, None] >= 0, world[parents], 0.0)
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return kata.Skeleton(names, parents, local, [[0.0, 0.0, 0.0, 1.0]] * count, [[1.0, 1.0, 1.0]] * count, binds)


def anchor(faces: np.ndarray, vertex: int) -> Anchor:
    face = int(np.flatnonzero((faces == vertex).any(1))[0])
    weights = tuple(1.0 if corner == vertex else 0.0 for corner in faces[face])
    return face, weights  # type: ignore[return-value]


def rigid(
    positions: np.ndarray | list[list[float]],
    faces: np.ndarray | list[list[int]],
    joint: int,
    *,
    turn: bool = False,
    landmarks: dict[str, Anchor] | None = None,
) -> kata.Part:
    count = len(positions)
    return kata.Part(
        turned(np.array(positions, dtype=np.float64), turn=turn),
        faces,
        joints=[[joint, 0, 0, 0]] * count,
        weights=[[1.0, 0.0, 0.0, 0.0]] * count,
        landmarks=landmarks,
    )


# A face: a grid whose eyes and mouth are slits (vertex rows split in two), opened into lids and lips.
STEP = 0.004
XS = np.round(np.arange(-0.08, 0.0801, STEP), 4)
YS = np.round(np.arange(1.30, 1.4801, STEP), 4)
EYE_ROW, MOUTH_ROW, NOSE_ROW = 30, 12, 21
EYE_COLUMNS = (24, 33)
MOUTH_COLUMNS = (15, 25)
OPEN = {"eye": (0.003, 0.002), "mouth": (0.0012, 0.0012)}


def depth(x: np.ndarray) -> np.ndarray:
    """Flat across the eyes and mouth, turning back at the sides where the jaw is."""
    t = np.clip((np.abs(x) - 0.06) / 0.02, 0.0, 1.0)
    return 0.06 - 0.06 * t * t * (3 - 2 * t)


def triangle(path: str) -> kata.Character:
    """One triangle with marks and a morph, small enough to check edits by hand."""
    part = kata.Part(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1.125, 0]]),
        [[0, 1, 2]],
        landmarks={"a": (0, (1, 0, 0)), "b": (0, (0, 1, 0)), "c": (0, (0, 0, 1))},
        morphs={"blink": kata.Morph([[0, -0.01, 0]] * 3)},
    )
    return kata.Character().with_part(path, part)


def grid_faces(rows: int, columns: int) -> np.ndarray:
    corners = [r * columns + c for r in range(rows - 1) for c in range(columns - 1)]
    return np.array([tri for a in corners for tri in ([a, a + 1, a + columns + 1], [a, a + columns + 1, a + columns])])


def merged(pieces: dict[str, tuple[np.ndarray, np.ndarray, int]]) -> kata.Part:
    """One part from named pieces of (points, faces, joint); each piece becomes a region."""
    starts = np.cumsum([0] + [len(points) for points, _, _ in pieces.values()])
    firsts = np.cumsum([0] + [len(faces) for _, faces, _ in pieces.values()])
    faces = np.concatenate([faces + start for (_, faces, _), start in zip(pieces.values(), starts, strict=False)])
    joints = [[joint, 0, 0, 0] for points, _, joint in pieces.values() for _ in points]
    regions = {name: np.arange(a, b) for name, a, b in zip(pieces, firsts, firsts[1:], strict=False)}
    positions = np.concatenate([points for points, _, _ in pieces.values()])
    return kata.Part(positions, faces, joints=joints, weights=[[1.0, 0.0, 0.0, 0.0]] * len(joints), regions=regions)


def cap(center: list[float], radius: float, wide: float, tall: float) -> tuple[np.ndarray, np.ndarray]:
    """A patch of a sphere about an eye joint, so turning the eye keeps it on the same sphere."""
    grid = np.array([[u, v] for v in np.linspace(-tall, tall, 3) for u in np.linspace(-wide, wide, 5)])
    front = np.sqrt(radius**2 - (grid**2).sum(1))
    return np.column_stack([grid, front]) + center, grid_faces(3, 5)


def eyes_and_brows(joints: Joints) -> tuple[dict[str, kata.Part], list[dict[str, object]]]:
    """Eye layers turning with their eye joints as rigid attachments, and brows on the head; adds the eye joints."""
    layers = {"sclera": (0.026, 0.02, 0.006), "iris": (0.0265, 0.005, 0.005), "highlight": (0.027, 0.002, 0.002)}
    eyes: dict[str, dict[str, tuple[np.ndarray, np.ndarray, int]]] = {layer: {} for layer in layers}
    brows: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for side, sign in SIDES:
        x = sign * XS[(EYE_COLUMNS[0] + EYE_COLUMNS[1]) // 2]
        y, z = YS[EYE_ROW], float(depth(np.array([x]))[0])
        joints[f"eye.{side}"] = ("head", [x, y, z - 0.03])
        for layer, (radius, wide, tall) in layers.items():
            eyes[layer][f"eye.{side}.{layer}"] = (*cap(joints[f"eye.{side}"][1], radius, wide, tall), len(joints) - 1)
        brow = np.array([[x + u, YS[EYE_ROW + 4] + v, z + 0.0015] for v in (0.0, 0.003) for u in (-0.016, 0.0, 0.016)])
        brows[f"brow.{side}"] = (brow, grid_faces(2, 3), 0)
    rigid: list[dict[str, object]] = [
        {"part": f"eye.{layer}", "region": f"eye.{side}.{layer}", "joint": f"eye.{side}", "tolerance": 1e-5}
        for layer in layers
        for side, _ in SIDES
    ]
    return {f"eye.{layer}": merged(pieces) for layer, pieces in eyes.items()} | {"brow": merged(brows)}, rigid


def face() -> kata.Character:
    columns = len(XS)
    grid = np.array([[x, y, 0.0] for y in YS for x in XS])
    grid[:, 2] = depth(grid[:, 0])
    faces = grid_faces(len(YS), columns)
    positions = list(grid)
    bands = (faces // columns).min(1)
    chains: dict[str, tuple[list[int], list[int]]] = {}
    slits = {
        "eye.L": (EYE_ROW, *EYE_COLUMNS, False),
        "eye.R": (EYE_ROW, columns - 1 - EYE_COLUMNS[1], columns - 1 - EYE_COLUMNS[0], True),
        "mouth": (MOUTH_ROW, *MOUTH_COLUMNS, False),
    }
    for name, (row, first, last, inward) in slits.items():
        rise, drop = OPEN[name.split(".")[0]]
        upper, lower = [row * columns + first], [row * columns + first]
        above = bands == row
        for c in range(first + 1, last):
            original, bump = row * columns + c, math.sin(math.pi * (c - first) / (last - first))
            copy = len(positions)
            positions.append(grid[original] + [0.0, rise * bump, 0.0])
            positions[original] = grid[original] - [0.0, drop * bump, 0.0]
            faces[above[:, None] & (faces == original)] = copy
            upper.append(copy)
            lower.append(original)
        upper.append(row * columns + last)
        lower.append(row * columns + last)
        chains[name] = (upper[::-1], lower[::-1]) if inward else (upper, lower)
    nose = NOSE_ROW * columns + columns // 2
    positions[nose] = positions[nose] + [0.0, 0.0, 0.006]
    points = np.array(positions)
    landmarks = {"nose.tip": anchor(faces, nose)}
    corners = {"eye.L": ("inner", "outer"), "eye.R": ("inner", "outer"), "mouth": ("R", "L")}
    for name, (upper, lower) in chains.items():
        for edge, chain in (("upper", upper), ("lower", lower)):
            landmarks |= {f"{name}.{edge}.{i:02d}": anchor(faces, v) for i, v in enumerate(chain)}
        landmarks |= {
            f"{name}.{corner}": anchor(faces, upper[end]) for corner, end in zip(corners[name], (0, -1), strict=True)
        }

    def shut(sides: list[str], *, rise: float = 0.0) -> kata.Morph:
        delta = np.zeros_like(points)
        for side in sides:
            upper, lower = chains[side]
            meet = points[lower] + rise * (points[upper] - points[lower])
            delta[upper] = meet - points[upper]
            delta[lower] = meet - points[lower]
        return kata.Morph(delta)

    mouth = np.zeros_like(points)
    mouth[chains["mouth"][1]] = [0.0, -0.004, 0.0]
    morphs = {
        "eye.blink": shut(["eye.L", "eye.R"]),
        "eye.blink.L": shut(["eye.L"]),
        "eye.blink.R": shut(["eye.R"]),
        "eye.smile": shut(["eye.L", "eye.R"], rise=0.7),
        "eye.half": kata.Morph(shut(["eye.L", "eye.R"]).positions * 0.5),
        "mouth.aa": kata.Morph(mouth),
    }
    joints: Joints = {"head": (None, [0.0, 1.36, -0.03])}
    parts, rigid = eyes_and_brows(joints)
    count = len(points)
    skin = kata.Part(
        points,
        faces,
        joints=[[0, 0, 0, 0]] * count,
        weights=[[1.0, 0.0, 0.0, 0.0]] * count,
        morphs=morphs,
        landmarks=landmarks,
    )
    character = kata.Character().with_skeleton(skeleton(joints)).with_part("head.face", skin)
    for path, part in parts.items():
        character = character.with_part(path, part)
    expressions = {name: [{"part": "head.face", "morph": name, "weight": 1.0}] for name in morphs}
    character = character.with_relations({**character.relations, "rigid_attachments": rigid})
    return character.with_mapping({"bones": {name: name for name in joints}, "expressions": expressions})


# A figure: one skinned body.skin of tubes along the limbs, torso and head, with the regions the bundled controls use.
def figure_joints() -> Joints:
    joints: Joints = {
        "pelvis": (None, [0.0, 0.85, 0.0]),
        "spine": ("pelvis", [0.0, 0.95, 0.0]),
        "chest": ("spine", [0.0, 1.1, 0.0]),
        "neck": ("chest", [0.0, 1.3, 0.0]),
        "head": ("neck", [0.0, 1.36, 0.0]),
    }
    for side, sign in SIDES:
        upper = [sign * 0.17, 1.25, 0.0]
        fore = [upper[0] + sign * 0.22 * math.cos(ARM), upper[1] - 0.22 * math.sin(ARM), 0.0]
        hand = [fore[0] + sign * 0.2 * math.cos(ARM), fore[1] - 0.2 * math.sin(ARM), 0.0]
        joints |= {
            f"clavicle.{side}": ("chest", [sign * 0.04, 1.25, 0.0]),
            f"upper_arm.{side}": (f"clavicle.{side}", upper),
            f"forearm.{side}": (f"upper_arm.{side}", fore),
            f"hand.{side}": (f"forearm.{side}", hand),
            f"thigh.{side}": ("pelvis", [sign * 0.09, 0.82, 0.0]),
            f"shin.{side}": (f"thigh.{side}", [sign * 0.1, 0.45, 0.0]),
            f"foot.{side}": (f"shin.{side}", [sign * 0.1, 0.07, 0.0]),
            f"toes.{side}": (f"foot.{side}", [sign * 0.1, 0.02, 0.1]),
        }
        for digit, offset in (("index", 0.007), ("middle", -0.007)):
            parent = f"hand.{side}"
            for link in (1, 2, 3):
                name = f"finger.{side}.{digit}.{link:02d}"
                along = 0.03 + 0.02 * link
                joints[name] = (
                    parent,
                    [hand[0] + sign * along * math.cos(ARM), hand[1] - along * math.sin(ARM), offset],
                )
                parent = name
    return joints


Ring = tuple[np.ndarray, float, str, str | None]


class Tubes:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.positions: list[np.ndarray] = []
        self.joints: list[int] = []
        self.faces: list[list[int]] = []
        self.regions: dict[str, list[int]] = {}

    def tube(self, rings: list[Ring], *, flat: float = 1.0) -> int:
        """Join rings of (center, radius, joint, region of the faces up to the next ring); return the first vertex."""
        angles = 2 * np.pi * np.arange(RING) / RING
        circle = np.stack([np.cos(angles), np.zeros(RING), flat * np.sin(angles)], 1)
        start = len(self.positions)
        for i, (center, radius, joint, region) in enumerate(rings):
            axis = rings[min(i + 1, len(rings) - 1)][0] - rings[max(i - 1, 0)][0]
            axis = axis / np.linalg.norm(axis)
            side = np.cross(axis, [0.0, 0.0, 1.0])
            side = np.sign(side[0] or 1.0) * side / np.linalg.norm(side)
            self.positions += list(center + radius * circle @ np.stack([side, axis, np.cross(side, axis)]))
            self.joints += [self.names.index(joint)] * RING
            if i + 1 < len(rings) and region:
                base = start + i * RING
                for k in range(RING):
                    a, b = base + k, base + (k + 1) % RING
                    self.regions.setdefault(region, []).extend([len(self.faces), len(self.faces) + 1])
                    self.faces += [[a, b + RING, b], [a, a + RING, b + RING]]
        return start


def limb(at: dict[str, list[float]], joints: list[str], radii: list[float], regions: list[str]) -> list[Ring]:
    rings: list[Ring] = []
    for a, b, radius, region in zip(joints, joints[1:], radii, regions, strict=False):
        rings += [(np.add(at[a], t * np.subtract(at[b], at[a])), radius, a, region) for t in np.arange(4) / 4]
    return [*rings, (np.array(at[joints[-1]]), radii[-1], joints[-1], None)]


def figure() -> kata.Character:
    joints = figure_joints()
    at = {name: position for name, (_, position) in joints.items()}
    tubes = Tubes(list(joints))
    torso: list[tuple[float, float, str, str | None]] = [
        (0.8, 0.13, "pelvis", "torso"),
        (0.85, 0.14, "pelvis", "torso"),
        (0.9, 0.14, "pelvis", "torso"),
    ]
    torso += [(0.95, 0.11, "spine", "torso"), (1.0, 0.1, "spine", "torso"), (1.05, 0.11, "spine", "torso")]
    torso += [(1.15, 0.13, "chest", "torso"), (1.25, 0.12, "chest", "torso"), (1.32, 0.05, "neck", None)]
    tubes.tube([(np.array([0.0, y, 0.0]), r, joint, region) for y, r, joint, region in torso], flat=0.7)
    heights = np.linspace(1.33, 1.6, 10)
    radii = 0.1 * np.sin(np.pi * np.clip((heights - 1.32) / 0.29, 0.05, 0.95))
    head: list[Ring] = [
        (np.array([0.0, y, 0.0]), r, "head", "face" if y < 1.47 else "scalp")
        for y, r in zip(heights, radii, strict=True)
    ]
    tubes.tube(head)
    for side, _ in SIDES:
        leg = [f"thigh.{side}", f"shin.{side}", f"foot.{side}", f"toes.{side}"]
        tubes.tube(limb(at, leg, [0.06, 0.045, 0.035, 0.03], [f"leg.{side}", f"leg.{side}", f"foot.{side}"]))
        arm = [f"upper_arm.{side}", f"forearm.{side}", f"hand.{side}"]
        tubes.tube(limb(at, arm, [0.03, 0.025, 0.02], [f"arm.{side}", f"arm.{side}"]))
        fingers: dict[str, list[Ring]] = {
            digit: [(np.array(at[name]), 0.005, name, f"{digit.title()}.{side}") for name in names]
            for digit in ("index", "middle")
            for names in [[f"finger.{side}.{digit}.{link:02d}" for link in (1, 2, 3)]]
        }
        tubes.tube([*fingers["index"][::-1], *fingers["middle"]])
    body = kata.Part(
        np.array(tubes.positions),
        tubes.faces,
        joints=[[joint, 0, 0, 0] for joint in tubes.joints],
        weights=[[1.0, 0.0, 0.0, 0.0]] * len(tubes.positions),
        regions=tubes.regions,
    )
    character = kata.Character().with_skeleton(skeleton(joints)).with_part("body.skin", body)
    return character.with_mapping({"bones": {name: name for name in joints}, "expressions": {}})


def merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """base with extra merged into it, nested mappings key by key."""
    out = dict(base)
    for key, value in extra.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def eye_design(patch: dict[str, Any] | None = None) -> dict[str, Any]:
    """The bundled start eye's design with a sparse patch merged into it."""
    start: dict[str, Any] = kata.data("eye_presets")["eyes/start"]["design"]
    return merge(start, patch or {})


def head_design(patch: dict[str, Any] | None = None) -> dict[str, Any]:
    """The bundled start head's design with a sparse patch merged into it."""
    start: dict[str, Any] = kata.data("head_presets")["heads/start"]["design"]
    return merge(start, patch or {})
