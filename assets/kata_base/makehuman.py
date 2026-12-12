import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import kata
from kata_base.geometry import F, Index, split_seams, top4, vertex_normals
from kata_base.manifest import Data, Params, curve


@dataclass(frozen=True)
class Obj:
    positions: F
    uvs: F
    faces: Index
    corners: Index
    groups: list[str]


def read_obj(path: Path) -> Obj:
    positions, uvs, faces, corners, groups = [], [], [], [], []
    group = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        head, _, rest = line.partition(" ")
        if head == "v":
            positions.append([float(x) for x in rest.split()])
        elif head == "vt":
            uvs.append([float(x) for x in rest.split()])
        elif head == "g":
            group = rest.strip()
        elif head == "f":
            refs = [[int(i) - 1 for i in item.split("/")[:2]] for item in rest.split()]
            for a, b in itertools.pairwise(refs[1:]):
                faces.append([refs[0][0], a[0], b[0]])
                corners.append([refs[0][1], a[1], b[1]])
                groups.append(group)
    return Obj(np.array(positions), np.array(uvs), np.array(faces), np.array(corners), groups)


def read_target(path: Path) -> tuple[Index, F]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    table = np.array(rows, dtype=np.float64).reshape(-1, 4)
    return table[:, 0].astype(np.int64), table[:, 1:]


def shaped(source: Data, root: Path, positions: F, params: Params) -> F:
    out = positions.copy()
    weights = {name: source["targets"].f(name) for name in source["targets"]}
    for param, spec in ((p, source["driven"][p]) for p in source["driven"]):
        for name in spec:
            weights[name] = weights.get(name, 0.0) + curve(spec[name], params[param])
    for name, weight in weights.items():
        if weight:
            index, delta = read_target(root / name)
            out[index] += weight * delta
    return out


@dataclass(frozen=True)
class Rig:
    names: list[str]
    parents: list[int]
    heads: F


def read_rig(path: Path, positions: F) -> Rig:
    spec = json.loads(path.read_text(encoding="utf-8"))
    bones = spec["bones"]
    names = sorted(bones, key=lambda name: depth(bones, name))
    heads = np.array([positions[spec["joints"][bones[name]["head"]]].mean(0) for name in names])
    parents = [names.index(bones[name]["parent"]) if bones[name]["parent"] else -1 for name in names]
    return Rig([name.replace("-", "_") for name in names], parents, heads)


def depth(bones: dict[str, dict[str, str | None]], name: str) -> int:
    parent = bones[name]["parent"]
    return 0 if parent is None else 1 + depth(bones, parent)


def read_weights(path: Path, names: list[str], count: int) -> F:
    table = json.loads(path.read_text(encoding="utf-8"))["weights"]
    dense = np.zeros((count, len(names)))
    for bone, pairs in table.items():
        rows = np.array(pairs, dtype=np.float64).reshape(-1, 2)
        dense[rows[:, 0].astype(np.int64), names.index(bone.replace("-", "_"))] += rows[:, 1]
    return dense


def skeleton(rig: Rig) -> kata.Skeleton:
    parents = np.array(rig.parents)
    local = rig.heads - np.where(parents[:, None] >= 0, rig.heads[parents], 0.0)
    binds = np.tile(np.eye(4), (len(rig.names), 1, 1))
    binds[:, :3, 3] = -rig.heads
    count = len(rig.names)
    return kata.Skeleton(rig.names, parents, local, [[0.0, 0.0, 0.0, 1.0]] * count, [[1.0, 1.0, 1.0]] * count, binds)


def character(manifest: Data, root: Path, params: Params) -> kata.Character:
    source = manifest["source"]
    roles = source["roles"]
    obj = read_obj(root / roles.s("mesh"))
    positions = shaped(source, root, obj.positions, params) * source.f("unit")
    keep = np.isin(obj.groups, source.names("groups"))
    used, faces = np.unique(obj.faces[keep], return_inverse=True)
    faces = faces.reshape(-1, 3)
    positions -= [0.0, positions[used, 1].min(), 0.0]
    rig = read_rig(root / roles.s("skeleton"), positions)
    dense = read_weights(root / roles.s("weights"), rig.names, len(positions))[used]
    split, origin, uvs = split_seams(faces, obj.uvs[obj.corners[keep]])
    points = positions[used]
    joints, weights = top4(dense)
    part = kata.Part(
        points[origin],
        split,
        normals=vertex_normals(points, faces)[origin],
        uvs=uvs,
        joints=joints[origin],
        weights=weights[origin],
    )
    return kata.Character().with_skeleton(skeleton(rig)).with_part(source.s("part"), part)
