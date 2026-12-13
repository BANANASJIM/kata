from copy import deepcopy
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

import kata
from kata_base.anime import body, rig
from kata_base.anime.head import Head, build_head, build_neck
from kata_base.anime.materials import palette
from kata_base.anime.mesh import Builder, Surface, finish
from kata_base.anime.parts import Piece, pieces
from kata_base.geometry import B, F, Index, split_seams
from kata_base.manifest import Data
from kata_base.vocabulary import anchor


@dataclass(frozen=True)
class Skin:
    surface: Surface
    head: Head
    used: Index

    def ids(self, old: Index) -> Index:
        return np.searchsorted(self.used, old)


def skins(cfg: Data, lay: body.Layout, presets: dict[str, dict[str, float]]) -> tuple[Skin, dict[str, Skin]]:
    b = Builder()
    trunk = body.torso(b, cfg, lay)
    body.arms(b, cfg, lay, trunk)
    body.legs(b, cfg, lay, trunk, body.crotch(b, cfg, lay, trunk))
    body.blend_hips(b, cfg, lay)

    def with_face(state: dict[str, float]) -> Skin:
        mesh = deepcopy(b)
        head = build_head(mesh, cfg, lay, state)
        build_neck(mesh, cfg, trunk.ids[-1], head)
        return Skin(finish(mesh), head, np.unique(np.concatenate(mesh.faces)))

    return with_face(neutral(cfg)), {name: with_face(state) for name, state in presets.items()}


def neutral(cfg: Data) -> dict[str, float]:
    return dict.fromkeys(cfg["expressions"].names("state"), 0.0)


def states(cfg: Data) -> dict[str, dict[str, float]]:
    morphs = cfg["expressions"]["morphs"]
    return {name: neutral(cfg) | morphs[name].floats() for name in morphs}


def correspondences(cfg: Data, sk: Skin) -> dict[str, Index]:
    head = sk.head
    sets: dict[str, Index] = {}
    patches = [(f"eye.{tag}", patch) for tag, (_, patch) in head.eyes.items()]
    if head.mouth is not None:
        patches.append(("mouth", head.mouth[1]))
    for name, patch in patches:
        margin = patch.ids[len(patch.rings)]
        loop = patch.loop
        corners = np.flatnonzero(loop.upper + loop.lower == 0)
        ends = corners[np.argsort(loop.t[corners])]
        for lid, mask in (("upper", loop.upper), ("lower", loop.lower)):
            inside = np.flatnonzero(mask)
            order = np.concatenate([[ends[0]], inside[np.argsort(loop.t[inside])], [ends[1]]])
            sets[f"{name}.{lid}"] = sk.ids(margin[order])
    hairline = cfg["vocabulary"]["hairline"]
    columns = head.grid.shape[1]
    reach = np.radians(hairline.f("reach"))
    phi = np.pi + 2 * np.pi * np.arange(columns) / columns
    front = np.flatnonzero(np.abs(phi - 2 * np.pi) <= reach)
    theta = np.radians(np.interp(np.abs(phi[front] - 2 * np.pi), np.radians(hairline.v("phi")), hairline.v("theta")))
    rows = np.abs(head.theta[:, None] - theta[None, :]).argmin(0)
    sets["hairline"] = sk.ids(head.grid[rows, front])
    return sets


def above_hairline(cfg: Data, head: Head, centroids: F) -> B:
    hairline = cfg["vocabulary"]["hairline"]
    theta, phi = head.shape.angles(head.local(centroids))
    limit = np.radians(np.interp(np.degrees(np.abs(phi - 2 * np.pi)), hairline.v("phi"), hairline.v("theta")))
    return theta > limit


def regions(cfg: Data, sk: Skin, lay: body.Layout) -> dict[str, Index]:
    surface = sk.surface
    tags = np.array(surface.tags)
    centroids = surface.positions[surface.faces].mean(1)
    scalp = above_hairline(cfg, sk.head, centroids)
    theta, phi = sk.head.shape.angles(sk.head.local(centroids))
    angles = {"theta": np.degrees(theta), "front": np.degrees(np.abs(phi - 2 * np.pi))}
    out = {}
    for name in cfg["vocabulary"]["regions"]:
        rule = cfg["vocabulary"]["regions"][name]
        keep = np.isin(tags, rule.names("tags"))
        if "hairline" in rule:
            keep &= scalp if rule.s("hairline") == "above" else ~scalp
        for key, value in angles.items():
            if key in rule:
                low, high = rule.v(key)
                keep &= (value >= low) & (value < high)
        if "y" in rule:
            low, high = lay.level(rule.v("y"))
            keep &= (centroids[:, 1] >= low) & (centroids[:, 1] < high)
        out[name] = np.flatnonzero(keep)
    return out


def landmarks(cfg: Data, sk: Skin, lay: body.Layout, joints: dict[str, F], sets: dict[str, Index]) -> dict[str, int]:
    points = sk.surface.positions
    out = {f"{name}.{k:02d}": int(v) for name, ids in sets.items() for k, v in enumerate(ids)}
    spec = cfg["vocabulary"]["landmarks"]
    for name in spec:
        rule = spec[name]
        target = joints[rule.s("near")] + rule.v("offset") * lay.head
        out[name] = int(np.linalg.norm(points - target, axis=-1).argmin())
    kinds = np.array(sk.surface.kinds)
    extremes = cfg["vocabulary"]["extremes"]
    for name in extremes:
        rule = extremes[name]
        among = np.flatnonzero(kinds == rule.s("kind"))
        out[name] = int(among[points[among, rule.i("axis")].argmax()])
    return out


def morphs(base: F, base_normals: F, shapes: dict[str, tuple[F, F]], source: Index) -> dict[str, kata.Morph]:
    out = {}
    for name, (points, normals) in shapes.items():
        delta = points - base
        if np.abs(delta).max() > 0:
            out[name] = kata.Morph(delta[source], (normals - base_normals)[source])
    return out


def piece_part(piece: Piece, shapes: dict[str, Piece], bone: int, material: str) -> kata.Part:
    normals = kata.vertex_normals(piece.positions, piece.faces).astype(np.float64)
    variants = {
        name: (p.positions, kata.vertex_normals(p.positions, p.faces).astype(np.float64)) for name, p in shapes.items()
    }
    count = len(piece.positions)
    return kata.Part(
        piece.positions,
        piece.faces,
        normals=normals,
        uvs=piece.uvs,
        joints=np.tile([bone, 0, 0, 0], (count, 1)),
        weights=np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
        morphs=morphs(piece.positions, normals, variants, np.arange(count)),
        material=material,
        regions=piece.regions,
        landmarks={name: anchor(piece.faces, v) for name, v in piece.landmarks.items()},
    )


def relations(cfg: Data) -> dict[str, list[dict[str, object]]]:
    spec = cfg["relations"]
    contacts: list[dict[str, object]] = [{"a": a, "b": b} for a, b in spec.pairs("allowed_contacts")]
    rigid = [{"part": part, "joint": joint, "tolerance": spec.f("tolerance")} for part, joint in spec.pairs("rigid")]
    return {"allowed_contacts": contacts, "rigid_attachments": rigid}


def character(cfg: Data) -> kata.Character:
    lay = body.layout(cfg)
    presets = states(cfg)
    still = neutral(cfg)
    base, variants = skins(cfg, lay, presets)
    joints = rig.joint_positions(cfg, lay, base.head)
    names = list(joints)
    surface = base.surface
    bone, weight = kata.pack_weights(rig.weights(cfg, lay, joints, surface, base.head))
    faces, source, uvs = split_seams(surface.faces, surface.corners)
    normals = kata.vertex_normals(surface.positions, surface.faces).astype(np.float64)
    shapes = {
        name: (v.surface.positions, kata.vertex_normals(v.surface.positions, v.surface.faces).astype(np.float64))
        for name, v in variants.items()
    }
    sets = correspondences(cfg, base)
    remap = np.full(len(surface.positions), -1)
    remap[source[::-1]] = np.arange(len(source))[::-1]
    marks = {name: anchor(faces, int(remap[v])) for name, v in landmarks(cfg, base, lay, joints, sets).items()}
    part = kata.Part(
        surface.positions[source],
        faces,
        normals=normals[source],
        uvs=uvs,
        joints=bone[source],
        weights=weight[source],
        morphs=morphs(surface.positions, normals, shapes, source),
        material=cfg["vocabulary"]["materials"].s("skin"),
        regions=regions(cfg, base, lay),
        landmarks=marks,
    )
    result = palette(cfg).with_skeleton(rig.skeleton(cfg, joints)).with_part(cfg["vocabulary"].s("skin"), part)
    neutral_pieces = pieces(cfg, base.head, still)
    variant_pieces = {name: pieces(cfg, v.head, presets[name]) for name, v in variants.items()}
    for path, piece in neutral_pieces.items():
        shapes_for = {name: found[path] for name, found in variant_pieces.items()}
        look = cfg["vocabulary"]["materials"].s(path)
        result = result.with_part(path, piece_part(piece, shapes_for, names.index(piece.bone), look))
    result = rig.rest_pose(result.with_relations(relations(cfg)), cfg)
    return result.with_mapping(mapping(cfg, result))


class Mapping(TypedDict):
    bones: dict[str, str]
    expressions: dict[str, list[dict[str, str | float]]]


def mapping(cfg: Data, character: kata.Character) -> Mapping:
    presets = cfg["expressions"]["presets"]
    expressions: dict[str, list[dict[str, str | float]]] = {
        name: [
            {"part": path, "morph": morph, "weight": presets[name].f(morph)}
            for morph in presets[name]
            for path in character.parts()
            if morph in character.part(path).morphs
        ]
        for name in presets
    }
    return {"bones": cfg["humanoid"]["bones"].raw(), "expressions": expressions}
