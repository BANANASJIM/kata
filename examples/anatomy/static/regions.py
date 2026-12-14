"""Partition the material domain by subcutaneous depth and muscle guides."""

import json
from pathlib import Path

import numpy as np

import kata
from examples.anatomy.specimen import DATA, MM, Array, Config, Groups

MATERIAL = json.loads(Path(__file__).with_name("tissue.json").read_text())


def fat(part: kata.Part, points: Array, rows: Groups, outer: Array) -> Array:
    nearest = kata.closest_points(part.positions * MM, part.indices, points)
    modules = kata.default_standard()["body_surface"]["modules"]
    face = part.attributes["body.module"][nearest["face"] // 2, 0]
    labels = np.full(len(points), "support", dtype=object)
    for name, depth in MATERIAL["depth_mm"].items():
        labels[(face == modules[name]["id"]) & (outer | (nearest["distance"] < depth))] = "fat." + name
    for name, (at, radii, depth) in MATERIAL["pads"].items():
        center = rows[at[0]] + at[1:]
        inside = np.linalg.norm((points - center) / radii, axis=1) < 1
        labels[inside & (nearest["distance"] < depth)] = "pad." + name
    return labels


def partition(part: kata.Part, rows: Groups, xyz: Array, cells: Array) -> Config:
    points = xyz[cells].mean(axis=1)
    left = points[:, 0] > 0
    points[:, 0] = abs(points[:, 0])
    # Keep at least one adipose cell under each skin triangle even on a coarse fill.
    outer = np.sum(cells < len(part.positions), axis=1) >= part.indices.shape[1]
    labels = fat(part, points, rows, outer)
    best = (labels == "support").astype(float)
    fibers = {}
    for name, (start, end, radius) in MATERIAL["muscles"].items():
        a = rows[start[0]] + start[1:]
        b = rows[end[0]] + end[1:]
        axis = b - a
        t = np.clip((points - a) @ axis / (axis @ axis), 0, 1)
        score = np.linalg.norm((points - a) - np.outer(t, axis), axis=1) / radius
        take = score < best
        best[take] = score[take]
        for suffix, mask, sign in [(".L", left, 1), (".R", ~left, -1)]:
            labels[take & mask] = name + suffix
            fibers[name + suffix] = (axis * [sign, 1, 1]).tolist()
    blocks = {}
    for name in np.unique(labels):
        kind = "muscle" if name in fibers else "support" if name == "support" else "pad"
        material = DATA["materials"][kind].copy()
        for key in ("mu", "kappa"):
            material[key] *= MATERIAL["material_scale"]
        blocks[str(name)] = {
            **material,
            "cells": cells[labels == name].tolist(),
            "fiber": fibers.get(name, MATERIAL["passive_axis"]),
            "stretch": MATERIAL["rest_stretch"].get(name.split(".")[0], 1.0),
        }
    return blocks
