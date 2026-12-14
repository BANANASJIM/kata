"""Partition the material domain by subcutaneous depth and muscle guides."""

import numpy as np

import kata
from examples.anatomy.bundles import field
from examples.anatomy.specimen import DATA, MM, Array, Config, Groups

from .growth import ATLAS, MATERIAL, grow


def breast(points: Array, rows: Groups, labels: Array) -> None:
    spec = MATERIAL["breast"]
    at, *offset = spec["center"]
    scale = rows["arm.0"][0] / spec["reference_width_mm"]
    center = rows[at] + np.array(offset) * [scale, scale, 1]
    x, y, z = (points - center).T
    a, b, depth = np.array(spec["radii_mm"]) * [scale, np.sqrt(scale), 1]
    # Recede around the rib cage and support the lower and medial perimeter.
    height = z + spec["bed_curvature_per_mm"] / scale * (points[:, 0] ** 2 - center[0] ** 2)
    r = np.hypot(x / a, y / b)
    inside = (height >= 0) & (r**2 + (height / depth - 1) ** 2 <= 1)
    labels[inside] = "pad.breast"
    # The basal attachment can run behind the bulk volume at the inframammary fold.
    bottom, top = spec["rim_height_mm"]
    band = np.abs(r - spec["rim_radius"]) * a <= spec["rim_mm"] / 2
    labels[band & (height >= bottom) & (height <= top) & ((x < 0) | (y < 0))] = "pad.rim"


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
    breast(points, rows, labels)
    return labels


def properties(name: str, *, muscle: bool) -> Config:
    kind = "muscle" if muscle else "support" if name == "support" else "pad"
    material: Config = DATA["materials"][kind].copy()
    for key in ("mu", "kappa"):
        material[key] *= MATERIAL["material_scale"]
    if name.startswith("pad.breast."):
        material["mu"] *= MATERIAL["breast"]["shear_scale"]
    if name.startswith("pad.rim."):
        material["mu"] *= MATERIAL["breast"]["rim_shear_scale"]
    for region, factor in MATERIAL["pad_shear"].items():
        if name.startswith("pad." + region):
            material["mu"] *= factor
    return material


def partition(part: kata.Part, rows: Groups, xyz: Array, cells: Array) -> tuple[Config, Config]:
    points = xyz[cells].mean(axis=1)
    points[:, 0] = abs(points[:, 0])
    # Keep at least one adipose cell under each skin triangle even on a coarse fill.
    outer = np.sum(cells < len(part.positions), axis=1) >= part.indices.shape[1]
    labels = fat(part, points, rows, outer)
    paired = np.char.startswith(labels.astype(str), "pad.")
    labels[paired] += np.where(xyz[cells[paired], 0].mean(1) > 0, ".L", ".R")
    records = grow(labels, rows, xyz, cells, outer)
    blocks = {}
    order = np.argsort(labels, kind="stable")
    for ids in np.split(order, np.flatnonzero(labels[order[:-1]] != labels[order[1:]]) + 1):
        name = labels[ids[0]]
        material = properties(name, muscle=name in records)
        fiber = MATERIAL["passive_axis"]
        stretch = 1.0
        if name in records:
            unit = ATLAS[name.rsplit(".", 1)[0]]
            _, axes = field(xyz[cells[ids]].mean(axis=1), np.asarray(records[name]["guide_mm"]))
            fiber = axes.tolist()
            stretch = unit["stretch"]
            record = records[name]
            record["core_in_block"] = np.searchsorted(ids, record.pop("core")).tolist()
            record.update(origin=unit["origin"], insertion=unit["insertion"], cells=len(ids))
        blocks[name] = {**material, "cells": cells[ids].tolist(), "fiber": fiber, "stretch": stretch}
    for region in (*MATERIAL["pads"], "breast", "rim"):
        for side in ("L", "R"):
            if f"pad.{region}.{side}" not in blocks:
                msg = f"Missing {region}.{side} pad. Check markers and fill resolution."
                raise ValueError(msg)
    return blocks, records
