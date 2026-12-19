"""Small algorithms and geometries for testing the core without any numeric kernel."""

from pathlib import Path
from typing import Any, TypedDict

import numpy as np

import kata
from kata.algorithms.source import load

CALLS: list[str] = []


class About(TypedDict):
    source: str
    author: str
    license: str


ABOUT: About = {"source": "tests", "author": "kata", "license": "GPL-3.0-or-later"}


def points(*x: float) -> kata.Geometry:
    """Points along X, no faces."""
    return kata.Geometry(point={"id": np.arange(len(x)), "position": [[value, 0, 0] for value in x]})


def xs(geometry: object) -> list[float]:
    assert isinstance(geometry, kata.Geometry)
    return [round(float(x), 4) for x in geometry.point["position"][:, 0]]


def moved(geometry: kata.Geometry, position: Any) -> kata.Geometry:  # noqa: ANN401
    return geometry.replace(point={"position": position})


@kata.algorithm.register(id="toy.scale")
def scale(geometry: kata.Geometry, *, factor: float) -> kata.Geometry:
    CALLS.append("scale")
    return moved(geometry, geometry.point["position"] * factor)


@kata.algorithm.register(id="toy.shift")
def shift(geometry: kata.Geometry, *, delta: Any) -> kata.Geometry:  # noqa: ANN401
    """Move along X by one distance, or by a distance per point."""
    CALLS.append("shift")
    return moved(geometry, geometry.point["position"] + np.asarray(delta).reshape(-1, 1) * [1, 0, 0])


@kata.algorithm.register(id="toy.bind")
def bind(driven: kata.Geometry, support: kata.Geometry) -> kata.Data:
    CALLS.append("bind")
    return kata.Data(arrays={"offset": driven.point["position"] - support.point["position"]})


@kata.algorithm.register(id="toy.follow", live=("support",))
def follow(driven: kata.Geometry, binding: kata.Data, support: kata.Geometry) -> kata.Geometry:
    CALLS.append("follow")
    return moved(driven, support.point["position"] + binding.arrays["offset"])


@kata.algorithm.register(id="toy.residual")
def residual(geometry: kata.Geometry, before: kata.Geometry, now: kata.Geometry, *, delta: float) -> kata.Geometry:
    """A field applied to a driven part: add only what following did not already give."""
    CALLS.append("residual")
    wanted = before.point["position"] + [delta, 0, 0]
    return moved(geometry, geometry.point["position"] + wanted - now.point["position"])


@kata.algorithm.register(id="toy.split")
def split(geometry: kata.Geometry, *, gap: float) -> dict[str, kata.Geometry]:
    CALLS.append("split")
    position = geometry.point["position"]
    step = np.array([gap, 0, 0])
    return {"low": moved(geometry, position - step), "high": moved(geometry, position + step)}


def library(folder: Path) -> kata.Library:
    return kata.Library(folder / "library")


def bone_and_muscle(folder: Path) -> kata.Character:
    """A bone B, a muscle M bound to it and following it, and a hand edit on the muscle."""
    lib = library(folder)
    bone = lib.add("bone", points(0, 10), kind="geometry", **ABOUT)
    muscle = lib.add("muscle", points(1, 11), kind="geometry", **ABOUT)
    c = kata.Character(lib).apply(load, "B", id="bone", value=bone).apply(load, "M", id="muscle", value=muscle)
    c = c.apply(bind, "bind/c1", id="bind", driven="M", support="B")
    c = c.apply(follow, "M", id="follow", binding=kata.At("bind/c1", "bind"), support="B")
    return c.apply(shift, "M", id="thin", delta=-0.2)
