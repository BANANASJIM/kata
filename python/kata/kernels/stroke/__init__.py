"""Strokes drawn on a surface that takes several states: the surface and its lines, and the grids drawn on them."""

from kata.kernels.stroke.check import hidden, torn
from kata.kernels.stroke.draw import Drawn, Stroke
from kata.kernels.stroke.line import REST, Anchors, Curve, Surface

__all__ = ["REST", "Anchors", "Curve", "Drawn", "Stroke", "Surface", "hidden", "torn"]
