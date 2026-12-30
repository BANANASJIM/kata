"""Strokes on a surface that takes several states: the surface and its lines, and what is drawn on them or cut out."""

from kata.kernels.stroke.check import audit_self_folds, hidden, self_folds, stroke_crossings
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.draw import Drawn, Stroke
from kata.kernels.stroke.joint import clear_strokes
from kata.kernels.stroke.line import REST, Anchors, Curve, Surface
from kata.kernels.stroke.pack import joined, piece

__all__ = [
    "REST",
    "Anchors",
    "Curve",
    "Cut",
    "Drawn",
    "Stroke",
    "Surface",
    "audit_self_folds",
    "clear_strokes",
    "hidden",
    "joined",
    "piece",
    "self_folds",
    "stroke_crossings",
]
