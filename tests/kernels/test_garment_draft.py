"""Independent checks of the array-only cut and metric conversion."""

import ast
from pathlib import Path

import numpy as np
import pytest

from kata.kernels.garment import draft


def test_no_kata_imports() -> None:
    tree = ast.parse(Path(draft.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "kata" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert (node.module or "").split(".")[0] != "kata"


def test_cut_matches_edges_but_not_isolated_shared_points() -> None:
    faces = [[0, 1, 2], [2, 1, 3], [0, 4, 5]]
    layout = draft.cut(np.ravel(faces), np.full(3, 3), np.arange(3), faces)
    np.testing.assert_array_equal(layout.source[layout.corners], np.ravel(faces))
    np.testing.assert_array_equal(layout.source[layout.pairs], [[1, 1], [2, 2]])
    np.testing.assert_array_equal(layout.source[layout.edges], [[1, 2], [1, 2]])


def test_metric_scale_is_local_to_each_disk() -> None:
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 1], [0, 2, 1]])
    uv = np.array([[0, 0.5], [0.5, 0.5], [0, 0], [0.5, 1], [0.75, 1], [0.5, 0.75]])
    tris = np.arange(6).reshape(2, 3)
    labels = np.repeat([0, 1], 3)
    rest, distortion = draft.metric_pattern(xyz, tris, uv, labels, np.array([0.75, 1.25]))
    np.testing.assert_allclose(rest[tris] - rest[tris[:, :1]], (xyz[tris] - xyz[tris[:, :1]]) * [0.75, 1.25, 0])
    assert distortion == pytest.approx(1.0)
    uv[1, 0] /= 2
    _, distortion = draft.metric_pattern(xyz, tris, uv, labels, np.array(1.0))
    assert distortion == pytest.approx(2.0)
    with pytest.raises(ValueError, match="flipped"):
        draft.metric_pattern(xyz, tris, 1 - uv * [1, 0], labels, np.array(1.0))
