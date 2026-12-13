import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC

VIEW = {
    "direction": [0, 0, 1],
    "up": [0, 1, 0],
    "projection": "orthographic",
    "near": 0.01,
    "target": "whole",
    "margin": 0.05,
}
GRID, HALF = 60, 0.02


def face(push: float) -> kata.Part:
    axis = np.linspace(-HALF, HALF, GRID + 1)
    x, y = np.meshgrid(axis, axis)
    r2 = x * x + y * y
    z = 0.003 * np.exp(-r2 / (2 * 0.008**2)) + push * np.exp(-r2 / (2 * 0.003**2))
    positions = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    index = np.arange((GRID + 1) ** 2).reshape(GRID + 1, GRID + 1)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    triangles = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([c, b, d], -1).reshape(-1, 3)])
    return kata.Part(positions, triangles.astype(np.uint32))


def brow(lift: float) -> kata.Part:
    low, high = 0.008 + lift, 0.012 + lift
    positions = [[-0.015, low, 0.01], [-0.005, low, 0.01], [-0.015, high, 0.01], [-0.005, high, 0.01]]
    return kata.Part(positions, [[0, 1, 2], [2, 1, 3]])


def head(push: float, lift: float | None) -> kata.Character:
    character = kata.Character().with_part("head.face", face(push))
    return character if lift is None else character.with_part("brow.L", brow(lift))


OPTIONS: dict[str, Any] = {"views": [VIEW], "size": (1024, 1024), "backend": "cpu"}


def test_a_tenth_of_a_millimetre_is_found_with_its_sign_and_size() -> None:
    reference, fit = head(0.0, 0.0), head(0.0001, 0.0001)
    data = kata.review_metrics(fit, reference, **OPTIONS)
    features = data["views"][0]["features"]
    assert 0.095 <= features["face"]["worst"]["dz_mm"] <= 0.1005
    assert features["brow.L"]["centroid_shift_mm"][1] == pytest.approx(0.1, abs=0.04)
    assert features["iris.L"]["status"] == "unknown"
    assert features["face"]["worst"]["target"]["part"] == "head.face"


def test_the_tools_return_images_and_the_default_review_is_a_sheet_with_data() -> None:
    reference, fit = head(0.0, 0.0), head(0.0005, 0.0)
    depth_png, depth = kata.review_depth(fit, reference, view=VIEW, size=(256, 256), backend="cpu")
    fine_png, fine = kata.review_depth(fit, reference, view=VIEW, size=(256, 256), backend="cpu", scale=0.2)
    assert depth_png.startswith(PNG_MAGIC)
    assert depth_png != fine_png
    assert (depth["scale_mm"], fine["scale_mm"]) == (1.0, pytest.approx(0.2))
    assert depth["paired_pixels"] > 0
    overlay_png, overlay = kata.review_overlay(fit, reference, view=VIEW, size=(256, 256), backend="cpu")
    assert overlay_png.startswith(PNG_MAGIC)
    assert overlay["features"]["face"]["status"] == "known"
    assert kata.review_relief(fit, view=VIEW, size=(256, 256), backend="cpu").startswith(PNG_MAGIC)
    sheet, data = kata.review(fit, reference, views=[VIEW, VIEW], size=(128, 128), backend="cpu")
    assert sheet.startswith(PNG_MAGIC)
    assert [view["view"] for view in data["views"]] == ["view 0", "view 1"]
    alone, only = kata.review(fit, views=[VIEW], size=(128, 128), backend="cpu")
    assert alone.startswith(PNG_MAGIC)
    assert "features" not in only["views"][0]


def test_two_renders_must_share_a_camera_and_layers_pair_what_belongs_together() -> None:
    reference, fit = head(0.0, 0.0), head(0.0005, 0.0)
    layers = {"skin": ["head.face"]}
    _, data = kata.review_depth(fit, reference, view=VIEW, size=(128, 128), backend="cpu", layers=layers)
    assert data["paired_pixels"] > 0
    with pytest.raises(ValueError, match="layers: invalid type"):
        kata.review_depth(fit, reference, view=VIEW, size=(64, 64), backend="cpu", layers={"skin": "head.face"})


def test_the_cli_reviews_two_files(tmp_path: Path, cli_json: Callable[..., Any], cli: Callable[..., Any]) -> None:
    reference, fit = tmp_path / "reference.glb", tmp_path / "fit.glb"
    head(0.0, 0.0).save(reference)
    head(0.0005, 0.0).save(fit)
    view = json.dumps(VIEW)
    common = ["--size=[128,128]", "--backend=cpu"]
    data = cli_json("review", "metrics", fit, reference, f"--views=[{view}]", *common)
    assert data["views"][0]["features"]["face"]["status"] == "known"
    png = tmp_path / "depth.png"
    done = cli("review", "depth", fit, reference, png, f"--view={view}", *common)
    assert done.returncode == 0, done.stderr
    assert png.read_bytes().startswith(PNG_MAGIC)
    sheet = tmp_path / "sheet.png"
    done = cli("review", "run", fit, sheet, f"--reference={reference}", f"--views=[{view}]", *common)
    assert done.returncode == 0, done.stderr
    assert sheet.read_bytes().startswith(PNG_MAGIC)


HEAD_GLB = os.environ.get("KATA_HEAD_GLB")


@pytest.mark.local_resource
def test_a_real_head_shows_a_tenth_of_a_millimetre_nose_push_and_brow_lift_with_sign_and_size() -> None:
    reference, _ = kata.load(HEAD_GLB or "")
    skin = reference.part("D.skin_0")
    points = skin.positions.copy()
    front = (np.abs(points[:, 0]) < 0.02) & (points[:, 1] > 0.04) & (points[:, 1] < 0.1)
    peak = points[front][points[front][:, 2].argmax()]
    near = np.linalg.norm(points - peak, axis=1)
    points[:, 2] += 0.0001 * np.exp(-((near / 0.006) ** 2)) * (points[:, 2] > 0)
    fit = reference.with_part("D.skin_0", skin.replace(positions=points))
    name = next(
        path for path in fit.parts() if path.startswith("D.brow_") and fit.part(path).positions[:, 0].mean() < 0
    )
    brow = fit.part(name)
    lifted = brow.positions.copy()
    lifted[:, 1] += 0.0001
    fit = fit.with_part(name, brow.replace(positions=lifted))
    views = [
        {**VIEW, "target": {"part": "D.skin_0"}},
        {**VIEW, "target": {"point": {"at": [*brow.positions[:, :2].mean(0), 0.0], "radius": 0.025}}},
    ]
    groups = {"face": ["D.skin_0"], "brow": [name]}
    data = kata.review_metrics(fit, reference, views=views, features=groups, size=(1536, 1536), backend="cpu")
    face, brow_report = data["views"][0]["features"]["face"], data["views"][1]["features"]["brow"]
    assert 0.09 <= face["worst"]["dz_mm"] <= 0.1005
    assert brow_report["centroid_shift_mm"][1] == pytest.approx(0.1, abs=0.03)
    assert abs(brow_report["centroid_shift_mm"][0]) < 0.03
    zero = kata.review_metrics(reference, reference, views=views, features=groups, size=(512, 512), backend="cpu")
    assert zero["views"][0]["features"]["face"]["dz_abs_p95_mm"] == 0.0


def test_combined_parts_match_side_regions_by_visible_triangle() -> None:
    split = head(0, 0)
    left = brow(0)
    points = np.vstack((left.positions, left.positions + np.array([0.02, 0, 0])))
    both = kata.Part(points, np.vstack((left.indices, left.indices + 4)), regions={"brow.L": [0, 1], "brow.R": [2, 3]})
    combined = head(0, None).with_part("brow", both)
    data = kata.review_metrics(combined, split, layers={"brows": ["brow"]}, **OPTIONS)
    features = data["views"][0]["features"]
    assert features["brow.L"]["iou"] == 1
    assert features["brow.L"]["dz_abs_p95_mm"] == 0
    assert features["brow.R"]["status"] == "unknown"
    moved = points.copy()
    moved[:4, 1] += 0.001
    changed = combined.with_part("brow", both.replace(positions=moved))
    _, overlay = kata.review_overlay(changed, combined, view=VIEW, size=(256, 256), backend="cpu")
    assert overlay["features"]["brow.R"]["iou"] == 1
    assert overlay["features"]["brow.L"]["iou"] < 1
