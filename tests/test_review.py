import json
import os
import struct
import zlib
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


def write_png(path: Path, ink: np.ndarray) -> None:
    height, width = ink.shape
    pixels = np.where(ink[..., None], np.uint8(60), np.uint8(255)).repeat(3, axis=2)
    raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(PNG_MAGIC + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def write_rgb(path: Path, pixels: np.ndarray) -> None:
    height, width, _ = pixels.shape
    raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(PNG_MAGIC + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def block(left: int, right: int, top: int = 20, bottom: int = 380, size: tuple[int, int] = (400, 200)) -> np.ndarray:
    ink = np.zeros(size, dtype=bool)
    ink[top:bottom, left:right] = True
    return ink


def sheet(folder: Path, front: np.ndarray, side: np.ndarray) -> Path:
    folder.mkdir()
    write_png(folder / "front.png", front)
    write_png(folder / "side.png", side)
    registration = {
        "body": {
            "axis_x": 100,
            "visible_top_y": 20,
            "y": {"crown": 20, "waist": 200, "sole": 380},
            "views": {"front": {"file": "front.png", "waist_y": 200}, "side": {"file": "side.png", "waist_y": 200}},
        }
    }
    (folder / "registration.json").write_text(json.dumps(registration))
    return folder


def slab() -> kata.Character:
    x, y, z = 0.2, 1.7, 0.1
    corners = np.array([[sx * x, sy * y, sz * z] for sx in (-1, 1) for sy in (0, 1) for sz in (-1, 1)], np.float32)
    faces = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]  # fmt: skip
    return kata.Character().with_part("body", kata.Part(corners, np.array(faces, np.uint32)))


def test_a_turnaround_is_matched_to_the_character_and_its_differences_are_measured(tmp_path: Path) -> None:
    right = sheet(tmp_path / "right", block(58, 142), block(79, 121))
    png, data = kata.review_turnaround(slab(), right, backend="cpu")
    assert png.startswith(PNG_MAGIC)
    assert data["scale"]["mm_per_px"] == pytest.approx(1700 / 360, abs=0.001)
    front = data["views"][0]
    assert front["view"] == "front"
    assert front["iou"] > 0.95
    assert front["hotspots"] == []
    assert data["disagreements"] == []
    wide = sheet(tmp_path / "wide", block(40, 160), block(79, 121, top=40))
    _, data = kata.review_turnaround(slab(), wide, views=["front", "side"], backend="cpu")
    front, _ = data["views"]
    assert front["iou"] < 0.8
    worst = front["hotspots"][0]
    assert worst["kind"] == "falls_short"
    assert worst["offset_mm"] == pytest.approx(-(120 - 84) / 2 * 1700 / 360, abs=15)
    assert worst["parts"][0]["part"] == "body"
    assert front["bands"][0]["falls_short_max_mm"] > 0
    assert [d["kind"] for d in data["disagreements"]] == ["ink top row"]
    with pytest.raises(ValueError, match="no view"):
        kata.review_turnaround(slab(), wide, views=["top"], backend="cpu")


def stack() -> kata.Character:
    def box(y0: float, y1: float) -> kata.Part:
        x, z = 0.2, 0.1
        corners = np.array([[sx * x, y, sz * z] for sx in (-1, 1) for y in (y0, y1) for sz in (-1, 1)], np.float32)
        faces = [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]  # fmt: skip
        return kata.Part(corners, np.array(faces, np.uint32))

    return kata.Character().with_part("torso.lower", box(0.0, 1.0)).with_part("torso.upper", box(1.0, 1.7))


def parted_sheet(folder: Path, *, labels: bool) -> Path:
    """A front view whose upper half is drawn wider than the character's, with its masks or colour key."""
    ink = block(58, 142)
    ink[20:168, 48:152] = True
    folder.mkdir()
    write_png(folder / "front.png", ink)
    upper, lower = np.zeros_like(ink), np.zeros_like(ink)
    upper[20:168] = ink[20:168]
    lower[168:] = ink[168:]
    view: dict[str, Any] = {"file": "front.png"}
    if labels:
        key = np.full((*ink.shape, 3), 255, np.uint8)
        key[upper] = (200, 30, 30)
        key[lower] = (30, 30, 200)
        write_rgb(folder / "key.png", key)
        view["part_labels"] = {"file": "key.png", "legend": {"upper": [200, 30, 30], "lower": [30, 30, 200]}}
    else:
        write_png(folder / "upper.png", ~upper)
        write_png(folder / "lower.png", ~lower)
        view["part_masks"] = {"upper": "upper.png", "lower": "lower.png"}
    registration = {
        "body": {
            "axis_x": 100,
            "visible_top_y": 20,
            "y": {"crown": 20, "sole": 380},
            "part_map": {"upper": ["torso.upper"]},
            "views": {"front": view},
        }
    }
    (folder / "registration.json").write_text(json.dumps(registration))
    return folder


@pytest.mark.parametrize("labels", [False, True])
def test_each_part_is_judged_against_its_own_mask_and_ranked_worst_first(tmp_path: Path, *, labels: bool) -> None:
    folder = parted_sheet(tmp_path / "sheet", labels=labels)
    mapping = {"lower": ["torso.lower"]}
    _, data = kata.review_turnaround(stack(), folder, views=["front"], backend="cpu", part_map=mapping)
    rows = {row["part"]: row for row in data["views"][0]["parts"]}
    assert rows["lower"]["iou"] > 0.95
    assert rows["upper"]["iou"] == pytest.approx(84 / 104, abs=0.03)
    assert rows["upper"]["falls_short"]["offset_mm"] == pytest.approx(10 * 1700 / 360, abs=6)
    assert rows["upper"]["sticks_out"] is None
    assert rows["upper"]["falls_short"]["height_above_sole_mm"] > 1000
    assert rows["upper"]["character_parts"] == ["torso.upper"]
    ranked = data["parts"]["ranked"]
    assert [part["part"] for part in ranked] == ["upper", "lower"]
    assert ranked[0]["worst_view"] == "front"
    _, plain = kata.review_turnaround(stack(), folder, views=["front"], backend="cpu")
    assert plain["views"][0]["iou"] == data["views"][0]["iou"]
    assert plain["views"][0]["parts"][0]["part"] == "lower"
    solo, _ = kata.review_turnaround(stack(), folder, views=["front"], backend="cpu", part_map=mapping, part="upper")
    whole, _ = kata.review_turnaround(stack(), folder, views=["front"], backend="cpu", part_map=mapping)
    assert solo != whole
    with pytest.raises(ValueError, match="no part mask"):
        kata.review_turnaround(stack(), folder, backend="cpu", part="tail")


def test_a_sheet_part_that_matches_no_character_part_is_said_so(tmp_path: Path) -> None:
    folder = parted_sheet(tmp_path / "sheet", labels=False)
    _, data = kata.review_turnaround(stack(), folder, views=["front"], backend="cpu")
    lower = next(row for row in data["views"][0]["parts"] if row["part"] == "lower")
    assert lower["iou"] == 0
    assert "no visible character part" in lower["status"]


def test_the_cli_reviews_a_turnaround(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    folder = sheet(tmp_path / "sheet", block(58, 142), block(79, 121))
    character, out = tmp_path / "slab.glb", tmp_path / "out.png"
    slab().save(character)
    data = cli_json("review", "turnaround", character, folder, out, '--views=["front"]', "--backend=cpu")
    assert out.read_bytes().startswith(PNG_MAGIC)
    assert [view["view"] for view in data["views"]] == ["front"]


def test_the_cli_reviews_parts_with_a_mapping(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    folder = parted_sheet(tmp_path / "sheet", labels=False)
    character, out = tmp_path / "stack.glb", tmp_path / "out.png"
    stack().save(character)
    data = cli_json(
        "review",
        "turnaround",
        character,
        folder,
        out,
        '--part_map={"lower": ["torso.lower"]}',
        "--part=upper",
        "--backend=cpu",
    )
    assert [part["part"] for part in data["parts"]["ranked"]] == ["upper", "lower"]


WHALE = Path(os.environ.get("KATA_TURNAROUND_DIR", "")) / "whale"


@pytest.mark.local_resource
def test_a_real_base_is_reviewed_against_the_whale_turnaround() -> None:
    base = next(r for r in kata.resources(kind="base")["resources"] if r["exists"])
    character, _ = kata.load(base["path"])
    png, data = kata.review_turnaround(character, WHALE, backend="cpu")
    assert png.startswith(PNG_MAGIC)
    assert [view["view"] for view in data["views"]] == ["front", "side", "back"]
    assert all(0 < view["iou"] < 1 and view["hotspots"] for view in data["views"])
    assert data["scale"]["sole_row_from"] == "registration"
    out = os.environ.get("KATA_REVIEW_OUT")
    if out:
        Path(out, "whale.png").write_bytes(png)
        Path(out, "whale.json").write_text(json.dumps(data, indent=1))


def plate(box: tuple[float, float, float, float], z: float, *, flip: bool = False) -> kata.Part:
    x0, x1, y0, y1 = box
    positions = [[x0, y0, z], [x1, y0, z], [x0, y1, z], [x1, y1, z]]
    return kata.Part(positions, [[0, 2, 1], [2, 3, 1]] if flip else [[0, 1, 2], [2, 1, 3]])


def framed(*, hole: bool) -> kata.Character:
    character = kata.Character().with_part("body.skin", plate((-0.3, 0.3, -0.3, 0.3), 0.0))
    cloth = [(-0.3, -0.05, -0.3, 0.3), (0.05, 0.3, -0.3, 0.3), (-0.05, 0.05, -0.3, -0.05), (-0.05, 0.05, 0.05, 0.3)]
    if not hole:
        cloth.append((-0.05, 0.05, -0.05, 0.05))
    for index, box in enumerate(cloth):
        character = character.with_part(f"dress.p{index}", plate(box, 0.01))
    return character


RULES = {
    "skin": {"covered": ["body"], "cover": ["dress.*"], "enclosed": {"reach": 0.2, "directions": 6, "behind_mm": 5}},
    "inside": {"covered": ["dress.*"], "back_faces": True},
}


def test_exposure_finds_skin_in_a_gap_and_the_inside_of_a_garment() -> None:
    options: dict[str, Any] = {"views": ["front"], "size": (256, 256), "backend": "cpu", "rules": RULES}
    _, open_gap = kata.review_exposure(framed(hole=True), **options)
    _, closed = kata.review_exposure(framed(hole=False), **options)
    gap = open_gap["views"][0]["rules"]["skin"]
    assert gap["area_mm2"] == pytest.approx(100 * 100, rel=0.1)
    assert gap["worst"][0]["part"] == "body.skin"
    assert gap["worst"][0]["point"][:2] == pytest.approx([0, 0], abs=0.01)
    assert closed["views"][0]["rules"]["skin"]["pixels"] == 0
    assert open_gap["views"][0]["rules"]["inside"]["pixels"] == 0
    flipped = framed(hole=False).with_part("dress.p0", plate((-0.3, -0.05, -0.3, 0.3), 0.01, flip=True))
    _, data = kata.review_exposure(flipped, **options)
    assert data["views"][0]["rules"]["inside"]["parts"].keys() == {"dress.p0"}


def test_the_default_review_includes_back_views() -> None:
    views = json.loads(Path("assets/review.json").read_text())["views"]
    recipes = kata.default_recipes()["recipes"]
    assert {"head_yaw_180", "head_yaw_p135", "head_yaw_n135"} <= set(views)
    assert all(recipes[name]["direction"][2] < 0 for name in views if name.endswith(("180", "135")))


@pytest.mark.local_resource
def test_exposure_finds_the_back_armhole_of_the_whale_garment(tmp_path: Path) -> None:
    character, _ = kata.load(Path(os.environ["KATA_LOCAL_GARMENT_WHALE"]))
    png, data = kata.review_exposure(character, views=["back", "yaw_p135", "yaw_n135"], backend="cpu")
    (tmp_path / "whale.png").write_bytes(png)
    skin = {view["view"]: view["rules"]["skin_under_garment"] for view in data["views"]}
    assert skin["back"]["area_mm2"] > 500
    assert any(cluster["part"] == "body.skin" and cluster["point"][1] > 1.0 for cluster in skin["back"]["worst"])
