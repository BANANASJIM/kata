"""Tests for W2-06 NPR shading schema/rendering, backface diagnostics, and skin-weight visualizers."""

from __future__ import annotations

import math

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Image
from kata.algorithms import shading


def _panel(x0: float, x1: float, *, flipped: bool = False, inv_shading: bool = False) -> Geometry:
    pts = np.array(
        [[x0, -0.5, 0.0], [x1, -0.5, 0.0], [x1, 0.5, 0.0], [x0, 0.5, 0.0]],
        dtype=np.float32,
    )
    corners = [0, 3, 2, 1] if flipped else [0, 1, 2, 3]
    geom = Geometry.polygons(pts, corners, sizes=4).replace(
        corner={"uv": np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)}
    )
    if inv_shading:
        geom = geom.replace(corner={"shading_normal": np.array([[0.0, 0.0, -1.0]] * 4, dtype=np.float32)})
    return geom


def _skinned_split_mesh() -> Geometry:
    # Two adjacent quads (left and right) with distinct skinning properties.
    pts = np.array(
        [
            [-1.0, -0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
            [-1.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [1.0, -0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    geom = Geometry.polygons(pts, [0, 1, 2, 3, 4, 5, 6, 7], sizes=[4, 4])
    # Left quad (verts 0..3): 1 influence on joint 0, sum = 1.0.
    # Right quad (verts 4..7): 5 influences (>4 overflow!), duplicate joint 1 columns summing to 0.7 > joint 2's 0.4,
    # total sum = 1.4.
    skin_joint = np.array(
        [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [1, 1, 2, 3, 4],
            [1, 1, 2, 3, 4],
            [1, 1, 2, 3, 4],
            [1, 1, 2, 3, 4],
        ],
        dtype=np.uint16,
    )
    skin_weight = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.35, 0.35, 0.4, 0.15, 0.15],
            [0.35, 0.35, 0.4, 0.15, 0.15],
            [0.35, 0.35, 0.4, 0.15, 0.15],
            [0.35, 0.35, 0.4, 0.15, 0.15],
        ],
        dtype=np.float32,
    )
    return geom.replace(
        point={"skin_joint": skin_joint, "skin_weight": skin_weight},
        whole={"joints": ("root", "spine", "chest", "neck", "head")},
    )


def test_material_set_accepts_full_npr_pack() -> None:
    mat = shading.material_set(
        open_pbr={"base_color": [0.9, 0.8, 0.75], "specular_weight": 0.0},
        kata_toon={
            "shade_color": [0.5, 0.35, 0.45],
            "mid_color": [0.75, 0.55, 0.52],
            "ramp_id": {"image": "image/ramp_id", "component": "r"},
            "ramp_texture": {"image": "image/ramp_lut"},
            "ramp_row_count": 4,
            "ramp": {
                "stops": [
                    {"at": -0.2, "color": {"multiply": [0.6, 0.5, 0.7]}, "cool": "shade"},
                    {"at": 0.0, "color": "mid"},
                    {"at": 0.2, "color": "base"},
                ],
                "interpolation": "smooth",
                "rows": {
                    "1": {
                        "stops": [
                            {"at": -0.1, "color": [0.2, 0.3, 0.5]},
                            {"at": 0.1, "color": {"multiply": [1.0, 0.9, 0.8]}},
                        ],
                        "interpolation": "step",
                    }
                },
            },
            "occlusion": {"image": "image/ao", "component": "r", "scale": 1.0, "offset": 0.0},
            "occlusion_shadow_bias": 0.45,
            "rim": {
                "color": [1.0, 0.95, 0.85],
                "lighting_mix": 0.5,
                "fresnel_power": 4.0,
                "lift": 0.0,
                "depth_width_px": 1.5,
                "depth_threshold": 0.015,
            },
            "matcap": {"image": "image/mc"},
            "matcap_mask": {"image": "image/mc_mask", "component": "g"},
            "matcap_blend": "multiply",
            "specular_band": {
                "strength": 0.8,
                "width": 0.12,
                "shift": -0.1,
                "color": [1.0, 0.98, 0.95],
                "sharpness": 0.85,
                "secondary_strength": 0.4,
                "secondary_width": 0.25,
                "secondary_shift": 0.2,
                "secondary_color": [0.85, 0.7, 1.0],
                "secondary_sharpness": 0.3,
            },
        },
    )
    toon = mat.value["kata_toon"]
    assert toon["matcap_blend"] == "multiply"
    assert toon["ramp_row_count"] == 4
    assert toon["rim"]["depth_width_px"] == pytest.approx(1.5)
    assert toon["specular_band"]["secondary_strength"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("kata_toon", "match"),
    [
        ({"matcap_blend": "overlay"}, "matcap_blend"),
        ({"matcap_blend": True}, "matcap_blend"),
        ({"matcap_blend": 1}, "matcap_blend"),
        ({"matcap_mask": True}, "matcap_mask"),
        ({"matcap_mask": -0.1}, "matcap_mask"),
        ({"matcap_mask": 1.2}, "matcap_mask"),
        ({"matcap_mask": math.nan}, "matcap_mask"),
        ({"matcap_mask": math.inf}, "matcap_mask"),
        ({"matcap_mask": {"image": "bad/slot"}}, "image/<name>"),
        ({"matcap_mask": {"image": "image/m", "typo": 1}}, "unknown keys"),
        ({"occlusion": False}, "occlusion"),
        ({"occlusion": -0.01}, "occlusion"),
        ({"occlusion": 1.5}, "occlusion"),
        ({"occlusion": math.nan}, "occlusion"),
        ({"occlusion_shadow_bias": True}, "occlusion_shadow_bias"),
        ({"occlusion_shadow_bias": -0.2}, "occlusion_shadow_bias"),
        ({"occlusion_shadow_bias": math.nan}, "occlusion_shadow_bias"),
        ({"occlusion_shadow_bias": math.inf}, "occlusion_shadow_bias"),
        ({"mid_color": [1.0, 0.5]}, "mid_color"),
        ({"mid_color": [1.0, True, 0.0]}, "mid_color"),
        ({"mid_color": [1.0, math.nan, 0.0]}, "mid_color"),
        ({"mid_color": [1.2, 0.0, 0.0]}, "mid_color"),
        ({"mid_color": {"image": "not_image"}}, "image/<name>"),
        ({"ramp_id": True}, "ramp_id"),
        ({"ramp_id": -1}, "ramp_id"),
        ({"ramp_id": 2**32}, "ramp_id"),
        ({"ramp_id": 1.5}, "ramp_id"),
        ({"ramp_id": {"image": "image/id", "component": "q"}}, "component"),
        ({"ramp_row_count": 0}, "ramp_row_count"),
        ({"ramp_row_count": -2}, "ramp_row_count"),
        ({"ramp_row_count": 2**32}, "ramp_row_count"),
        ({"ramp_row_count": True}, "ramp_row_count"),
        ({"ramp_row_count": 2.5}, "ramp_row_count"),
        ({"ramp_texture": "image/lut"}, "ramp_texture"),
        ({"ramp_texture": [0.5, 0.5, 0.5]}, "ramp_texture"),
        ({"ramp_texture": {"image": "bad"}}, "image/<name>"),
        ({"rim": {"depth_width_px": -1.0}}, r"kata_toon\.rim\.depth_width_px"),
        ({"rim": {"depth_width_px": True}}, r"kata_toon\.rim\.depth_width_px"),
        ({"rim": {"depth_width_px": math.nan}}, r"kata_toon\.rim\.depth_width_px"),
        ({"rim": {"depth_threshold": -0.01}}, r"kata_toon\.rim\.depth_threshold"),
        ({"rim": {"depth_threshold": math.inf}}, r"kata_toon\.rim\.depth_threshold"),
        ({"ramp": "linear"}, "kata_toon.ramp"),
        ({"ramp": {"stops": [{"at": 0.0, "color": "base"}]}}, "at least 2"),
        ({"ramp": {"stops": [{"at": math.nan, "color": "base"}, {"at": 0.1, "color": "shade"}]}}, "at"),
        ({"ramp": {"stops": [{"at": True, "color": "base"}, {"at": 0.1, "color": "shade"}]}}, "at"),
        ({"ramp": {"stops": [{"at": 0.0, "color": "unknown"}, {"at": 0.1, "color": "base"}]}}, "color"),
        (
            {"ramp": {"stops": [{"at": 0.0, "color": {"multiply": [1.5, 0, 0]}}, {"at": 0.1, "color": "base"}]}},
            "multiply",
        ),
        ({"ramp": {"stops": [{"at": 0.0, "color": {"add": [1, 0, 0]}}, {"at": 0.1, "color": "base"}]}}, "unknown keys"),
        (
            {"ramp": {"interpolation": "cubic", "stops": [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]}},
            "interpolation",
        ),
        ({"ramp": {"rows": {"bad": {"stops": [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]}}}}, "rows"),
        ({"ramp": {"rows": {"²": {"stops": [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]}}}}, "rows"),
        (
            {"ramp": {"rows": {str(2**32): {"stops": [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]}}}},
            "rows",
        ),
        ({"ramp": {"rows": {"-1": {"stops": [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]}}}}, "rows"),
        ({"specular_band": 0.5}, "specular_band"),
        ({"specular_band": {"unknown": 1.0}}, "unknown keys"),
        ({"specular_band": {"secondary_strength": -0.5}}, "secondary_strength"),
        ({"specular_band": {"secondary_strength": True}}, "secondary_strength"),
        ({"specular_band": {"secondary_strength": math.nan}}, "secondary_strength"),
        ({"specular_band": {"secondary_sharpness": 1.5}}, "secondary_sharpness"),
        ({"specular_band": {"secondary_color": [0.0, 1.0, math.nan]}}, "secondary_color"),
        ({"specular_band": {"secondary_shift": False}}, "secondary_shift"),
    ],
)
def test_material_set_rejects_invalid_npr_fields(kata_toon: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        shading.material_set(kata_toon=kata_toon)


@pytest.mark.gpu
def test_backface_shader_mode_and_single_sided_override() -> None:
    mat = shading.material_set(open_pbr={"base_color": [0.8, 0.8, 0.8]}, draw={"double_sided": False})
    front, _ = shading.assign_material(_panel(-1.5, -0.6), material="material/single")
    back, _ = shading.assign_material(_panel(-0.45, 0.45, flipped=True), material="material/single")
    inverted, _ = shading.assign_material(_panel(0.6, 1.5, inv_shading=True), material="material/single")
    values = {"front": front, "back": back, "inverted": inverted, "material/single": mat}
    cam = {"position": [0.0, 0.0, 4.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}

    pic = kata.render(values, cam, look={"shader": "backface", "msaa": False}, size=(96, 32))
    assert not pic.report.value["losses"]
    rgb = pic.images["color"].pixels[:, :, :3].astype(float)
    px_front = rgb[16, 16]
    px_back = rgb[16, 48]
    px_inv = rgb[16, 80]

    assert px_front[2] > px_front[0] * 1.4
    assert px_front[2] > px_front[1]
    assert px_back[0] > 170
    assert px_back[0] > px_back[1] * 2.0
    assert px_back[0] > px_back[2] * 2.0
    assert px_inv[0] > 180
    assert px_inv[1] > 140
    assert px_inv[2] < 95

    # Explicit cull="back" still hides the back-facing panel.
    culled = kata.render(values, cam, look={"shader": "backface", "cull": "back", "msaa": False}, size=(96, 32))
    assert bool(culled.images["mask"].pixels[16, 16]) is True
    assert bool(culled.images["mask"].pixels[16, 48]) is False


@pytest.mark.gpu
def test_virtual_skin_weight_diagnostics_count_sum_and_dominant_joint() -> None:
    rigged = _skinned_split_mesh()
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}

    # 1. weight_count: left=1 influence (dark purple), right=5 influences (>4 overflow -> bright yellow).
    pic_count = kata.render(
        {"mesh": rigged},
        cam,
        look={"shader": "attribute", "attribute": "weight_count", "range": [0, 5], "msaa": False},
        size=(64, 32),
    )
    left_c = pic_count.images["color"].pixels[16, 16, :3].astype(int)
    right_c = pic_count.images["color"].pixels[16, 48, :3].astype(int)
    assert right_c[0] > 230, f"expected bright yellow >4 overflow on right, got {right_c}"
    assert right_c[1] > 210, f"expected bright yellow >4 overflow on right, got {right_c}"
    assert left_c[0] < 100, f"expected dark low-count color on left, got {left_c}"
    assert left_c[1] < 100, f"expected dark low-count color on left, got {left_c}"

    # 2. weight_sum: left=1.0, right=1.4 (unnormalized sum stands out clearly).
    pic_sum = kata.render(
        {"mesh": rigged},
        cam,
        look={"shader": "attribute", "attribute": "weight_sum", "msaa": False},
        size=(64, 32),
    )
    left_s = pic_sum.images["color"].pixels[16, 16, :3].astype(int)
    right_s = pic_sum.images["color"].pixels[16, 48, :3].astype(int)
    assert not np.array_equal(left_s, right_s)
    assert any("1" in entry and "1.4" in entry for entry in pic_sum.report.value["defaults"])

    # 3. dominant_joint: left=joint 0, right=joint 1 (combined 0.35 + 0.35 = 0.70 > joint 2's 0.40).
    for shader in ("attribute", "polygroup"):
        pic_dom = kata.render(
            {"mesh": rigged},
            cam,
            look={"shader": shader, "attribute": "dominant_joint", "msaa": False},
            size=(64, 32),
        )
        left_d = pic_dom.images["color"].pixels[16, 16, :3].astype(int)
        right_d = pic_dom.images["color"].pixels[16, 48, :3].astype(int)
        assert int(np.abs(left_d - right_d).max()) > 40, f"{shader} dominant_joint must separate joint 0 vs 1"

    # dominant_joint is discrete: colormap/range are refused cleanly.
    with pytest.raises(ValueError, match="continuous float attribute"):
        kata.render(
            {"mesh": rigged},
            cam,
            look={"shader": "attribute", "attribute": "dominant_joint", "range": [0, 4]},
            size=(32, 16),
        )

    # Unweighted vertices map to unassigned/neutral color cleanly without error.
    unweighted = rigged.replace(point={"skin_weight": np.zeros_like(rigged.point["skin_weight"])})
    pic_zero = kata.render(
        {"mesh": unweighted},
        cam,
        look={"shader": "attribute", "attribute": "dominant_joint", "msaa": False},
        size=(32, 16),
    )
    assert bool(pic_zero.images["mask"].pixels[8, 16]) is True

    # Missing skin columns report clear error naming available columns.
    bare = _panel(-0.5, 0.5)
    with pytest.raises(ValueError, match="not found on any visible geometry"):
        kata.render({"bare": bare}, cam, look={"shader": "attribute", "attribute": "weight_count"}, size=(32, 16))


@pytest.mark.gpu
def test_end_to_end_bake_ao_and_npr_pack_render_cleanly() -> None:
    quad = _panel(-0.5, 0.5).replace(
        point={"ao": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)},
    )
    quad, _ = shading.assign_material(quad, material="material/npr")
    ramp_id_img = Image(np.array([[[0, 0, 0, 255], [1, 0, 0, 255]]], dtype=np.uint8), "linear")
    mc_img = Image(np.array([[[200, 200, 200, 255]]], dtype=np.uint8), "srgb")
    mat = shading.material_set(
        open_pbr={"base_color": [1.0, 0.2, 0.2], "specular_weight": 0.0},
        kata_toon={
            "shade_color": [0.1, 0.1, 0.9],
            "mid_color": [0.2, 0.8, 0.2],
            "gi_equalization": 0.0,
            "ramp_id": {"image": "image/ramp_id"},
            "ramp": {
                "stops": [
                    {"at": -0.2, "color": {"multiply": [0.4, 0.4, 1.0]}},
                    {"at": 0.2, "color": "base"},
                ],
                "rows": {
                    "1": {
                        "stops": [
                            {"at": -0.2, "color": "shade"},
                            {"at": 0.2, "color": "base"},
                        ]
                    }
                },
            },
            "occlusion_shadow_bias": 0.6,
            "matcap": {"image": "image/mc"},
            "matcap_mask": 0.5,
            "matcap_blend": "multiply",
            "rim": {"color": [1.0, 1.0, 1.0], "depth_width_px": 2.0, "depth_threshold": 0.01},
        },
    )
    values = {"quad": quad, "material/npr": mat, "image/ramp_id": ramp_id_img, "image/mc": mc_img}
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.5}

    pic_hybrid = kata.render(values, cam, look={"shader": "hybrid", "msaa": False}, size=(48, 48))
    assert not pic_hybrid.report.value["losses"]
    assert not pic_hybrid.report.value["missing"]

    pic_ao = kata.render(values, cam, look={"shader": "debug.ao", "msaa": False}, size=(48, 48))
    assert not pic_ao.report.value["losses"]
    ao_row = pic_ao.images["color"].pixels[24, :, 0].astype(int)
    fg = np.flatnonzero(pic_ao.images["mask"].pixels[24])
    assert ao_row[fg[0]] < 50
    assert ao_row[fg[-1]] > 240
    assert ao_row[fg[0]] < ao_row[fg[len(fg) // 2]] < ao_row[fg[-1]]

    # Also verify raw invalid fields are refused directly by kata-view (Rust/Python parity).
    for bad_toon, match in (
        ({"matcap_blend": "bad"}, "matcap_blend"),
        ({"ramp_row_count": 0}, "ramp_row_count"),
        ({"ramp_id": -5}, "ramp_id"),
        ({"occlusion_shadow_bias": -1.0}, "occlusion_shadow_bias"),
        ({"ramp_texture": [0.5, 0.5, 0.5]}, "ramp_texture"),
        (
            {"ramp": {"stops": [{"at": -0.1, "color": {"multiply": [True, 0, 0]}}, {"at": 0.1, "color": "base"}]}},
            "multiply",
        ),
        (
            {"ramp": {"stops": [{"at": -0.1, "color": {"multiply": [-1, 0, 0]}}, {"at": 0.1, "color": "base"}]}},
            "multiply",
        ),
    ):
        bad_values = {**values, "material/npr": Data({"kata_toon": bad_toon})}
        with pytest.raises(ValueError, match=match):
            kata.render(bad_values, cam, look={"shader": "hybrid", "msaa": False}, size=(32, 32))


def test_dominant_joint_ignores_nan_weights() -> None:
    from kata.view.colorize import _dominant_joint  # noqa: PLC0415

    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    geom = Geometry.polygons(pts, [0, 1, 2]).replace(
        point={
            "skin_joint": np.array([[0, 1, 2], [0, 1, 2], [4, 4, 2]], dtype=np.uint16),
            "skin_weight": np.array(
                [[math.nan, 0.5, 0.0], [math.nan, math.nan, 0.0], [math.nan, 0.4, 0.3]],
                dtype=np.float32,
            ),
        },
        whole={"joints": ("j0", "j1", "j2", "j3", "j4")},
    )
    dom = _dominant_joint(geom)
    assert dom is not None
    assert dom.tolist() == [1, -1, 4]
