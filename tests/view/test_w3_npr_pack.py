"""End-to-end Python schema and GPU tests for W3-V1 commercial anime NPR viewport features."""

from __future__ import annotations

import math

import numpy as np
import pytest

import kata
from kata import Geometry, Image
from kata.algorithms import shading


def _quad(
    xs: tuple[float, float],
    ys: tuple[float, float] = (-0.5, 0.5),
    z: float = 0.0,
    *,
    flip: bool = False,
) -> Geometry:
    x0, x1 = xs
    y0, y1 = ys
    pts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32)
    corners = [0, 3, 2, 1] if flip else [0, 1, 2, 3]
    uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    if flip:
        uvs = uvs[[0, 3, 2, 1]]
    return Geometry.polygons(pts, corners, sizes=4).replace(corner={"uv": uvs})


def _uv_sphere(radius: float = 0.45, segs: int = 32, rings: int = 16) -> Geometry:
    pts: list[list[float]] = []
    normals: list[list[float]] = []
    uvs: list[list[float]] = []
    for r in range(rings + 1):
        v = r / rings
        phi = math.pi * v
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(segs + 1):
            u = s / segs
            theta = 2.0 * math.pi * u
            st, ct = math.sin(theta), math.cos(theta)
            n = [sp * ct, cp, sp * st]
            normals.append(n)
            pts.append([n[0] * radius, n[1] * radius, n[2] * radius])
            uvs.append([u, v])
    stride = segs + 1
    corners: list[int] = []
    sizes: list[int] = []
    corner_normals: list[list[float]] = []
    corner_uvs: list[list[float]] = []
    for r in range(rings):
        for s in range(segs):
            a = r * stride + s
            b = a + stride
            for tri in ((a, a + 1, b), (a + 1, b + 1, b)):
                corners.extend(tri)
                sizes.append(3)
                for idx in tri:
                    corner_normals.append(normals[idx])
                    corner_uvs.append(uvs[idx])
    return Geometry.polygons(np.asarray(pts, dtype=np.float32), corners, sizes=sizes).replace(
        corner={
            "normal": np.asarray(corner_normals, dtype=np.float32),
            "uv": np.asarray(corner_uvs, dtype=np.float32),
        }
    )


def _curved_v_strip(rows: int = 24) -> Geometry:
    pts: list[list[float]] = []
    normals: list[list[float]] = []
    uvs: list[list[float]] = []
    for r in range(rows + 1):
        t = r / rows
        angle = (t - 0.5) * 1.4
        n = [0.0, math.sin(angle), math.cos(angle)]
        for u, x in ((0.0, -0.5), (1.0, 0.5)):
            pts.append([x, math.sin(angle), math.cos(angle) - 1.0])
            normals.append(n)
            uvs.append([u, 1.0 - t])
    corners: list[int] = []
    sizes: list[int] = []
    corner_normals: list[list[float]] = []
    corner_uvs: list[list[float]] = []
    for r in range(rows):
        i0 = r * 2
        for tri in ((i0, i0 + 1, i0 + 2), (i0 + 2, i0 + 1, i0 + 3)):
            corners.extend(tri)
            sizes.append(3)
            for idx in tri:
                corner_normals.append(normals[idx])
                corner_uvs.append(uvs[idx])
    return Geometry.polygons(np.asarray(pts, dtype=np.float32), corners, sizes=sizes).replace(
        corner={
            "normal": np.asarray(corner_normals, dtype=np.float32),
            "uv": np.asarray(corner_uvs, dtype=np.float32),
        }
    )


def test_material_set_accepts_w3_npr_pack_fields() -> None:
    mat = shading.material_set(
        open_pbr={"base_color": [0.95, 0.85, 0.8]},
        kata_toon={
            "outline": {
                "mode": "hull",
                "unit": "world_mm",
                "width": 2.0,
                "min_width_px": 1.0,
                "max_width_px": 3.5,
                "color": [0.35, 0.25, 0.25],
                "base_color_mix": 0.6,
                "lighting_mix": 0.4,
            },
            "specular_band": {
                "strength": 0.8,
                "width": 0.08,
                "sharpness": 1.0,
                "tangent_axis": "v",
                "shadow_gain": 0.25,
                "view_pitch_clamp": 0.7,
            },
        },
        draw={
            "receive_shadow": {"layer": 0, "weight": 0.85, "radius": 1.5, "bias": 0.5, "mode": "ramp"},
            "stencil": {
                "passes": {
                    "overlay": {
                        "enabled": True,
                        "ref": 1,
                        "compare": "equal",
                        "depth_compare": "greater",
                        "cull": "back",
                        "blend_mode": "alpha",
                        "opacity": 0.55,
                    }
                }
            },
        },
    )
    assert mat.value["kata_toon"]["outline"]["min_width_px"] == pytest.approx(1.0)
    assert mat.value["kata_toon"]["outline"]["max_width_px"] == pytest.approx(3.5)
    assert mat.value["kata_toon"]["outline"]["base_color_mix"] == pytest.approx(0.6)
    assert mat.value["kata_toon"]["specular_band"]["tangent_axis"] == "v"
    assert mat.value["kata_toon"]["specular_band"]["shadow_gain"] == pytest.approx(0.25)
    assert mat.value["kata_toon"]["specular_band"]["view_pitch_clamp"] == pytest.approx(0.7)
    assert mat.value["draw"]["receive_shadow"]["mode"] == "ramp"
    assert mat.value["draw"]["stencil"]["passes"]["overlay"]["depth_compare"] == "greater"
    assert mat.value["draw"]["stencil"]["passes"]["overlay"]["cull"] == "back"
    assert mat.value["draw"]["stencil"]["passes"]["overlay"]["blend_mode"] == "alpha"


@pytest.mark.parametrize(
    ("section", "payload", "match"),
    [
        ("kata_toon", {"outline": {"min_width_px": -1.0}}, "min_width_px"),
        ("kata_toon", {"outline": {"max_width_px": -0.5}}, "max_width_px"),
        ("kata_toon", {"outline": {"min_width_px": 4.0, "max_width_px": 2.0}}, "min_width_px"),
        ("kata_toon", {"outline": {"base_color_mix": 1.5}}, "base_color_mix"),
        ("kata_toon", {"outline": {"base_color_mix": -0.1}}, "base_color_mix"),
        ("kata_toon", {"specular_band": {"tangent_axis": "w"}}, "tangent_axis"),
        ("kata_toon", {"specular_band": {"tangent_axis": 1}}, "tangent_axis"),
        ("kata_toon", {"specular_band": {"shadow_gain": -0.1}}, "shadow_gain"),
        ("kata_toon", {"specular_band": {"shadow_gain": True}}, "shadow_gain"),
        ("kata_toon", {"specular_band": {"view_pitch_clamp": -0.1}}, "view_pitch_clamp"),
        ("kata_toon", {"specular_band": {"view_pitch_clamp": 1.2}}, "view_pitch_clamp"),
        ("draw", {"receive_shadow": {"mode": "multiply"}}, "mode"),
        ("draw", {"stencil": {"passes": {"overlay": {"depth_compare": "bad"}}}}, "depth_compare"),
        ("draw", {"stencil": {"passes": {"overlay": {"cull": "both"}}}}, "cull"),
        ("draw", {"stencil": {"passes": {"overlay": {"blend_mode": "screen"}}}}, "blend_mode"),
    ],
)
def test_material_set_rejects_invalid_w3_fields(section: str, payload: dict[str, object], match: str) -> None:
    kwargs = {section: payload}
    with pytest.raises(ValueError, match=match):
        shading.material_set(**kwargs)


@pytest.mark.gpu
def test_specular_band_v_axis_shadow_gain_and_pitch_clamp_end_to_end() -> None:
    strip, _ = shading.assign_material(_curved_v_strip(24), material="material/strip")
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}
    light = {
        "lights": [{"frame": "world", "direction": [0.0, 0.0, 1.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    frames = {"world": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}

    def render_axis(axis: str) -> np.ndarray:
        mat = shading.material_set(
            open_pbr={"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0},
            kata_toon={
                "specular_band": {
                    "strength": 1.0,
                    "width": 0.06,
                    "sharpness": 1.0,
                    "tangent_axis": axis,
                }
            },
        )
        pic = kata.render(
            {"strip": strip, "material/strip": mat},
            cam,
            look={"shader": "debug.anisotropy", "lighting": light, "frames": frames, "msaa": False},
            size=(64, 64),
        )
        assert not pic.report.value["losses"]
        return pic.images["color"].pixels[:, 32, 0].astype(int)

    col_u = render_axis("u")
    col_v = render_axis("v")
    assert int((col_u > 180).sum()) > int((col_v > 180).sum()) + 15
    assert int(col_v[4]) < 20
    assert int(col_v[59]) < 20


@pytest.mark.gpu
def test_stencil_occlusion_only_overlay_has_zero_rear_bleed() -> None:
    occ, _ = shading.assign_material(_quad((-1.0, 0.0), (-0.8, 0.8), z=0.5), material="material/occ")
    inner, _ = shading.assign_material(_quad((-0.8, 0.8), (-0.6, 0.6), z=0.0), material="material/inner")
    rear, _ = shading.assign_material(_quad((-1.0, 1.0), (-0.8, 0.8), z=-0.5, flip=True), material="material/occ")
    mat_occ = shading.material_set(
        open_pbr={"base_color": [0.8, 0.2, 0.2], "specular_weight": 0.0},
        draw={"double_sided": True, "stencil": {"ref": 1, "compare": "always", "pass_op": "replace"}},
    )
    mat_inner = shading.material_set(
        open_pbr={"base_color": [0.1, 0.9, 0.2], "specular_weight": 0.0},
        draw={
            "double_sided": True,
            "stencil": {
                "passes": {
                    "overlay": {
                        "enabled": True,
                        "ref": 1,
                        "compare": "equal",
                        "depth_compare": "greater",
                        "cull": "back",
                        "opacity": 0.5,
                    }
                }
            },
        },
    )
    values = {"occ": occ, "inner": inner, "rear": rear, "material/occ": mat_occ, "material/inner": mat_inner}
    light = {
        "lights": [{"frame": "camera", "direction": [0.0, 0.0, 1.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    front = kata.render(
        values,
        {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 2.0},
        look={"shader": "hybrid", "lighting": light, "msaa": False},
        size=(32, 32),
    )
    rear_view = kata.render(
        values,
        {"position": [0.0, 0.0, -3.0], "look_at": [0.0, 0.0, 0.0], "height": 2.0},
        look={"shader": "hybrid", "lighting": light, "msaa": False},
        size=(32, 32),
    )
    assert not front.report.value["losses"]
    # Front occluded left blends green + red; unoccluded right is pure green.
    occ_px = front.images["color"].pixels[16, 10, :3].astype(int)
    unocc_px = front.images["color"].pixels[16, 22, :3].astype(int)
    assert occ_px[0] > 150
    assert occ_px[1] > 160
    assert unocc_px[1] > 230
    assert unocc_px[0] < 100
    # Rear view has zero green bleed through the back of the head.
    rear_px = rear_view.images["color"].pixels[16, 16, :3].astype(int)
    assert rear_px[0] > 210
    assert rear_px[1] < 130


@pytest.mark.gpu
def test_outline_clamp_albedo_mix_and_ramp_cast_shadow_end_to_end() -> None:
    sphere, _ = shading.assign_material(_uv_sphere(0.45), material="material/sphere")
    caster, _ = shading.assign_material(_quad((-0.6, 0.6), (0.1, 0.6), z=0.8), material="material/caster")
    lut = np.zeros((1, 64, 4), dtype=np.uint8)
    for x in range(64):
        t = x / 63.0
        lut[0, x] = [round(230 + 25 * t), round(95 + 160 * t), round(55 + 200 * t), 255]
    mat_caster = shading.material_set(
        open_pbr={"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
        draw={"cast_shadow": [0]},
    )
    mat_sphere = shading.material_set(
        open_pbr={"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
        kata_toon={
            "gi_equalization": 0.0,
            "ramp_texture": {"image": "image/warm_lut"},
            "outline": {
                "mode": "hull",
                "unit": "world_mm",
                "width": 50.0,
                "min_width_px": 1.5,
                "max_width_px": 3.0,
                "color": [0.5, 0.5, 0.5],
                "base_color_mix": 0.8,
                "lighting_mix": 0.0,
            },
        },
        draw={
            "cast_shadow": False,
            "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.0, "bias": 0.25, "mode": "ramp"},
        },
    )
    values = {
        "sphere": sphere,
        "caster": caster,
        "material/sphere": mat_sphere,
        "material/caster": mat_caster,
        "image/warm_lut": Image(lut, "srgb"),
    }
    light = {
        "lights": [{"frame": "world", "direction": [0.0, 0.35, 0.9367], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    frames = {"world": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    pic = kata.render(
        values,
        {"position": [0.0, -0.1, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.4},
        look={
            "shader": "hybrid",
            "lighting": light,
            "frames": frames,
            "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]},
            "msaa": False,
        },
        size=(64, 64),
    )
    assert not pic.report.value["losses"]
    # Cast shadow on sphere carries warm orange LUT hue (R > G > B).
    sphere_idx = list(pic.shown).index("sphere")
    col_ids = pic.images["id"].pixels[:, 32, 0]
    col_rgb = pic.images["color"].pixels[:, 32, :3].astype(int)
    shadow_rows = [y for y in range(16, 52) if col_ids[y] == sphere_idx and col_rgb[y, 2] < 180]
    assert shadow_rows, "expected cast shadow on visible front of sphere"
    px = col_rgb[shadow_rows[0]]
    assert px[0] > px[1] + 50
    assert px[1] > px[2] + 20


@pytest.mark.gpu
def test_shared_sampler_pool_20_textures_and_present_tone_map_end_to_end() -> None:
    quad, _ = shading.assign_material(_quad((-1.0, 0.0)), material="material/hdr2")
    quad2, _ = shading.assign_material(_quad((0.0, 1.0)), material="material/hdr6")
    tex_keys = [f"image/t{i:02d}" for i in range(21)]
    images: dict[str, Image] = {key: Image(np.full((2, 2, 4), 200, dtype=np.uint8), "linear") for key in tex_keys}
    mat_heavy = shading.material_set(
        open_pbr={
            "base_color": {"image": "image/t00"},
            "specular_roughness": {"image": "image/t01"},
            "base_metalness": {"image": "image/t02"},
            "geometry_normal": {"image": "image/t03"},
            "emission_color": {"image": "image/t04"},
            "emission_luminance": 2.0,
        },
        kata_toon={
            "shade_color": {"image": "image/t05"},
            "mid_color": {"image": "image/t06"},
            "ramp_id": {"image": "image/t07"},
            "ramp_texture": {"image": "image/t08"},
            "occlusion": {"image": "image/t09"},
            "occlusion_shadow_bias": {"image": "image/t10"},
            "shading_shift": {"image": "image/t11"},
            "matcap": {"image": "image/t12"},
            "matcap_mask": {"image": "image/t13"},
            "rim": {"color": {"image": "image/t14"}},
            "outline": {
                "mode": "hull",
                "width": 1.0,
                "width_texture": {"image": "image/t15"},
                "color": {"image": "image/t16"},
            },
            "shadow_threshold": {"image": "image/t17"},
            "shadow_threshold_mask": {"image": "image/t18"},
            "specular_band": {
                "strength": {"image": "image/t19"},
                "color": {"image": "image/t20"},
            },
        },
    )
    mat_hdr6 = shading.material_set(
        open_pbr={"base_color": [0.0, 0.0, 0.0], "emission_color": [1.0, 0.85, 0.7], "emission_luminance": 6.0}
    )
    values = {"q1": quad, "q2": quad2, "material/hdr2": mat_heavy, "material/hdr6": mat_hdr6, **images}
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.5}

    none_pic = kata.render(
        values, cam, look={"shader": "hybrid", "present": {"tone_map": "none"}, "msaa": False}, size=(32, 16)
    )
    assert not none_pic.report.value["losses"]
    assert "present" in none_pic.images
    assert int(none_pic.images["present"].pixels[8, 8, 0]) == 255
    assert int(none_pic.images["present"].pixels[8, 24, 0]) == 255

    for mode in ("aces", "neutral", "reinhard"):
        p1 = kata.render(
            values, cam, look={"shader": "hybrid", "present": {"tone_map": mode}, "msaa": False}, size=(32, 16)
        )
        p2 = kata.render(
            values, cam, look={"shader": "hybrid", "present": {"tone_map": mode}, "msaa": False}, size=(32, 16)
        )
        assert np.array_equal(p1.images["present"].pixels, p2.images["present"].pixels)
        assert p1.look.value["present"]["tone_map"] == mode
        lo = int(p1.images["present"].pixels[8, 8, 0])
        hi = int(p1.images["present"].pixels[8, 24, 0])
        assert lo > 180
        assert hi > lo

    with pytest.raises(ValueError, match="tone_map"):
        kata.render(values, cam, look={"present": {"tone_map": "filmic"}}, size=(16, 16))


@pytest.mark.gpu
def test_ramp_cast_shadow_hard_cel_step_sdf_and_wide_rows() -> None:
    recv, _ = shading.assign_material(_quad((-1.0, 1.0), (0.0, 1.0), z=0.0), material="material/recv")
    caster, _ = shading.assign_material(_quad((-0.25, 0.25), (0.6, 1.6), z=0.5), material="material/caster")
    sdf_img = Image(np.full((2, 2, 4), 255, dtype=np.uint8), "linear")
    shade = [0.1, 0.2, 0.6]
    mat_caster = shading.material_set(
        open_pbr={"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
        draw={"cast_shadow": [0]},
    )
    cam = {"position": [0.0, 0.5, 3.0], "look_at": [0.0, 0.5, 0.0], "height": 1.2}
    light = {
        "lights": [{"frame": "world", "direction": [0.0, 0.6, 0.8], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    frames = {"world": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}

    cases: list[tuple[str, str, bool, dict[str, object]]] = [
        (
            "hybrid_hard_cel_no_msaa",
            "hybrid",
            False,
            {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0},
        ),
        (
            "hybrid_hard_cel_msaa",
            "hybrid",
            True,
            {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0},
        ),
        (
            "cel_hard_cel",
            "cel",
            False,
            {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0},
        ),
        (
            "zero_span_step_ramp",
            "hybrid",
            False,
            {
                "shade_color": shade,
                "gi_equalization": 0.0,
                "ramp": {
                    "interpolation": "step",
                    "stops": [{"at": 0.0, "color": "shade"}, {"at": 0.0, "color": "base"}],
                },
            },
        ),
        (
            "sdf_hard_cel",
            "hybrid",
            False,
            {
                "shade_color": shade,
                "shading_toony": 1.0,
                "gi_equalization": 0.0,
                "reference_frame": "world",
                "shadow_threshold": {"image": "image/sdf"},
                "shadow_transition": {"width": 0.08},
            },
        ),
        (
            "wide_regional_row",
            "hybrid",
            False,
            {
                "shade_color": shade,
                "gi_equalization": 0.0,
                "ramp_id": 1,
                "ramp": {
                    "stops": [{"at": -0.05, "color": "shade"}, {"at": 0.05, "color": "base"}],
                    "rows": {"1": {"stops": [{"at": -0.5, "color": "shade"}, {"at": 0.5, "color": "base"}]}},
                },
            },
        ),
    ]

    for label, shader, msaa, toon_cfg in cases:
        mat_recv = shading.material_set(
            open_pbr={"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            kata_toon=toon_cfg,
            draw={
                "cast_shadow": False,
                "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.0, "bias": 0.25, "mode": "ramp"},
            },
        )
        pic = kata.render(
            {
                "recv": recv,
                "caster": caster,
                "material/recv": mat_recv,
                "material/caster": mat_caster,
                "image/sdf": sdf_img,
            },
            cam,
            look={
                "shader": shader,
                "lighting": light,
                "frames": frames,
                "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]},
                "msaa": msaa,
            },
            size=(32, 32),
        )
        assert not pic.report.value["losses"], f"{label}: {pic.report.value['losses']}"
        # sRGB([0.1, 0.2, 0.6]) == [89, 124, 203].
        px = pic.images["color"].pixels[18, 16, :3].astype(int)
        lit = pic.images["color"].pixels[18, 4, :3].astype(int)
        assert np.all(np.abs(px - np.array([89, 124, 203])) <= 2), (
            f"{label}: expected full shade [89, 124, 203], got {px.tolist()}"
        )
        assert np.all(lit >= 253), f"{label}: expected lit white, got {lit.tolist()}"


@pytest.mark.gpu
def test_ramp_cast_shadow_penumbra_monotonic_under_msaa() -> None:
    recv, _ = shading.assign_material(_quad((-1.0, 1.0), (0.0, 1.0), z=0.0), material="material/recv")
    caster, _ = shading.assign_material(_quad((-0.25, 0.25), (0.6, 1.6), z=0.5), material="material/caster")
    shade = [0.1, 0.2, 0.6]
    mat_caster = shading.material_set(
        open_pbr={"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
        draw={"cast_shadow": [0]},
    )
    cam = {"position": [0.0, 0.5, 3.0], "look_at": [0.0, 0.5, 0.0], "height": 1.2}
    light = {
        "lights": [{"frame": "world", "direction": [0.0, 0.6, 0.8], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    frames = {"world": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    step_zero = {
        "shade_color": shade,
        "gi_equalization": 0.0,
        "ramp": {"interpolation": "step", "stops": [{"at": 0.0, "color": "shade"}, {"at": 0.0, "color": "base"}]},
    }
    cases: list[tuple[str, str, float, dict[str, object]]] = [
        ("hybrid_toony1_r25", "hybrid", 2.5, {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ("hybrid_toony1_r15", "hybrid", 1.5, {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ("cel_toony09_r25", "cel", 2.5, {"shade_color": shade, "shading_toony": 0.9, "gi_equalization": 0.0}),
        ("cel_toony09_r15", "cel", 1.5, {"shade_color": shade, "shading_toony": 0.9, "gi_equalization": 0.0}),
        ("cel_toony1_r25", "cel", 2.5, {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ("cel_toony1_r15", "cel", 1.5, {"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ("step_zero_r25", "hybrid", 2.5, step_zero),
        ("step_zero_r15", "hybrid", 1.5, step_zero),
    ]

    def max_rebound(seq: np.ndarray) -> int:
        min_seen = int(seq[0])
        rebound = 0
        for v in seq:
            iv = int(v)
            if iv < min_seen:
                min_seen = iv
            else:
                rebound = max(rebound, iv - min_seen)
        return rebound

    for label, shader, radius, toon_cfg in cases:
        mat_recv = shading.material_set(
            open_pbr={"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            kata_toon=toon_cfg,
            draw={
                "cast_shadow": False,
                "receive_shadow": {"layer": 0, "weight": 1.0, "radius": radius, "bias": 0.25, "mode": "ramp"},
            },
        )
        pic = kata.render(
            {"recv": recv, "caster": caster, "material/recv": mat_recv, "material/caster": mat_caster},
            cam,
            look={
                "shader": shader,
                "lighting": light,
                "frames": frames,
                "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]},
                "msaa": True,
            },
            size=(128, 128),
        )
        assert not pic.report.value["losses"], f"{label}: {pic.report.value['losses']}"
        rgb = pic.images["color"].pixels[:, :, :3]
        reb = (
            max_rebound(rgb[72, 20:64, 0]),
            max_rebound(rgb[72, 108:64:-1, 0]),
            max_rebound(rgb[110:72:-1, 64, 0]),
        )
        assert reb == (0, 0, 0), f"{label}: non-monotonic penumbra halo rebound {reb}"
        core = rgb[72, 64].astype(int)
        lit = rgb[72, 20].astype(int)
        assert np.all(np.abs(core - np.array([89, 124, 203])) <= 2), f"{label}: core={core.tolist()}"
        assert np.all(lit >= 253), f"{label}: lit={lit.tolist()}"


@pytest.mark.gpu
def test_ramp_self_shadowing_sphere_zero_lit_stipple_under_msaa() -> None:
    sphere, _ = shading.assign_material(_uv_sphere(0.45, segs=32, rings=16), material="material/sphere")
    shade = [0.1, 0.2, 0.6]
    cam = {"position": [0.0, -0.1, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.4}
    light_dir = np.array([0.0, 0.35, 0.9367], dtype=np.float32)
    light_dir = light_dir / np.linalg.norm(light_dir)
    light = {
        "lights": [{"frame": "world", "direction": light_dir.tolist(), "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    frames = {"world": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}

    for shader, toony in (("hybrid", 1.0), ("cel", 0.9), ("cel", 1.0)):
        mat = shading.material_set(
            open_pbr={"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            kata_toon={"shade_color": shade, "shading_toony": toony, "gi_equalization": 0.0},
            draw={
                "cast_shadow": [0],
                "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.5, "bias": 0.25, "mode": "ramp"},
            },
        )
        pic = kata.render(
            {"sphere": sphere, "material/sphere": mat},
            cam,
            look={
                "shader": shader,
                "lighting": light,
                "frames": frames,
                "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]},
                "msaa": True,
            },
            size=(128, 128),
        )
        assert not pic.report.value["losses"]
        ids = pic.images["id"].pixels[:, :, 0]
        interior = ids >= 0
        interior[1:-1, 1:-1] &= (
            (ids[:-2, 1:-1] >= 0) & (ids[2:, 1:-1] >= 0) & (ids[1:-1, :-2] >= 0) & (ids[1:-1, 2:] >= 0)
        )
        interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
        ndl = np.sum(pic.images["normal"].pixels * light_dir[None, None, :], axis=-1)
        lit_mask = interior & (ndl > 0.25)
        assert int(lit_mask.sum()) > 3000
        corrupted = int((lit_mask & (pic.images["color"].pixels[:, :, 0] < 250)).sum())
        assert corrupted == 0, f"{shader} toony={toony}: {corrupted} stippled front-lit pixels"


@pytest.mark.gpu
def test_present_tone_map_saturates_positive_infinity_to_white() -> None:
    quad, _ = shading.assign_material(_quad((-1.0, 1.0)), material="material/inf")
    mat = shading.material_set(
        open_pbr={"base_color": [0.0, 0.0, 0.0], "emission_color": [1.0, 1.0, 1.0], "emission_luminance": 100.0}
    )
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}
    for mode in ("none", "aces", "neutral", "reinhard"):
        pic = kata.render(
            {"q": quad, "material/inf": mat},
            cam,
            look={"shader": "hybrid", "present": {"exposure": 130.0, "tone_map": mode}, "msaa": False},
            size=(16, 16),
        )
        px = pic.images["present"].pixels[8, 8, :3].tolist()
        assert px == [255, 255, 255], f"{mode} +Inf overflow must saturate to white, got {px}"
