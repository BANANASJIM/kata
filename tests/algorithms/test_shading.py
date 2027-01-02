"""Tests for C11 shading algorithms (`kata.algorithms.shading`) and fingerprint isolation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import shading, shape, source
from kata.core.value import Geometry
from kata.kernels import materialx

if TYPE_CHECKING:
    from pathlib import Path


def _two_face_mesh() -> Geometry:
    base = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 0, 2, 3],
        face_ids=[10, 20],
    )
    return base.replace(
        face={"region/trim": [False, True], "region/main": [True, False], "region/empty": [False, False]}
    )


def test_material_from_mtlx_and_material_set_override_and_validation(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    xml = materialx.to_mtlx(
        "cloth_preset",
        {"open_pbr": {"base_color": [0.2, 0.3, 0.6], "specular_roughness": 0.65}},
    )
    preset = lib.add("preset/cloth", xml, kind="material_preset", source="test", author="test", license="MIT")
    assert kata.algorithm.find("preset/cloth", 1, lib, origin="library") is None
    with pytest.raises(kata.Refused, match="material_preset"):
        kata.spec(preset)
    with pytest.raises(kata.Refused, match="material_preset"):
        kata.spec("preset/cloth", library=lib)

    c = kata.Character(lib).apply(shading.material_from_mtlx, "material/cloth", mtlx=preset)
    mat = c["material/cloth"]
    assert isinstance(mat, kata.Data)
    assert isinstance(mat.value, Mapping)
    assert "<materialx" not in str(mat.value)
    assert mat.value["open_pbr"]["base_color"] == pytest.approx([0.2, 0.3, 0.6])

    c2 = c.apply(
        shading.material_set,
        "material/cloth",
        material="material/cloth",
        open_pbr={"specular_roughness": 0.4, "base_metalness": 0.1},
        kata_toon={"shade_color": [0.1, 0.15, 0.35], "shading_toony": 0.85},
        draw={"double_sided": True, "alpha_mode": "mask", "alpha_cutoff": 0.5},
    )
    updated = c2["material/cloth"]
    assert isinstance(updated, kata.Data)
    assert updated.value["open_pbr"]["base_color"] == pytest.approx([0.2, 0.3, 0.6])
    assert updated.value["open_pbr"]["specular_roughness"] == pytest.approx(0.4)
    assert updated.value["kata_toon"]["shading_toony"] == pytest.approx(0.85)
    assert updated.value["draw"]["double_sided"] is True
    gltf, _ = materialx.translate_to_gltf_pbr(updated.value)
    assert gltf["roughness"] == pytest.approx(0.4)

    # Frozen Data with nested normalmap sampler and 2D scale translates to plain JSON-serializable glTF PBR.
    frozen_normal = shading.material_set(
        open_pbr={
            "geometry_normal": {
                "image": "image/body_nrm",
                "sampler": {"uaddressmode": "clamp", "filtertype": "linear"},
                "scale": [0.8, 0.6],
            }
        }
    )
    gltf_nrm, _ = materialx.translate_to_gltf_pbr(frozen_normal.value)
    assert json.loads(json.dumps(gltf_nrm))["normal"] == {
        "image": "image/body_nrm",
        "sampler": {"uaddressmode": "clamp", "filtertype": "linear"},
        "scale": [0.8, 0.6],
    }

    # Creating a fresh material slot with omitted `material` or explicit `material=None` shares cache.
    fresh = c.apply(shading.material_set, "material/fresh", id="fresh", open_pbr={"base_metalness": 0.2})
    fresh_none = c.apply(
        shading.material_set, "material/fresh", id="fresh", material=None, open_pbr={"base_metalness": 0.2}
    )
    assert fresh_none.steps[-1] == fresh.steps[-1]
    assert fresh_none.receipt.recomputed == ()

    # Setting a field to None removes it.
    cleared = shading.material_set(updated, open_pbr={"base_metalness": None}, draw={"alpha_cutoff": None})
    assert "base_metalness" not in cleared.value["open_pbr"]
    assert "alpha_cutoff" not in cleared.value["draw"]

    # Reject non-mapping Data, non-slot image paths, and legacy anatomical keys.
    with pytest.raises(ValueError, match="mapping"):
        shading.material_set(kata.Data("not-a-dict"), open_pbr={"base_metalness": 0.2})
    with pytest.raises(ValueError, match="image/<name>"):
        shading.material_set(open_pbr={"base_color": {"image": "textures/albedo.png"}})
    with pytest.raises(ValueError, match="kata_toon"):
        shading.material_set(kata_toon={"skin.scatter": 0.2})
    with pytest.raises(ValueError, match="draw"):
        shading.material_set(draw={"hair_occluder": True})
    with pytest.raises(ValueError, match="alpha_mode"):
        shading.material_set(draw={"alpha_mode": "invalid"})


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (0.1, TypeError, "must be a mapping"),
        ({"softness": 0.1}, ValueError, "unknown keys"),
        ({"width": "0.1"}, TypeError, "real number"),
        ({"width": True}, TypeError, "real number"),
        ({"width": None}, TypeError, "real number"),
        ({"width": math.nan}, ValueError, "finite"),
        ({"grazing_width": math.inf}, ValueError, "finite"),
        ({"width": 1e40}, ValueError, "finite in float32"),
        ({"horizontal_end": 1e40}, ValueError, "finite in float32"),
        ({"width": 0.0}, ValueError, "width must be positive"),
        ({"width": 1e-60}, ValueError, "width must be positive"),
        ({"grazing_width": -0.1}, ValueError, "grazing_width must be positive"),
        ({"horizontal_start": -0.1}, ValueError, "horizontal_start < horizontal_end"),
        ({"horizontal_end": 1.1}, ValueError, "horizontal_start < horizontal_end"),
        ({"horizontal_start": 0.6, "horizontal_end": 0.4}, ValueError, "horizontal_start < horizontal_end"),
        ({"horizontal_start": 0.9}, ValueError, "horizontal_start < horizontal_end"),
        ({"horizontal_start": 1.0, "horizontal_end": {"image": "image/a"}}, ValueError, "got 1 and 1"),
    ],
)
def test_material_set_shadow_transition_validation(value: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        shading.material_set(kata_toon={"shadow_transition": value})


def test_material_set_accepts_shadow_transition_numbers_and_textures() -> None:
    given = {"width": np.float32(0.1), "horizontal_start": 0, "horizontal_end": {"image": "image/fade"}}
    material = shading.material_set(kata_toon={"shadow_transition": given, "reference_frame": "prop"})
    assert set(material.value["kata_toon"]["shadow_transition"]) == set(given)


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (0.1, ValueError, "needs a depth"),
        ({"height": 0.5}, ValueError, "needs a depth"),
        ({"depth": 0.1, "scale": 2}, ValueError, "may have a height map"),
        ({"depth": 0.1, "height": 0.5}, ValueError, "may have a height map"),
        ({"depth": 3}, ValueError, "0 to 1, got 3"),
        ({"depth": "deep"}, (TypeError, ValueError), "parallax.depth"),
        ({"depth": 0.1, "height": {"image": "iris.png"}}, ValueError, "image/<name>"),
    ],
)
def test_material_set_parallax_validation(value: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        shading.material_set(kata_toon={"parallax": value})
    sunk = {"depth": 0.1, "height": {"image": "image/height"}}
    assert shading.material_set(kata_toon={"parallax": sunk}).to_plain()["kata_toon"]["parallax"] == sunk


@pytest.mark.parametrize("name", ["", "  ", 3])
def test_material_set_reference_frame_must_be_a_name(name: object) -> None:
    with pytest.raises(ValueError, match="reference_frame must name a frame"):
        shading.material_set(kata_toon={"reference_frame": name})


def test_material_set_generic_draw_validation() -> None:
    with pytest.raises(ValueError, match="blend_mode"):
        shading.material_set(draw={"blend_mode": "screen"})
    with pytest.raises(TypeError, match="stencil"):
        shading.material_set(draw={"stencil": 1})
    with pytest.raises(ValueError, match="cast_shadow"):
        shading.material_set(draw={"cast_shadow": [4]})
    with pytest.raises(ValueError, match="receive_shadow"):
        shading.material_set(draw={"receive_shadow": {"layer": 4}})

    def overlay(opacity: object) -> dict[str, object]:
        return {"stencil": {"passes": {"overlay": {"opacity": opacity}}}}

    for bad in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"overlay\.opacity"):
            shading.material_set(draw=overlay(bad))
    for bad_type in (None, True, "0.5"):
        with pytest.raises(TypeError, match=r"overlay\.opacity"):
            shading.material_set(draw=overlay(bad_type))
    with pytest.raises(ValueError, match="unknown keys"):
        shading.material_set(draw={"stencil": {"opacity": 0.5}})
    assert shading.material_set(draw=overlay(0.45)).value["draw"] == overlay(0.45)

    generic_draw = shading.material_set(
        draw={
            "alpha_mode": "blend",
            "blend_mode": "multiply",
            "cast_shadow": [0, 1],
            "receive_shadow": {"layer": 1, "weight": 0.75, "radius": 2.0, "bias": 1.0},
            "stencil": {
                "ref": 2,
                "write_mask": 2,
                "pass_op": "replace",
                "passes": {"see_through": {"enabled": True, "ref": 1, "read_mask": 1, "compare": "equal"}},
            },
        }
    )
    assert generic_draw.value["draw"]["blend_mode"] == "multiply"


def test_assign_material_whole_region_face_ids_zero_hits_and_errors() -> None:
    mesh = _two_face_mesh()

    # Zero-hit calls must return the original geometry untouched.
    untouched, rep_miss = shading.assign_material(mesh, material="material/ghost", faces=[999, -5])
    assert untouched is mesh
    assert "materials" not in untouched.whole
    assert "material" not in untouched.face
    assert rep_miss == {"warnings": [], "assigned": 0, "missing": [999, -5]}

    untouched_r, rep_empty = shading.assign_material(mesh, material="material/ghost", region="empty")
    assert untouched_r is mesh
    assert rep_empty == {"warnings": [], "assigned": 0, "missing": []}

    # Whole-part assignment, region override, scalar face ID, and repeated assignment without duplicates.
    whole, rep = shading.assign_material(mesh, material="material/body")
    assert whole.whole["materials"] == ("material/body",)
    assert whole.face["material"].dtype == np.uint16
    assert whole.face["material"].tolist() == [0, 0]
    assert rep == {"warnings": [], "assigned": 2, "missing": []}

    by_region, rep_r = shading.assign_material(whole, material="material/trim", region="trim")
    assert by_region.whole["materials"] == ("material/body", "material/trim")
    assert by_region.face["material"].tolist() == [0, 1]
    assert rep_r == {"warnings": [], "assigned": 1, "missing": []}

    by_scalar, rep_s = shading.assign_material(by_region, material="material/trim", faces=10)
    assert by_scalar.whole["materials"] == ("material/body", "material/trim")
    assert by_scalar.face["material"].tolist() == [1, 1]
    assert rep_s == {"warnings": [], "assigned": 1, "missing": []}

    by_ids, rep_id = shading.assign_material(by_region, material="material/accent", faces=[10, 999, -1])
    assert by_ids.whole["materials"] == ("material/body", "material/trim", "material/accent")
    assert by_ids.face["material"].tolist() == [2, 1]
    assert rep_id == {"warnings": [], "assigned": 1, "missing": [999, -1]}

    with pytest.raises(ValueError, match="material/<name>"):
        shading.assign_material(mesh, material="cloth")
    with pytest.raises(ValueError, match="both"):
        shading.assign_material(mesh, material="material/a", faces=[10], region="trim")
    with pytest.raises(ValueError, match="no region"):
        shading.assign_material(mesh, material="material/a", region="nonexistent")


def test_outline_normals_welding_widths_and_edge_cases() -> None:
    # Two orthogonal triangles sharing an edge whose vertices are split into separate rows.
    mesh = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0, 1, 2, 3, 4, 5],
    ).replace(face={"region/a": [True, False], "region/b": [False, True]})
    out = shading.outline_normals(mesh, widths={"a": 0.5, "b": 0.2})
    normals = out.point["outline_normal"]
    assert normals.dtype == np.float32
    expected = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)
    assert np.allclose(normals[0], expected, atol=1e-5)
    assert np.allclose(normals[3], expected, atol=1e-5)
    # Welded positions (0&3 at origin, 2&4 at [0, 1, 0]) share the smallest width (0.2) to prevent seam cracks.
    assert out.point["outline_width"].tolist() == pytest.approx([0.2, 0.5, 0.2, 0.2, 0.2, 0.2])

    # Shared point on a welded mesh takes the smallest width multiplier; unassigned points get 1.0.
    welded = _two_face_mesh()
    out_w = shading.outline_normals(welded, widths={"trim": 0.25})
    assert out_w.point["outline_width"].tolist() == pytest.approx([0.25, 1.0, 0.25, 0.25])

    # Quad polygon, degenerate triangle, zero-face mesh, and empty mesh all succeed without error.
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        sizes=4,
    )
    assert np.allclose(shading.outline_normals(quad).point["outline_normal"], [[0.0, 0.0, 1.0]] * 4)

    degenerate = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [0, 1, 2])
    assert np.allclose(shading.outline_normals(degenerate).point["outline_normal"], 0.0)

    no_faces = Geometry(
        point={"id": [0, 1], "position": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    assert np.allclose(shading.outline_normals(no_faces).point["outline_normal"], 0.0)

    empty = Geometry(
        point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={
            "id": np.empty(0, dtype=np.uint64),
            "size": np.empty(0, dtype=np.uint32),
            "region/a": np.empty(0, dtype=bool),
        },
    )
    out_empty = shading.outline_normals(empty, widths={"a": 0.5})
    assert out_empty.point["outline_normal"].shape == (0, 3)
    assert out_empty.point["outline_width"].shape == (0,)

    with pytest.raises(ValueError, match="no region"):
        shading.outline_normals(welded, widths={"missing": 0.5})


def test_editing_material_slot_never_recomputes_geometry_steps(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    mesh_asset = lib.add("part/panel", _two_face_mesh(), kind="geometry", source="test", author="test", license="MIT")
    preset_xml = materialx.to_mtlx("base_cloth", {"open_pbr": {"base_color": [0.7, 0.7, 0.7]}})
    preset_asset = lib.add(
        "preset/base_cloth", preset_xml, kind="material_preset", source="test", author="test", license="MIT"
    )

    c = (
        kata.Character(lib)
        .apply(source.load, "part/panel", id="load_mesh", value=mesh_asset)
        .apply(
            shape.transform,
            "part/panel",
            id="move_mesh",
            matrix=[[1, 0, 0, 0], [0, 1, 0, 0.1], [0, 0, 1, 0], [0, 0, 0, 1]],
        )
        .apply(shading.assign_material, "part/panel", id="bind_mat", material="material/cloth")
        .apply(shading.outline_normals, "part/panel", id="bake_outline")
        .apply(shading.material_from_mtlx, "material/cloth", id="load_mat", mtlx=preset_asset)
        .apply(
            shading.material_set,
            "material/cloth",
            id="tweak_mat",
            material="material/cloth",
            open_pbr={"specular_roughness": 0.45},
            kata_toon={"shading_toony": 0.9},
        )
    )
    assert set(c.receipt.recomputed) == {"tweak_mat"}

    # Revising appearance parameters only recomputes `tweak_mat`; no geometry step reruns.
    c2 = c.revise(
        "tweak_mat",
        open_pbr={"base_color": [0.9, 0.2, 0.3], "specular_roughness": 0.2},
        kata_toon={"shading_toony": 0.6},
    )
    assert c2.receipt.recomputed == ("tweak_mat",)
    updated = c2["material/cloth"]
    assert isinstance(updated, kata.Data)
    assert updated.value["open_pbr"]["base_color"] == pytest.approx([0.9, 0.2, 0.3])
    assert updated.value["kata_toon"]["shading_toony"] == pytest.approx(0.6)
    assert c2["part/panel"] is c["part/panel"]


def test_assign_material_uint64_face_ids_straddling_int64_max() -> None:
    face_ids = [8251123092407151018, 17224402621524736311, 4344012266905410560]
    mesh = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        [[0, 1, 2], [1, 3, 2], [1, 4, 3]],
        3,
        face_ids=np.array(face_ids, dtype=np.uint64),
    )
    out, rep = shading.assign_material(
        mesh,
        material="material/trim",
        faces=[8251123092407151018, 17224402621524736312, -1, 1 << 64],
    )
    assert rep == {"warnings": [], "assigned": 1, "missing": [17224402621524736312, -1, 1 << 64]}
    assert out.face["material"].tolist() == [1, 0, 0]

    out_scalar, rep_scalar = shading.assign_material(out, material="material/accent", faces=17224402621524736311)
    assert rep_scalar == {"warnings": [], "assigned": 1, "missing": []}
    assert out_scalar.face["material"].tolist() == [1, 2, 0]

    # Object ndarray and 0D uint64 ndarray preserve exact 64-bit values.
    out_obj, rep_obj = shading.assign_material(
        out_scalar,
        material="material/trim",
        faces=np.array([4344012266905410560, 17224402621524736312], dtype=object),
    )
    assert rep_obj == {"warnings": [], "assigned": 1, "missing": [17224402621524736312]}
    assert out_obj.face["material"].tolist() == [1, 2, 1]

    out_0d, rep_0d = shading.assign_material(
        out_obj,
        material="material/accent",
        faces=np.array(4344012266905410560, dtype=np.uint64),
    )
    assert rep_0d == {"warnings": [], "assigned": 1, "missing": []}
    assert out_0d.face["material"].tolist() == [1, 2, 2]

    bad_types = (
        True,
        np.bool_(1),
        [True],
        [np.bool_(1)],
        [1.5],
        b"12",
        bytearray(b"12"),
        np.array([], dtype=np.float64),
        np.array([], dtype=bool),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="faces must"):
            shading.assign_material(mesh, material="material/trim", faces=bad_type)

    with pytest.raises(ValueError, match="faces must"):
        shading.assign_material(mesh, material="material/trim", faces=np.array([face_ids[:2]], dtype=np.uint64))


def _unit_quad_cube() -> Geometry:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    quads = [
        [0, 3, 2, 1],  # -Z
        [4, 5, 6, 7],  # +Z
        [0, 1, 5, 4],  # -Y
        [3, 7, 6, 2],  # +Y
        [0, 4, 7, 3],  # -X
        [1, 2, 6, 5],  # +X
    ]
    return Geometry.polygons(positions, quads, 4)


def _octagonal_prism() -> Geometry:
    sides = 8
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float64)
    xs, zs = np.cos(angles), -np.sin(angles)
    bottom = np.stack([xs, np.zeros(sides), zs], axis=1)
    top = np.stack([xs, np.ones(sides), zs], axis=1)
    positions = np.vstack([bottom, top]).astype(np.float32)
    side_faces = [[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)]
    bottom_cap = list(reversed(range(sides)))
    top_cap = [sides + k for k in range(sides)]
    corners = [v for face in (*side_faces, bottom_cap, top_cap) for v in face]
    sizes = [*([4] * sides), sides, sides]
    return Geometry.polygons(positions, corners, sizes)


def test_recompute_normals_smooth_tri_quad_ngon_and_preserves_attributes() -> None:
    # Corner-angle weighting check: at origin (0,0,0), a 90-deg quad in XY (+Z normal) meets a
    # 30-deg triangle in XZ (+Y normal); angle-weighted normal must be proportional to (pi/2)*Z + (pi/6)*Y.
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [float(np.cos(np.pi / 6.0)), 0.0, float(np.sin(np.pi / 6.0))],
        ],
        dtype=np.float32,
    )
    mixed = Geometry.polygons(
        positions,
        [0, 1, 2, 3, 0, 4, 1],
        [4, 3],
        point_ids=[10, 11, 12, 13, 14],
        face_ids=[100, 200],
    ).replace(
        point={
            "morph/puff": np.full((5, 3), 0.2, dtype=np.float32),
            "skin_joint": np.zeros((5, 2), dtype=np.uint16),
            "skin_weight": np.tile([[1.0, 0.0]], (5, 1)).astype(np.float32),
        },
        corner={
            "uv": np.linspace(0.0, 1.0, 14, dtype=np.float32).reshape(7, 2),
            "shading_normal": np.tile([[0.0, 1.0, 0.0]], (7, 1)).astype(np.float32),
        },
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "crease": np.array([1.5], dtype=np.float32)},
        whole={"joints": ["root"], "materials": ["material/body"]},
    )
    out = shading.recompute_normals(mixed)
    normals = out.corner["normal"]
    assert normals.dtype == np.float32
    assert normals.shape == (7, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)

    expected_origin = np.array([0.0, np.pi / 6.0, np.pi / 2.0], dtype=np.float64)
    expected_origin /= np.linalg.norm(expected_origin)
    np.testing.assert_allclose(normals[0], expected_origin, atol=1e-5)
    np.testing.assert_allclose(normals[4], expected_origin, atol=1e-5)

    # All non-normal attributes stay untouched.
    np.testing.assert_array_equal(out.point["id"], mixed.point["id"])
    np.testing.assert_array_equal(out.point["morph/puff"], mixed.point["morph/puff"])
    np.testing.assert_array_equal(out.point["skin_weight"], mixed.point["skin_weight"])
    np.testing.assert_array_equal(out.face["id"], mixed.face["id"])
    np.testing.assert_array_equal(out.corner["uv"], mixed.corner["uv"])
    np.testing.assert_array_equal(out.corner["shading_normal"], mixed.corner["shading_normal"])
    np.testing.assert_array_equal(out.edge["crease"], mixed.edge["crease"])
    assert out.whole == mixed.whole

    # Regular 5-gon in XY plane gets exact +Z normal on every corner.
    theta = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    pent = Geometry.polygons(np.stack([np.cos(theta), np.sin(theta), np.zeros(5)], axis=1), [0, 1, 2, 3, 4], 5)
    pent_out = shading.recompute_normals(pent)
    np.testing.assert_allclose(pent_out.corner["normal"], np.tile([[0.0, 0.0, 1.0]], (5, 1)), atol=1e-6)


def test_recompute_normals_weld_crease_angles_and_edge_cases() -> None:
    # Two orthogonal triangles split along a UV seam (duplicate 3D positions in separate point rows).
    seamed = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0, 1, 2, 3, 4, 5],
    )
    welded = shading.recompute_normals(seamed, weld=True).corner["normal"]
    unwelded = shading.recompute_normals(seamed, weld=False).corner["normal"]
    diag = np.array([1.0, 0.0, 1.0], dtype=np.float32) / np.sqrt(2.0, dtype=np.float32)
    np.testing.assert_allclose(welded[0], diag, atol=1e-5)
    np.testing.assert_allclose(welded[3], diag, atol=1e-5)
    np.testing.assert_allclose(unwelded[:3], [[0.0, 0.0, 1.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(unwelded[3:], [[1.0, 0.0, 0.0]] * 3, atol=1e-6)

    # Cube: angle_deg=0 and angle_deg=45 yield flat per-face normals; angle_deg=90 and 180 yield smooth.
    cube = _unit_quad_cube()
    expected_face = np.repeat(
        np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]], dtype=np.float32),
        4,
        axis=0,
    )
    n_flat = shading.recompute_normals(cube, angle_deg=0.0).corner["normal"]
    n_45 = shading.recompute_normals(cube, angle_deg=45.0).corner["normal"]
    n_90 = shading.recompute_normals(cube, angle_deg=90.0).corner["normal"]
    n_180 = shading.recompute_normals(cube, angle_deg=180.0).corner["normal"]
    n_smooth = shading.recompute_normals(cube).corner["normal"]
    np.testing.assert_allclose(n_flat, expected_face, atol=1e-6)
    np.testing.assert_allclose(n_45, expected_face, atol=1e-6)
    np.testing.assert_allclose(n_180, n_smooth, atol=1e-6)
    np.testing.assert_allclose(n_90, n_smooth, atol=1e-6)
    cube_corner_dirs = cube.point["position"][cube.corner["point"]] - np.float32(0.5)
    cube_corner_dirs /= np.linalg.norm(cube_corner_dirs, axis=1, keepdims=True)
    np.testing.assert_allclose(n_smooth, cube_corner_dirs, atol=1e-6)

    # Octagonal prism with 8-gon caps: 45-deg side walls smooth radially while 90-deg caps stay crisp.
    prism = _octagonal_prism()
    n_prism = shading.recompute_normals(prism, angle_deg=60.0).corner["normal"]
    side_normals = n_prism[:32]
    np.testing.assert_allclose(side_normals[:, 1], 0.0, atol=1e-6)
    side_pts = prism.point["position"][prism.corner["point"][:32]]
    radial = np.stack([side_pts[:, 0], np.zeros(32, dtype=np.float32), side_pts[:, 2]], axis=1)
    np.testing.assert_allclose(side_normals, radial, atol=1e-5)
    np.testing.assert_allclose(n_prism[32:40], [[0.0, -1.0, 0.0]] * 8, atol=1e-6)
    np.testing.assert_allclose(n_prism[40:48], [[0.0, 1.0, 0.0]] * 8, atol=1e-6)

    # Degenerate face gets a finite unit fallback; empty geometry gets shape (0, 3) float32.
    degen = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [0, 1, 2])
    for ang in (None, 0.0, 45.0):
        degen_n = shading.recompute_normals(degen, angle_deg=ang).corner["normal"]
        assert degen_n.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(degen_n, axis=1), 1.0, atol=1e-6)

    empty = Geometry(
        point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    empty_n = shading.recompute_normals(empty).corner["normal"]
    assert empty_n.shape == (0, 3)
    assert empty_n.dtype == np.float32

    for bad in (-0.1, 180.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="angle_deg"):
            shading.recompute_normals(cube, angle_deg=bad)

    bad_types: tuple[Any, ...] = (True, np.bool_(1), "45", 1 + 2j)
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="angle_deg"):
            shading.recompute_normals(cube, angle_deg=bad_type)


def test_recompute_normals_nonplanar_and_degenerate_quads() -> None:
    # Non-planar quad normals are invariant to cyclic corner permutation (independent of fan diagonal choice).
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.2], [1.0, 1.0, -0.1], [0.0, 1.0, 0.3]],
        dtype=np.float32,
    )
    q0 = Geometry.polygons(pts, [0, 1, 2, 3], 4)
    q1 = Geometry.polygons(pts, [1, 2, 3, 0], 4)
    n0 = shading.recompute_normals(q0).corner["normal"]
    n1 = shading.recompute_normals(q1).corner["normal"]
    np.testing.assert_allclose(n0[[1, 2, 3, 0]], n1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(n0, axis=1), 1.0, atol=1e-6)

    # Quad with a zero-length repeated edge [A, B, C, C] preserves exact finite unit normal across all modes.
    collapsed = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2, 2], 4)
    for ang in (None, 0.0, 45.0):
        cn = shading.recompute_normals(collapsed, angle_deg=ang).corner["normal"]
        assert cn.dtype == np.float32
        assert np.isfinite(cn).all()
        np.testing.assert_allclose(cn, [[0.0, 0.0, 1.0]] * 4, atol=1e-6)

    # Fully collapsed zero-area quad [A, A, A, A] returns finite unit fallback normals.
    zero_quad = Geometry.polygons([[0.5, 0.5, 0.5]], [0, 0, 0, 0], 4)
    zn = shading.recompute_normals(zero_quad, angle_deg=45.0).corner["normal"]
    assert np.isfinite(zn).all()
    np.testing.assert_allclose(np.linalg.norm(zn, axis=1), 1.0, atol=1e-6)


def test_recompute_normals_recipe_cold_replay(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    cube_asset = lib.add("part/cube", _unit_quad_cube(), kind="geometry", source="test", author="test", license="MIT")
    c = (
        kata.Character(lib)
        .apply(source.load, "part/cube", id="load", value=cube_asset)
        .apply(shading.recompute_normals, "part/cube", id="normals", angle_deg=45.0, weld=True)
    )
    kata.save(c, tmp_path / "saved")
    replayed = kata.open(tmp_path / "saved", lib)
    expected = c["part/cube"]
    actual = replayed["part/cube"]
    assert isinstance(expected, Geometry)
    assert isinstance(actual, Geometry)
    np.testing.assert_array_equal(actual.corner["normal"], expected.corner["normal"])


def test_recompute_normals_nan_face_does_not_poison_adjacent_valid_face() -> None:
    # Face 0 is valid in XY (+Z normal); face 1 shares vertices 0 and 1 and has a NaN vertex 3.
    mesh = Geometry(
        point={
            "id": np.arange(4, dtype=np.uint64),
            "position": np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [float("nan"), 0.0, 1.0]],
                dtype=np.float32,
            ),
        },
        corner={"point": np.array([0, 1, 2, 0, 3, 1], dtype=np.uint32)},
        face={"id": np.arange(2, dtype=np.uint64), "size": np.array([3, 3], dtype=np.uint32)},
    )
    for angle in (None, 45.0):
        for weld in (True, False):
            normals = shading.recompute_normals(mesh, angle_deg=angle, weld=weld).corner["normal"]
            assert np.isfinite(normals).all()
            np.testing.assert_allclose(normals[:3], [[0.0, 0.0, 1.0]] * 3, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)


def test_material_set_enforces_image_prefix_on_kata_toon_bindings() -> None:
    valid = shading.material_set(
        kata_toon={
            "shade_color": {"image": "image/shade"},
            "rim": {"color": {"image": "image/rim"}},
            "outline": {"width_texture": {"image": "image/outline_w"}},
            "uv_animation": {"mask": {"image": "image/uv_mask"}},
        }
    )
    assert valid.value["kata_toon"]["shade_color"]["image"] == "image/shade"

    invalid_toons: tuple[dict[str, Any], ...] = (
        {"shade_color": {"image": "textures/shade.png"}},
        {"shade_color": {"image": "image/"}},
        {"rim": {"color": {"image": "rim.png"}}},
        {"outline": {"width_texture": {"image": ""}}},
        {"uv_animation": {"mask": {"image": "mask_slot"}}},
    )
    for bad in invalid_toons:
        with pytest.raises(ValueError, match="image/<name>"):
            shading.material_set(kata_toon=bad)


def _bumpy_grid() -> Geometry:
    pts = [[float(x), float(y), 0.35 if (x == 1 and y == 1) else 0.0] for y in range(3) for x in range(3)]
    quads = [
        [0, 1, 4, 3],
        [1, 2, 5, 4],
        [3, 4, 7, 6],
        [4, 5, 8, 7],
    ]
    return Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.array([10 + i for i in range(9)], dtype=np.uint64),
        face_ids=np.array([100 + i for i in range(4)], dtype=np.uint64),
    ).replace(face={"region/left": [True, False, True, False]})


def test_transfer_proxy_normals_internal_laplacian_and_preserves_attributes() -> None:
    spec = kata.spec("transfer_proxy_normals")
    assert spec["module"] == "kata.algorithms.shading"
    assert spec["summary"]
    assert "Geometry" in spec["returns"]

    grid = shading.recompute_normals(_bumpy_grid()).replace(
        point={
            "morph/puff": np.full((9, 3), 0.1, dtype=np.float32),
            "skin_joint": np.zeros((9, 2), dtype=np.uint16),
            "skin_weight": np.tile([[1.0, 0.0]], (9, 1)).astype(np.float32),
        },
        corner={"uv": np.linspace(0.0, 1.0, 32, dtype=np.float32).reshape(16, 2)},
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "crease": np.array([1.25], dtype=np.float32)},
        whole={"joints": ["root"], "materials": ["material/face"]},
    )
    out, report = shading.transfer_proxy_normals(grid, blend=1.0, smooth_iters=8)
    sn = out.corner["shading_normal"]
    assert sn.dtype == np.float32
    assert sn.shape == (16, 3)
    assert np.isfinite(sn).all()
    np.testing.assert_allclose(np.linalg.norm(sn, axis=1), 1.0, atol=1e-6)
    assert report["updated_corners"] == 16
    assert report["mean_angle_deg"] > 0.0
    assert report["max_angle_deg"] >= report["mean_angle_deg"]
    assert report["wrote_outline"] is False
    # Smoothed proxy flattens the center bump so shading normals align closer to +Z than raw geometric normals.
    assert float(sn[:, 2].mean()) > float(grid.corner["normal"][:, 2].mean())

    # Geometry, IDs, UVs, skin, morphs, raw corner normal, edges, and whole are preserved bit-for-bit.
    np.testing.assert_array_equal(out.point["position"], grid.point["position"])
    np.testing.assert_array_equal(out.point["id"], grid.point["id"])
    np.testing.assert_array_equal(out.point["morph/puff"], grid.point["morph/puff"])
    np.testing.assert_array_equal(out.point["skin_joint"], grid.point["skin_joint"])
    np.testing.assert_array_equal(out.point["skin_weight"], grid.point["skin_weight"])
    np.testing.assert_array_equal(out.corner["uv"], grid.corner["uv"])
    np.testing.assert_array_equal(out.corner["normal"], grid.corner["normal"])
    np.testing.assert_array_equal(out.face["id"], grid.face["id"])
    np.testing.assert_array_equal(out.edge["crease"], grid.edge["crease"])
    assert out.whole == grid.whole
    assert "outline_normal" not in out.point


def test_transfer_proxy_normals_external_proxy_id_matched_nearest_and_antipodal() -> None:
    # Matching point count & IDs (both same order and permuted order): direct transfer from flat XY proxy (+Z).
    grid = shading.recompute_normals(_bumpy_grid())
    flat_pts = grid.point["position"].copy()
    flat_pts[:, 2] = 0.0
    proxy_same = grid.replace(point={"position": flat_pts}, corner={"normal": None, "shading_normal": None})
    out_same, rep_same = shading.transfer_proxy_normals(grid, proxy_same, blend=1.0)
    np.testing.assert_allclose(out_same.corner["shading_normal"], [[0.0, 0.0, 1.0]] * 16, atol=1e-6)
    assert rep_same["updated_corners"] == 16

    # External proxy with authored shading_normal (preferred over normal) and authored normal (ID-matched & nearest).
    custom_sn = np.tile([[0.0, 1.0, 0.0]], (16, 1)).astype(np.float32)
    custom_n = np.tile([[1.0, 0.0, 0.0]], (16, 1)).astype(np.float32)
    proxy_authored_both = proxy_same.replace(corner={"normal": custom_n, "shading_normal": custom_sn})
    out_sn, _ = shading.transfer_proxy_normals(grid, proxy_authored_both, blend=1.0)
    np.testing.assert_allclose(out_sn.corner["shading_normal"], custom_sn, atol=1e-6)

    proxy_authored_n = proxy_same.replace(corner={"normal": custom_n})
    out_n, _ = shading.transfer_proxy_normals(grid, proxy_authored_n, blend=1.0)
    np.testing.assert_allclose(out_n.corner["shading_normal"], custom_n, atol=1e-6)

    proxy_diff_ids = Geometry.polygons(
        flat_pts,
        grid.corner["point"],
        grid.face["size"],
        point_ids=np.arange(900, 909, dtype=np.uint64),
    ).replace(corner={"shading_normal": custom_sn})
    out_near_authored, _ = shading.transfer_proxy_normals(grid, proxy_diff_ids, blend=1.0)
    np.testing.assert_allclose(out_near_authored.corner["shading_normal"], custom_sn, atol=1e-6)

    perm = np.arange(8, -1, -1)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(9)
    proxy_perm = Geometry.polygons(
        flat_pts[perm],
        inv_perm[grid.corner["point"]],
        grid.face["size"],
        point_ids=grid.point["id"][perm],
    )
    out_perm, _ = shading.transfer_proxy_normals(grid, proxy_perm, blend=1.0)
    np.testing.assert_allclose(out_perm.corner["shading_normal"], out_same.corner["shading_normal"], atol=1e-6)

    # Different topology/IDs: nearest-surface smooth normal transfer from a single tilted plane proxy.
    tilted_proxy = Geometry.polygons(
        [[-1.0, -1.0, 0.0], [3.0, -1.0, 4.0], [3.0, 3.0, 4.0], [-1.0, 3.0, 0.0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=np.array([900, 901, 902, 903], dtype=np.uint64),
    )
    expected_n = np.array([-1.0, 0.0, 1.0], dtype=np.float32) / np.sqrt(2.0, dtype=np.float32)
    out_near, rep_near = shading.transfer_proxy_normals(grid, tilted_proxy, blend=1.0)
    np.testing.assert_allclose(out_near.corner["shading_normal"], np.tile(expected_n, (16, 1)), atol=1e-5)
    assert rep_near["updated_corners"] == 16

    # Partial blend and exact antipodal cancellation stay finite and unit-length.
    quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
        corner={"normal": [[0.0, 0.0, 1.0]] * 4}
    )
    flipped_proxy = Geometry.polygons(
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
        [0, 1, 2, 3],
        4,
        point_ids=[50, 51, 52, 53],
    )
    out_anti, rep_anti = shading.transfer_proxy_normals(quad, flipped_proxy, blend=0.5)
    assert np.isfinite(out_anti.corner["shading_normal"]).all()
    np.testing.assert_allclose(np.linalg.norm(out_anti.corner["shading_normal"], axis=1), 1.0, atol=1e-6)
    assert rep_anti["updated_corners"] == 4

    # Non-unit and NaN base normals normalize before blending; w == 0 rows stay bit-for-bit intact.
    non_unit_base = np.array(
        [[0.0, 5.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    quad_nu = quad.replace(corner={"shading_normal": non_unit_base})
    flat_up = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [0, 1, 2, 3],
        4,
        point_ids=[60, 61, 62, 63],
    )
    out_nu, _ = shading.transfer_proxy_normals(quad_nu, flat_up, weights=[0.5, 0.5, 0.0, 0.5])
    inv_s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(out_nu.corner["shading_normal"][0], [0.0, inv_s2, inv_s2], atol=1e-6)
    np.testing.assert_allclose(out_nu.corner["shading_normal"][1], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(out_nu.corner["shading_normal"][2], non_unit_base[2])
    np.testing.assert_allclose(out_nu.corner["shading_normal"][3], [0.0, 0.0, 1.0], atol=1e-6)


def test_transfer_proxy_normals_masks_zero_weight_bit_exact_and_outline() -> None:
    big_ids = np.array([(1 << 63) + i for i in range(9)], dtype=np.uint64)
    grid = _bumpy_grid().replace(point={"id": big_ids})
    base_sn = np.tile([[0.0, 1.0, 0.0]], (16, 1)).astype(np.float32)
    base_out = np.tile([[1.0, 0.0, 0.0]], (9, 1)).astype(np.float32)
    grid = grid.replace(point={"outline_normal": base_out}, corner={"shading_normal": base_sn})
    flat_pts = grid.point["position"].copy()
    flat_pts[:, 2] = 0.0
    proxy = grid.replace(point={"position": flat_pts}, corner={"normal": None, "shading_normal": None})

    # Mask by uint64 ids: unselected vertices stay bit-for-bit equal on both shading_normal and outline_normal.
    out_ids, rep_ids = shading.transfer_proxy_normals(grid, proxy, ids=[int(big_ids[4])], write_outline=True)
    assert rep_ids["wrote_outline"] is True
    corner_pts = grid.corner["point"]
    is_center = corner_pts == 4
    assert rep_ids["updated_corners"] == int(is_center.sum())
    np.testing.assert_array_equal(out_ids.corner["shading_normal"][~is_center], base_sn[~is_center])
    np.testing.assert_allclose(out_ids.corner["shading_normal"][is_center], [[0.0, 0.0, 1.0]] * 4, atol=1e-6)
    np.testing.assert_array_equal(out_ids.point["outline_normal"][np.arange(9) != 4], base_out[np.arange(9) != 4])
    np.testing.assert_allclose(out_ids.point["outline_normal"][4], [0.0, 0.0, 1.0], atol=1e-6)

    # Mask by region, weight mapping, dense weights, and blend=0.0.
    out_reg, _ = shading.transfer_proxy_normals(grid, proxy, region="left")
    left_pts = np.unique(corner_pts[:4].tolist() + corner_pts[8:12].tolist())
    outside_left = ~np.isin(corner_pts, left_pts)
    np.testing.assert_array_equal(out_reg.corner["shading_normal"][outside_left], base_sn[outside_left])

    out_map, rep_map = shading.transfer_proxy_normals(
        grid, proxy, weights={"ids": [int(big_ids[4]), int(big_ids[0])], "weights": [1.0, 0.0]}
    )
    assert rep_map["updated_corners"] == 4
    np.testing.assert_array_equal(out_map.corner["shading_normal"][~is_center], base_sn[~is_center])

    dense_w = np.zeros(9, dtype=np.float32)
    dense_w[4] = 0.5
    out_dense, rep_dense = shading.transfer_proxy_normals(grid, proxy, weights=dense_w)
    assert rep_dense["updated_corners"] == 4
    np.testing.assert_array_equal(out_dense.corner["shading_normal"][~is_center], base_sn[~is_center])
    inv_s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(out_dense.corner["shading_normal"][is_center], [[0.0, inv_s2, inv_s2]] * 4, atol=1e-6)

    out_zero, rep_zero = shading.transfer_proxy_normals(grid, proxy, blend=0.0)
    assert rep_zero == {
        "warnings": [],
        "updated_corners": 0,
        "mean_angle_deg": 0.0,
        "max_angle_deg": 0.0,
        "backfacing_ratio": 0.5,
        "wrote_outline": False,
    }
    np.testing.assert_array_equal(out_zero.corner["shading_normal"], base_sn)


def test_transfer_proxy_normals_validation_empty_and_cold_replay(tmp_path: Path) -> None:
    grid = _bumpy_grid()
    empty = Geometry(
        point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    out_empty, rep_empty = shading.transfer_proxy_normals(empty, write_outline=True)
    assert out_empty.corner["shading_normal"].shape == (0, 3)
    assert out_empty.point["outline_normal"].shape == (0, 3)
    assert rep_empty == {
        "warnings": [],
        "updated_corners": 0,
        "mean_angle_deg": 0.0,
        "max_angle_deg": 0.0,
        "backfacing_ratio": 0.0,
        "wrote_outline": True,
    }

    for bad_blend in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="blend"):
            shading.transfer_proxy_normals(grid, blend=bad_blend)
    with pytest.raises(TypeError, match="blend"):
        shading.transfer_proxy_normals(grid, blend=True)
    with pytest.raises(TypeError, match="smooth_iters"):
        shading.transfer_proxy_normals(grid, smooth_iters=True)
    with pytest.raises(ValueError, match="smooth_iters"):
        shading.transfer_proxy_normals(grid, smooth_iters=-1)
    with pytest.raises(TypeError, match="write_outline"):
        shading.transfer_proxy_normals(grid, write_outline=1)
    with pytest.raises(TypeError, match="proxy"):
        shading.transfer_proxy_normals(grid, proxy="bad")
    with pytest.raises(ValueError, match="at least one face"):
        shading.transfer_proxy_normals(grid, proxy=empty)
    with pytest.raises(ValueError, match="at most one"):
        shading.transfer_proxy_normals(grid, ids=[10], region="left")
    with pytest.raises(ValueError, match="duplicate"):
        shading.transfer_proxy_normals(grid, ids=[10, 10])
    with pytest.raises(ValueError, match="unknown ids"):
        shading.transfer_proxy_normals(grid, ids=[999])
    with pytest.raises(ValueError, match="no region"):
        shading.transfer_proxy_normals(grid, region="missing")
    with pytest.raises(TypeError, match="bool"):
        shading.transfer_proxy_normals(grid, weights=np.ones(9, dtype=bool))
    with pytest.raises(ValueError, match="finite and in"):
        shading.transfer_proxy_normals(grid, weights=[float("nan")] * 9)

    # Cold recipe replay with cache="none" is bit-for-bit identical.
    lib = kata.Library(tmp_path / "lib")
    mesh_asset = lib.add("part/grid", grid, kind="geometry", source="test", author="test", license="MIT")
    flat_pts = grid.point["position"].copy()
    flat_pts[:, 2] = 0.0
    proxy_asset = lib.add(
        "part/proxy",
        grid.replace(point={"position": flat_pts}),
        kind="geometry",
        source="test",
        author="test",
        license="MIT",
    )
    c = kata.Character(lib).apply_steps(
        [
            (source.load, "part/grid", {"id": "load_grid", "value": mesh_asset}),
            (source.load, "part/proxy", {"id": "load_proxy", "value": proxy_asset}),
            (
                shading.transfer_proxy_normals,
                "part/grid",
                {"id": "xfer", "proxy": "part/proxy", "blend": 0.75, "write_outline": True},
            ),
        ]
    )
    kata.save(c, tmp_path / "saved", cache="none")
    replayed = kata.open(tmp_path / "saved", lib)
    live_g = c["part/grid"]
    cold_g = replayed["part/grid"]
    assert isinstance(live_g, Geometry)
    assert isinstance(cold_g, Geometry)
    np.testing.assert_array_equal(cold_g.corner["shading_normal"], live_g.corner["shading_normal"])
    np.testing.assert_array_equal(cold_g.point["outline_normal"], live_g.point["outline_normal"])


def test_transfer_proxy_normals_distance_falloff_and_radial_dome() -> None:
    # Three collinear triangles at z = 0.0 (near), z = 0.075 (mid-falloff), z = 0.20 (beyond max_distance_m).
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.0, 0.02, 0.0],
            [0.0, 0.0, 0.075],
            [0.02, 0.0, 0.075],
            [0.0, 0.02, 0.075],
            [0.0, 0.0, 0.20],
            [0.02, 0.0, 0.20],
            [0.0, 0.02, 0.20],
        ],
        dtype=np.float32,
    )
    mesh = Geometry.polygons(pts, [0, 1, 2, 3, 4, 5, 6, 7, 8]).replace(
        corner={"normal": np.tile([[0.0, 0.0, 1.0]], (9, 1)).astype(np.float32)}
    )
    proxy = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2],
    ).replace(corner={"shading_normal": np.tile([[0.0, 1.0, 0.0]], (3, 1)).astype(np.float32)})

    out, _ = shading.transfer_proxy_normals(mesh, proxy, blend=1.0, max_distance_m=0.10, falloff_m=0.05)
    sn = out.corner["shading_normal"]
    # Near (dist = 0 <= 0.05): full proxy normal [0, 1, 0].
    np.testing.assert_allclose(sn[:3], [[0.0, 1.0, 0.0]] * 3, atol=1e-5)
    # Mid (dist = 0.075, halfway through [0.05, 0.10] -> smoothstep = 0.5 -> 50/50 blend -> [0, 1/sqrt(2), 1/sqrt(2)]).
    inv_s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(sn[3:6], [[0.0, inv_s2, inv_s2]] * 3, atol=1e-5)
    # Far (dist = 0.20 > 0.10): reverts bit-for-bit to base geometric normal [0, 0, 1].
    np.testing.assert_array_equal(sn[6:9], mesh.corner["normal"][6:9])

    # Analytic ellipsoidal radial dome proxy: normalize((p - center) / axes).
    dome_pts = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    dome = Geometry.polygons(dome_pts, [0, 1, 2, 0, 2, 3])
    radial_out, _ = shading.transfer_proxy_normals(
        dome,
        radial_center=[0.0, 0.0, 0.0],
        radial_axes=[2.0, 1.0, 1.0],
    )
    rsn = radial_out.corner["shading_normal"]
    np.testing.assert_allclose(rsn[0], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(rsn[1], [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(rsn[2], [0.0, 0.0, 1.0], atol=1e-5)
    # Origin point (degenerate p == center) falls back cleanly to finite unit normal.
    assert np.isfinite(rsn).all()
    np.testing.assert_allclose(np.linalg.norm(rsn, axis=1), 1.0, atol=1e-6)

    with pytest.raises(ValueError, match="at most one"):
        shading.transfer_proxy_normals(dome, proxy, radial_center=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="radial_center"):
        shading.transfer_proxy_normals(dome, radial_axes=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"radial_axes\[1\].*> 0"):
        shading.transfer_proxy_normals(dome, radial_center=[0.0, 0.0, 0.0], radial_axes=[1.0, 0.0, 1.0])


def test_transfer_proxy_normals_min_dot_and_crease_angle() -> None:
    # Three separate triangles with geometric normals at dot = +1.0 (outer), +0.1 (grazing), and -1.0 (inner wall)
    # against proxy normal [0, 0, 1].
    tri_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    grazing = np.array([0.0, np.sqrt(1.0 - 0.1**2), 0.1], dtype=np.float32)
    mesh = Geometry.polygons(tri_pts, list(range(9))).replace(
        corner={
            "normal": np.vstack(
                [
                    np.tile([[0.0, 0.0, 1.0]], (3, 1)),
                    np.tile([grazing], (3, 1)),
                    np.tile([[0.0, 0.0, -1.0]], (3, 1)),
                ]
            ).astype(np.float32)
        }
    )
    proxy = Geometry.polygons(
        [[-1.0, -1.0, 0.0], [6.0, -1.0, 0.0], [-1.0, 6.0, 0.0]],
        [0, 1, 2],
    ).replace(corner={"shading_normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32)})

    out, _ = shading.transfer_proxy_normals(mesh, proxy, blend=1.0, min_dot=0.0, min_dot_softness=0.2)
    sn = out.corner["shading_normal"]
    # Outer wall (dot = 1.0 >= 0.2): full proxy normal [0, 0, 1].
    np.testing.assert_allclose(sn[:3], [[0.0, 0.0, 1.0]] * 3, atol=1e-5)
    # Grazing face (dot = 0.1, midpoint of [0.0, 0.2] -> smoothstep = 0.5): smooth intermediate normal, no jump!
    assert 0.3 < float(sn[3, 2]) < 0.9
    # Inner wall (dot = -1.0 <= 0.0): preserved bit-for-bit as [0, 0, -1].
    np.testing.assert_array_equal(sn[6:9], mesh.corner["normal"][6:9])

    # 90-degree folded ridge of 2 quads sharing edge (1, 2).
    ridge = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0],
            [1.0, 1.0, -1.0],
        ],
        [0, 1, 2, 3, 1, 4, 5, 2],
        4,
    )
    # With crease_angle_deg=45.0, corners on the 90-deg ridge (verts 1 & 2) preserve crisp split normals!
    crisp, _ = shading.transfer_proxy_normals(ridge, proxy, blend=1.0, crease_angle_deg=45.0)
    csn = crisp.corner["shading_normal"]
    # Face 0 ridge corners (indices 1, 2) stay +Z; Face 1 ridge corners (indices 4, 7) stay +X.
    np.testing.assert_allclose(csn[[1, 2]], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(csn[[4, 7]], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-5)
    # Outer non-ridge corners (indices 5, 6 on face 1) take the proxy normal +Z.
    np.testing.assert_allclose(csn[[5, 6]], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-5)

    # With crease_angle_deg=120.0 (> 90 deg), ridge blends cleanly into the proxy normal +Z.
    soft, _ = shading.transfer_proxy_normals(ridge, proxy, blend=1.0, crease_angle_deg=120.0)
    np.testing.assert_allclose(soft.corner["shading_normal"], [[0.0, 0.0, 1.0]] * 8, atol=1e-5)


def test_transfer_proxy_normals_flow_and_tangent_including_north_pole() -> None:
    # Quad in XY plane with U along +X and V along +Y, plus a north-pole triangle whose radial normal equals +Y.
    quad = Geometry.polygons(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        corner={
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        }
    )

    # Priority 1: proxy corner["tangent"] pointing along +Y -> flow aligns with +V ([0, 1]) while tangent stays intact.
    proxy_t = quad.replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "tangent": np.tile([[0.0, 1.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        }
    )
    out_flow, rep_flow = shading.transfer_proxy_normals(quad, proxy_t, transfer_flow=True)
    assert rep_flow["wrote_flow"] is True
    assert "wrote_tangent" not in rep_flow
    assert out_flow.corner["flow"].shape == (4, 2)
    np.testing.assert_allclose(out_flow.corner["flow"], [[0.0, 1.0]] * 4, atol=1e-5)
    # MikkTSpace corner["tangent"] is untouched bit-for-bit when transfer_tangent=False.
    np.testing.assert_array_equal(out_flow.corner["tangent"], quad.corner["tangent"])

    # Priority 2: proxy UV flow derivative (no proxy tangent, proxy UV V runs along +X -> flow aligns with +U [1, 0]).
    proxy_uv = Geometry.polygons(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        corner={
            "uv": np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        }
    )
    out_uv_flow, _ = shading.transfer_proxy_normals(quad, proxy_uv, transfer_flow=True)
    np.testing.assert_allclose(out_uv_flow.corner["flow"], [[1.0, 0.0]] * 4, atol=1e-5)

    # Priority 3: analytic meridian tangent with exact north-pole singularity (n == +Y == flow_up_axis).
    pole_mesh = Geometry.polygons(
        [[0.0, 1.0, 0.0], [0.0, 1.0, 0.01], [0.01, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0, 1, 2, 0, 2, 3],
    )
    pole_out, rep_t = shading.transfer_proxy_normals(
        pole_mesh,
        radial_center=[0.0, 0.0, 0.0],
        flow_up_axis=[0.0, 1.0, 0.0],
        transfer_tangent=True,
    )
    assert rep_t["wrote_tangent"] is True
    tan = pole_out.corner["tangent"]
    sn = pole_out.corner["shading_normal"]
    assert tan.shape == (6, 4)
    assert np.isfinite(tan).all()
    np.testing.assert_allclose(np.linalg.norm(tan[:, :3], axis=1), 1.0, atol=1e-5)
    # Every tangent (including exact north-pole vertex 0 where sn == [0, 1, 0]) stays orthogonal to shading_normal.
    dots = np.einsum("ij,ij->i", tan[:, :3], sn)
    np.testing.assert_allclose(dots, 0.0, atol=1e-5)
    # Equator vertex 3 (pos=[0, 0, 1], sn=[0, 0, 1]) points along flow_up_axis [0, 1, 0].
    np.testing.assert_allclose(tan[5, :3], [0.0, 1.0, 0.0], atol=1e-5)

    # transfer_flow without corner["uv"] raises clearly.
    with pytest.raises(ValueError, match="corner\\['uv'\\]"):
        shading.transfer_proxy_normals(pole_mesh, radial_center=[0.0, 0.0, 0.0], transfer_flow=True)


def test_outline_normals_per_point_widths_and_seam_welding() -> None:
    # Split-seam mesh: vertices 0 and 3 share [0, 0, 0]; vertices 2 and 4 share [0, 1, 0]; tip vertex 5 tapers to 0.0.
    mesh = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0, 1, 2, 3, 4, 5],
    )
    per_point = np.array([1.0, 0.8, 0.6, 0.3, 0.4, 0.0], dtype=np.float32)
    out = shading.outline_normals(mesh, widths=per_point)
    # Seam copies (0 & 3) weld via min(1.0, 0.3) = 0.3; (2 & 4) weld via min(0.6, 0.4) = 0.4; tip 5 stays 0.0.
    np.testing.assert_allclose(out.point["outline_width"], [0.3, 0.8, 0.4, 0.3, 0.4, 0.0], atol=1e-6)
    assert out.point["outline_width"].dtype == np.float32

    # Validation rejects negative, NaN, bool, wrong length, and 2D arrays.
    with pytest.raises(ValueError, match=r"widths\[0\].*>= 0"):
        shading.outline_normals(mesh, widths=[-0.1, 0.5, 0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="finite"):
        shading.outline_normals(mesh, widths=[float("nan")] * 6)
    with pytest.raises(TypeError, match="real"):
        shading.outline_normals(mesh, widths=np.ones(6, dtype=bool))
    with pytest.raises(ValueError, match="does not match point count"):
        shading.outline_normals(mesh, widths=[1.0, 0.5])
    with pytest.raises(TypeError, match=r"widths\[0\].*real number"):
        shading.outline_normals(mesh, widths=np.ones((6, 1), dtype=np.float32))


def test_transfer_proxy_normals_ellipsoid_gradient_and_clamped_falloff() -> None:
    # Off-axis point on ellipsoid (x/2)^2 + y^2 + z^2 = 1: p = [sqrt(2), sqrt(2)/2, 0].
    # Exact outward normal is normalize((p - c) / axes**2) = normalize([sqrt(2)/4, sqrt(2)/2, 0]) = [1, 2, 0]/sqrt(5),
    # orthogonal to the surface tangent [-sqrt(2), sqrt(2)/2, 0].
    s2 = float(np.sqrt(2.0))
    p_off = np.array([s2, s2 / 2.0, 0.0], dtype=np.float32)
    tri = Geometry.polygons(np.array([p_off, [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), [0, 1, 2])
    out, _ = shading.transfer_proxy_normals(tri, radial_center=[0.0, 0.0, 0.0], radial_axes=[2.0, 1.0, 1.0])
    expected = np.array([1.0, 2.0, 0.0], dtype=np.float32) / np.sqrt(5.0, dtype=np.float32)
    np.testing.assert_allclose(out.corner["shading_normal"][0], expected, atol=1e-5)
    tangent = np.array([-s2, s2 / 2.0, 0.0], dtype=np.float32)
    assert abs(float(np.dot(out.corner["shading_normal"][0], tangent))) < 1e-5

    # falloff_m > max_distance_m clamps edge0 to 0.0 so distance == 0.0 still receives full weight 1.0.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, 0.025],
            [0.01, 0.0, 0.025],
            [0.0, 0.01, 0.025],
            [0.0, 0.0, 0.05],
            [0.01, 0.0, 0.05],
            [0.0, 0.01, 0.05],
        ],
        dtype=np.float32,
    )
    mesh = Geometry.polygons(pts, list(range(9))).replace(
        corner={"normal": np.tile([[0.0, 0.0, 1.0]], (9, 1)).astype(np.float32)}
    )
    proxy = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"shading_normal": np.tile([[0.0, 1.0, 0.0]], (3, 1)).astype(np.float32)}
    )
    clamped, _ = shading.transfer_proxy_normals(mesh, proxy, blend=1.0, max_distance_m=0.05, falloff_m=0.20)
    sn = clamped.corner["shading_normal"]
    inv_s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(sn[:3], [[0.0, 1.0, 0.0]] * 3, atol=1e-5)
    np.testing.assert_allclose(sn[3:6], [[0.0, inv_s2, inv_s2]] * 3, atol=1e-5)
    np.testing.assert_array_equal(sn[6:9], mesh.corner["normal"][6:9])


def test_transfer_proxy_normals_zero_weight_flow_tangent_and_canceling_proxy_tangent() -> None:
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2, 3], 4
    ).replace(corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)})
    proxy = quad.replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "tangent": np.tile([[0.0, 1.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        }
    )

    # Without pre-existing flow/tangent, blend=0.0 writes zeroed flow [0, 0] and tangent [0, 0, 0, 1].
    zero_out, _ = shading.transfer_proxy_normals(quad, proxy, blend=0.0, transfer_flow=True, transfer_tangent=True)
    np.testing.assert_array_equal(zero_out.corner["flow"], np.zeros((4, 2), dtype=np.float32))
    np.testing.assert_array_equal(
        zero_out.corner["tangent"], np.tile([[0.0, 0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)
    )

    # Partial point weights mask out unselected corners when flow/tangent are uninitialized.
    # Because transfer_tangent=True writes orth_t into corner["tangent"], flow in that new frame is [1, 0].
    part_out, _ = shading.transfer_proxy_normals(
        quad, proxy, weights=[1.0, 0.0, 0.0, 1.0], transfer_flow=True, transfer_tangent=True
    )
    np.testing.assert_allclose(part_out.corner["flow"][[0, 3]], [[1.0, 0.0], [1.0, 0.0]], atol=1e-5)
    np.testing.assert_array_equal(part_out.corner["flow"][[1, 2]], np.zeros((2, 2), dtype=np.float32))
    np.testing.assert_allclose(part_out.corner["tangent"][[0, 3], :3], [[0.0, 1.0, 0.0]] * 2, atol=1e-5)
    np.testing.assert_array_equal(part_out.corner["tangent"][[1, 2]], [[0.0, 0.0, 0.0, 1.0]] * 2)

    # Nearest-surface proxy with canceling corner tangents falls back to meridian tangent, not face normal.
    query_tri = Geometry.polygons(
        [[0.5, 0.0, 0.0], [0.5, 0.01, 0.0], [0.51, 0.0, 0.0]], [0, 1, 2], point_ids=[100, 101, 102]
    )
    cancel_proxy = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]], [0, 1, 2], point_ids=[200, 201, 202]
    ).replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.array([[1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float32),
        }
    )
    cancel_out, _ = shading.transfer_proxy_normals(
        query_tri, cancel_proxy, blend=1.0, flow_up_axis=[0.0, 1.0, 0.0], transfer_tangent=True
    )
    # Vertex 0 lies at the exact midpoint [0.5, 0, 0] of edge (0, 1) where (+X + -X) = 0; meridian fallback gives +Y.
    np.testing.assert_allclose(cancel_out.corner["tangent"][0, :3], [0.0, 1.0, 0.0], atol=1e-5)
    assert abs(float(np.dot(cancel_out.corner["tangent"][0, :3], cancel_out.corner["shading_normal"][0]))) < 1e-5


def test_transfer_proxy_normals_id_collision_double_rotation_and_geometric_backfacing() -> None:
    # 1. Accidental default 0..N-1 ID collision with a 180-deg rotated proxy must fall back to closest_points.
    oct_pts = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float32,
    )
    oct_tris = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.uint32,
    )
    mesh = Geometry.polygons(oct_pts, oct_tris)
    rotated_proxy = Geometry.polygons(-oct_pts, oct_tris[:, [0, 2, 1]])
    # Both share identical default IDs 0..5, yet rotated_proxy is negated in space.
    np.testing.assert_array_equal(mesh.point["id"], rotated_proxy.point["id"])
    transferred, rep = shading.transfer_proxy_normals(mesh, rotated_proxy, blend=1.0)
    corner_pos = oct_pts[mesh.corner["point"]]
    # Outward normals align with radial position (positive dot), never inverted by accidental ID match.
    dots = np.einsum("ij,ij->i", transferred.corner["shading_normal"], corner_pos)
    assert float(dots.min()) > 0.5
    assert rep["backfacing_ratio"] == 0.0

    # 2. transfer_flow=True AND transfer_tangent=True keeps basis_t * flow.x + basis_b * flow.y == orth_t.
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2, 3], 4
    ).replace(corner={"uv": np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)})
    target_t = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    proxy_t = quad.replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "tangent": np.tile([[*target_t.tolist(), 1.0]], (4, 1)).astype(np.float32),
        }
    )
    both, _ = shading.transfer_proxy_normals(quad, proxy_t, transfer_flow=True, transfer_tangent=True)
    sn = both.corner["shading_normal"]
    tan = both.corner["tangent"]
    flow = both.corner["flow"]
    bitan = np.cross(sn, tan[:, :3]) * tan[:, 3:4]
    reconstructed = tan[:, :3] * flow[:, 0:1] + bitan * flow[:, 1:2]
    np.testing.assert_allclose(reconstructed, np.tile(target_t, (4, 1)), atol=1e-5)

    # 3. backfacing_ratio checks true geometric face normals even when pre-authored corner["normal"] is inverted.
    inverted_authored = quad.replace(corner={"normal": np.tile([[0.0, 0.0, -1.0]], (4, 1)).astype(np.float32)})
    pos_proxy = quad.replace(corner={"shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)})
    neg_proxy = quad.replace(corner={"shading_normal": np.tile([[0.0, 0.0, -1.0]], (4, 1)).astype(np.float32)})
    _, rep_front = shading.transfer_proxy_normals(inverted_authored, pos_proxy, blend=1.0)
    _, rep_back = shading.transfer_proxy_normals(inverted_authored, neg_proxy, blend=1.0)
    assert rep_front["backfacing_ratio"] == 0.0
    assert rep_back["backfacing_ratio"] == 1.0


def test_transfer_proxy_normals_morph_id_match_chained_flow_and_tilted_normal() -> None:
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2, 3], 4
    ).replace(corner={"uv": np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)})
    target_t = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    proxy_t = quad.replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "tangent": np.tile([[*target_t.tolist(), 1.0]], (4, 1)).astype(np.float32),
        }
    )

    # 1. Same-topology smooth 2cm tangential morph keeps ID-matched per-vertex authored normals.
    morph_pts = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        dtype=np.float32,
    )
    morph_base = Geometry.polygons(morph_pts, [0, 1, 2, 3], 4)
    shifted_pts = morph_pts + np.array([0.02, 0.0, 0.0], dtype=np.float32)
    distinct_sn = np.array(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 0.9949874], [0.0, 0.1, 0.9949874], [0.1, 0.1, 0.9899495]],
        dtype=np.float32,
    )
    morphed_proxy = morph_base.replace(point={"position": shifted_pts}, corner={"shading_normal": distinct_sn})
    morphed_out, _ = shading.transfer_proxy_normals(morph_base, morphed_proxy, blend=1.0)
    np.testing.assert_allclose(morphed_out.corner["shading_normal"], distinct_sn, atol=1e-5)

    # 2. Chained 2-step transfer_flow preserves diagonal flow sign without Y inversion (with and without tangent).
    step1_no_tan, _ = shading.transfer_proxy_normals(quad, proxy_t, transfer_flow=True)
    step2_no_tan, _ = shading.transfer_proxy_normals(quad, step1_no_tan, transfer_flow=True)
    np.testing.assert_allclose(step1_no_tan.corner["flow"], np.tile([0.6, 0.8], (4, 1)), atol=1e-5)
    np.testing.assert_allclose(step2_no_tan.corner["flow"], step1_no_tan.corner["flow"], atol=1e-5)

    quad_with_mikkt = quad.replace(corner={"tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)})
    step1_tan, _ = shading.transfer_proxy_normals(quad_with_mikkt, proxy_t, transfer_flow=True)
    step2_tan, _ = shading.transfer_proxy_normals(quad_with_mikkt, step1_tan, transfer_flow=True)
    np.testing.assert_allclose(step2_tan.corner["flow"], step1_tan.corner["flow"], atol=1e-5)

    # 3. Tilted shading_normal without corner["tangent"]: shader projection matches orth_t without foreshortening.
    tilted_n = np.array([math.sqrt(3.0) / 2.0, 0.0, 0.5], dtype=np.float32)  # 60-deg tilt toward +X
    tilt_e1 = np.array([-0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    tilt_e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    desired_t = (tilt_e1 + tilt_e2) / math.sqrt(2.0)
    tilted_proxy = quad.replace(
        corner={
            "shading_normal": np.tile([tilted_n], (4, 1)).astype(np.float32),
            "tangent": np.tile([[*desired_t.tolist(), 1.0]], (4, 1)).astype(np.float32),
        }
    )
    tilted_out, _ = shading.transfer_proxy_normals(quad, tilted_proxy, blend=1.0, transfer_flow=True)
    f = tilted_out.corner["flow"][0].astype(np.float64)
    raw_t = np.array([1.0, 0.0, 0.0]) * f[0] + np.array([0.0, 1.0, 0.0]) * f[1]
    n64 = tilted_n.astype(np.float64)
    proj_t = raw_t - n64 * float(np.dot(raw_t, n64))
    proj_t /= float(np.linalg.norm(proj_t))
    np.testing.assert_allclose(proj_t, desired_t, atol=1e-5)


def test_transfer_proxy_normals_authored_crease_preservation_and_outline_mapping_validation() -> None:
    # 90-degree ridge with pre-existing authored smooth normals: crease_angle_deg must NOT snap creased corners.
    ridge = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0],
            [1.0, 1.0, -1.0],
        ],
        [0, 1, 2, 3, 1, 4, 5, 2],
        4,
    )
    authored = np.tile([[0.0, 1.0, 0.0]], (8, 1)).astype(np.float32)
    ridge_authored = ridge.replace(corner={"normal": authored})
    proxy = Geometry.polygons([[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]], [0, 1, 2]).replace(
        corner={"shading_normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32)}
    )

    out, rep = shading.transfer_proxy_normals(ridge_authored, proxy, blend=0.01, crease_angle_deg=45.0)
    # Creased corners [1, 2, 4, 7] stay bit-for-bit at authored [0, 1, 0]; only 4 non-creased corners update.
    np.testing.assert_array_equal(out.corner["shading_normal"][[1, 2, 4, 7]], authored[[1, 2, 4, 7]])
    assert rep["updated_corners"] == 4
    assert 0.0 < rep["max_angle_deg"] < 2.0

    # Mapping widths in outline_normals validates negative, NaN, inf, and bool on both populated and empty meshes.
    reg_mesh = ridge.replace(face={"region/top": [True, False]})
    empty = Geometry(
        point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    for target in (reg_mesh, empty):
        for bad_val in (-0.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="widths"):
                shading.outline_normals(target, widths={"top": bad_val})
        with pytest.raises(TypeError, match="widths"):
            shading.outline_normals(target, widths={"top": True})


def test_outline_normals_z_offsets_polymorphic_welding_and_validation() -> None:
    # Split-seam mesh: vertices 0 & 3 share [0, 0, 0]; vertices 2 & 4 share [0, 1, 0].
    mesh = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0, 1, 2, 3, 4, 5],
    ).replace(face={"region/a": [True, False], "region/b": [False, True]})

    # Scalar signed z_offset fills every point.
    out_scalar = shading.outline_normals(mesh, z_offsets=-0.004)
    assert out_scalar.point["outline_z"].dtype == np.float32
    np.testing.assert_allclose(out_scalar.point["outline_z"], [-0.004] * 6, atol=1e-6)

    # Region mapping averages overlapping assigned regions across welded seam groups; unassigned stays 0.0.
    out_map = shading.outline_normals(mesh, z_offsets={"a": 0.004, "b": 0.008})
    np.testing.assert_allclose(out_map.point["outline_z"], [0.006, 0.004, 0.006, 0.006, 0.006, 0.008], atol=1e-6)
    out_partial = shading.outline_normals(mesh, z_offsets={"a": -0.002})
    np.testing.assert_allclose(out_partial.point["outline_z"], [-0.002, -0.002, -0.002, -0.002, -0.002, 0.0], atol=1e-6)

    # Per-point sequence welds coincident seam positions via mean.
    out_seq = shading.outline_normals(mesh, z_offsets=[0.01, -0.005, 0.002, 0.004, 0.006, 0.0])
    np.testing.assert_allclose(out_seq.point["outline_z"], [0.007, -0.005, 0.004, 0.007, 0.004, 0.0], atol=1e-6)

    # Empty mesh handles widths + z_offsets together and still validates unknown region names.
    empty = Geometry(
        point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={
            "id": np.empty(0, dtype=np.uint64),
            "size": np.empty(0, dtype=np.uint32),
            "region/a": np.empty(0, dtype=bool),
        },
    )
    out_empty = shading.outline_normals(empty, widths={"a": 0.5}, z_offsets={"a": 0.002})
    assert out_empty.point["outline_width"].shape == (0,)
    assert out_empty.point["outline_z"].shape == (0,)

    with pytest.raises(ValueError, match="no region"):
        shading.outline_normals(empty, z_offsets={"missing": 0.001})
    with pytest.raises(TypeError, match="z_offsets"):
        shading.outline_normals(mesh, z_offsets=True)
    with pytest.raises(ValueError, match="finite"):
        shading.outline_normals(mesh, z_offsets=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        shading.outline_normals(mesh, z_offsets=[float("inf")] * 6)
    with pytest.raises(ValueError, match="does not match point count"):
        shading.outline_normals(mesh, z_offsets=[0.001, 0.002])
    with pytest.raises(TypeError, match=r"z_offsets\[0\].*real number"):
        shading.outline_normals(mesh, z_offsets=np.zeros((6, 1), dtype=np.float32))


def test_transfer_proxy_normals_blend_weight_and_backfacing_ratio() -> None:
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(corner={"normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)})
    proxy_up = quad.replace(corner={"shading_normal": np.tile([[0.0, 1.0, 0.0]], (4, 1)).astype(np.float32)})

    # Per-point blend_weight gradient: 0.0 stays bit-exact at base normal, 0.5 bisects, 1.0 matches proxy.
    out, rep = shading.transfer_proxy_normals(quad, proxy_up, blend=1.0, blend_weight=[0.0, 0.5, 1.0, 0.0])
    sn = out.corner["shading_normal"]
    np.testing.assert_array_equal(sn[[0, 3]], quad.corner["normal"][[0, 3]])
    inv_s2 = float(1.0 / np.sqrt(2.0))
    np.testing.assert_allclose(sn[1], [0.0, inv_s2, inv_s2], atol=1e-5)
    np.testing.assert_allclose(sn[2], [0.0, 1.0, 0.0], atol=1e-5)
    assert rep["updated_corners"] == 2
    assert rep["backfacing_ratio"] == pytest.approx(0.0)

    # Scalar blend_weight multiplies blend cleanly.
    out_scalar, rep_scalar = shading.transfer_proxy_normals(quad, proxy_up, blend=1.0, blend_weight=0.5)
    np.testing.assert_allclose(out_scalar.corner["shading_normal"], [[0.0, inv_s2, inv_s2]] * 4, atol=1e-5)
    assert rep_scalar["updated_corners"] == 4
    assert rep_scalar["backfacing_ratio"] == pytest.approx(0.0)

    # backfacing_ratio reports exact fraction of corners with dot(shading_normal, geometric_normal) < 0.0.
    flipped_proxy = quad.replace(
        corner={
            "shading_normal": np.array(
                [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        }
    )
    _, rep_half = shading.transfer_proxy_normals(quad, flipped_proxy, blend=1.0)
    assert rep_half["backfacing_ratio"] == pytest.approx(0.5)

    all_flipped = quad.replace(corner={"shading_normal": np.tile([[0.0, 0.0, -1.0]], (4, 1)).astype(np.float32)})
    _, rep_all = shading.transfer_proxy_normals(quad, all_flipped, blend=1.0)
    assert rep_all["backfacing_ratio"] == pytest.approx(1.0)

    # Validation rejects bool, out-of-range, non-finite, wrong-length, and 2D blend_weight.
    with pytest.raises(TypeError, match="blend_weight"):
        shading.transfer_proxy_normals(quad, proxy_up, blend_weight=True)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="blend_weight"):
            shading.transfer_proxy_normals(quad, proxy_up, blend_weight=bad)
    with pytest.raises(ValueError, match="does not match point count"):
        shading.transfer_proxy_normals(quad, proxy_up, blend_weight=[0.5, 0.5])
    with pytest.raises(ValueError, match=r"blend_weight\[2\].*in \[0, 1\]"):
        shading.transfer_proxy_normals(quad, proxy_up, blend_weight=[0.0, 0.5, 1.2, 0.0])
    with pytest.raises(TypeError, match=r"blend_weight\[0\].*real number"):
        shading.transfer_proxy_normals(quad, proxy_up, blend_weight=np.ones((4, 1), dtype=np.float32))


def test_outline_normals_scalar_width_and_bake_ao_faceless_error() -> None:
    mesh = _two_face_mesh()
    out = shading.outline_normals(mesh, widths=0.4)
    np.testing.assert_allclose(out.point["outline_width"], np.full(4, 0.4, dtype=np.float32))
    out_zero = shading.outline_normals(mesh, widths=0.0)
    np.testing.assert_allclose(out_zero.point["outline_width"], np.zeros(4, dtype=np.float32))

    with pytest.raises(TypeError, match="widths"):
        shading.outline_normals(mesh, widths=True)
    with pytest.raises(ValueError, match="widths"):
        shading.outline_normals(mesh, widths=-0.2)
    with pytest.raises(ValueError, match="widths"):
        shading.outline_normals(mesh, widths=float("nan"))

    # Faceless edge-curve geometry raises an actionable ValueError in bake_ao instead of bare KeyError.
    faceless = Geometry(
        point={
            "id": np.array([0, 1], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
    )
    with pytest.raises(ValueError, match="polygonal geometry with at least one face"):
        shading.bake_ao(faceless)
    # Faceless occluder is skipped cleanly instead of raising KeyError.
    ao_mesh, rep = shading.bake_ao(mesh, occluders=[faceless], rays=8)
    assert len(ao_mesh.point["ao"]) == 4
    assert rep["occluder_triangles"] == 0


def test_bake_ao_thin_occluder_independent_of_max_distance() -> None:
    floor = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2, 0, 2, 3])
    lid = Geometry.polygons(
        [[-10.0, -10.0, 2e-5], [10.0, -10.0, 2e-5], [10.0, 10.0, 2e-5], [-10.0, 10.0, 2e-5]],
        [0, 1, 2, 0, 2, 3],
    )
    ao_short, _ = shading.bake_ao(floor, occluders=[lid], rays=32, max_distance_m=0.1, seed=42)
    ao_long, _ = shading.bake_ao(floor, occluders=[lid], rays=32, max_distance_m=0.25, seed=42)
    assert float(ao_short.point["ao"].max()) < 0.05
    assert float(ao_long.point["ao"].max()) < 0.05
    np.testing.assert_allclose(ao_short.point["ao"], ao_long.point["ao"], atol=1e-6)


def test_bake_ao_concave_crease_and_sealed_inward_box() -> None:
    # 90-degree concave crease along x=0, z=0, y in [-2, 2]:
    # vertex 1 = (0, 0, 0) is an interior crease vertex; vertex 4 = (1.5, 0, 0) is mid-floor.
    crease_pts = np.array(
        [
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.5, -2.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 2.0, 0.0],
            [3.0, -2.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 2.0, 0.0],
            [0.0, -2.0, 2.0],
            [0.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    crease_tris = [
        0,
        3,
        4,
        0,
        4,
        1,
        1,
        4,
        5,
        1,
        5,
        2,
        3,
        6,
        7,
        3,
        7,
        4,
        4,
        7,
        8,
        4,
        8,
        5,
        0,
        1,
        10,
        0,
        10,
        9,
        1,
        2,
        11,
        1,
        11,
        10,
    ]
    crease_mesh = Geometry.polygons(crease_pts, crease_tris)
    crease_ao, _ = shading.bake_ao(crease_mesh, rays=128, max_distance_m=3.0, seed=7)
    ao_crease = float(crease_ao.point["ao"][1])
    ao_floor = float(crease_ao.point["ao"][4])
    assert ao_crease < 0.78
    assert ao_crease < ao_floor - 0.1

    # Sealed inward-facing cube [0, 1]^3 must report AO == 0.0 at every corner.
    cube_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    cube_tris = [
        0,
        1,
        2,
        0,
        2,
        3,
        4,
        6,
        5,
        4,
        7,
        6,
        0,
        4,
        5,
        0,
        5,
        1,
        3,
        2,
        6,
        3,
        6,
        7,
        0,
        3,
        7,
        0,
        7,
        4,
        1,
        5,
        6,
        1,
        6,
        2,
    ]
    cavity_mesh = Geometry.polygons(cube_pts, cube_tris)
    cavity_ao, _ = shading.bake_ao(cavity_mesh, rays=64, max_distance_m=3.0, seed=7)
    np.testing.assert_array_equal(cavity_ao.point["ao"], np.zeros(8, dtype=np.float32))


def test_recompute_normals_reflex_corner_weights_270_degrees() -> None:
    # Concave L-shaped hexagon in XY (normal +Z) with a 270 deg reflex interior corner at vertex 3 = (1, 1, 0),
    # joined along edge (2, 1, 0)-(1, 1, 0) to a vertical quad (normal -Y) with a 90 deg corner at vertex 3.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    corners = np.array([0, 1, 2, 3, 4, 5, 3, 2, 7, 6], dtype=np.uint32)
    sizes = np.array([6, 4], dtype=np.uint32)
    mesh = Geometry.polygons(pts, corners, sizes)
    out = shading.recompute_normals(mesh, weld=True)
    # 270 deg * (0, 0, 1) + 90 deg * (0, -1, 0) -> normalize((0, -1, 3)) = (0, -1/sqrt(10), 3/sqrt(10)).
    expected = np.array([0.0, -1.0 / math.sqrt(10.0), 3.0 / math.sqrt(10.0)], dtype=np.float32)
    reflex_corners = np.flatnonzero(out.corner["point"] == 3)
    assert len(reflex_corners) == 2
    for idx in reflex_corners:
        np.testing.assert_allclose(out.corner["normal"][idx], expected, atol=1e-5)


def _hemisphere_grid(nx: int, ny: int, *, bump: float = 0.025, point_id_offset: int = 0) -> Geometry:
    """Smooth dome with a central nose-like bump and named upper/lower/cavity face regions."""
    u = np.linspace(-0.75, 0.75, nx, dtype=np.float64)
    v = np.linspace(-0.75, 0.75, ny, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    r = 0.10
    x = r * np.sin(uu) * np.cos(vv * 0.6)
    y = 0.08 + r * np.sin(vv)
    z = r * np.cos(uu) * np.cos(vv * 0.6) + bump * np.exp(-((uu / 0.18) ** 2 + ((vv - 0.05) / 0.18) ** 2))
    positions = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    quads = [
        [j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
        for j in range(ny - 1)
        for i in range(nx - 1)
    ]
    n_faces = len(quads)
    centers_y = np.array([positions[q, 1].mean() for q in quads])
    centers_x = np.array([positions[q, 0].mean() for q in quads])
    lower = centers_y < 0.045
    cavity = (np.abs(centers_x) < 0.015) & (centers_y >= 0.055) & (centers_y < 0.072)
    upper = ~(lower | cavity)
    g = Geometry.polygons(
        positions,
        quads,
        4,
        point_ids=np.arange(point_id_offset, point_id_offset + len(positions), dtype=np.uint64),
        face_ids=np.arange(point_id_offset, point_id_offset + n_faces, dtype=np.uint64),
    ).replace(face={"region/upper": upper, "region/lower": lower, "region/cavity": cavity})
    out = shading.recompute_normals(g)
    assert isinstance(out, Geometry)
    return out


def test_fit_normal_field_replays_across_subdivision_and_regions(tmp_path: Path) -> None:
    fine = _hemisphere_grid(25, 25, point_id_offset=1000)
    coarse = _hemisphere_grid(13, 13, point_id_offset=50000)

    # Composite two-dome shading target that a single ellipsoid cannot represent.
    h, _ = shading.transfer_proxy_normals(fine, radial_center=(0.0, 0.08, 0.0))
    proxy, _ = shading.transfer_proxy_normals(h, radial_center=(0.0, 0.06, -0.02), blend=0.6)

    fitted = shading.fit_normal_field(
        fine,
        proxy,
        faces={"exclude": ["cavity"]},
        mirror=True,
        holdout_fraction=0.15,
        seed=7,
    )
    field = fitted["field"]
    # Compact JSON-serializable spatial basis: no source mesh, vertex IDs, or per-vertex directions.
    roundtripped = json.loads(json.dumps(field))
    assert set(roundtripped) == {"origin", "scale", "centers", "coefficients", "bias", "linear", "mirror"}
    assert roundtripped["mirror"] is True
    assert len(roundtripped["centers"]) < len(fine.point["id"]) // 4
    assert fitted["error_deg"]["p95"] < 1.5
    assert fitted["holdout_error_deg"] is not None
    assert fitted["holdout_error_deg"]["p95"] < 2.0
    assert set(fitted["region_errors_deg"]) == {"upper", "lower"}
    assert fitted["region_errors_deg"]["upper"]["p95"] < 1.5

    # Replay on a different subdivision level (different vertex count and IDs) with region fading and hard exclusion.
    out, rep = shading.transfer_proxy_normals(
        coarse,
        field=roundtripped,
        fade_m={"lower": 0.035, "cavity": 0.0},
    )
    assert rep["updated_corners"] > 0
    assert rep["warnings"] == []
    # Geometric normals stay untouched bit-for-bit.
    np.testing.assert_array_equal(out.corner["normal"], coarse.corner["normal"])

    # Compare replayed normals on interior `upper` against the true composite target evaluated on `coarse`.
    h_c, _ = shading.transfer_proxy_normals(coarse, radial_center=(0.0, 0.08, 0.0))
    target_c, _ = shading.transfer_proxy_normals(h_c, radial_center=(0.0, 0.06, -0.02), blend=0.6)
    face_of = np.repeat(np.arange(len(coarse.face["size"])), coarse.face["size"])
    c_pos = coarse.point["position"][coarse.corner["point"]]
    np.testing.assert_array_equal(
        out.corner["shading_normal"][coarse.face["region/lower"][face_of]],
        coarse.corner["normal"][coarse.face["region/lower"][face_of]],
    )
    np.testing.assert_array_equal(
        out.corner["shading_normal"][coarse.face["region/cavity"][face_of]],
        coarse.corner["normal"][coarse.face["region/cavity"][face_of]],
    )
    deep_upper = coarse.face["region/upper"][face_of] & (c_pos[:, 1] > 0.095)
    dots = np.clip(
        np.einsum("ij,ij->i", out.corner["shading_normal"][deep_upper], target_c.corner["shading_normal"][deep_upper]),
        -1.0,
        1.0,
    )
    assert float(np.percentile(np.degrees(np.arccos(dots)), 95)) < 2.0

    # Cold recipe replay without `proxy` works both inline and via a `Data` slot.
    lib = kata.Library(tmp_path / "lib")
    mesh_asset = lib.add("part/coarse", coarse, kind="geometry", source="test", author="test", license="MIT")
    field_asset = lib.add(
        "data/field", kata.Data(roundtripped), kind="data", source="test", author="test", license="MIT"
    )
    c = (
        kata.Character(lib)
        .apply(source.load, "part/coarse", id="load", value=mesh_asset)
        .apply(
            shading.transfer_proxy_normals,
            "part/coarse",
            id="inline",
            field=roundtripped,
            fade_m={"lower": 0.035, "cavity": 0.0},
        )
        .apply(source.load, "data/field", id="load_field", value=field_asset)
        .apply(
            shading.transfer_proxy_normals,
            "part/slot_out",
            id="from_slot",
            geometry=kata.At("part/coarse", "load"),
            field="data/field",
            fade_m={"lower": 0.035, "cavity": 0.0},
        )
    )
    kata.save(c, tmp_path / "saved", cache="none")
    reopened = kata.open(tmp_path / "saved", lib, cache=False)
    live_g = c["part/coarse"]
    cold_g = reopened["part/coarse"]
    slot_g = reopened["part/slot_out"]
    assert isinstance(live_g, Geometry)
    assert isinstance(cold_g, Geometry)
    assert isinstance(slot_g, Geometry)
    np.testing.assert_array_equal(cold_g.corner["shading_normal"], live_g.corner["shading_normal"])
    np.testing.assert_array_equal(slot_g.corner["shading_normal"], live_g.corner["shading_normal"])


def test_fit_normal_field_asymmetric_thin_walls_and_uv_seams() -> None:
    # 1. Off-center asymmetric normal field fits accurately with mirror=False (self-fit without separate proxy).
    u = np.linspace(0.2, 0.5, 11, dtype=np.float64)
    v = np.linspace(0.1, 0.4, 11, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu, vv, np.zeros_like(uu)], axis=-1).reshape(-1, 3).astype(np.float32)
    quads = [[j * 11 + i, j * 11 + i + 1, (j + 1) * 11 + i + 1, (j + 1) * 11 + i] for j in range(10) for i in range(10)]
    sheet = shading.recompute_normals(Geometry.polygons(pts, quads, 4))
    cpos = sheet.point["position"][sheet.corner["point"]].astype(np.float64)
    asym = np.column_stack([0.6 * (cpos[:, 0] - 0.25), -0.4 * (cpos[:, 1] - 0.2), np.ones(len(cpos))])
    asym /= np.linalg.norm(asym, axis=1, keepdims=True)
    sheet_shaded = sheet.replace(corner={"shading_normal": asym.astype(np.float32)})
    fit_asym = shading.fit_normal_field(sheet_shaded, mirror=False, holdout_fraction=0.2, seed=3)
    assert fit_asym["error_deg"]["p95"] < 1.0
    assert fit_asym["holdout_error_deg"] is not None
    assert fit_asym["holdout_error_deg"]["p95"] < 1.0

    # 2. Split UV seam: duplicate vertices along x = 0.35 receive bit-identical field normals.
    left_pts = [[0.2, 0.0, 0.0], [0.35, 0.0, 0.0], [0.35, 0.2, 0.0], [0.2, 0.2, 0.0]]
    right_pts = [[0.35, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.2, 0.0], [0.35, 0.2, 0.0]]
    seamed = Geometry.polygons(left_pts + right_pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4)
    seamed_out, _ = shading.transfer_proxy_normals(seamed, field=fit_asym["field"])
    seamed_sn = seamed_out.corner["shading_normal"]
    np.testing.assert_allclose(seamed_sn[1], seamed_sn[4], atol=1e-6)
    np.testing.assert_allclose(seamed_sn[2], seamed_sn[7], atol=1e-6)

    # 3. Thin double-sided wall (front & back 2 mm apart with opposing normals): min_dot protects back wall,
    # and fitting both walls together surfaces a high-residual warning instead of staying silent.
    front = [[0.0, 0.0, 0.002], [0.1, 0.0, 0.002], [0.1, 0.1, 0.002], [0.0, 0.1, 0.002]]
    back = [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.1, 0.0], [0.1, 0.0, 0.0]]
    thin = shading.recompute_normals(
        Geometry.polygons(front + back, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(
            face={"region/front": [True, False], "region/back": [False, True]}
        )
    )
    fit_front = shading.fit_normal_field(thin, faces="front", holdout_fraction=0.0)
    protected, _ = shading.transfer_proxy_normals(thin, field=fit_front["field"], min_dot=0.0, min_dot_softness=0.1)
    np.testing.assert_allclose(protected.corner["shading_normal"][:4], [[0.0, 0.0, 1.0]] * 4, atol=1e-5)
    np.testing.assert_array_equal(protected.corner["shading_normal"][4:], thin.corner["normal"][4:])

    fit_both = shading.fit_normal_field(thin, spacing_m=0.05, holdout_fraction=0.0)
    assert fit_both["warnings"], "conflicting thin-wall fit must report a warning"

    # 4. Zero regularization with mirror=True (including midline c_x == 0 centers) solves cleanly without fallback.
    dome = _hemisphere_grid(13, 13)
    fit_reg0 = shading.fit_normal_field(dome, mirror=True, regularization=0.0, holdout_fraction=0.0)
    assert fit_reg0["error_deg"]["p95"] < 1.0


def test_fit_normal_field_position_midline_and_fit_dict_guards(tmp_path: Path) -> None:
    mesh_g = _hemisphere_grid(13, 13)
    proxy, _ = shading.transfer_proxy_normals(mesh_g, radial_center=(0.0, 0.08, 0.0))
    fit = shading.fit_normal_field(mesh_g, proxy, faces={"exclude": ["cavity"]}, mirror=True, holdout_fraction=0.0)

    # 1. Applying a fitted field after moving the mesh warns about position/rest pose (not min_dot).
    for dy in (0.05, 1.4):
        moved = mesh_g.replace(
            point={"position": mesh_g.point["position"] + np.array([0.0, dy, 0.0], dtype=np.float32)}
        )
        _, rep_moved = shading.transfer_proxy_normals(moved, field=fit["field"], fade_m={"cavity": 0.0})
        assert any("not in the position or rest pose" in w for w in rep_moved["warnings"]), rep_moved["warnings"]
        assert not any("min_dot" in w for w in rep_moved["warnings"]), rep_moved["warnings"]

    # 2. Passing the whole fit result dict instead of fit["field"] gives a direct hint (direct and Character.apply).
    with pytest.raises(ValueError, match=r'pass fit\["field"\]'):
        shading.transfer_proxy_normals(mesh_g, field=fit)
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("part/dome", mesh_g, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "part/dome", id="load", value=asset)
    with pytest.raises(kata.Refused, match=r'pass fit\["field"\]'):
        c.apply(shading.transfer_proxy_normals, "part/dome", id="bad_field", field=fit)

    # 3. mirror=True on an off-midline mesh warns explicitly about X = 0 midline offset.
    for dx in (0.02, 0.3):
        shifted = mesh_g.replace(
            point={"position": mesh_g.point["position"] + np.array([dx, 0.0, 0.0], dtype=np.float32)}
        )
        shifted_px = proxy.replace(
            point={"position": proxy.point["position"] + np.array([dx, 0.0, 0.0], dtype=np.float32)}
        )
        fit_off = shading.fit_normal_field(shifted, shifted_px, mirror=True, holdout_fraction=0.0)
        assert any("off the midline" in w for w in fit_off["warnings"]), fit_off["warnings"]


def test_transfer_proxy_normals_region_continuity_fade_and_validation() -> None:
    mesh_g = _hemisphere_grid(13, 13)
    proxy_up = mesh_g.replace(
        corner={"shading_normal": np.tile([[0.0, 0.0, 1.0]], (len(mesh_g.corner["point"]), 1)).astype(np.float32)}
    )
    fit = shading.fit_normal_field(mesh_g, proxy_up, holdout_fraction=0.0)

    # 1. region= stays point-based (no split hard edges on shared boundary vertices).
    out_reg, _ = shading.transfer_proxy_normals(mesh_g, radial_center=(0.0, 0.08, 0.0), region="upper")
    pts = mesh_g.corner["point"].astype(np.intp)
    sn = out_reg.corner["shading_normal"].astype(np.float64)
    mean_v = np.zeros((len(mesh_g.point["id"]), 3), dtype=np.float64)
    np.add.at(mean_v, pts, sn)
    mean_v /= np.maximum(np.linalg.norm(mean_v, axis=1, keepdims=True), 1e-12)
    split_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", sn, mean_v[pts]), -1.0, 1.0)))
    assert float(split_deg.max()) < 1e-4

    # 2. fade_m preserves existing corner["shading_normal"] when called a second time.
    face_of = np.repeat(np.arange(len(mesh_g.face["size"])), mesh_g.face["size"])
    first, _ = shading.transfer_proxy_normals(mesh_g, radial_center=(0.0, 0.08, 0.0))
    second, _ = shading.transfer_proxy_normals(first, field=fit["field"], fade_m={"lower": 0.025})
    lower_corners = mesh_g.face["region/lower"][face_of]
    np.testing.assert_array_equal(
        second.corner["shading_normal"][lower_corners], first.corner["shading_normal"][lower_corners]
    )

    # 3. Scalar fade_m with faces selector and validation checks.
    out_fade, _ = shading.transfer_proxy_normals(mesh_g, proxy_up, faces="upper", fade_m=0.04)
    np.testing.assert_array_equal(
        out_fade.corner["shading_normal"][~mesh_g.face["region/upper"][face_of]],
        mesh_g.corner["normal"][~mesh_g.face["region/upper"][face_of]],
    )
    cpos = mesh_g.point["position"][mesh_g.corner["point"]]
    deep = mesh_g.face["region/upper"][face_of] & (cpos[:, 1] > 0.12)
    np.testing.assert_allclose(out_fade.corner["shading_normal"][deep], [[0.0, 0.0, 1.0]] * int(deep.sum()), atol=1e-5)

    with pytest.raises(ValueError, match="at most one"):
        shading.transfer_proxy_normals(mesh_g, proxy_up, field=fit["field"])
    with pytest.raises(ValueError, match="at most one"):
        shading.transfer_proxy_normals(mesh_g, field=fit["field"], radial_center=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="at most one"):
        shading.transfer_proxy_normals(mesh_g, faces="upper", region="upper")
    with pytest.raises(ValueError, match="fade_m"):
        shading.transfer_proxy_normals(mesh_g, fade_m=0.02)
    with pytest.raises(ValueError, match="no region"):
        shading.transfer_proxy_normals(mesh_g, fade_m={"missing": 0.02})
    with pytest.raises(ValueError, match="unknown keys"):
        shading.transfer_proxy_normals(mesh_g, field={**fit["field"], "typo": 1})
    with pytest.raises(ValueError, match="missing required keys"):
        shading.transfer_proxy_normals(mesh_g, field={"origin": [0, 0, 0]})
    with pytest.raises(ValueError, match="max_distance_m requires proxy"):
        shading.fit_normal_field(mesh_g, max_distance_m=0.01)
    no_normals = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match="shading_normal"):
        shading.fit_normal_field(no_normals)
