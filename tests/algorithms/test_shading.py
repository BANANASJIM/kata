"""Tests for C11 shading algorithms (`kata.algorithms.shading`) and fingerprint isolation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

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
    assert kata.algorithm.find("preset/cloth", 1, lib) is None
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


def test_material_set_generic_draw_validation() -> None:
    with pytest.raises(ValueError, match="blend_mode"):
        shading.material_set(draw={"blend_mode": "screen"})
    with pytest.raises(TypeError, match="stencil"):
        shading.material_set(draw={"stencil": 1})
    with pytest.raises(ValueError, match="cast_shadow"):
        shading.material_set(draw={"cast_shadow": [4]})
    with pytest.raises(ValueError, match="receive_shadow"):
        shading.material_set(draw={"receive_shadow": {"layer": 4}})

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
    assert rep_miss == {"assigned": 0, "missing": [999, -5]}

    untouched_r, rep_empty = shading.assign_material(mesh, material="material/ghost", region="empty")
    assert untouched_r is mesh
    assert rep_empty == {"assigned": 0, "missing": []}

    # Whole-part assignment, region override, scalar face ID, and repeated assignment without duplicates.
    whole, rep = shading.assign_material(mesh, material="material/body")
    assert whole.whole["materials"] == ("material/body",)
    assert whole.face["material"].dtype == np.uint16
    assert whole.face["material"].tolist() == [0, 0]
    assert rep == {"assigned": 2, "missing": []}

    by_region, rep_r = shading.assign_material(whole, material="material/trim", region="trim")
    assert by_region.whole["materials"] == ("material/body", "material/trim")
    assert by_region.face["material"].tolist() == [0, 1]
    assert rep_r == {"assigned": 1, "missing": []}

    by_scalar, rep_s = shading.assign_material(by_region, material="material/trim", faces=10)
    assert by_scalar.whole["materials"] == ("material/body", "material/trim")
    assert by_scalar.face["material"].tolist() == [1, 1]
    assert rep_s == {"assigned": 1, "missing": []}

    by_ids, rep_id = shading.assign_material(by_region, material="material/accent", faces=[10, 999, -1])
    assert by_ids.whole["materials"] == ("material/body", "material/trim", "material/accent")
    assert by_ids.face["material"].tolist() == [2, 1]
    assert rep_id == {"assigned": 1, "missing": [999, -1]}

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
    assert rep == {"assigned": 1, "missing": [17224402621524736312, -1, 1 << 64]}
    assert out.face["material"].tolist() == [1, 0, 0]

    out_scalar, rep_scalar = shading.assign_material(out, material="material/accent", faces=17224402621524736311)
    assert rep_scalar == {"assigned": 1, "missing": []}
    assert out_scalar.face["material"].tolist() == [1, 2, 0]

    # Object ndarray and 0D uint64 ndarray preserve exact 64-bit values.
    out_obj, rep_obj = shading.assign_material(
        out_scalar,
        material="material/trim",
        faces=np.array([4344012266905410560, 17224402621524736312], dtype=object),
    )
    assert rep_obj == {"assigned": 1, "missing": [17224402621524736312]}
    assert out_obj.face["material"].tolist() == [1, 2, 1]

    out_0d, rep_0d = shading.assign_material(
        out_obj,
        material="material/accent",
        faces=np.array(4344012266905410560, dtype=np.uint64),
    )
    assert rep_0d == {"assigned": 1, "missing": []}
    assert out_0d.face["material"].tolist() == [1, 2, 2]

    bad_types = (
        True,
        np.bool_(1),
        [True],
        [np.bool_(1)],
        [1.5],
        "12",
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
