"""Deform algorithms (`deform_field`, `deform`, `deform_residual`, `displace`, `deform_skeleton`) and queries."""

import shutil
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import connect, deform, shape, source, topology, volume
from kata.core.algorithm import QUERIES, TABLE, registered
from tests.algorithms.face_fixtures import face_mask


def _cylinder(
    radius: float,
    span: tuple[float, float],
    *,
    rings: int = 7,
    sides: int = 12,
    id_base: int = 0,
) -> kata.Geometry:
    """An open 3D cylinder mesh along Y with smooth normals and distinct stable IDs."""
    ys = np.linspace(span[0], span[1], rings)
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    positions = np.array(
        [[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in angles],
        dtype=np.float32,
    )
    normals = np.array(
        [[np.cos(a), 0.0, np.sin(a)] for _ in ys for a in angles],
        dtype=np.float32,
    )
    tris: list[list[int]] = []
    for r in range(rings - 1):
        for s in range(sides):
            sn = (s + 1) % sides
            a, b = r * sides + s, r * sides + sn
            c, d = (r + 1) * sides + s, (r + 1) * sides + sn
            tris.extend([[a, c, b], [b, c, d]])
    corners = np.asarray(tris, dtype=np.uint32).reshape(-1)
    point_ids = np.arange(id_base, id_base + len(positions), dtype=np.uint64)
    face_ids = np.arange(id_base, id_base + len(tris), dtype=np.uint64)
    return kata.Geometry.polygons(positions, corners, 3, point_ids=point_ids, face_ids=face_ids).replace(
        corner={"normal": normals[corners]}
    )


def _skeleton_two_joints() -> kata.Skeleton:
    world_root = np.eye(4, dtype=np.float32)
    world_child = np.eye(4, dtype=np.float32)
    world_child[1, 3] = 0.5
    return kata.Skeleton(
        ("root", "tip"),
        {
            "parent": np.array([-1, 0], np.int32),
            "translation": np.array([[0, 0, 0], [0, 0.5, 0]], np.float32),
            "rotation": np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
            "scale": np.array([[1, 1, 1], [1, 1, 1]], np.float32),
            "inherit_scale": np.array([True, False]),
            "follow": np.array([-1, 0], np.int32),
            "inverse_bind": np.stack([np.linalg.inv(world_root), np.linalg.inv(world_child)], axis=0),
        },
    )


def _rotation_y_z(deg_z: float, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[list[float]]:
    rad = np.radians(deg_z)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return [
        [c, -s, 0.0, float(shift[0])],
        [s, c, 0.0, float(shift[1])],
        [0.0, 0.0, 1.0, float(shift[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_only_modifying_and_field_ops_are_registered() -> None:
    steps = {entry.id for entry in TABLE.values()}
    queries = QUERIES.keys()
    assert {
        "deform_field",
        "deform",
        "deform_residual",
        "displace",
        "deform_skeleton",
        "cage_bind",
        "cage_deform",
        "envelope_relief",
        "rbf_warp",
        "resolve_clearance",
        "surface_conform",
        "surface_relax",
        "transfer_morphs",
    } <= steps
    cage_input = kata.spec("cage_deform")["inputs"]["cage"]
    assert cage_input["type"] == ["Geometry", "Data"]
    assert cage_input["read"] == "live"
    assert "displace_points" not in steps
    assert "displace_points" in queries
    assert kata.spec("displace_points")["kind"] == "query"


def test_deform_field_resolves_anchors_frames_controls_and_rejects_missing_control_set() -> None:
    base = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [1, 3, 2]],
    )
    face0 = int(base.face["id"][0])
    mesh = base.replace(
        face={"region/patch": np.array([True, False])},
        whole={
            "landmarks": {
                "eye.0": {"face": face0, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]},
                "eye.1": {"face": face0, "triangle": 0, "barycentric": [0.0, 1.0, 0.0]},
            }
        },
    )
    skel = _skeleton_two_joints()
    control_set = {
        "folds": {"min_area_ratio": 1e-5, "squashed": 0.1},
        "gap": 0.0005,
        "controls": {
            "lift": {
                "help": "raise tip",
                "unit": "m",
                "range": [-0.1, 0.1],
                "terms": [
                    {
                        "at": {"mix": [[{"joint": "head"}, 0.5], [{"landmark": ["face", "eye"]}, 0.5]]},
                        "frame": {"along": {"from": {"joint": "pelvis"}, "to": {"joint": "head"}, "up": [0, 0, 1]}},
                        "extent": [{"region": ["face", "patch"]}, {"center": "face"}],
                        "falloff": [0.2, 1.0],
                        "move": [0, 1, 0],
                        "turn": {"axis": [0, 0, 1], "degrees": 10},
                        "mirror": True,
                    }
                ],
                "joints": ["head"],
                "changes": ["height"],
            }
        },
    }
    with pytest.raises(ValueError, match="explicit control_set"):
        deform.deform_field(controls={"lift": 0.05}, face=mesh, skeleton=skel)

    field, report = deform.deform_field(
        controls={"lift": 0.2},
        control_set=control_set,
        bones={"pelvis": "root", "head": "tip"},
        face=mesh,
        skeleton=skel,
    )
    assert len(field.value["terms"]) == 1
    term = field.value["terms"][0]
    np.testing.assert_allclose(term["origin"], [0.25, 0.25, 0.0], atol=1e-6)
    np.testing.assert_allclose(term["shift"], [0.0, 0.2, 0.0], atol=1e-6)
    assert field.value["joints"] == ("tip",)
    assert report["hints"] == ["lift=0.2 is outside the typical range -0.1..0.1 m"]
    assert report["warnings"] == report["hints"]


def test_deform_geodesic_normals_morphs_rest_and_displace_points_match() -> None:
    # Two disconnected triangles at z=0 and z=0.05; vertex 0 is unused.
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.05],
            [0.5, 0.0, 0.05],
            [0.0, 0.5, 0.05],
        ],
        dtype=np.float32,
    )
    corners = np.array([1, 2, 3, 4, 5, 6], dtype=np.uint32)
    land = np.array([[0, 0, 0]] * 4 + [[0, 0, -0.05]] * 3, dtype=np.float32)
    g = kata.Geometry.polygons(positions, corners, 3).replace(
        point={"morph/land": land, "rest": positions.copy()},
        corner={"normal": np.tile([0.0, 0.0, 1.0], (6, 1)).astype(np.float32)},
        face={"region/first": np.array([True, False])},
    )
    field, _ = deform.deform_field(
        terms=[
            {
                "at": {"point": [0, 0, 0]},
                "extent": 1.0,
                "falloff": [0.0, 1.0],
                "move": [0, 0, 0.1],
            }
        ]
    )
    moved, report = deform.deform(g, field, geodesic=True, seeds="first")
    # First triangle moves, disconnected second island is untouched, unused vertex 0 is untouched.
    assert moved.point["position"][1, 2] == pytest.approx(0.1)
    assert moved.point["position"][2, 2] == pytest.approx(0.05)
    np.testing.assert_array_equal(moved.point["position"][4:], positions[4:])
    np.testing.assert_array_equal(moved.point["position"][0], positions[0])
    # Morph target lands on the moved first triangle, so closure stays closed.
    target = moved.point["position"] + moved.point["morph/land"]
    np.testing.assert_allclose(target[1:4], target[4:], atol=1e-6)
    assert report["unclosed"] == []
    assert report["unreachable"] == [0.5]
    # Soft rest shape carried along with the surface.
    np.testing.assert_allclose(moved.point["rest"], moved.point["position"], atol=1e-6)
    # Query matches deform bit for bit.
    predicted = deform.displace_points(g.point["position"], field, g, geodesic=True, seeds="first")
    np.testing.assert_array_equal(predicted, moved.point["position"])
    # Free-point query without geodesic moves both islands.
    ambient = deform.displace_points(g.point["position"], field)
    assert ambient[4, 2] > 0.09


def _loose(places: np.ndarray) -> kata.Geometry:
    return kata.Geometry(point={"id": np.arange(len(places), dtype=np.uint64), "position": places})


def test_points_without_faces_move_as_those_of_a_mesh_do() -> None:
    places = np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.6, 0], [2, 0, 0]], dtype=np.float32)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1.0, "falloff": [0.0, 1.0], "move": [0, 0, 0.1]}
    field, _ = deform.deform_field(terms=[term])
    faced = kata.Geometry.polygons(places, [[0, 1, 2], [0, 3, 1]])
    wanted = deform.deform(faced, field)[0].point["position"]
    assert wanted[0, 2] == pytest.approx(0.1)
    alone, report = deform.deform(_loose(places).replace(point={"rest": places}), field)
    np.testing.assert_array_equal(alone.point["position"], wanted)
    np.testing.assert_array_equal(alone.point["rest"], wanted)
    assert report["warnings"] == []
    # Beside faces as well: only the first three points belong to one.
    beside = deform.deform(kata.Geometry.polygons(np.vstack([places, places]), [[0, 1, 2]]), field)[0]
    np.testing.assert_array_equal(beside.point["position"], np.vstack([wanted, wanted]))
    np.testing.assert_array_equal(deform.displace_points(places, field), wanted)
    shifts = np.arange(12).reshape(4, 3) / 100
    displaced = deform.displace(_loose(places), delta=shifts)[0]
    np.testing.assert_allclose(displaced.point["position"], places + shifts, atol=1e-7)


def test_points_without_faces_say_that_geodesic_terms_leave_them() -> None:
    places = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0]], dtype=np.float32)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1.0, "falloff": [0.0, 1.0], "move": [0, 0, 0.1]}
    field, _ = deform.deform_field(terms=[term])
    g = kata.Geometry.polygons(places, [[0, 1, 2]]).replace(
        point={"rest": places + np.array([0, 0, 0.01]), "morph/up": np.tile([0, 0, 0.02], (4, 1))}
    )
    moved, report = deform.deform(g, field, geodesic=True)
    assert moved.point["position"][:, 2].tolist() == pytest.approx([0.1, 0, 0, 0])
    assert moved.point["rest"][0, 2] > 0.1
    for name in ("position", "rest", "morph/up"):
        np.testing.assert_array_equal(moved.point[name][3], g.point[name][3], err_msg=name)
    assert any("1 point(s) belong to no face" in warning for warning in report["warnings"])
    whole, report = deform.deform(g, field, geodesic=True, rigid=True)
    assert whole.point["position"][3, 2] > 0
    assert not any("belong to no face" in warning for warning in report["warnings"])


@pytest.mark.parametrize("update_rest", [False, True])
@pytest.mark.parametrize("faced", [False, True])
def test_every_tool_moves_a_point_of_no_face_once(faced: bool, update_rest: bool) -> None:  # noqa: FBT001
    """It lies beside a point of the mesh where there is one, and goes as far."""
    places = np.array([[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0], [0.2, 0.2, 0]], dtype=np.float32)
    g = kata.Geometry.polygons(places, [[0, 1, 2, 3]], 4) if faced else _loose(places)
    g = g.replace(point={"rest": places})
    floor = kata.Geometry.polygons([[-1, -1, 0.003], [1, -1, 0.003], [1, 1, 0.003], [-1, 1, 0.003]], [[0, 1, 2, 3]], 4)
    box = volume.enclosing_cage(floor.replace(point={"position": floor.point["position"] * [0.5, 0.5, 0]}))[0]
    lifted = box.replace(point={"position": box.point["position"] + [0, 0, 0.003]})
    binding = deform.cage_bind(g, box)[0]
    moved = {
        "clearance": deform.resolve_clearance(g, floor, clearance_m=0, smooth_iters=0, update_rest=update_rest)[0],
        "cage": deform.cage_deform(g, binding, lifted, update_rest=update_rest)[0],
        "bare cage": deform.cage_deform(g, binding, lifted, carry=False, update_rest=update_rest)[0],
    }
    for name, out in moved.items():
        up = out.point["position"][:, 2]
        np.testing.assert_allclose(up, 0.003, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(out.point["rest"][:, 2], up if update_rest else 0, atol=1e-6, err_msg=name)


def test_points_without_faces_move_rigidly_together() -> None:
    places = np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.6, 0], [0, 0, 0.4]], dtype=np.float32)
    turn = {"axis": [0, 0, 1], "degrees": 90}
    term = {"at": {"point": [0, 0, 0]}, "extent": 9.0, "falloff": [1.0, 2.0], "turn": turn}
    field, _ = deform.deform_field(terms=[term])
    moved, _ = deform.deform(_loose(places), field, rigid=True)
    np.testing.assert_allclose(moved.point["position"], places[:, [1, 0, 2]] * [-1, 1, 1], atol=1e-6)


def test_a_loose_point_takes_its_morph_along_as_it_is() -> None:
    places = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], dtype=np.float32)
    raised = np.full((4, 3), 0.1, dtype=np.float32)
    g = kata.Geometry.polygons(places, [[0, 1, 2]]).replace(point={"morph/up": raised})
    shifts = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1]]
    for out in (deform.displace(g, delta=shifts)[0], shape.offset(g, ids=[3], delta=[0, 0, 1], frame="world")[0]):
        np.testing.assert_allclose(out.point["position"][3], [5, 5, 6])
        np.testing.assert_allclose(out.point["morph/up"], raised, atol=1e-7)


def test_a_field_takes_every_form_of_a_turn() -> None:
    at = {"at": {"point": [0, 0, 0]}, "extent": 1.0, "falloff": [0.0, 1.0]}
    turns = [{"axis": [0, 0, 2], "degrees": 30}, {"axis": "z", "degrees": 30}, {"z": 30}]
    fields = [deform.deform_field(terms=[{**at, "turn": turn}])[0].value["terms"][0]["turn"] for turn in turns]
    np.testing.assert_allclose(fields, [fields[0]] * 3, atol=1e-12)
    controls = {"controls": {"lean": {"terms": [{**at, "turn": turns[2]}], "range": [0, 1], "unit": ""}}}
    half, _ = deform.deform_field(controls={"lean": 0.5}, control_set=controls)
    whole, _ = deform.deform_field(terms=[{**at, "turn": {"z": 15}}])
    assert half.value["terms"][0]["turn"] == whole.value["terms"][0]["turn"]


def test_rigid_fit_and_rigid_region_and_invalid_inputs() -> None:
    badge = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
    ).replace(face={"region/plate": np.array([True, False])})
    field, _ = deform.deform_field(
        terms=[{"at": {"point": [0, 0, 0]}, "extent": 5.0, "falloff": [1.0, 2.0], "scale": [2, 1, 1]}]
    )
    partial, _ = deform.deform(badge, field, rigid_region="plate")
    p = partial.point["position"]
    # Plate stays similarity-scaled (uniform), non-rigid triangle stretches in X.
    assert np.linalg.norm(p[1] - p[0]) == pytest.approx(np.linalg.norm(p[2] - p[0]), abs=1e-5)
    np.testing.assert_allclose(p[3:], [[4, 0, 0], [6, 0, 0], [4, 1, 0]], atol=1e-6)
    assert np.array_equal(deform.displace_points(badge.point["position"], field, badge, rigid_region="plate"), p)

    whole, _ = deform.deform(badge, field, rigid=True)
    w = whole.point["position"]
    assert np.linalg.norm(w[1] - w[0]) == pytest.approx(np.linalg.norm(w[2] - w[0]), abs=1e-5)
    assert np.linalg.norm(w[4] - w[3]) == pytest.approx(np.linalg.norm(w[5] - w[3]), abs=1e-5)

    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"extent": 0.0}, r"extent.*> 0"),
        ({"shape": [0, 1, 2]}, "positive"),
        ({"falloff": [1.0, 1.0]}, "ordered"),
        ({"frame": {"axes": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]}}, "orthonormal"),
        ({"frame": {"axes": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}}, "right-handed"),
    ]
    for bad_term, reason in bad_cases:
        base_term: dict[str, Any] = {"at": {"point": [0, 0, 0]}, "extent": 1.0, "falloff": [0.0, 1.0]}
        with pytest.raises(ValueError, match=reason):
            deform.deform(badge, deform.deform_field(terms=[base_term | bad_term])[0])


def test_folds_lists_required_fields_and_names_a_missing_one() -> None:
    for step in ("deform", "deform_residual", "displace", "cage_deform", "surface_conform", "surface_relax"):
        policy = registered(step).spec["schemas"]["FoldPolicy"]
        assert {key for key, field in policy.items() if field["required"]} == {"min_area_ratio", "squashed"}
    g = _cylinder(1, (0, 1))
    with pytest.raises(ValueError, match=r"folds.*min_area_ratio"):
        deform.displace(g, delta=np.zeros_like(g.point["position"]), folds={"squashed": 0.1})


def test_extent_rejects_a_boolean_even_though_it_can_be_converted_to_float() -> None:
    with pytest.raises(TypeError, match=r"extent.*finite real number.*True"):
        deform.deform_field(terms=[{"at": {"point": [0, 0, 0]}, "extent": True, "falloff": [0.5, 1]}])


def test_displace_transports_morphs_handles_uv_seams_and_reports_folds() -> None:
    positions = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2]],
        dtype=np.float32,
    )
    # Give vertex 0 two distinct UVs if shared, or split corners on a quad-like pair.
    corners = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint32)
    morph_land = np.array([[0, 0, 0]] * 3 + [[0, 0, -2]] * 3, dtype=np.float32)
    g = kata.Geometry.polygons(positions, corners, 3).replace(
        point={"morph/land": morph_land},
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1], [0.2, 0], [1, 0.2], [0.2, 1]], np.float32)},
    )
    delta = np.array([[0, 0, 0.05]] * 3 + [[0, 0, 0]] * 3, dtype=np.float32)
    surf, surf_report = deform.displace(g, delta=delta, transport="surface")
    assert surf_report["unclosed"] == []
    target = surf.point["position"] + surf.point["morph/land"]
    np.testing.assert_allclose(target[:3], target[3:], atol=1e-6)

    _, vert_report = deform.displace(g, delta=delta, transport="vertex")
    assert vert_report["unclosed"][0]["morph"] == "land"
    assert vert_report["unclosed"][0]["opening"] == pytest.approx(0.05, abs=1e-5)

    # Fold detection (inverted and collapsed).
    tet = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2], [0, 2, 3]])
    _, fold_report = deform.displace(tet, delta=[[0, 0, 0], [-2, 0, 0], [0, 0, 0], [0, 0, -1]])
    assert fold_report["folds"]["inverted"] == 1
    assert fold_report["folds"]["collapsed"] == 1
    assert fold_report["folds"]["faces"]["rest"] == [0, 1]
    assert fold_report["folds"]["kinds"]["rest"] == ["inverted", "collapsed"]
    assert any("folded" in warning for warning in fold_report["warnings"])

    # UV seam on shared vertex: delta has one row per Geometry point.
    seamed = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [0, 1, 2, 1, 3, 2]).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [1, 1], [0, 0.5]], np.float32)}
    )
    shifted, _ = deform.displace(seamed, delta=[[0, 0, 0.1]] * 4)
    np.testing.assert_allclose(shifted.point["position"][:, 2], 0.1, atol=1e-6)

    with pytest.raises(ValueError, match="shape"):
        deform.displace(seamed, delta=[[0, 0, 0]])
    with pytest.raises(ValueError, match="non-finite"):
        deform.displace(seamed, delta=[[np.nan, 0, 0]] * 4)


def test_deform_skeleton_follows_skinned_mesh_remaps_joints_and_reports_locked() -> None:
    skel = _skeleton_two_joints()
    # Geometry lists joints in reverse order of skeleton.names to verify name remapping.
    mesh = kata.Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0.5, 0], [0.1, 0.5, 0], [0, 0.6, 0]],
        [[0, 1, 2], [3, 4, 5]],
    ).replace(
        point={
            "skin_joint": np.array([[1], [1], [1], [0], [0], [0]], np.uint16),
            "skin_weight": np.ones((6, 1), np.float32),
        },
        whole={"joints": ["tip", "root"]},
    )
    delta = np.array([[0, 0, 0]] * 3 + [[0.03, 0.02, 0]] * 3, np.float32)
    after = mesh.replace(point={"position": mesh.point["position"] + delta})
    moved, report = deform.deform_skeleton(skel, mesh, after)
    np.testing.assert_allclose(moved.joint["translation"][0], [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(moved.joint["translation"][1], [0.03, 0.52, 0], atol=1e-5)
    assert report["joint_skin_mismatch"] == {}
    # Preserves extra skeleton columns not in native Skeleton.
    assert moved.joint["inherit_scale"].tolist() == [True, False]
    assert moved.joint["follow"].tolist() == [-1, 0]
    # Inverse binds stay consistent: world @ inverse_bind == I.
    worlds = deform._world_matrices(moved)  # noqa: SLF001
    for i in range(len(moved.names)):
        np.testing.assert_allclose(worlds[i] @ moved.joint["inverse_bind"][i], np.eye(4), atol=1e-5)

    # Locking joints reports mismatch and warning.
    locked, locked_report = deform.deform_skeleton(skel, mesh, after, joints=[])
    np.testing.assert_array_equal(locked.joint["translation"], skel.joint["translation"])
    assert locked_report["joint_skin_mismatch"]["tip"] == pytest.approx(np.hypot(0.03, 0.02), abs=1e-4)
    assert any("tip" in w for w in locked_report["warnings"])

    # Unknown joint in `joints` and out-of-range positive skin_joint index are rejected (P1).
    with pytest.raises(ValueError, match="no joint missing_joint"):
        deform.deform_skeleton(skel, mesh, after, joints=["missing_joint"])

    bad_idx = mesh.replace(point={"skin_joint": np.full((6, 1), 9, np.uint16)})
    with pytest.raises(ValueError, match="out of range"):
        deform.deform_skeleton(skel, bad_idx, after)

    # Zero-weight slots pointing to unmapped/out-of-range local joints are cleared safely.
    padded = mesh.replace(
        point={
            "skin_joint": np.array([[1, 2], [1, 2], [1, 2], [0, 9], [0, 9], [0, 9]], np.uint16),
            "skin_weight": np.array([[1.0, 0.0]] * 6, np.float32),
        },
        whole={"joints": ["tip", "root", "unused"]},
    )
    safe, _ = deform.deform_skeleton(skel, padded, after)
    np.testing.assert_allclose(safe.joint["translation"], moved.joint["translation"], atol=1e-6)


def _connected_chain(tmp_path: Path) -> tuple[kata.Library, kata.Character, dict[str, Any]]:
    """Build bone -> muscle (with rest + hand edit) -> skin and apply one shared field."""
    bone = _cylinder(0.02, (0.0, 0.30), id_base=100)
    muscle_base = _cylinder(0.04, (0.04, 0.26), id_base=1000)
    radial = np.stack(
        [
            muscle_base.point["position"][:, 0],
            np.zeros(len(muscle_base.point["position"])),
            muscle_base.point["position"][:, 2],
        ],
        axis=1,
    )
    muscle = muscle_base.replace(
        point={
            "rest": muscle_base.point["position"].copy(),
            "morph/bulge": (radial * 0.25).astype(np.float32),
        }
    )
    skin = _cylinder(0.06, (0.04, 0.26), id_base=2000)

    lib = kata.Library(tmp_path / "lib")
    bone_asset = lib.add("bone", bone, kind="geometry", source="tests", author="kata", license="GPL-3.0-or-later")
    muscle_asset = lib.add("muscle", muscle, kind="geometry", source="tests", author="kata", license="GPL-3.0-or-later")
    skin_asset = lib.add("skin", skin, kind="geometry", source="tests", author="kata", license="GPL-3.0-or-later")
    c = (
        kata.Character(lib)
        .apply(source.load, "B", id="load.B", value=bone_asset)
        .apply(source.load, "M", id="load.M", value=muscle_asset)
        .apply(source.load, "S", id="load.S", value=skin_asset)
    )
    c = c.apply(connect.bind, "bind/M", id="bind.M", driven="M", bone="B")
    c = c.apply(connect.follow, "M", id="follow.M", binding=kata.At("bind/M", "bind.M"), bone="B")
    hand_ids = muscle.point["id"][[24, 25]]
    c = c.apply(shape.offset, "M", id="hand.M", ids=hand_ids, delta=[[0.0, 0.0, 0.004], [0.0, 0.0, 0.004]])
    c = c.apply(connect.bind, "bind/S", id="bind.S", driven="S", muscle="M")
    c = c.apply(connect.follow, "S", id="follow.S", binding=kata.At("bind/S", "bind.S"), muscle="M")

    term = {
        "at": {"center": "bone"},
        "extent": 0.16,
        "falloff": [0.3, 1.0],
        "scale": [1.25, 1.0, 1.15],
        "move": [0.01, 0.005, 0.0],
    }
    c = c.apply(deform.deform_field, "field/arm", id="field", terms=[term], bone=kata.At("B", "follow.S"))
    c = c.apply(deform.deform, "B", id="deform.B", field="field/arm")
    c = c.apply(
        deform.deform_residual,
        "M",
        id="deform.M",
        before=kata.At("M", "follow.S"),
        now=kata.At("M", "deform.B"),
        field="field/arm",
    )
    c = c.apply(
        deform.deform_residual,
        "S",
        id="deform.S",
        before=kata.At("S", "follow.S"),
        now=kata.At("S", "deform.M"),
        field="field/arm",
    )
    return lib, c, term


def _assert_matches_direct(c: kata.Character) -> None:
    pre = c.at("follow.S")
    field_val = c["field/arm"]
    assert isinstance(field_val, kata.Data)
    for slot in ("B", "M", "S"):
        pre_geom, now_geom = pre[slot], c[slot]
        assert isinstance(pre_geom, kata.Geometry)
        assert isinstance(now_geom, kata.Geometry)
        direct, _ = deform.deform(pre_geom, field_val)
        np.testing.assert_allclose(now_geom.point["position"], direct.point["position"], atol=1e-6)
        # Two-step normal transport (follow then residual) differs slightly by spherical holonomy from one step.
        np.testing.assert_allclose(now_geom.corner["normal"], direct.corner["normal"], atol=1e-2)
        if "rest" in pre_geom.point:
            np.testing.assert_allclose(now_geom.point["rest"], direct.point["rest"], atol=1e-6)


def test_slice_q2_connected_chain_moves_once_rotates_residual_revises_and_rebuilds(tmp_path: Path) -> None:
    """Slice question 2 on real 3D meshes: bone -> muscle -> skin with bind+follow+hand edit+rest shape."""
    lib, c, term = _connected_chain(tmp_path)

    # 1. Moves once: each part equals applying the exact same field directly to its pre-deform state.
    _assert_matches_direct(c)

    # 2. Subsequent large rigid rotation (60 deg around Z) + translation of bone:
    # muscle and skin follow the bone and turn their residuals with their local surface frames.
    rot_mat = _rotation_y_z(60.0, (0.05, -0.02, 0.03))
    turned = c.apply(shape.transform, "B", id="turn.B", matrix=rot_mat)
    assert turned.receipt.recomputed == ("turn.B", "follow.M", "hand.M", "deform.M", "follow.S", "deform.S")
    mat_np = np.asarray(rot_mat, dtype=np.float64)
    for slot in ("B", "M", "S"):
        before_turn, after_turn = c[slot], turned[slot]
        assert isinstance(before_turn, kata.Geometry)
        assert isinstance(after_turn, kata.Geometry)
        expected = before_turn.point["position"].astype(np.float64) @ mat_np[:3, :3].T + mat_np[:3, 3]
        np.testing.assert_allclose(after_turn.point["position"], expected, atol=5e-4)
    # `follow` does not rotate `rest`, so `M.rest` stays in rest frame (unchanged from pre-turn deformed rest).
    m_before_turn, m_after_turn = c["M"], turned["M"]
    assert isinstance(m_before_turn, kata.Geometry)
    assert isinstance(m_after_turn, kata.Geometry)
    np.testing.assert_allclose(m_after_turn.point["rest"], m_before_turn.point["rest"], atol=1e-6)
    # The morph turns with `M`, both what it was and what the residual added.
    np.testing.assert_allclose(
        m_after_turn.point["morph/bulge"], m_before_turn.point["morph/bulge"] @ mat_np[:3, :3].T, atol=5e-4
    )

    # 3. Single revise on the shared deform_field updates all three parts consistently.
    stronger = term | {"scale": [1.4, 1.0, 1.2], "move": [0.02, 0.0, 0.0]}
    revised = c.revise("field", terms=[stronger])
    expected_steps = {"field", "deform.B", "follow.M", "hand.M", "deform.M", "follow.S", "deform.S"}
    assert set(revised.receipt.recomputed) == expected_steps
    _assert_matches_direct(revised)

    # 4. Save, wipe cache, reopen -> bit-for-bit identical rebuild from recipe alone.
    saved_dir = tmp_path / "saved"
    kata.save(turned, saved_dir)
    shutil.rmtree(saved_dir / "cache")
    rebuilt = kata.open(saved_dir, lib)
    for slot in ("B", "M", "S"):
        orig, again = turned[slot], rebuilt[slot]
        assert isinstance(orig, kata.Geometry)
        assert isinstance(again, kata.Geometry)
        np.testing.assert_array_equal(again.point["position"], orig.point["position"])
        np.testing.assert_array_equal(again.corner["normal"], orig.corner["normal"])


def test_residual_empty_terms_and_rest_frame_independence() -> None:
    base = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={"rest": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)}
    )
    followed = base.replace(point={"position": base.point["position"] + [0, 0, 0.5]})

    # Empty terms must keep `current` (never rewind to `before`).
    empty_field, _ = deform.deform_field(terms=[])
    kept, _ = deform.deform_residual(followed, base, followed, empty_field)
    np.testing.assert_array_equal(kept.point["position"], followed.point["position"])

    # Rotate position 90 deg about Z with unrotated `rest`: position residual rotates, rest stays in rest frame.
    term = {"at": {"point": [0, 0, 0]}, "extent": 5.0, "falloff": [1.0, 2.0], "move": [0.2, 0.0, 0.0]}
    field, _ = deform.deform_field(terms=[term])
    rot = np.asarray(_rotation_y_z(90.0), dtype=np.float32)[:3, :3]
    pos_only_rot = base.replace(point={"position": base.point["position"] @ rot.T})
    out_unrot_rest, _ = deform.deform_residual(pos_only_rot, base, base, field)
    np.testing.assert_allclose(
        out_unrot_rest.point["position"] - pos_only_rot.point["position"], [[0, 0.2, 0]] * 3, atol=1e-5
    )
    np.testing.assert_allclose(out_unrot_rest.point["rest"] - base.point["rest"], [[0.2, 0, 0]] * 3, atol=1e-5)

    # When `rest` itself also rotated 90 deg, `rest` residual rotates with `rest`.
    both_rot = pos_only_rot.replace(point={"rest": base.point["rest"] @ rot.T})
    out_rot_rest, _ = deform.deform_residual(both_rot, base, base, field)
    np.testing.assert_allclose(out_rot_rest.point["rest"] - both_rot.point["rest"], [[0, 0.2, 0]] * 3, atol=1e-5)


def test_empty_mesh_uv_seam_query_tuple_specs_and_immutable_folds() -> None:
    empty = kata.Geometry.polygons(np.empty((0, 3), np.float32), np.empty((0, 3), np.uint32), 3)
    moved_empty, report = deform.displace(empty, delta=np.empty((0, 3), np.float32), transport="surface")
    assert len(moved_empty.point["position"]) == 0
    assert report["folds"]["triangles"] == 0

    with pytest.raises(ValueError, match="has no vertices"):
        deform.deform_field(
            terms=[{"at": {"center": "empty"}, "extent": 1.0, "falloff": [0.0, 1.0]}],
            empty=empty,
        )

    # UV seam splits vertex rows on packing; displace_points still matches deform bit for bit.
    seamed = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2]],
        [[0, 1, 2], [1, 3, 2], [4, 5, 6]],
    ).replace(
        corner={
            "uv": np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [1, 1], [0, 0.5], [0, 0], [1, 0], [0, 1]], np.float32)
        },
        face={"region/island": np.array([True, True, False])},
    )
    tuple_field, _ = deform.deform_field(
        terms=[
            {
                "at": {"point": [0, 0, 0]},
                "extent": 3.0,
                "falloff": [0.5, 1.5],
                "move": [0, 0, 0.2],
                "geodesic": ("skin",),
                "seeds": ("skin", "island"),
            }
        ]
    )
    folds_proxy = MappingProxyType({"min_area_ratio": 1e-5, "squashed": 0.1})
    deformed, _ = deform.deform(seamed, tuple_field, part="skin", folds=folds_proxy)
    queried = deform.displace_points(seamed.point["position"], tuple_field, seamed, part="skin")
    np.testing.assert_array_equal(queried, deformed.point["position"])
    np.testing.assert_array_equal(deformed.point["position"][4:], seamed.point["position"][4:])


def test_deform_field_resolves_face_landmarks_with_control_set() -> None:
    def _eye_term(side: str) -> dict[str, Any]:
        return {
            "at": {
                "mix": [
                    [{"landmark": ["head.face", f"eye.{side}.upper"]}, 0.5],
                    [{"landmark": ["head.face", f"eye.{side}.lower"]}, 0.5],
                ]
            },
            "frame": {
                "along": {
                    "from": {"landmark": ["head.face", f"eye.{side}.inner"]},
                    "to": {"landmark": ["head.face", f"eye.{side}.outer"]},
                }
            },
            "extent": [
                {"landmark": ["head.face", f"eye.{side}.inner"]},
                {"landmark": ["head.face", f"eye.{side}.outer"]},
            ],
            "shape": [0.5, 0.5, 0.5],
            "falloff": [1.4, 2.0],
            "move": [1, 0, 0],
        }

    control_set = {
        "controls": {
            "eye_spacing": {
                "unit": "m",
                "range": [-0.003, 0.0035],
                "terms": [_eye_term("L"), _eye_term("R")],
                "joints": ["eye.L", "eye.R"],
                "changes": ["eye.L", "eye.R", "eye_gap"],
            }
        }
    }
    head = face_mask()
    field, _ = deform.deform_field(
        controls={"eye_spacing": 0.002},
        control_set=control_set,
        **{"head.face": head},
    )
    assert len(field.value["terms"]) == 2
    deformed, _ = deform.deform(head, field, part="head.face")
    max_shift = float(np.linalg.norm(deformed.point["position"] - head.point["position"], axis=1).max())
    assert max_shift > 0.001


def _cube_cage() -> tuple[kata.Geometry, kata.Data]:
    verts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 1],
            [1, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 3, 6],
            [3, 7, 6],
            [0, 4, 3],
            [3, 4, 7],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    cage = kata.Geometry.polygons(verts, tris, 3, point_ids=np.arange(100, 108, dtype=np.uint64))
    vol, _ = volume.tet_volume(cage, cells=tets)
    return cage, vol


def _quad_patch_inside_cube() -> kata.Geometry:
    positions = np.array(
        [
            [0.2, 0.2, 0.5],
            [0.5, 0.2, 0.5],
            [0.8, 0.2, 0.5],
            [0.2, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [0.8, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    quads = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.uint32)
    uvs = np.array(
        [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]],
        dtype=np.float32,
    )
    normals = np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)
    bump = np.array([[0, 0, 0.05]] * 6, dtype=np.float32)
    return kata.Geometry.polygons(
        positions,
        quads,
        4,
        point_ids=np.arange(500, 506, dtype=np.uint64),
    ).replace(
        point={"rest": positions.copy(), "morph/bump": bump},
        corner={"uv": uvs, "normal": normals},
        face={"region/patch": np.array([True, False])},
    )


def test_cage_bind_and_deform_preserves_quads_uvs_normals_morphs_rest_and_regions() -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube()
    # 90-degree rotation about Y turns +Z normals into +X normals so normal transport is verified non-trivially.
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    shift = np.array([0.2, -0.1, 0.3], dtype=np.float32)
    moved_cage = cage.replace(point={"position": cage.point["position"] @ rot.T + shift})
    expected_pos = patch.point["position"] @ rot.T + shift

    for method, extra in [("tet", {"volume": vol}), ("mvc", {}), ("green", {})]:
        binding, bind_report = deform.cage_bind(patch, cage, method=method, **extra)
        assert bind_report["method"] == method
        assert bind_report["inside"] == 6
        assert bind_report["exterior"] == 0

        # update_rest=False (default) keeps rest intact; quads, IDs, UVs, regions preserved; normals rotate.
        out, report = deform.cage_deform(patch, binding, moved_cage)
        assert report["moved"] == 6
        assert report["unbound_ids"] == []
        assert report["missing_ids"] == []
        np.testing.assert_array_equal(out.face["size"], patch.face["size"])
        np.testing.assert_array_equal(out.point["id"], patch.point["id"])
        np.testing.assert_array_equal(out.corner["uv"], patch.corner["uv"])
        np.testing.assert_array_equal(out.face["region/patch"], patch.face["region/patch"])
        np.testing.assert_array_equal(out.point["rest"], patch.point["rest"])
        np.testing.assert_allclose(out.point["position"], expected_pos, atol=1e-4)
        np.testing.assert_allclose(out.corner["normal"], np.tile([1.0, 0.0, 0.0], (8, 1)), atol=1e-4)

        # update_rest=True carries point["rest"] along with the cage deformation.
        rest_out, _ = deform.cage_deform(patch, binding, moved_cage, update_rest=True)
        np.testing.assert_allclose(rest_out.point["rest"], expected_pos, atol=1e-4)

    # Interior tet node carried via both soft_solve Data and Volume Data.
    tet_cage = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        point_ids=[10, 11, 12, 13],
    )
    center = np.array([[0.25, 0.25, 0.25]], dtype=np.float64)
    sub_cells = [[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]]
    tet_vol, _ = volume.tet_volume(tet_cage, cells=sub_cells, interior_rest=center)
    probe = kata.Geometry.polygons([[0.25, 0.25, 0.25], [0.2, 0.2, 0.2], [0.3, 0.2, 0.2]], [0, 1, 2])
    binding_int, _ = deform.cage_bind(probe, tet_cage, volume=tet_vol)
    moved_interior = center + np.array([[0.0, 0.0, 0.08]])
    cage_data = kata.Data(
        value={"body": "tet"},
        arrays={
            "id": tet_cage.point["id"],
            "position": tet_cage.point["position"],
            "interior": moved_interior,
        },
    )
    out_int, _ = deform.cage_deform(probe, binding_int, cage_data)
    np.testing.assert_allclose(out_int.point["position"][0], moved_interior[0], atol=1e-5)

    # Volume Data passed directly to cage_deform works identically.
    vol_moved, _ = volume.tet_volume(tet_cage, cells=sub_cells, interior_rest=center, interior_position=moved_interior)
    out_vol, _ = deform.cage_deform(probe, binding_int, vol_moved)
    np.testing.assert_allclose(out_vol.point["position"][0], moved_interior[0], atol=1e-5)


def test_cage_deform_recipe_live_revise_and_roundtrip(tmp_path: Path) -> None:
    cage, _ = _cube_cage()
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    patch = _quad_patch_inside_cube()
    lib = kata.Library(tmp_path / "lib")
    cage_a = lib.add("cage", cage, kind="geometry", source="test", author="test", license="MIT")
    patch_a = lib.add("patch", patch, kind="geometry", source="test", author="test", license="MIT")

    ch = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_a)
        .apply(source.load, "patch", value=patch_a)
        .apply(volume.tet_volume, "vol", id="vol", geometry="cage", cells=tets)
        .apply(deform.cage_bind, "bind", id="bind", geometry="patch", cage="cage", volume="vol")
        .apply(
            deform.deform_field,
            "field",
            id="field",
            terms=[{"at": {"point": [0.5, 0.5, 0.5]}, "extent": 5.0, "falloff": [2.0, 4.0], "move": [0, 0.2, 0]}],
        )
        .apply(deform.deform, "cage", id="move_cage", field="field")
        .apply(deform.cage_deform, "patch", id="follow_cage", binding="bind", cage="cage")
    )
    initial_patch = ch["patch"]
    assert isinstance(initial_patch, kata.Geometry)
    np.testing.assert_allclose(initial_patch.point["position"], patch.point["position"] + [0, 0.2, 0], atol=1e-5)

    # Revising the cage move recomputes cage_deform live.
    revised = ch.revise(
        "field",
        terms=[{"at": {"point": [0.5, 0.5, 0.5]}, "extent": 5.0, "falloff": [2.0, 4.0], "move": [0.3, 0, 0]}],
    )
    assert "follow_cage" in revised.receipt.recomputed
    revised_patch = revised["patch"]
    assert isinstance(revised_patch, kata.Geometry)
    np.testing.assert_allclose(revised_patch.point["position"], patch.point["position"] + [0.3, 0, 0], atol=1e-5)

    saved = tmp_path / "saved"
    kata.save(revised, saved)
    shutil.rmtree(saved / "cache")
    reopened = kata.open(saved, lib)
    reopened_patch = reopened["patch"]
    assert isinstance(reopened_patch, kata.Geometry)
    np.testing.assert_array_equal(reopened_patch.point["position"], revised_patch.point["position"])


def test_cage_bind_and_deform_validation_and_edge_cases() -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube()

    with pytest.raises(ValueError, match=r"'method'.*one of .*got 'harmonic'"):
        deform.cage_bind(patch, cage, method="harmonic")
    with pytest.raises(ValueError, match="method='tet' requires volume"):
        deform.cage_bind(patch, cage, method="tet")
    with pytest.raises(ValueError, match="only valid for method='tet'"):
        deform.cage_bind(patch, cage, method="mvc", volume=vol)
    with pytest.raises(ValueError, match="only valid for method='tet'"):
        deform.cage_bind(patch, cage, method="mvc", exterior="affine")

    open_cage = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match="open"):
        deform.cage_bind(patch, open_cage, method="mvc")
    with pytest.raises(ValueError, match="open"):
        deform.cage_bind(patch, open_cage, method="green")

    # Sliver tet with exterior='affine' emits a warning.
    sliver = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.1, 0.1, 0.001]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    sliver_vol, _ = volume.tet_volume(sliver, cells=[[0, 1, 2, 3]])
    outside = kata.Geometry.polygons([[0.2, 0.2, 0.2], [0.3, 0.2, 0.2], [0.2, 0.3, 0.2]], [0, 1, 2])
    _, warn_report = deform.cage_bind(outside, sliver, method="tet", volume=sliver_vol, exterior="affine")
    assert warn_report["warnings"]

    # Passing a Geometry when interior nodes exist is rejected.
    sliver_int_vol, _ = volume.tet_volume(
        sliver,
        cells=[[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]],
        interior_rest=[[0.1, 0.1, 0.0002]],
    )
    b_int, _ = deform.cage_bind(outside, sliver, method="tet", volume=sliver_int_vol)
    with pytest.raises(ValueError, match="interior node"):
        deform.cage_deform(outside, b_int, sliver)

    # Unbound and missing IDs are reported without failing.
    binding, _ = deform.cage_bind(patch, cage, volume=vol)
    changed = kata.Geometry.polygons(
        [[0.2, 0.2, 0.5], [0.5, 0.2, 0.5], [0.5, 0.5, 0.5]],
        [0, 1, 2],
        point_ids=[500, 501, 999],
    )
    moved_cage = cage.replace(point={"position": cage.point["position"] + [0, 0.1, 0]})
    out, rep = deform.cage_deform(changed, binding, moved_cage)
    assert rep["moved"] == 2
    assert rep["unbound_ids"] == [999]
    assert rep["missing_ids"] == [502, 503, 504, 505]
    assert rep["warnings"]
    np.testing.assert_allclose(out.point["position"][2], [0.5, 0.5, 0.5])


def test_surface_conform_uint64_point_ids_and_validation() -> None:
    point_ids = [8251123092407151018, 17224402621524736311, 4344012266905410560]
    g = kata.Geometry.polygons(
        [[0.0, 0.0, 0.05], [0.2, 0.0, 0.05], [0.0, 0.2, 0.05]],
        [0, 1, 2],
        3,
        point_ids=np.array(point_ids, dtype=np.uint64),
    )
    floor = kata.Geometry.polygons(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    )
    out, report = deform.surface_conform(g, floor, points=g.point["id"].tolist(), offset_m=0.001, falloff="arap")
    assert out.point["id"].tolist() == point_ids
    assert report["max_contact_error_m"] < 1e-4

    # ndarray uint64 and object contact IDs preserve exact 64-bit values as well.
    for arr_points in (
        np.array(point_ids[:2], dtype=np.uint64),
        np.array(point_ids[:2], dtype=object),
    ):
        out_arr, _ = deform.surface_conform(g, floor, points=arr_points, offset_m=0.001, falloff="arap")
        assert out_arr.point["id"].tolist() == point_ids

    # Off-by-one ID above 2**63 must not collide via float64 rounding.
    with pytest.raises(ValueError, match="unknown contact point ID"):
        deform.surface_conform(g, floor, points=[17224402621524736312], offset_m=0.001, falloff="arap")

    bad_types: tuple[Any, ...] = (
        [1.5],
        [True],
        [np.bool_(1)],
        [[1, 2]],
        b"12",
        bytearray(b"12"),
        np.array([], dtype=np.float64),
        np.array([], dtype=bool),
        np.array([True], dtype=bool),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="points must"):
            deform.surface_conform(g, floor, points=bad_type, offset_m=0.001, falloff="arap")

    bad_values: tuple[Any, ...] = (
        [-1],
        [1 << 64],
        np.array(point_ids[0], dtype=np.uint64),
        np.array([point_ids[:2]], dtype=np.uint64),
        np.array([], dtype=np.uint64),
    )
    for bad_value in bad_values:
        with pytest.raises(ValueError, match="points must"):
            deform.surface_conform(g, floor, points=bad_value, offset_m=0.001, falloff="arap")


def test_cage_bind_localized_ids_and_region_avoid_exterior_extrapolation() -> None:
    cage, vol = _cube_cage()
    # Two disconnected quads: quad 0 sits inside the unit cube cage; quad 1 sits far away at x=10..11.
    id_base = (1 << 63) + 1000
    pids = np.arange(id_base, id_base + 8, dtype=np.uint64)
    positions = np.array(
        [
            [0.2, 0.2, 0.5],
            [0.8, 0.2, 0.5],
            [0.8, 0.8, 0.5],
            [0.2, 0.8, 0.5],
            [10.0, 0.2, 0.5],
            [11.0, 0.2, 0.5],
            [11.0, 0.8, 0.5],
            [10.0, 0.8, 0.5],
        ],
        dtype=np.float32,
    )
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.uint32)
    normals = np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)
    target = kata.Geometry.polygons(positions, quads, 4, point_ids=pids).replace(
        corner={"normal": normals},
        face={"region/local": np.array([True, False]), "region/empty": np.array([False, False])},
    )
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    shift = np.array([0.0, 0.25, 0.0], dtype=np.float32)
    moved_cage = cage.replace(point={"position": cage.point["position"] @ rot.T + shift})
    expected_local = positions[:4] @ rot.T + shift

    for bind_kwargs in ({"region": "local"}, {"ids": pids[:4]}):
        binding, bind_report = deform.cage_bind(target, cage, volume=vol, **bind_kwargs)
        assert bind_report["bound"] == 4
        assert bind_report["inside"] == 4
        assert bind_report["exterior"] == 0
        assert binding.value["localized"] is True

        out, rep = deform.cage_deform(target, binding, moved_cage)
        assert rep["moved"] == 4
        assert rep["warnings"] == []
        np.testing.assert_allclose(out.point["position"][:4], expected_local, atol=1e-4)
        np.testing.assert_allclose(out.corner["normal"][:4], np.tile([1.0, 0.0, 0.0], (4, 1)), atol=1e-4)
        # Unselected distant vertices stay bit-for-bit identical in position and normal.
        np.testing.assert_array_equal(out.point["position"][4:], target.point["position"][4:])
        np.testing.assert_array_equal(out.corner["normal"][4:], target.corner["normal"][4:])

    # Validation errors for localized cage_bind.
    with pytest.raises(ValueError, match="at most one"):
        deform.cage_bind(target, cage, volume=vol, ids=pids[:4], region="local")
    with pytest.raises(ValueError, match="no vertices"):
        deform.cage_bind(target, cage, volume=vol, region="empty")
    with pytest.raises(ValueError, match="unknown point ID"):
        deform.cage_bind(target, cage, volume=vol, ids=[int(pids[0]), int(pids[0]) + 999])


def test_cage_deform_weight_blending() -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube()
    # Translate +Y by 0.4 m so linear blend p_out = p_in + w * (p_deformed - p_in) is exact to verify.
    moved_cage = cage.replace(point={"position": cage.point["position"] + [0.0, 0.4, 0.0]})
    binding, _ = deform.cage_bind(patch, cage, volume=vol)

    # Dense 1D weights in [0, 1]: vertices 0,3 at w=0.0; 1,4 at w=0.5; 2,5 at w=1.0.
    dense = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0], dtype=np.float64)
    out_dense, rep_dense = deform.cage_deform(patch, binding, moved_cage, weights=dense)
    assert rep_dense["moved"] == 4
    np.testing.assert_array_equal(out_dense.point["position"][[0, 3]], patch.point["position"][[0, 3]])
    expected_pos = patch.point["position"].copy()
    expected_pos[:, 1] += (dense * 0.4).astype(np.float32)
    np.testing.assert_allclose(out_dense.point["position"], expected_pos, atol=1e-5)
    np.testing.assert_array_equal(out_dense.corner["uv"], patch.corner["uv"])

    # Dict {ids, weights} matching shape.fair / sculpt.sculpt gives bit-identical output to dense array.
    w_dict = {"ids": patch.point["id"][[1, 2, 4, 5]], "weights": [0.5, 1.0, 0.5, 1.0]}
    out_dict, rep_dict = deform.cage_deform(patch, binding, moved_cage, weights=w_dict)
    assert rep_dict["moved"] == 4
    np.testing.assert_array_equal(out_dict.point["position"], out_dense.point["position"])
    np.testing.assert_array_equal(out_dict.corner["normal"], out_dense.corner["normal"])

    # Rotation with partial weight tilts normals proportionally and keeps zero-weight island bit-identical.
    two_quads = kata.Geometry.polygons(
        [
            [0.2, 0.2, 0.5],
            [0.5, 0.2, 0.5],
            [0.5, 0.5, 0.5],
            [0.2, 0.5, 0.5],
            [0.6, 0.2, 0.5],
            [0.8, 0.2, 0.5],
            [0.8, 0.5, 0.5],
            [0.6, 0.5, 0.5],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
        point_ids=np.arange(700, 708, dtype=np.uint64),
    ).replace(
        corner={"normal": np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)},
        face={"region/left": np.array([True, False])},
    )
    b_two, _ = deform.cage_bind(two_quads, cage, volume=vol)
    rot_y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    rot_cage = cage.replace(point={"position": cage.point["position"] @ rot_y.T})
    out_reg, rep_reg = deform.cage_deform(two_quads, b_two, rot_cage, region="left")
    assert rep_reg["moved"] == 4
    np.testing.assert_array_equal(out_reg.point["position"][4:], two_quads.point["position"][4:])
    np.testing.assert_array_equal(out_reg.corner["normal"][4:], two_quads.corner["normal"][4:])
    np.testing.assert_allclose(out_reg.corner["normal"][:4], np.tile([1.0, 0.0, 0.0], (4, 1)), atol=1e-4)

    out_half, _ = deform.cage_deform(two_quads, b_two, rot_cage, weights=[0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out_half.point["position"][4:], two_quads.point["position"][4:])
    np.testing.assert_array_equal(out_half.corner["normal"][4:], two_quads.corner["normal"][4:])
    n0 = out_half.corner["normal"][0]
    assert n0[0] > 0.3
    assert n0[2] > 0.3

    out_ids, rep_ids = deform.cage_deform(two_quads, b_two, rot_cage, ids=[700, 701, 702, 703])
    assert rep_ids["moved"] == 4
    np.testing.assert_array_equal(out_ids.point["position"], out_reg.point["position"])
    np.testing.assert_array_equal(out_ids.corner["normal"], out_reg.corner["normal"])


def test_cage_deform_weights_validation_and_cold_replay(tmp_path: Path) -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube()
    moved_cage = cage.replace(point={"position": cage.point["position"] + [0.0, 0.4, 0.0]})
    binding, _ = deform.cage_bind(patch, cage, volume=vol)
    dense = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0], dtype=np.float64)

    out_zero, rep_zero = deform.cage_deform(patch, binding, moved_cage, weights={"ids": [], "weights": []})
    assert rep_zero["moved"] == 0
    np.testing.assert_array_equal(out_zero.point["position"], patch.point["position"])
    _, rep_miss = deform.cage_deform(patch, binding, moved_cage, weights={"ids": [9999], "weights": [1.0]})
    assert any("no longer exist" in w for w in rep_miss["warnings"])

    with pytest.raises(ValueError, match="at most one"):
        deform.cage_deform(patch, binding, moved_cage, weights=dense, region="patch")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        deform.cage_deform(patch, binding, moved_cage, weights=[0.0, 1.2, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        deform.cage_deform(patch, binding, moved_cage, weights=[np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="shape"):
        deform.cage_deform(patch, binding, moved_cage, weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="unknown point ID"):
        deform.cage_deform(patch, binding, moved_cage, ids=[9999])

    lib = kata.Library(tmp_path / "lib")
    cage_a = lib.add("cage", cage, kind="geometry", source="test", author="test", license="MIT")
    patch_a = lib.add("patch", patch, kind="geometry", source="test", author="test", license="MIT")
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    ch = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_a)
        .apply(source.load, "patch", value=patch_a)
        .apply(volume.tet_volume, "vol", id="vol", geometry="cage", cells=tets)
        .apply(deform.cage_bind, "bind", id="bind", geometry="patch", cage="cage", volume="vol", region="patch")
        .apply(
            deform.deform_field,
            "field",
            id="field",
            terms=[{"at": {"point": [0.5, 0.5, 0.5]}, "extent": 5.0, "falloff": [2.0, 4.0], "move": [0, 0.4, 0]}],
        )
        .apply(deform.deform, "cage", id="move_cage", field="field")
        .apply(
            deform.cage_deform,
            "patch",
            id="follow_cage",
            binding="bind",
            cage="cage",
            weights={"ids": patch.point["id"][[0, 1, 3, 4]].tolist(), "weights": [1.0, 0.5, 1.0, 0.5]},
        )
    )
    saved = tmp_path / "saved_weighted"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    reopened = kata.open(saved, lib)
    out_r = reopened["patch"]
    assert isinstance(out_r, kata.Geometry)
    np.testing.assert_array_equal(out_r.point["position"], ch["patch"].point["position"])  # type: ignore[union-attr]
    np.testing.assert_array_equal(out_r.point["position"][[2, 5]], patch.point["position"][[2, 5]])


def test_cage_deform_active_unbound_rejected_and_zero_masked_unbound_clean() -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube().replace(
        face={"region/patch": np.array([True, False]), "region/other": np.array([False, True])}
    )
    moved_cage = cage.replace(point={"position": cage.point["position"] + [0.0, 0.3, 0.0]})
    # Bind only quad 0 (IDs 500, 501, 503, 504); points 502 and 505 remain unbound.
    local_bind, _ = deform.cage_bind(patch, cage, volume=vol, region="patch")

    # Positive weight on any unbound vertex via dense weights, dict weights, region, or ids must raise ValueError.
    with pytest.raises(ValueError, match="unbound point ID"):
        deform.cage_deform(patch, local_bind, moved_cage, weights=[1.0, 1.0, 0.5, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="unbound point ID"):
        deform.cage_deform(patch, local_bind, moved_cage, weights={"ids": [500, 502], "weights": [1.0, 0.25]})
    with pytest.raises(ValueError, match="unbound point ID"):
        deform.cage_deform(patch, local_bind, moved_cage, region="other")
    with pytest.raises(ValueError, match="unbound point ID"):
        deform.cage_deform(patch, local_bind, moved_cage, ids=[500, 505])

    # Explicit masks setting w == 0 on unbound points succeed cleanly with zero warnings.
    valid_cases: tuple[dict[str, Any], ...] = (
        {"weights": [1.0, 0.5, 0.0, 1.0, 0.5, 0.0]},
        {"weights": {"ids": [500, 501, 503, 504], "weights": [1.0, 0.5, 1.0, 0.5]}},
        {"region": "patch"},
        {"ids": [500, 501, 503, 504]},
    )
    for kwargs in valid_cases:
        out, rep = deform.cage_deform(patch, local_bind, moved_cage, **kwargs)
        assert rep["warnings"] == []
        np.testing.assert_array_equal(out.point["position"][[2, 5]], patch.point["position"][[2, 5]])


def test_cage_deform_frozen_connected_boundary_preserves_normals_morphs_and_rest() -> None:
    cage, vol = _cube_cage()
    base = _quad_patch_inside_cube()
    # Connected 2-quad strip where quad 0 [0,1,4,3] and quad 1 [1,2,5,4] share boundary vertices 1 and 4,
    # with rest != position, nonzero morph/bump, and explicit corner normals.
    shifted_rest = (base.point["position"] + np.array([0.02, -0.01, 0.03], dtype=np.float32)).astype(np.float32)
    patch = base.replace(point={"rest": shifted_rest})
    rot_y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    moved_cage = cage.replace(point={"position": cage.point["position"] @ rot_y.T + [0.1, 0.2, 0.0]})

    full_bind, _ = deform.cage_bind(patch, cage, volume=vol)
    local_bind, _ = deform.cage_bind(patch, cage, volume=vol, ids=[502, 505])
    frozen_pts = [0, 1, 3, 4]
    frozen_corners = np.isin(patch.corner["point"], frozen_pts)

    cases: tuple[tuple[kata.Data, dict[str, Any], bool], ...] = (
        (full_bind, {"weights": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]}, False),
        (full_bind, {"weights": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]}, True),
        (local_bind, {}, False),
        (local_bind, {}, True),
    )
    for binding, kwargs, update_rest in cases:
        out, rep = deform.cage_deform(patch, binding, moved_cage, update_rest=update_rest, **kwargs)
        assert rep["moved"] == 2
        assert rep["warnings"] == []
        np.testing.assert_array_equal(out.point["position"][frozen_pts], patch.point["position"][frozen_pts])
        np.testing.assert_array_equal(out.point["morph/bump"][frozen_pts], patch.point["morph/bump"][frozen_pts])
        np.testing.assert_array_equal(out.point["rest"][frozen_pts], patch.point["rest"][frozen_pts])
        np.testing.assert_array_equal(out.corner["normal"][frozen_corners], patch.corner["normal"][frozen_corners])
        assert float(np.linalg.norm(out.point["position"][[2, 5]] - patch.point["position"][[2, 5]])) > 0.1
        if update_rest:
            assert float(np.linalg.norm(out.point["rest"][[2, 5]] - patch.point["rest"][[2, 5]])) > 0.1
        else:
            np.testing.assert_array_equal(out.point["rest"][[2, 5]], patch.point["rest"][[2, 5]])


def test_cage_deform_weights_strict_dtype_ndim_and_duplicate_id_validation() -> None:
    cage, vol = _cube_cage()
    patch = _quad_patch_inside_cube()
    moved_cage = cage.replace(point={"position": cage.point["position"] + [0.0, 0.2, 0.0]})
    binding, _ = deform.cage_bind(patch, cage, volume=vol)

    with pytest.raises(ValueError, match="1D"):
        deform.cage_deform(patch, binding, moved_cage, weights=np.ones((2, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="1D"):
        deform.cage_deform(patch, binding, moved_cage, weights={"ids": [500, 501], "weights": [[0.5, 1.0]]})
    with pytest.raises(ValueError, match="duplicate"):
        deform.cage_deform(patch, binding, moved_cage, weights={"ids": [500, 500], "weights": [0.2, 0.8]})

    bad_dense_cases: tuple[Any, ...] = (
        [True, False, True, False, True, False],
        ["0.5", "0.5", "0.5", "0.5", "0.5", "0.5"],
        "0.5",
        np.array([0.5 + 0j] * 6),
    )
    for bad_dense in bad_dense_cases:
        with pytest.raises(TypeError, match="numeric"):
            deform.cage_deform(patch, binding, moved_cage, weights=bad_dense)

    bad_dict_cases: tuple[Any, ...] = ([True, False], ["0.5", "1.0"], "0.5", np.array([0.5 + 0j, 1.0 + 0j]))
    for bad_dict_weights in bad_dict_cases:
        with pytest.raises(TypeError, match="numeric"):
            deform.cage_deform(patch, binding, moved_cage, weights={"ids": [500, 501], "weights": bad_dict_weights})


def _xy_skin_grid(
    nx: int = 11,
    ny: int = 11,
    *,
    span: float = 0.1,
    z: float = 0.0,
    id_base: int = (1 << 63) + 5000,
) -> kata.Geometry:
    xs = np.linspace(-span, span, nx, dtype=np.float32)
    ys = np.linspace(-span, span, ny, dtype=np.float32)
    positions = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float32)
    quads = [
        [r * nx + c, r * nx + c + 1, (r + 1) * nx + c + 1, (r + 1) * nx + c]
        for r in range(ny - 1)
        for c in range(nx - 1)
    ]
    point_ids = np.arange(id_base, id_base + len(positions), dtype=np.uint64)
    face_ids = np.arange(id_base + 10_000, id_base + 10_000 + len(quads), dtype=np.uint64)
    n_corners = len(quads) * 4
    normals = np.tile([0.0, 0.0, 1.0], (n_corners, 1)).astype(np.float32)
    return kata.Geometry.polygons(positions, quads, 4, point_ids=point_ids, face_ids=face_ids).replace(
        point={
            "rest": (positions + np.array([0.0, 0.0, -0.005], dtype=np.float32)).astype(np.float32),
            "morph/bump": np.tile([0.0, 0.0, 0.01], (len(positions), 1)).astype(np.float32),
            "outline_normal": np.tile([0.0, 0.0, 1.0], (len(positions), 1)).astype(np.float32),
        },
        corner={
            "normal": normals,
            "shading_normal": normals.copy(),
        },
    )


def _closed_box_obstacle(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> kata.Geometry:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    quads = np.array(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ],
        dtype=np.uint32,
    )
    return kata.Geometry.polygons(verts, quads, 4)


def _min_box_sdf(
    geom: kata.Geometry,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> float:
    pts = geom.point["position"].astype(np.float64)
    center = 0.5 * (np.asarray(lo, dtype=np.float64) + np.asarray(hi, dtype=np.float64))
    half = 0.5 * (np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64))
    q = np.abs(pts - center) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return float(np.min(outside + inside))


def test_resolve_clearance_single_and_multi_overlapping_obstacles() -> None:
    skin = _xy_skin_grid(11, 11, span=0.1, z=0.0)
    lo_a, hi_a = (-0.04, -0.04, -0.05), (0.02, 0.04, 0.012)
    lo_b, hi_b = (-0.02, -0.04, -0.05), (0.04, 0.04, 0.015)
    obs_a = _closed_box_obstacle(lo_a, hi_a)
    obs_b = _closed_box_obstacle(lo_b, hi_b)
    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.uint32), 3)

    # Single obstacle clearance with smooth falloff.
    out_single, rep_single = deform.resolve_clearance(skin, obs_a, clearance_m=0.003, falloff_m=0.04, smooth_iters=3)
    assert rep_single["obstacles_checked"] == 1
    assert rep_single["penetrating_before"] > 0
    assert rep_single["below_clearance_before"] >= rep_single["penetrating_before"]
    assert rep_single["penetrating_after"] == 0
    assert rep_single["moved_points"] > rep_single["penetrating_before"]
    assert rep_single["max_shift_m"] >= 0.0149
    # Interior top-face vertices (-0.02, 0) [row 59] and (0, 0) [row 60] clear top of obs_a (0.012 + 0.003 = 0.015).
    assert float(out_single.point["position"][59, 2]) >= 0.0149
    assert float(out_single.point["position"][60, 2]) >= 0.0149
    # Every vertex maintains >= clearance_m from obs_a after smoothing.
    assert _min_box_sdf(out_single, lo_a, hi_a) >= 0.003 - 1e-4
    # Far corner vertex stays untouched beyond falloff_m.
    np.testing.assert_array_equal(out_single.point["position"][0], skin.point["position"][0])

    # Multiple overlapping obstacles as list vs mapping vs kwargs give bit-identical results; empty skipped.
    out_list, rep_list = deform.resolve_clearance(
        skin, [obs_a, obs_b, empty], clearance_m=0.003, falloff_m=0.04, smooth_iters=3
    )
    out_dict, rep_dict = deform.resolve_clearance(
        skin, {"a": obs_a, "b": obs_b, "empty": empty}, clearance_m=0.003, falloff_m=0.04, smooth_iters=3
    )
    out_kw, rep_kw = deform.resolve_clearance(skin, a=obs_a, b=obs_b, clearance_m=0.003, falloff_m=0.04, smooth_iters=3)
    assert rep_list["obstacles_checked"] == 2
    assert rep_dict["obstacles_checked"] == 2
    assert rep_kw["obstacles_checked"] == 2
    assert rep_list["penetrating_after"] == 0
    assert float(out_list.point["position"][60, 2]) >= 0.0179
    assert _min_box_sdf(out_list, lo_a, hi_a) >= 0.003 - 1e-4
    assert _min_box_sdf(out_list, lo_b, hi_b) >= 0.003 - 1e-4
    np.testing.assert_array_equal(out_list.point["position"], out_dict.point["position"])
    np.testing.assert_array_equal(out_list.point["position"], out_kw.point["position"])

    # Coincident duplicate obstacles must not double-push.
    out_dup, rep_dup = deform.resolve_clearance(skin, [obs_a, obs_a], clearance_m=0.003, falloff_m=0.04, smooth_iters=3)
    assert rep_dup["obstacles_checked"] == 2
    np.testing.assert_allclose(out_dup.point["position"], out_single.point["position"], atol=1e-5)

    # max_shift_m caps every vertex shift.
    out_cap, rep_cap = deform.resolve_clearance(
        skin, obs_b, clearance_m=0.003, falloff_m=0.03, smooth_iters=2, max_shift_m=0.005
    )
    shifts = np.linalg.norm(out_cap.point["position"] - skin.point["position"], axis=1)
    assert float(shifts.max()) <= 0.005 + 1e-5
    assert rep_cap["max_shift_m"] <= 0.005 + 1e-5

    # Distant obstacle is a clean no-op.
    far_obs = _closed_box_obstacle((1.0, 1.0, 1.0), (1.1, 1.1, 1.1))
    out_far, rep_far = deform.resolve_clearance(skin, far_obs, clearance_m=0.003)
    assert rep_far["moved_points"] == 0
    assert rep_far["penetrating_before"] == 0
    assert rep_far["penetrating_after"] == 0
    assert rep_far["max_shift_m"] == 0.0
    np.testing.assert_array_equal(out_far.point["position"], skin.point["position"])


def test_resolve_clearance_frozen_boundary_preserves_normals_morphs_and_rest() -> None:
    base = _xy_skin_grid(7, 7, span=0.06, z=0.0)
    # Tag right half (x >= 0) as region/right; left half faces stay outside and share the x=0 boundary vertices.
    quad_pts = base.corner["point"].reshape(-1, 4)
    face_centers_x = base.point["position"][quad_pts, 0].mean(axis=1)
    skin = base.replace(face={"region/right": face_centers_x > 0.0})
    obs = _closed_box_obstacle((-0.05, -0.05, -0.05), (0.05, 0.05, 0.01))

    # Dense weights freezing x <= -0.01 (adjacent to moved x >= 0.0 vertices).
    dense_w = (skin.point["position"][:, 0] > -0.01).astype(np.float64)
    frozen_pts = np.flatnonzero(dense_w == 0.0)
    active_pts = np.flatnonzero(dense_w > 0.0)
    frozen_corners = np.isin(skin.corner["point"], frozen_pts)

    for update_rest in (False, True):
        out, rep = deform.resolve_clearance(
            skin,
            obs,
            clearance_m=0.003,
            falloff_m=0.03,
            weights=dense_w,
            smooth_iters=2,
            update_rest=update_rest,
        )
        assert rep["penetrating_after"] == 0
        assert rep["moved_points"] > 0
        # Zero-weight connected boundary vertices remain bit-for-bit identical across all attributes.
        np.testing.assert_array_equal(out.point["position"][frozen_pts], skin.point["position"][frozen_pts])
        np.testing.assert_array_equal(out.point["rest"][frozen_pts], skin.point["rest"][frozen_pts])
        np.testing.assert_array_equal(out.point["morph/bump"][frozen_pts], skin.point["morph/bump"][frozen_pts])
        np.testing.assert_array_equal(out.point["outline_normal"][frozen_pts], skin.point["outline_normal"][frozen_pts])
        np.testing.assert_array_equal(out.corner["normal"][frozen_corners], skin.corner["normal"][frozen_corners])
        np.testing.assert_array_equal(
            out.corner["shading_normal"][frozen_corners], skin.corner["shading_normal"][frozen_corners]
        )
        if update_rest:
            rest_shift = np.linalg.norm(out.point["rest"][active_pts] - skin.point["rest"][active_pts], axis=1)
            assert float(rest_shift.max()) > 0.005
        else:
            np.testing.assert_array_equal(out.point["rest"], skin.point["rest"])

    # Dict weights, ids, and region selectors work with high uint64 IDs.
    active_ids = skin.point["id"][active_pts]
    out_dict, _ = deform.resolve_clearance(
        skin, obs, clearance_m=0.003, weights={"ids": active_ids, "weights": np.ones(len(active_ids))}
    )
    out_ids, _ = deform.resolve_clearance(skin, obs, clearance_m=0.003, ids=active_ids)
    np.testing.assert_array_equal(out_dict.point["position"], out_ids.point["position"])

    out_reg, rep_reg = deform.resolve_clearance(skin, obs, clearance_m=0.003, region="right")
    assert rep_reg["penetrating_after"] == 0
    right_verts = np.unique(quad_pts[skin.face["region/right"]].ravel())
    left_only = np.setdiff1d(np.arange(len(skin.point["position"])), right_verts)
    np.testing.assert_array_equal(out_reg.point["position"][left_only], skin.point["position"][left_only])


def test_resolve_clearance_validation() -> None:
    skin = _xy_skin_grid(5, 5, span=0.05, z=0.0)
    obs_a = _closed_box_obstacle((-0.03, -0.03, -0.05), (0.01, 0.03, 0.01))
    first_pid = int(skin.point["id"][0])

    with pytest.raises(ValueError, match="at least one obstacle"):
        deform.resolve_clearance(skin)
    with pytest.raises(ValueError, match="at least one obstacle"):
        deform.resolve_clearance(skin, [])
    with pytest.raises(ValueError, match="at least one obstacle"):
        deform.resolve_clearance(skin, {})
    with pytest.raises(TypeError, match="Geometry"):
        deform.resolve_clearance(skin, "obs")
    with pytest.raises(TypeError, match="Geometry"):
        deform.resolve_clearance(skin, [123])
    with pytest.raises(ValueError, match="clearance_m"):
        deform.resolve_clearance(skin, obs_a, clearance_m=-0.001)
    with pytest.raises(ValueError, match="clearance_m"):
        deform.resolve_clearance(skin, obs_a, clearance_m=np.nan)
    with pytest.raises(TypeError, match="bool"):
        deform.resolve_clearance(skin, obs_a, clearance_m=True)
    with pytest.raises(ValueError, match="falloff_m"):
        deform.resolve_clearance(skin, obs_a, falloff_m=-0.01)
    with pytest.raises(ValueError, match="smooth_iters"):
        deform.resolve_clearance(skin, obs_a, smooth_iters=-1)
    with pytest.raises(TypeError, match=r"smooth_iters.*integer >= 0.*True"):
        deform.resolve_clearance(skin, obs_a, smooth_iters=True)
    with pytest.raises(ValueError, match="max_shift_m"):
        deform.resolve_clearance(skin, obs_a, max_shift_m=0.0)
    with pytest.raises(ValueError, match="at most one"):
        deform.resolve_clearance(skin, obs_a, ids=[first_pid], weights=np.ones(len(skin.point["id"])))
    with pytest.raises(ValueError, match="unknown point ID"):
        deform.resolve_clearance(skin, obs_a, ids=[first_pid - 1])
    with pytest.raises(ValueError, match="duplicate"):
        deform.resolve_clearance(skin, obs_a, weights={"ids": [first_pid, first_pid], "weights": [0.5, 1.0]})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        deform.resolve_clearance(skin, obs_a, weights=np.full(len(skin.point["id"]), 1.5))
    with pytest.raises(TypeError, match="numeric"):
        deform.resolve_clearance(skin, obs_a, weights=[True] * len(skin.point["id"]))


def test_resolve_clearance_recipe_cold_replay(tmp_path: Path) -> None:
    skin = _xy_skin_grid(5, 5, span=0.05, z=0.0)
    obs_a = _closed_box_obstacle((-0.03, -0.03, -0.05), (0.01, 0.03, 0.01))
    obs_b = _closed_box_obstacle((-0.01, -0.03, -0.05), (0.03, 0.03, 0.012))

    # Recipe cold replay covering both single-obstacle (`obstacles=`) and multi-obstacle (`**more_obstacles`) steps.
    lib = kata.Library(tmp_path / "lib")
    skin_a = lib.add("skin", skin, kind="geometry", source="test", author="test", license="MIT")
    oa_asset = lib.add("obs_a", obs_a, kind="geometry", source="test", author="test", license="MIT")
    ob_asset = lib.add("obs_b", obs_b, kind="geometry", source="test", author="test", license="MIT")

    ch = (
        kata.Character(lib)
        .apply(source.load, "skin", value=skin_a)
        .apply(source.load, "obs_a", value=oa_asset)
        .apply(source.load, "obs_b", value=ob_asset)
        .apply(
            deform.resolve_clearance,
            "skin_one",
            id="clear_one",
            geometry="skin",
            obstacles="obs_a",
            clearance_m=0.003,
        )
        .apply(
            deform.resolve_clearance,
            "skin",
            id="clear_both",
            obs_a="obs_a",
            obs_b="obs_b",
            clearance_m=0.003,
            falloff_m=0.03,
            smooth_iters=3,
        )
    )
    saved = tmp_path / "saved_clearance"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    out_orig = ch["skin"]
    out_rebuilt = rebuilt["skin"]
    assert isinstance(out_orig, kata.Geometry)
    assert isinstance(out_rebuilt, kata.Geometry)
    np.testing.assert_array_equal(out_rebuilt.point["position"], out_orig.point["position"])
    assert float(out_rebuilt.point["position"][12, 2]) >= 0.0149

    # Also verify Character.apply_steps cold replay produces bit-identical output.
    ch_batch = kata.Character(lib).apply_steps(
        [
            (source.load, "skin", {"value": skin_a}),
            (source.load, "obs_a", {"value": oa_asset}),
            (source.load, "obs_b", {"value": ob_asset}),
            (
                deform.resolve_clearance,
                "skin",
                {
                    "id": "clear_both",
                    "obs_a": "obs_a",
                    "obs_b": "obs_b",
                    "clearance_m": 0.003,
                    "falloff_m": 0.03,
                    "smooth_iters": 3,
                },
            ),
        ]
    )
    saved_batch = tmp_path / "saved_clearance_batch"
    kata.save(ch_batch, saved_batch)
    shutil.rmtree(saved_batch / "cache")
    rebuilt_batch = kata.open(saved_batch, lib)
    batch_geom = rebuilt_batch["skin"]
    assert isinstance(batch_geom, kata.Geometry)
    np.testing.assert_array_equal(batch_geom.point["position"], out_orig.point["position"])


def test_resolve_clearance_inward_obstacle_zero_smooth_falloff_and_open_rim_guard() -> None:
    skin = _xy_skin_grid(11, 11, span=0.1, z=0.0)

    # 1. Inward-wound closed obstacle must be flipped internally and push skin strictly outward.
    outward_box = _closed_box_obstacle((-0.03, -0.03, -0.05), (0.03, 0.03, 0.012))
    inward_quads = outward_box.corner["point"].reshape(-1, 4)[:, [0, 3, 2, 1]]
    inward_box = kata.Geometry.polygons(outward_box.point["position"], inward_quads, 4)
    out_inward, rep_inward = deform.resolve_clearance(
        skin, inward_box, clearance_m=0.003, falloff_m=0.04, smooth_iters=2
    )
    assert rep_inward["penetrating_before"] > 0
    assert rep_inward["penetrating_after"] == 0
    assert float(out_inward.point["position"][60, 2]) >= 0.0149

    # 2. smooth_iters=0 with falloff_m > 0 enforces clearance if harmonic falloff pulls neighbors into a 2nd obstacle.
    grid9 = _xy_skin_grid(9, 9, span=0.08, z=0.0)
    obs_low = _closed_box_obstacle((-0.05, -0.04, -0.05), (-0.01, 0.04, 0.02))
    obs_overhang = _closed_box_obstacle((0.005, -0.04, 0.004), (0.05, 0.04, 0.04))
    _, rep_zero_smooth = deform.resolve_clearance(
        grid9, [obs_low, obs_overhang], clearance_m=0.002, falloff_m=0.06, smooth_iters=0
    )
    assert rep_zero_smooth["penetrating_before"] > 0
    assert rep_zero_smooth["penetrating_after"] == 0

    # 3. Open-surface obstacle rim guard: vertices laterally past the open patch rim stay untouched.
    open_plate = kata.Geometry.polygons(
        [[-0.03, -0.03, 0.01], [0.03, -0.03, 0.01], [0.03, 0.03, 0.01], [-0.03, 0.03, 0.01]],
        [[0, 1, 2, 3]],
        4,
    )
    out_open, rep_open = deform.resolve_clearance(skin, open_plate, clearance_m=0.002, falloff_m=0.0, smooth_iters=0)
    assert rep_open["penetrating_after"] == 0
    assert float(out_open.point["position"][60, 2]) >= 0.0119
    pos_xy = skin.point["position"][:, :2]
    past_rim = (np.abs(pos_xy[:, 0]) >= 0.06) | (np.abs(pos_xy[:, 1]) >= 0.06)
    np.testing.assert_array_equal(out_open.point["position"][past_rim], skin.point["position"][past_rim])

    # 4. Open-surface obstacle back-half-space guard: an un-intersecting cube 2 cm behind an open sheet
    #    extending down to 18 cm behind it must NOT be treated as penetrating or teleported across the sheet.
    deep_cube = _closed_box_obstacle((-0.02, -0.02, -0.18), (0.02, 0.02, -0.02))
    out_deep, rep_deep = deform.resolve_clearance(
        deep_cube, open_plate, clearance_m=0.002, falloff_m=0.0, smooth_iters=0
    )
    assert rep_deep["penetrating_before"] == 0
    assert rep_deep["penetrating_after"] == 0
    assert rep_deep["moved_points"] == 0
    np.testing.assert_array_equal(out_deep.point["position"], deep_cube.point["position"])

    # 5. Non-bool update_rest raises TypeError (consistent with cage_deform and surface_conform).
    with pytest.raises(TypeError):
        deform.resolve_clearance(skin, outward_box, update_rest="yes")


def test_resolve_clearance_thin_sheet_near_slender_rod_preserves_same_side() -> None:
    # Closed slender rod along X, centered at y=0, z=0 with radius 8 mm.
    segs = 24
    radius = 0.008
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    pts = [[x, float(radius * np.cos(ang)), float(radius * np.sin(ang))] for x in (-0.12, 0.12) for ang in angles]
    cap0, cap1 = len(pts), len(pts) + 1
    pts.extend(([-0.12, 0.0, 0.0], [0.12, 0.0, 0.0]))
    tris: list[list[int]] = []
    for s in range(segs):
        nxt = (s + 1) % segs
        a0, a1, b0, b1 = s, nxt, segs + s, segs + nxt
        tris.extend(([a0, b1, b0], [a0, a1, b1], [cap0, a1, a0], [cap1, b0, b1]))
    rod = kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), np.asarray(tris, dtype=np.uint32), 3)

    # Thin quad sheet lying on +Z (z = +0.014) dipping to z = -0.003 past the rod centerline at y = 0.
    base = _xy_skin_grid(13, 17, span=0.07, z=0.014)
    pos = base.point["position"].copy()
    dip = np.exp(-(pos[:, 1] ** 2) / (2.0 * 0.012**2))
    pos[:, 2] = (0.014 - 0.017 * dip).astype(np.float32)
    sheet = base.replace(point={"position": pos})

    out, rep = deform.resolve_clearance(sheet, rod, clearance_m=0.002, falloff_m=0.025, smooth_iters=3)
    assert rep["penetrating_before"] > 0
    assert rep["penetrating_after"] == 0
    out_pos = out.point["position"].astype(np.float64)
    assert float(out_pos[:, 2].min()) > -0.001
    crest = np.abs(pos[:, 1]) < 1e-4
    assert float(out_pos[crest, 2].min()) >= radius + 0.002 - 2e-4
    # No quad edge cuts across the slender rod shaft.
    quads = out.corner["point"].reshape(-1, 4)
    for c0, c1 in ((0, 1), (1, 2), (2, 3), (3, 0)):
        mids = 0.5 * (out_pos[quads[:, c0]] + out_pos[quads[:, c1]])
        assert float(np.hypot(mids[:, 1], mids[:, 2]).min()) >= radius - 2e-4

    # Repeated clearance call against the same obstacle hits the SignedSurface cache bit-identically.
    out_repeat, rep_repeat = deform.resolve_clearance(sheet, rod, clearance_m=0.002, falloff_m=0.025, smooth_iters=3)
    np.testing.assert_array_equal(out_repeat.point["position"], out.point["position"])
    assert rep_repeat == rep


def _dome_quad_mesh(
    nx: int,
    ny: int,
    *,
    radius: float = 0.20,
    bunched: bool = False,
    id_base: int = 1000,
) -> kata.Geometry:
    half_span = radius * 0.62
    t_x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    t_y = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    xs = (2.0 * t_x - 1.0) * half_span
    ys = (2.0 * t_y - 1.0) * half_span
    positions = np.array(
        [[x, y, float(np.sqrt(max(radius * radius - x * x - y * y, 0.0)))] for y in ys for x in xs],
        dtype=np.float32,
    )
    if bunched:
        for r in range(1, ny - 1):
            sy = float(np.sin(np.pi * t_y[r]))
            for c in range(1, nx - 1):
                sx = float(np.sin(np.pi * t_x[c]))
                bx = t_x[c] - 0.26 * sx * sy
                by = t_y[r] - 0.26 * sy * sx
                x = (2.0 * bx - 1.0) * half_span
                y = (2.0 * by - 1.0) * half_span
                z = float(np.sqrt(max(radius * radius - x * x - y * y, 0.0)))
                positions[r * nx + c] = [x, y, z]
    quads = np.array(
        [
            [r * nx + c, r * nx + c + 1, (r + 1) * nx + c + 1, (r + 1) * nx + c]
            for r in range(ny - 1)
            for c in range(nx - 1)
        ],
        dtype=np.uint32,
    )
    pids = np.arange(id_base, id_base + len(positions), dtype=np.uint64)
    fids = np.arange(id_base + 50_000, id_base + 50_000 + len(quads), dtype=np.uint64)
    norms = positions / np.linalg.norm(positions, axis=1, keepdims=True)
    return kata.Geometry.polygons(positions, quads, 4, point_ids=pids, face_ids=fids).replace(
        point={"rest": positions.copy()},
        corner={"normal": norms[quads.reshape(-1)].astype(np.float32)},
    )


def _mean_quad_aspect_ratio(geom: kata.Geometry) -> float:
    pts = geom.point["position"].astype(np.float64)
    quads = geom.corner["point"].reshape(-1, 4)
    ratios = []
    for q in quads:
        lens = [float(np.linalg.norm(pts[q[(i + 1) % 4]] - pts[q[i]])) for i in range(4)]
        ratios.append(max(lens) / max(min(lens), 1e-12))
    return float(np.mean(ratios))


def test_surface_relax_curved_dome_reduces_bunching_without_amputation() -> None:
    radius = 0.20
    target = _dome_quad_mesh(25, 25, radius=radius, bunched=False, id_base=100)
    bunched = _dome_quad_mesh(11, 11, radius=radius, bunched=True, id_base=(1 << 63) + 2000)

    ar_before = _mean_quad_aspect_ratio(bunched)
    out, report = deform.surface_relax(bunched, target, iterations=40, step=0.4, boundary="fix")
    ar_after = _mean_quad_aspect_ratio(out)

    assert report["moved"] > 0
    assert report["folds"]["inverted"] == 0
    assert report["folds"]["collapsed"] == 0
    assert report["edge_length_cv_after"] < report["edge_length_cv_before"] * 0.65
    assert ar_after < ar_before * 0.85

    # Forward error (relaxed verts -> target surface) stays tiny.
    assert report["max_target_error_m"] < 1e-3
    # Reverse error (target dome vertices -> relaxed surface) & dome apex height prove zero tip amputation.
    out_pts = out.point["position"].astype(np.float64)
    assert abs(float(out_pts[:, 2].max()) - radius) < 3e-3
    target_pts = target.point["position"].astype(np.float64)
    out_mesh = kata.core.packing.from_geometry(out)
    reverse_closest = kata.kernels.native.closest_points(
        out_mesh, target_pts, np.arange(len(out_mesh["indices"]), dtype=np.uint32)
    )
    reverse_dists = np.linalg.norm(target_pts - reverse_closest["point"].astype(np.float64), axis=1)
    assert float(reverse_dists.max()) < 4e-3

    # Open boundary loop stays bit-exact under default boundary="fix".
    nx = 11
    bdy_rows = [r * nx + c for r in range(nx) for c in range(nx) if r in (0, nx - 1) or c in (0, nx - 1)]
    np.testing.assert_array_equal(out.point["position"][bdy_rows], bunched.point["position"][bdy_rows])
    np.testing.assert_array_equal(out.face["size"], bunched.face["size"])


def _ellipsoid_stub(n_lat: int, n_lon: int, *, bunched_lat: bool) -> kata.Geometry:
    u = np.linspace(0.0, 1.0, n_lat, dtype=np.float64)
    if bunched_lat:
        u = u + 0.16 * np.sin(2.0 * np.pi * u)
    phi = u * np.pi
    theta = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False, dtype=np.float64)
    rx, ry, rz = 0.08, 0.18, 0.08
    verts = [[0.0, ry, 0.0]]
    for p in phi[1:-1]:
        sp, cp = float(np.sin(p)), float(np.cos(p))
        verts.extend([rx * sp * float(np.cos(t)), ry * cp, rz * sp * float(np.sin(t))] for t in theta)
    verts.append([0.0, -ry, 0.0])
    south = len(verts) - 1
    tris: list[list[int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append([0, 1 + jn, 1 + j])
        base_last = 1 + (n_lat - 3) * n_lon
        tris.append([south, base_last + j, base_last + jn])
    for i in range(n_lat - 3):
        r0 = 1 + i * n_lon
        r1 = r0 + n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.extend([[r0 + j, r0 + jn, r1 + jn], [r0 + j, r1 + jn, r1 + j]])
    return kata.Geometry.polygons(np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32), 3)


def test_surface_relax_closed_stub_preserves_tips_without_fixed_vertices() -> None:
    stub_target = _ellipsoid_stub(25, 32, bunched_lat=False)
    stub_bunched = _ellipsoid_stub(13, 16, bunched_lat=True)
    stub_out, stub_rep = deform.surface_relax(stub_bunched, stub_target, iterations=30, step=0.4)
    assert stub_rep["edge_length_cv_after"] < stub_rep["edge_length_cv_before"] * 0.75
    assert stub_rep["max_target_error_m"] < 2e-3
    assert stub_rep["folds"]["inverted"] == 0
    # Both tips stay anchored at +/- 0.18 m, whereas unconstrained 3D fair amputates the tips.
    stub_y = stub_out.point["position"][:, 1].astype(np.float64)
    assert abs(float(stub_y.max()) - 0.18) < 2e-3
    assert abs(float(stub_y.min()) + 0.18) < 2e-3
    faired_stub, _ = shape.fair(stub_bunched, mode="uniform", relax=0.4, iterations=30, preserve_volume=0.0)
    faired_tip_loss = 0.18 - float(faired_stub.point["position"][:, 1].max())
    assert faired_tip_loss > 0.03
    stub_mesh = kata.core.packing.from_geometry(stub_out)
    stub_rev = kata.kernels.native.closest_points(
        stub_mesh,
        stub_target.point["position"].astype(np.float64),
        np.arange(len(stub_mesh["indices"]), dtype=np.uint32),
    )
    stub_rev_err = np.linalg.norm(
        stub_target.point["position"].astype(np.float64) - stub_rev["point"].astype(np.float64), axis=1
    )
    assert float(stub_rev_err.max()) < 0.01
    assert float(stub_rev_err.max()) < faired_tip_loss * 0.35


def test_surface_relax_fixed_plane_slide_curve_slide_and_boundary_modes() -> None:
    # 1. Plane-slide constraint on X=0 midline over a curved surface + bit-exact fixed vertex.
    id_base = (1 << 63) + 9000
    xs_t = np.linspace(-0.2, 0.2, 9)
    ys_t = np.linspace(0.0, 0.4, 9)
    target = kata.Geometry.polygons(
        [[x, y, 0.1 * (1.0 - (x / 0.25) ** 2)] for y in ys_t for x in xs_t],
        [[r * 9 + c, r * 9 + c + 1, (r + 1) * 9 + c + 1, (r + 1) * 9 + c] for r in range(8) for c in range(8)],
        4,
    )
    xs = [-0.2, -0.1, 0.0, 0.1, 0.2]
    ys = [0.0, 0.02, 0.06, 0.15, 0.4]
    pts = np.array([[x, y, 0.1 * (1.0 - (x / 0.25) ** 2)] for y in ys for x in xs], dtype=np.float32)
    quads = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    pids = np.arange(id_base, id_base + len(pts), dtype=np.uint64)
    src = kata.Geometry.polygons(pts, quads, 4, point_ids=pids).replace(
        point={"rest": pts.copy(), "morph/bump": np.tile([0.0, 0.0, 0.01], (len(pts), 1)).astype(np.float32)}
    )
    midline_ids = pids[[1 * 5 + 2, 2 * 5 + 2, 3 * 5 + 2]]
    pinned_interior = int(pids[1 * 5 + 1])

    out_plane, rep_plane = deform.surface_relax(
        src,
        target,
        iterations=20,
        step=0.4,
        fixed=[pinned_interior],
        slides=[{"ids": midline_ids, "plane": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
        update_rest=False,
    )
    assert rep_plane["edge_length_cv_after"] < rep_plane["edge_length_cv_before"]
    # Fixed vertex stays bit-exact.
    np.testing.assert_array_equal(out_plane.point["position"][6], src.point["position"][6])
    # Midline stays strictly on X=0 while relaxing along Y/Z.
    for row in (7, 12, 17):
        assert abs(float(out_plane.point["position"][row, 0])) < 1e-6
        assert abs(float(out_plane.point["position"][row, 1] - src.point["position"][row, 1])) > 1e-3
    # update_rest=False preserves point["rest"] bit-for-bit.
    np.testing.assert_array_equal(out_plane.point["rest"], src.point["rest"])

    # update_rest=True carries rest along with positions.
    out_rest, _ = deform.surface_relax(
        src,
        target,
        iterations=10,
        step=0.4,
        fixed=[pinned_interior],
        update_rest=True,
    )
    np.testing.assert_allclose(out_rest.point["rest"], out_rest.point["position"], atol=1e-6)
    np.testing.assert_array_equal(out_rest.point["rest"][6], src.point["rest"][6])

    # boundary="slide" equalizes open boundary spacing while staying on the open target rim; max_slide_m caps move.
    out_bdy_slide, _ = deform.surface_relax(src, target, iterations=15, step=0.4, boundary="slide")
    assert abs(float(out_bdy_slide.point["position"][2, 1])) < 1e-4

    out_capped, rep_capped = deform.surface_relax(src, target, iterations=20, step=0.5, max_slide_m=0.005)
    shifts = np.linalg.norm(out_capped.point["position"] - src.point["position"], axis=1)
    assert float(shifts.max()) <= 0.005 + 1e-5
    assert rep_capped["peak_move_m"] <= 0.005 + 1e-5

    # UV seam splitting does not tear shared vertices during relaxation.
    seamed_uv = np.zeros((len(src.corner["point"]), 2), dtype=np.float32)
    seamed_uv[len(seamed_uv) // 2 :] = [0.75, 0.25]
    seamed = src.replace(corner={"uv": seamed_uv})
    out_seamed, _ = deform.surface_relax(seamed, target, iterations=12, step=0.4)
    np.testing.assert_array_equal(out_seamed.corner["uv"], seamed_uv)
    assert len(out_seamed.point["id"]) == len(src.point["id"])


def test_surface_relax_curve_slide_open_and_closed_loops() -> None:
    id_base = (1 << 63) + 9500
    flat = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2, 3]], 4)

    # 1. Open circular arc curve slide equalizes spacing while staying on the curve polyline.
    angles = np.array([0.0, 0.08, 0.20, 0.45, np.pi / 2.0])
    radii = [0.3, 0.4, 0.5]
    arc_pts = np.array([[r * np.cos(a), r * np.sin(a), 0.0] for r in radii for a in angles], dtype=np.float32)
    arc_quads = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(2) for c in range(4)]
    arc_pids = np.arange(id_base, id_base + len(arc_pts), dtype=np.uint64)
    arc_mesh = kata.Geometry.polygons(arc_pts, arc_quads, 4, point_ids=arc_pids)
    curve_poly = [[0.3 * np.cos(a), 0.3 * np.sin(a), 0.0] for a in np.linspace(0.0, np.pi / 2.0, 65)]
    out_curve, _ = deform.surface_relax(
        arc_mesh,
        flat,
        iterations=25,
        step=0.4,
        fixed=[int(arc_pids[0]), int(arc_pids[4])],
        slides=[{"ids": arc_pids[1:4], "curve": curve_poly, "closed": False}],
    )
    out_arc_xy = out_curve.point["position"][:5, :2].astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(out_arc_xy[1:4], axis=1), 0.3, atol=5e-4)
    out_angles = np.arctan2(out_arc_xy[:, 1], out_arc_xy[:, 0])
    before_gap = (angles[4] - angles[3]) - (angles[1] - angles[0])
    after_gap = abs((out_angles[4] - out_angles[3]) - (out_angles[1] - out_angles[0]))
    assert after_gap < before_gap * 0.5

    # 2. Closed circular curve slide (closed=True) equalizes ring spacing without shrinking radius.
    ring_n = 12
    ring_u = np.linspace(0.0, 1.0, ring_n, endpoint=False)
    ring_ang = (ring_u + 0.08 * np.sin(2.0 * np.pi * ring_u)) * (2.0 * np.pi)
    ring_pts = np.array(
        [[r * np.cos(a), r * np.sin(a), 0.0] for r in (0.2, 0.3) for a in ring_ang],
        dtype=np.float32,
    )
    ring_quads = [[i, (i + 1) % ring_n, ring_n + (i + 1) % ring_n, ring_n + i] for i in range(ring_n)]
    ring_pids = np.arange(id_base + 500, id_base + 500 + len(ring_pts), dtype=np.uint64)
    ring_mesh = kata.Geometry.polygons(ring_pts, ring_quads, 4, point_ids=ring_pids)
    circle_curve = [[0.2 * np.cos(a), 0.2 * np.sin(a), 0.0] for a in np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)]
    out_ring, _ = deform.surface_relax(
        ring_mesh,
        flat,
        iterations=25,
        step=0.4,
        slides=[{"ids": ring_pids[:ring_n], "curve": circle_curve, "closed": True}],
    )
    inner_xy = out_ring.point["position"][:ring_n, :2].astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(inner_xy, axis=1), 0.2, atol=5e-4)
    inner_edges_before = np.linalg.norm(
        np.roll(ring_pts[:ring_n, :2], -1, axis=0) - ring_pts[:ring_n, :2],
        axis=1,
    )
    inner_edges_after = np.linalg.norm(np.roll(inner_xy, -1, axis=0) - inner_xy, axis=1)
    assert float(np.std(inner_edges_after)) < float(np.std(inner_edges_before)) * 0.5


def test_surface_relax_normal_guard_thin_slab_and_adjacent_fingers() -> None:
    # 1. Thin double-sided slab: top at z=+0.002 (+Z), bottom at z=-0.002 (-Z).
    slab = kata.Geometry.polygons(
        [
            [-1.0, -1.0, 0.002],
            [1.0, -1.0, 0.002],
            [1.0, 1.0, 0.002],
            [-1.0, 1.0, 0.002],
            [-1.0, -1.0, -0.002],
            [1.0, -1.0, -0.002],
            [1.0, 1.0, -0.002],
            [-1.0, 1.0, -0.002],
        ],
        [[0, 1, 2, 3], [4, 7, 6, 5]],
        4,
    )
    xs = [-0.2, -0.15, 0.05, 0.2]
    src_pts = [[x, y, -0.0005] for y in xs for x in xs]  # deliberately closer to bottom -Z sheet
    quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    patch = kata.Geometry.polygons(src_pts, quads, 4)

    guarded, rep_guarded = deform.surface_relax(patch, slab, iterations=12, step=0.4, min_normal_dot=0.2)
    interior_rows = [5, 6, 9, 10]
    np.testing.assert_allclose(guarded.point["position"][interior_rows, 2], 0.002, atol=1e-4)
    assert rep_guarded["edge_length_cv_after"] < rep_guarded["edge_length_cv_before"]

    unguarded, _ = deform.surface_relax(patch, slab, iterations=5, step=0.4, min_normal_dot=-1.0)
    np.testing.assert_allclose(unguarded.point["position"][interior_rows, 2], -0.002, atol=1e-4)

    # 2. Adjacent narrow finger walls separated by 3 mm: +X wall at x=0.008 and opposing -X wall at x=0.011.
    fingers = kata.Geometry.polygons(
        [
            [0.008, -0.05, -0.05],
            [0.008, 0.05, -0.05],
            [0.008, 0.05, 0.05],
            [0.008, -0.05, 0.05],
            [0.011, -0.05, -0.05],
            [0.011, -0.05, 0.05],
            [0.011, 0.05, 0.05],
            [0.011, 0.05, -0.05],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
    )
    ys = [-0.03, -0.02, 0.01, 0.03]
    # Patch on finger A (+X winding normal), perturbed slightly toward finger B (x=0.0098, closer to 0.011!).
    f_pts = [[0.0098, y, z] for z in ys for y in ys]
    finger_patch = kata.Geometry.polygons(f_pts, quads, 4)
    out_finger, _ = deform.surface_relax(finger_patch, fingers, iterations=10, step=0.4, min_normal_dot=0.2)
    np.testing.assert_allclose(out_finger.point["position"][interior_rows, 0], 0.008, atol=1e-4)


def test_surface_relax_publishes_and_checks_its_limits(tmp_path: Path) -> None:
    params = kata.spec("surface_relax")["parameters"]
    assert {k: v["range"] for k, v in params.items() if "range" in v} == {
        "iterations": ">= 0",
        "step": "[0, 1]",
        "max_aspect": ">= 1",
        "corner_angle_deg": "[0, 180]",
        "max_slide_m": "> 0",
        "min_normal_dot": "[-1, 1]",
        "gap": ">= 0",
    }
    grid = _cylinder(1, (0, 1))
    with pytest.raises(ValueError, match=r"step.*surface_relax.*\[0, 1\].*1.5") as direct:
        deform.surface_relax(grid, grid, step=1.5)
    with pytest.raises(kata.Refused) as applied:
        kata.Character(kata.Library(tmp_path)).apply(deform.surface_relax, "mesh", step=1.5)
    assert str(applied.value) == str(direct.value)


def test_surface_relax_validation_weights_and_recipe_cold_replay(tmp_path: Path) -> None:
    xs = [0.0, 0.1, 0.6, 1.0]
    pts = [[x, y, 0.0] for y in xs for x in xs]
    quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    pids = np.arange(300, 316, dtype=np.uint64)
    grid = kata.Geometry.polygons(pts, quads, 4, point_ids=pids)
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)

    with pytest.raises(ValueError, match="iterations"):
        deform.surface_relax(grid, plane, iterations=-1)
    with pytest.raises(ValueError, match="step"):
        deform.surface_relax(grid, plane, step=1.5)
    with pytest.raises(ValueError, match="boundary"):
        deform.surface_relax(grid, plane, boundary="clamp")
    with pytest.raises(ValueError, match="max_slide_m"):
        deform.surface_relax(grid, plane, max_slide_m=0.0)
    with pytest.raises(TypeError, match="max_slide_m"):
        deform.surface_relax(grid, plane, max_slide_m="0.01")
    with pytest.raises(TypeError, match="max_slide_m"):
        deform.surface_relax(grid, plane, max_slide_m=True)
    with pytest.raises(ValueError, match="min_normal_dot"):
        deform.surface_relax(grid, plane, min_normal_dot=1.5)
    with pytest.raises(TypeError, match="bool"):
        deform.surface_relax(grid, plane, update_rest="yes")
    with pytest.raises(TypeError, match="numeric"):
        deform.surface_relax(
            grid,
            plane,
            slides=[{"ids": [305], "plane": [[True, False, False], [True, False, False]]}],
        )
    with pytest.raises(TypeError, match="numeric"):
        deform.surface_relax(
            grid,
            plane,
            slides=[{"ids": [305], "curve": [[True, False, False], [False, True, False]]}],
        )
    with pytest.raises(ValueError, match="needs 'plane' or 'curve' or 'target_region'"):
        deform.surface_relax(grid, plane, slides=[{"ids": [305]}])
    with pytest.raises(ValueError, match="multiple slide"):
        deform.surface_relax(
            grid,
            plane,
            slides=[
                {"ids": [305], "plane": [[0, 0, 0], [1, 0, 0]]},
                {"ids": [305], "plane": [[0, 0, 0], [0, 1, 0]]},
            ],
        )
    with pytest.raises(ValueError, match="closed"):
        deform.surface_relax(
            grid,
            plane,
            slides=[{"ids": [305], "plane": [[0, 0, 0], [1, 0, 0]], "closed": True}],
        )
    with pytest.raises(ValueError, match="nonzero"):
        deform.surface_relax(grid, plane, slides=[{"ids": [305], "plane": [[0, 0, 0], [0, 0, 0]]}])

    # Zero-weight localization leaves unweighted vertices bit-exact.
    out_w, _ = deform.surface_relax(grid, plane, iterations=10, step=0.4, ids=[305])
    np.testing.assert_array_equal(out_w.point["position"][6], grid.point["position"][6])
    assert float(np.linalg.norm(out_w.point["position"][5] - grid.point["position"][5])) > 1e-3

    # Recipe cold replay produces bit-identical output.
    lib = kata.Library(tmp_path / "lib")
    g_a = lib.add("grid", grid, kind="geometry", source="test", author="test", license="MIT")
    p_a = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "grid", value=g_a)
        .apply(source.load, "plane", value=p_a)
        .apply(
            deform.surface_relax,
            "grid",
            id="relax_grid",
            target="plane",
            iterations=10,
            step=0.4,
            fixed=[305],
        )
    )
    saved = tmp_path / "saved_relax"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    orig_g, reb_g = ch["grid"], rebuilt["grid"]
    assert isinstance(orig_g, kata.Geometry)
    assert isinstance(reb_g, kata.Geometry)
    np.testing.assert_array_equal(reb_g.point["position"], orig_g.point["position"])


def test_surface_relax_curved_clamp_sharp_corners_and_duplicate_curve_points() -> None:
    # 1. max_slide_m on a curved dome keeps clamped vertices on-surface (< 1e-6 m).
    dome_target = _dome_quad_mesh(25, 25, radius=0.20, bunched=False, id_base=100)
    dome_bunched = _dome_quad_mesh(11, 11, radius=0.20, bunched=True, id_base=2000)
    _, rep_dome = deform.surface_relax(dome_bunched, dome_target, iterations=30, step=0.5, max_slide_m=0.01)
    assert rep_dome["peak_move_m"] <= 0.01 + 1e-5
    assert rep_dome["max_target_error_m"] < 1e-6

    # 2. boundary="slide" pins 90-deg patch corners bit-exact while sliding edge vertices.
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    xs = [0.0, 0.04, 0.12, 0.40]
    pts = [[x, y, 0.0] for y in xs for x in xs]
    quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    patch = kata.Geometry.polygons(pts, quads, 4)
    out_slide, _ = deform.surface_relax(patch, plane, iterations=20, step=0.4, boundary="slide")
    for corner in (0, 3, 12, 15):
        np.testing.assert_array_equal(out_slide.point["position"][corner], patch.point["position"][corner])
    assert abs(float(out_slide.point["position"][1, 0] - patch.point["position"][1, 0])) > 1e-2

    # 3. Curve slide deduplicates consecutive duplicate points cleanly.
    strip_pts = [[x, y, 0.0] for y in (0.0, 0.4) for x in (-0.2, 0.0, 1.0)]
    strip_quads = [[0, 1, 4, 3], [1, 2, 5, 4]]
    strip_pids = np.arange(400, 406, dtype=np.uint64)
    strip = kata.Geometry.polygons(strip_pts, strip_quads, 4, point_ids=strip_pids)
    out_dup, _ = deform.surface_relax(
        strip,
        plane,
        iterations=15,
        step=0.4,
        slides=[{"ids": [401], "curve": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "closed": False}],
    )
    assert float(out_dup.point["position"][1, 0]) > 0.05

    # 4. iterations=0 reports real target error instead of 0.0.
    lifted = patch.replace(point={"position": patch.point["position"] + np.array([0.0, 0.0, 0.02], dtype=np.float32)})
    _, rep_zero = deform.surface_relax(lifted, plane, iterations=0)
    assert abs(rep_zero["max_target_error_m"] - 0.02) < 1e-5
    assert abs(rep_zero["mean_target_error_m"] - 0.02) < 1e-5


def _quad_cylinder(
    radius: float,
    ys: NDArray[np.float64],
    sides: int,
    *,
    twist_rad: float = 0.0,
    id_base: int = 0,
) -> kata.Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float64)
    pts: list[list[float]] = []
    for r_idx, y in enumerate(ys):
        phase = twist_rad * (r_idx / max(len(ys) - 1, 1))
        pts.extend([radius * float(np.cos(a + phase)), float(y), radius * float(np.sin(a + phase))] for a in angles)
    quads: list[list[int]] = []
    for r in range(len(ys) - 1):
        base0 = r * sides
        base1 = (r + 1) * sides
        for s in range(sides):
            sn = (s + 1) % sides
            quads.append([base0 + s, base0 + sn, base1 + sn, base1 + s])
    pids = np.arange(id_base, id_base + len(pts), dtype=np.uint64)
    return kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), quads, 4, point_ids=pids)


def test_surface_relax_equalize_skew_clamped_anisotropy_and_isotropic() -> None:
    plane = kata.Geometry.polygons([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [[0, 1, 2, 3]], 4)

    # 1. Severely skewed quad patch (skew > 55 deg): equalize reduces skew < 15 deg on target, zero folds,
    #    and report metrics match topology.cage_topology exactly.
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    skew_pts = np.array([[x, y, 0.0] for y in xs for x in xs], dtype=np.float32)
    for r in range(1, 4):
        skew_pts[r * 5 + 1 : r * 5 + 4, 0] += 0.19 if r % 2 == 1 else -0.19
    quads_5 = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    skew_mesh = kata.Geometry.polygons(skew_pts, quads_5, 4)

    before_topo = topology.cage_topology(skew_mesh)
    eq_skew, rep_skew = deform.surface_relax(skew_mesh, plane, iterations=40, step=0.5, mode="equalize", max_aspect=3.5)
    after_topo = topology.cage_topology(eq_skew)

    assert rep_skew["quad_skew_max_deg_before"] > 55.0
    assert rep_skew["quad_skew_max_deg_after"] < 15.0
    assert rep_skew["max_target_error_m"] < 1e-4
    assert rep_skew["folds"]["inverted"] == 0
    assert rep_skew["folds"]["collapsed"] == 0
    assert rep_skew["quad_aspect_max_before"] == pytest.approx(before_topo["quad_aspect_max"], rel=1e-6, abs=1e-6)
    assert rep_skew["quad_skew_max_deg_before"] == pytest.approx(before_topo["quad_skew_max_deg"], rel=1e-6, abs=1e-6)
    assert rep_skew["quad_aspect_max_after"] == pytest.approx(after_topo["quad_aspect_max"], rel=1e-6, abs=1e-6)
    assert rep_skew["quad_skew_max_deg_after"] == pytest.approx(after_topo["quad_skew_max_deg"], rel=1e-6, abs=1e-6)

    # 2. Intentional 2:1 elongated quad grid on a curved cylinder:
    #    equalize (max_aspect=3.5) preserves ~2:1 aspect, whereas isotropic drives aspect toward 1.0.
    radius = 0.10
    sides = 16
    chord = 2.0 * radius * float(np.sin(np.pi / sides))
    dy_2_1 = chord / 2.0
    cyl_target = _quad_cylinder(radius, np.linspace(-0.30, 0.30, 49), sides=48, id_base=1000)
    cyl_2_1 = _quad_cylinder(radius, np.arange(5, dtype=np.float64) * dy_2_1 - 2.0 * dy_2_1, sides=sides, id_base=5000)

    _, rep_cyl_eq = deform.surface_relax(
        cyl_2_1, cyl_target, iterations=30, step=0.5, mode="equalize", max_aspect=3.5, boundary="free"
    )
    _, rep_cyl_iso = deform.surface_relax(
        cyl_2_1, cyl_target, iterations=40, step=0.5, mode="isotropic", boundary="free"
    )
    assert rep_cyl_eq["quad_aspect_max_before"] == pytest.approx(2.0, abs=0.05)
    assert rep_cyl_eq["quad_aspect_max_after"] == pytest.approx(2.0, abs=0.08)
    assert rep_cyl_eq["max_target_error_m"] < 5e-4
    assert rep_cyl_eq["folds"]["inverted"] == 0
    assert rep_cyl_iso["quad_aspect_max_after"] < 1.20
    assert rep_cyl_iso["max_target_error_m"] < 5e-4
    assert rep_cyl_iso["folds"]["inverted"] == 0

    # 3. Severe 8:1 sliver quad strip: equalize (max_aspect=3.5) pulls aspect cleanly down toward <= 3.5.
    sliver_pts = [[x, y, 0.0] for y in (0.0, 0.05, 0.10) for x in (0.0, 0.4, 0.8, 1.2)]
    sliver_quads = [
        [r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(2) for c in range(3)
    ]
    sliver = kata.Geometry.polygons(sliver_pts, sliver_quads, 4)
    _, rep_sliver = deform.surface_relax(
        sliver, plane, iterations=50, step=0.5, mode="equalize", max_aspect=3.5, boundary="free"
    )
    assert rep_sliver["quad_aspect_max_before"] > 7.9
    assert rep_sliver["quad_aspect_max_after"] <= 3.55
    assert rep_sliver["quad_skew_max_deg_after"] < 1.0
    assert rep_sliver["max_target_error_m"] < 1e-4
    assert rep_sliver["folds"]["inverted"] == 0


def test_surface_relax_equalize_mixed_mesh_constraints_and_curved_dome() -> None:
    plane = kata.Geometry.polygons([[-2, -2, 0], [3, -2, 0], [3, 3, 0], [-2, 3, 0]], [[0, 1, 2, 3]], 4)

    # 1. Mixed tri+quad mesh with fixed pins, plane slide, boundary="slide", and full attribute preservation.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.75, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.42, 0.25, 0.0],
            [0.5, 0.25, 0.0],
            [0.75, 0.25, 0.0],
            [0.0, 0.5, 0.0],
            [0.25, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.75, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    # Left 2x2 block of quads + right column split into triangles (mixed tri+quad mesh).
    polys = [
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [4, 5, 9, 8],
        [5, 6, 10, 9],
        [2, 3, 7],
        [2, 7, 6],
        [6, 7, 11],
        [6, 11, 10],
    ]
    sizes = [4, 4, 4, 4, 3, 3, 3, 3]
    pids = np.arange(800, 812, dtype=np.uint64)
    uv = np.zeros((sum(sizes), 2), dtype=np.float32)
    uv[:, 0] = np.linspace(0.0, 1.0, len(uv), dtype=np.float32)
    mixed = kata.Geometry.polygons(pts, [v for poly in polys for v in poly], sizes, point_ids=pids).replace(
        point={"rest": pts.copy(), "morph/shift": np.tile([0.0, 0.0, 0.02], (len(pts), 1)).astype(np.float32)},
        corner={"uv": uv},
    )
    out_mixed, rep_mixed = deform.surface_relax(
        mixed,
        plane,
        iterations=25,
        step=0.4,
        mode="equalize",
        max_aspect=3.5,
        fixed=[800],
        slides=[{"ids": [806], "plane": [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
        boundary="slide",
        update_rest=False,
    )
    assert rep_mixed["quad_skew_max_deg_after"] < rep_mixed["quad_skew_max_deg_before"]
    assert rep_mixed["folds"]["inverted"] == 0
    np.testing.assert_array_equal(out_mixed.point["position"][0], mixed.point["position"][0])
    assert abs(float(out_mixed.point["position"][6, 0]) - 0.5) < 1e-6
    np.testing.assert_array_equal(out_mixed.point["id"], mixed.point["id"])
    np.testing.assert_array_equal(out_mixed.corner["uv"], uv)
    np.testing.assert_array_equal(out_mixed.point["rest"], mixed.point["rest"])
    assert "morph/shift" in out_mixed.point

    # 2. Pure-triangle mesh reports 0.0 for all four quad quality fields.
    tri_only = _ellipsoid_stub(7, 8, bunched_lat=True)
    tri_target = _ellipsoid_stub(13, 16, bunched_lat=False)
    _, rep_tri = deform.surface_relax(tri_only, tri_target, iterations=10, step=0.4, mode="equalize")
    assert rep_tri["quad_aspect_max_before"] == 0.0
    assert rep_tri["quad_aspect_max_after"] == 0.0
    assert rep_tri["quad_skew_max_deg_before"] == 0.0
    assert rep_tri["quad_skew_max_deg_after"] == 0.0

    # 3. Curved dome target with equalize keeps vertices on-surface with zero folds and reduced skew.
    dome_target = _dome_quad_mesh(25, 25, radius=0.20, bunched=False, id_base=100)
    dome_src = _dome_quad_mesh(9, 9, radius=0.20, bunched=True, id_base=3000)
    _, rep_dome = deform.surface_relax(dome_src, dome_target, iterations=30, step=0.4, mode="equalize")
    assert rep_dome["max_target_error_m"] < 1e-3
    assert rep_dome["folds"]["inverted"] == 0
    assert rep_dome["quad_skew_max_deg_after"] < rep_dome["quad_skew_max_deg_before"]


def test_surface_relax_equalize_validation_and_recipe_replay(tmp_path: Path) -> None:
    plane = kata.Geometry.polygons([[-2, -2, 0], [3, -2, 0], [3, 3, 0], [-2, 3, 0]], [[0, 1, 2, 3]], 4)
    xs = [0.0, 0.1, 0.6, 1.0]
    pts = [[x, y, 0.0] for y in xs for x in xs]
    quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    pids = np.arange(800, 816, dtype=np.uint64)
    grid = kata.Geometry.polygons(pts, quads, 4, point_ids=pids)

    with pytest.raises(ValueError, match="mode"):
        deform.surface_relax(grid, plane, mode="tmop")
    with pytest.raises(ValueError, match="max_aspect"):
        deform.surface_relax(grid, plane, mode="equalize", max_aspect=0.5)
    with pytest.raises(ValueError, match="max_aspect"):
        deform.surface_relax(grid, plane, mode="equalize", max_aspect=float("nan"))
    with pytest.raises(ValueError, match="max_aspect"):
        deform.surface_relax(grid, plane, mode="equalize", max_aspect=float("inf"))
    with pytest.raises(TypeError, match="max_aspect"):
        deform.surface_relax(grid, plane, mode="equalize", max_aspect=True)
    with pytest.raises(TypeError, match="max_aspect"):
        deform.surface_relax(grid, plane, mode="equalize", max_aspect="3.5")

    lib = kata.Library(tmp_path / "lib")
    m_a = lib.add("grid", grid, kind="geometry", source="test", author="test", license="MIT")
    p_a = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "grid", value=m_a)
        .apply(source.load, "plane", value=p_a)
        .apply(
            deform.surface_relax,
            "grid",
            id="relax_eq",
            target="plane",
            iterations=20,
            step=0.4,
            mode="equalize",
            max_aspect=3.5,
            fixed=[800],
        )
    )
    saved = tmp_path / "saved_relax_eq"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    orig_g, reb_g = ch["grid"], rebuilt["grid"]
    assert isinstance(orig_g, kata.Geometry)
    assert isinstance(reb_g, kata.Geometry)
    np.testing.assert_array_equal(reb_g.point["position"], orig_g.point["position"])


def test_surface_relax_equalize_multiscale_triangle_invariance_and_uv_seam_parity() -> None:
    # 1. Multi-scale mesh (0.1 m coarse quads + 2x2 grid of 0.001 m fine square quads):
    #    fine 2.0 mm square patch retains > 99.9% of its size under equalize and isotropic.
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    coarse_pts = [[c * 0.1, r * 0.1, 0.0] for r in range(3) for c in range(3)]
    fine_pts = [[0.5 + c * 0.001, r * 0.001, 0.0] for r in range(3) for c in range(3)]
    coarse_quads = [
        [r * 3 + c, r * 3 + c + 1, (r + 1) * 3 + c + 1, (r + 1) * 3 + c] for r in range(2) for c in range(2)
    ]
    fine_quads = [
        [9 + r * 3 + c, 9 + r * 3 + c + 1, 9 + (r + 1) * 3 + c + 1, 9 + (r + 1) * 3 + c]
        for r in range(2)
        for c in range(2)
    ]
    multiscale = kata.Geometry.polygons(coarse_pts + fine_pts, coarse_quads + fine_quads, 4)

    for mode in ("equalize", "isotropic"):
        out_ms, rep_ms = deform.surface_relax(multiscale, plane, iterations=20, step=0.4, mode=mode, boundary="free")
        assert rep_ms["folds"]["inverted"] == 0
        fine_out = out_ms.point["position"][9:].astype(np.float64)
        span_x = float(fine_out[:, 0].max() - fine_out[:, 0].min())
        span_y = float(fine_out[:, 1].max() - fine_out[:, 1].min())
        assert span_x > 0.002 * 0.999
        assert span_y > 0.002 * 0.999

    # 2. Pure-triangle scale invariance (scale=1e-3 vs scale=10.0) under mode="equalize".
    tri_norm_outputs: list[NDArray[np.float64]] = []
    for scale in (1e-3, 10.0):
        s_plane = kata.Geometry.polygons(
            [
                [-2 * scale, -2 * scale, 0],
                [3 * scale, -2 * scale, 0],
                [3 * scale, 3 * scale, 0],
                [-2 * scale, 3 * scale, 0],
            ],
            [[0, 1, 2, 3]],
            4,
        )
        xs = [0.0, 0.12 * scale, 0.55 * scale, scale]
        ys = [0.0, 0.15 * scale, 0.60 * scale, scale]
        t_pts = [[x, y, 0.0] for y in ys for x in xs]
        t_tris = [
            tri
            for r in range(3)
            for c in range(3)
            for tri in (
                [r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1],
                [r * 4 + c, (r + 1) * 4 + c + 1, (r + 1) * 4 + c],
            )
        ]
        tri_mesh = kata.Geometry.polygons(t_pts, t_tris, 3)
        out_tri, rep_tri = deform.surface_relax(
            tri_mesh, s_plane, iterations=15, step=0.4, mode="equalize", boundary="fix"
        )
        assert rep_tri["moved"] > 0
        tri_norm_outputs.append(out_tri.point["position"].astype(np.float64) / scale)
    np.testing.assert_allclose(tri_norm_outputs[0], tri_norm_outputs[1], atol=1e-6, rtol=0.0)

    # 3. UV-seam bit-parity in mode="equalize": split seam twins stay welded identically to unsplit mesh.
    xs_u = [0.0, 0.25, 0.5, 0.75, 1.0]
    skew_pts = np.array([[x, y, 0.0] for y in xs_u for x in xs_u], dtype=np.float32)
    for r in range(1, 4):
        skew_pts[r * 5 + 1 : r * 5 + 4, 0] += 0.14 if r % 2 == 1 else -0.14
    quads_5 = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    unsplit = kata.Geometry.polygons(skew_pts, quads_5, 4)
    seam_uv = np.zeros((len(quads_5) * 4, 2), dtype=np.float32)
    for q_idx, q in enumerate(quads_5):
        col = q_idx % 4
        u_shift = 0.5 if col >= 2 else 0.0
        for k, v in enumerate(q):
            seam_uv[q_idx * 4 + k] = [skew_pts[v, 0] + u_shift, skew_pts[v, 1]]
    seamed = unsplit.replace(corner={"uv": seam_uv})

    out_unsplit, _ = deform.surface_relax(unsplit, plane, iterations=20, step=0.4, mode="equalize")
    out_seamed, _ = deform.surface_relax(seamed, plane, iterations=20, step=0.4, mode="equalize")
    np.testing.assert_array_equal(out_seamed.point["position"], out_unsplit.point["position"])
    np.testing.assert_array_equal(out_seamed.corner["uv"], seam_uv)


@pytest.mark.parametrize("mode", ["laplacian", "equalize", "isotropic"])
def test_surface_relax_mirror_projects_pairs_and_respects_stiffness(mode: str) -> None:
    xs = [-0.2, -0.045, 0.0, 0.045, 0.2]
    pos = np.array([[x, y, x * x] for y in xs for x in xs], dtype=np.float32)
    pos[[6, 8], 1] -= 0.04
    pos[[11, 13], 1] += 0.02
    pos[12, 0] = 1e-6
    quads = [[i, i + 1, i + 6, i + 5] for i in range(20) if i % 5 != 4]
    cage = kata.Geometry.polygons(pos, quads, 4)
    target = kata.Geometry.polygons([[-1, -1, -0.02], [1, -1, 0.02], [1, 1, 0.02], [-1, 1, -0.02]], [[0, 1, 2, 3]], 4)
    stiff = np.zeros(len(pos), dtype=np.float32)
    stiff[6], stiff[11] = 1, 0.5
    painted = cage.replace(point={"stiffness": stiff})
    for iterations in (1, 8):
        relaxed, report = deform.surface_relax(painted, target, iterations=iterations, mode=mode, mirror=True)
        assert report["moved"] > 0
        out = relaxed.point["position"]
        np.testing.assert_array_equal(out[[6, 8]], pos[[6, 8]])
        grid = out.reshape(5, 5, 3)
        np.testing.assert_array_equal(grid, grid[:, ::-1] * [-1, 1, 1])
        assert np.all(grid[:, 2, 0] == 0)
        if iterations == 1:
            free, _ = deform.surface_relax(
                painted, target, iterations=1, mode=mode, mirror=True, respect_stiffness=False
            )
            delta = free.point["position"][11] - pos[11]
            assert np.linalg.norm(delta) > 1e-5
            np.testing.assert_allclose(out[11] - pos[11], delta / 2, atol=1e-7)
    pos[7, 0] = 0.01
    with pytest.raises(ValueError, match=r"mirror.*point"):
        deform.surface_relax(cage.replace(point={"position": pos}), target, mirror=True)
    with pytest.raises(TypeError, match="mirror"):
        deform.surface_relax(cage, target, mirror=1)


@pytest.mark.parametrize("mode", ["laplacian", "equalize", "isotropic"])
@pytest.mark.parametrize("feature", [False, True])
def test_mirror_refuses_inexact_hard_pins_on_boundaries_and_seams(mode: str, *, feature: bool) -> None:
    pos = np.array([[x, y, 0] for y in range(5) for x in range(-2, 3)], dtype=np.float32) * 0.1
    quads = [[i, i + 1, i + 6, i + 5] for i in range(20) if i % 5 != 4]
    uv = np.tile([[0, 1], [1, 1], [1, 0], [0, 0]], (len(quads), 1))
    target = kata.Geometry.polygons(pos, quads, 4)
    cage = target.replace(corner={"uv": uv})
    if feature:
        cage = cage.replace(edge={"point": [[11, 12]], "seam": [True]})
    pin = 11 if feature else 1
    options = {"mode": mode, "boundary": "free" if feature else "fix", "preserve_seams": feature}
    moved, report = deform.surface_relax(cage, target, mirror=True, **options)
    np.testing.assert_array_equal(moved.point["position"][[pin, pin + 2]], pos[[pin, pin + 2]])
    if feature:
        assert report["feature_vertices_pinned"] == 2
    pos[pin, 2] += 0.0003
    asymmetric = cage.replace(point={"position": pos})
    with pytest.raises(ValueError, match="mirror needs exact symmetry at pinned point"):
        deform.surface_relax(asymmetric, target, mirror=True, **options)
    plain, _ = deform.surface_relax(asymmetric, target, **options)
    np.testing.assert_array_equal(plain.point["position"][pin], pos[pin])


def test_deform_field_scale_is_a_multiplier_and_falloff_is_documented() -> None:
    tri = kata.Geometry.polygons([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], [0, 1, 2])
    term = {"at": {"point": [0, 0, 0]}, "extent": 5.0, "falloff": [0.5, 1.0], "scale": [1.5, 1.0, 1.0]}
    field, _ = deform.deform_field(terms=[term])
    assert field.value["terms"][0]["scale"] == pytest.approx((1.5, 1.0, 1.0))
    moved, _ = deform.deform(tri, field)
    np.testing.assert_allclose(moved.point["position"], [[1.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-6)

    control_set = {"controls": {"widen": {"unit": "", "range": [0.0, 1.0], "terms": [term]}}}
    half, _ = deform.deform_field(controls={"widen": 0.5}, control_set=control_set)
    assert half.value["terms"][0]["scale"] == pytest.approx((1.25, 1.0, 1.0))
    zero, _ = deform.deform_field(controls={"widen": 0.0}, control_set=control_set)
    assert zero.value["terms"] == ()

    assert "falloff" in kata.spec("deform_field")["doc"]
    assert "scale" in kata.spec("deform_field")["doc"]
    assert '"falloff": [1.0, 2.0]' not in kata.spec("deform")["doc"]
    assert '"falloff": [1.0, 2.0]' not in kata.spec("deform_residual")["doc"]


def test_deform_skeleton_warns_on_unskinned_mesh() -> None:
    skel = _skeleton_two_joints()
    mesh = kata.Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], [0, 1, 2])
    after = mesh.replace(point={"position": mesh.point["position"] + [0.0, 0.5, 0.0]})
    moved, report = deform.deform_skeleton(skel, mesh, after)
    np.testing.assert_array_equal(moved.joint["translation"], skel.joint["translation"])
    assert report["moved"] == {}
    assert any("skin weights" in w for w in report["warnings"])


def test_deform_field_and_surface_relax_expose_typeddict_schemas() -> None:
    field_spec = registered("deform_field").spec
    field_schemas = field_spec["schemas"]
    assert {
        "FieldTerm",
        "FieldPoint",
        "FieldFrame",
        "FieldAlong",
        "FieldControl",
        "FieldControlSet",
        "Turn",
        "EulerTurn",
    } <= set(field_schemas)
    assert field_schemas["FieldTerm"]["at"]["required"] is True
    assert field_schemas["FieldTerm"]["extent"]["required"] is True
    assert field_schemas["FieldTerm"]["falloff"]["required"] is True
    assert field_schemas["FieldTerm"]["scale"]["required"] is False
    assert field_schemas["FieldControlSet"]["controls"]["required"] is True
    assert "from" in field_schemas["FieldAlong"]

    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match=r"landmark.*\[ref, name\]"):
        deform.deform_field(terms=[{"at": {"landmark": "nose"}, "extent": 1.0, "falloff": [0.0, 1.0]}], face=tri)
    with pytest.raises(ValueError, match=r"region.*\[ref, region\]"):
        deform.deform_field(terms=[{"at": {"region": "patch"}, "extent": 1.0, "falloff": [0.0, 1.0]}], face=tri)

    relax_schemas = registered("surface_relax").spec["schemas"]
    assert {"PlaneSlideSpec", "CurveSlideSpec", "TargetRegionSlideSpec"} <= set(relax_schemas)
    assert relax_schemas["TargetRegionSlideSpec"]["target_region"]["required"] is True
