"""Mouth seams, attachment motion, continuous clearance and per-part expression playback."""

from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import face, rig, skin
from kata.core.value import Geometry
from kata.kernels import native
from tests.algorithms.face_fixtures import face_mask


def _rolled_mouth() -> Geometry:
    rim = [(-1, 0), (0, 0.4), (1, 0), (0, -0.4)]
    points = [[r * x, r * y, z] for r, z in [(0.015, 0.06), (0.035, 0.06), (0.015, 0.04)] for x, y in rim]
    outside = [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    inside = [[(i + 1) % 4, i, 8 + i, 8 + (i + 1) % 4] for i in range(4)] + [[11, 10, 9, 8]]
    marks = {name: {"face": i, "triangle": 0, "barycentric": [1, 0, 0]} for name, i in [("mouth.R", 0), ("mouth.L", 2)]}
    return Geometry.polygons(points, outside + inside, 4).replace(
        whole={"landmarks": marks},
        face={"region/mouth_inside": [False] * 4 + [True] * 5},
        corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (9, 1))},
    )


def test_cavity_region_and_corner_detection_match_split_edge_chains() -> None:
    source = _rolled_mouth()
    explicit, _ = face.mouth_rig(source.replace(whole={"landmarks": None}), opening={"cavity_region": "mouth_inside"})
    automatic, _ = face.mouth_rig(source)
    lines = source.replace(
        edge={"point": [[0, 1], [1, 2], [2, 3], [3, 0]], **{f"region/half{i}": np.arange(4) == i for i in range(4)}}
    )
    halves, _ = face.mouth_rig(lines, opening={"upper": ["half1", "half0"], "lower": ["half2", "half3"]})
    for output in (explicit, automatic, halves):
        g = output["face"]
        np.testing.assert_array_equal(g.corner["uv"], source.corner["uv"])
        np.testing.assert_array_equal(g.face["id"], source.face["id"])
        np.testing.assert_array_equal(g.face["region/mouth_inside"], source.face["region/mouth_inside"])
        np.testing.assert_allclose(g.point["morph/mouth.aa"], explicit["face"].point["morph/mouth.aa"])
        assert g.point["morph/mouth.aa"][3, 1] < 0
    with pytest.raises(ValueError, match="cavity_region"):
        face.mouth_rig(source.replace(face={"region/mouth_inside": None}))
    with pytest.raises(TypeError, match="region name string"):
        face.mouth_rig(source, opening={"cavity_region": ["mouth_inside"]})
    with pytest.raises(TypeError, match="region name string"):
        face.mouth_rig(source, opening={"edge_region": ["mouth_rim"]})


def test_lip_landmarks_distinguish_the_cavity_from_adjacent_regions() -> None:
    source = _rolled_mouth()
    adjacent = source.replace(
        face={"region/roof": np.isin(np.arange(9), [4, 5]), "region/floor": np.isin(np.arange(9), [6, 7])}
    )
    with pytest.raises(ValueError, match="found 3 seams"):
        face.mouth_rig(adjacent)
    # An outer-lip mouth.top not touching any candidate seam must not wipe candidates to zero.
    outer_top = {"face": 0, "triangle": 1, "barycentric": [0.0, 0.0, 1.0]}  # outer vertex 4
    with pytest.raises(ValueError, match="found 3 seams"):
        face.mouth_rig(adjacent.replace(whole={"landmarks": {**source.whole["landmarks"], "mouth.top": outer_top}}))
    # Barycentric weights touching a candidate seam vertex snap onto the seam even when non-dominant.
    marked = adjacent.replace(
        whole={
            "landmarks": {
                **source.whole["landmarks"],
                "mouth.top": {"face": 1, "triangle": 1, "barycentric": [0.35, 0.65, 0.0]},  # snaps to vertex 1
                "mouth.bottom": {"face": 3, "triangle": 1, "barycentric": [0.35, 0.65, 0.0]},  # snaps to vertex 3
            }
        },
    )
    automatic, _ = face.mouth_rig(marked)
    explicit, _ = face.mouth_rig(marked, opening={"cavity_region": "mouth_inside"})
    np.testing.assert_array_equal(automatic["face"].point["morph/mouth.aa"], explicit["face"].point["morph/mouth.aa"])
    # A non-seam mouth.top leaves candidate seams intact so mouth.bottom can still disambiguate.
    roof_only = source.replace(
        face={"region/roof": np.isin(np.arange(9), [4, 5])},
        whole={
            "landmarks": {
                **source.whole["landmarks"],
                "mouth.top": outer_top,
                "mouth.bottom": {"face": 3, "triangle": 1, "barycentric": [0.35, 0.65, 0.0]},
            }
        },
    )
    resolved, _ = face.mouth_rig(roof_only)
    np.testing.assert_array_equal(resolved["face"].point["morph/mouth.aa"], explicit["face"].point["morph/mouth.aa"])


def test_mouth_rig_preserves_sealed_normals_and_restores_uvs() -> None:
    source = _rolled_mouth()
    stale_normals = np.tile([0.0, 1.0, 0.0], (len(source.corner["point"]), 1)).astype(np.float32)
    authored = source.replace(corner={"normal": stale_normals})

    sealed_out, sealed_report = face.mouth_rig(authored)
    bare_out, _ = face.mouth_rig(source)
    assert sealed_report["sealed"] is True
    np.testing.assert_array_equal(sealed_out["face"].corner["uv"], authored.corner["uv"])
    assert not np.allclose(sealed_out["face"].corner["normal"], stale_normals)
    np.testing.assert_allclose(sealed_out["face"].corner["normal"], bare_out["face"].corner["normal"])

    unsealed_out, unsealed_report = face.mouth_rig(authored, design={"seal_rest": False})
    assert unsealed_report["sealed"] is False
    np.testing.assert_array_equal(unsealed_out["face"].corner["normal"], stale_normals)
    np.testing.assert_array_equal(unsealed_out["face"].corner["uv"], authored.corner["uv"])


def test_existing_attachments_follow_generated_jaw_arcs() -> None:
    source = face_mask()
    initial, _ = face.mouth_rig(source)
    layers, _ = face.mouth_layers(initial["face"], initial["skeleton"], roles=["teeth_lower", "tongue"])
    attachments = {role: Geometry.polygons(g.point["position"], g.corner["point"], 4) for role, g in layers.items()}
    attachments["teeth_upper"] = attachments["teeth_lower"]
    driven, _ = face.mouth_rig(source, attachments=attachments)
    for role, part in attachments.items():
        np.testing.assert_array_equal(driven[role].point["id"], part.point["id"])
        joint = driven[role].point["skin_joint"][0, 0]
        assert driven["skeleton"].names[joint] == ("head" if role == "teeth_upper" else "jaw")
        if role == "teeth_upper":
            assert not any(key.startswith("morph/") for key in driven[role].point)
        else:
            delta = driven[role].point["morph/mouth.aa"]
            np.testing.assert_allclose(delta, layers[role].point["morph/mouth.aa"], atol=1e-7)
            assert delta[:, 1].min() < 0


def test_cavity_audit_checks_ramps_and_symmetric_collar_trim() -> None:
    out, _ = face.mouth_rig(face_mask())

    def cavity(**design: float) -> tuple[Geometry, dict[str, Any]]:
        layers, report = face.mouth_layers(out["face"], out["skeleton"], roles=["cavity"], design=design)
        return layers["cavity"], report["clearance"]

    plain, _ = cavity(collar_vertical_trim=0.0)
    trimmed, audit = cavity(collar_vertical_trim=0.01, collar_depth_trim=0.01)
    delta = trimmed.point["position"] - plain.point["position"]
    assert delta[:, 1].max() == pytest.approx(-delta[:, 1].min(), abs=1e-7)
    assert delta[:, 1].max() > 0
    assert delta[:, 2].min() < 0
    for weight in (0.25, 0.5, 0.75, 1.0):
        label = "mouth.aa" if weight == 1 else f"mouth.aa@{weight}"
        sample = audit["poses"][label]
        assert sample["weight"] == weight
        assert "cavity_self_crossings" in sample
    assert audit["total_crossings"] == sum(
        n for pose in audit["poses"].values() for key, n in pose.items() if key.endswith("_crossings")
    )


def test_posed_scopes_shared_morph_rows_by_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    active: list[dict[str, float]] = []

    def record(mesh: dict[str, Any], _matrices: object, morphs: dict[str, float], **_options: bool) -> dict[str, Any]:
        active.append(morphs)
        return mesh

    monkeypatch.setattr(native, "pose_skin", record)
    skeleton = rig.append_chains(chains=[[("head", [0, 0, 0])]])
    part = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={"morph/drop": [[0, -1, 0]] * 3}
    )
    part = skin.bind_rigid(part, skeleton, joint="head")
    # Repeated scoped rows accumulate additively and override unscoped defaults in either row order,
    # while repeated unscoped rows accumulate additively on parts without a scoped override.
    rows = [
        {"slot": "mouth.tongue", "morph": "drop", "weight": 0.10},
        {"morph": "drop", "weight": 0.04},
        {"slot": "part/mouth/tongue", "morph": "drop", "weight": 0.15},
        {"slot": "mouth/teeth", "morph": "drop", "weight": 0.75},
        {"morph": "drop", "weight": 0.06},
    ]
    pose = kata.Data({"morphs": rows})
    expected = {"mouth/tongue": 0.25, "mouth/teeth": 0.75, "mouth/other": 0.10}
    kata.posed(dict.fromkeys(expected, part), skeleton, pose=pose)
    assert [pytest.approx(w) for w in expected.values()] == [row["drop"] for row in active]


def test_material_module_error_hints_shading() -> None:
    with pytest.raises(kata.Refused, match=r"unknown module 'material'; material algorithms live in 'shading'"):
        kata.spec(module="material")


def test_rig_warnings_include_crossing_weight_and_original_face_ids() -> None:
    source = _rolled_mouth()
    positions = source.point["position"]
    delta = np.zeros_like(positions)
    delta[10] = [0.02, 0.01, 0.04]
    ids = 100 + 3 * source.face["id"]
    folded = source.replace(face={"id": ids}, point={"morph/mouth.fold": delta}, whole={"landmarks": None})
    _, report = face.mouth_rig(folded, opening={"cavity_region": "mouth_inside"}, design={"seal_rest": False})
    issues = [w for w in report["warnings"] if "mouth.fold at weight" in w]
    assert "weight 0.5" in issues[0]
    assert all(str(i) in issues[0] for i in ids[[5, 6]])
    assert "weight 1 " in issues[-1]
