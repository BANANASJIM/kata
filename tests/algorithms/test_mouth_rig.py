"""Mouth seams, attachment motion, continuous clearance and per-part expression playback."""

from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import expression, face, rig, skin
from kata.core import packing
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


def _slit_mouth(gap_m: float) -> Geometry:
    half = 0.5 * gap_m
    points = [
        [-0.015, 0.0, 0.06],
        [0.0, half, 0.06],
        [0.015, 0.0, 0.06],
        [0.0, -half, 0.06],
        [-0.035, 0.0, 0.06],
        [0.0, 0.014, 0.06],
        [0.035, 0.0, 0.06],
        [0.0, -0.014, 0.06],
    ]
    quads = [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    marks = {
        "mouth.R": {"face": 0, "triangle": 0, "barycentric": [1, 0, 0]},
        "mouth.L": {"face": 2, "triangle": 0, "barycentric": [1, 0, 0]},
    }
    return Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})


@pytest.mark.parametrize(("slit_m", "target_gap_m"), [(0.00018, 0.00005), (0.000025, 0.000006)])
def test_mouth_rig_seals_narrow_rest_slit_and_is_idempotent(slit_m: float, target_gap_m: float) -> None:
    source = _slit_mouth(slit_m)
    out, report = face.mouth_rig(source, design={"seal_gap_m": target_gap_m})
    assert report["sealed"] is True
    assert report["measurements"]["rest_lip_crossings"] == 0
    assert report["measurements"]["rest_seal_gap_m"] <= target_gap_m + 1e-6
    assert "attachments_clearance" not in report

    rerun, rerun_report = face.mouth_rig(out["face"], out["skeleton"], design={"seal_gap_m": target_gap_m})
    assert rerun_report["sealed"] is False
    np.testing.assert_array_equal(rerun["face"].point["position"], out["face"].point["position"])

    unsealed, unsealed_report = face.mouth_rig(source, design={"seal_rest": False, "seal_gap_m": target_gap_m})
    assert unsealed_report["sealed"] is False
    assert unsealed_report["measurements"]["rest_seal_gap_m"] == pytest.approx(slit_m, abs=1e-6)
    np.testing.assert_array_equal(unsealed["face"].point["position"], source.point["position"])


def _ring_mouth(upper_pts: list[list[float]], lower_interior: list[list[float]]) -> Geometry:
    inner = [*upper_pts, *reversed(lower_interior)]
    n = len(inner)
    outer = []
    for p in inner:
        xy = np.array([p[0], p[1]], dtype=np.float64)
        norm = float(np.linalg.norm(xy))
        direction = xy / norm if norm > 1e-6 else np.array([0.0, 1.0])
        outer.append([p[0] + float(direction[0]) * 0.015, p[1] + float(direction[1]) * 0.015, p[2]])
    quads = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    marks = {
        "mouth.R": {"face": 0, "triangle": 0, "barycentric": [1, 0, 0]},
        "mouth.L": {"face": len(upper_pts) - 1, "triangle": 0, "barycentric": [1, 0, 0]},
    }
    return Geometry.polygons(inner + outer, quads, 4).replace(whole={"landmarks": marks})


@pytest.mark.parametrize(
    ("upper_pts", "lower_interior"),
    [
        (
            [
                [-0.015, 0.0, 0.06],
                [-0.0075, -0.0012, 0.06],
                [0.0, 0.0015, 0.06],
                [0.0075, -0.0012, 0.06],
                [0.015, 0.0, 0.06],
            ],
            [[0.0, -0.0020, 0.06]],
        ),
        (
            [
                [-0.015, 0.0, 0.06],
                [-0.010, 0.0028, 0.06],
                [-0.002, 0.0034, 0.06],
                [0.008, 0.0026, 0.06],
                [0.015, 0.0, 0.06],
            ],
            [[-0.007, -0.0032, 0.06], [0.002, -0.0038, 0.06], [0.011, -0.0024, 0.06]],
        ),
    ],
)
def test_mouth_rig_seals_mismatched_and_staggered_lip_stations_idempotently(
    upper_pts: list[list[float]], lower_interior: list[list[float]]
) -> None:
    source = _ring_mouth(upper_pts, lower_interior)
    target_gap_m = 0.00005
    out, report = face.mouth_rig(source, design={"seal_gap_m": target_gap_m})
    assert report["sealed"] is True
    assert report["measurements"]["rest_lip_crossings"] == 0
    assert report["measurements"]["rest_seal_gap_m"] <= target_gap_m + 2e-6

    rerun, rerun_report = face.mouth_rig(out["face"], out["skeleton"], design={"seal_gap_m": target_gap_m})
    assert rerun_report["sealed"] is False
    np.testing.assert_array_equal(rerun["face"].point["position"], out["face"].point["position"])


def test_mouth_rig_strips_stale_demo_morphs_on_attachments() -> None:
    source = face_mask()
    initial, _ = face.mouth_rig(source)
    layers, _ = face.mouth_layers(initial["face"], initial["skeleton"], roles=["teeth_upper", "teeth_lower", "tongue"])
    attachments: dict[str, Geometry] = {}
    for role, g in layers.items():
        n = len(g.point["position"])
        stale = np.full((n, 3), 0.004, dtype=np.float32)
        custom = np.full((n, 3), -0.001, dtype=np.float32)
        base = Geometry.polygons(g.point["position"], g.corner["point"], 4)
        attachments[role] = base.replace(
            point={
                "morph/mouth.aa": stale,
                "morph/mouth.open_smile": stale,
                "morph/mouth.smile": stale,
                "morph/mouth.surprised": stale,
                "morph/mouth.fang": custom,
            }
        )

    driven, report = face.mouth_rig(source, attachments=attachments)
    assert report["attachments_clearance"]["total_crossings"] == 0
    assert report["attachments_clearance"]["rest_crossings"] == 0
    assert not any("attachment clearance" in w for w in report.get("warnings", ()))

    upper = driven["teeth_upper"]
    for stale_key in ("morph/mouth.aa", "morph/mouth.open_smile", "morph/mouth.smile", "morph/mouth.surprised"):
        assert stale_key not in upper.point
    np.testing.assert_allclose(upper.point["morph/mouth.fang"], -0.001)

    for role in ("teeth_lower", "tongue"):
        part = driven[role]
        for stripped in ("morph/mouth.open_smile", "morph/mouth.smile"):
            assert stripped not in part.point
        np.testing.assert_allclose(part.point["morph/mouth.aa"], layers[role].point["morph/mouth.aa"], atol=1e-7)
        np.testing.assert_allclose(
            part.point["morph/mouth.surprised"], layers[role].point["morph/mouth.surprised"], atol=1e-7
        )
        np.testing.assert_allclose(part.point["morph/mouth.fang"], -0.001)

    # Unrelated custom mouth.* morphs on attachments survive even when face also carries them,
    # while explicitly omitted bundled visemes are still stripped.
    face_fang = np.zeros_like(source.point["position"])
    face_fang[0, 2] = 0.0005
    source_with_fang = source.replace(point={"morph/mouth.fang": face_fang})
    attachments_with_ou = {
        role: part.replace(point={"morph/mouth.ou": np.full_like(part.point["position"], 0.002)})
        for role, part in attachments.items()
    }
    driven_fang, _ = face.mouth_rig(source_with_fang, lips={"mouth.ou": None}, attachments=attachments_with_ou)
    assert "mouth.fang" in driven_fang["expressions"].value
    for role in ("teeth_upper", "teeth_lower", "tongue"):
        part = driven_fang[role]
        assert "morph/mouth.ou" not in part.point
        assert "morph/mouth.open_smile" not in part.point
        np.testing.assert_allclose(part.point["morph/mouth.fang"], -0.001)
    assert "morph/mouth.aa" not in driven_fang["teeth_upper"].point


def test_mouth_rig_audits_attachment_crossings_across_rest_and_visemes() -> None:
    source = face_mask()
    initial, _ = face.mouth_rig(source)
    layers, _ = face.mouth_layers(initial["face"], initial["skeleton"], roles=["teeth_upper", "teeth_lower", "tongue"])
    clean = {role: Geometry.polygons(g.point["position"], g.corner["point"], 4) for role, g in layers.items()}

    # Overlapping lower teeth and tongue pushed forward into face should surface in report + warnings.
    colliding = {
        "teeth_upper": clean["teeth_upper"],
        "teeth_lower": clean["teeth_lower"].replace(
            point={"position": clean["teeth_lower"].point["position"] + [0.0, 0.003, 0.001]}
        ),
        "tongue": clean["tongue"].replace(point={"position": clean["tongue"].point["position"] + [0.0, 0.0, 0.012]}),
    }
    _, report = face.mouth_rig(source, attachments=colliding)
    clearance = report["attachments_clearance"]
    assert clearance["rest_crossings"] > 0
    assert clearance["total_crossings"] >= clearance["rest_crossings"]
    assert "rest" in clearance["poses_checked"]
    assert "mouth.aa" in clearance["poses"]
    assert "mouth.aa@0.5" in clearance["poses"]
    assert clearance["poses"]["rest"]["pairs"]["teeth_lower:teeth_upper"] > 0
    assert clearance["poses"]["rest"]["pairs"]["face:tongue"] > 0
    warnings = report.get("warnings", [])
    assert any("teeth_lower vs teeth_upper" in w for w in warnings)
    assert any("face vs tongue" in w for w in warnings)

    # Pose-only crossing: tongue clears face and teeth at rest, then crosses face during a mouth viseme.
    tongue_base = clean["tongue"]
    for dz in np.linspace(0.0100, 0.0112, 25):
        shifted = tongue_base.replace(point={"position": tongue_base.point["position"] + [0.0, 0.0, float(dz)]})
        _, probe = face.mouth_rig(source, attachments={"teeth_upper": clean["teeth_upper"], "tongue": shifted})
        probe_clr = probe["attachments_clearance"]
        if probe_clr["rest_crossings"] == 0 and probe_clr["total_crossings"] > 0:
            assert any("attachment clearance:" in w for w in probe.get("warnings", ()))
            assert any(label != "rest" and entry["total_crossings"] > 0 for label, entry in probe_clr["poses"].items())
            break
    else:
        pytest.fail("expected a forward tongue offset that clears rest but crosses during a mouth viseme")


def _lip_chain_xy(g: Geometry, edge: str, state: str) -> np.ndarray[Any, Any]:
    names = sorted(name for name in g.whole["landmarks"] if name.startswith(f"mouth.{edge}."))
    rows = packing.anchor_rows(g, [g.whole["landmarks"][name] for name in names])
    verts = [int(packing.triangles(g)[row["face"], np.argmax(row["barycentric"])]) for row in rows]
    pts = np.asarray(g.point["position"] + g.point[f"morph/{state}"], dtype=np.float64)[verts]
    return pts[np.argsort(pts[:, 0])]


def test_vowel_visemes_are_rounded_bowls_with_distinct_spread_widths() -> None:
    out, report = face.mouth_rig(face_mask())
    rigged = out["face"]
    assert isinstance(rigged, Geometry)
    visemes = report["measurements"]["visemes"]

    for name in ("mouth.ou", "mouth.oh", "mouth.surprised", "mouth.open", "mouth.aa", "mouth.ih", "mouth.ee"):
        vm = visemes[name]
        assert vm["lip_crossings"] == 0, name
        assert vm["self_intersections"] == 0, name
        assert vm["reversed_triangles"] == 0, name

    min_ratios = {
        "mouth.ou": 0.78,
        "mouth.oh": 0.78,
        "mouth.surprised": 0.75,
        "mouth.open": 0.65,
        "mouth.aa": 0.65,
    }
    for name, min_ratio in min_ratios.items():
        up = _lip_chain_xy(rigged, "upper", name)
        lo = _lip_chain_xy(rigged, "lower", name)
        x_lo, x_hi = float(up[0, 0]), float(up[-1, 0])
        x_mid = 0.5 * (x_lo + x_hi)
        x_q1 = x_lo + 0.25 * (x_hi - x_lo)
        x_q3 = x_lo + 0.75 * (x_hi - x_lo)
        h_center = float(np.interp(x_mid, up[:, 0], up[:, 1]) - np.interp(x_mid, lo[:, 0], lo[:, 1]))
        h_q1 = float(np.interp(x_q1, up[:, 0], up[:, 1]) - np.interp(x_q1, lo[:, 0], lo[:, 1]))
        h_q3 = float(np.interp(x_q3, up[:, 0], up[:, 1]) - np.interp(x_q3, lo[:, 0], lo[:, 1]))
        bowl_ratio = 0.5 * (h_q1 + h_q3) / h_center
        assert bowl_ratio >= min_ratio, (name, bowl_ratio, min_ratio, h_center, h_q1, h_q3)

    widths = {
        name: visemes[name]["opening_width_m"]
        for name in ("mouth.ih", "mouth.ee", "mouth.ou", "mouth.oh", "mouth.surprised")
    }
    for wide in ("mouth.ih", "mouth.ee"):
        for narrow in ("mouth.ou", "mouth.oh", "mouth.surprised"):
            assert widths[wide] > widths[narrow], (wide, narrow, widths)


def test_inherited_mouth_aa_is_reported_in_kept_without_warning() -> None:
    source = face_mask()
    bare_out, bare_report = face.mouth_rig(source)
    assert bare_report["kept"] == []

    # Attach an inherited pre-authored mouth.aa morph (as head/start carries) on a fresh face.
    inherited_aa = bare_out["face"].point["morph/mouth.aa"].copy()
    with_inherited = source.replace(point={"morph/mouth.aa": inherited_aa})
    out, report = face.mouth_rig(with_inherited)
    assert report["kept"] == ["mouth.aa"]
    assert report["warnings"] == []
    np.testing.assert_array_equal(out["face"].point["morph/mouth.aa"], inherited_aa)

    # Explicitly redrawing mouth.aa in lips replaces the inherited morph and clears `kept`.
    line = [[-0.015, -0.029], [0.0, -0.027], [0.015, -0.029]]
    lower = [[-0.015, -0.029], [0.0, -0.036], [0.015, -0.029]]
    redrawn, redrawn_report = face.mouth_rig(with_inherited, lips={"mouth.aa": {"upper": line, "lower": lower}})
    assert redrawn_report["kept"] == []
    assert redrawn_report["warnings"] == []
    assert not np.allclose(redrawn["face"].point["morph/mouth.aa"], inherited_aa, atol=5e-4)


def test_mouth_rig_keep_existing_false_regenerates_inherited_visemes() -> None:
    source = face_mask()
    bare_out, _ = face.mouth_rig(source)
    n_pts = len(source.point["position"])
    stale_aa = np.zeros((n_pts, 3), dtype=np.float32)
    stale_aa[:, 1] = -0.0005
    stale_open_smile = np.zeros((n_pts, 3), dtype=np.float32)
    stale_open_smile[:, 2] = 0.0004
    custom_fang = np.zeros((n_pts, 3), dtype=np.float32)
    custom_fang[0, 2] = 0.0003
    with_inherited = source.replace(
        point={
            "morph/mouth.aa": stale_aa,
            "morph/mouth.open_smile": stale_open_smile,
            "morph/mouth.fang": custom_fang,
        }
    )

    # Default keep_existing=True retains inherited mouth.aa and mouth.open_smile and lists both in `kept`.
    kept_out, kept_report = face.mouth_rig(with_inherited)
    assert kept_report["kept"] == ["mouth.aa", "mouth.open_smile"]
    np.testing.assert_array_equal(kept_out["face"].point["morph/mouth.aa"], stale_aa)
    assert "morph/mouth.open_smile" in kept_out["face"].point

    # keep_existing=False regenerates rounded procedural mouth.aa and derived mouth.open_smile cleanly.
    fresh_out, fresh_report = face.mouth_rig(with_inherited, keep_existing=False)
    fresh_face = fresh_out["face"]
    assert isinstance(fresh_face, Geometry)
    assert fresh_report["kept"] == []
    assert fresh_report["warnings"] == []
    np.testing.assert_allclose(fresh_face.point["morph/mouth.aa"], bare_out["face"].point["morph/mouth.aa"], atol=1e-6)
    assert "morph/mouth.open_smile" not in fresh_face.point
    open_smile_expr = fresh_out["expressions"].value["mouth.open_smile"]["morphs"]
    assert {entry["morph"]: entry["weight"] for entry in open_smile_expr} == {"mouth.open": 0.5, "mouth.smile": 0.5}
    np.testing.assert_array_equal(fresh_face.point["morph/mouth.fang"], custom_fang)

    aa_metrics = fresh_report["measurements"]["visemes"]["mouth.aa"]
    assert aa_metrics["lip_crossings"] == 0
    assert aa_metrics["self_intersections"] == 0
    assert aa_metrics["reversed_triangles"] == 0

    up = _lip_chain_xy(fresh_face, "upper", "mouth.aa")
    lo = _lip_chain_xy(fresh_face, "lower", "mouth.aa")
    x_lo, x_hi = float(up[0, 0]), float(up[-1, 0])
    x_mid, x_q1, x_q3 = 0.5 * (x_lo + x_hi), x_lo + 0.25 * (x_hi - x_lo), x_lo + 0.75 * (x_hi - x_lo)
    h_mid = float(np.interp(x_mid, up[:, 0], up[:, 1]) - np.interp(x_mid, lo[:, 0], lo[:, 1]))
    h_q1 = float(np.interp(x_q1, up[:, 0], up[:, 1]) - np.interp(x_q1, lo[:, 0], lo[:, 1]))
    h_q3 = float(np.interp(x_q3, up[:, 0], up[:, 1]) - np.interp(x_q3, lo[:, 0], lo[:, 1]))
    assert 0.5 * (h_q1 + h_q3) / h_mid >= 0.65

    # Re-running with keep_existing=False drops hand-sculpted deltas on previously rigged visemes.
    edited_aa = fresh_face.point["morph/mouth.aa"] + np.array([0.0, -0.002, 0.0], dtype=np.float32)
    edited = fresh_face.replace(point={"morph/mouth.aa": edited_aa})
    rebuilt, rebuilt_report = face.mouth_rig(edited, fresh_out["skeleton"], keep_existing=False)
    assert rebuilt_report["kept"] == []
    assert rebuilt_report["warnings"] == []
    np.testing.assert_allclose(rebuilt["face"].point["morph/mouth.aa"], fresh_face.point["morph/mouth.aa"], atol=1e-6)

    with pytest.raises(TypeError, match="keep_existing"):
        face.mouth_rig(source, keep_existing="no")


def test_mouth_rig_kept_reports_retained_derived_expressions_and_lips_overrides() -> None:
    source = face_mask()
    n_pts = len(source.point["position"])
    stale_aa = np.zeros((n_pts, 3), dtype=np.float32)
    stale_aa[:, 1] = -0.0005
    stale_open_smile = np.zeros((n_pts, 3), dtype=np.float32)
    stale_open_smile[:, 2] = 0.0004
    stale_surprised = np.zeros((n_pts, 3), dtype=np.float32)
    stale_surprised[:, 1] = -0.0003
    with_derived = source.replace(
        point={
            "morph/mouth.aa": stale_aa,
            "morph/mouth.open_smile": stale_open_smile,
            "morph/mouth.surprised": stale_surprised,
        }
    )

    kept_out, kept_report = face.mouth_rig(with_derived, keep_existing=True)
    assert kept_report["kept"] == ["mouth.aa", "mouth.open_smile", "mouth.surprised"]
    np.testing.assert_array_equal(kept_out["face"].point["morph/mouth.open_smile"], stale_open_smile)
    np.testing.assert_array_equal(kept_out["face"].point["morph/mouth.surprised"], stale_surprised)

    # Re-running with keep_existing=True keeps report["kept"] sorted and deduplicated.
    _, rerun_report = face.mouth_rig(kept_out["face"], kept_out["skeleton"], keep_existing=True)
    assert rerun_report["kept"] == ["mouth.aa", "mouth.open_smile", "mouth.surprised"]

    # Explicit lips override or omission excludes the overridden derived morph from report["kept"].
    line_up = [[-0.015, -0.029], [0.0, -0.027], [0.015, -0.029]]
    line_lo = [[-0.015, -0.029], [0.0, -0.036], [0.015, -0.029]]
    _, override_report = face.mouth_rig(
        with_derived,
        lips={"mouth.open_smile": {"upper": line_up, "lower": line_lo}, "mouth.surprised": None},
        keep_existing=True,
    )
    assert override_report["kept"] == ["mouth.aa"]

    # keep_existing=False clears report["kept"], restores derived mouth.open_smile, and regenerates mouth.surprised.
    fresh_out, fresh_report = face.mouth_rig(with_derived, keep_existing=False)
    assert fresh_report["kept"] == []
    assert "morph/mouth.open_smile" not in fresh_out["face"].point
    open_smile_expr = fresh_out["expressions"].value["mouth.open_smile"]["morphs"]
    assert {entry["morph"]: entry["weight"] for entry in open_smile_expr} == {"mouth.open": 0.5, "mouth.smile": 0.5}
    assert "morph/mouth.surprised" in fresh_out["face"].point
    assert not np.allclose(fresh_out["face"].point["morph/mouth.surprised"], stale_surprised, atol=1e-4)
    surprised_expr = fresh_out["expressions"].value["mouth.surprised"]["morphs"]
    assert {entry["morph"]: entry["weight"] for entry in surprised_expr} == {"mouth.surprised": 1.0}


def _eval_compound_positions(part: Geometry, table: kata.Data, name: str) -> np.ndarray[Any, Any]:
    pos = np.asarray(part.point["position"], dtype=np.float64).copy()
    for bind in table.value[name]["morphs"]:
        key = packing.MORPH + bind["morph"]
        if key in part.point:
            pos += np.asarray(part.point[key], dtype=np.float64) * float(bind["weight"])
    return pos


def test_mouth_surprised_is_decoupled_from_mouth_oh_in_rig_and_expression_mix() -> None:
    eyes, _ = face.eye_rig(face_mask())
    brows, _ = face.brow_rig(eyes["face"], brows={"rest": [[0.015, 0.025], [0.032, 0.028], [0.050, 0.024]]})
    base_face, skel = brows["face"], eyes["skeleton"]
    assert isinstance(base_face, Geometry)

    base_mouth, _ = face.mouth_rig(base_face, skel)
    base_rigged = base_mouth["face"]
    assert isinstance(base_rigged, Geometry)
    assert not np.allclose(base_rigged.point["morph/mouth.surprised"], base_rigged.point["morph/mouth.oh"], atol=1e-4)

    base_mix, _ = expression.expression_mix(
        [eyes["expressions"], brows["expressions"], base_mouth["expressions"]], compounds=True
    )
    surprised_morphs = {b["morph"]: b["weight"] for b in base_mix.value["surprised"]["morphs"]}
    assert surprised_morphs["mouth.surprised"] == pytest.approx(1.0)
    assert "mouth.oh" not in surprised_morphs
    base_surprised_pos = _eval_compound_positions(base_rigged, base_mix, "surprised")

    # Editing mouth.oh leaves mouth.surprised and compound surprised bit-identical.
    oh_up = [[-0.010, -0.030], [0.0, -0.026], [0.010, -0.030]]
    oh_lo = [[-0.010, -0.030], [0.0, -0.041], [0.010, -0.030]]
    oh_mouth, _ = face.mouth_rig(base_face, skel, lips={"mouth.oh": {"upper": oh_up, "lower": oh_lo}})
    oh_rigged = oh_mouth["face"]
    assert isinstance(oh_rigged, Geometry)
    assert not np.allclose(oh_rigged.point["morph/mouth.oh"], base_rigged.point["morph/mouth.oh"], atol=5e-4)
    np.testing.assert_array_equal(oh_rigged.point["morph/mouth.surprised"], base_rigged.point["morph/mouth.surprised"])
    oh_mix, _ = expression.expression_mix(
        [eyes["expressions"], brows["expressions"], oh_mouth["expressions"]], compounds=True
    )
    assert oh_mix.value["surprised"] == base_mix.value["surprised"]
    np.testing.assert_array_equal(_eval_compound_positions(oh_rigged, oh_mix, "surprised"), base_surprised_pos)

    # Editing mouth.surprised leaves mouth.oh bit-identical and updates compound surprised.
    surp_up = [[-0.011, -0.030], [0.0, -0.027], [0.011, -0.030]]
    surp_lo = [[-0.011, -0.030], [0.0, -0.039], [0.011, -0.030]]
    surp_mouth, _ = face.mouth_rig(base_face, skel, lips={"mouth.surprised": {"upper": surp_up, "lower": surp_lo}})
    surp_rigged = surp_mouth["face"]
    assert isinstance(surp_rigged, Geometry)
    np.testing.assert_array_equal(surp_rigged.point["morph/mouth.oh"], base_rigged.point["morph/mouth.oh"])
    assert not np.allclose(
        surp_rigged.point["morph/mouth.surprised"], base_rigged.point["morph/mouth.surprised"], atol=5e-4
    )
    surp_mix, _ = expression.expression_mix(
        [eyes["expressions"], brows["expressions"], surp_mouth["expressions"]], compounds=True
    )
    assert not np.allclose(_eval_compound_positions(surp_rigged, surp_mix, "surprised"), base_surprised_pos, atol=5e-4)


def test_tongue_recess_stays_below_and_behind_lower_teeth_across_open_vowels() -> None:
    out, rep = face.mouth_rig(face_mask())
    mouth_width = float(rep["measurements"]["mouth_width_m"])
    parts, lrep = face.mouth_layers(out["face"], out["skeleton"])
    clr = lrep["clearance"]
    assert clr["total_crossings"] == 0, clr
    assert clr["setback_applied_m"] < 0.005, clr

    tl_rest = np.asarray(parts["teeth_lower"].point["position"], dtype=np.float64)
    tg_rest = np.asarray(parts["tongue"].point["position"], dtype=np.float64)
    assert float(tg_rest[:, 1].max()) < float(tl_rest[:, 1].max())

    tl_front = np.flatnonzero(tl_rest[:, 2] >= np.percentile(tl_rest[:, 2], 75))
    incisal_v = int(tl_front[int(np.argmax(tl_rest[tl_front, 1]))])
    tg_tip_v = int(np.argmax(tg_rest[:, 2]))
    tg_anterior = tg_rest[:, 2] >= 0.5 * (float(tg_rest[:, 2].min()) + float(tg_rest[:, 2].max()))
    rest_gap_m = float(np.linalg.norm(tl_rest[incisal_v] - tg_rest[tg_tip_v]))

    def posed_pts(role: str, pose_name: str) -> np.ndarray[Any, Any]:
        g = parts[role]
        pts = np.asarray(g.point["position"], dtype=np.float64)
        if pose_name != "rest" and f"morph/{pose_name}" in g.point:
            pts = pts + np.asarray(g.point[f"morph/{pose_name}"], dtype=np.float64)
        return pts

    for pose_name in ("rest", "mouth.aa", "mouth.oh", "mouth.ou", "mouth.surprised"):
        p_clr = clr["poses"][pose_name]
        assert p_clr["cavity_tongue_crossings"] == 0, pose_name
        assert p_clr["cavity_teeth_crossings"] == 0, pose_name
        assert p_clr["tongue_teeth_crossings"] == 0, pose_name
        assert p_clr["tongue_skin_crossings"] == 0, pose_name

        tl = posed_pts("teeth_lower", pose_name)
        tg = posed_pts("tongue", pose_name)
        assert float(tl[:, 2].max() - tg[:, 2].max()) > 0.12 * mouth_width, pose_name
        assert float(tg[tg_tip_v, 1]) < float(tl[incisal_v, 1]), pose_name
        assert float(tg[tg_anterior, 1].max()) < float(tl[:, 1].max()), pose_name
        # Tongue tracks jaw at the same gain as lower teeth without lagging upward into the opening.
        assert float(np.linalg.norm(tl[incisal_v] - tg[tg_tip_v])) == pytest.approx(rest_gap_m, abs=1e-5), pose_name
