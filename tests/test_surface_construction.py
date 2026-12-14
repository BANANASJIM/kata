from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_polygons import cage
from tests.test_review_chain import PLAN
from tests.test_structure_curve import PATH, ridge
from tests.test_subd import grid

AXIS = [0, 0.25, 0.5, 0.75, 1]
GRID: dict[str, Any] = {"columns": AXIS, "rows": AXIS, "space": "limit"}


def line(a: list[float], b: list[float]) -> dict[str, Any]:
    return {"order": ["a", "b"], "controls": {"a": a, "b": b}, "linear": True}


def section(y: float, z: float = 0) -> dict[str, Any]:
    return line([0, y, z], [0.02, y, z])


def point(ch: kata.Character, uv: list[float], level: int | None = None, *, lining: bool = False) -> list[float]:
    addr = kata.address(ch, "sheet", {"uv": uv, "lining": lining}, level=level)["anchor"]
    part = ch.part("sheet")
    if level is not None:
        part = kata.subd_evaluate(part, level)[0]
    return list(np.array(addr["barycentric"]) @ part.positions[part.indices[addr["face"]]])


def test_coons_orientation_corner_validation_and_half_step_error() -> None:
    curves = {
        "base": section(0),
        "tip": section(0.02),
        "x": line([0, 0.02, 0], [0, 0, 0]),
        "y": line([0.02, 0, 0], [0.02, 0.02, 0]),
    }
    patch = GRID | {"curves": curves, "bottom": "base", "top": "tip", "left": "x", "right": "y"}
    with pytest.raises(kata.KataError, match="misses section"):
        kata.surface_coons(kata.Character(), "sheet", patch)
    patch["alignment"] = {"x": {"reverse": True}}
    out = kata.surface_coons(kata.Character(), "sheet", patch)
    report = out.receipt["patch"]
    assert report["intersection_max_mm"] == 0
    assert report["limit"]["stations_mm"]["max"] < 0.0001
    assert report["limit"]["all_mm"]["samples"] == 81
    assert report["limit"]["boundary_mm"]["left"]["max"] > 0.1
    assert report["limit"]["section_curvature"]["u"]["per_mm"]["max"] > 0
    assert kata.surface_inspect(out, "sheet")["limit"] == report["limit"]
    assert point(out, [0.5, 0.75], 2) == pytest.approx([0.01, 0.015, 0], abs=1e-7)


def test_loft_single_guide_landmarks_and_hand_edit_through_resampling(tmp_path: Path) -> None:
    guide = {"order": ["a", "m", "b"], "controls": {"a": [0.01, 0, 0], "m": [0.01, 0.006, 0.002], "b": [0.01, 0.02, 0]}}
    patch = GRID | {
        "curves": {"low": section(0), "high": section(0.02), "spine": guide},
        "sections": {"low": 0, "high": 1},
        "guides": {"spine": 0.5},
        "alignment": {"spine": {"marks": {"bow": [0.25, 0.5]}}},
    }
    out = kata.surface_loft(kata.Character(), "sheet", patch)
    assert point(out, [0.5, 0.25], 1) == pytest.approx([0.01, 0.006, 0.002], abs=1e-7)
    part = out.part("sheet")
    xyz = part.positions.copy()
    xyz[7, 2] += 0.001
    hand = out.with_part("sheet", part.replace(positions=xyz))
    assert kata.surface_inspect(hand, "sheet")["limit"]["stations_mm"]["max"] > 0.4
    file = tmp_path / "sheet.glb"
    hand.save(file)
    revised = kata.revise(
        kata.load(file)[0], "sheet", "surface_loft#0", {"patch": {"columns": np.linspace(0, 1, 9).tolist()}}
    )
    assert revised.receipt["orphans"] == 0
    assert revised.part("sheet").point_ids[13] == part.point_ids[7]
    assert kata.surface_inspect(revised, "sheet")["limit"]["stations_mm"]["max"] > 0.4


def test_live_curve_dependency_probe_and_preview() -> None:
    patch = GRID | {
        "curves": {"mid": {"path": PATH, "step": "ridge"}, "edge": line([0.012, 0, 0], [0.012, 0.008, 0])},
        "sections": {"mid": 0, "edge": 1},
    }
    sheet = kata.surface_loft(ridge(), "sheet", patch)
    plan = PLAN | {"parts": ["sheet"], "subdivision": {"candidate": {"sheet": 1}}}
    png, review = kata.review(sheet, sheet, plan=plan, panels=["zebra", "curvature", "error"])
    assert png.startswith(b"\x89PNG")
    frame = kata.review_frame(sheet, 0, plan=review["plan"])
    addr = kata.address(sheet, "sheet", {"uv": [0.5, 0]}, level=1)
    sample = kata.explain(frame, sample=addr)["sample"]
    assert sample["station"] == {"uv": [0.5, 0], "lining": False}
    assert sample["steps"][0]["strongest_station_uv"] == [0.5, 0]
    probe = next(p for p in sample["parameters"] if p["pointer"] == "/curve/controls/tip/2")
    assert (probe["path"], probe["step"], probe["via"]) == (PATH, "ridge", "surface_loft#0")
    assert probe["d_bind_m"][2] == pytest.approx(1, abs=0.001)
    change = probe["probes"][1]
    out = kata.revise(sheet, PATH, "ridge", {"curve": {"controls": {"tip": [0.004, 0.004, change["value"]]}}})
    assert "sheet:surface_loft#0" in out.receipt["replay"]["rebuilt"]
    after = kata.explain(kata.preview(frame, out)[0], sample=addr)["sample"]
    np.testing.assert_allclose(
        np.subtract(after["bind_point"], sample["bind_point"]), change["bind_delta_m"], atol=1e-7
    )


def test_transition_measures_the_edited_strip() -> None:
    curves = {"before": section(-0.01), "start": section(0), "end": section(0.02), "after": section(0.03)}
    out = kata.surface_blend(
        kata.Character(), "sheet", GRID | {"curves": curves, "scales": [1, 1]} | {k: k for k in curves}
    )
    report = out.receipt["patch"]["join"]
    for side in ("start", "end"):
        assert report[side]["normal_angle_deg"]["max"] == 0
        assert report[side]["undefined"] == 0
    part = out.part("sheet")
    xyz = part.positions.copy()
    xyz[7, 2] += 0.002
    hand = out.with_part("sheet", part.replace(positions=xyz))
    drift = kata.surface_inspect(hand, "sheet")["join"]["start"]
    assert drift["gap_mm"] == report["start"]["gap_mm"]
    assert drift["normal_angle_deg"]["max"] > 5


def test_sweep_twist_and_periodic_transport() -> None:
    rail = line([0, 0, 0], [0, 0, 0.04])
    profile = line([-0.001, 0, 0], [0.001, 0, 0])
    patch = GRID | {
        "space": "cage",
        "rail": "path",
        "profile": "cross",
        "curves": {"path": rail, "cross": profile},
        "across": [1, 0, 0],
        "law": [[0, 1, 1, 0], [1, 2, 1, 90]],
    }
    out = kata.surface_sweep(kata.Character(), "sheet", patch)
    assert point(out, [1, 1]) == pytest.approx([0, 0.002, 0.04], abs=1e-8)
    with pytest.raises(kata.KataError, match="normal plane"):
        kata.surface_sweep(kata.Character(), "sheet", patch | {"across": [0, 0, 1]})
    ring = [[0.03, 0, 0], [0, 0.03, 0.01], [-0.03, 0, 0], [0, -0.02, 0]]
    loop = kata.curve_fit(ring, list("abcd"), closed=True)["curve"]
    patch.update(rows=[i / 16 for i in range(16)], alignment={"path": {"phase": 0.125, "reverse": True}})
    patch["curves"]["path"] = loop
    with pytest.raises(kata.KataError, match="closed sweep"):
        kata.surface_sweep(kata.Character(), "sheet", patch)
    patch["law"] = [[0, 1, 1, 0], [1, 1, 1, 360]]
    out = kata.surface_sweep(kata.Character(), "sheet", patch)
    report = out.receipt["patch"]
    assert report["transport"]["length_m"] > 0.15
    assert report["periodic"] == [False, True]
    assert report["cage_crossings"]["count"] == 0
    assert len(out.part("sheet").face_ids) == 64
    assert point(out, [0.25, 0], 2) == pytest.approx(point(out, [0.25, 1], 2))


def test_shell_carries_attributes_and_replays_named_thickness(tmp_path: Path) -> None:
    part = grid()
    scale = np.linspace(1, 2, len(part.positions), dtype=np.float32)[:, None]
    part = part.replace(uvs=part.positions[:, :2], attributes={"scale": scale})
    ch = kata.Character().with_part("sheet", part)
    moved = kata.surface_offset(ch, "sheet", -0.001, scale="scale")
    np.testing.assert_allclose(moved.part("sheet").positions[:, 2], -0.001 * scale[:, 0], atol=1e-8)
    solid = kata.surface_shell(ch, "sheet", 0.001, scale="scale")
    spec = solid.receipt["step"]
    notes = solid.receipt["replay"]["notes"]["sheet:" + spec]
    assert notes["crossings"]["count"] == 0
    assert notes["flipped"] == notes["collapsed"] == []
    assert notes["front_to_offset"]["min_mm"] == pytest.approx(1)
    shell = solid.part("sheet")
    assert len(shell.regions["rim"]) == 32
    assert len(np.unique(shell.point_ids)) == 50
    np.testing.assert_array_equal(shell.attributes["scale"], np.tile(scale, (2, 1)))
    assert shell.uvs is not None
    np.testing.assert_array_equal(shell.uvs[:25], shell.uvs[25:])
    file = tmp_path / "shell.glb"
    solid.save(file)
    thick = kata.revise(kata.load(file)[0], "sheet", spec, {"thickness_m": 0.002})
    assert thick.part("sheet").positions[-1, 2] == pytest.approx(-0.004)
    with pytest.raises(kata.KataError, match="positive"):
        kata.surface_shell(ch, "sheet", 0)


def test_shell_material_address_at_multiple_levels() -> None:
    patch = GRID | {"curves": {"a": section(0), "b": section(0.02)}, "sections": {"a": 0, "b": 1}, "space": "cage"}
    raw = kata.surface_loft(kata.Character(), "sheet", patch)
    out = kata.surface_shell(raw, "sheet", 0.001)
    for level in [None, 1, 2, 3]:
        for uv in [[0.32, 0.67], [0.42, 0.48], [0.72, 0.37], [0.68, 0.57]]:
            target = [x * 0.02 for x in uv]
            assert point(out, uv, level) == pytest.approx([*target, 0], abs=1e-7)
            assert point(out, uv, level, lining=True) == pytest.approx([*target, -0.001], abs=1e-7)
    with pytest.raises(kata.KataError, match="material cell"):
        kata.address(raw, "sheet", {"uv": [0.5, 0.5], "lining": True})
    with pytest.raises(kata.KataError, match="topology"):
        kata.surface_inspect(out, "sheet")


def test_shell_edges_use_geometric_identity_across_a_uv_split() -> None:

    ch = kata.Character().with_part("sheet", cage())
    solid = kata.surface_shell(ch, "sheet", 0.01)
    p = solid.part("sheet")
    audit = solid.receipt["replay"]["notes"]["sheet:" + solid.receipt["step"]]["limit"]
    assert audit["crossings"]["count"] == 0
    assert audit["front"]["min_mm"] < 10
    assert audit["lining"]["min_mm"] == pytest.approx(audit["front"]["min_mm"], abs=1e-5)
    assert len(p.regions["rim"]) == 20
    assert len(np.unique(p.point_ids)) == 24
    assert p.uvs is not None
    assert p.uvs[2, 0] != p.uvs[12, 0]
    assert len(p.morphs["lift"].positions) == len(p.positions)
    partial = kata.surface_shell(ch, "sheet", 0.01, rim=[[1, 0], [1, 2]])
    assert len(partial.part("sheet").regions["rim"]) == 4
    with pytest.raises(kata.KataError, match="missing boundary edge"):
        kata.surface_shell(ch, "sheet", 0.01, rim=[[2, 6]])


def test_shared_curve_and_reversed_neighbor_replay_together() -> None:
    patch = GRID | {"curves": {"base": section(0), "seam": section(0.02)}, "sections": {"base": 0, "seam": 1}}
    a = kata.surface_loft(kata.Character(), "sheet", patch)
    ref = {"path": "sheet", "step": "surface_loft#0", "curve": "seam"}
    other = GRID | {
        "curves": {"seam": ref, "tip": section(0.04)},
        "sections": {"seam": 0, "tip": 1},
        "alignment": {"seam": {"reverse": True}, "tip": {"reverse": True}},
    }
    both = kata.surface_loft(a, "other", other)
    out = kata.revise(
        both, "sheet", "surface_loft#0", {"patch": {"curves": {"seam": {"controls": {"b": [0.02, 0.02, 0.001]}}}}}
    )
    assert out.receipt["replay"]["rebuilt"] == ["sheet:surface_loft#0", "other:surface_loft#0"]
    p, q = (kata.subd_evaluate(out.part(part), 2)[0] for part in ("sheet", "other"))
    np.testing.assert_allclose(p.positions[20:25], q.positions[4::-1], atol=1e-7)


def test_lining_trace_readdresses_an_interior_hit_after_resampling() -> None:
    patch = GRID | {
        "curves": {"low": section(0), "high": section(0.02)},
        "sections": {"low": 0, "high": 1},
        "space": "cage",
    }
    out = kata.surface_shell(kata.surface_loft(kata.Character(), "sheet", patch), "sheet", 0.001)
    plan = PLAN | {"subdivision": {"candidate": {"sheet": 2}}}
    frame = kata.review_frame(out, 0, plan=kata.compare(out, out, plan=plan)["plan"])
    uv = [0.31, 0.68]
    addr = kata.address(out, "sheet", {"uv": uv, "lining": True}, level=2)
    sample = kata.explain(frame, sample=addr)["sample"]
    site = sample["station"]
    assert site["lining"]
    assert site["uv"] == pytest.approx(uv, abs=1e-7)
    thickness = next(p for p in sample["parameters"] if p["pointer"] == "/thickness_m")
    assert thickness["d_bind_m"][2] == pytest.approx(-1, abs=1e-4)
    dense = kata.revise(out, "sheet", "surface_loft#0", {"patch": {"columns": np.linspace(0, 1, 9).tolist()}})
    assert point(dense, site["uv"], 1, lining=True) == pytest.approx(sample["bind_point"], abs=1e-7)
