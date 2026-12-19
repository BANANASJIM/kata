from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.conftest import sample
from tests.legacy.helpers import crossings, folded, unchanged


def panel(z: float = 0.0) -> dict[str, Any]:
    return {
        "rest": [0.2, 0.1],
        "rows": [[[x, y, z] for x in [-0.1, 0.1]] for y in [0.2, 0.1]],
        "resolution": [11, 21],
    }


def edge(name: str, side: str) -> dict[str, Any]:
    return {"edges": [{"panel": name, "edge": side}]}


def gathered() -> dict[str, Any]:
    band = {"rest": [0.2, 0.05], "rows": [[[x, y, 0] for x in (-0.1, 0.1)] for y in (0.25, 0.2)]}
    return {
        "panels": {"band": band, "skirt": {**panel(), "rest": [0.3, 0.1]}},
        "interfaces": {
            "waist": edge("band", "bottom"),
            "full": {**edge("skirt", "top"), "gather": 1.5, "allowance": 0.012},
        },
        "seams": {"join": ["full", "waist"]},
        "thickness": 0.001,
        "solve": {"steps": 0},
    }


def test_gathered_seam_reports_material_and_projected_lengths() -> None:
    pattern = gathered()
    pattern["pins"] = ["waist"]
    edit = kata.garment_drape(sample(), "dress", pattern)
    fit = edit.receipt["fit"]
    full = fit["interfaces"]["full"]
    assert full["material_m"] == pytest.approx(0.3)
    assert full["projected_m"] == pytest.approx(0.2)
    assert full["allowance_m"] == pytest.approx(0.012)
    assert fit["seams"]["join"]["ease_m"] == pytest.approx(0.1)
    assert abs(fit["seams"]["join"]["mismatch_m"]) < 1e-6
    assert fit["seams"]["join"]["gap_m"] == 0
    assert fit["panels"]["skirt"]["strain"]["p95"] == pytest.approx(1 / 3, abs=1e-6)
    assert fit["panels"]["skirt"]["area_m2"] == pytest.approx(0.03, rel=1e-5)
    assert edit.receipt["charts"]["band"]["columns"] == 21
    assert fit["panels"]["band"]["pinned_samples"] == fit["panels"]["skirt"]["pinned_samples"] == 21
    part = edit.part("dress")
    np.testing.assert_array_equal(part.positions[21:42], part.positions[42:63])
    assert part.uvs is not None
    assert part.uvs[21, 1] == 1
    assert part.uvs[42, 1] == 0
    assert len(part.regions["rim"]) == 2 * (40 + 22)
    pattern["interfaces"]["full"]["allowance"] = 0.03
    more = kata.garment_drape(sample(), "dress", pattern)
    np.testing.assert_array_equal(part.positions, more.part("dress").positions)


def test_reversed_ranges_join_three_panels_at_one_point() -> None:
    front = {**panel(), "resolution": [2, 5]}
    left = {**panel(0.02), "resolution": [2, 3]}
    right = {**panel(0.04), "resolution": [2, 3]}
    full = {"edges": [{"panel": k, "edge": "top", "range": [2, 0]} for k in ["left", "right"]]}
    pattern = {
        "panels": {"front": front, "left": left, "right": right},
        "interfaces": {"bottom": edge("front", "bottom"), "both": full},
        "seams": {"hem": ["bottom", "both"]},
        "solve": {"steps": 0},
    }
    out = kata.garment_drape(sample(), "dress", pattern)
    points = out.part("dress").positions
    np.testing.assert_array_equal(points[[7, 10]], points[[18, 18]])
    assert points[7, 2] == pytest.approx(0.02)


def test_gather_contracts_stitch_without_shortening_free_edge_rest() -> None:
    pattern = {
        "panels": {"front": panel()},
        "interfaces": {"hem": {**edge("front", "bottom"), "gather": 1.8}},
        "solve": {"gravity": [0, 0, 0]},
    }
    c = kata.garment_drape(sample(), "dress", pattern)
    assert c.receipt["fit"]["interfaces"]["hem"]["actual_m"] < 0.19
    assert c.receipt["fit"]["panels"]["front"]["area_m2"] == pytest.approx(0.02, rel=1e-5)


FOLD = {"panel": "front", "line": [[0.5, 0], [0.5, 1]], "width": 0.11}


def test_vbd_directed_pleat_and_material_strain_relief() -> None:
    pattern = {
        "panels": {"front": panel()},
        "folds": {"third": {**FOLD, "angle": 45}},
        "solve": {"gravity": [0, 0, 0], "bend": 2, "guide": 0},
    }
    first = kata.garment_drape(sample(), "dress", pattern)
    reverse = kata.garment_edit(first, "dress", {"patch": {"folds": {"third": {"angle": -45}}}})
    front = first.part("dress").positions
    assert front[115, 2] > front[114, 2] + 0.001
    np.testing.assert_allclose(front[:, 2], -reverse.part("dress").positions[:, 2], atol=1e-6)
    plain = kata.garment_edit(
        first, "dress", {"patch": {"folds": {"third": None}, "panels": {"front": {"rest": [0.18, 0.1]}}}}
    )
    stats = plain.receipt["fit"]["panels"]["front"]
    assert stats["strain"]["p95"] < stats["placement"]["p95"] / 2
    assert unchanged(kata.diff(first, kata.garment_drape(sample(), "dress", pattern)))


def test_local_solve_keeps_unselected_points_and_replays_post_after_bake(tmp_path: Path) -> None:
    pattern = {
        "panels": {"front": {**panel(), "uv": [1, 1, 2, 2]}, "other": panel(0.1)},
        "interfaces": {"waist": edge("front", "top")},
        "pins": ["waist"],
        "folds": {"third": {**FOLD, "depth": 0.005, "post": 0.002}},
    }
    first = kata.garment_drape(sample(), "dress", pattern)
    patch = {"patch": {"folds": {"third": {"post": -0.003}}}, "local": {"fold": "third"}}
    changed = kata.garment_edit(first, "dress", patch)
    a, b = (c.part("dress").positions for c in [first, changed])
    outside = (np.arange(len(a)) >= 231) | (np.abs(np.arange(len(a)) % 21 - 10) > 2)
    np.testing.assert_array_equal(a[outside], b[outside])
    np.testing.assert_array_equal(b[:21, 2], 0)
    assert np.max(np.abs(a[:, 2] - b[:, 2])) > 0.003
    again = kata.garment_edit(changed, "dress", patch)
    np.testing.assert_array_equal(again.part("dress").positions, b)
    mesh = changed.part("dress")
    baked = changed.with_part("dress", mesh.replace(positions=b + np.array([0, 0, 0.01])))
    path = tmp_path / "baked.glb"
    baked.save(path)
    loaded = kata.load(path)[0]
    repeated = kata.garment_edit(loaded, "dress", {"local": {"fold": "third"}})
    np.testing.assert_array_equal(repeated.part("dress").positions, baked.part("dress").positions)
    replayed = kata.revise(loaded, "dress", "garment_drape#0", {"pattern": {"layer": 2}})
    np.testing.assert_array_equal(replayed.part("dress").positions, baked.part("dress").positions)
    assert replayed.part("dress").layer == 2
    update = {"folds": {"third": {"post": 0.001}}}
    revised = kata.revise(loaded, "dress", "garment_drape#0", {"pattern": update})
    direct = kata.garment_edit(loaded, "dress", {"patch": update, "local": {"fold": "third"}})
    np.testing.assert_allclose(revised.part("dress").positions, direct.part("dress").positions, atol=1e-7)
    dense = kata.garment_edit(loaded, "dress", {"patch": {"panels": {"front": {"resolution": [21, 41]}}}})
    src, hand = kata.recipe(dense, "dress")["steps"]
    assert hand["op"] == "edit@1"
    assert dense.receipt["orphans"] == 0
    assert src["params"]["pattern"]["folds"]["third"]["post"] == pytest.approx(-0.003)
    assert dense.receipt["fit"]["folds"]["third"]["samples"] > first.receipt["fit"]["folds"]["third"]["samples"]
    with pytest.raises(ValueError, match="layout changed"):
        kata.garment_edit(
            loaded, "dress", {"local": {"panel": "front"}, "patch": {"panels": {"front": {"resolution": [11, 22]}}}}
        )


def test_named_seam_binds_trim_and_rebinds_after_resampling() -> None:
    pattern = {**gathered(), "body": "body"}
    c = kata.garment_drape(sample(), "dress", pattern)
    binding = {"driver": "dress", "seam": {"id": "join", "at": 0.25, "origin": [0, 1.5, 0]}}
    c = kata.layer_bind(c, "hair.tail", binding)
    trim = c.part("hair.tail")
    assert trim.joints is not None
    np.testing.assert_allclose(trim.positions[0], [-0.05, 0.2, 0], atol=1e-6)
    patch = {"panels": {"skirt": {"resolution": [8, 25], "rows": panel(0.02)["rows"]}}}
    changed = kata.garment_edit(c, "dress", {"patch": patch})
    np.testing.assert_allclose(changed.part("hair.tail").positions[0], [-0.05, 0.2, 0.01], atol=1e-6)
    assert unchanged(kata.diff(changed, kata.layer_bind(changed, "hair.tail")))


def test_fast_step_cannot_skip_a_frozen_sheet() -> None:
    bottom = {**panel(-0.01), "resolution": [2, 2]}
    top = {**panel(), "resolution": [3, 4]}
    pattern = {
        "panels": {"top": top, "bottom": bottom},
        "pins": ["a", "b"],
        "interfaces": {"a": edge("bottom", "top"), "b": edge("bottom", "bottom")},
        "solve": {"gravity": [0, 0, -20], "dt": 0.05, "steps": 20, "guide": 0, "self_gap": 0.003, "search": 0.01},
    }
    c = kata.garment_drape(sample(), "dress", pattern)
    assert c.part("dress").positions[4:, 2].min() > -0.01
    free = kata.garment_edit(c, "dress", {"patch": {"solve": {"self_gap": None}}})
    assert free.part("dress").positions[4:, 2].max() < -0.01


@pytest.mark.gpu
def test_contact_clears_a_crossing(sample_glb: Path, tmp_path: Path) -> None:
    tilted = {
        "rest": [0.1, 0.16],
        "rows": [[[x, y, z] for x in [0.01, 0.09]] for y, z in [(1.62, 0.03), (1.48, -0.04)]],
    }
    pattern = {"body": "body", "panels": {"front": tilted}, "solve": {"steps": 0}}
    patch = {"patch": {"layer": 4}}
    second = tmp_path / "changed.glb"
    kata.garment_edit(kata.garment_drape(kata.load(sample_glb)[0], "dress", pattern), "dress", patch).value.save(second)
    saved = kata.load(second)[0]
    assert saved.part("dress").layer == 4
    assert ("rest", "body", "dress") in crossings(saved)
    contacts = [{"part": "body", "side": "normal"}]
    refit = kata.garment_edit(
        saved, "dress", {"patch": {"contacts": contacts, "solve": {"steps": 4, "gravity": [0, 0, 0]}}}
    )
    assert refit.part("dress").positions[:, 2].min() > -1e-6


def test_interface_divides_a_continuous_strip_by_material_arc() -> None:
    strip = {**panel(), "rest": [0.36, 0.1], "resolution": [2, 2]}
    strip["rows"] = [[[x, y, 0.0] for x in [-0.1, 0.1]] for y in [0.1, 0.0]]
    short = {**panel(), "rest": [0.08, 0.1], "resolution": [2, 4]}
    long = {**panel(), "rest": [0.12, 0.1], "resolution": [2, 3]}
    chain = {"edges": [{"panel": k, "edge": "bottom"} for k in ["short", "long"]]}
    pattern = {
        "panels": {"strip": strip, "short": short, "long": long},
        "interfaces": {"top": {**edge("strip", "top"), "gather": 1.8}, "base": chain},
        "seams": {"trim": ["top", "base"]},
        "pins": ["top"],
        "solve": {"steps": 0},
    }
    out = kata.garment_drape(sample(), "dress", pattern)
    start = out.receipt["charts"]["strip"]["start"]
    uv = out.part("dress").uvs
    assert uv is not None
    assert uv[start + 3, 0] == pytest.approx(0.4)
    assert out.part("dress").positions[start + 3, 0] == pytest.approx(-0.02)
    assert abs(out.receipt["fit"]["seams"]["trim"]["mismatch_m"]) < 1e-6


@pytest.mark.parametrize("local", [{"seam": "join"}, {"panel": "skirt"}])
def test_local_seam_or_panel_leaves_other_garments_untouched(local: dict[str, str]) -> None:
    pattern = gathered()
    pattern["panels"]["sleeve"] = panel(0.5)
    first = kata.garment_drape(sample(), "dress", pattern)
    patch = {"solve": {"steps": 10}, "interfaces": {"full": {"gather": 1.75}}}
    edited = kata.garment_edit(first, "dress", {"patch": patch, "local": local})
    start = edited.receipt["charts"]["sleeve"]["start"]
    np.testing.assert_array_equal(
        first.part("dress").positions[start : start + 231], edited.part("dress").positions[start : start + 231]
    )
    np.testing.assert_array_equal(edited.part("dress").positions[21:42], edited.part("dress").positions[42:63])
    assert edited.receipt["fit"]["interfaces"]["full"]["gather"] == pytest.approx(1.75)


@pytest.mark.parametrize("local", [{"seam": "join"}, {"panel": "skirt"}, {"fold": "crease"}])
def test_local_boundary_survives_replay_on_both_walls_and_can_move(tmp_path: Path, local: dict[str, str]) -> None:
    pattern = gathered()
    pattern["panels"]["sleeve"] = panel(0.5)
    pattern["folds"] = {"crease": {"panel": "skirt", "line": [[0.5, 0], [0.5, 1]], "width": 0.1}}
    base = kata.garment_drape(kata.Character(), "dress", pattern)
    patch = {"panels": {"sleeve": {"rows": panel(0.8)["rows"]}}, "folds": {"crease": {"post": 0.01}}}
    applied = kata.garment_edit(base, "dress", {"patch": patch, "local": local})
    file = tmp_path / "local.glb"
    applied.save(file)
    loaded, _ = kata.load(file)
    [step] = kata.recipe(loaded, "dress")["steps"]
    assert step["replayable"]
    assert step["params"]["local"] == local
    frozen = np.isin(base.part("dress").point_ids, np.array(step["freeze"]["ids"], dtype=np.uint64))
    assert (~frozen).sum() == 2 * applied.receipt["selected"]
    change = {"pattern": {"folds": {"crease": {"post": 0.02}}}}
    revised = kata.revise(loaded, "dress", step["step"], change)
    for edit in (applied, revised):
        held = edit.receipt["replay"]["notes"]["dress:garment_drape#0"]["frozen"]
        assert held["held"] == frozen.sum()
        check = next(c for c in edit.receipt["checks"] if c["name"] == "frozen points")
        assert check["status"] == "pass"
        assert check["actual"] == frozen.sum()
        selected = next(row for row in edit.receipt["effects"] if row["name"] == "selected samples")
        assert selected["actual"] == applied.receipt["selected"]
        np.testing.assert_array_equal(edit.part("dress").positions[frozen], base.part("dress").positions[frozen])
    assert np.any(revised.part("dress").positions != loaded.part("dress").positions)
    changed = kata.garment_edit(revised, "dress", {"local": {"panel": "sleeve"}})
    start = changed.receipt["charts"]["sleeve"]["start"]
    a, b = revised.part("dress").positions, changed.part("dress").positions
    np.testing.assert_array_equal(b[:start], a[:start])
    assert b[start, 2] == pytest.approx(0.8)
    for released in (
        kata.revise(revised, "dress", step["step"], freeze=False),
        kata.garment_edit(revised, "dress", {}),
    ):
        [source] = kata.recipe(released, "dress")["steps"]
        assert not source["freeze"]
        assert "local" not in source["params"]
        assert released.part("dress").positions[start, 2] == pytest.approx(0.8)


def test_explicit_point_freeze_supersedes_local_garment_selection() -> None:
    base = kata.garment_drape(kata.Character(), "dress", gathered())
    local = kata.garment_edit(base, "dress", {"local": {"panel": "skirt"}})
    point = {"ids": [int(base.part("dress").point_ids[0])]}
    with pytest.raises(kata.KataError, match="garment_edit"):
        kata.revise(local, "dress", "garment_drape#0", {"local": {"panel": "belt"}})
    frozen = kata.revise(local, "dress", "garment_drape#0", freeze=point)
    edit = kata.garment_edit(frozen, "dress", {"patch": {"panels": {"band": {"rows": panel(0.1)["rows"]}}}})
    [step] = kata.recipe(edit, "dress")["steps"]
    assert "local" not in step["params"]
    assert step["freeze"] == point
    np.testing.assert_array_equal(edit.part("dress").positions[0], base.part("dress").positions[0])
    assert edit.part("dress").positions[1, 2] == pytest.approx(0.1)


def test_attachment_keeps_the_underlying_pattern_and_existing_offsets() -> None:
    c = kata.garment_drape(sample(), "dress", gathered())
    trim = {"panels": {"lace": panel(0.01)}, "solve": {"steps": 0}}
    c = kata.garment_drape(c, "trim", trim)
    at = np.tile(np.linspace(0, 1, 21), 11).tolist()
    bound = kata.layer_bind(c, "trim", {"driver": "dress", "seam": {"id": "join", "at": at}})
    np.testing.assert_array_equal(c.part("trim").positions, bound.part("trim").positions)
    patch = {"panels": {"skirt": {"rows": panel(0.02)["rows"]}}}
    changed = kata.garment_edit(bound, "dress", {"patch": patch})
    np.testing.assert_allclose(changed.part("trim").positions[:, 2], 0.02, atol=1e-6)
    assert "lace" in kata.garment_edit(changed, "trim", {}).receipt["fit"]["panels"]


def test_local_edit_retains_manual_skin_and_reports_invalid_guides() -> None:
    first = kata.garment_drape(sample(), "bib", {"panels": {"front": panel()}, "folds": {"third": FOLD}})
    mesh = first.part("bib")
    joints = np.zeros((len(mesh.positions), 4), dtype=np.uint16)
    weights = np.zeros(joints.shape, dtype=np.float32)
    weights[:, 0] = 1
    c = first.with_part("bib", mesh.replace(joints=joints, weights=weights))
    edit = kata.garment_edit(c, "bib", {"patch": {"folds": {"third": {"depth": 0.004}}}, "local": {"fold": "third"}})
    np.testing.assert_array_equal(edit.part("bib").weights, weights)
    with pytest.raises(ValueError, match="fold third"):
        kata.garment_edit(c, "bib", {"patch": {"folds": {"third": {"width": -1}}}})


def test_coincident_trim_keeps_joint_order_at_exact_stitches() -> None:
    first = kata.garment_drape(sample(), "dress", gathered())
    mesh = first.part("dress")
    joints = np.tile([1, 2, 0, 0], (len(mesh.positions), 1))
    weights = np.tile([0.2, 0.8, 0.0, 0.0], (len(mesh.positions), 1))
    c = first.with_part("dress", mesh.replace(joints=joints, weights=weights))
    seam = {"id": "join", "at": [0.0, 0.15, 0.9, 1.0]}
    bound = kata.layer_bind(c, "hair.tail", {"driver": "dress", "seam": seam})
    np.testing.assert_array_equal(bound.part("hair.tail").joints, joints[:4])


def test_panel_fabric_mass_and_rotated_grain_survive_reload(tmp_path: Path) -> None:
    defaults = kata.spec("garment_drape")["input_schema"]["properties"]["pattern"]["defaults"]
    fabrics = defaults["fabrics"]
    assert {"cotton", "silk", "leather", "denim", "organza", "lace", "chiffon"} <= fabrics.keys()
    anisotropic = {**fabrics["silk"], "warp": 700, "weft": 8, "shear": 0}
    pattern = {
        "panels": {
            "a": {**panel(), "fabric": anisotropic, "rest": [0.16, 0.1]},
            "b": {**panel(0.2), "fabric": "denim"},
        },
        "solve": {"steps": 2, "gravity": [0, 0, 0], "backend": "cpu"},
    }
    base = kata.garment_drape(sample(), "dress", pattern)
    stats = base.receipt["fit"]["panels"]
    assert stats["b"]["mass_kg"] == pytest.approx(0.02 * fabrics["denim"]["density"], rel=1e-5)
    path = tmp_path / "cloth.glb"
    base.save(path)
    edit = kata.garment_edit(kata.load(path)[0], "dress", {"patch": {"panels": {"a": {"grain": 90}}}})
    assert np.ptp(edit.part("dress").positions[:21, 0]) < np.ptp(base.part("dress").positions[:21, 0])
    with pytest.raises(ValueError, match="unknown fabric"):
        kata.garment_edit(base, "dress", {"patch": {"panels": {"a": {"fabric": "missing"}}}})


@pytest.mark.gpu
def test_compute_sweeps_match_cpu_with_stitches_and_contact() -> None:
    pattern = gathered()
    pattern["panels"]["skirt"]["fabric"] = "cotton"
    pattern["folds"] = {"crease": {**FOLD, "panel": "skirt", "angle": 24}}
    pattern["panels"]["under"] = {**panel(-0.001), "fabric": "silk"}
    pattern["solve"] = {"steps": 4, "self_gap": 0.001, "backend": "cpu"}
    cpu = kata.garment_drape(sample(), "dress", pattern)
    device = kata.garment_edit(cpu, "dress", {"patch": {"solve": {"backend": "gpu"}}})
    assert device.receipt["backend"].startswith("vulkan:")
    assert device.receipt["fit"]["seams"]["join"]["gap_m"] == 0
    np.testing.assert_allclose(device.part("dress").positions, cpu.part("dress").positions, atol=1e-5)


def test_outline_keeps_a_concave_dart_and_its_notches_through_refinement() -> None:
    outline = [[0, 0], [0.08, 0], [0.1, 0.06], [0.12, 0], [0.2, 0], [0.2, 0.1], [0, 0.1]]
    cut = {**panel(), "rest": {"outline": outline}, "fabric": "cotton"}
    pattern = {
        "panels": {"bib": cut},
        "interfaces": {
            "a": {"perimeter": {"panel": "bib", "range": [1, 2]}},
            "b": {"perimeter": {"panel": "bib", "range": [3, 2]}},
            "side": {"perimeter": {"panel": "bib", "range": [6, 7]}},
        },
        "solve": {"steps": 0},
    }
    base = kata.garment_drape(sample(), "dress", pattern)
    fit = base.receipt["fit"]
    assert fit["panels"]["bib"]["area_m2"] == pytest.approx(0.02 - 0.04 * 0.06 / 2, rel=1e-5)
    assert fit["interfaces"]["side"]["material_m"] == pytest.approx(0.1)
    patch = {"panels": {"bib": {"resolution": [15, 25]}}, "seams": {"dart": ["a", "b"]}, "solve": {"steps": 5}}
    closed = kata.garment_edit(base, "dress", {"patch": patch})
    assert len(closed.part("dress").positions) > len(base.part("dress").positions)
    np.testing.assert_array_equal(closed.part("dress").positions[1], closed.part("dress").positions[3])
    assert closed.receipt["fit"]["seams"]["dart"]["gap_m"] == 0
    cut["rest"]["outline"] = [[0, 0], [1, 1], [1, 0], [0, 1]]
    with pytest.raises(ValueError, match="outline"):
        kata.garment_drape(sample(), "dress", {"panels": {"bad": cut}})


@pytest.mark.parametrize("kind", ["knife", "box", "accordion", "gather", "ruffle"])
def test_pleats_consume_the_cut_width_and_stitch_only_the_specified_length(kind: str) -> None:
    pleat = {"kind": kind, "count": 2, "stitch": 0.021, "spacing": 0.002}
    cut = {**panel(), "rest": [0.32, 0.1], "resolution": [11, 41], "fabric": "cotton", "pleat": pleat}
    c = kata.garment_drape(sample(), "dress", {"panels": {"p": cut}, "solve": {"steps": 0}})
    construction = c.receipt["construction"]["p"]
    assert all(len(line) == 11 for line in construction["creases"])
    assert max(i // 41 for pair in construction["stitches"] for i in pair) == 2
    mesh = c.part("dress")
    hem = mesh.positions[-41:]
    assert np.linalg.norm(np.diff(hem, axis=0), axis=1).sum() == pytest.approx(0.32, abs=1e-6)
    assert np.ptp(hem[:, 0]) == pytest.approx(0.2)
    assert mesh.uvs is not None
    assert np.all(np.diff(mesh.uvs[-41:, 0]) > 0)
    if kind in {"knife", "box"}:
        assert np.min(np.diff(hem[:, 0])) < 0
    edit = kata.garment_edit(c, "dress", {"patch": {"solve": {"steps": 6, "self_gap": 0.0005}}})
    assert not folded(edit, "dress")


def test_rigid_trim_seats_on_crossing_edges_and_replays() -> None:
    # Neither triangle has a vertex inside the other projection.
    driver = kata.Part(np.array([[-2, 0, 0], [2, 0, 0], [0, 0.1, 0]]), [[0, 1, 2]])
    trim = kata.Part(np.array([[0, -2, 1], [0, 2, 1], [0.1, 0, 1]]), [[0, 2, 1]])
    c = kata.Character().with_part("cloth", driver).with_part("plate", trim)
    seat = {"axis": [0, 0, 1], "clearance": 0.002}
    bound = kata.layer_bind(c, "plate", {"driver": "cloth", "seat": seat})
    for result in [bound, kata.layer_bind(bound, "plate")]:
        np.testing.assert_allclose(result.part("plate").positions[:, 2], 0.002, atol=1e-6)
        np.testing.assert_array_equal(result.part("plate").positions[:, :2], trim.positions[:, :2])


def test_ruffle_preserves_unevenly_spaced_stitch_points() -> None:
    x = [0, 0.008, 0.024, 0.06, 0.09, 0.11, 0.132, 0.18, 0.2]
    rows = [[[u, y, 0] for u in x] for y in [0.2, 0.1]]
    cut = {"rows": rows, "rest": [0.26, 0.1], "pleat": {"kind": "ruffle", "count": 2}}
    c = kata.garment_drape(sample(), "dress", {"panels": {"p": cut}, "solve": {"steps": 0}})
    root, hem = np.split(c.part("dress").positions, 2)
    np.testing.assert_allclose(root, rows[0])
    assert hem[4, 0] == pytest.approx(x[4])
    assert np.linalg.norm(np.diff(hem, axis=0), axis=1).sum() == pytest.approx(0.26)


def test_trim_inherits_the_surface_it_lands_on() -> None:
    face = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    points = np.array(face + [[x, y, 1] for x, y, _ in face])
    movement = kata.Morph([[0, 0, 0]] * 3 + [[0, 1, 0]] * 3)
    driver = kata.Part(points, [[0, 1, 2], [3, 4, 5]], morphs={"raise": movement})
    trim = kata.Part(face, [[0, 1, 2]])
    c = kata.Character().with_part("fold", driver).with_part("pin", trim)
    bound = kata.layer_bind(c, "pin", {"driver": "fold", "seat": {"axis": [0, 0, 1]}})
    np.testing.assert_allclose(bound.part("pin").morphs["raise"].positions, [[0, 1, 0]] * 3)


@pytest.mark.gpu
def test_uneven_pressed_pleats_follow_the_material_on_both_backends() -> None:
    pleat = {"kind": "accordion", "count": 3, "intervals": [8, 12, 20], "press": 0.0001}
    cut = {**panel(), "rest": [0.32, 0.1], "resolution": [11, 41], "pleat": pleat}
    pattern = {"panels": {"p": cut}, "solve": {"steps": 4, "backend": "cpu"}}
    c = kata.garment_drape(sample(), "dress", pattern)
    creases = c.receipt["construction"]["p"]["creases"]
    assert [line[0] for line in creases] == [4, 14, 30]
    device = kata.garment_edit(c, "dress", {"patch": {"solve": {"backend": "gpu"}}})
    np.testing.assert_allclose(device.part("dress").positions, c.part("dress").positions, atol=1e-5)
    released = kata.garment_edit(c, "dress", {"patch": {"panels": {"p": {"pleat": {"memory": 0}}}}})
    assert np.max(abs(c.part("dress").positions - released.part("dress").positions)) > 1e-5
    with pytest.raises(ValueError, match="intervals"):
        kata.garment_edit(c, "dress", {"patch": {"panels": {"p": {"pleat": {"intervals": [8, 12, 18]}}}}})


def test_shape_rest_changes_ease_without_changing_material() -> None:
    cut = {**panel(), "rest": [0.25, 0.1], "resolution": [11, 21]}
    c = kata.garment_drape(sample(), "dress", {"panels": {"p": cut}, "solve": {"steps": 5}})
    fitted = kata.garment_edit(c, "dress", {"patch": {"panels": {"p": {"shape_rest": [1, 0]}}}})
    top, bottom = fitted.part("dress").positions.reshape(11, 21, 3)[[0, -1]]
    assert np.ptp(top[:, 0]) < np.ptp(bottom[:, 0])
    assert fitted.receipt["fit"]["panels"]["p"]["mass_kg"] == c.receipt["fit"]["panels"]["p"]["mass_kg"]
    with pytest.raises(ValueError, match="shape_rest"):
        kata.garment_edit(c, "dress", {"patch": {"panels": {"p": {"shape_rest": [1.1, 0]}}}})


def test_trim_can_keep_its_own_skin_and_replay_seam_attachment(tmp_path: Path) -> None:
    dress = kata.garment_drape(sample(), "dress", gathered())
    pin = dress.part("hair.tail")
    seam = {"id": "join", "at": [0, 0.15, 0.9, 1]}
    bound = kata.layer_bind(dress, "hair.tail", {"driver": "dress", "seam": seam, "keep_skin": True})
    path = tmp_path / "hand-weighted.glb"
    bound.save(path)
    replayed = kata.layer_bind(kata.load(path)[0], "hair.tail")
    panels = gathered()["panels"]
    for cut in panels.values():
        for row in cut["rows"]:
            for point in row:
                point[2] += 0.02
    patch = {"panels": panels}
    moved = kata.garment_edit(replayed, "dress", {"patch": patch}).part("hair.tail")
    np.testing.assert_array_equal(moved.joints, pin.joints)
    np.testing.assert_array_equal(moved.weights, pin.weights)
    np.testing.assert_allclose(moved.positions[:, 2], 0.02, atol=1e-6)


def test_ruffle_heading_merges_small_gathers_without_moving_the_stitch_line() -> None:
    pleat = {"kind": "ruffle", "count": 1, "heading": 0.04}
    cut = {**panel(), "rest": [0.34, 0.1], "resolution": [41, 49], "pleat": pleat}
    c = kata.garment_drape(sample(), "dress", {"panels": {"p": cut}, "solve": {"steps": 0}})
    strip = c.part("dress").positions.reshape(41, 49, 3)
    np.testing.assert_allclose(strip[0, :, 2], 0)

    def extrema(row: int) -> int:
        return int(np.count_nonzero(np.diff(np.sign(np.diff(strip[row, :, 2])))))

    assert extrema(1) > extrema(-1) == 1
    assert np.linalg.norm(np.diff(strip[-1], axis=0), axis=1).sum() == pytest.approx(0.34)
    with pytest.raises(ValueError, match="heading"):
        kata.garment_edit(c, "dress", {"patch": {"panels": {"p": {"pleat": {"heading": -0.1}}}}})


def test_bend_scale_resolves_after_fabric_and_replays(tmp_path: Path) -> None:
    pattern = {
        "panels": {"strip": {**panel(), "fabric": "cotton", "guide": 0, "bend_scale": 2}},
        "interfaces": {"clamp": edge("strip", "top")},
        "pins": ["clamp"],
        "solve": {"guide": 400, "steps": 12, "gravity": [0, 0, -9.81], "bend": 101, "backend": "cpu"},
    }
    first = kata.garment_drape(sample(), "strip", pattern)
    stats = first.receipt["fit"]["panels"]["strip"]
    fabric = kata.spec("garment_drape")["input_schema"]["properties"]["pattern"]["defaults"]["fabrics"]["cotton"]
    assert stats["fabric_source"] == "fabrics.cotton"
    assert stats["fabric"]["bend"] == pytest.approx([2 * k for k in fabric["bend"]])
    assert stats["pinned_samples"] == 21
    assert stats["guide"] == 0
    placed = np.array([[x, y, 0] for y in np.linspace(0.2, 0.1, 11) for x in np.linspace(-0.1, 0.1, 21)])
    displacement = np.linalg.norm(first.part("strip").positions - placed, axis=1)
    assert stats["displacement_p95_m"] == pytest.approx(np.percentile(displacement, 95), abs=1e-7)
    path = tmp_path / "strip.kata"
    first.save(path)
    loaded = kata.load(path)[0]
    edit = kata.garment_edit(loaded, "strip", {"patch": {"panels": {"strip": {"bend_scale": 0.1}}}})
    assert edit.part("strip").positions[-1, 2] < first.part("strip").positions[-1, 2]
    restored = kata.garment_edit(edit, "strip", {"patch": {"panels": {"strip": {"bend_scale": 2}}}})
    np.testing.assert_array_equal(restored.part("strip").positions, first.part("strip").positions)
    with pytest.raises(ValueError, match="bend_scale"):
        kata.garment_edit(first, "strip", {"patch": {"panels": {"strip": {"bend_scale": -1}}}})


def test_panel_strain_counts_the_shared_diagonal_once_after_gather_and_shape_rest() -> None:
    cut = {**panel(), "resolution": [2, 2], "rest": [0.3, 0.1], "shape_rest": [0.25, 0.75]}
    pattern = {
        "panels": {"p": cut},
        "interfaces": {"hem": {**edge("p", "bottom"), "gather": 2}},
        "solve": {"steps": 0},
    }
    stats = kata.garment_drape(sample(), "piece", pattern).receipt["fit"]["panels"]["p"]
    # The 0.30 m cut spans 0.20 m in placement. Only the hem is gathered to 0.15 m.
    top = 0.2 / np.sqrt(0.75 * 0.3**2 + 0.25 * 0.2**2) - 1
    hem = 0.2 / np.sqrt(0.25 * 0.15**2 + 0.75 * 0.2**2) - 1
    diagonal = np.hypot(0.2, 0.1) / np.sqrt(0.5 * (0.3**2 + 0.2**2) + 0.1**2) - 1
    expected = np.percentile([top, hem, diagonal, 0, 0], [5, 95])
    np.testing.assert_allclose(stats["elastic_p05_p95"], expected, atol=1e-6)
    assert stats["displacement_p95_m"] == pytest.approx(0, abs=1e-7)


def test_recipe_before_bend_scale_rebuilds_without_a_cached_mesh() -> None:
    # Saved by 115ade6 with the CPU solver, with only the cache record removed.
    path = Path(__file__).with_name("data") / "garment-before-bend-scale.json"
    old, _ = kata.load(path)
    points = old.part("sheet").positions
    np.testing.assert_allclose(
        points[[45, 87]], [[0.001107, -0.046721, -0.031272], [0.006153, -0.065616, -0.087875]], atol=1e-5
    )
    explicit = kata.garment_edit(old, "sheet", {"patch": {"panels": {"a": {"bend_scale": 1}}}})
    np.testing.assert_array_equal(points, explicit.part("sheet").positions)
