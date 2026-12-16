from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_garment import edge, gathered, panel


def skirt() -> dict[str, Any]:
    d = gathered()
    d["thickness"] = 0
    d["panels"]["skirt"]["rows"] = panel(0.04)["rows"]
    d["interfaces"]["full"]["machine"] = {
        "pitch": 0.045,
        "feed": 1.5,
        "rows": [0, 0.01],
        "tension": 500,
        "foot": 1,
        "lift": 0.002,
    }
    d["sew"] = {"steps": 0, "preview": True}
    d["solve"].update(gravity=[0, 0, 0])
    return d


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_separate_baste_weld_and_replay(backend: str, tmp_path: Path) -> None:
    d = skirt()
    d["solve"]["backend"] = backend
    cut = kata.garment_drape(kata.Character(), "dress", d)
    assert cut.receipt["fit"]["seams"]["join"]["gap_m"] == pytest.approx(0.042)
    basted = kata.garment_edit(cut, "dress", {"patch": {"sew": {"steps": 24}}})
    gap = basted.receipt["before_weld_m"]["join"]
    assert 0 < gap < 0.001
    assert gap == basted.receipt["fit"]["seams"]["join"]["gap_m"]
    tracks = basted.receipt["threads"]["full"]
    assert len(tracks) == 2
    assert tracks[0]["vertices"][0] == 42
    assert tracks[1]["vertices"][0] == 63
    for row in basted.receipt["fit"]["interfaces"]["full"]["threads"]:
        assert row["fed_m"] == pytest.approx(0.2)
        assert row["peak_n"] > 0
    path = tmp_path / "basted.glb"
    basted.save(path)
    final = kata.garment_edit(
        kata.load(path)[0], "dress", {"patch": {"sew": {"preview": False}, "solve": {"steps": 8}}}
    )
    assert final.receipt["before_weld_m"]["join"] == gap
    assert final.receipt["fit"]["seams"]["join"]["gap_m"] == 0
    assert final.receipt["sewing_backend"] == basted.receipt["backend"]
    assert np.ptp(final.part("dress").positions[63:84, 2]) > 0.001
    frame = kata.garment_review(final, "dress", {})["frames"][0]
    assert frame["frame"] == 0
    worst = frame["panels"]["skirt"]["worst_edge"]
    assert worst["actual_m"] / worst["rest_m"] - 1 == pytest.approx(worst["elastic"], abs=1e-6)
    assert len(frame["panels"]["skirt"]["worst"]["panel_uv"]) == 3


def test_elastic_draws_in_unpaired_cloth_without_changing_mass() -> None:
    machine = {"pitch": 0.025, "tension": 0, "feed": 1.2}
    d = {
        "panels": {"piece": panel()},
        "interfaces": {"neck": {**edge("piece", "top"), "machine": machine}},
        "solve": {"steps": 40, "gravity": [0, 0, 0]},
    }
    free = kata.garment_drape(kata.Character(), "dress", d)
    patch = {"interfaces": {"neck": {"machine": {"elastic": {"ratio": 0.78, "stiffness": 320}}}}}
    drawn = kata.garment_edit(free, "dress", {"patch": patch})
    assert drawn.receipt["fit"]["interfaces"]["neck"]["threads"][0]["actual_m"] < 0.18
    assert drawn.receipt["fit"]["panels"]["piece"]["mass_kg"] == free.receipt["fit"]["panels"]["piece"]["mass_kg"]
    for value in [{"pitch": 0}, {"feed": 0}, {"rows": [0, 0.001]}, {"turn": 90}]:
        with pytest.raises(ValueError, match="machine neck"):
            kata.garment_edit(free, "dress", {"patch": {"interfaces": {"neck": {"machine": value}}}})


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
def test_turn_allowance_into_a_pressed_flap(side: str) -> None:
    machine = {"pitch": 0.01, "tension": 30, "turn": 150, "press": 0.0003}
    hem = {**edge("piece", side), "machine": machine, "allowance": 0.02}
    d = {"panels": {"piece": panel()}, "interfaces": {"hem": hem}, "solve": {"steps": 0}}
    c = kata.garment_drape(kata.Character(), "dress", d)
    assert c.receipt["threads"]["hem"][0]["inset_m"] == pytest.approx(0.02)
    z = c.part("dress").positions[:, 2]
    assert abs(z).max() == pytest.approx(0.01)
    change = {"interfaces": {"hem": {"machine": {"turn": -150}}}}
    other = kata.garment_edit(c, "dress", {"patch": change})
    np.testing.assert_allclose(-z, other.part("dress").positions[:, 2], atol=1e-7)
    pressed = kata.garment_edit(other, "dress", {"patch": {"solve": {"steps": 6, "self_gap": 0.0005}}})
    assert not kata.garment_review(pressed, "dress", {})["frames"][0]["crossings"]


def test_strip_follows_turns_and_pulls_against_anchor() -> None:
    path = [[0, 0.18, 0], [0, 0.1, 0], [0, 0.04, 0.04], [0, 0, 0.1]]
    strip = {
        "route": {"path": path, "across": [1, 0, 0], "width": [0.04, 0.02, 0.03, 0.04], "twist": [0, 0, 30, 90]},
        "rest": [0.04, 0.22],
        "resolution": [4, 5],
        "pins": [[0.5, 0]],
    }
    d = {"panels": {"ribbon": strip}, "solve": {"steps": 0}}
    routed = kata.garment_drape(kata.Character(), "tie", d)
    points = routed.part("tie").positions.reshape(4, 5, 3)
    np.testing.assert_allclose(points[:, 2], path, atol=1e-7)
    assert np.linalg.norm(points[1, 0] - points[1, -1]) == pytest.approx(0.02)
    goal = np.array([0.025, 0, 0.1])
    patch = {
        "panels": {"ribbon": {"pulls": [{"uv": [0.5, 1], "to": goal.tolist(), "stiffness": 100}]}},
        "solve": {"steps": 15},
    }
    pulled = kata.garment_edit(routed, "tie", {"patch": patch}).part("tie")
    assert np.linalg.norm(pulled.positions[-3] - goal) < 0.01
    np.testing.assert_array_equal(pulled.positions[2], points[0, 2])


def test_pin_plane_uses_contact_faces_and_reports_missed_support() -> None:
    driver = kata.Part([[-1, -1, -0.1], [1, -1, 0.1], [-1, 1, -0.1], [1, 1, 0.1]], [[0, 1, 2], [2, 1, 3]])
    plate = kata.Part(
        [[0, 0, 0.1], [0.1, 0, 0.1], [0, 0.1, 0.1], [2, 2, 0.1]], [[0, 1, 2], [1, 3, 2]], regions={"foot": [0]}
    )
    c = kata.Character().with_part("driver", driver).with_part("plate", plate)
    seat = {
        "axis": [0, 0, 1],
        "pins": {"left": 0, "right": 1, "top": 2, "far": 3},
        "base": "foot",
        "tolerance": 0.00001,
    }
    first = kata.layer_bind(c, "plate", {"driver": "driver", "seat": seat})
    for e in [first, kata.layer_bind(first, "plate")]:
        pins = e.receipt["pins"]
        assert pins["far"] == {"floating": True, "gap_m": None}
        assert all(not pins[k]["floating"] for k in ["left", "right", "top"])
        x = e.part("plate").positions
        np.testing.assert_allclose(x[:3, 2], x[:3, 0] * 0.1, atol=1e-6)
        assert np.linalg.norm(x[1] - x[0]) == pytest.approx(0.1)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_existing_garment_fit_preserves_rows_and_drives_pins(backend: str, tmp_path: Path) -> None:
    surface = kata.Part(
        [[-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]], [[0, 1, 2], [2, 1, 3]], regions={"front": [0, 1]}
    )
    corners = [[-0.1, 0.1, 0.015], [0.1, 0.1, 0.015], [-0.1, -0.1, -0.006], [0.1, -0.1, -0.006]]
    uv = [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [0, 1]]
    garment = kata.Part(
        [*corners, corners[1], corners[2]],
        [[0, 2, 1], [5, 3, 4]],
        uvs=uv,
        regions={"left": [0]},
        point_ids=[1, 2, 3, 4, 2, 3],
    )
    c = kata.Character().with_part("mannequin", surface).with_part("cloth", garment)
    fit = {
        "body": {"part": "mannequin", "side": "normal", "region": "front", "clearance": 0.003},
        "align": [[{"point": [0, 0, 0]}, {"point": [0.02, 0, 0]}]],
        "pins": [0, 4],
        "solve": {"backend": backend, "steps": 0, "gravity": [0, 0, 0]},
    }
    start = kata.garment_fit(c, "cloth", fit)
    np.testing.assert_allclose(start.part("cloth").positions, garment.positions + np.array([0.02, 0, 0]), atol=1e-7)
    fixed = kata.garment_fit(c, "cloth", {**fit, "solve": {"steps": 12, "backend": backend, "gravity": [0, 0, 0]}})
    assert fixed.receipt["before"]["contacts"][0]["crossings"] > 0
    assert fixed.receipt["after"]["contacts"][0]["crossings"] == 0
    part = fixed.part("cloth")
    assert part.positions[:, 2].min() > 0
    np.testing.assert_array_equal(part.positions[[1, 2]], part.positions[[4, 5]])
    np.testing.assert_array_equal(part.uvs, uv)
    np.testing.assert_array_equal(part.point_ids, garment.point_ids)
    np.testing.assert_array_equal(part.regions["left"], [0])
    delta = np.zeros_like(part.positions)
    delta[:, 1] = 0.02
    path = tmp_path / "fit.glb"
    fixed.with_part("cloth", part.replace(morphs={"pull": kata.Morph(delta)})).save(path)
    pose = {"name": "test", "morphs": [{"part": "cloth", "morph": "pull", "weight": 1}]}
    cache, report = kata.garment_motion(
        kata.load(path)[0],
        "cloth",
        "mannequin",
        [pose],
        {"backend": backend, "substeps": 4, "cache_substeps": True, "clearance": 0.001},
    )
    assert cache.shape == (5, 6, 3)
    assert report["body_lower_bound_m"] >= 0.0005
    np.testing.assert_allclose(cache[:, 0, 1], part.positions[0, 1] + np.linspace(0, 0.02, 5), atol=1e-7)
    np.testing.assert_array_equal(cache[:, [1, 2]], cache[:, [4, 5]])
    with pytest.raises(ValueError, match="pin outside"):
        kata.garment_fit(c, "cloth", {**fit, "pins": [6]})


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_pattern_bake_keeps_the_seam_and_material_pins(backend: str) -> None:
    d = gathered()
    d.update(pins=["full"], thickness=0)
    d["interfaces"]["full"]["machine"] = {"pitch": 0.03, "tension": 100, "feed": 1.5}
    c = kata.Character().with_part("form", kata.Part([[0, 0, -1], [1, 0, -1], [0, 1, -1]], [[0, 1, 2]]))
    e = kata.garment_drape(c, "dress", d)
    rest = e.part("dress").positions
    cache, _ = kata.garment_motion(
        e, "dress", "form", [{"name": "still"}], {"backend": backend, "substeps": 3, "self_gap": None}
    )
    np.testing.assert_array_equal(cache[:, 21:42], cache[:, 42:63])
    np.testing.assert_array_equal(cache[1, 21:42], rest[21:42])
    assert cache[1, -1, 1] < rest[-1, 1]
    thick = kata.garment_edit(e, "dress", {"patch": {"thickness": 0.001}})
    with pytest.raises(ValueError, match="thickness"):
        kata.garment_motion(thick, "dress", "form", [{"name": "still"}], {})


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_release_opens_bottom_of_pressed_returns(backend: str) -> None:
    pleat = {"kind": "knife", "count": 2, "stitch": 0.02, "press": 0.0004, "spacing": 0.002}
    cut = {**panel(), "rest": [0.31, 0.1], "resolution": [16, 31], "pleat": pleat}
    d = {
        "panels": {"x": cut},
        "interfaces": {"head": edge("x", "top")},
        "pins": ["head"],
        "solve": {"backend": backend, "steps": 25, "self_gap": 0.0004},
    }
    e = kata.garment_drape(kata.Character(), "skirt", d)
    patch = {"panels": {"x": {"pleat": {"release": [0.02, 0.06]}}}}
    released = kata.garment_edit(e, "skirt", {"patch": patch})
    x, y = [c.part("skirt").positions.reshape(16, 31, 3) for c in (e, released)]
    np.testing.assert_array_equal(x[0], y[0])
    assert np.linalg.norm(y[-1] - x[-1]) > np.linalg.norm(y[1] - x[1])
    stack = released.receipt["fit"]["panels"]["x"]["stack"]
    assert stack["samples"] > 0
    assert stack["min_gap_m"] > 0
    assert stack["reversed"] == 0
    assert not kata.garment_review(released, "skirt", {})["frames"][0]["crossings"]
    with pytest.raises(ValueError, match="release"):
        kata.garment_edit(e, "skirt", {"patch": {"panels": {"x": {"pleat": {"release": [0.1, 0.05]}}}}})


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_layers_share_swept_contact_and_report_render_ranges(backend: str) -> None:
    form = kata.Part([[0, 0, -1], [1, 0, -1], [0, 1, -1]], [[0, 1, 2]])
    c = kata.Character().with_part("form", form)
    pattern = {"panels": {"sheet": {**panel(), "resolution": [2, 2]}}, "solve": {"steps": 0}}
    e = kata.garment_drape(c, "lining", pattern)
    p = e.part("lining")
    motion = kata.Morph([[0, 0, -0.008]] * 4)
    shell = kata.Part(p.positions + np.array([0, 0, 0.004]), p.indices, morphs={"press": motion})
    c = e.with_part("outer", shell)
    pose = {"name": "down", "morphs": [{"part": "outer", "morph": "press", "weight": 1}]}
    settings = {"backend": backend, "pins": list(range(4)), "substeps": 8, "gravity": [0, 0, 0], "self_gap": 0.001}
    x, report = kata.garment_motion(c, "outer", "form", [pose], settings, layers=["lining"])
    assert report["rows"] == {"outer": [0, 4], "lining": [4, 8]}
    assert report["self_lower_bound_m"] >= 0.0005
    np.testing.assert_allclose(x[-1, :4, 2], -0.004, atol=1e-7)
    assert x[-1, 4:, 2].max() <= -0.0045
    with pytest.raises(ValueError, match="distinct"):
        kata.garment_motion(c, "outer", "form", [pose], settings, layers=["outer"])


def test_revise_fit_rewinds_import_and_preserves_point_edit(tmp_path: Path) -> None:
    face = [[0, 1, 2]]
    surface = kata.Part([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], face)
    cloth = kata.Part([[0, 0, 0.1], [0.1, 0, 0.1], [0, 0.1, 0.1]], face)
    c = kata.Character().with_part("one", surface).with_part("two", surface).with_part("cloth", cloth)

    def config(body: str, shift: float) -> dict[str, Any]:
        return {
            "body": {"part": body, "side": "normal"},
            "align": [[{"point": [0, 0, 0]}, {"point": [shift, 0, 0]}]],
            "solve": {"steps": 0},
        }

    fitted = kata.garment_fit(c, "cloth", config("one", 0.02))
    part = fitted.part("cloth")
    moved = part.positions.copy()
    moved[1, 1] += 0.01
    path = tmp_path / "edited.glb"
    fitted.with_part("cloth", part.replace(positions=moved)).save(path)
    saved = kata.load(path)[0]
    base, fit, edit = kata.recipe(saved, "cloth")["steps"]
    assert base["kept"]
    assert edit["op"] == "edit@1"
    assert fit["op"] == "garment_fit@1"
    assert fit["reads"] == ["one"]
    assert set(fit["params"]) == {"path", "fit"}
    patch = {"fit": config("two", 0.05)}
    preview = kata.revise(saved, "cloth", fit["step"], patch, dry_run="exact")
    assert not kata.diff(preview, saved).changed
    revised = kata.revise(saved, "cloth", fit["step"], patch)
    assert revised.receipt["replay"] == preview.receipt["replay"]
    assert revised.receipt["replay"]["notes"][f"cloth:{edit['step']}"]["applied"] == 1
    assert revised.relations["attachments"] == [{"part": "cloth", "surface": "two"}]
    assert kata.recipe(revised, "one")["read_by"] == []
    np.testing.assert_allclose(revised.part("cloth").positions, moved + np.array([0.03, 0, 0]), atol=1e-7)


def test_revise_drivers_replays_panels_and_alignment() -> None:
    pattern = {"panels": {"piece": {**panel(), "resolution": [2, 2]}}, "solve": {"steps": 0}}
    plane = kata.Part([[-1, -1, -1], [1, -1, -1], [0, 1, -1]], [[0, 1, 2]])
    c = kata.Character().with_part("form", plane)
    guide = kata.garment_drape(c, "guide", pattern)
    cloth = kata.garment_drape(guide, "cloth", {**pattern, "contacts": [{"part": "form"}]})
    fit = {
        "body": {"part": "form"},
        "align": [[{"region": ["cloth", "piece"]}, {"mix": [[{"region": ["guide", "piece"]}, 1]]}]],
        "solve": {"steps": 0},
    }
    fitted = kata.garment_fit(cloth, "cloth", fit)
    drape, alignment = kata.recipe(fitted, "cloth")["steps"]
    assert drape["reads"] == ["form"]
    assert not drape["kept"]
    assert alignment["reads"] == ["form", "guide"]
    patch = {"pattern": {"panels": {"piece": {"rows": panel(0.02)["rows"]}}}}
    updated = kata.revise(fitted, "guide", "garment_drape#0", patch)
    assert updated.receipt["replay"]["rebuilt"] == [
        "guide:garment_drape#0",
        "cloth:garment_drape#0",
        "cloth:garment_fit#1",
    ]
    np.testing.assert_allclose(updated.part("cloth").positions[:, 2], 0.02, atol=1e-7)

    frozen = kata.revise(fitted, "cloth", alignment["step"], freeze=True)
    revised = kata.revise(frozen, "cloth", drape["step"], patch)
    assert revised.relations == fitted.relations
    np.testing.assert_array_equal(revised.part("cloth").positions, fitted.part("cloth").positions)


def test_unchanged_fit_preserves_attachment_order() -> None:
    surface = kata.Part([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [[0, 1, 2]])
    c = kata.Character().with_part("form", surface)
    fit = {"body": {"part": "form"}, "solve": {"steps": 0}}
    for path in ("lining", "shell"):
        c = kata.garment_fit(c.with_part(path, surface), path, fit).value
    again = kata.revise(c, "lining", "garment_fit#1", {})
    assert not kata.diff(again, c).changed
