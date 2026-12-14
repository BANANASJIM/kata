import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import PNG_MAGIC, unchanged

PATH = "hair.bob"
SCALP = {"center": [0, 0, 0], "radii": [0.1, 0.12, 0.09]}
FAN = {"count": 8, "split": 0.2, "hem": -0.6}


def pair() -> dict[str, Any]:
    def edge(x: float) -> list[list[float]]:
        return [[x, 1, 0], [0.1 * x, 0.09, 0.07], [0.1 * x, 0.04, 0.09], [0.09 * x, 0, 0.08]]

    return {
        "scalp": SCALP,
        "columns": 5,
        "steps": 3,
        "locks": {
            "sweep": {"left": edge(-0.6), "right": edge(0), "tip": [0.01, -0.04, 0.08]},
            "inner": {"left": edge(0.1), "right": edge(0.5), "tip": [-0.01, -0.05, 0.06]},
        },
        "forks": [["sweep", "inner", 2]],
    }


def style(c: kata.Character) -> dict[str, Any]:
    src = c.part(PATH).recipe
    assert src
    assert src["op"] == "hair_layout"
    result: dict[str, Any] = src["params"]["style"]
    return result


def test_fork_edits_replay_and_only_resample_dependencies(tmp_path: Path) -> None:
    base = kata.Character()
    draft = kata.hair_layout(base, PATH, pair())
    before = draft.part(PATH).positions.reshape(2, 13, 5, 3)
    np.testing.assert_array_equal(before[1, :7, -1], before[0, :7, 0])
    assert not np.array_equal(before[1, 7, -1], before[0, 7, 0])
    edit = {"id": "sweep", "set": {"tip": [-0.02, -0.01, 0.09]}}
    after = kata.hair_edit(draft, PATH, {"edits": [edit]})
    assert after.receipt["rebuilt"] == ["sweep"]
    np.testing.assert_array_equal(before[0], after.part(PATH).positions[:65].reshape(13, 5, 3))
    np.testing.assert_allclose(after.part(PATH).positions[-5:], [[-0.02, -0.01, 0.09]] * 5)
    assert unchanged(kata.diff(after, kata.hair_edit(after, PATH, {"edits": [edit]})))
    after.save(tmp_path / "edit.glb")
    loaded, _ = kata.load(tmp_path / "edit.glb")
    assert unchanged(kata.diff(after, loaded))
    moves = [
        {"id": "inner", "range": [1, 2], "delta": {"left": [0.005, 0, 0]}},
        {"id": "sweep", "range": [3, 3], "set": {"width": 0.025, "depth": 0.11}, "delta": {"depth": -0.01}},
        {"id": "sweep", "range": [0, 0], "set": {"left": [-0.7, 1, 0]}},
    ]
    hair = kata.hair_edit(loaded, PATH, {"edits": moves})
    assert hair.receipt["rebuilt"] == ["inner", "sweep"]
    points = hair.part(PATH).positions.reshape(2, 13, 5, 3)
    np.testing.assert_allclose(points[1, 0, 0], [-0.07, 0.12, 0])
    np.testing.assert_array_equal(points[1, :7, -1], points[0, :7, 0])
    np.testing.assert_allclose(points[1, [3, 6], -1, 0], 0.005)
    np.testing.assert_allclose(points[1, 9, [0, -1], 2], 0.1)
    assert np.linalg.norm(points[1, 9, -1] - points[1, 9, 0]) == pytest.approx(0.025)
    assert unchanged(kata.diff(hair, kata.hair_layout(base, PATH, style(hair))))


def test_frozen_lock_pins_both_neighbours_during_relayout() -> None:
    hair = kata.hair_layout(kata.Character(), PATH, {"scalp": SCALP, "fan": FAN})
    frozen = kata.hair_edit(hair, PATH, {"edits": [{"id": "fan.0", "freeze": True}]})
    relaid = kata.hair_edit(frozen, PATH, {"relayout": {"fan": {**FAN, "sweep": 10, "hem": [-0.7] * 8}}})
    assert relaid.receipt["rebuilt"] == [f"fan.{i}" for i in range(1, 8)]
    assert style(frozen)["locks"]["fan.0"] == style(relaid)["locks"]["fan.0"]
    grid = relaid.part(PATH).positions.reshape(8, 25, 7, 3)
    np.testing.assert_array_equal(grid[0], hair.part(PATH).positions[:175].reshape(25, 7, 3))
    np.testing.assert_array_equal(grid[:, :17, -1], np.roll(grid[:, :17, 0], -1, axis=0))
    assert len(np.unique(grid[:, 0].reshape(-1, 3), axis=0)) == 1
    assert unchanged(kata.diff(relaid, kata.hair_layout(kata.Character(), PATH, style(relaid))))


def test_lock_region_freeze_covers_both_walls_and_collapsed_tips_after_reload(tmp_path: Path) -> None:
    spec = pair()
    spec["locks"]["sweep"]["thickness"] = 0.002
    hair = kata.hair_layout(kata.Character(), PATH, spec)
    start = hair.receipt["charts"]["sweep"]["start"]
    before = hair.part(PATH).positions
    step = "hair_layout#0"
    lock = {"region": "sweep"}
    file = tmp_path / "hair.glb"
    kata.revise(hair, PATH, step, freeze=lock).save(file)
    frozen, _ = kata.load(file)
    tips = {"sweep": {"tip": [0, -0.02, 0.05]}, "inner": {"tip": [0, -0.03, 0.04]}}
    revise = kata.revise(frozen, PATH, step, {"style": {"locks": tips}})
    edit = kata.hair_edit(frozen, PATH, {"edits": [{"id": name, "set": v} for name, v in tips.items()]})
    for changed in (revise, edit):
        assert kata.recipe(changed, PATH)["steps"][0]["freeze"] == lock
        assert changed.receipt["replay"]["notes"][f"{PATH}:{step}"]["frozen"]["held"] == len(before) - start
        held = next(c for c in changed.receipt["checks"] if c["name"] == "frozen points")
        assert held["step"] == f"{PATH}:{step}"
        assert held["status"] == "pass"
        assert held["requested"] == held["actual"] == len(before) - start
        positions = changed.part(PATH).positions
        np.testing.assert_array_equal(positions[start:], before[start:])
        np.testing.assert_allclose(positions[start - 1], tips["inner"]["tip"])
    move = {"id": "inner", "delta": {"left": [0.003, 0, 0]}}
    split = kata.hair_edit(frozen, PATH, {"edits": [move]})
    rows = 1 + spec["forks"][0][2] * spec["steps"]
    charts = split.part(PATH).positions.reshape(3, -1, spec["columns"], 3)
    gap = np.linalg.norm(charts[1, :rows, -1] - charts[0, :rows, 0], axis=1).max()
    assert gap > 0
    assert split.receipt["replay"]["notes"][f"{PATH}:{step}"]["frozen"]["seam_m"] == pytest.approx(gap)
    jump = next(r for r in split.receipt["effects"] if r["name"] == "freeze boundary jump")
    assert jump["unit"] == "mm"
    assert jump["actual"] == pytest.approx(gap * 1000)
    edit.save(file)
    loaded, _ = kata.load(file)
    thawed = kata.revise(loaded, PATH, step, freeze=False)
    np.testing.assert_allclose(thawed.part(PATH).positions[-1], tips["sweep"]["tip"])


def test_partial_relayout_with_new_row_count_and_locked_neighbour() -> None:
    base = kata.Character()
    first = kata.hair_layout(base, PATH, pair())
    pinned = kata.hair_edit(first, PATH, {"edits": [{"id": "sweep", "freeze": True}]})
    assert pinned.receipt["rebuilt"] == []
    proposal = pair()["locks"]
    proposal["sweep"]["tip"] = [0, 0, 0]
    inner = proposal["inner"]
    inner.update(frozen=True, tip=[0, -0.06, 0.08])
    for edge in ["left", "right"]:
        inner[edge].pop()
    changed = kata.hair_edit(pinned, PATH, {"relayout": {"locks": proposal}})
    assert changed.receipt["rebuilt"] == ["inner"]
    np.testing.assert_array_equal(first.part(PATH).positions[65:], changed.part(PATH).positions[50:])
    assert unchanged(kata.diff(changed, kata.hair_layout(base, PATH, style(changed))))
    partial = kata.hair_edit(first, PATH, {"relayout": {"locks": {"inner": inner}}})
    np.testing.assert_array_equal(partial.part(PATH).positions, changed.part(PATH).positions)
    released = kata.hair_edit(
        changed, PATH, {"edits": [{"id": "sweep", "freeze": False}], "relayout": {"locks": proposal}}
    )
    assert released.receipt["rebuilt"] == ["sweep"]


def test_default_review_targets_hair_without_a_rig() -> None:
    bare = kata.Character().with_part("base", kata.Part([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [[0, 1, 2]]))
    first = kata.hair_layout(bare, PATH, pair())
    _, ids = kata.hair_review(first, PATH, bare, mode="ids", size=[160, 160])
    assert ids["colors"].keys() == {"inner", "sweep"}
    assert ids["views"][0]["locks"]["sweep"] > 0
    tilt = kata.hair_edit(first, PATH, {"edits": [{"id": "sweep", "delta": {"tilt": 45}}]})
    assert tilt.receipt["rebuilt"] == []
    assert not np.array_equal(
        tilt.part(PATH).attributes["_HAIR_HIGHLIGHT"], first.part(PATH).attributes["_HAIR_HIGHLIGHT"]
    )


def test_uv_arc_seam_normal_highlight_ridge_and_head_space() -> None:
    c = sample()
    sk = c.skeleton
    assert sk
    c = c.with_skeleton(sk.replace(inverse_binds=np.linalg.inv(kata.world_matrices(c))))
    spec = pair()
    spec["locks"]["inner"].update(uv=[0, 0.9, 0.5, 0.1], bulge=0)
    hair = kata.hair_layout(c, PATH, {**spec, "head": "head"})
    lock = hair.part(PATH)
    assert lock.uvs is not None
    assert lock.normals is not None
    normals = lock.normals.reshape(2, 13, 5, 3)
    np.testing.assert_array_equal(normals[1, :7, -1], normals[0, :7, 0])
    np.testing.assert_allclose(np.linalg.norm(lock.normals, axis=1), 1, atol=1e-6)
    axis = lock.attributes["_HAIR_HIGHLIGHT"]
    np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.sum(lock.normals * axis, axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(lock.attributes["_HAIR_FLOW"][:65], [[0, -1]] * 65)
    np.testing.assert_allclose(lock.positions[64], [-0.01, 1.55, 0.06])
    spine = lock.positions[2:65:5]
    arc = np.r_[0, np.linalg.norm(np.diff(spine, axis=0), axis=1).cumsum()]
    np.testing.assert_allclose(lock.uvs[2:65:5, 1], 0.9 - 0.8 * arc / arc[-1], atol=1e-6)
    changes = [{"id": "inner", "range": [2, 2], "set": {"ridge": [0, 0, 0.003], "tilt": 90}}]
    edited = kata.hair_edit(hair, PATH, {"edits": changes}).part(PATH)
    np.testing.assert_allclose(edited.positions[32] - spine[6], [0, 0, 0.003], atol=1e-7)
    assert abs(axis[32] @ edited.attributes["_HAIR_HIGHLIGHT"][32]) < 0.05
    turn = {"name": "turn", "joints": {"head": {"axis": [0, 1, 0], "degrees": 90}}}
    np.testing.assert_allclose(kata.evaluate(kata.pose(hair, turn))[PATH][64], [0.06, 1.55, 0.01], atol=1e-6)


def test_cli_and_review(tmp_path: Path, sample_glb: Path, cli_json: Callable[..., Any]) -> None:
    path = f"--path={PATH}"
    first = tmp_path / "first.glb"
    last = tmp_path / "last.glb"
    batch = {"edits": [{"id": "inner", "delta": {"tip": [0, -0.02, 0]}}]}
    (tmp_path / "style").write_text(json.dumps(pair()))
    (tmp_path / "batch").write_text(json.dumps(batch))
    cli_json("hair", "layout", sample_glb, first, path, f"--style={tmp_path}/style")
    cli_json("hair", "edit", first, last, path, f"--batch={tmp_path}/batch")
    before = kata.hair_layout(sample(), PATH, pair())
    after = kata.hair_edit(before, PATH, batch)
    assert unchanged(kata.diff(after, kata.load(last)[0]))
    views: list[str | dict[str, Any]] = [
        {"base": "front", "target": {"point": {"at": [0, 0, 0], "radius": 0.12}}},
        "yaw_p30",
    ]
    features = {"sweep": ["sweep"]}
    images = set()
    for mode in ["color", "clay", "ids", "flow"]:
        png, report = kata.hair_review(after, PATH, before, mode=mode, views=views, size=(160, 180), features=features)
        images.add(png)
        assert png.startswith(PNG_MAGIC)
        assert struct.unpack(">II", png[16:24]) == (320, 360)
        front = report["views"][0]
        assert front["locks"]["sweep"] == front["features"]["sweep"] > 0
        assert front["reference"]["sweep"] > 0
    assert len(images) >= 3
    out = tmp_path / "out.png"
    result = cli_json(
        "hair",
        "review",
        last,
        out,
        path,
        f"--reference={first}",
        "--mode=flow",
        f"--views={json.dumps(views)}",
        "--size=[160,180]",
        f"--features={json.dumps(features)}",
    )
    assert result == report
    assert out.read_bytes() == png


def test_actionable_errors_and_atomic_edits() -> None:
    c = sample()
    with pytest.raises(ValueError, match="hair_layout"):
        kata.hair_edit(c, "hair.bangs", {})
    with pytest.raises(ValueError, match=r"sweep.*fork"):
        kata.hair_layout(c, PATH, {**pair(), "forks": [["sweep", "inner", 4]]})
    hair = kata.hair_layout(c, PATH, pair())
    with pytest.raises(ValueError, match="no lock typo"):
        kata.hair_edit(hair, PATH, {"edits": [{"id": "inner", "freeze": True}, {"id": "typo"}]})
    assert not style(hair)["locks"]["inner"]["frozen"]
    with pytest.raises(ValueError, match="range"):
        kata.hair_edit(hair, PATH, {"edits": [{"id": "inner", "range": [0, 8], "delta": {"left": [0, 0, 0]}}]})


def test_masses_expand_in_scalp_space_and_yield_to_panel_edits() -> None:
    base = kata.Character()
    stroke = [[0, 1, 0, 0.4], [0, 0, 0, 1.2], [0, -1, 0, 0.5]]
    wave = {"stroke": stroke, "tip": [1, -1, 0], "roll": [0, 90, 0]}
    accent = {"stroke": [[0, 1, 0, 0.2]], "tip": [0, 0, 0]}
    masses = {"mid.wave": wave, "accent": accent}
    draft = kata.hair_layout(base, PATH, {"scalp": SCALP, "masses": masses})
    controls = style(draft)
    assert "masses" not in controls
    lock = controls["locks"]["mid.wave"]
    np.testing.assert_allclose(lock["right"][0], [0.2, 1, 0])
    np.testing.assert_allclose(lock["right"][1], [0, 0, 0.054], atol=1e-8)
    np.testing.assert_allclose(lock["tip"], [0.1, -0.12, 0])
    explicit = {**controls, "masses": {"mid.wave": accent}}
    assert unchanged(kata.diff(draft, kata.hair_layout(base, PATH, explicit)))
    moves = [{"id": "accent", "delta": {"left": [0, 0, 0.2]}, "range": [0, 0], "freeze": True}]
    pinned = kata.hair_edit(draft, PATH, {"edits": moves})
    new = kata.hair_edit(pinned, PATH, {"relayout": {"masses": {"mid.wave": accent, "accent": wave}}})
    assert new.receipt["rebuilt"] == ["mid.wave"]
    assert style(new)["locks"]["accent"] == style(pinned)["locks"]["accent"]
    assert unchanged(kata.diff(new, kata.hair_layout(base, PATH, style(new))))
    with pytest.raises(ValueError, match=r"mid.wave.*roll"):
        kata.hair_edit(new, PATH, {"relayout": {"masses": {"mid.wave": {**wave, "roll": [0]}}}})


def test_cut_and_inner_wall_preserve_front_forks_and_lock_ids(tmp_path: Path) -> None:
    base = kata.Character()
    spec = pair()
    span = [0.012, 0.002, -0.004]
    spec["locks"]["sweep"].update(tip_span=span, bulge=0)
    original = kata.hair_layout(base, PATH, spec)
    edit = {"id": "sweep", "set": {"thickness": 0.002}}
    hair = kata.hair_edit(original, PATH, {"edits": [edit]})
    assert hair.receipt["rebuilt"] == ["sweep"]
    assert hair.receipt["inner"] == {"sweep": {"start": 130, "rows": 13, "columns": 5}}
    p = hair.part(PATH)
    np.testing.assert_array_equal(p.positions[:130], original.part(PATH).positions)
    assert p.uvs is not None
    np.testing.assert_array_equal(p.uvs[65:130], p.uvs[130:])
    grids = p.positions.reshape(3, 13, 5, 3)
    outer, inner = grids[1:]
    np.testing.assert_array_equal(inner[:, [0, -1]], outer[:, [0, -1]])
    np.testing.assert_array_equal(inner[-1], outer[-1])
    np.testing.assert_allclose(outer[-1, -1] - outer[-1, 0], span, atol=1e-8)
    np.testing.assert_allclose(outer[-1, 2], spec["locks"]["sweep"]["tip"])
    np.testing.assert_allclose(np.linalg.norm(inner[6, 2] - outer[6, 2]), 0.002, atol=1e-8)
    assert p.normals is not None
    assert p.normals[97] @ p.normals[162] < -0.95
    assert len(p.regions["sweep"]) == 2 * len(original.part(PATH).regions["sweep"])
    assert sum(map(len, p.regions.values())) == len(p.indices)
    for name in ("_HAIR_FLOW", "_HAIR_HIGHLIGHT"):
        np.testing.assert_allclose(np.linalg.norm(p.attributes[name], axis=1), 1, atol=1e-6)
    hair.save(tmp_path / "cut.glb")
    loaded = kata.load(tmp_path / "cut.glb")[0]
    assert unchanged(kata.diff(hair, loaded))
    move = {"id": "inner", "delta": {"tip_span": span, "thickness": 0.001}}
    two = kata.hair_edit(loaded, PATH, {"edits": [move]})
    assert two.receipt["rebuilt"] == ["inner"]
    assert unchanged(kata.diff(two, kata.hair_layout(base, PATH, style(two))))
    flat = kata.hair_edit(hair, PATH, {"edits": [{"id": "sweep", "delta": {"thickness": -0.002}}]})
    assert unchanged(kata.diff(flat, original))


def test_cut_mass_units_taper_and_diagnostics() -> None:
    mass = {"stroke": [[0, 1, 0, 0.4], [0, 0, 0, 0.02]], "tip": [0, -1, 0], "thickness": 0.003}
    spec = {"scalp": SCALP, "masses": {"bob": {**mass, "tip_span": [0.01, 0, 0]}}}
    hair = kata.hair_layout(kata.Character(), PATH, spec)
    p = hair.part(PATH)
    front, back = p.positions.reshape(2, 9, 7, 3)
    np.testing.assert_allclose(front[-1, -1] - front[-1, 0], [0.001, 0, 0])
    assert (front[0, 3] - back[0, 3])[2] == pytest.approx(0.003)
    assert (front[4, 3] - back[4, 3])[2] == pytest.approx(0.0005)
    with pytest.raises(ValueError, match=r"bob.*thickness"):
        kata.hair_edit(hair, PATH, {"edits": [{"id": "bob", "set": {"thickness": -1}}]})
    with pytest.raises(ValueError, match=r"bob.*columns"):
        kata.hair_layout(kata.Character(), PATH, {**spec, "columns": 2})


def test_review_attributes_reference_feature_pixels_to_visible_locks() -> None:
    hair = kata.hair_layout(kata.Character(), PATH, pair())
    views = [{"base": "front", "target": {"point": {"at": [0, 0.03, 0], "radius": 0.13}}}]
    features = {"one": ["sweep"], "all": [PATH], "missing": ["eye.*"]}
    _, report = kata.hair_review(hair, PATH, hair, views=views, features=features, size=(180, 180))
    view = report["views"][0]
    assert view["reference"]["one"] > 0
    assert view["overlap"]["one"] == {"sweep": view["locks"]["sweep"]}
    assert view["overlap"]["all"] == view["locks"]
    assert view["overlap"]["missing"] == {}
