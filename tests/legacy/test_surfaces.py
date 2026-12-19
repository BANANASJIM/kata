from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.conftest import sample
from tests.legacy.helpers import anchored, unchanged


def contacts(character: kata.Character, path: str, *rules: dict[str, Any]) -> list[dict[str, Any]]:
    """How a part sits against others, as surface_settle finds it before moving anything."""
    rows: list[dict[str, Any]] = kata.surface_settle(
        character, path, {"solve": {"iterations": 0, "contacts": list(rules)}}
    ).receipt["before"]["contacts"]
    return rows


def test_slice_open_mesh_multiple_hits_and_region() -> None:
    plane = {"origin": [0.025, 1.55, -1], "normal": [0, 2, 0], "rays": [[0, 0, 1], [0, 0, -1]]}
    c = sample()
    cut = kata.surface_section(c, "body", plane)
    assert cut["radii"] == [[1], []]
    assert [s["face"] for s in cut["segments"]] == [0, 1]
    part = c.part("body")
    c = c.with_part("body", part.replace(regions={"lower": [0]}))
    assert len(kata.surface_section(c, "body", {**plane, "region": "lower"})["segments"]) == 1
    with pytest.raises(ValueError, match="ray 0"):
        kata.surface_section(c, "body", {**plane, "rays": [[0, 1, 0]]})


def test_swept_sheet_curvature_taper_and_flow() -> None:
    guide = {
        "points": [[0, 1, 0], [0, 0.5, 0], [0, 0, 0]],
        "width": [0.4, 0.2, 0],
        "thickness": [0.1, 0.08, 0],
        "section": [[-1, 0], [-0.2, 1], [1, -0.2]],
    }
    result = kata.hair_cards(sample(), "hair.sheet", {"head": "head", "guides": {"front": guide}})
    sheet = result.part("hair.sheet")
    assert len(sheet.indices) == 6
    assert sheet.normals is not None
    np.testing.assert_allclose(np.linalg.norm(sheet.normals, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(sheet.positions[:3], [[-0.2, 1, 0], [-0.04, 1, 0.05], [0.2, 1, -0.01]])
    np.testing.assert_array_equal(sheet.attributes["_HAIR_FLOW"], [[0, 1]] * 9)


def joined() -> dict[str, Any]:
    front = [[[x, y, 0.01] for x in [0, 0.04]] for y in [1.6, 1.55, 1.5]]
    side = [[[x, y, 0.01] for x in [0.06, 0.1]] for y in [1.6, 1.55, 1.5]]
    return {
        "body": "body",
        "panels": {"a": {"rows": front}, "b": {"rows": side}},
        "seams": [[{"panel": "a", "edge": "right"}, {"panel": "b", "edge": "left"}]],
        "thickness": 0.003,
        "layer": 1,
    }


def test_seam_survives_transfer_and_anchors_hold_it_on_the_body(tmp_path: Path) -> None:
    c = sample()
    pattern = joined()
    edit = kata.surface_panels(c, "vest", pattern)
    vest = edit.part("vest")
    assert vest.uvs is not None
    assert vest.layer == 1
    assert edit.receipt["charts"]["b"] == {"start": 6, "rows": 3, "columns": 2}
    assert len(vest.regions["rim"]) == 16
    assert len(vest.regions["lining"]) == 8
    assert len(vest.positions) == 24
    assert vest.uvs[1, 0] == 1
    assert vest.uvs[6, 0] == 0
    np.testing.assert_allclose(vest.positions[[1, 6]], [[0.05, 1.6, 0.01]] * 2)
    assert unchanged(kata.diff(edit, kata.surface_panels(c, "vest", vest.recipe[-1]["params"]["pattern"])))
    dest = tmp_path / "vest.glb"
    edit.value.save(dest)
    assert unchanged(kata.diff(edit, kata.load(dest)[0]))
    next_body = edit.part("body").replace(positions=edit.part("body").positions + np.array([0, 0, 0.03]))
    np.testing.assert_allclose(anchored(vest, next_body), vest.positions + np.array([0, 0, 0.03]), atol=1e-6)
    pattern["seams"][0][0]["range"] = [0, 1]
    with pytest.raises(ValueError, match="seam 0"):
        kata.surface_panels(c, "vest", pattern)


@pytest.mark.gpu
def test_partial_seam_split_tip_skin_and_custom_uv() -> None:
    pattern = joined()
    pattern["seams"][0] = [
        {"edge": "right", "panel": "a", "range": [0, 1]},
        {"edge": "left", "panel": "b", "range": [0, 1]},
    ]
    pattern.update(thickness=0, flow_attribute="_HAIR_FLOW", blend={"target": "spine", "amount": [0] * 6 + [1] * 6})
    pattern["panels"]["a"]["uvs"] = [[v, u] for v in [0, 0.2, 1] for u in [0, 1]]
    edit = kata.surface_panels(sample(), "hair", pattern)
    hair = edit.part("hair")
    np.testing.assert_array_equal(hair.attributes["_HAIR_FLOW"][:6], [[1, 0]] * 6)
    turn = {"name": "turn", "joints": {"head": {"axis": [0, 1, 0], "degrees": 45}}}
    pos = kata.evaluate(kata.pose(edit, turn))["hair"]
    np.testing.assert_array_equal(pos[[1, 3]], pos[[6, 8]])
    assert not np.array_equal(pos[5], pos[10])


def test_band_surface_offset_and_arc_resampling() -> None:
    band = {"points": [[0.05, 1.58, 0.03], [0.05, 1.52, 0.02]], "width": [0.08, 0.04], "offset": 0.004}
    rows = [[[0, 1, 0], [0.01, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]
    panels = {"trim": {"band": band, "columns": 3}, "lapel": {"rows": rows, "columns": 3}}
    edit = kata.surface_panels(sample(), "coat", {"panels": panels, "body": "body"})
    coat = edit.part("coat")
    np.testing.assert_allclose(coat.positions[:6, 0], [0, 0.5, 1] * 2)
    np.testing.assert_allclose(coat.positions[6:, 0], [0.01, 0.05, 0.09, 0.03, 0.05, 0.07], atol=1e-6)
    np.testing.assert_allclose(coat.positions[6:, 2], 0.004)


def test_buried_sheet_and_layer_order_without_crossing() -> None:
    c = sample()
    rows = [[[x, y, -0.01] for x in (0.02, 0.08)] for y in (1.58, 1.52)]
    c = kata.surface_panels(c, "vest", {"panels": {"front": {"rows": rows}}, "body": "body"})
    (unknown,) = contacts(c, "vest", {"part": "body"})
    assert unknown["unknown"] == 6
    assert unknown["worst"] is None
    rule = {"part": "body", "side": "normal", "clearance": 0.003}
    settings = {"solve": {"contacts": [rule], "iterations": 3}}
    edit = kata.surface_settle(c, "vest", settings)
    gap = edit.receipt["before"]["contacts"][0]
    assert gap["crossings"] == 0
    assert gap["below"] == 6
    assert gap["worst"]["gap_m"] == pytest.approx(-0.01)
    assert edit.receipt["after"]["contacts"][0]["worst"]["gap_m"] == pytest.approx(0.003)
    np.testing.assert_allclose(edit.part("vest").positions[:, 2], 0.003, atol=1e-7)
    np.testing.assert_allclose(edit.part("vest").attributes["_OFFSET"][:, 2], 0.003, atol=1e-7)
    pinned = kata.surface_settle(c, "vest", {"solve": {"contacts": [rule], "iterations": 3, "mobility": 0}})
    assert pinned.receipt.warnings
    assert unchanged(kata.diff(c, pinned))
    assert contacts(edit, "body", {"part": "vest", "side": "normal"})[0]["below"] == 6


@pytest.mark.gpu
def test_corrective_is_measured_after_lbs_and_round_trip(tmp_path: Path) -> None:
    c = sample()
    skeleton = c.skeleton
    assert skeleton is not None
    c = c.with_skeleton(skeleton.replace(inverse_binds=np.linalg.inv(kata.world_matrices(c))))
    c = c.with_part("body", c.part("body").replace(joints=[[0] * 4] * 4))
    panel = {"rows": [[[x, y, 0.005] for x in (0.02, 0.08)] for y in (1.58, 1.52)]}
    c = kata.surface_panels(
        c, "scarf", {"panels": {"knot": panel}, "body": "body", "blend": {"target": "head", "amount": 0.75}}
    )
    turn = {"name": "turn", "joints": {"head": {"axis": [0, 1, 0], "degrees": 45}}}
    rule = {"part": "body", "side": "normal", "clearance": 0.002}
    still = kata.surface_settle(c, "scarf", {"solve": {"iterations": 0, "contacts": [rule]}})
    assert still.receipt["before"]["strain"]["max"] < 1e-6
    strain = 1 - np.hypot(0.25 + 0.75 / np.sqrt(2), 0.75 / np.sqrt(2))
    settings = {"pose": turn, "morph": "free", "solve": {"contacts": [rule], "iterations": 2, "stretch": 0}}
    edit = kata.surface_settle(c, "scarf", settings)
    assert edit.receipt["before"]["contacts"][0]["below"] > 0
    assert edit.receipt["before"]["strain"]["max"] == pytest.approx(strain, abs=1e-6)
    np.testing.assert_array_equal(c.part("scarf").positions, edit.part("scarf").positions)
    assert edit.receipt["after"]["contacts"][0]["worst"]["gap_m"] == pytest.approx(0.002, abs=1e-7)
    dest = tmp_path / "out.glb"
    edit.value.save(dest)
    actual = kata.evaluate(kata.pose(kata.load(dest)[0], edit.receipt["pose"]))["scarf"]
    np.testing.assert_allclose(actual[:, 2], 0.002, atol=1e-7)


def test_seeded_solve_reports_principal_strain_and_respects_pins() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    c = kata.Character().with_part("patch", kata.Part(points, [[0, 1, 2]]))
    initial = np.array([[1, 0, 1], [2, 0, 0], [1, 1, 0]], dtype=np.float32)
    solve = {"initial": initial.tolist(), "mobility": [0, 1, 1], "contacts": [], "iterations": 0}
    seed = kata.surface_settle(c, "patch", {"solve": solve})
    expected = initial.copy()
    expected[0] = 0
    np.testing.assert_array_equal(seed.part("patch").positions, expected)
    singular = np.linalg.svd(expected[1:], compute_uv=False)
    peak = float(np.max(abs(singular - 1)))
    assert seed.receipt["after"]["strain"]["max"] == pytest.approx(peak)
    out = kata.surface_settle(c, "patch", {"solve": {**solve, "iterations": 15}})
    assert out.receipt["after"]["strain"]["max"] < peak / 10
    np.testing.assert_array_equal(out.part("patch").positions[0], points[0])
    with pytest.raises(ValueError, match="initial needs 3"):
        kata.surface_settle(c, "patch", {"solve": {**solve, "initial": []}})
    with pytest.raises(ValueError, match="pose and morph"):
        kata.surface_settle(c, "patch", {"solve": solve, "morph": "bend"})


def test_closed_containment_and_reach() -> None:
    box = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    tab = kata.Part([[0.1, 0.1, 0.05], [0.2, 0.1, 0.05], [0.1, 0.2, 0.05]], [[0, 1, 2]])
    c = kata.Character().with_part("body", box).with_part("tab", tab)
    rules: list[dict[str, Any]] = [
        {"part": "body"},
        {"part": "body", "reach": 0.01},
        {"part": "body", "side": "reverse"},
    ]
    full, near, back = contacts(c, "tab", *rules)
    assert full["crossings"] == 0
    assert full["below"] == 4
    assert full["worst"]["gap_m"] == pytest.approx(-0.05)
    assert near["excluded"] == 4
    assert near["worst"] is None
    assert back["below"] == 0


def test_resampling_a_panel_cannot_move_a_hand_edit_onto_another_panel(tmp_path: Path) -> None:
    vest = kata.surface_panels(sample(), "vest", joined())
    part = vest.part("vest")
    points = part.positions.copy()
    points[9, 2] += 0.002
    file = tmp_path / "vest.glb"
    vest.with_part("vest", part.replace(positions=points)).save(file)
    hand, _ = kata.load(file)
    change = {"pattern": {"panels": {"a": {"columns": 4}}}}
    step = "surface_panels#0"
    dense = kata.revise(hand, "vest", step, change)
    assert dense.receipt["orphans"] == 1
    plain = kata.revise(vest, "vest", step, change)
    np.testing.assert_array_equal(dense.part("vest").positions, plain.part("vest").positions)
    dense.save(file)
    restored = kata.revise(kata.load(file)[0], "vest", step, {"pattern": {"panels": {"a": {"columns": 2}}}})
    assert restored.receipt["orphans"] == 0
    np.testing.assert_array_equal(restored.part("vest").positions, points)


def test_frozen_panel_rows_cannot_be_reused_after_resampling(tmp_path: Path) -> None:
    vest = kata.surface_panels(sample(), "vest", joined())
    step = "surface_panels#0"
    point = int(vest.part("vest").point_ids[9])
    file = tmp_path / "frozen.glb"
    kata.revise(vest, "vest", step, freeze={"ids": [point]}).save(file)
    frozen, _ = kata.load(file)
    change = {"pattern": {"panels": {"a": {"columns": 4}}}}
    with pytest.raises(kata.KataError, match=r"vest:surface_panels#0.*topology.*freeze=False"):
        kata.revise(frozen, "vest", step, change)
    thawed = kata.revise(frozen, "vest", step, change, freeze=False)
    plain = kata.revise(vest, "vest", step, change)
    np.testing.assert_array_equal(thawed.part("vest").positions, plain.part("vest").positions)


FIN_PATH = "cloth.fin"


def wide_source() -> kata.Character:
    count = 9
    skeleton = kata.Skeleton(
        ["root", *(f"fin{i}" for i in range(1, count))],
        [-1, *([0] * (count - 1))],
        np.zeros((count, 3)),
        np.tile([0, 0, 0, 1], (count, 1)),
        np.ones((count, 3)),
        np.tile(np.eye(4), (count, 1, 1)),
    )
    part = kata.Part(
        [[0.1, 0, 0], [0.12, 0, 0], [0.1, 0.03, 0]],
        [[0, 1, 2]],
        point_ids=[18, 32, 41],
    )
    return (
        kata.Character()
        .with_skeleton(skeleton)
        .with_part(
            FIN_PATH, part.replace(joints=np.tile(np.arange(5), (3, 1)), weights=[[0.3, 0.25, 0.2, 0.15, 0.1]] * 3)
        )
    )


def test_subdivision_and_garment_keep_full_source_influences() -> None:
    c = wide_source()
    subd, _ = kata.subd_evaluate(c.part(FIN_PATH), 1)
    rows = [[[x, y, 0.008] for x in [0.101, 0.108]] for y in [0.002, 0.01]]
    shell = kata.surface_panels(c, "sheet", {"body": FIN_PATH, "layer": 1, "panels": {"sheet": {"rows": rows}}})
    for part in (subd, shell.part("sheet")):
        assert part.weights is not None
        assert part.weights.shape[1] == 5
        np.testing.assert_allclose(part.weights[:, 4], 0.1, atol=1e-5)
    assert shell.receipt["skin"]["dropped"] == 0
