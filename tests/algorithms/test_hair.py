from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import connect, hair, rig, shape
from kata.core import packing
from kata.core.value import Geometry, Skeleton

SCALP = {"center": [0, 0, 0], "radii": [1, 1, 1]}
FAN = {"count": 3, "split": 0, "hem": -1}
GUIDES = {
    "bang": {"points": [[0, 1, 0], [0, 0, 0]], "width": [0.2, 0.1]},
    "tail": {
        "points": [[1, 1, 0], [1, 0.5, 0], [1, 0, 0]],
        "width": 0.3,
        "thickness": 0.1,
        "twist": [0, 15, 30],
        "sides": 4,
    },
}
MASS = {"stroke": [[0, 1, 0, 0.5], [0, 0, 0, 0.3]], "tip": [0, -1, 0], "thickness": 0.05}


def test_guides_and_live_cards(tmp_path: Path) -> None:
    c = kata.Character(kata.Library(tmp_path)).apply(hair.hair_guides, "guides", guides=GUIDES)
    guides = c["guides"]
    assert isinstance(guides, Geometry)
    assert guides.whole["deliver"] is False
    assert guides.edge["point"].tolist() == [[0, 1], [2, 3], [3, 4]]
    np.testing.assert_allclose(guides.point["hair_width"], [0.2, 0.1, 0.3, 0.3, 0.3])
    np.testing.assert_allclose(guides.point["hair_thickness"], [0, 0, 0.1, 0.1, 0.1])
    np.testing.assert_array_equal(guides.point["hair_twist"], [0, 0, 0, 15, 30])
    assert packing.from_geometry(guides)["indices"].shape == (0, 3)
    c = c.apply(hair.hair_cards, "cards", id="sweep", guides="guides")
    cards = c["cards"]
    assert isinstance(cards, Geometry)
    assert {"uv", "normal", "hair_flow"} <= cards.corner.keys()
    assert cards.face["region/bang"].sum() == 2
    assert cards.face["region/tail"].sum() == 16
    moved = c.apply(shape.offset, "guides", ids=[1], delta=[0, 0, 1], frame="world")
    assert "sweep" in moved.receipt.recomputed
    after = moved["cards"]
    assert isinstance(after, Geometry)
    assert not np.array_equal(cards.point["position"], after.point["position"])


def test_card_chains_write_both_slots(tmp_path: Path) -> None:
    c = kata.Character(kata.Library(tmp_path)).apply(rig.append_chains, "rig", chains=[[("head", [0, 0, 0])]])
    c = c.apply(hair.hair_guides, "guides", guides=GUIDES)
    c = c.apply(
        hair.hair_cards,
        {"geometry": "cards", "skeleton": "rig"},
        guides="guides",
        skeleton="rig",
        head="head",
        chain_prefix="braid",
        chains={"sway": {"guides": ["tail"], "joints": ["a", "b"]}},
    )
    skeleton, cards = c["rig"], c["cards"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(cards, Geometry)
    assert skeleton.names == cards.whole["joints"] == ("head", "braid.sway.a", "braid.sway.b")
    assert skeleton.joint["parent"].tolist() == [-1, 0, 1]
    assert set(cards.point["skin_joint"][:, 0]) == {0, 1, 2}
    np.testing.assert_allclose(cards.point["skin_weight"].sum(axis=1), 1)


def test_fan_relayout_preserves_frozen_lock_and_forks() -> None:
    style = hair.hair_style(scalp=SCALP, fan=FAN)
    updated, report = hair.hair_style_edit(
        style, edits=[{"id": "fan.0", "freeze": True}], relayout={"fan": {**FAN, "hem": -2}}
    )
    assert report["requested"] == sorted(style.value["locks"])
    before, after = style.value["locks"], updated.value["locks"]
    assert not before["fan.0"]["frozen"]
    assert after["fan.0"]["frozen"]
    assert before["fan.0"]["tip"] == after["fan.0"]["tip"]
    assert before["fan.1"]["tip"] != after["fan.1"]["tip"]
    for a, b, end in updated.value["forks"]:
        assert after[a]["right"][: end + 1] == after[b]["left"][: end + 1]
    sheet, report = hair.hair_sheet(updated)
    assert report["joins"]
    assert {point for pair in report["joins"] for point in pair} <= set(sheet.point["id"].tolist())


def test_live_sheet_stations_and_rails(tmp_path: Path) -> None:
    c = kata.Character(kata.Library(tmp_path)).apply(hair.hair_style, "style", scalp=SCALP, masses={"side": MASS})
    c = c.apply(hair.hair_sheet, "sheet", style="style", id="loft")
    edited = c.apply(hair.hair_style_edit, "style", edits=[{"id": "side", "delta": {"tip": [0, 0, 1]}}])
    assert "loft" in edited.receipt.recomputed
    before, after = c["sheet"], edited["sheet"]
    assert isinstance(before, Geometry)
    assert isinstance(after, Geometry)
    assert not np.array_equal(before.point["position"], after.point["position"])
    np.testing.assert_array_equal(before.point["id"], after.point["id"])
    assert len(set(after.point["id"])) == len(after.point["position"])
    assert after.face["region/side"].all()
    count = len(after.corner["point"])
    assert after.corner["hair_flow"].shape == (count, 2)
    assert after.corner["hair_highlight"].shape == (count, 3)
    skeleton = rig.append_chains(chains=[[("head", [2, 0, 0])]])
    style = edited["style"]
    assert isinstance(style, kata.Data)
    bound, report = hair.hair_sheet(style, skeleton, head="head")
    assert report["inner"].keys() == report["charts"].keys() == {"side"}
    assert bound.whole["joints"] == ("head",)
    np.testing.assert_allclose(bound.point["skin_weight"][:, 0], 1)
    rails = hair.hair_style_rails(style, skeleton, head="head")
    assert rails.whole["deliver"] is False
    assert rails.edge["point"].tolist() == [[0, 1], [1, 2], [3, 4], [4, 5]]
    np.testing.assert_allclose(rails.point["position"][[2, 5]], [[2, -1, 1]] * 2)
    assert not len(packing.triangles(rails))


def test_short_guide_rejected() -> None:
    with pytest.raises(ValueError, match="two guide points"):
        hair.hair_guides(guides={"bang": {"points": [[0, 0, 0]], "width": 1}})


def test_guide_roots_follow_a_scalp_without_losing_edges() -> None:
    scalp = Geometry.polygons([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [0, 1, 2])
    guides = hair.hair_guides(guides=GUIDES)
    binding = connect.bind(guides, scalp=scalp, connections=[{"id": "roots", "support": "scalp", "point_ids": [0, 2]}])
    shift = [0, 0, 1]
    moved, _ = connect.follow(guides, binding, scalp=scalp.replace(point={"position": scalp.point["position"] + shift}))
    np.testing.assert_array_equal(moved.edge["point"], guides.edge["point"])
    np.testing.assert_allclose(moved.point["position"], guides.point["position"] + shift, atol=1e-6)
    cards, _ = hair.hair_cards(moved)
    before, _ = hair.hair_cards(guides)
    np.testing.assert_allclose(cards.point["position"], before.point["position"] + shift, atol=1e-6)


def test_explicit_fork_controls_match_sheet_stations() -> None:
    locks = {
        "a": {"left": [[-1, 1, 0]], "right": [[0, 1, 0]], "tip": [-1, 0, 0], "tip_span": [0.2, 0, 0]},
        "b": {"left": [[0, 1, 0]], "right": [[1, 1, 0]], "tip": [1, 0, 0]},
    }
    style = hair.hair_style(scalp={"center": [1, 0, 0], "radii": [2, 2, 2]}, locks=locks, forks=[("a", "b", 0)])
    edited, _ = hair.hair_style_edit(style, edits=[{"id": "b", "range": [0, 0], "delta": {"left": [0, 0, 0.5]}}])
    rails = hair.hair_style_rails(edited)
    points = rails.point["position"]
    np.testing.assert_allclose(points[[2, 4]], [[1, 2, 1]] * 2)
    np.testing.assert_allclose(points[[1, 3]], [[-1.1, 0, 0], [-0.9, 0, 0]])
    sheet, report = hair.hair_sheet(edited)
    positions = dict(zip(sheet.point["id"].tolist(), sheet.point["position"], strict=True))
    for a, b in report["joins"]:
        np.testing.assert_allclose(positions[a], positions[b])
