from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import fit, window
from tests.synthetic import eye_design, face
from tests.test_garment import gathered
from tests.test_hair import pair
from tests.test_pick import patch
from tests.test_polygons import cage
from tests.test_surfaces import joined


@pytest.mark.parametrize("fov", [None, 40])
def test_trace_and_preview_reuse_pose_and_window(fov: float | None) -> None:
    ch = patch()
    top = ch.part("front")
    ch = ch.with_part("front", top.replace(uvs=np.array([[0, 0], [1, 0], [0.5, 1]]), regions={"a": [0], "b": [0]}))
    pose = {"name": "slide", "morphs": [{"part": "front", "morph": "slide", "weight": 1}]}
    camera = fit(kata.pose(ch, pose), aspect=192 / 144, fov=fov)
    whole = kata.render(ch, camera, pose=pose, size=(192, 144))
    r = kata.render(ch, window(whole, 55, 32, 96, 90), pose=pose, size=(96, 90), channels=["color"])
    xy = (42, 38)
    q = kata.explain(r, [xy, xy], rect=(40, 36, 4, 4), delta=(6, -3))
    assert q["pixels"] == 16
    assert q["hits"][0] == q["hits"][1]
    [g] = q["groups"]
    assert g["regions"] == ["a", "b"]
    [hidden] = q["occluded"]
    assert hidden["pixels"] == 16
    assert hidden["blocked_by"] == [{"path": "front", "regions": ["a", "b"], "pixels": 16}]
    hit = q["hits"][0]["visible"]
    [back] = q["hits"][0]["behind"]
    picked = kata.pick(r, [xy])["hits"][0]
    for key in ("anchor", "face_id", "point_ids"):
        assert hit[key] == picked[key]
    assert back["face_id"] == ch.part("back").face_ids[0]
    assert back["point_ids"] == ch.part("back").point_ids.tolist()
    assert hit["depth_m"] < back["depth_m"]
    assert back["path"] == "back"
    assert back["front_facing"]
    np.testing.assert_allclose(r.project([back["point"]])[0, :2], np.add(xy, 0.5), atol=0.002)
    np.testing.assert_allclose(np.subtract(hit["point"], hit["bind_point"]), [0.2, 0, 0], atol=1e-6)
    np.testing.assert_allclose(hit["uv"], np.array(hit["anchor"]["barycentric"]) @ ch.part("front").uvs)
    same, report = kata.preview(r, ch)
    assert same.png("color") == r.png("color")
    assert report["inside"]["bbox"] is None
    assert list(same.channels) == ["color"]
    assert g["sculpt"]["selection"]["faces"] == g["faces"]
    moved = kata.sculpt(ch, name="raise", **hit["sculpt"])
    after, report = kata.preview(r, moved, rect=(40, 36, 4, 4))
    assert report["outside"]["color_changed"] > 0
    assert report["inside"]["pixels"] == 16
    assert after.camera == r.camera
    new = kata.pose(moved, pose).part("front")
    p = np.array(hit["anchor"]["barycentric"]) @ new.positions
    np.testing.assert_allclose(after.project([p])[0, :2], np.add(xy, [6.5, -2.5]), atol=0.002)


def test_mask_background_exclusions_and_named_transitions() -> None:
    ch = patch()
    image = kata.render(ch, [0, 0], size=(60, 50))
    mask = np.zeros((50, 60), dtype=np.uint8)
    mask[0, 0] = 255
    mask[24:28, 29:31] = 1
    q = kata.explain(image, [(0, 0)], mask=mask, rect=(25, 23, 5, 5), behind=0)
    assert q["pixels"] == 5
    assert q["background"] == 1
    assert q["hits"] == [{"pixel": [0, 0], "visible": None, "behind": []}]
    assert q["occluded"] == []
    assert q["groups"][0]["fraction"] == 0.8
    assert kata.explain(image, mask=mask * 0)["groups"] == []
    other = ch.without_part("front")
    _, report = kata.preview(image, other, mask=mask)
    [change] = report["inside"]["transitions"]
    assert change["from"]["path"] == "front"
    assert change["to"]["path"] == "back"
    assert change["pixels"] == 8
    assert report["inside"]["bbox"] == [29, 24, 2, 4]
    # Inserting another part changes numeric ID order without changing any visible surface.
    _, report = kata.preview(
        image, ch.with_part("a", ch.part("back").replace(positions=ch.part("back").positions - [0, 0, 1]))
    )
    assert report["inside"]["ownership_changed"] == 0
    for op in (lambda: kata.explain(image, mask=mask.T), lambda: kata.preview(image, ch, mask=mask.T)):
        with pytest.raises(kata.KataError, match="mask shape"):
            op()
    with pytest.raises(kata.KataError, match="outside"):
        kata.explain(image, [(60, 0)])
    with pytest.raises(kata.KataError, match="rect"):
        kata.explain(image, rect=(10, 10, 51, 40))
    hidden = kata.render(ch, recipe={"hide": ["back"]}, size=(60, 50))
    assert kata.explain(hidden, [(30, 25)])["occluded"] == []


def test_cage_reports_polygon_and_seam_points_through_a_preview() -> None:
    part = cage().replace(face_ids=np.array([7, 8, 9, 10, 2**64 - 1], dtype=np.uint64))
    ch = kata.Character().with_part("sheet", part)
    image = kata.render(ch, [0, 0], size=(120, 120))
    after, _ = kata.preview(image, ch)
    for frame in (image, after):
        groups = kata.explain(frame, behind=0)["groups"]
        hit = next(g["sample"] for g in groups if g["regions"] == ["strip"])
        assert 8 <= hit["anchor"]["face"] < 12
        assert hit["polygon"] == 4
        assert hit["face_id"] == 2**64 - 1
        assert hit["vertices"][0] == 12
        assert hit["point_ids"][0] == 2
        assert hit["point_ids"] == part.point_ids[hit["vertices"]].tolist()


def test_inner_wall_uses_its_own_lock_chart_and_skin() -> None:
    style = pair()
    span = [0.012, 0.002, -0.004]
    style["locks"]["sweep"].update(tip_span=span, thickness=0.002)
    hair = kata.hair_layout(sample(), "hair", style)
    part = hair.part("hair")
    n = len(part.positions)
    skin = part.replace(joints=[[2, 0, 0, 0]] * n, weights=[[1, 0, 0, 0]] * n)
    base = hair.with_part("hair", skin)
    frame = kata.render(base, fit(base, [0, 0], "hair"), recipe={"only": ["hair"]}, size=(240, 240))
    q = kata.explain(frame, delta=(2, 0))
    outer = next(g for g in q["groups"] if g["regions"] == ["sweep"])
    inner = next(g for g in q["occluded"] if g["regions"] == ["sweep"])
    for group, wall in [(outer, "outer"), (inner, "inner")]:
        hit = group["sample"]
        handles = hit["handles"]
        assert handles["lock"] == "sweep"
        assert handles["wall"] == wall
        assert handles["tip_span"] == pytest.approx(span)
        assert handles["thickness"] == pytest.approx(0.002)
        assert 0 <= group["control_span"][0] <= handles["index"] <= group["control_span"][1] <= 4
        edit = kata.hair_edit(base, **hit["hair_edit"])
        np.testing.assert_array_equal(edit.part("hair").joints, skin.joints)
        assert not edit.receipt.losses
    # The two walls have equal vertex counts, but the weights belong to different locks.
    switch = [{"id": "sweep", "set": {"thickness": 0}}, {"id": "inner", "set": {"thickness": 0.002}}]
    swapped = kata.hair_edit(base, "hair", {"edits": switch})
    assert len(swapped.part("hair").positions) == n
    assert "custom skin" in swapped.receipt.losses[0]


def skinned_sheet(tmp_path: Path, path: str) -> tuple[kata.Character, kata.Part]:
    ch = kata.hair_layout(sample(), path, pair())
    part = ch.part(path)
    n = len(part.positions)
    skin = part.replace(joints=[[2, 0, 0, 0]] * n, weights=[[1, 0, 0, 0]] * n)
    ch.with_part(path, skin).save(tmp_path / "skin.glb")
    base, _ = kata.load(tmp_path / "skin.glb")
    return base, skin


def test_lock_handles_survive_custom_skin_and_round_trip(tmp_path: Path) -> None:
    path = "sheet"
    base, skin = skinned_sheet(tmp_path, path)
    frame = kata.render(base, fit(base, [0, 0], path), recipe={"only": [path]}, size=(240, 240))
    info = kata.explain(frame, delta=(3, 0), behind=0)
    assert len(info["groups"]) == 2
    for group in info["groups"]:
        hit = group["sample"]
        handles = hit["handles"]
        assert handles["lock"] == group["regions"][0]
        assert group["control_span"][0] <= handles["index"] <= group["control_span"][1]
        assert handles["forks"] == [["sweep", "inner", 2]]
        assert 0 <= handles["across"] <= 1
        edit = kata.hair_edit(base, **hit["hair_edit"])
        assert handles["lock"] in edit.receipt["rebuilt"]
        np.testing.assert_array_equal(edit.part(path).weights, skin.weights)
        np.testing.assert_array_equal(edit.part(path).joints, skin.joints)
        assert not edit.receipt.losses
    inner = pair()["locks"]["inner"]
    for edge in ("left", "right"):
        inner[edge].pop()
    relaid = kata.hair_edit(base, path, {"relayout": {"locks": {"inner": inner}}})
    assert "custom skin" in relaid.receipt.losses[0]
    assert relaid.part(path).weights is None


def test_hand_edit_keeps_the_skinned_layout_live_until_sculpt(tmp_path: Path) -> None:
    path = "sheet"
    base, skin = skinned_sheet(tmp_path, path)
    baked = base.with_part(path, skin.replace(positions=skin.positions + np.array([0, 0, 0.01])))
    frame = kata.render(baked, fit(baked, [0, 0], path), recipe={"only": [path]}, size=(120, 120))
    hit = kata.explain(frame, delta=(3, 0), behind=0)["groups"][0]["sample"]
    assert hit["edits"] == ["edit#1"]
    assert hit["recipe"] == ["edit", "hair_layout"]
    assert hit["layout_live"]
    patched = kata.hair_edit(baked, **hit["hair_edit"])
    assert not patched.receipt["orphans"]
    np.testing.assert_array_equal(patched.part(path).joints, skin.joints)
    assert "sculpt" in hit
    sculpted = kata.sculpt(baked, name="lift", **hit["sculpt"])
    after, _ = kata.preview(frame, sculpted)
    blocked = kata.explain(after, delta=(3, 0), behind=0)["groups"][0]["sample"]
    assert not blocked["layout_live"]
    assert "hair_edit" not in blocked
    assert "sculpt" in blocked


def test_pixel_to_patch_replays_hand_offsets_and_fields(tmp_path: Path) -> None:
    base = kata.hair_layout(kata.Character(), "hair", pair())
    part = base.part("hair")
    chart = base.receipt["charts"]["sweep"]
    vertex = chart["start"] + chart["rows"] * chart["columns"] // 2
    positions = part.positions.copy()
    positions[vertex, 2] += 0.001
    assert part.uvs is not None
    uvs = part.uvs.copy()
    uvs[vertex, 0] += 0.1
    base.with_part("hair", part.replace(positions=positions, uvs=uvs)).save(tmp_path / "hand.glb")
    hand, _ = kata.load(tmp_path / "hand.glb")
    plan = kata.compare(hand, base, plan={"size": [120, 120], "samples": 512})["plan"]
    frame = kata.review_frame(hand, 0, plan=plan)
    pixel = frame.project(positions[[vertex]])[0, :2].round().astype(int).tolist()
    query = kata.explain(frame, [pixel], delta=(0, -4), behind=0)
    hit = query["hits"][0]["visible"]
    assert hit["layout_live"]
    assert hit["handles"]["lock"] == "sweep"
    lo, hi = query["groups"][0]["control_span"]
    assert lo <= hit["handles"]["index"] <= hi
    assert hit["steps"][1]["edited_points"][0][0] == part.point_ids[vertex]
    edit = kata.hair_edit(hand, **hit["hair_edit"])
    clean = kata.hair_edit(base, **hit["hair_edit"])
    assert not edit.receipt.warnings
    offset = edit.part("hair").positions - clean.part("hair").positions
    assert np.linalg.norm(offset[vertex]) == pytest.approx(0.001, abs=1e-7)
    np.testing.assert_array_equal(edit.part("hair").uvs, uvs)
    after, _ = kata.preview(frame, edit)
    point = kata.explain(after, sample=hit)["sample"]["bind_point"]
    np.testing.assert_allclose(np.subtract(point, hit["bind_point"]), hit["hair_response"]["bind_delta_m"], atol=1e-7)


def test_pixel_patch_on_mismatched_hair_ids_keeps_the_sculpt_option() -> None:
    sheet = kata.hair_layout(kata.Character(), "hair", pair()).part("hair")
    legacy = kata.Part(sheet.positions, sheet.indices, uvs=sheet.uvs, regions=sheet.regions, recipe=sheet.recipe)
    base = kata.Character().with_part("hair", legacy)
    positions = legacy.positions.copy()
    positions[22, 2] += 0.001
    hand = base.with_part("hair", legacy.replace(positions=positions))
    frame = kata.render(hand, [0, 0], size=(120, 120))
    hit = kata.explain(frame, delta=(0, -4), behind=0)["groups"][0]["sample"]
    assert "hair_edit" not in hit
    assert "sculpt" in hit["hair_response"]["unknown"]
    edit = kata.sculpt(hand, name="lift", **hit["sculpt"]).part("hair")
    clean = kata.sculpt(base, name="lift", **hit["sculpt"]).part("hair")
    np.testing.assert_array_equal(edit.point_ids, legacy.point_ids)
    np.testing.assert_allclose(edit.positions - clean.positions, positions - legacy.positions, atol=1e-7)


def test_garment_and_sheet_sources() -> None:
    draft = gathered()
    draft["panels"]["skirt"]["uv"] = [0.4, 0.3, 0.9, 0.8]
    draft["pins"] = ["full"]
    ch = kata.garment_drape(sample(), "cloth", draft)
    r = kata.render(ch, fit(ch, [0, 0], "cloth"), recipe={"only": ["cloth"]}, size=(100, 100))
    hit = kata.explain(r, [(50, 62)])["hits"][0]["visible"]
    handles = hit["handles"]
    assert handles["seams"] == ["join"]
    assert handles["pins"] == ["full"]
    np.testing.assert_allclose(handles["panel_uv"], (np.array(hit["uv"]) - [0.4, 0.3]) * 2, atol=1e-6)
    assert handles["local"] == {"panel": "skirt"}
    sheet = kata.surface_panels(sample(), "vest", joined())
    r = kata.render(sheet, fit(sheet, [0, 0], "vest"), recipe={"only": ["vest"]}, size=(100, 100))
    hit = kata.explain(r, [(75, 50)])["hits"][0]["visible"]
    assert hit["handles"]["panel"] == "b"
    assert hit["handles"]["seams"] == [0]
    np.testing.assert_allclose(hit["handles"]["grid_rc"], [1, 0.5], atol=0.05)
    assert hit["attachments"] == [{"part": "vest", "surface": "body"}]


def test_eye_layers_and_local_controls() -> None:
    ch = kata.eye_layers(face(), design=eye_design()).value
    r = kata.render(ch, fit(ch, [0, 0], "eye.iris", aspect=2), recipe={"only": ["eye.iris"]}, size=(200, 100))
    groups = kata.explain(r, behind=0)["groups"]
    assert [g["sample"]["regions"] for g in groups] == [["eye.L.iris"], ["eye.R.iris"]]
    hit = groups[0]["sample"]
    assert hit["recipe"] == ["eye_layers"]
    assert hit["landmarks"]
    up = next(probe for probe in hit["deform"] if "eye_height" in probe["controls"])
    assert up["delta_px"][1] < 0
    edit = kata.deform(ch, controls=up["controls"])
    _, report = kata.preview(r, edit)
    assert report["inside"]["ownership_changed"] > 0


def test_cli_explain_and_compare(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch = patch()
    ch.save(tmp_path / "before.glb")
    other = ch.without_part("front")
    other.save(tmp_path / "after.glb")
    result = cli_json(
        "view",
        "render",
        "before.glb",
        "preview.png",
        "--size=[64,64]",
        "--pixels=[[32,32]]",
        "--behind=1",
        "--compare=after.glb",
        cwd=tmp_path,
    )
    r = kata.render(ch, [0, 0], size=(64, 64))
    assert result["explain"] == kata.explain(r, [(32, 32)], behind=1)
    after, report = kata.preview(r, other)
    assert result["preview"] == report
    assert after.png("color") == (tmp_path / "preview.png").read_bytes()


def test_inverted_panel_and_active_fold_keep_material_coordinates() -> None:
    pattern = gathered()
    pattern["folds"] = {
        "center": {"panel": "skirt", "line": [[0.5, 0.0], [0.5, 1.0]], "width": 0.15, "post": 0.001},
        "left": {"panel": "skirt", "line": [[0.1, 0.0], [0.1, 1.0]], "width": 0.05, "post": 0.002},
    }
    ch = kata.garment_drape(sample(), "cloth", pattern)
    r = kata.render(ch, fit(ch, [180, 0], "cloth"), recipe={"only": ["cloth"]}, size=(100, 100))
    ray = kata.explain(r, [(50, 62)])["hits"][0]
    hit = ray["visible"]
    assert hit["regions"] == ["skirt", "lining"]
    assert hit["handles"]["active_folds"].keys() == {"center"}
    assert hit["handles"]["active_folds"]["center"]["weight"] > 0.9
    assert ray["behind"][0]["regions"] == ["skirt"]
    r = kata.render(ch, fit(ch, [90, 0], "cloth"), recipe={"only": ["cloth"]}, size=(300, 300))
    groups = kata.explain(r, behind=0)["groups"]
    rim = next(group["sample"] for group in groups if group["regions"] == ["skirt", "rim"])
    assert rim["handles"]["panel"] == "skirt"


def test_a_shell_over_panels_names_each_panel_once() -> None:
    vest = kata.surface_panels(sample(), "vest", joined() | {"thickness": 0})
    lined = kata.surface_shell(vest, "vest", 0.002)
    frame = kata.render(lined, fit(lined, [180, 0], "vest"), recipe={"only": ["vest"]}, size=(100, 100))
    groups = kata.explain(frame, behind=0)["groups"]
    assert ["b", "lining"] in [group["regions"] for group in groups]


def test_preview_screen_delta_inverts_joint_rotation_and_preserves_frozen_inputs() -> None:
    base = sample()
    pose = {"name": "turn", "joints": {"head": {"axis": [0, 1, 0], "degrees": 45}}}
    frame = kata.render(
        base, fit(kata.pose(base, pose), [0, 0], "body"), recipe={"only": ["body"]}, size=(120, 120), pose=pose
    )
    frame.channels["id"][:] = -1
    hit = kata.explain(frame, [(60, 60)], delta=(4, 0))["hits"][0]["visible"]
    assert hit["path"] == "body"
    edit = kata.sculpt(base, name="pull", **(hit["sculpt"] | {"selection": {}}))
    after, _ = kata.preview(frame, edit)
    vertex = edit.part("body").positions[0]
    assert vertex[2] > 0
    positions = kata.evaluate(kata.pose(edit, pose))["body"]
    moved = hit["anchor"]["barycentric"] @ positions[hit["vertices"]]
    np.testing.assert_allclose(after.project([moved])[0, :2], [64.5, 60.5], atol=0.002)
    assert kata.explain(after, [(64, 60)])["groups"][0]["sample"]["layers"] == ["pull"]
