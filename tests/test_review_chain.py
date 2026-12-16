import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_anatomy import face
from tests.test_hair import PATH, pair
from tests.test_pick import patch
from tests.test_review import head

PLAN: dict[str, Any] = {"size": [80, 80], "samples": 512}


def test_one_frozen_plan_for_three_inputs_and_every_panel() -> None:
    ref, old, new = head(0, 0), head(0.001, 0.0), head(0.0002, 0.0)
    panels = ["clay", "color", "ids", "zebra", "curvature", "normal", "error", "depth_delta", "overlay"]
    plan = PLAN | {"views": {"steps": 4, "pitches": [0, 90, -90]}, "parts": ["head"]}
    sheet, review = kata.review(new, ref, baseline=old, plan=plan, panels=panels, rows=[0, 4])
    assert struct.unpack(">II", sheet[16:24]) == (24 * 80, 2 * 80)
    assert review["columns"][-1] == {"panel": "overlay", "role": "candidate"}
    assert review["inputs"]["candidate"]["parts"] == ["head.face"]
    frozen = json.loads(json.dumps(review["plan"]))
    gap = kata.compare(new, ref, plan=frozen, baseline=old)
    assert gap["plan"] == frozen
    assert gap["inputs"] == review["inputs"]
    sides = [r["camera"]["derived"]["direction"] for r in gap["views"]]
    np.testing.assert_allclose(sides, [[0, 0], [90, 0], [180, 0], [-90, 0], [0, 90], [0, -90]], atol=1e-6)
    front = gap["views"][0]
    assert front["camera"] == review["views"][0]["camera"]
    assert front["delta"]["all"]["overlap_mean_mm"] < 0
    assert gap["surface"]["all"]["delta"]["to_reference"]["max_mm"] < 0
    worst = gap["worst"]["candidate"]["all"]["dz_abs_p95_mm"]
    image = kata.review_frame(new, worst["view"], plan=frozen)
    hit = kata.explain(image, [worst["pixel"]])["hits"][0]["visible"]
    assert hit["anchor"]["face"] == gap["views"][worst["view"]]["candidate"]["all"]["worst"]["fit"]["face"]
    assert hit["review_regions"] == ["all"]
    again, changes = kata.preview(image, new)
    assert changes["inside"]["bbox"] is None
    assert again.png("id") == image.png("id")


def test_area_samples_reveal_a_hidden_missing_layer() -> None:
    ref = patch()
    new = ref.without_part("back")
    gap = kata.compare(new, ref, plan=PLAN)
    data = gap["surface"]["all"]["candidate"]
    assert data["to_reference"]["max_mm"] < 0.001
    assert data["from_reference"]["max_mm"] > 900
    assert gap["views"][0]["candidate"]["all"]["iou"] == 1
    worst = data["from_reference"]["worst"]
    frame = kata.review_frame(ref, 0, plan=gap["plan"], role="reference")
    hidden = kata.explain(frame, sample=worst["reference"])["sample"]
    assert hidden["path"] == "back"
    assert hidden["face_id"] == ref.part("back").face_ids[0]
    np.testing.assert_allclose(hidden["point"], worst["reference"]["point"], atol=1e-6)
    with pytest.raises(kata.KataError, match="stale"):
        kata.explain(frame, sample=hidden | {"face_id": 0})
    with pytest.raises(kata.KataError, match="separately"):
        kata.explain(frame, [(0, 0)], sample=hidden)
    visible = kata.compare(new, ref, plan=PLAN | {"samples": {"view": 0}})
    assert visible["surface"]["all"]["candidate"]["from_reference"]["max_mm"] < 0.001


def test_raw_overlap_survives_pairing_cutoff_and_missing_regions_are_unknown() -> None:
    ref = patch()
    regions = {
        "face": {"select": ["front"]},
        "lip": {"select": ["front"], "bounds": [[-1, -1, -1], [0, 1, 1]]},
        "absent": {"select": ["nose"]},
    }
    plan = PLAN | {"registration": {"candidate": {"offset": [0, 0, 0.01]}}, "regions": regions}
    gap = kata.compare(ref, ref, plan=plan)
    row = gap["views"][0]["candidate"]
    assert row["face"]["overlap_mean_mm"] == pytest.approx(10, abs=0.001)
    assert row["face"]["depth_status"] == "unknown"
    assert row["face"]["dz_abs_p95_mm"] is None
    assert row["absent"]["status"] == "unknown"
    assert gap["surface"]["absent"]["candidate"]["to_reference"]["status"] == "unknown"
    assert gap["surface"]["lip"]["tolerance_mm"] < gap["surface"]["face"]["tolerance_mm"]
    assert 0 < row["lip"]["target_pixels"] < row["face"]["target_pixels"]
    frame = kata.review_frame(ref, 0, plan=gap["plan"])
    sample = gap["surface"]["lip"]["candidate"]["to_reference"]["worst"]["fit"]
    hit = kata.explain(frame, sample=sample)["sample"]
    assert hit["review_regions"] == ["face", "lip"]
    np.testing.assert_allclose(np.subtract(hit["point"], hit["bind_point"]), [0, 0, 0.01], atol=1e-6)


def test_head_registration_is_reusable_without_recentering_a_revision() -> None:
    ref = face()
    part = ref.part("head.face")
    offset = np.array([0.1, 0.2, 0.3])
    shapes = {name: kata.Morph(m.positions * 2) for name, m in part.morphs.items()}
    moved = ref.with_part("head.face", part.replace(positions=part.positions * 2 + offset, morphs=shapes))
    _, review = kata.review(moved, ref, plan=PLAN | {"registration": "head", "views": "sphere"})
    plan = review["plan"]
    assert [0, -90] in [view["derived"]["direction"] for view in plan["views"]]
    transform = plan["registration"]["candidate"]
    assert transform["scale"] == pytest.approx(0.5, abs=1e-5)
    np.testing.assert_allclose(transform["offset"], -offset / 2, atol=1e-5)
    plan["views"] = [[0, 0]]
    aligned = kata.compare(moved, ref, plan=plan)
    shifted = moved.with_part(
        "head.face",
        moved.part("head.face").replace(positions=moved.part("head.face").positions + np.array([0, 0, 0.002])),
    )
    revised = kata.compare(shifted, ref, plan=plan)
    assert aligned["views"][0]["candidate"]["all"]["overlap_mean_mm"] < 0.001
    assert revised["views"][0]["candidate"]["all"]["overlap_mean_mm"] == pytest.approx(1, abs=0.001)


def test_error_to_live_control_replay_and_preview() -> None:
    base = kata.hair_layout(kata.Character(), PATH, pair())
    draft = kata.hair_edit(base, PATH, {"edits": [{"id": "sweep", "delta": {"tip": [0, 0.01, 0]}}]})
    gap = kata.compare(draft, base, plan=PLAN | {"regions": {"fringe": {"select": ["sweep"]}}})
    frame = kata.review_frame(draft, 0, plan=gap["plan"])
    address = gap["surface"]["fringe"]["candidate"]["to_reference"]["worst"]["fit"]
    hit = kata.explain(frame, sample=address, delta=[0, -2])["sample"]
    assert hit["handles"]["lock"] == "sweep"
    assert hit["regions"] == ["sweep"]
    assert hit["steps"][0]["replayable"]
    step = hit["steps"][0]["step"]
    assert step == kata.recipe(draft, PATH)["steps"][0]["step"]
    edit = kata.hair_edit(draft, **hit["hair_edit"])
    after, changes = kata.preview(frame, edit)
    assert changes["inside"]["bbox"]
    point = kata.explain(after, sample=hit)["sample"]["bind_point"]
    np.testing.assert_allclose(np.subtract(point, hit["bind_point"]), hit["hair_response"]["bind_delta_m"], atol=1e-7)
    params = kata.recipe(edit, PATH)["steps"][0]["params"]
    trial = kata.revise(draft, PATH, step, params, dry_run="exact")
    revised = kata.revise(draft, PATH, step, params)
    assert trial.receipt["replay"] == revised.receipt["replay"]
    np.testing.assert_array_equal(trial.part(PATH).positions, draft.part(PATH).positions)
    np.testing.assert_array_equal(revised.part(PATH).positions, edit.part(PATH).positions)


@pytest.mark.parametrize(
    "options",
    [{"views": []}, {"samples": {"view": 2}}, {"views": [[0, 180]]}, {"registration": {"reference": {"scale": -1}}}],
)
def test_plan_errors(options: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError):
        kata.compare(patch(), patch(), plan=PLAN | options)


def test_cli_reuses_the_python_plan_and_sample(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    patch().save(tmp_path / "ref.glb")
    patch().without_part("back").save(tmp_path / "new.glb")
    new = kata.load(tmp_path / "new.glb")[0]
    ref = kata.load(tmp_path / "ref.glb")[0]
    png, study = kata.review(new, ref, baseline=ref, plan=PLAN, panels=["ids"])
    data = cli_json(
        "review",
        "run",
        "new.glb",
        "sheet.png",
        "--reference=ref.glb",
        "--baseline=ref.glb",
        f"--plan={json.dumps(PLAN)}",
        '--panels=["ids"]',
        "--rows=[0]",
        cwd=tmp_path,
    )
    assert data == study
    assert (tmp_path / "sheet.png").read_bytes() == png
    plan = data["plan"]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    gap = cli_json("review", "compare", "new.glb", "ref.glb", "--baseline=ref.glb", "--plan=plan.json", cwd=tmp_path)
    assert gap == kata.compare(new, ref, baseline=ref, plan=plan)
    address = gap["surface"]["all"]["candidate"]["from_reference"]["worst"]["reference"]
    anchor = address["anchor"]
    sample = cli_json("view", "address", "ref.glb", "--path=back", f"--anchor={json.dumps(anchor)}", cwd=tmp_path)
    assert sample == kata.address(ref, "back", anchor)
    assert sample == {k: address[k] for k in sample}
    info = cli_json(
        "review",
        "frame",
        "ref.glb",
        "frame.png",
        "--plan=plan.json",
        "--view=0",
        "--role=reference",
        f"--sample={json.dumps(address)}",
        cwd=tmp_path,
    )
    frame = kata.review_frame(ref, 0, plan=plan, role="reference")
    assert info["explain"] == kata.explain(frame, sample=address)
