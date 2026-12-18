"""A caller's sample keeps what it was computed from, so Kata asks again only when one of those inputs changed."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_recipe_file import ABOVE, installed, register, reopened, same

BAND = "accessory.band"
CAP = "hair.cap"


def band(ch: kata.Character, height: float, reads: list[Any] | None = None) -> kata.Character:
    """The caller's algorithm: a band `height` above the cap as the read step left it."""
    cap = ch.part(CAP).positions
    sample = kata.Part(cap + np.array([0, 0, height]), [[0, 1, 2]], point_ids=[30, 31, 32])
    source = {"name": "band", "version": 1, "reads": reads or [CAP], "params": {"height": height}}
    return kata.freeform(ch, BAND, sample, source=source).value


def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> kata.Character:
    raw = kata.Character().with_part(CAP, kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    return installed(raw, register(tmp_path, monkeypatch, raw))


def requests(ch: kata.Character) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = kata.recipe(ch)["requests"]
    return jobs


def test_a_rebuild_reuses_a_sample_whose_inputs_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    assert requests(made) == []
    opened = reopened(made, tmp_path / "body.json")
    assert requests(opened) == []
    same(opened, made)


def test_a_changed_input_asks_for_the_sample_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    moved = kata.deform(made, displacements={CAP: [[0, 0, 0.002]] * 3}).value
    jobs = requests(moved)
    assert [(job["path"], job["changed"]) for job in jobs] == [(BAND, {"algorithm": False, "reads": [CAP]})]
    np.testing.assert_array_equal(moved.part(BAND).positions, made.part(BAND).positions)
    answered = band(moved, 0.001)
    assert requests(answered) == []
    assert answered.part(BAND).positions[:, 2] * 1000 == pytest.approx([13] * 3)


def test_restoring_the_input_withdraws_the_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    step = kata.recipe(made, BAND)["steps"][0]["step"]
    taller = kata.revise(made, BAND, step, {"params": {"height": 0.002}}).value
    assert [job["changed"] for job in requests(taller)] == [{"algorithm": True, "reads": []}]
    back = kata.revise(taller, BAND, step, {"params": {"height": 0.001}}).value
    assert requests(back) == []


def test_a_read_of_one_step_ignores_later_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = start(tmp_path, monkeypatch)
    first = kata.recipe(ch, CAP)["steps"][0]["step"]
    made = band(ch, 0.001, reads=[{"part": CAP, "step": first}])
    moved = kata.deform(made, displacements={CAP: [[0, 0, 0.002]] * 3}).value
    assert requests(moved) == []
    asset = kata.recipe(moved, CAP)["steps"][0]["step"]
    assert asset == first


def test_new_asset_data_asks_for_the_sample_after_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    file = tmp_path / "body.json"
    made.save(file)
    file.with_suffix(".cache.glb").unlink()
    higher = kata.Character().with_part(CAP, kata.Part(ABOVE + 0.001, [[0, 1, 2]], point_ids=[10, 11, 12]))
    folder = tmp_path / "v2"
    folder.mkdir()
    register(folder, monkeypatch, higher)
    index = json.loads((folder / "index.json").read_text())
    first = json.loads((tmp_path / "index.json").read_text())["resources"][0]
    index["resources"][0]["version"] = 2
    first["path"] = str(tmp_path / first["path"])
    index["resources"][0]["path"] = str(folder / index["resources"][0]["path"])
    index["resources"].append(first)
    (folder / "index.json").write_text(json.dumps(index))
    body = json.loads(file.read_text())
    body["parts"][CAP]["recipe"][0]["params"].update(version=2, sha256=index["resources"][0]["sha256"])
    file.write_text(json.dumps(body))
    opened, report = kata.load(file)
    assert any(BAND in warning and "pending" in warning for warning in report.warnings)
    assert [(job["path"], job["changed"]) for job in requests(opened)] == [(BAND, {"algorithm": False, "reads": [CAP]})]


def lift(ch: kata.Character, path: str, mm: float, reads: list[Any], params: dict[str, Any]) -> kata.Character:
    """A caller's part `mm` millimetres up, from the algorithm `lift`."""
    sample = kata.Part(np.array([[0, 0, mm], [10, 0, mm], [0, 10, mm]]) / 1000, [[0, 1, 2]])
    return kata.freeform(
        ch, path, sample, source={"name": "lift", "version": 1, "reads": reads, "params": params}
    ).value


def changes(ch: kata.Character) -> list[tuple[str, dict[str, Any]]]:
    return [(job["path"], job["changed"]) for job in requests(ch)]


@pytest.mark.parametrize("name", ["control", "params", "algorithm"])
def test_a_part_name_cannot_hide_a_parameter_change(name: str) -> None:
    ch = lift(lift(kata.Character(), name, 10, [], {}), BAND, 13, [name], {"mm": 3})
    taller = kata.revise(ch, BAND, "freeform#0", {"params": {"mm": 8}}).value
    assert changes(taller) == [(BAND, {"algorithm": True, "reads": []})]


@pytest.mark.parametrize(("old", "new"), [(0, 0.0), (1065353216, 1.0)])
def test_the_type_of_a_column_is_an_input(old: float, new: float) -> None:
    def tagged(value: float, dtype: type) -> kata.Part:
        tag = {"values": np.array([[value]], dtype=dtype), "level": "face", "carry": "majority"}
        return kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12], attributes={"tag": tag})

    ch = band(kata.freeform(kata.Character(), CAP, tagged(old, np.int32)).value, 0.001)
    retyped = kata.freeform(ch, CAP, tagged(new, np.float32)).value
    assert changes(retyped) == [(BAND, {"algorithm": False, "reads": [CAP]})]


def test_restoring_a_parameter_ignores_key_order() -> None:
    ch = lift(kata.Character(), BAND, 13, [], {"z": 3, "x": 1})
    without = kata.revise(ch, BAND, "freeform#0", {"params": {"z": None}}).value
    assert requests(kata.revise(without, BAND, "freeform#0", {"params": {"z": 3}}).value) == []


def test_a_low_level_replacement_is_checked_like_a_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    cap = made.part(CAP)
    moved = made.with_part(CAP, cap.replace(positions=cap.positions + 0.002))
    assert changes(moved) == [(BAND, {"algorithm": False, "reads": [CAP]})]
    assert requests(moved.with_part(CAP, moved.part(CAP).replace(positions=cap.positions))) == []
    taller = kata.revise(made, BAND, "freeform#0", {"params": {"height": 0.002}}).value
    both = taller.with_part(CAP, cap.replace(positions=cap.positions + 0.002))
    assert changes(both) == [(BAND, {"algorithm": True, "reads": [CAP]})]
    first = kata.recipe(made, CAP)["steps"][0]["step"]
    pinned = band(made, 0.001, reads=[{"part": CAP, "step": first}])
    assert requests(pinned.with_part(CAP, cap.replace(positions=cap.positions + 0.002))) == []


def test_a_preview_decides_what_it_can(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    taller = kata.revise(made, BAND, "freeform#0", {"params": {"height": 0.002}}).value
    back = {"params": {"height": 0.001}}
    assert kata.revise(taller, BAND, "freeform#0", back, dry_run=True).receipt["requests"] == []
    first = kata.recipe(made, CAP)["steps"][0]["step"]
    pinned = kata.deform(
        band(made, 0.001, reads=[{"part": CAP, "step": first}]), displacements={CAP: [[0, 0, 0.002]] * 3}
    )
    farther = {"displacements": {CAP: [[0, 0, 0.004]] * 3}}
    assert kata.revise(pinned.value, CAP, "deform#1", farther, dry_run=True).receipt["requests"] == []


def test_an_unchanged_revision_leaves_no_pending_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = kata.deform(start(tmp_path, monkeypatch), displacements={CAP: [[0, 0, 0.002]] * 3}).value
    made = band(moved, 0.001)
    same = kata.revise(made, BAND, "freeform#0", {"params": {"height": 0.001}})
    assert same.receipt["requests"] == []
    assert not any("pending" in warning for warning in same.receipt.warnings)


def test_a_new_reader_of_a_waiting_part_waits_too(tmp_path: Path) -> None:
    cap = lift(kata.Character(), CAP, 10, [], {"mm": 10})
    waiting = kata.revise(cap, CAP, "freeform#0", {"params": {"mm": 11}}).value
    made = band(waiting, 0.001)
    expected = [(CAP, {"algorithm": True, "reads": []}), (BAND, {"algorithm": False, "reads": [CAP]})]
    assert changes(made) == expected
    made.save(tmp_path / "waiting.json")
    (tmp_path / "waiting.cache.glb").unlink()
    assert changes(kata.load(tmp_path / "waiting.json")[0]) == expected


def test_an_inserted_sample_is_checked_against_its_new_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    cap = made.part(CAP)
    moved = made.with_part(CAP, cap.replace(positions=cap.positions + 0.002))
    stale = changes(moved)
    assert changes(moved.with_part(BAND, made.part(BAND))) == stale
    assert requests(made.with_part(BAND, moved.part(BAND))) == []


def test_a_frozen_reader_stops_the_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(start(tmp_path, monkeypatch), 0.001)
    trim = lift(made, "accessory.trim", 15, [BAND], {"mm": 2})
    frozen = kata.revise(trim, BAND, "freeform#0", freeze=True).value
    cap = frozen.part(CAP)
    assert requests(frozen.with_part(CAP, cap.replace(positions=cap.positions + 0.002))) == []


@pytest.mark.parametrize("key", ["params", "reads"])
def test_removing_an_empty_field_changes_nothing(key: str) -> None:
    made = lift(kata.Character(), BAND, 13, [], {})
    assert requests(kata.revise(made, BAND, "freeform#0", {key: None}).value) == []


def test_a_read_of_a_later_step_waits_for_it_in_a_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = kata.deform(start(tmp_path, monkeypatch), displacements={CAP: [[0, 0, 0.002]] * 3}).value
    step = kata.recipe(moved, CAP)["steps"][-1]["step"]
    made = band(moved, 0.001, reads=[{"part": CAP, "step": step}])
    assert requests(made) == []
    opened = reopened(made, tmp_path / "body.json")
    assert requests(opened) == []
    same(opened, made)


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_sample_is_decided_on_the_final_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    before = when == "before"
    moved = kata.deform(start(tmp_path, monkeypatch), displacements={CAP: [[0, 0, 0.002]] * 3}).value
    if before:
        moved = band(moved, 0.001)
    cap = moved.part(CAP)
    edited = moved.with_part(CAP, cap.replace(positions=cap.positions + 0.001))
    made = edited if before else band(edited, 0.001)
    expected = [(BAND, {"algorithm": False, "reads": [CAP]})] if before else []
    assert changes(made) == expected
    same_params = kata.revise(made, BAND, "freeform#0", {"params": {"height": 0.001}}).value
    made.save(tmp_path / "final.json")
    (tmp_path / "final.cache.glb").unlink()
    assert changes(same_params) == changes(kata.load(tmp_path / "final.json")[0]) == expected


def test_a_read_of_a_step_the_part_lost_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = start(tmp_path, monkeypatch)
    moved = kata.deform(ch, displacements={CAP: [[0, 0, 0.002]] * 3}).value
    step = kata.recipe(moved, CAP)["steps"][-1]["step"]
    made = band(moved, 0.001, reads=[{"part": CAP, "step": step}])
    lost = made.with_part(CAP, ch.part(CAP))
    assert changes(lost) == [(BAND, {"algorithm": False, "reads": [f"{CAP}:{step}"]})]
    lost.save(tmp_path / "lost.glb")
    _, report = kata.load(tmp_path / "lost.glb")
    assert any(f"reads step {step} of {CAP}" in warning for warning in report.warnings)


def test_a_skipped_follower_keeps_its_reader_waiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = start(tmp_path, monkeypatch)
    pad = kata.layer_bind(lift(ch, "accessory.pad", 16, [], {}), "accessory.pad", {"driver": CAP}).value
    made = band(pad, 0.001, reads=["accessory.pad"])
    cap = made.part(CAP)
    moved = made.with_part(CAP, cap.replace(positions=cap.positions + 0.005))
    waiting = [(BAND, {"algorithm": False, "reads": ["accessory.pad"]})]
    assert changes(moved) == waiting
    other = kata.freeform(moved, "extra", kata.Part(ABOVE, [[0, 1, 2]])).value
    assert changes(other) == waiting
    assert requests(other.with_part(CAP, cap)) == []


def test_receipt_notes_follow_the_final_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = kata.deform(start(tmp_path, monkeypatch), displacements={CAP: [[0, 0, 0.002]] * 3}).value
    cap = moved.part(CAP)
    made = band(moved.with_part(CAP, cap.replace(positions=cap.positions + 0.001)), 0.001)
    for mode in (False, "exact"):
        same = kata.revise(made, BAND, "freeform#0", {"params": {"height": 0.001}}, dry_run=mode).receipt
        key = f"{BAND}:freeform#0"
        assert same["requests"] == []
        assert "request" not in same["replay"]["notes"].get(key, {})
        assert key not in same["scope"]["blocked"]


@pytest.mark.parametrize("read", ["whole", "step"])
def test_a_removed_input_does_not_block_other_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: str) -> None:
    ch = start(tmp_path, monkeypatch)
    first = kata.recipe(ch, CAP)["steps"][0]["step"]
    made = band(ch, 0.001, reads=[CAP if read == "whole" else {"part": CAP, "step": first}])
    lost = made.without_part(CAP)
    key = CAP if read == "whole" else f"{CAP}:{first}"
    assert changes(lost) == [(BAND, {"algorithm": False, "reads": [key]})]
    added = kata.freeform(lost, "extra", kata.Part(ABOVE, [[0, 1, 2]]))
    assert any(CAP in warning and ("with_part" in warning or "revise" in warning) for warning in added.receipt.warnings)
    assert requests(added.value.with_part(CAP, made.part(CAP))) == []


def padded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> kata.Character:
    """A pad that follows the cap through a built-in step, before any caller's sample exists."""
    ch = start(tmp_path, monkeypatch)
    pad = kata.freeform(ch, "accessory.pad", kata.Part(ABOVE + np.array([0, 0, 0.006]), [[0, 1, 2]])).value
    return kata.layer_bind(pad, "accessory.pad", {"driver": CAP}).value


def test_a_follower_remembers_what_it_last_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pad = padded(tmp_path, monkeypatch)
    cap = pad.part(CAP)
    early = band(pad.with_part(CAP, cap.replace(positions=cap.positions + 0.005)), 0.001, reads=["accessory.pad"])
    waiting = [(BAND, {"algorithm": False, "reads": ["accessory.pad"]})]
    assert changes(early) == waiting
    made = band(pad, 0.001, reads=["accessory.pad"])
    moved = made.with_part(CAP, cap.replace(positions=cap.positions + 0.005))
    assert changes(moved.with_part("accessory.pad", made.part("accessory.pad"))) == waiting


def test_a_frozen_follower_hands_on_its_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = band(padded(tmp_path, monkeypatch), 0.001, reads=["accessory.pad"])
    cap = made.part(CAP)
    moved = made.with_part(CAP, cap.replace(positions=cap.positions + 0.005))
    step = kata.recipe(moved, "accessory.pad")["steps"][-1]["step"]
    frozen = kata.revise(moved, "accessory.pad", step, freeze=True).value
    assert requests(frozen) == []
    thawed = kata.revise(frozen, "accessory.pad", step, freeze=False).value
    assert changes(thawed) == [(BAND, {"algorithm": False, "reads": ["accessory.pad"]})]


def test_a_reader_of_an_early_step_leaves_later_readers_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = padded(tmp_path, monkeypatch)
    strip = kata.freeform(
        pad, BAND, kata.Part(ABOVE + np.array([0, 0, 0.009]), [[0, 1, 2]], point_ids=[40, 41, 42])
    ).value
    linked = kata.edit_connection(strip, BAND, {"id": "strip", "support": "accessory.pad", "point_ids": [40, 41, 42]})
    trim = lift(linked.value, "accessory.trim", 22, [BAND], {"mm": 3})
    cap = trim.part(CAP)
    moved = trim.with_part(CAP, cap.replace(positions=cap.positions + 0.005))
    waiting = [("accessory.trim", {"algorithm": False, "reads": [BAND]})]
    assert changes(moved) == waiting
    early = lift(moved, "accessory.button", 21, [{"part": BAND, "step": "freeform#0"}], {"mm": 2})
    assert changes(early) == waiting


@pytest.mark.parametrize("read", ["whole", "edit"])
def test_a_later_fixed_output_ends_the_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: str) -> None:
    pad = padded(tmp_path, monkeypatch)
    edited = pad.with_part("accessory.pad", pad.part("accessory.pad").replace(positions=ABOVE + 0.008))
    edit = kata.recipe(edited, "accessory.pad")["steps"][-1]["step"]
    locked = kata.revise(edited, "accessory.pad", edit, freeze=True).value
    target = "accessory.pad" if read == "whole" else {"part": "accessory.pad", "step": edit}
    made = band(locked, 0.001, reads=[target])
    cap = made.part(CAP)
    assert requests(made.with_part(CAP, cap.replace(positions=cap.positions + 0.005))) == []
    both = kata.deform(pad, displacements={CAP: [[0, 0, 0.005]] * 3, "accessory.pad": [[0, 0, 0.005]] * 3}).value
    assert requests(band(both, 0.001, reads=["accessory.pad"])) == []


def test_a_waiting_sample_behind_a_fixed_output_does_not_reach_its_readers() -> None:
    cap = lift(kata.Character(), CAP, 10, [], {"mm": 10})
    edited = cap.with_part(CAP, cap.part(CAP).replace(positions=cap.part(CAP).positions + 0.002))
    edit = kata.recipe(edited, CAP)["steps"][-1]["step"]
    locked = kata.revise(edited, CAP, edit, freeze=True).value
    made = band(locked, 0.003)
    taller = kata.revise(made, CAP, "freeform#0", {"params": {"mm": 15}}).value
    assert changes(taller) == [(CAP, {"algorithm": True, "reads": []})]
