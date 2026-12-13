import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata_base.anime.measure import measure
from kata_base.build import build
from kata_base.manifest import Data, load, resolve
from tests.test_base import ANIME

RIG: dict[str, Any] = kata.face_controls()
EYES = [group["joint"] for group in RIG["rigid"]]
type Base = tuple[Data, kata.Character]


@pytest.fixture(scope="module")
def base() -> Base:
    manifest = load(ANIME)
    return manifest, build(manifest, resolve(manifest, {}))


def ends() -> list[dict[str, float]]:
    return [{name: value} for name, control in RIG["controls"].items() for value in control["range"]]


def neighbors() -> list[dict[str, float]]:
    controls = RIG["controls"]
    pairs = [
        (a, b)
        for i, a in enumerate(controls)
        for b in list(controls)[i + 1 :]
        if set(controls[a]["features"]) & set(controls[b]["features"])
    ]
    return [{a: controls[a]["range"][end], b: controls[b]["range"][end]} for a, b in pairs for end in (0, 1)]


@pytest.fixture(scope="module")
def poses(base: Base) -> dict[str, Any]:
    _, character = base
    morphs: dict[str, list[dict[str, Any]]] = {}
    for path in character.parts():
        for name in character.part(path).morphs:
            morphs.setdefault(name, []).append({"part": path, "morph": name, "weight": 1.0})
    looks = [{"name": f"look.{i}", "bones": dict.fromkeys(EYES, turn)} for i, turn in enumerate(RIG["looks"])]
    shapes = [{"name": n, "morphs": b} for n, b in sorted(morphs.items())]
    return {"schema": 2, "poses": [{"name": "rest"}, *shapes, *looks]}


def cropped(character: kata.Character, edited: kata.Character) -> kata.Character:
    body, was = edited.part(RIG["part"]), character.part(RIG["part"])
    deltas = np.array([morph.positions for morph in body.morphs.values()])
    moved = np.any(body.positions != was.positions, axis=1) | np.any(deltas != 0, axis=(0, 2))
    reach = float(np.linalg.norm(deltas, axis=2).max())
    low, high = body.positions[moved].min(0) - reach, body.positions[moved].max(0) + reach
    corners = body.positions[body.indices]
    near = ((corners.min(1) <= high) & (corners.max(1) >= low)).all(1)
    return edited.with_part(RIG["part"], body.replace(indices=body.indices[near], regions={}, landmarks={}))


def assert_clean(character: kata.Character, poses: dict[str, Any], edits: dict[str, float]) -> None:
    edited, receipt = kata.face_edit(character, edits)
    assert (receipt["hints"], receipt["surprises"], receipt["unclosed"]) == ([], [], [])
    report = kata.check(cropped(character, edited), poses=poses)
    assert report["coverage"]["skipped_poses"] == []
    assert not {character.mapping["bones"][eye] for eye in EYES} & set(report["coverage"]["unturned_joints"])
    assert report["problems"] == 0, [f for f in report["findings"] if f["kind"] == "intersection"]


@pytest.mark.parametrize("edits", ends(), ids=str)
def test_edits_across_typical_ranges_keep_blinks_closed_and_check_clean(
    base: Base, poses: dict[str, Any], edits: dict[str, float]
) -> None:
    assert_clean(base[1], poses, edits)


@pytest.mark.parametrize("edits", neighbors(), ids=str)
def test_controls_sharing_a_feature_combine_cleanly_at_range_ends(
    base: Base, poses: dict[str, Any], edits: dict[str, float]
) -> None:
    assert_clean(base[1], poses, edits)


def test_eye_fields_keep_the_bridge_of_the_nose_within_the_eyes_motion(base: Base) -> None:
    _, character = base
    body = character.part(RIG["part"])
    midline = np.abs(body.positions[:, 0]) < np.abs(body.positions[:, 0]).max() * 1e-6
    lids = [name for name in body.landmarks if name.startswith(("eye.L.", "eye.R."))]
    corners = body.positions[
        [body.indices[body.landmarks[name][0]][np.argmax(body.landmarks[name][1])] for name in lids]
    ]
    for control in ("eye_tilt", "eye_height", "eye_size"):
        value = RIG["controls"][control]["range"][1]
        moved = kata.face_edit(character, {control: value})[0].part(RIG["part"]).positions - body.positions
        lid = np.linalg.norm(kata.face_displace(character, {control: value}, corners) - corners, axis=1).max()
        assert np.linalg.norm(moved[midline], axis=1).max() <= lid, control


def neutral(character: kata.Character) -> dict[str, Any]:
    report: dict[str, Any] = kata.face_measure(character, {"neutral": {}})["expressions"]["neutral"]
    return report


def test_face_measure_resolves_mapped_expressions_before_literal_morphs(base: Base) -> None:
    _, character = base
    mapping = character.mapping
    mapping["expressions"]["eye.blink"] = mapping["expressions"]["mouth.aa"]
    actual = kata.face_measure(character.with_mapping(mapping))["expressions"]
    assert actual["eye.blink"] == actual["mouth.aa"]
    assert actual["eye.blink"] != kata.face_measure(character)["expressions"]["eye.blink"]


def test_measures_move_as_the_footprint_says(base: Base) -> None:
    manifest, character = base
    before = neutral(character)
    head = measure(character, manifest)["eye_gap"] / before["spans"]["eye_gap"]

    def after(edits: dict[str, float]) -> dict[str, Any]:
        return neutral(kata.face_edit(character, edits)[0])

    def corner(feature: str, key: str, edits: dict[str, float]) -> np.ndarray:
        point = np.array([before["features"][feature][key]])
        return np.asarray(kata.face_displace(character, edits, point)[0])

    spread = {"eye_spacing": -0.002}
    gap = float(np.linalg.norm(corner("eye.L", "start", spread) - corner("eye.R", "start", spread)))
    assert np.isclose(after(spread)["spans"]["eye_gap"], gap, atol=1e-6)
    assert 0.002 < before["spans"]["eye_gap"] - gap < 0.004
    assert np.isclose(measure(kata.face_edit(character, spread)[0], manifest)["eye_gap"], gap * head, atol=1e-5)
    for feature in ("eye.L", "eye.R"):
        eye = before["features"][feature]
        assert np.isclose(after({"eye_size": 0.1})["features"][feature]["width"], eye["width"] * 1.1, rtol=1e-2)
        assert np.isclose(after({"eye_tilt": 5})["features"][feature]["tilt"], eye["tilt"] + 5, atol=0.1)
        lateral = np.subtract(eye["end"], eye["start"]) / eye["width"]
        up = np.array([0, 1, 0]) - lateral[1] * lateral
        lifted = after({"eye_height": 0.002})["features"][feature]
        assert np.allclose(np.subtract(lifted["center"], eye["center"]), 0.002 * up / np.linalg.norm(up), atol=2e-6)
    mouth = before["features"]["mouth"]
    assert np.isclose(after({"mouth_width": 0.2})["features"]["mouth"]["width"], mouth["width"] * 1.2, rtol=1e-5)
    assert np.isclose(after({"mouth_height": 0.002})["features"]["mouth"]["center"][1], mouth["center"][1] + 0.002)
    nose = before["features"]["nose"]
    assert np.allclose(
        np.subtract(after({"nose_height": 0.002})["features"]["nose"]["center"], nose["center"]),
        [0, 0.002, 0],
        atol=1e-5,
    )
    assert after({"nose_size": 0.2})["features"]["nose"]["center"][2] > nose["center"][2]
    assert after({"nose_size": -0.2})["features"]["nose"]["center"][2] < nose["center"][2]
    brow = before["features"]["brow.L"]
    assert np.isclose(after({"brow_height": 0.002})["features"]["brow.L"]["center"][1], brow["center"][1] + 0.002)
    turned = [after({"brow_angle": angle})["features"]["brow.L"]["tilt"] - brow["tilt"] for angle in (3, 6)]
    assert 0 < turned[0] < 3
    assert np.isclose(turned[1], 2 * turned[0], rtol=0.05)
    jaw = measure(character, manifest)["jaw_width"]
    assert measure(kata.face_edit(character, {"jaw_width": 0.1})[0], manifest)["jaw_width"] > jaw
    assert after({"face_length": 0.004})["features"]["mouth"]["center"][1] < mouth["center"][1]


def test_edits_are_local_deterministic_and_carry_the_eye_joints(base: Base, tmp_path: Path) -> None:
    _, character = base
    edits = {"eye_spacing": 0.002, "mouth_width": 0.1}
    edited, receipt = kata.face_edit(character, edits)
    again, _ = kata.face_edit(character, edits)
    edited.save(tmp_path / "a.glb")
    again.save(tmp_path / "b.glb")
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()
    assert kata.diff(character, kata.face_edit(character, {"eye_size": 0.0})[0]).changed == []
    changed = {field.split("/")[0] for field in kata.diff(character, edited).changed}
    assert changed == set(receipt["moved"]) | {"skeleton"}
    assert all(path.split(".")[0] in RIG["parts"] for path in receipt["moved"])
    body, was = edited.part("body"), character.part("body")
    assert receipt["moved"]["body"]["vertices"] < len(was.positions) / 4
    assert body.source == {"op": "face_edit", "params": {"edits": edits, "on": was.source}}
    rest = kata.evaluate(edited)
    for path in edited.parts():
        assert np.allclose(rest[path], edited.part(path).positions, atol=1e-6), path
    moved = kata.world_matrices(edited) - kata.world_matrices(character)
    skeleton = character.skeleton
    assert skeleton is not None
    eye = skeleton.names.index(character.mapping["bones"][EYES[0]])
    assert np.isclose(np.linalg.norm(moved[eye, :3, 3]), 0.002, atol=2e-4)
    joint = kata.world_matrices(character)[eye, :3, 3], kata.world_matrices(edited)[eye, :3, 3]
    for path in RIG["rigid"][0]["parts"]:
        before, after = (
            np.linalg.norm(c.part(path).positions - at, axis=1)
            for c, at in zip((character, edited), joint, strict=True)
        )
        assert np.allclose(before, after, atol=1e-5), path
    shifted = kata.face_displace(character, edits, was.positions)
    assert np.array_equal(shifted, body.positions)


def test_values_outside_the_range_are_hinted_and_unknown_controls_refused(base: Base) -> None:
    _, character = base
    low, high = RIG["controls"]["eye_size"]["range"]
    _, receipt = kata.face_edit(character, {"eye_size": low - 0.1})
    assert receipt["hints"] == [f"eye_size={low - 0.1} is outside the typical range {low}..{high} ratio"]
    with pytest.raises(ValueError, match="no face control eye_width; controls: brow_angle"):
        kata.face_edit(character, {"eye_width": 0.1})


def test_sheet_reads_marks_and_iris_visibility_and_compare_fits_a_reference(base: Base) -> None:
    _, character = base
    png, sheet = kata.face_sheet(character, [{}, {"eye_size": 0.1}], views=["front"], size=[96, 96], backend="cpu")
    assert png.startswith(b"\x89PNG")
    cells = sheet["cells"]
    assert len(cells) == 2 * len(RIG["sheet"]["rows"])
    iris = {cell["row"]: cell["iris"]["eye.L"]["visible"] for cell in cells if cell["column"] == 0}
    assert iris["eye.blink"] == 0
    assert iris["eye.half"] < iris["neutral"] <= 1
    first = cells[0]["marks"]
    corners = ["eye.L.upper.00", "eye.R.upper.00", "mouth.upper.00"]
    reference = {name: [2 * first[name]["at"][0] + 7, 2 * first[name]["at"][1] - 3] for name in corners}
    composite, report = kata.face_compare(character, reference, view="front", image=png, size=[96, 96], backend="cpu")
    assert composite is not None
    assert composite.startswith(b"\x89PNG")
    assert np.isclose(report["scale"], 0.5, atol=1e-4)
    assert report["rms"] < 1e-2
    with pytest.raises(ValueError, match="no landmark chin"):
        kata.face_compare(character, {"chin": [0, 0], **reference})
    with pytest.raises(ValueError, match="coincide"):
        kata.face_compare(character, {name: [1.0, 2.0] for name in corners})
    with pytest.raises(ValueError, match="at least one edit set"):
        kata.face_sheet(character, [])
    with pytest.raises(ValueError, match="give a view"):
        kata.face_compare(character, reference, rig={**RIG, "sheet": {**RIG["sheet"], "views": []}})


def test_cli_edits_measures_and_draws_the_face(base: Base, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    _, character = base
    character.save(tmp_path / "base.glb")
    (tmp_path / "edits.json").write_text(json.dumps({"eye_tilt": 4}))
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"

    def call(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([binary, "face", *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603

    def run(*args: str) -> Any:  # noqa: ANN401
        done = call(*args)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    receipt = run("edit", "base.glb", "out.glb", "--edits=edits.json")
    assert receipt["surprises"] == []
    assert run("measure", "out.glb")["unclosed"] == []
    cells = run("sheet", "out.glb", "sheet.png", '--rows=["eye.blink"]', "--size=[64,64]", "--backend=cpu")
    assert len(cells["cells"]) == len(RIG["sheet"]["views"])
    assert (tmp_path / "sheet.png").read_bytes().startswith(b"\x89PNG")
    assert run("controls")["controls"].keys() == RIG["controls"].keys()
    assert call("edit", "base.glb", "x.glb").returncode == 2


def test_cli_pipes_chain_verbs_like_files(base: Base, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    _, character = base
    character.save(tmp_path / "base.glb")
    (tmp_path / "edits.json").write_text(json.dumps({"eye_tilt": 4}))
    (tmp_path / "pose.json").write_text(
        json.dumps({"name": "look", "bones": {EYES[0]: {"axis": [0, 1, 0], "degrees": 5}}})
    )
    binary = str(Path(cargo_metadata["target_directory"]) / "debug" / "kata")
    steps = [
        ["model", "pose", "base.glb", "-", "--pose=pose.json"],
        ["face", "edit", "-", "-", "--edits=edits.json"],
        ["check", "run", "-"],
    ]

    def call(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run([binary, *args], capture_output=True, check=False, cwd=tmp_path)  # noqa: S603

    def piped(count: int) -> tuple[bytes, list[bytes], int]:
        procs: list[subprocess.Popen[bytes]] = []
        for step in steps[:count]:
            stdin = procs[-1].stdout if procs else None
            procs.append(
                subprocess.Popen(  # noqa: S603
                    [binary, *step], stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path
                )
            )
        for upstream in procs[:-1]:
            if upstream.stdout:
                upstream.stdout.close()
        out, last = procs[-1].communicate()
        errors = [p.stderr.read() if p.stderr else b"" for p in procs[:-1]] + [last]
        return out, errors, procs[-1].returncode

    posed = call("model", "pose", "base.glb", "posed.glb", "--pose=pose.json")
    edited = call("face", "edit", "posed.glb", "edited.glb", "--edits=edits.json")
    checked = call("check", "run", "edited.glb")
    glb, errors, _ = piped(2)
    assert glb == (tmp_path / "edited.glb").read_bytes()
    reports = [
        json.loads(line)["report"] for error in errors for line in error.splitlines() if line.startswith(b'{"report"')
    ]
    assert reports == [json.loads(posed.stdout), json.loads(edited.stdout)]
    report, _, code = piped(3)
    assert (report, code) == (checked.stdout, checked.returncode)
    terminal_master, terminal = os.openpty()
    refused = subprocess.run(  # noqa: S603
        [binary, *steps[0]], stdout=terminal, stderr=subprocess.PIPE, check=False, cwd=tmp_path
    )
    os.close(terminal_master)
    os.close(terminal)
    assert (refused.returncode, json.loads(refused.stderr)["code"]) == (2, "usage")
