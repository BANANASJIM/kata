import json
import os
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC, VRM_FILES
from tests.synthetic import face

RIG: dict[str, Any] = kata.face_rig()
SET: dict[str, Any] = kata.deform_controls()
CONTROLS = {name: c for name, c in SET["controls"].items() if RIG["part"] in json.dumps(c["terms"])}
EYES = ["eye.L", "eye.R"]
MATURE = sorted(Path(os.environ["KATA_MATURE_DIR"]).glob("*.glb")) if "KATA_MATURE_DIR" in os.environ else []
BASES = kata.resources("base")["resources"] if "KATA_LOCAL_INDEX" in os.environ else []
LOOKS = [{"axis": [0, 1, 0], "degrees": 20}, {"axis": [0, 1, 0], "degrees": -20}, {"axis": [1, 0, 0], "degrees": 15}]


@pytest.fixture(scope="module")
def base() -> kata.Character:
    return face()


def ends() -> list[dict[str, float]]:
    return [{name: value} for name, control in CONTROLS.items() for value in control["range"]]


def neighbors() -> list[dict[str, float]]:
    names = list(CONTROLS)
    pairs = [
        (a, b)
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if set(CONTROLS[a]["changes"]) & set(CONTROLS[b]["changes"])
    ]
    return [{a: CONTROLS[a]["range"][end], b: CONTROLS[b]["range"][end]} for a, b in pairs for end in (0, 1)]


def assert_clean(character: kata.Character, edits: dict[str, float]) -> None:
    edited, receipt = kata.deform(character, controls=edits)
    assert (receipt["hints"], receipt["undeclared_measures"], receipt["unclosed"]) == ([], [], [])
    assert receipt["unmeasured"] == {}
    assert kata.face_measure(edited)["unclosed"] == []


def test_the_face_rig_reads_standard_names() -> None:
    standard = kata.default_standard()
    controls = {name for group in standard["expressions"]["controls"].values() for name in group}
    assert RIG["part"] in standard["parts"]
    assert set(RIG["expressions"]) - {"neutral"} <= controls


@pytest.mark.parametrize("edits", ends(), ids=str)
def test_edits_across_typical_ranges_keep_blinks_closed(base: kata.Character, edits: dict[str, float]) -> None:
    assert_clean(base, edits)


@pytest.mark.parametrize("edits", neighbors(), ids=str)
def test_controls_sharing_a_measure_combine_cleanly_at_range_ends(
    base: kata.Character, edits: dict[str, float]
) -> None:
    assert_clean(base, edits)


def test_moved_eyes_still_turn_and_close_without_crossing_the_lids(base: kata.Character) -> None:
    edited, _ = kata.deform(base, controls={"eye_spacing": 0.0035, "eye_size": 0.1})
    shapes = [{"name": name, "expressions": {name: 1.0}} for name in base.mapping["expressions"]]
    looks = [{"name": f"look.{i}", "bones": dict.fromkeys(EYES, turn)} for i, turn in enumerate(LOOKS)]
    report = kata.check(edited, poses={"schema": 2, "poses": [{"name": "rest"}, *shapes, *looks]})
    assert report["coverage"]["skipped_poses"] == []
    assert not set(EYES) & set(report["coverage"]["unturned_joints"])
    assert report["problems"] == 0, [f for f in report["findings"] if f["kind"] == "intersection"]


def test_eye_fields_keep_the_bridge_of_the_nose_within_the_eyes_motion(base: kata.Character) -> None:
    skin = base.part(RIG["part"])
    midline = np.abs(skin.positions[:, 0]) < np.abs(skin.positions[:, 0]).max() * 1e-6
    lids = [name for name in skin.landmarks if name.startswith(("eye.L.", "eye.R."))]
    corners = skin.positions[
        [skin.indices[skin.landmarks[name][0]][np.argmax(skin.landmarks[name][1])] for name in lids]
    ]
    for control in ("eye_tilt", "eye_height", "eye_size"):
        edits = {control: CONTROLS[control]["range"][1]}
        moved = kata.deform(base, controls=edits)[0].part(RIG["part"]).positions - skin.positions
        lid = np.linalg.norm(kata.deform_displace(base, corners, controls=edits) - corners, axis=1).max()
        assert np.linalg.norm(moved[midline], axis=1).max() <= lid, control


def neutral(character: kata.Character) -> dict[str, Any]:
    report: dict[str, Any] = kata.face_measure(character, {"neutral": {}})["expressions"]["neutral"]
    return report


def test_face_measure_resolves_mapped_expressions_before_literal_morphs_and_lists_missing_ones(
    base: kata.Character,
) -> None:
    mapping = base.mapping
    mapping["expressions"]["eye.blink"] = mapping["expressions"]["mouth.aa"]
    actual = kata.face_measure(base.with_mapping(mapping))["expressions"]
    assert actual["eye.blink"] == actual["mouth.aa"]
    assert actual["eye.blink"] != kata.face_measure(base)["expressions"]["eye.blink"]
    assert kata.face_measure(base, {"neutral": {}, "eye.wide": {"eye.wide": 1}})["missing"] == ["eye.wide"]


def test_measures_move_as_the_controls_say(base: kata.Character) -> None:
    before = neutral(base)

    def after(edits: dict[str, float]) -> dict[str, Any]:
        return neutral(kata.deform(base, controls=edits)[0])

    def measured(edits: dict[str, float], name: str) -> list[float]:
        pair: list[float] = kata.deform(base, controls=edits)[1]["measures"][name]
        return pair

    was, now = measured({"eye_spacing": -0.002}, "eye_gap")
    assert np.isclose(after({"eye_spacing": -0.002})["spans"]["eye_gap"], now, atol=1e-6)
    assert 0.002 < was - now <= 0.004 + 1e-6
    for feature in EYES:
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
    assert 0 < turned[0] <= 3 + 1e-3
    assert np.isclose(turned[1], 2 * turned[0], rtol=0.05)
    was, now = measured({"jaw_width": 0.1}, "jaw_width")
    assert 0 < (now / was - 1) / 0.1 <= 1
    assert after({"face_length": 0.004})["features"]["mouth"]["center"][1] < mouth["center"][1]


def test_edits_are_local_deterministic_and_carry_the_eye_joints_and_eyeballs(
    base: kata.Character, tmp_path: Path
) -> None:
    edits = {"eye_spacing": 0.002, "mouth_width": 0.1}
    edited, receipt = kata.deform(base, controls=edits)
    again, _ = kata.deform(base, controls=edits)
    edited.save(tmp_path / "a.glb")
    again.save(tmp_path / "b.glb")
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()
    changed = {field.split("/")[0] for field in kata.diff(base, edited).changed}
    assert changed == set(receipt["moved"]) | {"skeleton"}
    skin, was = edited.part(RIG["part"]), base.part(RIG["part"])
    forehead = was.positions[:, 1] == was.positions[:, 1].max()
    assert np.array_equal(skin.positions[forehead], was.positions[forehead])
    rest = kata.evaluate(edited)
    for path in edited.parts():
        assert np.allclose(rest[path], edited.part(path).positions, atol=1e-6), path
    assert set(receipt["joints"]) == set(EYES)
    assert np.isclose(np.linalg.norm(receipt["joints"]["eye.L"]), 0.002, atol=2e-4)
    names = base.skeleton.names  # type: ignore[union-attr]
    eye = np.asarray(kata.world_matrices(base)[names.index("eye.L"), :3, 3])
    sclera = base.part("eye.sclera")
    rows = np.unique(sclera.indices[sclera.regions["eye.L.sclera"]])
    scale = np.linalg.norm(
        edited.part("eye.sclera").positions[rows] - eye - receipt["joints"]["eye.L"], axis=1
    ) / np.linalg.norm(sclera.positions[rows] - eye, axis=1)
    assert np.allclose(scale, scale[0], atol=1e-6)
    assert np.array_equal(kata.deform_displace(base, was.positions, controls=edits, path=RIG["part"]), skin.positions)


def test_values_outside_the_range_are_hinted_and_unknown_controls_refused(base: kata.Character) -> None:
    low, high = CONTROLS["eye_size"]["range"]
    _, receipt = kata.deform(base, controls={"eye_size": low - 0.1})
    assert receipt["hints"] == [f"eye_size={low - 0.1} is outside the typical range {low}..{high} ratio"]
    with pytest.raises(ValueError, match="no control eye_width; controls: brow_angle"):
        kata.deform(base, controls={"eye_width": 0.1})


def test_sheet_reads_marks_and_iris_visibility_and_compare_fits_a_reference(base: kata.Character) -> None:
    png, sheet = kata.face_sheet(base, [{}, {"eye_size": 0.1}], views=[[0, 0]], size=[96, 96])
    assert png.startswith(PNG_MAGIC)
    assert kata.face_sheet(base, [{}, {"eye_size": 0.1}], views=sheet["views"], size=[96, 96])[0] == png
    cells = sheet["cells"]
    assert len(cells) == 2 * len(RIG["sheet"]["rows"])
    iris = {cell["row"]: cell["iris"]["eye.L"]["visible"] for cell in cells if cell["column"] == 0}
    assert iris["eye.blink"] == 0
    assert iris["eye.half"] < iris["neutral"] <= 1
    first = cells[0]["marks"]
    corners = ["eye.L.upper.00", "eye.R.upper.00", "mouth.upper.00"]
    reference = {name: [2 * first[name]["at"][0] + 7, 2 * first[name]["at"][1] - 3] for name in corners}
    composite, report = kata.face_compare(base, reference, camera=[0, 0], image=png, size=[96, 96])
    assert composite is not None
    assert composite.startswith(PNG_MAGIC)
    assert np.isclose(report["scale"], 0.5, atol=1e-4)
    assert report["rms"] < 1e-2
    with pytest.raises(ValueError, match="no landmark chin"):
        kata.face_compare(base, {"chin": [0, 0], **reference})
    with pytest.raises(ValueError, match="coincide"):
        kata.face_compare(base, {name: [1.0, 2.0] for name in corners})
    with pytest.raises(ValueError, match="at least one edit set"):
        kata.face_sheet(base, [])
    unframed = {**RIG, "framing": []}
    with pytest.raises(ValueError, match="no face features to frame"):
        kata.face_sheet(base, views=[[0, 0]], size=[64, 64], rig=unframed)
    assert kata.face_sheet(base, views=[kata.frame(base)], size=[64, 64], rig=unframed)[0].startswith(PNG_MAGIC)
    with pytest.raises(ValueError, match="give a camera"):
        kata.face_compare(base, reference, rig={**RIG, "sheet": {**RIG["sheet"], "views": []}})


def test_blink_review_uses_the_features_present_before_brows_are_built() -> None:
    eyes = kata.eye_layers(kata.head_surface(kata.Character(), RIG["part"]))
    rows = ["neutral", "eye.blink"]
    png, sheet = kata.face_sheet(eyes, rows=rows, views=[[0, 0]], size=[64, 64])
    assert png.startswith(PNG_MAGIC)
    assert [cell["row"] for cell in sheet["cells"]] == rows
    assert sheet["missing"] == []
    neutral, blink = sheet["cells"]
    assert blink["measures"]["features"]["eye.L"]["opening"] < neutral["measures"]["features"]["eye.L"]["opening"]
    reference = {name: blink["marks"][name]["at"] for name in ["eye.L.upper.00", "eye.R.upper.00"]}
    _, comparison = kata.face_compare(eyes, reference, expression="eye.blink", camera=[0, 0], size=[64, 64])
    assert comparison["rms"] < 1e-2
    for report in (sheet, comparison, kata.face_measure(eyes)):
        assert report["missing_features"] == ["brow.L", "brow.R"]
        assert report["missing_parts"] == ["brow"]
        assert report["missing_irises"] == []
    with pytest.raises(kata.KataError, match="brow"):
        kata.face_sheet(eyes, rows=rows, rig=RIG)
    with pytest.raises(kata.KataError, match="brow"):
        kata.face_compare(eyes, reference, rig=RIG)
    with pytest.raises(kata.KataError, match="no expression"):
        kata.face_sheet(eyes, rows=["typo"])


def test_sheet_omits_only_features_and_spans_dependent_on_a_missing_landmark_chain(base: kata.Character) -> None:
    skin = base.part(RIG["part"])
    marks = {name: value for name, value in skin.landmarks.items() if not name.startswith("eye.L.upper")}
    partial_face = base.with_part(RIG["part"], skin.replace(landmarks=marks))
    _, sheet = kata.face_sheet(partial_face, rows=["eye.blink"], views=[[0, 0]], size=[64, 64])
    assert sheet["missing_features"] == ["eye.L", "brow.L"]
    assert sheet["missing_parts"] == []
    measures = sheet["cells"][0]["measures"]
    assert "eye_gap" not in measures["spans"]
    assert set(measures["features"]) == {"eye.R", "brow.R", "mouth", "nose"}


def test_head_sheet_reports_missing_rows_and_returns_a_runnable_selection(
    tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    head = kata.head_surface(kata.Character(), RIG["part"])
    head.save(tmp_path / "head.glb")
    controls = {**SET, "controls": {"tilt": CONTROLS["eye_tilt"]}}
    edits = [{}, {"tilt": 0.1}]
    (tmp_path / "controls.json").write_text(json.dumps(controls))
    (tmp_path / "edits.json").write_text(json.dumps(edits))
    sheet = cli_json(
        "face",
        "sheet",
        "head.glb",
        "out.png",
        "--views=[[0, 0]]",
        "--size=[64,64]",
        "--edits=edits.json",
        "--control_set=controls.json",
        cwd=tmp_path,
    )
    assert sheet["missing"] == [name for name in RIG["sheet"]["rows"] if name != "neutral"]
    assert sheet["missing_irises"] == ["eye.L.iris", "eye.R.iris"]
    assert sheet["cells"][0]["iris"] == {}
    assert sheet["next"]["op"] == "face_sheet"
    assert sheet["next"]["args"]["rows"] == ["neutral"]
    png, retry = kata.face_sheet(head, **sheet["next"]["args"])
    assert png.startswith(PNG_MAGIC)
    assert [cell["edits"] for cell in retry["cells"]] == edits
    assert retry["missing"] == []
    with pytest.raises(kata.KataError, match=r"eye\.blink.*neutral"):
        kata.face_sheet(head, rows=["eye.blink"])


def test_cli_edits_measures_and_draws_the_face(
    base: kata.Character,
    tmp_path: Path,
    cli: Callable[..., subprocess.CompletedProcess[str]],
    cli_json: Callable[..., Any],
) -> None:
    base.save(tmp_path / "base.glb")
    (tmp_path / "edits.json").write_text(json.dumps({"eye_tilt": 4}))
    run = partial(cli_json, cwd=tmp_path)

    receipt = run("deform", "run", "base.glb", "out.glb", "--controls=edits.json")
    assert receipt["undeclared_measures"] == []
    assert run("face", "measure", "out.glb")["unclosed"] == []
    cells = run("face", "sheet", "out.glb", "sheet.png", '--rows=["eye.blink"]', "--size=[64,64]")
    assert len(cells["cells"]) == len(RIG["sheet"]["views"])
    assert (tmp_path / "sheet.png").read_bytes().startswith(PNG_MAGIC)
    assert run("face", "rig")["features"].keys() == RIG["features"].keys()
    assert cli("face", "measure", cwd=tmp_path).returncode == 2


def test_cli_pipes_chain_verbs_like_files(base: kata.Character, tmp_path: Path, binary: Path) -> None:
    base.save(tmp_path / "base.glb")
    (tmp_path / "edits.json").write_text(json.dumps({"eye_tilt": 4}))
    (tmp_path / "pose.json").write_text(json.dumps({"name": "look", "bones": {EYES[0]: LOOKS[0]}}))
    steps = [
        ["model", "pose", "base.glb", "-", "--pose=pose.json"],
        ["deform", "run", "-", "-", "--controls=edits.json"],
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
    edited = call("deform", "run", "posed.glb", "edited.glb", "--controls=edits.json")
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


@pytest.mark.local_resource
@pytest.mark.parametrize("file", [*VRM_FILES, *MATURE], ids=lambda file: file.stem)
def test_the_default_face_controls_run_on_annotated_real_characters(file: Path) -> None:
    character = kata.annotate(kata.load(file)[0]).value
    found = set(character.part(RIG["part"]).landmarks) if RIG["part"] in character.parts() else set()
    if lost := {"eye.L.inner", "eye.R.inner", "mouth.L", "nose.tip"} - found:
        pytest.skip(f"annotate found no {sorted(lost)} on {RIG['part']}")
    report = kata.face_measure(character)
    assert report["unclosed"] == []
    edits = {name: control["range"][1] / 2 for name, control in CONTROLS.items()}
    edited, receipt = kata.deform(character, controls=edits)
    assert receipt["folds"]["factor"] > 0
    assert (receipt["unmeasured"], receipt["undeclared_measures"]) == ({}, [])
    assert set(receipt["measures"]) >= {"eye_gap", "mouth.width", "jaw_width", "brow.L.level"}
    assert character.mapping["bones"]["head"] not in receipt["joints"]
    assert kata.face_measure(edited)["unclosed"] == []


@pytest.mark.local_resource
@pytest.mark.parametrize("base", BASES, ids=lambda base: base["name"])
def test_every_default_control_runs_on_every_listed_base(base: dict[str, Any]) -> None:
    character = kata.annotate(kata.load(base["path"])[0]).value
    assert kata.face_measure(character)["unclosed"] == []
    for name, control in SET["controls"].items():
        _, receipt = kata.deform(character, controls={name: control["range"][1] / 2})
        assert receipt["folds"]["factor"] > 0, name
        assert (receipt["unmeasured"], receipt["undeclared_measures"]) == ({}, []), name
    tilted, receipt = kata.deform(character, controls={"eye_tilt": 3})
    assert np.allclose([now - was for was, now in (receipt["measures"][f"eye.{s}.tilt"] for s in "LR")], 3, atol=0.1)
    assert kata.face_measure(tilted)["unclosed"] == []


def test_sheet_distinguishes_left_and_right_iris_on_one_mesh(base: kata.Character) -> None:
    _, sheet = kata.face_sheet(base, rows=["eye.blink.L"], views=[[0, 0]], size=[192, 192])
    iris = sheet["cells"][0]["iris"]
    assert iris["eye.L"]["visible"] == 0 < iris["eye.R"]["visible"]


def test_narrowing_a_broad_mouth_does_not_pull_in_the_chin(base: kata.Character) -> None:
    mouth = neutral(base)["features"]["mouth"]
    center = np.array(mouth["center"])
    # Sample the lower contour just beyond the lip corners, in units of the mouth width.
    probes = center + mouth["width"] * np.array([[0.83, -0.4, -0.48], [-0.83, -0.4, -0.48]])
    moved = kata.deform_displace(base, probes, controls={"mouth_width": -0.2})
    np.testing.assert_allclose(moved, probes, atol=1e-7)
