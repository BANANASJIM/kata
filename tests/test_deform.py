import json
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import VRM_FILES, crossings, data, drifts, gltf_json, meetings, resolved
from tests.synthetic import RING, face, figure

SET: dict[str, Any] = kata.deform_controls()
BODY = {name: c for name, c in SET["controls"].items() if "head.face" not in json.dumps(c["terms"])}
GATE = data("deform-gate")
JAW_WIDTH = "jaw_width"
SKIN = "body.skin"
FACE = "head.face"


@pytest.fixture(scope="module", name="character")
def figure_character() -> kata.Character:
    return figure()


@pytest.fixture(scope="module", name="head")
def face_character() -> kata.Character:
    return face()


Counts = dict[tuple[str, str, str, str], int]


def counted(character: kata.Character, poses: list[dict[str, Any]]) -> Counts:
    found = meetings(character, poses).items()
    return {(pose, kind, a, b): len(rows) for (pose, a, b), hits in found for kind, rows in hits.items()}


def gate(
    before: Counts,
    after: Counts,
    moved: set[str],
    poses: list[dict[str, Any]],
    skin: dict[str, int],
) -> list[dict[str, Any]]:
    bent = {
        pose["name"]
        for pose in poses
        if any(
            abs(pose.get("bones", {}).get(bone, {}).get("degrees", 0)) > GATE["flexion_degrees"]
            for bone in GATE["flexors"]
        )
    }
    creases = []
    failures = []
    for kind, a, b in {tuple(of) for _, *of in before | after}:
        was, now = ({p: n for (p, *of), n in side.items() if of == [kind, a, b]} for side in (before, after))
        old, new = sum(was.values()), sum(now.values())
        if not moved.intersection((a, b)) or new <= old:
            continue
        change = {"kind": kind, "a": a, "b": b, "before": old, "after": new}
        if {p for p in was | now if was.get(p, 0) != now.get(p, 0)} <= bent and a in skin and skin[a] == skin.get(b):
            creases.append(change)
        elif new > old + max(GATE["k"], GATE["epsilon"] * old):
            failures.append(change)
    assert not failures, failures
    return creases


def vertices(part: kata.Part, region: str) -> np.ndarray:
    return np.unique(part.indices[part.regions[region]])


def joint(character: kata.Character, name: str) -> np.ndarray:
    skeleton = character.skeleton
    assert skeleton is not None
    return np.asarray(kata.world_matrices(character)[skeleton.names.index(character.mapping["bones"][name]), :3, 3])


def legging(character: kata.Character, side: str) -> dict[str, Any]:
    body = character.part(SKIN)
    hip, knee, ankle = (joint(character, f"{bone}.{side}") for bone in ("thigh", "shin", "foot"))
    leg = body.positions[vertices(body, f"leg.{side}")]
    leg = leg[leg[:, 0] * np.sign(hip[0]) > 0]
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rows = []
    for y in np.linspace(ankle[1] + 0.04, knee[1] + 0.15, 12):
        a, b = (ankle, knee) if y < knee[1] else (knee, hip)
        center = a + (b - a) * (y - a[1]) / (b[1] - a[1])
        ring = leg[np.argsort(np.abs(leg[:, 1] - y))[:48]]
        radius = np.linalg.norm((ring - center)[:, [0, 2]], axis=1).max() + 0.004
        circle = np.stack([np.cos(angles), np.zeros_like(angles), -np.sin(angles)], 1)
        rows.append({"points": (center + radius * circle).tolist(), "clearance": 0.003})
    return {"body": SKIN, "layer": 1, "rows": rows}


def dressed(character: kata.Character) -> kata.Character:
    for side in ("L", "R"):
        character = kata.garment_shell(character, f"legging.{side}", legging(character, side))
    return character


def test_jaw_reshape_keeps_closures_and_a_custom_field_reports_the_jaw_width(head: kata.Character) -> None:
    character = head
    face = kata.face_measure(character)["expressions"]
    for value in SET["controls"][JAW_WIDTH]["range"]:
        edited, receipt = kata.deform(character, controls={JAW_WIDTH: value})
        assert (receipt["undeclared_measures"], receipt["unclosed"]) == ([], [])
        was, now = receipt["measures"][JAW_WIDTH]
        assert 0 < (now / was - 1) / value <= 1
        after = kata.face_measure(edited)["expressions"]
        for name, measures in face.items():
            for feature in ("mouth", "eye.L", "eye.R"):
                assert after[name]["features"][feature]["opening"] == measures["features"][feature]["opening"]
        assert not crossings(edited, resolved(edited))
        assert not drifts(edited, resolved(edited))
    field = {
        "terms": [
            {
                "at": {"landmark": [FACE, "mouth.lower"]},
                "extent": 0.06,
                "shape": [2, 1, 1.5],
                "falloff": [0.4, 1.0],
                "scale": [0.12, 0, 0],
                "parts": [FACE],
            }
        ],
        "changes": [JAW_WIDTH, "mouth"],
    }
    edited, receipt = kata.deform(character, field)
    assert receipt["measures"][JAW_WIDTH][1] > receipt["measures"][JAW_WIDTH][0]
    assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["joints"]) == ([], [], {})
    assert kata.face_measure(edited)["unclosed"] == []
    assert not crossings(edited, resolved(edited))
    assert not drifts(edited, resolved(edited))


def test_lowering_the_knee_moves_contour_and_joint_and_the_legging_follows(character: kata.Character) -> None:
    character = dressed(character)
    lower = {"knee_height": -0.02}
    carried, receipt = kata.deform(character, controls=lower)
    assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["hints"]) == ([], [], [])
    assert set(receipt["moved"]) == {SKIN, "legging.L", "legging.R"}
    body, before = carried.part(SKIN), character.part(SKIN)
    knee = joint(character, "shin.L")
    thigh = knee - joint(character, "thigh.L")
    down = 0.02 * thigh / np.linalg.norm(thigh)
    shift = joint(carried, "shin.L") - knee
    assert np.allclose(shift, down, atol=2e-4)
    near = np.linalg.norm(before.positions - knee, axis=1) < 0.06
    assert np.allclose(body.positions[near] - before.positions[near], shift, atol=2e-4)
    assert np.isclose(receipt["measures"]["thigh.L"][1] - receipt["measures"]["thigh.L"][0], 0.02, atol=5e-4)
    assert receipt["joint_skin_mismatch"] == {}
    refit, body_only = kata.deform(character, {"parts": [SKIN]}, controls=lower)
    assert set(body_only["moved"]) == {SKIN}
    for path in ("legging.L", "legging.R"):
        refit, followed = kata.follow(refit, path, was=character)
        assert followed["moved"][path]["max"] == pytest.approx(0.02, abs=5e-4)
        refit, _ = kata.clearance(refit, path, SKIN, 0.003)
        part = refit.part(path)
        skin = kata.transfer_weights(refit, SKIN, part.positions)
        refit = refit.with_part(path, part.replace(joints=skin["joints"], weights=skin["weights"]))
        gap = kata.closest_points(refit, SKIN, refit.part(path).positions)["distance"]
        assert gap.min() >= 0.003 - 1e-6


def test_surface_distance_keeps_an_edit_off_the_next_finger(character: kata.Character) -> None:
    body = character.part(SKIN)
    term = {
        "at": {"joint": "finger.L.index.03"},
        "extent": [{"joint": "finger.L.index.02"}, {"joint": "finger.L.index.03"}],
        "falloff": [0.5, 2.0],
        "move": [0, 0.004, 0],
    }
    moved = {}
    for geodesic in ([], [SKIN]):
        edited, _ = kata.deform(character, {"terms": [{**term, "geodesic": geodesic}]})
        step = np.linalg.norm(edited.part(SKIN).positions - body.positions, axis=1)
        moved[bool(geodesic)] = {finger: step[vertices(body, finger)].max() for finger in ("Index.L", "Middle.L")}
        predicted = kata.deform_displace(
            character, body.positions, {"terms": [{**term, "geodesic": geodesic}]}, path=SKIN
        )
        assert np.array_equal(predicted, edited.part(SKIN).positions)
    assert moved[False]["Index.L"] == moved[True]["Index.L"] == pytest.approx(0.004, abs=1e-6)
    assert moved[False]["Middle.L"] > 0.002
    assert moved[True]["Middle.L"] == 0


def test_deform_is_deterministic_and_local(character: kata.Character, tmp_path: Path) -> None:
    controls = {"shoulder_width": 0.01, "knee_height": 0.01}
    edited, receipt = kata.deform(character, controls=controls)
    again, _ = kata.deform(character, controls=controls)
    edited.save(tmp_path / "a.glb")
    again.save(tmp_path / "b.glb")
    reloaded, _ = kata.load(tmp_path / "a.glb")
    assert reloaded.mapping == edited.mapping == character.mapping
    assert kata.diff(edited, reloaded).changed == []
    assert kata.diff(edited, reloaded).removed == []
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()
    assert kata.diff(character, kata.deform(character, controls={"knee_height": 0.0})[0]).changed == []
    changed = {field.split("/")[0] for field in kata.diff(character, edited).changed}
    assert changed == set(receipt["moved"]) | {"skeleton"}
    body, was = edited.part(SKIN), character.part(SKIN)
    step = kata.recipe(reloaded, SKIN)["steps"][-1]
    assert step["op"] == "deform@2"
    assert step["params"]["controls"] == controls
    assert step["kept"]
    assert not step["replayable"]
    assert "skeleton" in step["blocked"]
    assert receipt["blocked"][f"{SKIN}:{step['step']}"] == step["blocked"]
    assert receipt["next"]["op"] == "deform"
    assert not kata.diff(kata.deform(character, **receipt["next"]["args"]), edited).changed
    assert receipt["bound"] == pytest.approx(0.01, abs=1e-6)
    for region in ("face", "scalp", "foot.L"):
        far = vertices(was, region)
        assert np.array_equal(body.positions[far], was.positions[far]), region
    rest = kata.evaluate(edited)
    for path in edited.parts():
        assert np.allclose(rest[path], edited.part(path).positions, atol=1e-6), path


def test_preview_and_edit_resolve_the_same_mapping_and_allow_a_temporary_override() -> None:
    character = sample().with_mapping({"bones": {"head": "spine"}})
    field = {"terms": [{"at": {"joint": "head"}, "extent": 0.25, "falloff": [0.7, 1], "move": [0.01, 0, 0]}]}
    points = character.part("body").positions
    for override, shift in [(None, 0.0), ({"bones": {"head": "head"}}, 0.01)]:
        preview = kata.deform_displace(character, points, field, path="body", mapping=override)
        edited, receipt = kata.deform(character, field, mapping=override)
        assert np.array_equal(edited.part("body").positions, preview)
        assert np.allclose(preview - points, [shift, 0, 0])
        assert edited.mapping == character.mapping
        assert ("mapping: the character's own" in receipt["defaults"]) == (override is None)


def test_body_controls_move_what_they_declare(character: kata.Character) -> None:
    for name, control in BODY.items():
        for value in control["range"]:
            _, receipt = kata.deform(character, controls={name: value})
            assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["unmeasured"]) == ([], [], {}), name
            assert set(receipt["measures"]) <= set(control["changes"]), name
            assert control["changes"][0] in receipt["measures"], name
    _, receipt = kata.deform(character, controls={"waist_width": 0.5})
    assert receipt["hints"] == ["waist_width=0.5 is outside the typical range -0.1..0.1 ratio"]
    with pytest.raises(ValueError, match="no control neck; controls: brow_angle"):
        kata.deform(character, controls={"neck": 0.1})


def test_displacement_arrays_report_what_their_transport_cannot_carry(head: kata.Character) -> None:
    character = head
    skin = character.part(FACE)
    grown = kata.deform_displace(character, skin.positions, controls={"eye_size": 0.1}, path=FACE) - skin.positions
    edited, surface = kata.deform(character, displacements={FACE: grown})
    assert np.allclose(edited.part(FACE).positions, skin.positions + grown)
    assert surface["unclosed"] == []
    assert surface["defaults"] == ["control_set: bundled", "mapping: the character's own", "transport: surface"]
    assert "head" in surface["transport"]["joints"]
    assert surface["transport"]["morphs"] == {}
    _, vertex = kata.deform(character, displacements={FACE: 2 * grown}, transport="vertex")
    assert {entry["morph"] for entry in vertex["unclosed"]} >= {"eye.blink"}
    assert "eye.blink" in vertex["transport"]["morphs"][FACE]
    with pytest.raises(ValueError, match=f"displacements for {FACE} has 1 rows; the part has"):
        kata.deform(character, displacements={FACE: [[0, 0, 0]]})


def test_hair_and_garments_record_attachments_and_follow_the_surface(character: kata.Character) -> None:
    crown = kata.closest_points(character, SKIN, [joint(character, "head") + np.array([0, 0.2, 0])], "scalp")
    root = crown["point"][0]
    group = {
        "head": "head",
        "guides": {"lock": {"points": [root.tolist(), (root + np.array([0, 0.05, 0.02])).tolist()], "width": 0.02}},
        "surface": {"part": SKIN, "region": "scalp"},
    }
    character = kata.garment_shell(kata.hair_cards(character, "hair.lock", group), "legging.L", legging(character, "L"))
    hair = character.part("hair.lock")
    assert hair.attributes["_ANCHOR"].shape == (len(hair.positions), 4)
    assert len({tuple(row) for row in hair.attributes["_ANCHOR"]}) == 1
    assert character.relations["attachments"] == [
        {"part": "hair.lock", "surface": SKIN},
        {"part": "legging.L", "surface": SKIN},
    ]
    raise_crown = {
        "terms": [{"at": {"point": root.tolist()}, "extent": 0.08, "falloff": [0.5, 1.5], "move": [0, 0.005, 0]}],
        "parts": [SKIN],
    }
    edited, receipt = kata.deform(character, raise_crown)
    assert "hair.lock" not in receipt["moved"]
    followed, report = kata.follow(edited, "hair.lock", was=character)
    step = followed.part("hair.lock").positions - hair.positions
    assert np.allclose(step, [0, 0.005, 0], atol=2e-4)
    assert report["diff"]["changed"] == ["hair.lock/positions", "hair.lock/recipe"]
    attached, _ = kata.attach(character, "hair.lock", SKIN)
    assert len({tuple(row) for row in attached.part("hair.lock").attributes["_ANCHOR"]}) > 1
    with pytest.raises(ValueError, match=f"{SKIN} is attached to no surface; attach it first"):
        kata.follow(character, SKIN, was=character)


def test_cli_deforms_previews_and_refits(
    character: kata.Character, tmp_path: Path, binary: Path, cli_json: Callable[..., Any]
) -> None:
    dressed(character).save(tmp_path / "base.glb")
    (tmp_path / "controls.json").write_text(json.dumps({"knee_height": -0.01}))
    (tmp_path / "field.json").write_text(json.dumps({"parts": [SKIN]}))
    knee = joint(character, "shin.L").tolist()
    (tmp_path / "points.json").write_text(json.dumps([knee]))
    run = partial(cli_json, cwd=tmp_path)

    receipt = run(
        "deform",
        "run",
        "base.glb",
        "out.glb",
        "--controls=controls.json",
        "--field=field.json",
    )
    assert set(receipt["moved"]) == {SKIN}
    [moved] = run("deform", "displace", "base.glb", "--points=points.json", "--controls=controls.json")
    assert np.allclose(np.subtract(moved, knee), [0, -0.01, 0], atol=5e-4)
    assert run("deform", "controls")["controls"].keys() == SET["controls"].keys()
    followed = run("surface", "follow", "out.glb", "followed.glb", "--path=legging.L", "--was=base.glb")
    assert "legging.L/positions" in followed["diff"]["changed"]
    cleared = run(
        "surface",
        "clearance",
        "followed.glb",
        "cleared.glb",
        "--path=legging.L",
        f"--surface={SKIN}",
        "--clearance=0.003",
    )
    assert "diff" in cleared
    source = b""
    for args, expected in [
        (
            [
                "deform",
                "run",
                "base.glb",
                "-",
                "--controls=controls.json",
                "--field=field.json",
            ],
            "out.glb",
        ),
        (["surface", "follow", "-", "-", "--path=legging.L", "--was=base.glb"], "followed.glb"),
        (
            ["surface", "clearance", "-", "-", "--path=legging.L", f"--surface={SKIN}", "--clearance=0.003"],
            "cleared.glb",
        ),
    ]:
        result = subprocess.run([binary, *args], input=source, capture_output=True, cwd=tmp_path, check=True)  # noqa: S603
        assert result.stdout == (tmp_path / expected).read_bytes()
        assert "report" in json.loads(result.stderr.splitlines()[-1])
        source = result.stdout


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_joint_anchored_deform_works_on_a_ready_made_vrm(file: Path) -> None:
    character, _ = kata.load(file)
    root = gltf_json(file)
    assert {"thigh.L", "shin.L", "foot.L"} <= character.mapping["bones"].keys()
    skin = {
        path: node["mesh"]
        for node in root["nodes"]
        if "mesh" in node
        for path in character.parts()
        if path.startswith(node["name"] + ".") and "_SKIN" in path
    }
    morphs: dict[str, list[dict[str, Any]]] = {}
    for path in character.parts():
        for name in character.part(path).morphs:
            morphs.setdefault(name, []).append({"part": path, "morph": name, "weight": 1.0})
    poses = resolved(character)
    poses += [{"name": f"morph.{name}", "morphs": binds} for name, binds in sorted(morphs.items())]
    assert "squat_120" in {pose["name"] for pose in poses}
    baseline = counted(character, poses)
    knee, receipt = kata.deform(character, controls={"knee_height": -0.02})
    assert knee.mapping == character.mapping
    moved = set(receipt["moved"])
    assert receipt["folds"]["factor"] == 1
    assert receipt["measures"]["knee_height.L"][1] == pytest.approx(
        receipt["measures"]["knee_height.L"][0] - 0.02, abs=1e-3
    )
    jaw = {
        "terms": [
            {
                "at": {"joint": "head"},
                "extent": [{"joint": "neck"}, {"joint": "head"}],
                "shape": [1.5, 1, 1.5],
                "falloff": [0.3, 1.0],
                "scale": [0.05, 0, 0],
            }
        ]
    }
    edited, receipt = kata.deform(knee, jaw)
    assert receipt["unclosed"] == []
    carried = [
        path
        for path in character.parts()
        if any(
            not np.array_equal(morph.positions, character.part(path).morphs[name].positions)
            for name, morph in edited.part(path).morphs.items()
        )
    ]
    assert carried
    after = counted(knee, poses)
    creases = gate(baseline, after, moved, poses, skin)
    print(file.stem, sum(baseline.values()), sum(after.values()), "flexion contacts", creases)  # noqa: T201


def test_combined_eye_controls_backtrack_and_preview_the_applied_edit(head: kata.Character) -> None:
    character = head
    edits = {"eye_size": 0.1, "eye_spacing": 0.0035, "eye_height": 0.003, "eye_outer_reach": 0.003}
    edited, receipt = kata.deform(character, controls=edits)
    folds = receipt["folds"]
    assert folds["requested"]["min_determinant"] < 0 < folds["applied"]["min_determinant"]
    assert folds["requested"]["inverted"] > 0
    assert 0 < folds["factor"] < 1
    assert folds["applied"]["inverted"] == folds["applied"]["collapsed"] == 0
    assert np.array_equal(
        kata.deform_displace(character, character.part(FACE).positions, controls=edits, path=FACE),
        edited.part(FACE).positions,
    )


def test_waist_respects_arm_skin_and_reports_a_locked_joint(character: kata.Character) -> None:
    edited, receipt = kata.deform(character, controls={"waist_width": 0.1})
    elbow = joint(character, "forearm.L")
    near = np.linalg.norm(character.part(SKIN).positions - elbow, axis=1) < 0.03
    delta = edited.part(SKIN).positions - character.part(SKIN).positions
    assert np.all(delta[near] == 0)
    assert np.array_equal(joint(edited, "forearm.L"), elbow)
    assert receipt["joint_skin_mismatch"] == {}
    waist = 3 * RING + np.arange(RING)
    mirrored = 3 * RING + (RING // 2 - np.arange(RING)) % RING
    assert np.abs(delta[waist]).max() > 0
    assert np.allclose(delta[waist], delta[mirrored] * [-1, 1, 1], atol=1e-6)
    _, locked = kata.deform(character, {"joints": []}, controls={"knee_height": -0.02})
    assert locked["joints"] == {}
    assert locked["joint_skin_mismatch"][character.mapping["bones"]["shin.L"]] == pytest.approx(0.02, abs=1e-4)


def test_shared_target_geodesic_and_contacts_on_the_other_surface() -> None:
    # Row zero is the closest point to the origin, but belongs to another primitive.
    part = kata.Part(
        np.array([[0, 0, 0], [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 2], [0.5, 0, 2], [0, 0.5, 2]]),
        [[1, 2, 3], [4, 5, 6]],
        normals=[[0, 1, 0]] * 7,
        morphs={"land": kata.Morph([[0, 0, 0]] * 4 + [[0, 0, -2]] * 3, normals=[[0, -1, 1]] * 7)},
    )
    character = kata.Character().with_part("skin", part)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [0, 1], "move": [0, 0, 0.1], "geodesic": ["skin"]}
    edited, receipt = kata.deform(character, {"terms": [term]})
    skin = edited.part("skin")
    target = skin.positions + skin.morphs["land"].positions
    assert np.isfinite(target).all()
    assert np.allclose(target[1:4], target[4:], atol=1e-7)
    assert skin.positions[2, 2] == pytest.approx(0.05)
    assert np.all(skin.positions[4:] == part.positions[4:])
    assert np.all(skin.positions[0] == part.positions[0])
    for old, new in [(part.normals, skin.normals), (part.morphs["land"].normals, skin.morphs["land"].normals)]:
        assert old is not None
        assert new is not None
        assert np.array_equal(new[0], old[0])
    assert receipt["unreachable"] == {"skin": [0.5]}
    assert receipt["unclosed"] == []
    _, vertex = kata.deform(character, displacements={"skin": [[0, 0, 0.05]] * 4 + [[0, 0, 0]] * 3}, transport="vertex")
    assert vertex["unclosed"][0]["opening"] == pytest.approx(0.05)


def test_invalid_field_and_attachment_inputs_are_rejected() -> None:
    part = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    character = kata.Character().with_part("skin", part).with_part("badge", part)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [0, 1]}
    invalid: list[tuple[dict[str, Any], str]] = [
        ({"extent": 0}, "positive"),
        ({"shape": [0, 1, 2]}, "positive"),
        ({"falloff": [1, 1]}, "ordered"),
        ({"falloff": [2, 1]}, "ordered"),
        ({"frame": {"axes": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]}}, "orthonormal"),
        ({"frame": {"axes": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}}, "right-handed"),
    ]
    for change, reason in invalid:
        with pytest.raises(ValueError, match=reason):
            kata.deform(character, {"terms": [{**term, **change}]})
    with pytest.raises(ValueError, match="non-finite"):
        kata.deform(character, displacements={"skin": [[np.nan, 0, 0]] * 3})
    attached, _ = kata.attach(character, "badge", "skin")
    broken = attached.with_part("skin", part.replace(positions=[[0, 0, 0]] * 3))
    with pytest.raises(ValueError, match="degenerate attachment face"):
        kata.follow(broken, "badge", was=attached)


def test_follow_preserves_later_edits_and_clearance_uses_open_face_orientation() -> None:
    skin = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], regions={"front": [0]})
    badge = kata.Part(
        [[0.2, 0.2, -0.001], [0.3, 0.2, -0.001], [0.2, 0.3, -0.001]], [[0, 1, 2]], normals=[[0, 1, 0]] * 3
    )
    original = kata.Character().with_part("skin", skin).with_part("badge", badge)
    attached, _ = kata.attach(original, "badge", "skin")
    cleared, _ = kata.clearance(attached, "badge", "skin", 0.003, region="front")
    assert np.allclose(cleared.part("badge").positions[:, 2], 0.003)
    same, receipt = kata.follow(cleared, "badge", was=attached)
    assert receipt["moved"] == {}
    assert receipt["diff"]["changed"] == []
    normals = same.part("badge").normals
    assert normals is not None
    assert badge.normals is not None
    assert np.array_equal(normals, badge.normals)
    raised = cleared.with_part("skin", skin.replace(positions=skin.positions + np.array([0, 0, 0.01])))
    moved, _ = kata.follow(raised, "badge", was=attached)
    assert np.allclose(moved.part("badge").positions[:, 2], 0.013)


def test_crease_exemption_is_limited_to_skin_of_one_mesh_and_deep_flexion() -> None:
    poses = kata.default_poses()["poses"]
    deep, shallow = (("squat_120", "touching", "body", "patch"), ("squat_30", "touching", "body", "patch"))
    grown = GATE["k"] + 1
    same = {"body": 1, "patch": 1}
    change = {"kind": "touching", "a": "body", "b": "patch", "before": 0, "after": grown}
    assert gate({}, {deep: grown}, {"patch"}, poses, same) == [change]
    with pytest.raises(AssertionError):
        gate({}, {deep: grown}, {"body"}, poses, {"body": 1, "patch": 2})
    with pytest.raises(AssertionError):
        gate({}, {shallow: grown}, {"body"}, poses, same)
    with pytest.raises(AssertionError):
        gate({shallow: 200}, {shallow: 221}, {"patch"}, poses, same)


def test_default_rigid_attachment_uses_only_the_declared_region() -> None:
    badge = kata.Part(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
        regions={"plate": [0]},
    )
    character = (
        kata.Character()
        .with_part("badge", badge)
        .with_relations(
            {"rigid_attachments": [{"part": "badge", "region": "plate", "joint": "root", "tolerance": 1e-5}]}
        )
    )
    term = {"at": {"point": [0, 0, 0]}, "extent": 5, "falloff": [1, 2], "scale": [1, 0, 0]}
    edited, _ = kata.deform(character, {"terms": [term]})
    plate = edited.part("badge").positions
    assert np.isfinite(plate).all()
    assert np.linalg.norm(plate[1] - plate[0]) == pytest.approx(np.linalg.norm(plate[2] - plate[0]))
    assert np.array_equal(plate[3:], [[4, 0, 0], [6, 0, 0], [4, 1, 0]])
    free, _ = kata.deform(character, {"terms": [term], "rigid": []})
    assert np.array_equal(free.part("badge").positions[1], [2, 0, 0])


def test_array_fold_retries_the_original_displacement() -> None:
    skin = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    original = kata.Character().with_part("skin", skin)
    edited, receipt = kata.deform(original, displacements={"skin": [[0, 0, 0], [-2, 0, 0], [0, 0, 0]]})
    folds = receipt["folds"]
    assert folds["requested"]["min_determinant"] == pytest.approx(-1)
    assert folds["requested"]["inverted"] == 1
    assert folds["factor"] == 0.25
    assert folds["applied"]["min_determinant"] == pytest.approx(0.5)
    assert edited.part("skin").positions[1, 0] == 0.5
