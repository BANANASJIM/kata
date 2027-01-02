"""The skills in `.agents/skills` work: each example runs from an empty folder, and what it saves opens again."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import body_demo
import cloth
import cloth_demo
import hair_demo
import head_demo
import head_kit
import kata
import lines
import part_fit
import take_ref
from common import BASE, geometry
from kata.algorithms import curve, hair, mesh, skin, source, surface
from kata.core import selection

SKILLS = Path(__file__).parents[2] / ".agents" / "skills"


def furthest_mm(mine: kata.Geometry, ref: kata.Geometry) -> float:
    """How far 95 % of a surface is from the reference."""
    distance = skin.closest_points(ref, mine.point["position"])["distance"]
    return float(np.percentile(distance, 95)) * 1000


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("script", "kinds", "made"),
    [
        ("kata-head/scripts/head_demo.py", [], ["match.png", "chin.png", "head.kata"]),
        ("kata-body/scripts/body_demo.py", ["hand"], ["hand.png", "hand.kata"]),
        ("kata-body/scripts/body_demo.py", ["foot"], ["foot.png", "foot.kata"]),
        ("kata-body/scripts/body_demo.py", ["body"], ["body.png", "body.kata"]),
        ("kata-garment/scripts/cloth_demo.py", [], ["skirt.png", "pleat.png", "worn.png", "skirt.json"]),
        ("kata-hair/scripts/hair_demo.py", [], ["whole.png", "layers.png", "swept.png", "swept.kata"]),
        ("kata-rig/scripts/rig_demo.py", [], ["poses.png", "body.kata", "body.vrm", "body.glb"]),
        (
            "kata-rig/scripts/whole.py",
            ["body.start_feixiao", "head.start_nelly"],
            ["poses.png", "character.kata", "character.vrm", "character.glb"],
        ),
    ],
)
def test_the_example_runs_in_an_empty_folder(tmp_path: Path, script: str, kinds: list[str], made: list[str]) -> None:
    search = os.pathsep.join(p for p in (str(Path(kata.__file__).parents[1]), os.environ.get("PYTHONPATH")) if p)
    env = os.environ | {"PYTHONPATH": search, "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, str(SKILLS / script), "out", *kinds]
    run = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)  # noqa: S603
    assert run.returncode == 0, run.stderr
    assert not [name for name in made if not (tmp_path / "out" / name).exists()]


def test_a_face_follows_the_reference_and_keeps_only_its_own_curves() -> None:
    library = kata.Library(BASE)
    ref, head, chin = head_demo.make(library)
    ears = [f"{name}.{side}" for name in ("ear", "ear_back") for side in "LR"]
    mine, nelly = (head_demo.outside(geometry(c, head_kit.SKIN), *ears) for c in (head, head_kit.start(library)))
    assert furthest_mm(mine, ref) < 0.5
    assert furthest_mm(nelly, ref) > 5, "the head was there already"
    step = next(e for e in chin.recipe.entries if e.id == "match")
    curves = step.parameters["settings"]["curves"].values()
    places = np.array([p for line in curves for p in line["curve"]["controls"].values()])
    lone = np.repeat(np.arange(len(ref.point["id"])), 3)  # each point as a triangle of its own
    to_points = skin.closest_points(kata.Geometry.polygons(ref.point["position"], lone), places)["distance"]
    assert np.median(to_points) > 0.0002, "the curves go through points of the reference"
    assert len(places) < len(ref.point["id"]) / 10


def test_a_hand_follows_the_reference(tmp_path: Path) -> None:
    library = part_fit.body_library(tmp_path / "library")
    ref, c, report = body_demo.make("hand", library)
    assert report["clean"]
    assert report["replay_mm"] < 0.01
    assert furthest_mm(geometry(c, "skin"), ref) < 0.2
    kata.save(c, tmp_path / "hand.kata", cache="none")
    again = kata.open(tmp_path / "hand.kata", part_fit.body_library(tmp_path / "library"), cache=False)
    assert not again.pending


def test_a_body_follows_the_reference(tmp_path: Path) -> None:
    ref, c, report = body_demo.make("body", part_fit.body_library(tmp_path / "library"))
    assert report["clean"]
    assert not report["join"]["warnings"]
    assert report["surface_checks"]["rollback"] == {"local_steps": 0, "reverted": False}
    v = geometry(c, "body/skin")
    trunk = np.zeros(len(v.point["id"]), bool)  # without hands and feet, which have a fit of their own
    trunk[v.corner["point"].reshape(-1, 4)[v.face["region/body"]]] = True
    seen = v.point["position"][trunk & report["regions"]["measured"]]
    assert len(seen) > 100_000
    distance = skin.closest_points(ref, seen)["distance"] * 1000
    assert np.percentile(distance, 95) < 0.4
    assert distance.max() < 3


def test_clothes_are_a_limit_and_never_skin() -> None:
    def wall(x: float) -> kata.Geometry:
        return kata.Geometry.polygons([[x, 0, 0], [x + 0.01, 0, 0], [x, 0.01, 0]], [0, 1, 2], 3)

    ref = take_ref.reference({"part/skin": wall(0), "part/coat": wall(0.02)}, {0: None}, limit={1: None})
    assert ref.mesh.face["state"].tolist() == [2, 1]
    assert ref.skin is not None
    assert len(ref.skin.face["id"]) == 1


def test_a_garment_is_drafted_followed_and_changed() -> None:
    ref = cloth_demo.someone_else()
    recipe = json.loads(json.dumps(cloth_demo.follow(ref)))
    shell = cloth.build(recipe)
    assert furthest_mm(shell, ref) < 1.2
    line = recipe["panels"]["front"]["lines"]["pleat"]["curve"]
    hem = line["controls"][line["order"][-1]]
    place = np.array(hem)
    hem[2] += 0.012
    moved = np.linalg.norm(cloth.build(recipe).point["position"] - shell.point["position"], axis=1)
    near = np.linalg.norm(shell.point["position"] - place, axis=1)
    assert moved[near < 0.005].max() > 0.006
    assert moved[near > 0.2].max() < 1e-5


def sleeve() -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """A tube of 12 columns round the X axis, 300 mm long: the last column is sewn to the first."""
    turn = np.arange(12) * np.pi / 6
    along = np.linspace(0, 0.3, 9)[:, None]
    rows = np.stack([along + 0 * turn, 0.05 * np.cos(turn) + 0 * along, 0.05 * np.sin(turn) + 0 * along], -1)
    return {"sleeve": rows}, {"sleeve": {"wrap": True}}


def recipe_of(rows: dict[str, np.ndarray], rules: dict[str, dict[str, Any]], **more: float) -> cloth.Recipe:
    """The recipe of a sheet sewn from these rows."""
    g, ids = cloth.panels(rows, rules)
    return {"panels": cloth.encode(g, ids, rules), "thickness_mm": 0.8} | more


def openings(g: kata.Geometry) -> list[int]:
    """How many points each open rim has."""
    return sorted(len(loop) for loop in mesh.boundary_loops(g))


def test_a_sleeve_closes_round_the_arm() -> None:
    recipe = recipe_of(*sleeve())
    assert openings(cloth.cage(recipe)) == [12, 12]
    assert not cloth.audit(cloth.finish(cloth.cage(recipe), recipe)[0])


def test_a_cut_takes_faces_out_down_to_the_hem() -> None:
    rows, rules = sleeve()
    rules["sleeve"]["cuts"] = [[5, 2, 5]]
    whole, cut = cloth.cage(recipe_of(*sleeve())), cloth.cage(recipe_of(rows, rules))
    assert len(whole.face["id"]) - len(cut.face["id"]) == 3 * 3
    gone = np.setdiff1d(whole.face["id"], cut.face["id"])
    middle = whole.point["position"][whole.corner["point"].reshape(-1, 4)].mean(1)[np.isin(whole.face["id"], gone)]
    assert middle[:, 0].min() > 0.3 * 5 / 8
    with pytest.raises(ValueError, match="same point order"):
        cloth.refit(whole, whole, cut, thickness_mm=0.8, half_width_mm=400)


def test_a_named_seam_stands_out() -> None:
    rows, rules = sleeve()
    rules["sleeve"]["stitch"] = [["cuff", 1.0, ["r", 4]]]
    plain = recipe_of(rows, rules)
    raised = plain | {"trim": {"seam_mm": {"cuff": 2.0}}}
    a, b = (cloth.finish(cloth.cage(r), r)[0].point["position"] for r in (plain, raised))
    radius = np.linalg.norm(b[:, 1:], axis=1) - np.linalg.norm(a[:, 1:], axis=1)
    at_seam = abs(a[:, 0] - 0.15) < 0.004
    assert radius[at_seam].max() > 0.001
    assert abs(radius[abs(a[:, 0] - 0.15) > 0.06]).max() < 1e-5
    with pytest.raises(ValueError, match="No named seam"):
        cloth.finish(cloth.cage(plain), plain | {"trim": {"seam_mm": {"collar": 2.0}}})


def test_a_garment_moves_to_another_body() -> None:
    turn, x = np.meshgrid(np.arange(24) * np.pi / 12, np.linspace(-0.1, 0.4, 26))
    i = np.arange(25 * 24).reshape(25, 24)
    faces = np.stack([i, np.roll(i, -1, 1), np.roll(i, -1, 1) + 24, i + 24], -1).ravel()

    def arm(wrist: float, shoulder: float) -> kata.Geometry:
        radius = np.interp(x, [0, 0.3], [wrist, shoulder])
        places = np.stack([x, radius * np.cos(turn), radius * np.sin(turn)], -1).reshape(-1, 3)
        return kata.Geometry.polygons(places, faces, 4)

    recipe = recipe_of(*sleeve())
    thin, thick = arm(0.045, 0.045), arm(0.045, 0.06)
    assert cloth.audit(cloth.finish(cloth.cage(recipe), recipe)[0], thick)
    g = cloth.refit(cloth.cage(recipe), thin, thick, thickness_mm=0.8, half_width_mm=500)
    assert not cloth.audit(cloth.finish(g, recipe)[0], thick)


def test_the_slit_in_the_skill_is_open_and_clean() -> None:
    text = (SKILLS / "kata-garment/SKILL.md").read_text(encoding="utf-8")
    snippet = text.split("<!-- slit -->")[1].split("```python\n")[1].split("```")[0]
    ran: dict[str, Any] = {}
    exec(snippet, ran)  # noqa: S102
    assert len(openings(ran["g"])) == 2
    hem = ran["ids"]["front"][-1, -1], ran["ids"]["back"][-1, -1]
    assert hem[0] != hem[1]


@pytest.mark.gpu
def test_the_steps_for_drawing_hair_run_one_after_another(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = (SKILLS / "kata-hair/references/draw.md").read_text(encoding="utf-8")
    steps = [block.split("```")[0] for block in text.split("```python\n")[1:]]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    made: dict[str, Any] = {}
    exec("\n".join(steps).replace("path/to/kata", SKILLS.parents[1].as_posix()), made)  # noqa: S102
    c = made["c"]
    assert not c.warnings
    assert (tmp_path / "lock.png").exists()
    assert (tmp_path / "tied.png").exists()
    seams = c.report("sheets_loft")["seams"]
    assert len(seams) == 12  # all round, the last lock with the first
    assert seams["back/edge/0"]["paths"] == ["back/11/B", "back/0/A"]
    edited = made["demo"]
    before = edited.remove("lift_tip")
    raw = geometry(before, "fit")
    changed = geometry(edited, "fit")
    mask = np.logical_or.reduce([raw.edge[f"region/row0/0/{side}"] for side in "ABT"])
    others = raw.edge["point"][~mask]
    assert len(others)
    np.testing.assert_array_equal(raw.point["position"][others], changed.point["position"][others])
    tip = raw.edge["point"][raw.edge["region/row0/0/T"]][-1, 1]
    assert changed.point["position"][tip, 0] - raw.point["position"][tip, 0] == pytest.approx(0.008)
    _, fresh = surface.extract_strands(c["hair/rows"], surface=c["head/skin"], root_direction=(0, 1, 0), samples=20)
    replay = edited.revise("trace_fit", rows=fresh["rows"])
    np.testing.assert_array_equal(geometry(replay, "fit").point["position"], changed.point["position"])
    np.testing.assert_array_equal(geometry(replay.remove("lift_tip"), "fit").point["position"], raw.point["position"])


def test_the_locks_named_in_the_hair_skill_are_taken_out_and_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (SKILLS / "kata-hair/SKILL.md").read_text(encoding="utf-8")
    monkeypatch.chdir(SKILLS.parents[1])
    monkeypatch.setattr(sys, "path", [*sys.path])
    made: dict[str, Any] = {}
    exec("\n".join(block.split("```")[0] for block in text.split("```python\n")[1:]), made)  # noqa: S102
    c = made["c"]
    report = c.report("fringe")
    assert (report["removed"], report["replaced"], report["added"]) == (["hook", "petal"], ["heart"], [])
    swept = c.remove("fringe")
    before, after = (geometry(k, "hair/outer") for k in (swept, c))
    old, left = ({key[7:] for key in g.face if key.endswith("/T")} for g in (before, after))
    assert old - left == {"hook/T", "petal/T"}
    for name in left - {"heart/T"}:
        places = [g.point["position"][selection.region_point_mask(g, name)] for g in (before, after)]
        np.testing.assert_array_equal(*places)


def test_hair_covers_the_head_and_one_lock_changes_alone(tmp_path: Path) -> None:
    c = hair_demo.opened()
    worn = hair_demo.worn(c, *hair_demo.LAYERS)
    bare = surface.coverage_raycast(worn.pop("skin"), worn, region="cranium", max_distance_m=0.3)
    assert bare["uncovered_count"] == 0
    swept = hair_demo.turned_up(c)
    before, after = geometry(c, "hair/outer"), geometry(swept, "hair/outer")
    moved = np.flatnonzero((before.point["position"] != after.point["position"]).any(1))
    faces = before.corner["point"][np.repeat(before.face["region/heart/T"], before.face["size"])]
    assert len(moved)
    assert np.isin(moved, faces).all()
    lifted = swept.apply(
        curve.curve_edit,
        "rails/fine",
        id="lift",
        curves=kata.At("rails/fine"),
        edits={"crownLoop": {"move_m": [[0, 0, 0.002, 0]]}},
    )
    assert np.any(geometry(lifted, "hair/fine").point["position"] != worn["fine"].point["position"])
    kata.save(lifted, tmp_path / "lifted.kata", cache="none")
    again = kata.open(tmp_path / "lifted.kata", kata.Library(BASE))
    np.testing.assert_array_equal(geometry(again, "hair/outer").point["position"], after.point["position"])
    restored = again.remove("sweep")
    np.testing.assert_array_equal(geometry(restored, "hair/outer").point["position"], before.point["position"])


def test_a_lock_of_your_own_lies_on_the_scalp() -> None:
    head = geometry(head_kit.start(kata.Library(BASE)), head_kit.SKIN)
    scalp = lines.Scalp(head, (0, 120, -25), [(0, 40), (90, 0), (180, -40)])
    path = [scalp.on(azimuth, elevation, -3) for azimuth, elevation in scalp.hairline(7)]
    lock = scalp.clear(lines.stroke(path, 10, 3, path[0] - scalp.center), 2)
    above = skin.closest_points(head, np.vstack(lock[:2]) / 1000)["signed_distance"] * 1000
    assert above.min() > 1
    c = lines.apply_layer(kata.Character(kata.Library(BASE)), "rim", {"rim": lock})
    rails = geometry(c, "rails/rim")
    narrowed, _ = curve.curve_edit(rails, edits={"rim": {"width_scale": 0.5}})
    i = len(lock[0]) // 2
    np.testing.assert_allclose(narrowed.point["position"][i] * 1000, (3 * lock[0][i] + lock[1][i]) / 4, atol=1e-5)


def test_a_wrong_name_is_answered_with_the_right_ones() -> None:
    c = hair_demo.opened()
    with pytest.raises(ValueError, match="did you mean 'heart'"):
        curve.curve_edit(geometry(c, "rails/outer"), edits={"hart": {"width_scale": 0.5}})
    model = {
        "part/skin": head_demo.someone_else(kata.Library(BASE)),
        "joints": {"hand.L": [0, 0, 0], "index1.L": [0, 1, 0]},
    }
    with pytest.raises(ValueError, match=r"No part 'part/skn'\. There are part/skin"):
        take_ref.reference(model, {"part/skn": None})
    with pytest.raises(ValueError, match=r"No joint 'hand_L'\. There are hand\.L"):
        take_ref.reference(model, {"part/skin": None}, ankle=("hand_L", "index1.L"))


def test_narrow_a_fitted_strip_with_an_off_centre_crest(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    support = kata.Geometry.polygons([[-1, -1, -1], [1, -1, -1], [0, 1, -1]], [[0, 1, 2]])
    base = lib.add("support", support, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "skin", id="start", value=base)
    profile = {
        "width_m": [0.04, 0.04, 0.0],
        "crest_m": [0.004, 0.004, 0.0],
        "bias": [0.4] * 3,
        "across": [[1, 0, 0]] * 3,
    }
    row = {"start": [[0, 0.2, 0]], "through": [[[0, 0.1, 0]]], "end": [[0, 0, 0]], "count": 1, "profiles": [profile]}
    c = c.apply(surface.surface_trace_guides, "lines", id="trace", surface=kata.Live("skin"), rows={"fan": row})
    with pytest.raises(ValueError, match="fan/0"):
        curve.curve_edit(geometry(c, "lines"), edits={"fan/8": {"width_scale": 0.8}})
    for width in (0.8, 0.6):
        g, _ = curve.curve_edit(geometry(c, "lines"), edits={"fan/0": {"width_scale": [1, width, width]}})
        hair.hair_sheet(g, pairs="named")
        edges = g.edge["point"][g.edge["region/fan/0/T"]]
        crest = g.point["position"][edges[len(edges) // 2, 0]]
        np.testing.assert_allclose(crest, [0.04 * 0.4 * width, 0.1, 0.004], atol=1e-6)


@pytest.mark.parametrize(("tilt", "run", "kept"), [(0, 3, []), (45, 1, ["inner0"])])
def test_close_slits_reports_the_finished_loft_for_manual_repair(tilt: int, run: int, kept: list[str]) -> None:
    a = np.radians(tilt)
    rotation = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    support = kata.Geometry.polygons(
        [[-0.05, 0, 0], [0.05, 0, 0], [0.05, 0.16, 0], [-0.05, 0.16, 0]], [[0, 1, 2, 3]], 4
    )

    support = support.replace(point={"position": (support.point["position"] @ rotation).astype(np.float32)})

    def pair(widths: list[float]) -> dict[str, Any]:
        profile = {"width_m": widths, "crest_m": [0.002] * 8 + [0.0], "bias": [0.0] * 9, "across": [[1, 0, 0]] * 9}
        sections = [[[-0.02, t, 0.02], [0.02, t, 0.02]] for t in np.linspace(0, 0.16, 9)]
        sections = (np.array(sections) @ rotation).tolist()
        return {
            "pair": {
                "start": sections[0],
                "through": sections[1:-1],
                "end": sections[-1],
                "count": 2,
                "profiles": [profile, profile],
            }
        }

    guides, _ = surface.surface_trace_guides(support, rows=pair([0.04] * 8 + [0.0]), step_m=0.007)
    ref, _ = hair.hair_sheet(guides, pairs="named")
    read: dict[str, Any] = {
        "rows": pair([0.04] * (4 - run // 2) + [0.033] * run + [0.04] * (3 - run // 2) + [0.0]),
        "tuck_m": 0.003,
        "sources": {"pair": [0, 1]},
        "inner_to_outer": {},
        "peak_width_m": {"0": 0.04, "1": 0.04},
        "unresolved": {},
        "max_deviation": 0.25,
        "max_deviation_m": 0.025,
    }
    with pytest.raises(ValueError, match="unchecked"):
        lines.close_slits(ref, None, read)  # type: ignore[arg-type]
    result = lines.close_slits(ref, support, read)
    assert result["inner"] == kept
    assert result["rows"]["pair"] == read["rows"]["pair"]
    if kept:
        assert "inner0/0" not in result["exposed_roots"]
        assert result["rows"]["inner0"]["count"] == 1
        return
    gap = result["openings"][0]
    assert gap["pair"] == ["pair/0", "pair/1"]
    assert gap["edits"]
    original, _ = surface.surface_trace_guides(support, rows=result["rows"], step_m=0.007)
    fixed, _ = curve.curve_edit(original, edits=gap["edits"])
    hair.hair_sheet(fixed, pairs="named")
