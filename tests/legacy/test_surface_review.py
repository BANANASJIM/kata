from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import head_design
from tests.legacy.test_polygons import cage
from tests.legacy.test_review_chain import PLAN
from tests.legacy.test_subd import grid

pytestmark = pytest.mark.gpu


def test_review_combines_corner_stencils_across_a_seam() -> None:
    part = cage()
    view, info = kata.subd_evaluate(part, 2, derivatives=True)
    source = kata.Character().with_part("patch", part)
    explicit = kata.Character().with_part("patch", view)
    plan = PLAN | {"subdivision": {"candidate": {"patch": 2}}}
    png, study = kata.review(source, explicit, plan=plan)
    assert png == kata.review(explicit, explicit, plan=PLAN)[0]
    gap = kata.compare(source, explicit, plan=study["plan"])
    assert gap["inputs"] == study["inputs"]
    assert gap["surface"]["all"]["candidate"]["to_reference"]["max_mm"] < 0.001
    frame = kata.review_frame(source, 0, plan=gap["plan"])
    address = gap["surface"]["all"]["candidate"]["from_reference"]["worst"]["fit"]
    assert address["level"] == 2
    hit = kata.explain(frame, sample=address)["sample"]
    assert hit["cage"]["face_id"] == part.face_ids[info["parents"][hit["polygon"]]]
    first_copy = len(set(info["samples"]))
    face = int(np.nonzero(view.indices >= first_copy)[0][0])
    weights = [0.125, 0.25, 0.625]
    anchor = {"face": face, "barycentric": weights}
    address = kata.address(source, "patch", anchor, level=2)
    hit = kata.explain(frame, sample=address, delta=(0, 1))["sample"]
    assert "sculpt" not in hit
    jac = info["jacobian"]
    expected = np.zeros(len(info["controls"]))
    for v, w in zip(view.indices[face], weights, strict=True):
        start, end = jac["offsets"][v : v + 2]
        expected[jac["indices"][start:end]] += w * np.array(jac["weights"][start:end])
    controls = hit["cage"]["controls"]
    assert len(controls) == np.count_nonzero(expected)
    for row in controls:
        assert part.point_ids[row["vertex"]] == row["point_id"]
        assert row["weight"] == pytest.approx(expected[info["columns"][row["vertex"]]], abs=1e-14)
    with pytest.raises(kata.KataError, match="stale"):
        kata.explain(frame, sample=address | {"level": 1})
    with pytest.raises(kata.KataError, match="no part"):
        kata.compare(source, explicit, plan=PLAN | {"subdivision": {"candidate": {"missing": 2}}})


def test_ring_replay_checks_the_original_plane_after_the_last_edit(tmp_path: Path) -> None:
    inserted, rows = kata.ring_insert(grid(4), {"edge": [1, 2], "fraction": 0.35})
    middle = [v for _, v, _ in rows["splits"]]
    vertex = middle[1]
    settings = {
        "fixed": [0],
        "slides": [{"vertices": middle, "normal": [2, 0, 0]}, {"vertices": [0, 1], "direction": [0, 0, 1]}],
        "stages": [{"level": 1}],
    }
    target, _ = kata.subd_evaluate(inserted, 1)
    fitted, report = kata.subd_adapt(inserted, target, settings, {})
    assert report["constraints"]["satisfied"]
    ch = kata.Character().with_part("patch", fitted)
    xyz = fitted.positions.copy()
    xyz[vertex, 2] += 0.00015
    ch.with_part("patch", fitted.replace(positions=xyz)).save(tmp_path / "patch.glb")
    loaded, _ = kata.load(tmp_path / "patch.glb")
    ring, fit, hand = [s["step"] for s in kata.recipe(loaded, "patch")["steps"][-3:]]
    change = {"edit": {"fraction": 0.5}}
    plan = kata.revise(loaded, "patch", ring, change, dry_run=True).receipt["impact"]
    assert plan["recheck"] == ["patch:" + fit]
    assert set(plan["edits"]) == {"patch:" + fit, "patch:" + hand}
    assert plan["unknown_edits"]["patch:" + hand] == [int(fitted.point_ids[vertex])]
    dry = kata.revise(loaded, "patch", ring, change, dry_run="exact")
    revised = kata.revise(loaded, "patch", ring, change)
    assert dry.receipt["constraints"] == revised.receipt["constraints"]
    assert revised.receipt["warnings"]
    assert revised.receipt["orphans"] == 0
    notes = revised.receipt["replay"]["notes"]
    assert notes["patch:" + hand]["largest_move"]["length_mm"] == pytest.approx(0.15, abs=1e-6)
    assert notes["patch:" + fit]["method"] == "transport_offsets"
    checks = revised.receipt["constraints"]["patch:" + fit]
    assert not checks["satisfied"]
    assert checks["target"] == "unknown"
    assert checks["groups"]["slides.1"]["points"] == 1
    plane = checks["groups"]["slides.0"]
    assert plane["violated"] == len(middle)
    assert plane["max_mm"] == pytest.approx(0.3, abs=1e-6)
    check_ring_hit(loaded, revised, vertex, ring)
    restored = kata.revise(revised, "patch", ring, {"edit": {"fraction": 0.35}})
    assert restored.receipt["constraints"]["patch:" + fit]["satisfied"]
    assert not kata.diff(loaded, restored).changed
    moved = kata.revise(loaded, "patch", ring, {"edit": {"edge": [0, 1]}})
    missing = moved.receipt["constraints"]["patch:" + fit]["groups"]["slides.0"]["missing_ids"]
    assert fitted.point_ids[vertex] in missing


def check_ring_hit(loaded: kata.Character, revised: kata.Edit, vertex: int, ring: str) -> None:
    plan = PLAN | {"subdivision": {"candidate": {"patch": 2}, "reference": {"patch": 2}}}
    gap = kata.compare(revised, loaded, plan=plan)
    worst = gap["worst"]["candidate"]["all"]["overlap_p95_mm"]
    frame = kata.review_frame(revised, worst["view"], plan=gap["plan"])
    pixel = kata.explain(frame, [worst["pixel"]])["hits"][0]["visible"]
    assert pixel["parameters"][0]["safe_range"] is None
    view = kata.subd_evaluate(revised.part("patch"), 2)[0]
    face, corner = np.argwhere(view.indices == vertex)[0]
    anchor = {"face": int(face), "barycentric": np.eye(3)[corner].tolist()}
    address = kata.address(revised, "patch", anchor, level=2)
    hit = kata.explain(frame, sample=address)["sample"]
    assert hit["steps"][-1]["edited_points"][0][0] == loaded.part("patch").point_ids[vertex]
    param = hit["parameters"][0]
    assert (param["step"], param["pointer"]) == (ring, "/edit/fraction")
    assert param["d_bind_m"][0] > 0
    assert all(probe["violations"] for probe in param["probes"])


def test_loft_pole_probe_replays_through_preview() -> None:
    knots = [0.0, 0.01]
    poles = [[[x, y, 0.0] for x in knots] for y in knots]
    patch = {"u": knots, "v": knots, "columns": knots, "rows": knots, "poles": poles}
    ch = kata.surface_loft(kata.Character(), "sheet", patch)
    gap = kata.compare(ch, ch, plan=PLAN | {"subdivision": {"candidate": {"sheet": 1}}})
    frame = kata.review_frame(ch, 0, plan=gap["plan"])
    address = gap["surface"]["all"]["candidate"]["to_reference"]["worst"]["fit"]
    hit = kata.explain(frame, sample=address)["sample"]
    param = next(p for p in hit["parameters"] if p["pointer"] == "/patch/poles/0/0/2")
    weight = next(c["weight"] for c in hit["cage"]["controls"] if c["vertex"] == 0)
    assert param["d_bind_m"] == pytest.approx([0.0, 0.0, weight])
    poles[0][0][2] = param["safe_range"][1]
    revised = kata.revise(ch, "sheet", param["step"], {"patch": {"poles": poles}})
    updated, _ = kata.preview(frame, revised)
    new = kata.explain(updated, sample=address)["sample"]
    assert new["cage"] == hit["cage"]
    assert new["bind_point"][2] == pytest.approx(param["probes"][1]["bind_delta_m"][2])


def test_eyelid_rim_tracks_a_head_dimension_through_the_limit_surface() -> None:
    path = "head.face"
    head = kata.head_surface(kata.Character(), path, design=head_design())
    vertex = head.receipt["rings"]["eye.L"][-1][0]
    mesh, _ = kata.subd_evaluate(head.part(path), 1)
    face, corner = np.argwhere(mesh.indices == vertex)[0]
    anchor = {"face": int(face), "barycentric": np.eye(3)[corner].tolist()}
    address = kata.address(head, path, anchor, level=1)
    plan = PLAN | {"subdivision": {"candidate": {path: 1}}}
    _, study = kata.review(head, head, plan=plan, panels=["clay"])
    frame = kata.review_frame(head, 0, plan=study["plan"])
    hit = kata.explain(frame, sample=address)["sample"]
    assert hit["regions"] == ["eye.L"]
    assert hit["cage"]["controls"][0]["vertex"] == vertex
    width = next(p for p in hit["parameters"] if p["pointer"] == "/design/controls/eye.width")
    assert width["unit"] == "design_mm"
    assert width["safe_range"][0] < width["value"] < width["safe_range"][1]
    for probe in width["probes"]:
        revised = kata.revise(head, path, width["step"], {"design": {"controls": {"eye.width": probe["value"]}}})
        skin, _ = kata.subd_evaluate(revised.part(path), 1)
        np.testing.assert_allclose(skin.positions[vertex] - mesh.positions[vertex], probe["bind_delta_m"], atol=1e-8)


def test_kept_fit_rechecks_pins_lines_and_clearance_on_final_geometry() -> None:
    layer = {"polygons": list(range(4)), "offset": [0, 0, 0.001], "region": "extra"}
    pair, _ = kata.surface_layer(grid(3), layer)
    target, _ = kata.subd_evaluate(pair, 1)
    settings = {
        "fixed": [0],
        "slides": [{"vertices": [1], "direction": [0, 0, 2]}],
        "separate": {"region": "extra", "clearance_m": 0.0005, "passes": 2},
        "stages": [{"level": 1}],
    }
    fitted, report = kata.subd_fit(pair, target, settings)
    assert report["constraints"]["satisfied"]
    ch = kata.Character().with_part("patch", fitted)
    xyz = fitted.positions.copy()
    xyz[0, 0] += 0.0001
    xyz[1] += [0.0001, 0, 0.0002]
    xyz[13, 2] -= 0.0009
    edited = ch.with_part("patch", fitted.replace(positions=xyz))
    fit, hand = kata.recipe(edited, "patch")["steps"][-2:]
    revision = kata.revise(edited, "patch", hand["step"])
    groups = revision.receipt["constraints"]["patch:" + fit["step"]]["groups"]
    assert groups["fixed"]["max_mm"] == pytest.approx(0.1, abs=1e-6)
    assert groups["slides.0"]["max_mm"] == pytest.approx(0.1, abs=1e-6)
    assert groups["separate"]["violated"] > 0
    checks = {c["name"]: c for c in revision.receipt["checks"]}
    for group in ("fixed", "slides.0", "separate"):
        row = checks[f"patch:{fit['step']}/{group}"]
        assert row["status"] == "fail"
        assert row["unit"] == "mm"
        assert row["actual"] == groups[group]["max_mm"]
