"""Pattern stations, garment edits and Stark handoff."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import garment, mesh, shape, simulate, skin, surface
from kata.core import packing
from kata.core.algorithm import registered
from kata.kernels import native


def panel(x: float = 0) -> dict[str, Any]:
    return {"rest": [1, 1], "rows": [[[x, 1, 0], [x + 1, 1, 0]], [[x, 0, 0], [x + 1, 0, 0]]], "pins": [[0, 0]]}


SINGLE = {"panels": {"a": panel()}}
PAIR: dict[str, dict[str, Any]] = {
    "panels": {"a": panel(), "b": panel(1)},
    "interfaces": {
        "left": {"edges": [{"panel": "a", "edge": "right"}]},
        "right": {"edges": [{"panel": "b", "edge": "left"}]},
    },
    "seams": {"join": ["left", "right"]},
}
FABRIC = Data(
    {"stretch_n_m": [100, 140], "shear_n_m": 30, "bend_nm": [0.001, 0.003], "density_kg_m2": 0.2, "thickness_m": 0.001}
)


@pytest.mark.parametrize(("weld", "count"), [(True, 6), (False, 8)])
def test_stations(*, weld: bool, count: int) -> None:
    g, report = garment.garment_assemble(pattern=Data(PAIR).value, weld_seams=weld, deliver=False)
    again, _ = garment.garment_assemble(pattern=PAIR, weld_seams=weld)
    np.testing.assert_array_equal(g.point["id"], again.point["id"])
    assert len(g.point["id"]) == count
    assert g.whole["deliver"] is False
    assert len(report["pinned_ids"]) == 2
    assert all((i == j) == weld for i, j in report["seams"]["join"])
    assert g.edge["seam"].sum() == (1 if weld else 2)
    assert g.face["region/a"].sum() == 2
    assert {"normal", "uv"} <= g.corner.keys()
    measures = garment.garment_measure(g, pattern=PAIR)
    assert measures["panels"]["b"]["area_m2"] == pytest.approx(1)
    assert measures["seams"]["join"]["gap_m"] == pytest.approx(0)
    anchors = garment.garment_seam_anchors(g, pattern=PAIR, seam="join", at=[0, 0.25, 1])
    for anchor, y in zip(packing.anchor_rows(g, anchors), [1, 0.75, 0], strict=True):
        tri = packing.triangles(g)[anchor["face"]]
        np.testing.assert_allclose(anchor["barycentric"] @ g.point["position"][tri], [1, y, 0])


def test_calibration_and_gravity() -> None:
    g, report = garment.garment_assemble(pattern=SINGLE)
    parts, summary = garment.garment_prepare_soft(
        g,
        FABRIC,
        calibration={"area_n_m": 2, "tension_n_m": 0.5, "bending_nm": 3},
        gravity=[0, -10, 0],
        fixed=report["pinned_ids"],
    )
    assert parts["geometry"].whole["soft"] == {"kind": "membrane", "tension_n_m": 15, "area_n_m": 240}
    body = parts["body"].value
    assert body["bending_nm"] == pytest.approx(0.006)
    assert summary["mass_kg"] == pytest.approx(0.2)
    assert set(map(int, body["loads_n"])) == set(g.point["id"])
    np.testing.assert_allclose(np.sum(list(body["loads_n"].values()), axis=0), [0, -2, 0])


def test_alignment_transports_normals_and_morphs() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    anchor = {"face": int(g.face["id"][0]), "triangle": 0, "barycentric": [1, 0, 0]}
    g = g.replace(
        whole={"landmarks": {"mark": anchor}},
        point={"morph/up": np.tile(np.array([0, 1, 0], dtype=np.float32), (4, 1))},
    )
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    expected = g.point["position"] @ rotation.T + [2, 3, 4]
    target = g.replace(point={"position": expected})
    pairs = [(int(pid), {"point_id": int(pid)}) for pid in g.point["id"]]
    moved, report = garment.garment_align(g, target, pairs=[*pairs, ("mark", "mark"), ([0, 0, 0], [2, 3, 4])])
    np.testing.assert_allclose(moved.point["position"], expected, atol=1e-6)
    np.testing.assert_allclose(moved.corner["normal"], g.corner["normal"] @ rotation.T, atol=1e-6)
    np.testing.assert_allclose(moved.point["morph/up"], g.point["morph/up"] @ rotation.T, atol=1e-6)
    assert report["residual_m"] < 1e-6


def test_pinned_fold_and_shell() -> None:
    g, r = garment.garment_assemble(pattern=SINGLE)
    fold = {"panel": "a", "line": [[0, 0], [0, 1]], "width": 0.2, "depth": 0.05}
    moved = garment.garment_fold(g, folds={"crease": fold}, pinned=r["pinned_ids"])
    np.testing.assert_array_equal(moved.point["position"][0], g.point["position"][0])
    assert abs(moved.point["position"][2, 2]) == pytest.approx(0.05)
    shell = garment.garment_shell(g, thickness_m=0.002)
    assert not set(shell.point["id"][4:]).intersection(g.point["id"])
    np.testing.assert_array_equal(shell.point["id"][:4], g.point["id"])
    assert shell.face["region/lining"].sum() == 2
    assert shell.face["region/rim"].sum() == 8


def test_hidden_cut_does_not_hide_the_fold_shell_or_skin() -> None:
    cut, _ = garment.garment_assemble(pattern=SINGLE, deliver=False)
    fold = {"panel": "a", "line": [[0, 0], [0, 1]], "width": 0.2, "depth": 0.05}
    folded = garment.garment_fold(cut, folds={"crease": fold})
    shell = garment.garment_shell(cut, thickness_m=0.002)
    source = cut.replace(point={"skin_joint": [[0]] * 4, "skin_weight": [[1.0]] * 4})
    weighted, _ = skin.transfer_weights(cut, source, method="closest")
    assert all("deliver" not in part.whole for part in (folded, shell, weighted))
    assert cut.whole["deliver"] is False


def test_directed_clearance() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    body = g.replace(point={"position": g.point["position"] - [0, 0, 0.01]})
    review = garment.garment_measure(g, g, contacts=[{"part": "body", "side": "normal", "clearance": 0.02}], body=body)
    contact = review["contacts"][0]
    assert contact["below"] == contact["tested"] == len(g.point["id"]) + len(g.face["id"])


@pytest.mark.solver
@pytest.mark.parametrize("read", [kata.Live("config"), kata.At("config", "prep")])
def test_solve_tracks_prepared_loads_and_resolution(tmp_path: Path, read: kata.Live | kata.At) -> None:
    lib = kata.Library(tmp_path / "lib")
    fabric = lib.add("fabric", FABRIC, kind="fabric", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(garment.garment_assemble, "cut", id="cut", pattern=SINGLE)
    c = c.apply(
        garment.garment_prepare_soft,
        {"geometry": "film", "body": "config"},
        id="prep",
        geometry="cut",
        fabric=fabric,
        guide_n_m=10,
        gravity=[0, 0, 0],
    )
    c = c.apply(
        simulate.soft_solve,
        {"cloth": "solved"},
        id="solve",
        bodies={"cloth": read},
        iterations=100,
        tolerance_n=1e-5,
        cloth="film",
    )
    rest = c["solved"]
    assert isinstance(rest, Data)
    loaded = c.revise("prep", gravity=[0, -9.81, 0])
    moved = loaded["solved"]
    assert isinstance(moved, Data)
    assert "solve" in loaded.receipt.recomputed
    assert np.all(moved.arrays["position"][:, 1] < rest.arrays["position"][:, 1])
    fine = loaded.revise("cut", pattern={"panels": {"a": {**panel(), "resolution": [6, 6]}}})
    result = fine["solved"]
    assert isinstance(result, Data)
    assert len(result.arrays["position"]) == 36
    path = tmp_path / "sheet.kata"
    kata.save(fine, path, cache="none")
    recipe = (path / "recipe.json").read_text()
    assert len(recipe.encode()) < 4096
    assert "tri_rest" not in recipe
    assert "loads_n" not in recipe
    reopened = kata.open(path, lib)["solved"]
    assert isinstance(reopened, Data)
    np.testing.assert_allclose(reopened.arrays["position"], result.arrays["position"])


@pytest.mark.solver
@pytest.mark.parametrize("explicit", [False, True])
def test_rigid_panel_tracks_only_requested_pins(*, explicit: bool) -> None:
    obstacle, _ = garment.garment_assemble(pattern=SINGLE)
    point = int(obstacle.point["id"][0])
    film, _ = garment.garment_prepare_soft(obstacle, FABRIC, gravity=[0, 0, 0], guide_n_m=1)
    sheet = film["geometry"].replace(point={"position": obstacle.point["position"] + [0, 0, 0.01]})
    _, report = simulate.soft_solve(
        bodies={"sheet": film["body"].value, "layer": {"thickness_m": 0.001, "fixed": [point] if explicit else []}},
        contacts=[["sheet", "layer"]],
        sheet=sheet,
        layer=obstacle,
        iterations=50,
        tolerance_n=1e-5,
    )
    reached = report["progress"]["reached"]
    assert ("layer" in reached) is explicit
    if explicit:
        assert reached["layer"]["point_id"] == point
    assert not any("layer: fixed points" in line for line in report["warnings"])


@pytest.mark.solver
def test_single_panel_equilibrium() -> None:
    g, r = garment.garment_assemble(pattern=SINGLE)
    parts, _ = garment.garment_prepare_soft(g, FABRIC, fixed=r["panel_point_ids"]["a"][:2])
    solved, _ = simulate.soft_solve(
        bodies={"cloth": parts["body"]}, iterations=100, tolerance_n=1e-5, cloth=parts["geometry"]
    )
    posed, _ = shape.place(g, solved["cloth"])
    review = garment.garment_measure(posed, pattern=SINGLE)
    assert review["self_crossings"] == 0
    assert review["panels"]["a"]["strain"]["max"] > 0


@pytest.mark.parametrize("thickness", [0.0, 0.002])
def test_shell_preserves_outer_stations_and_seam_anchors(thickness: float) -> None:
    g, _ = garment.garment_assemble(pattern=PAIR)
    anchors = garment.garment_seam_anchors(g, pattern=PAIR, seam="join", at=[0.25, 0.75])
    shell = garment.garment_shell(g, thickness_m=thickness)
    for original, expanded in [(g.point, shell.point), (g.face, shell.face)]:
        np.testing.assert_array_equal(expanded["id"][: len(original["id"])], original["id"])
        assert len(set(expanded["id"])) == len(expanded["id"])
    assert garment.garment_seam_anchors(shell, pattern=PAIR, seam="join", at=[0.25, 0.75]) == anchors
    review = garment.garment_measure(shell, pattern=PAIR)
    assert review["panels"]["a"]["displacement_p95_m"] == pytest.approx(0)
    assert review["seams"]["join"]["gap_m"] == pytest.approx(0)


@pytest.mark.parametrize("thickness", [0.0, 0.002])
def test_shell_preserves_authored_face_ids(thickness: float) -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    g = g.replace(face={"id": [41, 42]})
    shell = garment.garment_shell(g, thickness_m=thickness)
    np.testing.assert_array_equal(shell.face["id"][:2], g.face["id"])


def test_fold_uses_live_normals_after_place() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    result = Data(arrays={"id": g.point["id"], "position": g.point["position"] @ rotation.T})
    placed, _ = shape.place(g, result)
    np.testing.assert_allclose(placed.corner["normal"], g.corner["normal"] @ rotation.T, atol=1e-6)
    fold = {"panel": "a", "line": [[0, 0], [0, 1]], "width": 0.2, "depth": 0.05}
    moved = garment.garment_fold(placed, folds={"crease": fold})
    delta = moved.point["position"] - placed.point["position"]
    np.testing.assert_allclose(delta[0], 0.05 * (g.corner["normal"][0] @ rotation.T), atol=1e-7)
    stale, _ = shape.place(g, result, update_normals=False)
    np.testing.assert_array_equal(stale.corner["normal"], g.corner["normal"])
    moved_stale = garment.garment_fold(stale, folds={"crease": fold})
    np.testing.assert_allclose(moved_stale.point["position"] - stale.point["position"], delta, atol=1e-7)


def test_alignment_rejects_collapsed_targets_and_unknown_ids() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    with pytest.raises(ValueError, match="scale"):
        garment.garment_align(g, pairs=[(int(pid), [0, 0, 0]) for pid in g.point["id"]])
    with pytest.raises(ValueError, match="point_id 12345"):
        garment.garment_align(g, pairs=[({"point_id": 12345}, [0, 0, 0])])


@pytest.mark.parametrize("density", [0.0, -1.0])
def test_prepare_requires_positive_density(density: float) -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    with pytest.raises(ValueError, match="density_kg_m2"):
        garment.garment_prepare_soft(g, Data({**FABRIC.value, "density_kg_m2": density}))


def test_prepare_rejects_unknown_calibration() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    with pytest.raises(ValueError, match="area_nm"):
        garment.garment_prepare_soft(g, FABRIC, calibration={"area_nm": 1.0})


@pytest.mark.solver
def test_baste_then_weld_preserves_each_flat_cut() -> None:
    pattern = {**PAIR, "panels": {"a": panel(), "b": panel(1.02)}}
    basted = None
    for weld in (False, True):
        g, report = garment.garment_assemble(pattern=pattern, weld_seams=weld)
        if basted is not None:
            g, placed = shape.place(g, basted)
            assert placed["moved"] == 6
        left = report["panel_point_ids"]["a"]
        parts, measures = garment.garment_prepare_soft(
            g, FABRIC, fixed=[left[0], left[2]], gravity=[0, 0, 0], guide_n_m=0.01
        )
        body = parts["body"].value
        assert len(body["tri_rest"]) == 4
        assert len(body["hinges"]) == 2
        assert measures["area_m2"] == pytest.approx(2)
        pairs = report["seams"]["join"]
        seams = [] if weld else [{"bodies": ["cloth", "cloth"], "pairs": pairs, "stiffness": 1000, "tolerance": 1e-6}]
        result, info = simulate.soft_solve(
            bodies={"cloth": body}, seams=seams, iterations=100, tolerance_n=1e-6, cloth=parts["geometry"]
        )
        assert info["progress"]["converged"]
        basted = result["cloth"]
        positions = basted.arrays["position"]
        rows = dict(zip(g.point["id"], positions, strict=True))
        for a, b in pairs:
            np.testing.assert_allclose(rows[a], rows[b], atol=1e-6)
        for ids in report["panel_point_ids"].values():
            np.testing.assert_allclose(np.linalg.norm(rows[ids[0]] - rows[ids[1]]), 1, atol=1e-5)


@pytest.mark.solver
def test_grain_rotation_and_refinement() -> None:
    fabric = Data({**FABRIC.value, "stretch_n_m": [1000, 20]})

    def extension(n: int, angle: int) -> float:
        cut = {**panel(), "grain": angle, "resolution": [n, n]}
        g, report = garment.garment_assemble(pattern={"panels": {"a": cut}})
        parts, _ = garment.garment_prepare_soft(g, fabric, fixed=report["panel_point_ids"]["a"][:n])
        result, info = simulate.soft_solve(
            bodies={"cloth": parts["body"].value}, iterations=100, tolerance_n=1e-6, cloth=parts["geometry"]
        )
        assert info["progress"]["converged"]
        return -float(result["cloth"].arrays["position"][-n:, 1].mean())

    warp, weft = extension(5, 0), extension(5, 90)
    assert 0 < 2 * warp < weft
    assert extension(9, 0) == pytest.approx(warp, rel=0.05)
    assert extension(9, 90) == pytest.approx(weft, rel=0.05)


@pytest.mark.solver
def test_pair_friction_reduces_sliding_on_pinned_surface() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    floor = Geometry.polygons([[-1, -1, -0.0015], [3, -1, -0.0015], [-1, 3, -0.0015]], [0, 1, 2])
    parts, _ = garment.garment_prepare_soft(g, FABRIC, gravity=[1, 0, -9.81], guide_n_m=1)

    def slide(mu: float) -> float:
        result, info = simulate.soft_solve(
            bodies={"cloth": parts["body"].value, "floor": {"thickness_m": 0.001}},
            contacts=[["floor", "cloth"]],
            pair_friction=[mu],
            iterations=150,
            tolerance_n=1e-5,
            cloth=parts["geometry"],
            floor=floor,
        )
        assert info["progress"]["converged"]
        assert "floor" not in info["progress"]["reached"]
        assert not any("floor: fixed points" in line for line in info["warnings"])
        xyz = result["cloth"].arrays["position"]
        assert xyz[:, 2].min() > floor.point["position"][0, 2]
        return float((xyz - g.point["position"])[:, 0].mean())

    assert 0 < slide(0.5) < slide(0)


@pytest.mark.solver
def test_pressed_accordion_is_at_rest() -> None:
    pleat = {"kind": "accordion", "count": 1, "press": 0.05}
    cut = {**panel(), "rest": [1.2, 1], "resolution": [3, 5], "pleat": pleat}
    g, report = garment.garment_assemble(pattern={"panels": {"a": cut}})
    parts, _ = garment.garment_prepare_soft(g, FABRIC, fixed=report["panel_point_ids"]["a"][:5], gravity=[0, 0, 0])
    body = parts["body"].value
    assert sum(abs(h["rest_angle"]) > 1 for h in body["hinges"]) == 2
    result, info = simulate.soft_solve(
        bodies={"cloth": body}, iterations=100, tolerance_n=1e-5, cloth=parts["geometry"]
    )
    assert info["progress"]["converged"]
    np.testing.assert_allclose(result["cloth"].arrays["position"], g.point["position"], atol=1e-5)


def test_bias_cut_uses_both_diagonals() -> None:
    g, _ = garment.garment_assemble(pattern={"panels": {"a": {**panel(), "grain": 45}}})
    parts, _ = garment.garment_prepare_soft(g, FABRIC)
    pids = [int(v) for v in parts["geometry"].point["id"]]
    strands = parts["body"].value["segments"]
    stiffness = {tuple(sorted((s["a"], s["b"]))): s["stiffness_n_m"] * s["rest_m"] ** 2 for s in strands}
    expected = {
        tuple(sorted((pids[1], pids[2]))): 100,
        tuple(sorted((pids[0], pids[3]))): 140,
    }
    assert stiffness == pytest.approx(expected)


def test_garment_prepare_soft_rejects_non_finite_and_bool_params() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="gravity"):
            garment.garment_prepare_soft(g, FABRIC, gravity=[0.0, bad, 0.0])
        with pytest.raises(ValueError, match="thickness_m"):
            garment.garment_prepare_soft(g, FABRIC, thickness_m=bad)
        with pytest.raises(ValueError, match="guide_n_m"):
            garment.garment_prepare_soft(g, FABRIC, guide_n_m=bad)
    with pytest.raises(TypeError, match="gravity"):
        garment.garment_prepare_soft(g, FABRIC, gravity=[True, 0.0, 0.0])
    with pytest.raises(TypeError, match="thickness_m"):
        garment.garment_prepare_soft(g, FABRIC, thickness_m=True)
    with pytest.raises(TypeError, match="guide_n_m"):
        garment.garment_prepare_soft(g, FABRIC, guide_n_m=True)


@pytest.mark.parametrize("field", ["stretch_n_m", "bend_nm"])
def test_negative_directional_modulus_is_rejected(field: str) -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    with pytest.raises(ValueError, match=field):
        garment.garment_prepare_soft(g, Data({**FABRIC.value, field: [100, -50]}))


def test_zero_modulus_omits_inactive_yarns() -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    parts, _ = garment.garment_prepare_soft(g, Data({**FABRIC.value, "stretch_n_m": [0, 50]}))
    strands = parts["body"].value["segments"]
    assert len(strands) == 2
    assert all(s["stiffness_n_m"] > 0 and s["a"] != s["b"] for s in strands)


@pytest.mark.solver
def test_three_panels_share_a_seam_with_only_panel_interior_hinges() -> None:
    flap = {"rest": [1, 1], "rows": [[[1, 1, 0], [1, 1, 1]], [[1, 0, 0], [1, 0, 1]]]}
    pattern = {
        "panels": {**PAIR["panels"], "c": flap},
        "interfaces": {**PAIR["interfaces"], "flap": {"edges": [{"panel": "c", "edge": "left"}]}},
        "seams": {**PAIR["seams"], "third": ["left", "flap"]},
    }
    g, _ = garment.garment_assemble(pattern=pattern)
    parts, _ = garment.garment_prepare_soft(g, FABRIC, gravity=[0, 0, 0], guide_n_m=1)
    body = parts["body"].value
    assert len(body["hinges"]) == 3
    assert body["bending_nm"] > 0
    with pytest.raises(ValueError, match="more than two faces"):
        simulate.soft_solve(
            bodies={"cloth": {**body, "hinges": []}}, iterations=50, tolerance_n=1e-5, cloth=parts["geometry"]
        )
    result, info = simulate.soft_solve(bodies={"cloth": body}, iterations=50, tolerance_n=1e-5, cloth=parts["geometry"])
    assert info["progress"]["converged"]
    np.testing.assert_allclose(result["cloth"].arrays["position"], g.point["position"], atol=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("segments", {"rest_m": 0.95}),
        ("segments", {"tension_only": True}),
        ("hinges", {"rest_angle": 0.1}),
        ("hinges", {"edge_over_height": 1.5}),
    ],
)
def test_cloth_continuation_warns_when_rest_changes(field: str, change: dict[str, Any]) -> None:
    g, _ = garment.garment_assemble(pattern=SINGLE)
    parts, _ = garment.garment_prepare_soft(g, FABRIC, gravity=[0, 0, 0], guide_n_m=1)
    body = parts["body"].value
    first, _ = simulate.soft_solve(bodies={"cloth": body}, iterations=50, tolerance_n=1e-5, cloth=parts["geometry"])
    original = first["cloth"]
    head, *tail = body[field]
    changed = {**body, field: [{**head, **change}, *tail]}
    result, info = simulate.soft_solve(
        bodies={"cloth": changed}, start=original, iterations=50, tolerance_n=1e-5, cloth=parts["geometry"]
    )
    assert result["cloth"].value["rest_digest"] != original.value["rest_digest"]
    assert any("rest shape changed" in w for w in info["warnings"])


def test_quad_garment_seam_anchors_and_input_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Quad mesh with 2 quads (4 fan triangles): fan rows 1 and 3 belong to triangle=1 of faces 99 and 100.
    quads = Geometry.polygons(
        [[0, 1, 0], [1, 1, 0], [2, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 3, 4, 1], [1, 4, 5, 2]],
        4,
        face_ids=[99, 100],
    )
    fake_native = [
        {"face": 1, "barycentric": [0.25, 0.5, 0.25]},
        {"face": 3, "barycentric": [0.5, 0.25, 0.25]},
    ]
    monkeypatch.setattr(native, "garment_seam_anchors", lambda *_args: [dict(a) for a in fake_native])
    anchors = garment.garment_seam_anchors(quads, pattern=PAIR, seam="join", at=[0.25, 0.75])
    assert anchors == [
        {"face": 99, "triangle": 1, "barycentric": [0.25, 0.5, 0.25]},
        {"face": 100, "triangle": 1, "barycentric": [0.5, 0.25, 0.25]},
    ]
    assert [row["face"] for row in packing.anchor_rows(quads, anchors)] == [1, 3]

    # Non-finite or boolean density_kg_m2 and invalid fixed IDs are rejected.
    g, _ = garment.garment_assemble(pattern=SINGLE)
    for bad_density in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="density_kg_m2"):
            garment.garment_prepare_soft(g, Data({**FABRIC.value, "density_kg_m2": bad_density}))
    with pytest.raises(TypeError, match="density_kg_m2"):
        garment.garment_prepare_soft(g, Data({**FABRIC.value, "density_kg_m2": True}))
    with pytest.raises(TypeError, match="fixed"):
        garment.garment_prepare_soft(g, FABRIC, fixed=[True])
    with pytest.raises(ValueError, match="fixed"):
        garment.garment_prepare_soft(g, FABRIC, fixed=[-1])
    with pytest.raises(ValueError, match="unknown fixed"):
        garment.garment_prepare_soft(g, FABRIC, fixed=[999999])

    # Boolean point IDs are rejected in garment_align._location.
    with pytest.raises(TypeError, match="bool"):
        garment.garment_align(g, pairs=[(True, [0, 0, 0])])
    with pytest.raises(TypeError, match="bool"):
        garment.garment_align(g, pairs=[({"point_id": False}, [0, 0, 0])])


def test_garment_named_selections_and_unknown_landmark_error() -> None:
    g, report = garment.garment_assemble(pattern=SINGLE)
    top_ids = report["panel_point_ids"]["a"][:2]
    anchor = {"face": int(g.face["id"][0]), "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}
    tagged, _ = mesh.tag_region(g, "waist", line=top_ids)
    tagged = tagged.replace(whole={"landmarks": {"shoulder": anchor}})

    # garment_prepare_soft accepts named edge line and face region with bit-identical output.
    prep_named, sum_named = garment.garment_prepare_soft(tagged, FABRIC, fixed="waist")
    prep_ids, sum_ids = garment.garment_prepare_soft(tagged, FABRIC, fixed=top_ids)
    assert prep_named["body"].value == prep_ids["body"].value
    assert sum_named == sum_ids

    prep_face, _ = garment.garment_prepare_soft(tagged, FABRIC, fixed="region/a")
    prep_all, _ = garment.garment_prepare_soft(tagged, FABRIC, fixed=tagged.point["id"].tolist())
    assert prep_face["body"].value == prep_all["body"].value

    # garment_fold accepts named edge line and landmark with bit-identical output.
    fold = {"panel": "a", "line": [[0, 0], [0, 1]], "width": 0.2, "depth": 0.05}
    folded_named = garment.garment_fold(tagged, folds={"crease": fold}, pinned="waist")
    folded_ids = garment.garment_fold(tagged, folds={"crease": fold}, pinned=top_ids)
    np.testing.assert_array_equal(folded_named.point["position"], folded_ids.point["position"])

    # garment_align raises actionable ValueError (not KeyError) with typo suggestion on unknown landmark.
    with pytest.raises(
        ValueError,
        match=r"unknown landmark 'shouldr'; did you mean 'shoulder'\?; available landmarks: \['shoulder'\]",
    ):
        garment.garment_align(tagged, pairs=[("shouldr", [0.0, 0.0, 0.0])])


def test_garment_selectors_prefix_normalization_and_spec() -> None:
    g, report = garment.garment_assemble(pattern=PAIR)
    panel_a_ids = report["panel_point_ids"]["a"]
    tagged, _ = mesh.tag_region(g, "left_edge", line=[panel_a_ids[0], panel_a_ids[2]])
    tagged, _ = mesh.tag_region(tagged, "top_edge", line=[panel_a_ids[0], panel_a_ids[1]])

    # garment_prepare_soft and garment_fold accept Selector expressions.
    sel_fixed = {"union": ["a"], "exclude": ["b"]}
    prep_sel, _ = garment.garment_prepare_soft(tagged, FABRIC, fixed=sel_fixed)
    prep_exp, _ = garment.garment_prepare_soft(tagged, FABRIC, fixed=[panel_a_ids[0], panel_a_ids[2]])
    assert prep_sel["body"].value["fixed"] == prep_exp["body"].value["fixed"]

    fold = {"panel": "a", "line": [[0, 0], [0, 1]], "width": 0.2, "depth": 0.05}
    folded_sel = garment.garment_fold(tagged, folds={"crease": fold}, pinned=sel_fixed)
    folded_exp = garment.garment_fold(tagged, folds={"crease": fold}, pinned=[panel_a_ids[0], panel_a_ids[2]])
    np.testing.assert_array_equal(folded_sel.point["position"], folded_exp.point["position"])

    # draft_from_body accepts face Selector inside panels mapping AND as a top-level Selector (named 'panel').
    sheet_body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        face_ids=[10, 20],
    ).replace(face={"region/left": [True, False], "region/right": [False, True]})
    draft_sel, _ = garment.draft_from_body(sheet_body, panels={"front": {"exclude": ["right"]}}, offset_m=0.01)
    draft_exp, _ = garment.draft_from_body(sheet_body, panels={"front": "left"}, offset_m=0.01)
    np.testing.assert_array_equal(draft_sel.face["id"], draft_exp.face["id"])
    np.testing.assert_allclose(draft_sel.point["position"], draft_exp.point["position"])
    draft_top, _ = garment.draft_from_body(sheet_body, panels={"exclude": ["right"]}, offset_m=0.01)
    assert draft_top.face["id"].tolist() == [10]
    assert draft_top.face["region/panel"].tolist() == [True]
    with pytest.raises(ValueError, match="cannot mix Selector keys"):
        garment.draft_from_body(sheet_body, panels={"exclude": ["right"], "front": "left"}, offset_m=0.01)

    # garment_align accepts single-point Selector mappings in pairs and rejects hybrid/extra/missing keys.
    shifted = tagged.replace(point={"position": tagged.point["position"] + np.array([0.0, 0.0, 0.5], dtype=np.float32)})
    aligned, align_rep = garment.garment_align(
        tagged,
        shifted,
        pairs=[({"intersect": ["left_edge", "top_edge"]}, {"intersect": ["left_edge", "top_edge"]})],
    )
    assert align_rep["residual_m"] < 1e-6
    np.testing.assert_allclose(aligned.point["position"], shifted.point["position"], atol=1e-6)
    with pytest.raises(ValueError, match="resolved to 2 points, expected 1"):
        garment.garment_align(tagged, pairs=[({"union": ["left_edge"]}, [0, 0, 0])])
    with pytest.raises(ValueError, match="pairs: selector takes"):
        garment.garment_align(tagged, pairs=[({"union": ["top_edge"], "point_id": panel_a_ids[0]}, [0, 0, 0])])
    for bad_map in ({"point_id": panel_a_ids[0], "bogus": 1}, {"foo": 1}, {}):
        with pytest.raises(ValueError, match="pairs mapping entry"):
            garment.garment_align(tagged, pairs=[(bad_map, [0, 0, 0])])

    # garment_measure normalizes 'region/' prefix in contacts without mutating caller dict.
    body_geom = g.replace(point={"position": g.point["position"] - [0, 0, 0.01]})
    contact_prefixed = {"part": "body", "region": "region/a", "side": "normal", "clearance": 0.02}
    contact_bare = {"part": "body", "region": "a", "side": "normal", "clearance": 0.02}
    rev_pref = garment.garment_measure(g, g, contacts=[contact_prefixed], body=body_geom)
    rev_bare = garment.garment_measure(g, g, contacts=[contact_bare], body=body_geom)
    assert contact_prefixed["region"] == "region/a"
    assert rev_pref == rev_bare
    with pytest.raises(ValueError, match="non-empty region name"):
        garment.garment_measure(g, g, contacts=[{"part": "body", "region": "region/"}], body=body_geom)

    for algo_id in ("garment_prepare_soft", "garment_fold", "draft_from_body"):
        assert "Selector" in registered(algo_id).spec["schemas"], algo_id


def test_edit_draped_columns_without_splitting_shared_edges() -> None:

    g, info = garment.garment_assemble(pattern=PAIR)
    p = g.point["position"].copy()
    p[:, 2] = p[:, 0] * 0.25
    drawing = garment.panel_curves(g.replace(point={"position": p}), info)
    a, b = (drawing["panels"][key]["lines"] for key in ("a", "b"))
    assert a[-1] == b[0]
    assert drawing["anchors"][a[-1][0]] == [1, 1, 0.25]
    drawing["anchors"][a[-1][0]][2] += 0.1
    out, result = surface.surface_panels(**drawing)
    assert len(out.point["id"]) == 6
    left, right = (result["charts"][key]["point_ids"] for key in ("a", "b"))
    np.testing.assert_array_equal(left[:, -1], right[:, 0])
    rows = packing.id_rows(out.point["id"], left[:, -1])
    np.testing.assert_allclose(out.point["position"][rows, 2], [0.35, 0.25])


def test_panel_curves_do_not_treat_split_seams_as_welded() -> None:
    g, report = garment.garment_assemble(pattern=PAIR, weld_seams=False)
    with pytest.raises(ValueError, match="weld_seams"):
        garment.panel_curves(g, report)


def test_panel_curves_keep_the_unsewn_end_of_a_reversed_seam_open() -> None:
    left = [[[x, y, 0] for x in (0, 1)] for y in (3, 2, 1, 0)]
    right = [[[x, y, 0] for x in (2, 1)] for y in (0, 1, 2, 3)]
    pattern = {
        "panels": {"a": {"rows": left, "rest": [1, 3]}, "b": {"rows": right, "rest": [1, 3]}},
        "interfaces": {
            "a": {"edges": [{"panel": "a", "edge": "right", "range": [0, 2]}]},
            "b": {"edges": [{"panel": "b", "edge": "right", "range": [3, 1]}]},
        },
        "seams": {"side": ["a", "b"]},
    }
    g, report = garment.garment_assemble(pattern=pattern)
    drawing = garment.panel_curves(g, report)
    _, layout = surface.surface_panels(**drawing)
    a, b = (layout["charts"][name]["point_ids"][:, -1] for name in ("a", "b"))
    np.testing.assert_array_equal(a[:3], b[:0:-1])
    assert a[-1] != b[0]


def test_panel_curves_orient_shirt_panels_across_both_side_seams() -> None:
    panels = {
        name: {"rows": [[[-1, y, 0], [0, y, z], [1, y, 0]] for y in (1, 0)], "rest": [2, 1]}
        for name, z in (("front", 0.3), ("back", -0.3))
    }
    interfaces = {
        name + edge: {"edges": [{"panel": name, "edge": edge}]} for name in panels for edge in ("left", "right")
    }
    seams = {edge: [name + edge for name in panels] for edge in ("left", "right")}
    g, info = garment.garment_assemble(pattern={"panels": panels, "interfaces": interfaces, "seams": seams})
    drawing = garment.panel_curves(g, info)
    out, result = surface.surface_panels(**drawing)
    assert len(out.point["id"]) == len(g.point["id"])
    front, back = (result["charts"][key]["point_ids"] for key in ("front", "back"))
    np.testing.assert_array_equal(front[:, [0, -1]], back[:, [-1, 0]])
