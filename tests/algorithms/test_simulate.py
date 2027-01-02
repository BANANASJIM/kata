"""Simulate algorithm tests backed by the Stark C++ solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import connect, deform, mesh, shape, simulate, source, surface, volume
from kata.core import packing
from kata.core.value import Data, Geometry

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.solver
def test_soft_solve_returns_unique_points_for_seam_split_geometry() -> None:
    sheet = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.1, 0.05, 0.0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[100, 101, 102, 103, 104, 105],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
    )
    assert len(packing.from_geometry(sheet)["positions"]) == 8
    soft = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20, "area_n_m": 40})
    results, _ = simulate.soft_solve(
        bodies={"sheet": {"fixed": [100, 102, 103, 105]}},
        iterations=50,
        tolerance_n=1e-6,
        sheet=soft,
    )
    result = results["sheet"]
    assert np.array_equal(result.arrays["id"], sheet.point["id"])
    assert result.arrays["position"].shape == (6, 3)
    assert result.arrays["position"].dtype == np.float32
    placed, report = shape.place(soft, result)
    assert report == {"warnings": [], "moved": 6, "missing": []}
    assert np.array_equal(placed.corner["uv"], sheet.corner["uv"])


SOLID = {"kind": "solid", "mu_pa": 800, "kappa_pa": 2400}
SURFACE = {"tension_n_m": 40.0, "area_n_m": 80.0}
CELLS_SINGLE = [[0, 1, 2, 3]]
CELLS_SUBDIVIDED = [[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]]
CENTRE = [0.025] * 3


def _pad() -> Geometry:
    return Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])


def _pad_volume(pad: Geometry, *, subdivided: bool = False, stretch: float = 1.0) -> Data:
    if subdivided:
        centre = pad.point["position"].mean(axis=0).tolist()
        vol, _ = volume.tet_volume(
            pad,
            cells=CELLS_SUBDIVIDED,
            interior_rest=[centre],
            fiber=[0, 0, 1],
            stretch=stretch,
        )
    else:
        vol, _ = volume.tet_volume(pad, cells=CELLS_SINGLE, fiber=[0, 0, 1], stretch=stretch)
    assert isinstance(vol, Data)
    return vol


def test_measure_stored_rest_and_clear_on_rigid() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    scaled = pad.replace(point={"position": 2 * pad.point["position"]})
    assert simulate.measure_rest(scaled)["volume_m3"] == pytest.approx(0.001 / 6)
    rigid = simulate.soften(scaled, material={"kind": "rigid"})
    assert "rest" not in rigid.point
    assert simulate.measure_rest(rigid)["extent_m"] == pytest.approx([0.2] * 3)
    sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    assert simulate.measure_rest(sheet)["unmeasured"]


@pytest.mark.parametrize("mu", [0, -1, np.inf, np.nan])
def test_invalid_modulus(mu: float) -> None:
    with pytest.raises(ValueError, match=r"mu_pa|Out of range float"):
        simulate.soften(_pad(), material=SOLID | {"mu_pa": mu})


@pytest.mark.solver
def test_solid_continuation() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True, stretch=0.9)
    bodies = {"pad": {"fixed": [0, 1, 2]}}
    first, _ = simulate.soft_solve(bodies=bodies, volumes=vol, iterations=100, tolerance_n=1e-6, pad=pad)
    state = first["pad"]
    assert state.arrays["interior"].shape == (1, 3)
    assert state.value["rest_digest"]
    assert state.value["volume_ratio"] < 1
    assert state.value["peak_m"] > 0
    second, report = simulate.soft_solve(
        bodies=bodies, volumes=vol, iterations=100, tolerance_n=1e-6, pad=pad, start=state
    )
    np.testing.assert_allclose(second["pad"].arrays["position"], state.arrays["position"], atol=1e-6)
    assert report["progress"]["start"] == "given"
    reshaped = pad.replace(point={"rest": pad.point["rest"] * 2})
    _, changed = simulate.soft_solve(
        bodies=bodies, volumes=vol, iterations=100, tolerance_n=1e-6, pad=reshaped, start=state
    )
    assert any("rest surface drifted" in warning for warning in changed["warnings"])
    assert any("rest shape changed" in warning for warning in changed["warnings"])


def test_material_rejects_unknown_kind_and_fields() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        simulate.soften(_pad(), material={"kind": "foam"})
    with pytest.raises(ValueError, match="unknown field"):
        simulate.soften(_pad(), material=SOLID | {"extra": 1})


@pytest.mark.solver
def test_continue_pad_with_moving_rigid_collider() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, stretch=0.9)
    cap = Geometry.polygons([[-0.3, -0.3, 0.12], [0.6, -0.3, 0.12], [-0.3, 0.6, 0.12]], [0, 1, 2])
    bodies = {
        "pad": {
            "fixed": [0, 1, 2],
            "thickness_m": 0.001,
        },
        "cap": {"thickness_m": 0.001},
    }
    contacts = [["pad", "cap"]]
    first, _ = simulate.soft_solve(
        bodies=bodies, volumes=vol, contacts=contacts, iterations=100, tolerance_n=1e-6, pad=pad, cap=cap
    )
    assert first["pad"].value["body"] == "pad"
    moved = cap.replace(point={"position": cap.point["position"] + [0, 0, 0.01]})
    second, report = simulate.soft_solve(
        bodies=bodies,
        volumes=vol,
        contacts=contacts,
        iterations=100,
        tolerance_n=1e-6,
        pad=pad,
        cap=moved,
        start=first["pad"],
    )
    assert report["progress"]["start"] == "given"
    np.testing.assert_allclose(second["cap"].arrays["position"], moved.point["position"])
    assert second["cap"].value["peak_m"] == 0
    np.testing.assert_allclose(second["pad"].arrays["position"], first["pad"].arrays["position"], atol=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize(
    ("field", "element"),
    [
        ("tri_rest", [{"dm_inv": [1, 0, 0, 1], "area": 0.5}]),
        ("segments", [{"a": 0, "b": 1, "rest_m": 1, "stiffness_n_m": 1, "tension_only": False}]),
        ("hinges", [{"verts": [0, 1, 2, 3], "rest_angle": 0, "edge_over_height": 1, "stiffness": 1}]),
        ("surface_moduli_n_m", SURFACE),
    ],
)
def test_composite_fields_rejected_on_rigid(field: str, element: object) -> None:
    pad = simulate.soften(_pad(), material={"kind": "rigid"})
    with pytest.raises(ValueError, match="require a soft body"):
        simulate.soft_solve(bodies={"pad": {field: element}}, iterations=50, tolerance_n=1e-6, pad=pad)


@pytest.mark.solver
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"tri_rest": [{"dm_inv": [1, 0, 0, 1], "area": 0.5}]}, "surface_moduli_n_m"),
        ({"surface_moduli_n_m": SURFACE | {"area_n_m": 0}}, r"surface_moduli_n_m\.area_n_m"),
        ({"surface_moduli_n_m": [40, 80]}, "surface_moduli_n_m"),
        ({"surface_moduli_n_m": {"tension_n_m": 40}}, "area_n_m"),
        ({"cell_moduli_pa": [[1, 2], [3, 4]]}, "cell_moduli_pa"),
        ({"cell_moduli_pa": [[1, -1], [1, 1], [1, 1], [1, 1]]}, "cell_moduli_pa"),
    ],
)
def test_invalid_solid_layers(settings: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _loaded_pad(**settings)


def _loaded_pad(**settings: object) -> Data:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    body = {"fixed": [0, 1, 2], "loads_n": {3: [0.0, 0.0, -1.0]}} | settings
    result, report = simulate.soft_solve(bodies={"pad": body}, volumes=vol, iterations=120, tolerance_n=1e-6, pad=pad)
    assert report["progress"]["converged"]
    assert report["geometry"]["inverted_cells"]["pad"] == []
    state = result["pad"]
    assert isinstance(state, Data)
    return state


@pytest.mark.solver
def test_stiffening_mirrored_cells_mirrors_the_displacement() -> None:
    soft = [SOLID["mu_pa"], SOLID["kappa_pa"]]
    stiff = [8000.0, 24000.0]
    x = _loaded_pad(cell_moduli_pa=[soft, stiff, soft, soft])
    y = _loaded_pad(cell_moduli_pa=[soft, soft, stiff, soft])
    tip = x.arrays["position"][3]
    assert tip[2] > _loaded_pad().arrays["position"][3, 2]
    assert tip[0] > tip[1]
    np.testing.assert_allclose(tip[[1, 0, 2]], y.arrays["position"][3], atol=1e-6)


def _wing(faces: list[list[int]]) -> Geometry:
    points = [[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, -0.16, -0.12]]
    wing = simulate.soften(Geometry.polygons(points, faces), material={"kind": "membrane", **SURFACE})
    assert isinstance(wing, Geometry)
    return wing


def _mirrored_wing(wing: Geometry) -> Data:
    mirrored = wing.point["position"].copy()
    mirrored[3, 2] *= -1
    return Data(
        value={"body": "wing", "rest_digest": None},
        arrays={"position": mirrored, "interior": np.empty((0, 3))},
    )


@pytest.mark.solver
@pytest.mark.parametrize("faces", [[[0, 1, 2], [0, 3, 1]], [[2, 1, 0], [1, 3, 0]]])
def test_stark_bending_restores_the_signed_fold_from_a_mirrored_start(faces: list[list[int]]) -> None:
    wing = _wing(faces)
    start = _mirrored_wing(wing)
    for stiffness, expected in [(0.0, start.arrays["position"]), (1e-2, wing.point["position"])]:
        solved, report = simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "bending_nm": stiffness}},
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
            start={"wing": start},
            wing=wing,
        )
        assert report["progress"]["start"] == "given"
        assert report["progress"]["converged"]
        assert not report["warnings"]
        np.testing.assert_allclose(solved["wing"].arrays["position"], expected, atol=1e-5)


@pytest.mark.solver
def test_spatial_bending_matches_uniform_and_free_signed_folds() -> None:
    wing = _wing([[0, 1, 2], [0, 3, 1]])
    start = {"wing": _mirrored_wing(wing)}

    def solve(stiffness: float, scale: list[float] | None) -> np.ndarray[Any, Any]:
        result, report = simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "bending_nm": stiffness}},
            start=start,
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
            wing=wing.replace(point={"bending_scale": scale}),
        )
        assert report["progress"]["converged"]
        return np.asarray(result["wing"].arrays["position"])

    scalar = solve(1e-2, None)
    free = solve(0, None)
    assert scalar[3, 2] < 0 < free[3, 2]
    np.testing.assert_array_equal(solve(1e-2, [1] * 4), scalar)
    np.testing.assert_array_equal(solve(1e-2, [0] * 4), free)
    np.testing.assert_array_equal(solve(1e-2, [0, 0, 5, 5]), free)


@pytest.mark.solver
def test_uipc_spatial_bending_recovers_mirrored_fold() -> None:
    if not _uipc_cuda_available():
        pytest.skip("CUDA unavailable")
    wing = _wing([[0, 1, 2], [0, 3, 1]]).replace(point={"bending_scale": [0, 2, 0, 0]})
    start = {"wing": _mirrored_wing(wing)}
    tips = []
    for backend in ("stark", "uipc"):
        result, report = simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "bending_nm": 1e-2}},
            start=start,
            iterations=120,
            tolerance_n=1e-6,
            backend=backend,
            wing=wing,
        )
        assert report["solver"]["name"] == backend
        assert report["progress"]["converged"]
        tips.append(result["wing"].arrays["position"][3])
    assert tips[1][2] < 0
    np.testing.assert_allclose(tips[0], tips[1], atol=1e-4)


def _split_wing(order: list[int]) -> Geometry:
    positions = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0], [0.1, -0.2, 0], [0.2, 0, 0]])
    ids = np.array([40, 10, 50, 40, 1000, 10], dtype=np.uint64)
    uv = [[0, 0.55], [1, 0.55], [0, 1], [0, 0.4], [0.5, 0], [1, 0.4]]
    scales = np.array([1, 1, 1, 20, 1, 20])
    return Geometry.polygons(positions[order], np.argsort(order), point_ids=ids[order]).replace(
        corner={"uv": uv}, point={"bending_scale": scales[order]}
    )


def _loaded_fold_angle(wing: Geometry) -> float:
    solved, report = simulate.soft_solve(
        bodies={"wing": {"fixed": [40, 10, 50], "bending_nm": 5e-4, "loads_n": {1000: [0, 0, -0.001]}}},
        wing=simulate.soften(wing, material={"kind": "membrane", **SURFACE}),
        backend="stark",
        iterations=100,
        tolerance_n=1e-7,
        threads=1,
    )
    assert report["progress"]["converged"]
    state = solved["wing"].arrays
    tip = state["position"][state["id"] == 1000][0]
    return float(np.degrees(np.arctan2(-tip[2], -tip[1])))


@pytest.mark.solver
@pytest.mark.parametrize("operation", ["weld", "identity_warp"])
def test_split_hinge_material_and_fold_ignore_point_row_order(operation: str) -> None:
    landmarks = np.vstack((np.zeros(3), np.eye(3)))
    angles = []
    fields = []
    for order in [list(range(6)), [3, 5, 2, 0, 4, 1], [0, 5, 2, 3, 4, 1], [4, 2, 1, 3, 5, 0]]:
        split = _split_wing(order)
        if operation == "weld":
            wing, _ = mesh.weld(split)
        else:
            wing, report = deform.rbf_warp(split, landmarks, landmarks)
            assert report["moved"] == 0
        angles.append(_loaded_fold_angle(wing))
        fields.append(wing.point["bending_scale"][np.argsort(wing.point["id"])])
    np.testing.assert_array_equal(angles, angles[0])
    assert angles[0] == pytest.approx(0.191, abs=0.001)
    np.testing.assert_array_equal(fields, [[20, 20, 1, 1]] * len(fields))


@pytest.mark.solver
def test_stark_spatial_bending_splits_two_equally_loaded_folds_on_one_sheet() -> None:
    # The fixed square has identical flaps on opposite edges, each 0.2 m from hinge to tip.
    sheet = Geometry.polygons(
        [[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0], [0.1, -0.2, 0], [0.1, 0.4, 0]],
        [[0, 1, 2], [0, 2, 3], [1, 0, 4], [3, 2, 5]],
    ).replace(face={"region/lower": [False, False, True, False]})
    sheet = simulate.soften(sheet, material={"kind": "membrane", **SURFACE})

    def angles(scale: list[float] | None, **regions: float) -> np.ndarray[Any, Any]:
        result, report = simulate.soft_solve(
            bodies={
                "sheet": {
                    "fixed": [0, 1, 2, 3],
                    "bending_nm": 5e-4,
                    "bending_regions": regions,
                    "loads_n": {4: [0, 0, -0.001], 5: [0, 0, -0.001]},
                }
            },
            iterations=100,
            tolerance_n=1e-7,
            backend="stark",
            sheet=sheet.replace(point={"bending_scale": scale}),
        )
        assert report["progress"]["converged"]
        tips = result["sheet"].arrays["position"][4:]
        return np.asarray(np.arctan2(-tips[:, 2], np.abs(tips[:, 1] - [0, 0.2])))

    uniform = angles(None)
    np.testing.assert_allclose(uniform[0], uniform[1], rtol=0.01)
    split = angles([10, 30, 1, 1, 1, 1])
    assert 0 < split[0] < split[1] / 10
    assert split[1] == pytest.approx(uniform[1], rel=0.01)
    np.testing.assert_allclose(angles(None, lower=20), split, rtol=0.01)
    np.testing.assert_allclose(angles([2, 2, 1, 1, 1, 1], **{"region/lower": 10}), split, rtol=0.01)


@pytest.mark.parametrize(
    "regions", [{"a": -1}, {"a": np.nan}, {"a": np.inf}, {"a": True}, {"absent": 1}, {"a": 1, "region/a": 2}]
)
def test_soft_solve_refuses_invalid_bending_regions(regions: dict[str, float]) -> None:
    wing = _wing([[0, 1, 2], [0, 3, 1]]).replace(face={"region/a": [True, False]})
    with pytest.raises((TypeError, ValueError), match="bending_regions"):
        simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "bending_nm": 1e-2, "bending_regions": regions}},
            iterations=100,
            tolerance_n=1e-6,
            wing=wing,
        )


@pytest.mark.solver
def test_stark_bending_requires_an_invertible_panel_metric() -> None:
    wing = _wing([[0, 1, 2], [0, 3, 1]])
    start = {"wing": _mirrored_wing(wing)}

    def tip_z(inverse: list[float], stiffness: float) -> float:
        panels = [{"dm_inv": inverse, "area": 0.02}, {"dm_inv": [0.0, -5.0, 5.0, 0.0], "area": 0.02}]
        solved, report = simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "tri_rest": panels, "bending_nm": stiffness}},
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
            start=start,
            wing=wing,
        )
        assert report["progress"]["converged"]
        assert not report["warnings"]
        return float(solved["wing"].arrays["position"][3, 2])

    valid = [5.0, 0.0, 0.0, 5.0]
    assert tip_z(valid, 0.0) == pytest.approx(0.12, abs=1e-5)
    assert tip_z(valid, 0.01) == pytest.approx(-0.12, abs=1e-5)
    for singular in ([5.0] * 4, [5.0, 0.0, 0.0, 0.0], [0.0] * 4):
        with pytest.raises(ValueError, match=r"body 0.*panel 0.*invertible dm_inv"):
            tip_z(singular, 0.01)


@pytest.mark.solver
def test_stark_bending_rejects_inconsistent_face_winding() -> None:
    wing = _wing([[0, 1, 2], [0, 1, 3]])
    with pytest.raises(ValueError, match=r"^bending_nm: inconsistent face winding.*indices 0 and 1\. Reverse"):
        simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], "bending_nm": 1e-2}},
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
            wing=wing,
        )


@pytest.mark.solver
@pytest.mark.parametrize(
    "settings",
    [
        {"bending_nm": 1e308},
        {"hinges": [{"verts": [0, 1, 2, 3], "rest_angle": 0.0, "edge_over_height": 3.0, "stiffness": 1e308}]},
    ],
)
def test_stark_bending_rejects_coefficient_overflow(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"^Unrepresentable effective bending coefficient"):
        simulate.soft_solve(
            bodies={"wing": {"fixed": [0, 1, 2], **settings}},
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
            wing=_wing([[0, 1, 2], [0, 3, 1]]),
        )


@pytest.mark.solver
def test_surface_membrane_shell_and_explicit_metric_on_one_solid() -> None:
    plain = _loaded_pad()
    membrane = _loaded_pad(surface_moduli_n_m=SURFACE)
    shell = _loaded_pad(surface_moduli_n_m=SURFACE, bending_nm=1e-3)
    assert plain.arrays["position"][3, 2] < membrane.arrays["position"][3, 2] < shell.arrays["position"][3, 2]

    pad = _pad()
    larger = 1.15 * pad.point["position"].astype(np.float64)
    tri_rest = []
    for a, b, c in larger[pad.corner["point"].reshape(-1, 3)]:
        edges = np.array([b - a, c - a])
        flat = np.linalg.cholesky(edges @ edges.T).T
        tri_rest.append({"dm_inv": np.linalg.inv(flat).ravel().tolist(), "area": np.linalg.det(flat) / 2})
    expanded = _loaded_pad(surface_moduli_n_m=SURFACE, tri_rest=tri_rest)
    assert expanded.arrays["position"][3, 2] > pad.point["position"][3, 2]


@pytest.mark.solver
def test_interior_cable_only_pulls_when_taut() -> None:
    cable = {"a": 3, "b": {"interior": 0}, "stiffness_n_m": 200.0, "tension_only": True}
    layers = {"surface_moduli_n_m": SURFACE, "bending_nm": 1e-3}
    plain = _loaded_pad(**layers)
    slack = _loaded_pad(**layers, segments=[cable | {"rest_m": 0.09}])
    taut = _loaded_pad(**layers, segments=[cable | {"rest_m": 0.05}])
    for key in ("position", "interior"):
        np.testing.assert_allclose(slack.arrays[key], plain.arrays[key], atol=1e-6)
    assert taut.arrays["position"][3, 2] < plain.arrays["position"][3, 2]
    assert taut.arrays["interior"][0, 0] > plain.arrays["interior"][0, 0]


@pytest.mark.solver
def test_segments_and_hinges_resolve_high_uint64_and_reversed_point_ids() -> None:
    # Two triangles forming a quad along the diagonal (1, 2) with reversed high uint64 point IDs.
    high_ids = np.array([(1 << 63) + 40, (1 << 63) + 30, (1 << 63) + 20, (1 << 63) + 10], dtype=np.uint64)
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.1, 0.0]],
        [[0, 1, 2], [1, 3, 2]],
        3,
        point_ids=high_ids,
    )
    soft_quad = simulate.soften(quad, material={"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 20.0})
    id0, id1, id2, id3 = (int(v) for v in high_ids)
    body = {
        "fixed": [id0, id1, id2],
        "loads_n": {id3: [0.0, 0.0, -0.05]},
        "segments": [{"a": id0, "b": id3, "rest_m": 0.12, "stiffness_n_m": 80.0, "tension_only": True}],
        "hinges": [{"verts": [id1, id2, id0, id3], "rest_angle": 0.0, "edge_over_height": 1.0, "stiffness": 1.0}],
        "bending_nm": 1e-3,
    }
    res, rep = simulate.soft_solve(bodies={"cloth": body}, iterations=80, tolerance_n=1e-6, cloth=soft_quad)
    assert rep["progress"]["converged"]
    assert res["cloth"].arrays["position"][3, 2] < 0.0

    # Unknown surface IDs in segments and hinges are cleanly rejected.
    bad_seg = body | {
        "segments": [{"a": id0, "b": (1 << 63) + 999, "rest_m": 0.1, "stiffness_n_m": 10.0, "tension_only": False}]
    }
    with pytest.raises(ValueError, match="unknown point ID"):
        simulate.soft_solve(bodies={"cloth": bad_seg}, iterations=10, tolerance_n=1e-5, cloth=soft_quad)
    bad_hinge = body | {
        "hinges": [
            {"verts": [id1, id2, id0, (1 << 63) + 999], "rest_angle": 0.0, "edge_over_height": 1.0, "stiffness": 1.0}
        ]
    }
    with pytest.raises(ValueError, match="unknown point ID"):
        simulate.soft_solve(bodies={"cloth": bad_hinge}, iterations=10, tolerance_n=1e-5, cloth=soft_quad)
    bad_int = body | {
        "segments": [{"a": id0, "b": {"interior": 0}, "rest_m": 0.1, "stiffness_n_m": 10.0, "tension_only": False}]
    }
    with pytest.raises(ValueError, match="interior node"):
        simulate.soft_solve(bodies={"cloth": bad_int}, iterations=10, tolerance_n=1e-5, cloth=soft_quad)


@pytest.mark.solver
def test_contact_counts_and_passive_crossing_use_original_faces() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad)
    cap = Geometry.polygons([[-0.3, -0.3, 0.102], [0.6, -0.3, 0.102], [-0.3, 0.6, 0.102]], [0, 1, 2])
    # The first face collapses when pinned seam copies are welded.
    plate = Geometry.polygons(
        [[-0.3, -0.3, 0.05], [0.6, -0.3, 0.05], [-0.3, 0.6, 0.05], [-0.3, 0.6, 0.05]], [[0, 2, 3], [0, 1, 2]]
    )
    bodies = {
        "pad": {"fixed": [0, 1, 2], "thickness_m": 0.002},
        "cap": {"thickness_m": 0.002},
        "plate": {},
    }

    def solve(audit: list[list[str]]) -> tuple[Data, dict[str, Any]]:
        results, report = simulate.soft_solve(
            bodies=bodies,
            volumes=vol,
            contacts=[["pad", "cap"], ["pad", "pad"]],
            audit_contacts=audit,
            iterations=100,
            tolerance_n=1e-6,
            pad=pad,
            cap=cap,
            plate=plate,
        )
        assert report["progress"]["converged"]
        return results["pad"], report["geometry"]

    baseline, before = solve([])
    result, geometry = solve([["plate", "pad"], ["cap", "pad"]])
    np.testing.assert_array_equal(result.arrays["position"], baseline.arrays["position"])
    assert before["crossing_free"]
    assert not geometry["crossing_free"]
    assert "checked_pairs" not in geometry
    assert [d["parts"] for d in geometry["distances"]] == [["cap", "pad"], ["pad", "pad"], ["pad", "plate"]]
    active, adjacent, passive = geometry["distances"]
    assert active["source"] == "contact"
    assert 0 < active["minimum_m"] < 0.004
    assert active["active_pairs"] == 3
    assert active["witness"][0] == 0
    assert active["witness"][1] in (1, 2, 3)
    assert adjacent == {
        "parts": ["pad", "pad"],
        "minimum_m": None,
        "witness": None,
        "active_pairs": 0,
        "source": "contact",
    }
    assert passive["source"] == "audit"
    assert passive["active_pairs"] == 0
    assert passive["minimum_m"] == 0
    assert passive["witness"] in geometry["issues"][0]["crossing"]
    assert passive["witness"][1] == 1


@pytest.mark.solver
def test_self_contact_counts_each_disjoint_pair_once() -> None:
    sheet = Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.003], [0.1, 0, 0.003], [0, 0.1, 0.003]],
        [[0, 1, 2], [3, 4, 5]],
    )
    _, report = simulate.soft_solve(
        bodies={"m": {"fixed": [0, 1, 2, 3, 4], "thickness_m": 0.002, "guide_n_m": 10.0}},
        contacts=[["m", "m"]],
        iterations=100,
        tolerance_n=1e-6,
        m=simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0}),
    )
    assert report["progress"]["converged"]
    (entry,) = report["geometry"]["distances"]
    assert entry["witness"] == [0, 1]
    assert 0 < entry["minimum_m"] < 0.004
    assert entry["active_pairs"] == 1


@pytest.mark.solver
def test_continue_multiple_bodies_from_their_own_results() -> None:
    pad = _pad()
    other = pad.replace(point={"position": pad.point["position"] + [0, 0, 0.2]})
    parts = {"a": simulate.soften(pad, material=SOLID), "b": simulate.soften(other, material=SOLID)}
    vols = {name: _pad_volume(part, subdivided=True, stretch=0.9) for name, part in parts.items()}
    bodies = {name: {"fixed": [0, 1, 2]} for name in parts}
    first, _ = simulate.soft_solve(bodies=bodies, volumes=vols, iterations=100, tolerance_n=1e-6, **parts)
    second, report = simulate.soft_solve(
        bodies=bodies, volumes=vols, iterations=100, tolerance_n=1e-6, start=first, audit_contacts=[["a", "b"]], **parts
    )
    assert report["progress"]["start"] == "given"
    (entry,) = report["geometry"]["distances"]
    assert entry["source"] == "audit"
    assert entry["minimum_m"] == pytest.approx(
        second["b"].arrays["position"][0, 2] - second["a"].arrays["position"][3, 2], abs=1e-6
    )
    for name in parts:
        assert second[name].value["peak_m"] < 1e-6 < first[name].value["peak_m"]
        np.testing.assert_allclose(second[name].arrays["interior"], first[name].arrays["interior"], atol=1e-6)
    with pytest.raises(ValueError, match="belongs to body"):
        simulate.soft_solve(
            bodies=bodies, volumes=vols, iterations=100, tolerance_n=1e-6, start={"a": first["b"]}, **parts
        )


def test_several_volumes_go_by_name_and_say_what_is_wrong() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad)
    for given, error, match in (
        (vol, ValueError, r"volumes=\{name: volume\}.*\['a', 'b'\]"),
        ({"a": vol, "b": "vol/b"}, TypeError, r"'b'.*kata\.Live"),
        ({"a": vol, "b": Data({"kind": "other"})}, TypeError, "'b'.*tet_mesh"),
        ({"a": vol, "c": vol}, ValueError, "unknown part 'c'"),
    ):
        with pytest.raises(error, match=match):
            simulate.soft_solve(bodies={"a": {}, "b": {}}, volumes=given, iterations=1, tolerance_n=1e-6, a=pad, b=pad)


@pytest.mark.solver
def test_welded_seam_is_adjacent_in_self_audit() -> None:
    plate = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [3, 4, 5]]
    )
    pad = simulate.soften(_pad(), material=SOLID)
    _, report = simulate.soft_solve(
        bodies={"pad": {"fixed": [0, 1, 2]}, "plate": {}},
        volumes=_pad_volume(pad),
        pad=pad,
        plate=plate,
        audit_contacts=[["plate", "plate"]],
        iterations=50,
        tolerance_n=1e-6,
    )
    (entry,) = report["geometry"]["distances"]
    assert entry["minimum_m"] is None
    assert entry["witness"] is None


def test_audit_requires_faces_before_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KATA_STARK", str(tmp_path / "missing-helper"))
    flat = Geometry.polygons([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [0, 1, 2])
    pad = simulate.soften(_pad(), material=SOLID)
    with pytest.raises(ValueError, match=r"flat: .*no face with area"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}, "flat": {}},
            volumes=_pad_volume(pad),
            pad=pad,
            flat=flat,
            audit_contacts=[["flat", "pad"]],
            iterations=50,
            tolerance_n=1e-6,
        )


def test_a_step_without_its_solver_says_what_is_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing-helper"
    monkeypatch.setenv("KATA_STARK", str(missing))
    pad = simulate.soften(_pad(), material=SOLID)
    with pytest.raises(
        ValueError, match=r"\"stark\" .*not available: the Stark helper .*missing-helper.* rebuild Kata"
    ):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}},
            volumes=_pad_volume(pad),
            pad=pad,
            iterations=50,
            tolerance_n=1e-6,
            backend="stark",
        )


@pytest.mark.solver
def test_solve_continues_recipe_slots(tmp_path: Path) -> None:
    assert kata.spec("soft_solve")["inputs"]["start"]["type"] == ["Data"]
    assert kata.spec("soft_solve")["inputs"]["volumes"]["type"] == ["Data"]
    assert "Mapping" not in kata.spec("soft_solve")["signature"]
    lib = kata.Library(tmp_path / "library")
    pad = lib.add("pad", _pad(), kind="geometry", source="test", author="test", license="MIT")
    character = (
        kata.Character(lib)
        .apply(source.load, "pad", value=pad)
        .apply(simulate.soften, "pad", material=SOLID)
        .apply(
            volume.tet_volume,
            "vol/a",
            id="vol_a",
            geometry="pad",
            cells=CELLS_SUBDIVIDED,
            interior_rest=[CENTRE],
            fiber=[0, 0, 1],
            stretch=0.9,
        )
        .apply(
            volume.tet_volume,
            "vol/b",
            id="vol_b",
            geometry="pad",
            cells=CELLS_SUBDIVIDED,
            interior_rest=[CENTRE],
            fiber=[0, 0, 1],
            stretch=1.1,
        )
    )
    bodies = {name: {"fixed": [0, 1, 2]} for name in ("a", "b")}
    volumes = {name: kata.Live(f"vol/{name}") for name in bodies}
    settings = {"bodies": bodies, "volumes": volumes, "iterations": 100, "tolerance_n": 1e-6, "a": "pad", "b": "pad"}
    slots = {"a": "first/a", "b": "first/b"}
    first = character.apply(simulate.soft_solve, slots, id="first", **settings)
    kata.save(first, tmp_path / "saved")
    reopened = kata.open(tmp_path / "saved", lib)
    second = reopened.apply(
        simulate.soft_solve,
        {"a": "next/a", "b": "next/b"},
        id="next",
        start={name: kata.Live(slot) for name, slot in slots.items()},
        **settings,
    )
    for name, slot in slots.items():
        previous, current = first[slot], second[f"next/{name}"]
        assert isinstance(previous, Data)
        assert isinstance(current, Data)
        assert current.value["peak_m"] < 1e-6 < previous.value["peak_m"]
        np.testing.assert_allclose(current.arrays["interior"], previous.arrays["interior"], atol=1e-6)


def test_schema_validation_for_dead_fields_regions_density_pins_links_and_solver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("KATA_STARK", str(tmp_path / "missing-helper"))
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad)
    sheet = simulate.soften(
        Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], [0, 1, 2]),
        material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0},
    )
    rigid = simulate.soften(_pad(), material={"kind": "rigid"})

    # Legacy bodies[name]["volume"] is removed with a clear error pointing to volumes=.
    with pytest.raises(ValueError, match=r"removed.*volumes="):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "volume": {"cells": CELLS_SINGLE}}},
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )

    # Dead Body.attachments bool is removed and rejected as an unknown field.
    with pytest.raises(ValueError, match="unknown field `attachments`"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "attachments": True}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )

    # Invalid contact_faces / contact_regions / empty contact subset rejected.
    with pytest.raises(ValueError, match="contact_faces"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "contact_faces": [99]}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="unknown region"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "contact_regions": ["missing"]}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="no contact faces remain"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "thickness_m": 0.001, "contact_faces": []}},
            volumes=vol,
            contacts=[["pad", "pad"]],
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )

    # Mismatched density units rejected.
    with pytest.raises(ValueError, match="density_kg_m3"):
        simulate.soft_solve(
            bodies={"sheet": {"fixed": [0, 1], "density_kg_m3": 100.0}},
            iterations=10,
            tolerance_n=1e-6,
            sheet=sheet,
        )
    with pytest.raises(ValueError, match="density_kg_m2"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2], "density_kg_m2": 1.0}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="density requires a soft body"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}, "rigid": {"density_kg_m3": 10.0}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
            rigid=rigid,
        )

    # Overlapping pin assignments rejected.
    with pytest.raises(ValueError, match="duplicate or overlapping pin"):
        simulate.soft_solve(
            bodies={
                "pad": {
                    "fixed": [0],
                    "pins": [{"points": [0], "stiffness_n_m": 100.0}],
                }
            },
            volumes=vol,
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )

    # Invalid solver overrides rejected.
    with pytest.raises(ValueError, match="unknown field"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}},
            volumes=vol,
            solver={"bogus": 1},
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="max_contact_stiffness"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}},
            volumes=vol,
            solver={"min_contact_stiffness": 1e8, "max_contact_stiffness": 1e6},
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="min_contact_stiffness"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}},
            volumes=vol,
            solver={"min_contact_stiffness": 0.0},
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )
    with pytest.raises(ValueError, match="friction_stick_slide_threshold"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}},
            volumes=vol,
            solver={"friction_stick_slide_threshold": 0.0},
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
        )

    # CrossLink with rest_m > 0 and coincident endpoints refused before launching Stark.
    with pytest.raises(ValueError, match="coincident endpoints"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": [0, 1, 2]}, "rigid": {}},
            volumes=vol,
            links=[{"bodies": ["pad", "rigid"], "a": 3, "b": 3, "rest_m": 0.05, "stiffness_n_m": 100.0}],
            iterations=10,
            tolerance_n=1e-6,
            pad=pad,
            rigid=rigid,
        )


def test_soft_bindings_classification_overrides_and_distance_warning() -> None:
    assert kata.spec("soft_solve")["inputs"]["bindings"]["type"] == ["Data"]
    assert kata.spec("soft_bindings")["inputs"]["bindings"]["type"] == ["Data"]

    sample_pp = {"anchor": {"face": 0, "barycentric": [1.0, 0.0, 0.0]}, "keys": [10, 11, 12], "distance": 0.0}
    sample_pe = {"anchor": {"face": 0, "barycentric": [0.4, 0.6, 0.0]}, "keys": [10, 11, 12], "distance": 0.002}
    sample_pt = {"anchor": {"face": 0, "barycentric": [0.2, 0.3, 0.5]}, "keys": [10, 11, 12], "distance": 0.0005}
    raw = Data(
        value={
            "connections": [
                {"id": "edge_and_face", "support": "base", "points": [[0, sample_pp], [1, sample_pe], [2, sample_pt]]}
            ]
        }
    )
    bundle, report = simulate.soft_bindings(
        stiffness_n_m=5e5,
        tolerance_m=1e-3,
        groups={"cloth": {"edge_and_face": {"stiffness_n_m": 2e5}}},
        cloth=raw,
    )
    assert report["count"] == 3
    assert report["groups"] == 3
    assert report["max_distance_m"] == pytest.approx(0.002)
    assert len(report["warnings"]) == 1
    by_kind = {entry["kind"]: entry for entry in bundle.value["attachments"]}
    assert set(by_kind) == {"point_point", "point_edge", "point_triangle"}
    assert by_kind["point_edge"]["stiffness_n_m"] == 2e5
    assert "bary" not in by_kind["point_point"]
    np.testing.assert_allclose(by_kind["point_edge"]["bary"][0], [0.4, 0.6])
    np.testing.assert_allclose(by_kind["point_triangle"]["bary"][0], [0.2, 0.3, 0.5])

    # Soft elastic attachment (tolerance_m=None or 0.0) produces no distance warning.
    _, soft_report = simulate.soft_bindings(tolerance_m=None, cloth=raw)
    assert soft_report["warnings"] == []
    zero_bundle, zero_report = simulate.soft_bindings(tolerance_m=0.0, cloth=raw)
    assert zero_report["warnings"] == []
    assert all(entry["tolerance_m"] == 0.0 for entry in zero_bundle.value["attachments"])
    with pytest.raises(ValueError, match="tolerance_m"):
        simulate.soft_bindings(tolerance_m=-1e-4, cloth=raw)

    # Unknown per-connection group_id override is rejected with known IDs listed.
    with pytest.raises(ValueError, match="unknown connection id"):
        simulate.soft_bindings(groups={"cloth": {"typo_group": {"stiffness_n_m": 1e5}}}, cloth=raw)


@pytest.mark.solver
def test_nonconforming_attachments_pt_pe_and_recipe_flow(tmp_path: Path) -> None:
    coarse_support = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
        [0, 1, 2],
        point_ids=[10, 11, 12],
    )
    fine_driven = simulate.soften(
        Geometry.polygons(
            [[0.05, 0.05, 0.0], [0.1, 0.0, 0.0], [0.12, 0.08, 0.02]],
            [0, 1, 2],
            point_ids=[20, 21, 22],
        ),
        material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0},
    )
    lib = kata.Library(tmp_path / "lib")
    sup_a = lib.add("support", coarse_support, kind="geometry", source="test", author="test", license="MIT")
    drv_a = lib.add("driven", fine_driven, kind="geometry", source="test", author="test", license="MIT")

    # Point 20 lies inside the coarse triangle (PT), point 21 lies on edge 10-11 (PE).
    moved_support = coarse_support.replace(
        point={"position": coarse_support.point["position"] + np.array([0.0, 0.0, 0.04], np.float32)}
    )
    sup_moved = lib.add("support_moved", moved_support, kind="geometry", source="test", author="test", license="MIT")

    ch = (
        kata.Character(lib)
        .apply(source.load, "support", value=sup_a)
        .apply(source.load, "driven", value=drv_a)
        .apply(
            connect.bind,
            "conn",
            id="conn",
            driven="driven",
            support="support",
            connections=[{"id": "anchor", "support": "support", "point_ids": [20, 21]}],
        )
        .apply(simulate.soft_bindings, "bindings", id="bundle", driven="conn", stiffness_n_m=1e5, tolerance_m=1e-4)
        .apply(source.load, "support", value=sup_moved)
        .apply(
            simulate.soft_solve,
            {"driven": "sim/driven", "support": "sim/support"},
            id="solve",
            bodies={"driven": {}, "support": {}},
            bindings="bindings",
            iterations=120,
            tolerance_n=1e-6,
            driven="driven",
            support="support",
        )
    )
    solved = ch["sim/driven"]
    assert isinstance(solved, Data)
    np.testing.assert_allclose(solved.arrays["position"][0], [0.05, 0.05, 0.04], atol=2e-4)
    np.testing.assert_allclose(solved.arrays["position"][1], [0.1, 0.0, 0.04], atol=2e-4)


@pytest.mark.solver
def test_cross_body_links_elastic_unilateral_and_zero_rest() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    anchor = Geometry.polygons(
        [[0.0, 0.0, 0.15], [0.1, 0.0, 0.15], [0.0, 0.1, 0.15]],
        [0, 1, 2],
        point_ids=[10, 11, 12],
    )
    bodies = {"pad": {"fixed": [0, 1, 2]}, "anchor": {}}

    # Slack tension-only link from interior node 0 to anchor point 10 leaves pad untouched.
    base, _ = simulate.soft_solve(bodies=bodies, volumes=vol, iterations=120, tolerance_n=1e-6, pad=pad, anchor=anchor)
    slack, rep_slack = simulate.soft_solve(
        bodies=bodies,
        volumes=vol,
        links=[
            {
                "bodies": ["pad", "anchor"],
                "a": {"interior": 0},
                "b": 10,
                "rest_m": 0.25,
                "stiffness_n_m": 500.0,
                "tension_only": True,
            }
        ],
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
        anchor=anchor,
    )
    assert rep_slack["progress"]["converged"]
    np.testing.assert_allclose(slack["pad"].arrays["interior"], base["pad"].arrays["interior"], atol=1e-6)

    # Taut tension-only link pulls the interior node upward toward anchor point 10.
    taut, rep_taut = simulate.soft_solve(
        bodies=bodies,
        volumes=vol,
        links=[
            {
                "bodies": ["pad", "anchor"],
                "a": {"interior": 0},
                "b": 10,
                "rest_m": 0.05,
                "stiffness_n_m": 500.0,
                "tension_only": True,
            }
        ],
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
        anchor=anchor,
    )
    assert rep_taut["progress"]["converged"]
    assert taut["pad"].arrays["interior"][0, 2] > base["pad"].arrays["interior"][0, 2] + 1e-3

    # Zero-length cross-body link (rest_m = 0) with coincident endpoints converges smoothly without NaN.
    coincident = Geometry.polygons(
        [[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.0, 0.1, 0.1]],
        [0, 1, 2],
        point_ids=[10, 11, 12],
    )
    zero_len, rep_zero = simulate.soft_solve(
        bodies=bodies,
        volumes=vol,
        links=[{"bodies": ["pad", "anchor"], "a": 3, "b": 10, "rest_m": 0.0, "stiffness_n_m": 200.0}],
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
        anchor=coincident,
    )
    assert rep_zero["progress"]["converged"]
    assert np.isfinite(zero_len["pad"].arrays["position"]).all()


@pytest.mark.solver
def test_fixed_interior_and_flexible_pin_groups() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    # Pin base hard with custom tight tolerance and tip with soft elastic pin (tolerance_m=None).
    res_soft, rep_soft = simulate.soft_solve(
        bodies={
            "pad": {
                "fixed_interior": [0],
                "pins": [
                    {"points": [0, 1, 2], "stiffness_n_m": 1e6, "tolerance_m": 1e-5},
                    {"points": [3], "stiffness_n_m": 20.0, "tolerance_m": None},
                ],
                "loads_n": {3: [0.0, 0.0, -1.0]},
            }
        },
        volumes=vol,
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
    )
    assert rep_soft["progress"]["converged"]
    # Interior node 0 stayed held at CENTRE.
    np.testing.assert_allclose(res_soft["pad"].arrays["interior"][0], CENTRE, atol=1e-5)
    # Soft-pinned tip deflected downward under load, less than an unpinned tip.
    res_free, _ = simulate.soft_solve(
        bodies={
            "pad": {
                "fixed": [0, 1, 2],
                "fixed_interior": [0],
                "loads_n": {3: [0.0, 0.0, -1.0]},
            }
        },
        volumes=vol,
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
    )
    z_soft = float(res_soft["pad"].arrays["position"][3, 2])
    z_free = float(res_free["pad"].arrays["position"][3, 2])
    assert z_free < z_soft < 0.1


@pytest.mark.solver
def test_contact_subset_and_region_exclusion() -> None:
    # Faces 0..2 ("interface") touch the rigid plate at z=0; face 3 ("free") sits at z=0.01 above the plate.
    sheet = simulate.soften(
        Geometry.polygons(
            [
                [0.0, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                [0.0, 0.05, 0.0],
                [0.05, 0.05, 0.01],
                [0.1, 0.05, 0.01],
                [0.05, 0.1, 0.01],
            ],
            [[0, 1, 2], [1, 3, 2], [1, 4, 3], [3, 4, 5]],
        ).replace(face={"region/interface": np.array([True, True, True, False])}),
        material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0},
    )
    plate = Geometry.polygons(
        [[-0.05, -0.05, 0.0], [0.15, -0.05, 0.0], [-0.05, 0.15, 0.0], [0.15, 0.15, 0.0]],
        [[0, 1, 2], [1, 3, 2]],
    )
    # Without exclusion, touching interface faces fail start::check.
    with pytest.raises(ValueError, match="touch at the start"):
        simulate.soft_solve(
            bodies={
                "sheet": {
                    "fixed": [0, 1, 2],
                    "thickness_m": 0.002,
                    "bending_nm": 5e-3,
                    "loads_n": {4: [0.0, 0.0, -0.05], 5: [0.0, 0.0, -0.05]},
                },
                "plate": {"thickness_m": 0.002},
            },
            contacts=[["sheet", "plate"]],
            iterations=100,
            tolerance_n=1e-6,
            sheet=sheet,
            plate=plate,
        )

    # Excluding "interface" passes start::check while face 3 still collides with plate and keeps positive gap.
    res, rep = simulate.soft_solve(
        bodies={
            "sheet": {
                "fixed": [0, 1, 2],
                "thickness_m": 0.002,
                "bending_nm": 5e-3,
                "exclude_contact_regions": ["interface"],
                "loads_n": {4: [0.0, 0.0, -0.05], 5: [0.0, 0.0, -0.05]},
            },
            "plate": {"thickness_m": 0.002},
        },
        contacts=[["sheet", "plate"]],
        iterations=120,
        tolerance_n=1e-6,
        sheet=sheet,
        plate=plate,
    )
    assert rep["progress"]["converged"]
    assert rep["geometry"]["crossing_free"]
    assert float(res["sheet"].arrays["position"][3:, 2].min()) > 0.001
    (dist_entry,) = rep["geometry"]["distances"]
    assert 0 < dist_entry["minimum_m"] < 0.004
    assert dist_entry["active_pairs"] >= 1
    assert 3 in dist_entry["witness"]


@pytest.mark.solver
def test_gravity_density_tri_rest_proximal_and_solver_overrides() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    no_g, _ = simulate.soft_solve(
        bodies={"pad": {"fixed": [0, 1, 2], "density_kg_m3": 2000.0}},
        volumes=vol,
        gravity=[0.0, 0.0, 0.0],
        iterations=100,
        tolerance_n=1e-6,
        pad=pad,
    )
    with_g, rep_g = simulate.soft_solve(
        bodies={"pad": {"fixed": [0, 1, 2], "density_kg_m3": 2000.0}},
        volumes=vol,
        gravity=[0.0, 0.0, -9.81],
        solver={"pin_stiffness_n_m": 2e6, "min_contact_stiffness": 5e5, "edge_edge_enabled": False},
        iterations=100,
        tolerance_n=1e-6,
        pad=pad,
    )
    assert rep_g["progress"]["converged"]
    assert with_g["pad"].arrays["position"][3, 2] < no_g["pad"].arrays["position"][3, 2] - 1e-4
    assert rep_g["solver"]["adapter"] == 9
    assert rep_g["solver"]["pin_stiffness_n_m"] == 2e6
    assert rep_g["solver"]["min_contact_stiffness"] == 5e5
    assert rep_g["solver"]["edge_edge_enabled"] is False

    # Vertical hanging membrane: tri_rest.area sets lumped nodal weight exactly (analytical oracle).
    sheet = simulate.soften(
        Geometry.polygons([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.0, -0.1]], [0, 1, 2]),
        material={"kind": "membrane", "tension_n_m": 5.0, "area_n_m": 10.0},
    )
    rest_scale = 0.9
    rest_edges = rest_scale * np.array([[0.1, 0.0], [0.05, 0.1]])
    tri_area = 0.5 * rest_scale**2 * 0.01
    tri_rest = [{"dm_inv": np.linalg.inv(rest_edges.T).ravel().tolist(), "area": tri_area}]
    density = 50.0
    g_z = -9.81
    zero_g, _ = simulate.soft_solve(
        bodies={"m": {"fixed": [0, 1], "density_kg_m2": 0.0, "tri_rest": tri_rest}},
        gravity=[0.0, 0.0, g_z],
        iterations=120,
        tolerance_n=1e-6,
        m=sheet,
    )
    by_gravity, rep_m = simulate.soft_solve(
        bodies={"m": {"fixed": [0, 1], "density_kg_m2": density, "tri_rest": tri_rest}},
        gravity=[0.0, 0.0, g_z],
        iterations=120,
        tolerance_n=1e-6,
        m=sheet,
    )
    assert rep_m["progress"]["converged"]
    lumped_force = density * (tri_area / 3.0) * g_z
    by_load, rep_load = simulate.soft_solve(
        bodies={"m": {"fixed": [0, 1], "loads_n": {2: [0.0, 0.0, lumped_force]}, "tri_rest": tri_rest}},
        gravity=[0.0, 0.0, 0.0],
        iterations=120,
        tolerance_n=1e-6,
        m=sheet,
    )
    assert rep_load["progress"]["converged"]
    assert by_gravity["m"].arrays["position"][2, 2] < zero_g["m"].arrays["position"][2, 2] - 1e-3
    np.testing.assert_allclose(by_gravity["m"].arrays["position"], by_load["m"].arrays["position"], atol=1e-6)

    # Proximal damping reduces single-step displacement toward start, and continuation converges to equilibrium.
    target_eq, _ = simulate.soft_solve(
        bodies={"pad": {"fixed": [0, 1, 2], "loads_n": {3: [0.0, 0.0, -0.5]}}},
        volumes=vol,
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
    )
    damped_body = {"pad": {"fixed": [0, 1, 2], "loads_n": {3: [0.0, 0.0, -0.5]}, "proximal_n_m": 100.0}}
    step1, _ = simulate.soft_solve(bodies=damped_body, volumes=vol, iterations=120, tolerance_n=1e-6, pad=pad)
    z_eq = float(target_eq["pad"].arrays["position"][3, 2])
    z_step1 = float(step1["pad"].arrays["position"][3, 2])
    assert z_eq < z_step1 < 0.1
    state = step1["pad"]
    for _ in range(12):
        step_next, _ = simulate.soft_solve(
            bodies=damped_body, volumes=vol, iterations=120, tolerance_n=1e-6, start=state, pad=pad
        )
        state = step_next["pad"]
    np.testing.assert_allclose(state.arrays["position"][3], target_eq["pad"].arrays["position"][3], atol=1e-4)


@pytest.mark.solver
def test_end_to_end_soft_solve_driving_quad_mesh_via_cage_deform(tmp_path: Path) -> None:
    cage = simulate.soften(_pad(), material=SOLID)
    quad_pts = np.array(
        [[0.01, 0.01, 0.01], [0.03, 0.01, 0.01], [0.03, 0.03, 0.01], [0.01, 0.03, 0.01]],
        dtype=np.float32,
    )
    render_quad = Geometry.polygons(
        quad_pts,
        [[0, 1, 2, 3]],
        4,
        point_ids=[100, 101, 102, 103],
    ).replace(
        point={"rest": quad_pts.copy()},
        corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]},
    )
    lib = kata.Library(tmp_path / "lib")
    cage_a = lib.add("cage", cage, kind="geometry", source="test", author="test", license="MIT")
    quad_a = lib.add("quad", render_quad, kind="geometry", source="test", author="test", license="MIT")

    ch = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_a)
        .apply(source.load, "quad", value=quad_a)
        .apply(
            volume.tet_volume,
            "vol",
            id="vol",
            geometry="cage",
            cells=CELLS_SUBDIVIDED,
            interior_rest=[CENTRE],
            fiber=[0, 0, 1],
        )
        .apply(
            deform.cage_bind,
            "bind",
            id="bind",
            geometry="quad",
            cage="cage",
            volume="vol",
        )
        .apply(
            simulate.soft_solve,
            {"cage": "sim/cage"},
            id="sim",
            bodies={"cage": {"fixed": [0, 1, 2], "density_kg_m3": 3000.0}},
            volumes="vol",
            gravity=[0.0, 0.0, -9.81],
            iterations=120,
            tolerance_n=1e-6,
            cage="cage",
        )
        .apply(deform.cage_deform, "quad", id="deform", binding="bind", cage="sim/cage")
    )
    out = ch["quad"]
    assert isinstance(out, Geometry)
    np.testing.assert_array_equal(out.face["size"], render_quad.face["size"])
    np.testing.assert_array_equal(out.corner["uv"], render_quad.corner["uv"])
    np.testing.assert_array_equal(out.point["rest"], render_quad.point["rest"])
    assert float(out.point["position"][:, 2].mean()) < float(render_quad.point["position"][:, 2].mean()) - 1e-5


def _uipc_cuda_available() -> bool:
    import ctypes  # noqa: PLC0415
    import importlib  # noqa: PLC0415
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    explicit = os.environ.get("KATA_UIPC_PYTHON")
    if explicit:
        probe = (
            "import ctypes, sys, uipc;"
            "lib = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1');"
            "assert lib.cuInit(0) == 0;"
            "c = ctypes.c_int(0);"
            "assert lib.cuDeviceGetCount(ctypes.byref(c)) == 0 and c.value > 0"
        )
        ok = subprocess.run([explicit, "-c", probe], check=False, capture_output=True).returncode == 0  # noqa: S603
    else:
        try:
            importlib.import_module("uipc")
            lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            count = ctypes.c_int(0)
            ok = bool(lib.cuInit(0) == 0 and lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0)
        except Exception:  # noqa: BLE001
            ok = False
    if os.environ.get("KATA_REQUIRE_UIPC") and not ok:
        msg = "KATA_REQUIRE_UIPC is set but pyuipc/CUDA is unavailable"
        raise AssertionError(msg)
    return ok


def _tet_bar_fixture() -> tuple[Geometry, Data, np.ndarray, list[int], list[int], list[list[float]], list[list[float]]]:
    """Build a 2x2x8 quasi-incompressible tet bar (L=0.20 m) with 10x stiffer end tendons."""
    nx, ny, nz = 2, 2, 8
    xs = np.linspace(-0.02, 0.02, nx + 1)
    ys = np.linspace(-0.02, 0.02, ny + 1)
    zs = np.linspace(0.0, 0.20, nz + 1)
    all_pts = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64)

    def vid(i: int, j: int, k: int) -> int:
        return k * (ny + 1) * (nx + 1) + j * (nx + 1) + i

    is_surface = np.array(
        [
            i in (0, nx) or j in (0, ny) or k in (0, nz)
            for k in range(nz + 1)
            for j in range(ny + 1)
            for i in range(nx + 1)
        ],
        dtype=bool,
    )
    surf_old = np.flatnonzero(is_surface)
    int_old = np.flatnonzero(~is_surface)
    order = np.concatenate([surf_old, int_old])
    remap = np.empty(len(all_pts), dtype=np.int64)
    remap[order] = np.arange(len(all_pts))
    pts = all_pts[order]

    tets: list[list[int]] = []
    cell_moduli: list[list[float]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v000, v100 = vid(i, j, k), vid(i + 1, j, k)
                v010, v110 = vid(i, j + 1, k), vid(i + 1, j + 1, k)
                v001, v101 = vid(i, j, k + 1), vid(i + 1, j, k + 1)
                v011, v111 = vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1)
                sub = (
                    [
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v001, v101, v011],
                        [v111, v110, v101, v011],
                        [v000, v110, v101, v011],
                    ]
                    if (i + j + k) % 2 == 0
                    else [
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v101, v001, v111],
                        [v010, v011, v001, v111],
                        [v100, v010, v001, v111],
                    ]
                )
                tendon = k in (0, nz - 1)
                mod = [150e3, 7500e3] if tendon else [15e3, 750e3]
                for tet in sub:
                    mapped = [int(remap[u]) for u in tet]
                    p0 = pts[mapped[0]]
                    det = float(
                        np.linalg.det(np.stack([pts[mapped[1]] - p0, pts[mapped[2]] - p0, pts[mapped[3]] - p0], axis=1))
                    )
                    if det < 0.0:
                        mapped[2], mapped[3] = mapped[3], mapped[2]
                    tets.append(mapped)
                    cell_moduli.append(mod)

    # Extract outward boundary triangles from the tetrahedral mesh.
    face_counts: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
    for a, b, c, d in tets:
        for tri in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
            key = (min(tri), sorted(tri)[1], max(tri))
            count, _ = face_counts.get(key, (0, tri))
            face_counts[key] = (count + 1, tri)
    tris = [list(tri) for count, tri in face_counts.values() if count == 1]

    surf_pts = pts[: len(surf_old)]
    int_pts = pts[len(surf_old) :]
    bar_geo = simulate.soften(
        Geometry.polygons(surf_pts.astype(np.float32), tris),
        material={"kind": "solid", "mu_pa": 15e3, "kappa_pa": 750e3},
    )
    vol, _ = volume.tet_volume(
        bar_geo,
        cells=tets,
        interior_rest=int_pts.tolist(),
        fiber=[0.0, 0.0, 1.0],
        cell_moduli_pa=cell_moduli,
    )
    assert isinstance(vol, Data)
    bot_ids = [int(i) for i in np.flatnonzero(surf_pts[:, 2] < 1e-6)]
    top_ids = [int(i) for i in np.flatnonzero(surf_pts[:, 2] > 0.20 - 1e-6)]
    top_targets = (surf_pts[top_ids] + np.array([0.0, 0.0, -0.04])).tolist()
    return bar_geo, vol, surf_pts, bot_ids, top_ids, top_targets, cell_moduli


def test_continuation_steps_validation_and_spec() -> None:
    spec = kata.spec("soft_solve")
    assert "continuation_steps" in spec["signature"]
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad)
    bad_values: list[Any] = [0, -2, True, False, 2.5, 1.0, "AUTO", "2", None]
    for bad in bad_values:
        error = ValueError if type(bad) in (int, str) else TypeError
        with pytest.raises(error, match=r"continuation_steps.*integer in \[1, .*auto"):
            simulate.soft_solve(
                bodies={"pad": {"fixed": [0, 1, 2]}},
                volumes=vol,
                continuation_steps=bad,
                iterations=10,
                tolerance_n=1e-6,
                pad=pad,
            )


def test_uipc_worker_affine_polar_interpolation_180_deg_scale() -> None:
    import importlib.util  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    worker_path = Path(__file__).resolve().parents[2] / "crates" / "kata-uipc" / "worker" / "uipc_worker.py"
    spec = importlib.util.spec_from_file_location("kata_uipc_worker_test", worker_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys_modules_key = spec.name
    import sys  # noqa: PLC0415

    sys.modules[sys_modules_key] = mod
    try:
        spec.loader.exec_module(mod)
        pts = np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
            dtype=np.float64,
        )
        # 180-degree rotation around Z combined with 10% scale and translation.
        lin = np.diag([-1.1, -1.1, 1.1])
        shift = np.array([0.2, -0.05, 0.03], dtype=np.float64)
        target = pts @ lin.T + shift
        traj = mod._build_pinned_trajectory({"start": pts, "target": target})  # noqa: SLF001
        assert traj.is_moving
        for t in np.linspace(0.0, 1.0, 41):
            mat = traj.transform(float(t))
            assert mat is not None
            det = float(np.linalg.det(mat[:3, :3]))
            assert det > 0.99, f"degenerate affine interpolation at t={t}: det={det}"
            pts_t = traj.points(float(t))
            np.testing.assert_allclose(pts_t, pts @ mat[:3, :3].T + mat[:3, 3], atol=1e-12)
        np.testing.assert_allclose(traj.points(0.0), pts, atol=1e-12)
        np.testing.assert_allclose(traj.points(1.0), target, atol=1e-12)
        mat1 = traj.transform(1.0)
        assert mat1 is not None
        np.testing.assert_allclose(pts @ mat1[:3, :3].T + mat1[:3, 3], target, atol=1e-12)

        # 180-degree rotation + anisotropic scale + shear also stays strictly orientation-preserving.
        lin_shear = np.array([[-1.1, -0.15, 0.0], [0.0, -0.95, 0.05], [0.0, 0.0, 1.05]], dtype=np.float64)
        target_shear = pts @ lin_shear.T + shift
        traj_shear = mod._build_pinned_trajectory({"start": pts, "target": target_shear})  # noqa: SLF001
        for t in np.linspace(0.0, 1.0, 41):
            mat = traj_shear.transform(float(t))
            assert mat is not None
            assert float(np.linalg.det(mat[:3, :3])) > 0.8
        np.testing.assert_allclose(traj_shear.points(1.0), target_shear, atol=1e-12)
    finally:
        sys.modules.pop(sys_modules_key, None)


@pytest.mark.solver
def test_passive_muscle_shortening_continuation_and_uipc_stark_parity() -> None:
    bar_geo, vol, surf_pts, bot_ids, top_ids, top_targets, _ = _tet_bar_fixture()
    # Rigid obstacle shaft beside the belly (z in [0.03, 0.13]) starting at x = -0.024 and advancing +0.004 m to -0.020.
    bone_start = Geometry.polygons(
        [[-0.024, -0.04, 0.03], [-0.024, 0.04, 0.03], [-0.024, 0.04, 0.13], [-0.024, -0.04, 0.13]],
        [[0, 1, 2], [0, 2, 3]],
    )
    bone_target = bone_start.replace(
        point={"position": bone_start.point["position"] + np.array([0.004, 0.0, 0.0], dtype=np.float32)}
    )
    bone_start_state = Data(
        value={"body": "bone", "rest_digest": None},
        arrays={"position": bone_start.point["position"], "interior": np.zeros((0, 3), dtype=np.float64)},
    )
    bar_start_state = Data(
        value={"body": "muscle", "rest_digest": None},
        arrays={"position": bar_geo.point["position"], "interior": vol.arrays["interior_position"]},
    )
    starts = {"muscle": bar_start_state, "bone": bone_start_state}

    belly_mask = (surf_pts[:, 2] > 0.09) & (surf_pts[:, 2] < 0.11)
    tendon_mask = (surf_pts[:, 2] > 0.02) & (surf_pts[:, 2] < 0.03)
    target_arr = np.asarray(top_targets, dtype=np.float64)

    backends: list[Literal["stark", "uipc"]] = ["stark"]
    if _uipc_cuda_available():
        backends.append("uipc")

    metrics: dict[str, dict[str, float]] = {}
    positions: dict[str, np.ndarray] = {}
    for backend in backends:
        res, rep = simulate.soft_solve(
            bodies={
                "muscle": {
                    "fixed": bot_ids,
                    "pins": [
                        {
                            "points": top_ids,
                            "targets": top_targets,
                            "stiffness_n_m": 1e6,
                            "tolerance_m": 1e-4,
                        }
                    ],
                    "density_kg_m3": 1060.0,
                    "thickness_m": 0.001,
                },
                "bone": {"thickness_m": 0.001},
            },
            volumes=vol,
            contacts=[["muscle", "bone"]],
            pair_friction=[0.1],
            start=starts,
            backend=backend,
            continuation_steps=10,
            iterations=120,
            tolerance_n=1e-3,
            muscle=bar_geo,
            bone=bone_target,
        )
        assert rep["solver"]["name"] == backend
        assert rep["solver"]["continuation_steps"] == 10
        assert rep["geometry"]["crossing_free"]
        assert rep["geometry"]["inverted_cells"]["muscle"] == []

        pos = res["muscle"].arrays["position"].astype(np.float64)
        vol_ratio = float(res["muscle"].value["volume_ratio"])
        drift_m = float(np.linalg.norm(pos[top_ids] - target_arr, axis=1).max())
        belly_bulge = float((pos[belly_mask, 1].max() - pos[belly_mask, 1].min()) - 0.04)
        tendon_bulge = float((pos[tendon_mask, 1].max() - pos[tendon_mask, 1].min()) - 0.04)
        belly_min_x = float(pos[belly_mask, 0].min())

        assert 0.97 <= vol_ratio <= 1.03, f"{backend}: V/V0={vol_ratio}"
        assert belly_bulge > 1.5 * tendon_bulge, f"{backend}: belly={belly_bulge} vs tendon={tendon_bulge}"
        assert drift_m < 1.5e-4, f"{backend}: anchor drift={drift_m} m"
        assert belly_min_x > -0.020, f"{backend}: belly penetrated bone x=-0.020 ({belly_min_x})"

        metrics[backend] = {"vol_ratio": vol_ratio, "belly_bulge": belly_bulge, "tendon_bulge": tendon_bulge}
        positions[backend] = pos

    if "uipc" in metrics:
        assert abs(metrics["uipc"]["vol_ratio"] - metrics["stark"]["vol_ratio"]) < 0.015
        assert abs(metrics["uipc"]["belly_bulge"] - metrics["stark"]["belly_bulge"]) < 3e-3
        assert float(np.linalg.norm(positions["uipc"] - positions["stark"], axis=1).mean()) < 2e-3


@pytest.mark.solver
def test_uipc_stiff_barycentric_equilibrium_balances_support_torque() -> None:
    if not _uipc_cuda_available():
        pytest.skip("CUDA unavailable")

    material = {"kind": "membrane", **SURFACE}
    a = simulate.soften(
        Geometry.polygons([[0.04, 0.04, 0.002], [0.14, 0.04, 0.002], [0.04, 0.14, 0.002]], [0, 1, 2]),
        material=material,
    )
    b = simulate.soften(Geometry.polygons([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]], [0, 1, 2]), material=material)
    weights = [0.6, 0.2, 0.2]
    attachment = {
        "body": "a",
        "support": "b",
        "kind": "point_triangle",
        "points": [0],
        "targets": [[0, 1, 2]],
        "bary": [weights],
    }
    tol = 1e-6
    for stiffness, tolerance in [(1e6, None), (10.0, 1e-5), (10.0, None)]:
        positions = {}
        for backend in ("stark", "uipc"):
            result, report = simulate.soft_solve(
                bodies={"a": {"guide_n_m": 5.0, "loads_n": {0: [0, 0, 0.1]}}, "b": {"guide_n_m": 10.0}},
                attachments=[{**attachment, "stiffness_n_m": stiffness, "tolerance_m": tolerance}],
                a=a,
                b=b,
                backend=backend,
                continuation_steps=1,
                iterations=150,
                tolerance_n=tol,
            )
            assert report["solver"]["name"] == backend
            assert report["progress"]["converged"]
            assert report["progress"]["residual_n"] <= tol
            x = result["b"].arrays["position"].astype(np.float64)
            positions[backend] = x
            # Internal forces and the attachment have no net moment about its anchor.
            arms = x - weights @ x
            guides = 10 * (b.point["position"] - x)
            moment = np.linalg.norm(np.cross(arms, guides).sum(axis=0))
            assert moment <= tol * np.linalg.norm(arms, axis=1).sum()
        np.testing.assert_allclose(positions["uipc"], positions["stark"], atol=1e-5)


@pytest.mark.solver
def test_uipc_hard_pin_retries_before_accepting_composite_motion() -> None:
    if not _uipc_cuda_available():
        pytest.skip("CUDA unavailable")
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    goal = [0, 0, 0.11]
    tolerance = 1e-5
    body = {
        "fixed": [0, 1, 2],
        "pins": [{"points": [3], "targets": [goal], "stiffness_n_m": 1e6, "tolerance_m": tolerance}],
        "density_kg_m3": 0.0,
        "surface_moduli_n_m": {"tension_n_m": 400.0, "area_n_m": 800.0},
        "loads_n": {3: [0, 0, -20.0]},
    }
    for backend, attempts in [("stark", 30), ("uipc", 30), ("uipc", 1)]:
        result, report = simulate.soft_solve(
            bodies={"pad": body},
            pad=pad,
            volumes=vol,
            gravity=[0, -9.81, 0],
            solver={"attempts": attempts},
            backend=backend,
            continuation_steps=2,
            iterations=150,
            tolerance_n=1e-6,
        )
        assert report["solver"]["name"] == backend
        progress = report["progress"]
        if attempts == 1:
            assert not progress["converged"]
            assert progress["retries"] == 0
            assert progress["target_fraction"] == 0.5
        else:
            assert progress["converged"]
            assert progress["retries"] > 0
            assert progress["target_fraction"] == 1.0
            assert np.linalg.norm(result["pad"].arrays["position"][3] - goal) <= tolerance


@pytest.mark.solver
def test_masked_near_rim_contact_routes_to_stark() -> None:
    top = np.array([[-0.03, 0.01, -0.03], [0, 0.01, 0.03], [0.03, 0.01, -0.03]])
    base = Geometry.polygons(top * [1.01, 0, 1.01], [0, 1, 2])
    tips = simulate.soften(Geometry.polygons(top, [0, 1, 2]), material={"kind": "membrane", **SURFACE})
    pin = {"points": [0, 1, 2], "targets": (top - [0, 0.02, 0]).tolist(), "stiffness_n_m": 5.0, "tolerance_m": 0.0}
    settings: dict[str, Any] = {
        "bodies": {"base": {"thickness_m": 0.001}, "tips": {"thickness_m": 0.001, "density_kg_m2": 0.1, "pins": [pin]}},
        "base": base,
        "tips": tips,
        "contacts": [["base", "tips"]],
        "pair_friction": [0.0],
        "solver": {"triangle_point_enabled": True, "edge_edge_enabled": False},
        "iterations": 120,
        "tolerance_n": 1e-5,
    }
    with pytest.raises(ValueError, match="contact_primitive_filter"):
        simulate.soft_solve(backend="uipc", **settings)
    result, report = simulate.soft_solve(backend="auto", **settings)
    assert report["solver"]["name"] == "stark"
    assert report["progress"]["converged"]
    assert report["geometry"]["crossing_free"]
    assert result["tips"].arrays["position"][:, 1].min() > 0.0018


@pytest.mark.solver
def test_uipc_and_stark_attachments_parity_fem_rigid_and_fem_fem() -> None:
    backends: list[Literal["stark", "uipc"]] = ["stark"]
    if _uipc_cuda_available():
        backends.append("uipc")

    sup_start = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], [0, 1, 2], point_ids=[10, 11, 12]
    )
    sup_moved = sup_start.replace(
        point={"position": sup_start.point["position"] + np.array([0.0, 0.0, 0.03], dtype=np.float32)}
    )
    drv_geo = simulate.soften(
        Geometry.polygons([[0.05, 0.05, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]], [0, 1, 2], point_ids=[20, 21, 22]),
        material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0},
    )
    attachments = [
        {
            "body": "driven",
            "support": "support",
            "kind": "point_triangle",
            "points": [20],
            "targets": [[10, 11, 12]],
            "bary": [[0.5, 0.25, 0.25]],
            "stiffness_n_m": 1e5,
            "tolerance_m": 1e-4,
        },
        {
            "body": "driven",
            "support": "support",
            "kind": "point_edge",
            "points": [21],
            "targets": [[10, 11]],
            "bary": [[0.5, 0.5]],
            "stiffness_n_m": 1e5,
            "tolerance_m": 1e-4,
        },
        {
            "body": "driven",
            "support": "support",
            "kind": "point_point",
            "points": [22],
            "targets": [[10]],
            "stiffness_n_m": 1e5,
            "tolerance_m": 1e-4,
        },
    ]

    # Case 1: FEM -> rigid moving support
    rigid_pos: dict[str, np.ndarray] = {}
    for backend in backends:
        res, rep = simulate.soft_solve(
            bodies={"driven": {"density_kg_m2": 0.25}, "support": {}},
            attachments=attachments,
            backend=backend,
            continuation_steps=6,
            iterations=100,
            tolerance_n=1e-4,
            driven=drv_geo,
            support=sup_moved,
        )
        assert rep["solver"]["name"] == backend
        rigid_pos[backend] = res["driven"].arrays["position"].astype(np.float64)
        np.testing.assert_allclose(rigid_pos[backend][:, 2], 0.03, atol=3e-4)

    # Case 2: FEM -> FEM (soft moving support driven by moving pins)
    sup_soft = simulate.soften(sup_start, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    ff_pos: dict[str, np.ndarray] = {}
    for backend in backends:
        res, rep = simulate.soft_solve(
            bodies={
                "driven": {"density_kg_m2": 0.25},
                "support": {
                    "density_kg_m2": 0.25,
                    "pins": [
                        {
                            "points": [10, 11, 12],
                            "targets": sup_moved.point["position"].astype(np.float64).tolist(),
                            "stiffness_n_m": 1e6,
                            "tolerance_m": 1e-5,
                        }
                    ],
                },
            },
            attachments=attachments,
            backend=backend,
            continuation_steps=6,
            iterations=100,
            tolerance_n=1e-4,
            driven=drv_geo,
            support=sup_soft,
        )
        assert rep["solver"]["name"] == backend
        ff_pos[backend] = res["driven"].arrays["position"].astype(np.float64)
        np.testing.assert_allclose(ff_pos[backend][:, 2], 0.03, atol=3e-4)

    if "uipc" in rigid_pos:
        np.testing.assert_allclose(rigid_pos["uipc"], rigid_pos["stark"], atol=3e-4)
        np.testing.assert_allclose(ff_pos["uipc"], ff_pos["stark"], atol=3e-4)


def test_soft_diagnostics_registered_exact_volume_svd_stretch_and_edge_filter() -> None:
    assert kata.spec("soft_diagnostics")["kind"] == "query"

    # Anisotropic scaling F = diag(1.5, 0.8, 1.0): J = V/V0 = 1.2, stretches = (1.5, 1.0, 0.8).
    rest_pad = _pad()
    scaled_pos = rest_pad.point["position"] * np.array([1.5, 0.8, 1.0], dtype=np.float32)
    scaled_pad = rest_pad.replace(point={"rest": rest_pad.point["position"].copy(), "position": scaled_pos})
    vol, _ = volume.tet_volume(scaled_pad, cells=CELLS_SINGLE)
    diag = simulate.soft_diagnostics(scaled_pad, volume=vol)
    assert diag["cell_count"] == 1
    assert diag["inverted_count"] == 0
    assert diag["inverted_cells"] == []
    assert diag["rest_volume_m3"] == pytest.approx(0.001 / 6.0, rel=1e-6)
    assert diag["live_volume_m3"] == pytest.approx(1.2 * 0.001 / 6.0, rel=1e-6)
    assert diag["volume_ratio"] == pytest.approx(1.2, rel=1e-6)
    assert diag["j_min"] == pytest.approx(1.2, rel=1e-6)
    assert diag["j_max"] == pytest.approx(1.2, rel=1e-6)
    assert diag["stretch_min"] == pytest.approx(0.8, rel=1e-6)
    assert diag["stretch_p05"] == pytest.approx(0.8, rel=1e-6)
    assert diag["stretch_p95"] == pytest.approx(1.5, rel=1e-6)
    assert diag["stretch_max"] == pytest.approx(1.5, rel=1e-6)
    assert diag["min_radius_ratio"]["rest"] > 0.0
    assert diag["min_radius_ratio"]["live"] > 0.0
    assert diag["edge_count"] == 6
    assert diag["edge_ratio_min"] == pytest.approx(0.8, rel=1e-5)
    assert diag["edge_ratio_max"] == pytest.approx(1.5, rel=1e-5)
    assert diag["safe_fraction"] == pytest.approx(1.0)
    assert diag["recommended_continuation_steps"] == 1
    assert diag["blamed_pins"] == []
    assert diag["blamed_pin_ids"] == []

    # Pure shear F = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]: J = 1, principal stretches = (phi, 1, 1/phi).
    p = rest_pad.point["position"].copy()
    shear_pos = np.column_stack([p[:, 0] + p[:, 1], p[:, 1], p[:, 2]]).astype(np.float32)
    sheared = rest_pad.replace(point={"rest": p, "position": shear_pos})
    shear_vol, _ = volume.tet_volume(sheared, cells=CELLS_SINGLE)
    shear_diag = simulate.soft_diagnostics(sheared, volume=shear_vol)
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    assert shear_diag["volume_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert shear_diag["j_min"] == pytest.approx(1.0, rel=1e-6)
    assert shear_diag["stretch_max"] == pytest.approx(phi, rel=1e-5)
    assert shear_diag["stretch_min"] == pytest.approx(1.0 / phi, rel=1e-5)

    # Surface-only diagnostics (volume=None) omits rest edges shorter than 5e-4 m.
    tiny_and_normal = Geometry.polygons(
        [[0.0, 0.0, 0.0], [2e-4, 0.0, 0.0], [0.0, 0.1, 0.0]],
        [[0, 1, 2]],
        3,
    )
    stretched_tiny = tiny_and_normal.replace(
        point={
            "rest": tiny_and_normal.point["position"].copy(),
            "position": np.array([[0.0, 0.0, 0.0], [2e-3, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32),
        }
    )
    surf_diag = simulate.soft_diagnostics(stretched_tiny)
    assert surf_diag["cell_count"] is None
    assert surf_diag["inverted_count"] is None
    assert surf_diag["edge_count"] == 2
    assert surf_diag["edge_ratio_max"] < 1.05


def test_soft_diagnostics_anchor_drift_and_pin_formats() -> None:
    high_ids = np.array([(1 << 63) + 10, (1 << 63) + 20, (1 << 63) + 30, (1 << 63) + 40], dtype=np.uint64)
    pad = _pad().replace(point={"id": high_ids, "rest": _pad().point["position"].copy()})
    vol, _ = volume.tet_volume(pad, cells=CELLS_SUBDIVIDED, interior_rest=[CENTRE])

    # Simulated state with reversed point ID order and known drift at each pin.
    drifted = pad.point["position"].astype(np.float32).copy()
    drifted[0] += np.array([0.001, 0.0, 0.0], dtype=np.float32)
    drifted[1] += np.array([0.0, 0.004, 0.0], dtype=np.float32)
    drifted[2] += np.array([0.0, 0.0, 0.002], dtype=np.float32)
    rev = np.array([3, 2, 1, 0])
    state = Data(
        value={"body": "pad"},
        arrays={
            "id": high_ids[rev],
            "position": drifted[rev],
            "interior": np.asarray([CENTRE], dtype=np.float64),
        },
    )
    id0, id1, id2 = (int(high_ids[0]), int(high_ids[1]), int(high_ids[2]))

    diag_list = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[id0, id1, id2])
    assert diag_list["pin_count"] == 3
    assert diag_list["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)
    assert diag_list["anchor_drift_p95_m"] == pytest.approx(np.percentile([0.001, 0.004, 0.002], 95.0), abs=1e-6)
    assert diag_list["worst_pin_id"] == id1

    # Nested groups, dict mapping, and soft_solve pin-group dicts all produce identical drift.
    diag_nested = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[[id0], [id1, id2]])
    assert diag_nested["worst_pin_id"] == id1
    assert diag_nested["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)

    pin_map = {
        str(id0): pad.point["position"][0].tolist(),
        id1: pad.point["position"][1].tolist(),
        id2: pad.point["position"][2].tolist(),
    }
    diag_map = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=pin_map)
    assert diag_map["worst_pin_id"] == id1
    assert diag_map["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)

    pin_groups = [{"points": [id0, id1], "targets": pad.point["position"][:2].tolist()}, {"points": [id2]}]
    diag_groups = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=pin_groups)
    assert diag_groups["worst_pin_id"] == id1
    assert diag_groups["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)

    # PinSpec dicts with empty targets, mixed points + interior, and interior-only groups.
    diag_empty_targets = simulate.soft_diagnostics(
        pad,
        volume=vol,
        state=state,
        pins=[{"points": [id0, id1, id2], "targets": []}],
    )
    assert diag_empty_targets["pin_count"] == 3
    assert diag_empty_targets["worst_pin_id"] == id1
    assert diag_empty_targets["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)

    mixed_targets = [*pad.point["position"][:2].tolist(), list(CENTRE)]
    diag_mixed = simulate.soft_diagnostics(
        pad,
        volume=vol,
        state=state,
        pins=[{"points": [id0, id1], "interior": [0], "targets": mixed_targets}, {"points": [id2], "targets": []}],
    )
    assert diag_mixed["pin_count"] == 3
    assert diag_mixed["worst_pin_id"] == id1
    assert diag_mixed["anchor_drift_max_m"] == pytest.approx(0.004, abs=1e-6)

    diag_interior_only = simulate.soft_diagnostics(
        pad,
        volume=vol,
        state=state,
        pins=[{"interior": [0], "targets": [list(CENTRE)]}],
    )
    assert diag_interior_only["pin_count"] == 0
    assert diag_interior_only["anchor_drift_max_m"] is None
    assert diag_interior_only["worst_pin_id"] is None

    # Explicit targets array overrides geometry position.
    custom_targets = pad.point["position"][:3].astype(np.float64).copy()
    custom_targets[2] += np.array([0.0, 0.0, 0.01])
    diag_targets = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[id0, id1, id2], targets=custom_targets)
    assert diag_targets["worst_pin_id"] == id2
    assert diag_targets["anchor_drift_max_m"] == pytest.approx(0.008, abs=1e-6)


def test_soft_diagnostics_pose_preflight_inversion_pin_blame_and_safe_fraction() -> None:
    high_ids = np.array([(1 << 63) + 1, (1 << 63) + 2, (1 << 63) + 3, (1 << 63) + 4], dtype=np.uint64)
    rest_geom = _pad().replace(point={"id": high_ids})
    vol, _ = volume.tet_volume(rest_geom, cells=CELLS_SUBDIVIDED, interior_rest=[CENTRE])

    # Move apex (point 3, id +4) down across z=0 from z=+0.1 to z=-0.05 while interior stays at rest [0.025]*3.
    posed_pos = rest_geom.point["position"].copy()
    posed_pos[3] = np.array([0.0, 0.0, -0.05], dtype=np.float32)
    posed_geom = rest_geom.replace(point={"rest": rest_geom.point["position"].copy(), "position": posed_pos})

    all_ids = [int(v) for v in high_ids]
    culprit_id = all_ids[3]
    diag = simulate.soft_diagnostics(posed_geom, volume=vol, pins=all_ids)
    assert diag["inverted_count"] > 0
    assert len(diag["inverted_cells"]) == diag["inverted_count"]
    assert diag["j_min"] < 0.0
    assert diag["stretch_min"] < 0.0
    assert diag["blamed_pin_ids"][0] == culprit_id
    assert diag["blamed_pins"][0]["point_id"] == culprit_id
    assert diag["blamed_pins"][0]["is_pin"] is True
    assert diag["blamed_pins"][0]["incident_inverted_cells"] > 0
    assert diag["blamed_pins"][0]["distance_m"] == 0.0
    assert diag["blamed_pins"][0]["displacement_m"] == pytest.approx(0.15, abs=1e-5)

    # Verify safe_fraction strictly eliminates all inversions under linear interpolation from rest.
    alpha = diag["safe_fraction"]
    assert 0.0 < alpha < 1.0
    assert diag["recommended_continuation_steps"] >= 2
    interp_surf = rest_geom.point["position"] + np.float32(alpha) * (posed_pos - rest_geom.point["position"])
    interp_geom = rest_geom.replace(point={"rest": rest_geom.point["position"].copy(), "position": interp_surf})
    safe_diag = simulate.soft_diagnostics(interp_geom, volume=vol, pins=all_ids)
    assert safe_diag["inverted_count"] == 0
    assert safe_diag["j_min"] > 0.0

    # Without pins, moved surface vertex culprit is still blamed with is_pin=False.
    no_pin_diag = simulate.soft_diagnostics(posed_geom, volume=vol)
    assert no_pin_diag["blamed_pin_ids"][0] == culprit_id
    assert no_pin_diag["blamed_pins"][0]["is_pin"] is False

    # Purely indirect blame: invert only cell 0 ([4, 1, 2, 3]) via interior node 4 while pinning only vertex 0.
    interior_inv_state = Data(
        value={"body": "pad"},
        arrays={
            "id": high_ids,
            "position": rest_geom.point["position"].copy(),
            "interior": np.array([[0.06, 0.06, 0.06]], dtype=np.float64),
        },
    )
    diag_indirect = simulate.soft_diagnostics(rest_geom, volume=vol, state=interior_inv_state, pins=[all_ids[0]])
    assert diag_indirect["inverted_cells"] == [0]
    assert diag_indirect["blamed_pin_ids"] == [all_ids[0]]
    assert diag_indirect["blamed_pins"][0]["is_pin"] is True
    assert diag_indirect["blamed_pins"][0]["incident_inverted_cells"] == 0
    assert diag_indirect["blamed_pins"][0]["distance_m"] > 0.0

    # max_inverted_cells caps the returned list while preserving exact inverted_count.
    capped = simulate.soft_diagnostics(posed_geom, volume=vol, max_inverted_cells=1)
    assert capped["inverted_count"] == diag["inverted_count"]
    assert len(capped["inverted_cells"]) == 1


def test_soft_diagnostics_validation() -> None:
    pad = _pad()
    vol = _pad_volume(pad, subdivided=True)
    with pytest.raises(ValueError, match="max_inverted_cells"):
        simulate.soft_diagnostics(pad, volume=vol, max_inverted_cells=-1)
    with pytest.raises(TypeError, match="max_inverted_cells"):
        simulate.soft_diagnostics(pad, volume=vol, max_inverted_cells=True)
    with pytest.raises(ValueError, match="targets array requires pins"):
        simulate.soft_diagnostics(pad, volume=vol, targets=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="unknown point ID"):
        simulate.soft_diagnostics(pad, volume=vol, pins=[999])
    with pytest.raises(ValueError, match="must be finite"):
        simulate.soft_diagnostics(pad, volume=vol, pins=[0], targets=[[float("nan"), 0.0, 0.0]])
    bad_state = Data(
        value={"body": "pad"},
        arrays={"id": [0, 1], "position": [[0, 0, 0], [1, 0, 0]], "interior": [CENTRE]},
    )
    with pytest.raises(ValueError, match="do not match geometry"):
        simulate.soft_diagnostics(pad, volume=vol, state=bad_state)
    with pytest.raises(ValueError, match="at least one point or interior node"):
        simulate.soft_diagnostics(pad, volume=vol, pins=[{"points": [], "interior": []}])
    with pytest.raises(ValueError, match="shape"):
        simulate.soft_diagnostics(pad, volume=vol, pins=[{"points": [0], "interior": [0], "targets": [[0, 0, 0]]}])

    # Face-less Geometry returns zero-edge stats cleanly instead of raising KeyError.
    point_cloud = Geometry(
        point={
            "id": np.array([0, 1, 2], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32),
        }
    )
    cloud_diag = simulate.soft_diagnostics(point_cloud)
    assert cloud_diag["edge_count"] == 0
    assert cloud_diag["edge_ratio_min"] is None
    assert cloud_diag["edge_ratio_p01"] is None
    assert cloud_diag["edge_ratio_p99"] is None
    assert cloud_diag["edge_ratio_max"] is None


@pytest.mark.solver
def test_soft_diagnostics_post_soft_solve_agreement() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    vol = _pad_volume(pad, subdivided=True)
    fixed = [0, 1, 2]
    results, report = simulate.soft_solve(
        bodies={"pad": {"fixed": fixed, "loads_n": {3: [0.0, 0.0, -0.5]}}},
        volumes=vol,
        iterations=120,
        tolerance_n=1e-6,
        pad=pad,
    )
    assert report["progress"]["converged"]
    diag = simulate.soft_diagnostics(pad, volume=vol, state=results["pad"], pins=fixed)
    assert diag["inverted_count"] == 0
    assert diag["volume_ratio"] == pytest.approx(results["pad"].value["volume_ratio"], rel=1e-5)
    assert diag["anchor_drift_max_m"] < 1e-6
    assert diag["stretch_min"] < 1.0
    assert diag["safe_fraction"] == pytest.approx(1.0)


def _hex_lobe_fixture(xs: list[float], ys: list[float], zs: list[float]) -> tuple[Geometry, Data]:
    nx, ny, nz = len(xs), len(ys), len(zs)

    def idx(gx: int, gy: int, gz: int) -> int:
        return (gz * ny + gy) * nx + gx

    pts = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64)
    tets: list[list[int]] = []
    for gz in range(nz - 1):
        for gy in range(ny - 1):
            for gx in range(nx - 1):
                v000, v100 = idx(gx, gy, gz), idx(gx + 1, gy, gz)
                v010, v110 = idx(gx, gy + 1, gz), idx(gx + 1, gy + 1, gz)
                v001, v101 = idx(gx, gy, gz + 1), idx(gx + 1, gy, gz + 1)
                v011, v111 = idx(gx, gy + 1, gz + 1), idx(gx + 1, gy + 1, gz + 1)
                raw = (
                    [
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v011, v001, v101],
                        [v110, v111, v011, v101],
                        [v000, v110, v011, v101],
                    ]
                    if (gx + gy + gz) % 2 == 0
                    else [
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v101, v001, v111],
                        [v010, v011, v111, v001],
                        [v100, v010, v111, v001],
                    ]
                )
                for tet in raw:
                    a, b, c, d = tet
                    det = float(np.linalg.det(np.stack([pts[b] - pts[a], pts[c] - pts[a], pts[d] - pts[a]], axis=1)))
                    tets.append([a, b, d, c] if det < 0 else tet)

    face_map: dict[tuple[int, int, int], tuple[int, list[int]]] = {}
    for a, b, c, d in tets:
        for tri in ([a, c, b], [a, b, d], [a, d, c], [b, c, d]):
            s0, s1, s2 = sorted(tri)
            key = (s0, s1, s2)
            cnt, stored = face_map.get(key, (0, tri))
            face_map[key] = (cnt + 1, stored)
    tris = [tri for cnt, tri in face_map.values() if cnt == 1]
    geo = simulate.soften(
        Geometry.polygons(pts.astype(np.float32), tris),
        material={"kind": "solid", "mu_pa": 1200.0, "kappa_pa": 9600.0},
    )
    vol, _ = volume.tet_volume(geo, cells=tets)
    assert isinstance(vol, Data)
    return geo, vol


def _mirror_lobe_x(geo: Geometry, vol: Data) -> tuple[Geometry, Data]:
    pts = geo.point["position"].copy()
    pts[:, 0] = -pts[:, 0]
    tris = geo.corner["point"].reshape(-1, 3)[:, [0, 2, 1]]
    mirrored = simulate.soften(
        Geometry.polygons(pts, tris),
        material=geo.whole["soft"],
    )
    tets = vol.arrays["cells"][:, [0, 1, 3, 2]].tolist()
    m_vol, _ = volume.tet_volume(mirrored, cells=tets)
    assert isinstance(m_vol, Data)
    return mirrored, m_vol


@pytest.mark.solver
def test_uipc_nodal_loads_links_and_contact_regions() -> None:
    backends: list[Literal["stark", "uipc"]] = ["stark"]
    if _uipc_cuda_available():
        backends.append("uipc")

    # 1. Nodal loads + two-sided cross_links parity between Stark and UIPC.
    pad = simulate.soften(_pad(), material={"kind": "solid", "mu_pa": 5000.0, "kappa_pa": 15000.0})
    vol = _pad_volume(pad)
    anchor = Geometry.polygons(
        [[0.0, 0.0, 0.22], [0.1, 0.0, 0.22], [0.0, 0.1, 0.22]],
        [[0, 1, 2]],
        point_ids=[10, 11, 12],
    )
    tip_pos: dict[str, np.ndarray] = {}
    for backend in backends:
        res, rep = simulate.soft_solve(
            bodies={
                "pad": {"fixed": [0, 1, 2], "density_kg_m3": 1000.0, "loads_n": {3: [0.4, -0.2, 0.0]}},
                "anchor": {},
            },
            volumes=vol,
            links=[{"bodies": ["pad", "anchor"], "a": 3, "b": 10, "rest_m": 0.06, "stiffness_n_m": 120.0}],
            backend=backend,
            continuation_steps=4,
            iterations=120,
            tolerance_n=1e-4,
            pad=pad,
            anchor=anchor,
        )
        assert rep["solver"]["name"] == backend
        assert rep["progress"]["converged"]
        tip_pos[backend] = res["pad"].arrays["position"][3].astype(np.float64)
        assert tip_pos[backend][0] > 0.002
        assert tip_pos[backend][2] > 0.105

    if "uipc" in tip_pos:
        np.testing.assert_allclose(tip_pos["uipc"], tip_pos["stark"], atol=1.5e-3)

    # 2. Per-body contact_regions on live CUDA (included region stops on floor, excluded region passes through).
    if "uipc" not in backends:
        return
    floor = Geometry.polygons(
        [[-0.4, 0.0, -0.4], [0.4, 0.0, -0.4], [0.4, 0.0, 0.4], [-0.4, 0.0, 0.4]],
        [[0, 2, 1], [0, 3, 2]],
    )
    sheet = simulate.soften(
        Geometry.polygons(
            [
                [-0.15, 0.015, -0.05],
                [-0.05, 0.015, -0.05],
                [-0.10, 0.015, 0.05],
                [0.05, 0.015, -0.05],
                [0.15, 0.015, -0.05],
                [0.10, 0.015, 0.05],
            ],
            [[0, 2, 1], [3, 5, 4]],
        ).replace(face={"region/active": np.array([True, False])}),
        material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0},
    )
    c_res, c_rep = simulate.soft_solve(
        bodies={
            "floor": {"thickness_m": 0.001},
            "sheet": {"thickness_m": 0.001, "density_kg_m2": 0.25, "contact_regions": ["active"]},
        },
        contacts=[["floor", "sheet"]],
        gravity=[0.0, -9.81, 0.0],
        backend="uipc",
        iterations=20,
        tolerance_n=1e-3,
        floor=floor,
        sheet=sheet,
    )
    assert c_rep["solver"]["name"] == "uipc"
    s_pos = c_res["sheet"].arrays["position"]
    assert float(s_pos[:3, 1].min()) > 0.0
    assert float(s_pos[3:, 1].max()) < -0.05


@pytest.mark.solver
def test_uipc_coupled_dual_lobe_membrane_self_contact_valley() -> None:
    if not _uipc_cuda_available():
        return
    ys = [-0.03, 0.0, 0.03]
    zs = [0.0, 0.05]
    left_geo, left_vol = _hex_lobe_fixture([-0.085, -0.050, -0.015], ys, zs)
    right_geo, right_vol = _mirror_lobe_x(left_geo, left_vol)
    vols = {"left": left_vol, "right": right_vol}

    def lobe_id(gx: int, gy: int, gz: int) -> int:
        return (gz * 3 + gy) * 3 + gx

    back_pins = [lobe_id(gx, gy, 0) for gy in range(3) for gx in range(3)]
    left_fx = (0.50, 0.25, 0.0)
    left_loads = {lobe_id(gx, gy, 1): [left_fx[gx], 0.0, 0.0] for gy in range(3) for gx in range(3)}
    right_loads = {lobe_id(gx, gy, 1): [-left_fx[gx], 0.0, 0.0] for gy in range(3) for gx in range(3)}

    profile = [
        (-0.088, 0.050),
        (-0.050, 0.053),
        (-0.012, 0.053),
        (-0.009, 0.036),
        (0.000, 0.022),
        (0.009, 0.036),
        (0.012, 0.053),
        (0.050, 0.053),
        (0.088, 0.050),
    ]
    sh_pts = np.array([[x, y, z] for y in ys for x, z in profile], dtype=np.float32)
    sh_tris: list[list[int]] = []
    central_mask: list[bool] = []
    for row in range(2):
        for col in range(8):
            a, b = row * 9 + col, row * 9 + col + 1
            c, d = (row + 1) * 9 + col + 1, (row + 1) * 9 + col
            tris_pair = [[a, b, c], [a, c, d]] if col < 4 else [[a, b, d], [b, c, d]]
            sh_tris.extend(tris_pair)
            in_center = 1 <= col < 7
            central_mask.extend([in_center, in_center])
    shell_geo = simulate.soften(
        Geometry.polygons(sh_pts, sh_tris).replace(face={"region/central": np.array(central_mask)}),
        material={"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 20.0},
    )
    midline = [row * 9 + 4 for row in range(3)]
    tether_specs = (
        (0, "left", 0, 300.0),
        (1, "left", 1, 500.0),
        (2, "left", 2, 600.0),
        (6, "right", 2, 600.0),
        (7, "right", 1, 500.0),
        (8, "right", 0, 300.0),
    )
    coupled_links = [
        {
            "bodies": ["shell", lobe_name],
            "a": row * 9 + col,
            "b": lobe_id(l_ix, row, 1),
            "rest_m": 0.003,
            "stiffness_n_m": stiff,
        }
        for row in range(3)
        for col, lobe_name, l_ix, stiff in tether_specs
    ]

    k_res, k_rep = simulate.soft_solve(
        bodies={
            "left": {"fixed": back_pins, "density_kg_m3": 1000.0, "thickness_m": 0.001, "loads_n": left_loads},
            "right": {"fixed": back_pins, "density_kg_m3": 1000.0, "thickness_m": 0.001, "loads_n": right_loads},
            "shell": {
                "fixed": midline,
                "density_kg_m2": 0.25,
                "thickness_m": 0.001,
                "bending_nm": 1e-4,
                "contact_regions": ["central"],
            },
        },
        volumes=vols,
        links=coupled_links,
        contacts=[["shell", "shell"], ["left", "right"], ["left", "shell"], ["right", "shell"]],
        pair_friction=[0.1, 0.1, 0.1, 0.1],
        backend="auto",
        continuation_steps=8,
        iterations=80,
        tolerance_n=1e-3,
        left=left_geo,
        right=right_geo,
        shell=shell_geo,
    )
    assert k_rep["solver"]["name"] == "uipc"
    assert k_rep["progress"]["converged"]
    assert k_rep["geometry"]["crossing_free"]
    assert k_rep["geometry"]["inverted_cells"] == {"left": [], "right": []}
    assert simulate.soft_diagnostics(left_geo, volume=left_vol, state=k_res["left"])["inverted_count"] == 0
    assert simulate.soft_diagnostics(right_geo, volume=right_vol, state=k_res["right"])["inverted_count"] == 0

    sh_out = k_res["shell"].arrays["position"].astype(np.float64)
    np.testing.assert_allclose(sh_out[midline, 2], 0.022, atol=5e-5)
    for row in range(3):
        assert sh_out[row * 9 + 3, 0] < 0.0 < sh_out[row * 9 + 5, 0]
        assert sh_out[row * 9 + 5, 0] - sh_out[row * 9 + 3, 0] > 5e-4
        assert sh_out[row * 9 + 6, 0] > sh_out[row * 9 + 2, 0]
        assert sh_out[row * 9 + 6, 0] - sh_out[row * 9 + 2, 0] < 0.009
    z_flank = 0.5 * (float(sh_out[9:13, 2].max()) + float(sh_out[14:18, 2].max()))
    assert z_flank - sh_out[9 + 4, 2] > (0.053 - 0.022) + 0.0025


def test_uipc_worker_quasistatic_step_metrics_and_dt() -> None:
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    worker_path = Path(__file__).resolve().parents[2] / "crates" / "kata-uipc" / "worker" / "uipc_worker.py"
    spec = importlib.util.spec_from_file_location("kata_uipc_worker_qs_test", worker_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        assert mod._select_dt({"pairs": []}) == mod.CONTACT_FREE_DT_S  # noqa: SLF001
        assert mod._select_dt({"pairs": [[0, 1]]}) == mod.DEFAULT_DT_S  # noqa: SLF001

        state = mod._BodyState(  # noqa: SLF001
            slot=None,
            fixed_mask=np.array([True, False], dtype=bool),
            nodal_mass=np.array([2.0, 0.5], dtype=np.float64),
        )
        dt = 0.05
        prev = [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)]
        curr = [np.array([[0.0, 0.0, 0.0], [0.0, -0.01, 0.0]], dtype=np.float64)]

        # After a velocity quench (v_prev = 0), exact BDF1 residual is M * (x_k - x_{k-1}) / dt^2.
        v_zero = [np.zeros((2, 3), dtype=np.float64)]
        max_disp, res_quenched, ke, v_curr = mod._step_metrics([state], curr, prev, v_zero, dt)  # noqa: SLF001
        assert max_disp == pytest.approx(0.01)
        assert res_quenched == pytest.approx(0.5 * 0.01 / (dt * dt))
        assert ke == pytest.approx(0.5 * 0.5 * (0.01 / dt) ** 2)
        np.testing.assert_allclose(v_curr[0][1], [0.0, -0.2, 0.0])

        # Constant velocity across consecutive frames has zero inertial acceleration residual.
        curr2 = [np.array([[0.0, 0.0, 0.0], [0.0, -0.02, 0.0]], dtype=np.float64)]
        _, res_const_v, _, _ = mod._step_metrics([state], curr2, curr, v_curr, dt)  # noqa: SLF001
        assert res_const_v == pytest.approx(0.0, abs=1e-12)
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.solver
def test_uipc_quasistatic_hanging_curtain_convergence() -> None:
    if not _uipc_cuda_available():
        pytest.skip("uipc CUDA backend unavailable")

    nx, ny = 4, 4
    rows = [
        [[-0.10 + 0.20 * col / nx, 1.60 - 0.30 * row / ny, -0.14] for col in range(nx + 1)] for row in range(ny + 1)
    ]
    curtain_quad = surface.subd_cage(rows)
    cage_geom, _ = surface.surface_shell(curtain_quad, thickness_m=0.025)
    cage_vol, _ = volume.tet_mesh(cage_geom)
    soft_cage = simulate.soften(cage_geom, material={"kind": "solid", "mu_pa": 8000.0, "kappa_pa": 25000.0})
    top_y = float(cage_geom.point["position"][:, 1].max())
    top_ids = [
        int(pid)
        for pid, pos in zip(cage_geom.point["id"], cage_geom.point["position"], strict=True)
        if float(pos[1]) >= top_y - 1e-4
    ]
    rest_pos = cage_geom.point["position"].astype(np.float64)

    # 1. Contact-free hanging curtain: kinetic damping converges rapidly to static equilibrium matching Stark.
    s_res, s_rep = simulate.soft_solve(
        bodies={"curtain": {"fixed": top_ids, "density_kg_m3": 300.0}},
        gravity=[0.0, -9.81, -6.0],
        iterations=120,
        tolerance_n=1e-3,
        backend="stark",
        threads=1,
        volumes=cage_vol,
        curtain=soft_cage,
    )
    assert s_rep["progress"]["converged"] is True
    s_pos = s_res["curtain"].arrays["position"].astype(np.float64)
    s_disp = float(np.linalg.norm(s_pos - rest_pos, axis=1).max())

    u_res, u_rep = simulate.soft_solve(
        bodies={"curtain": {"fixed": top_ids, "density_kg_m3": 300.0}},
        gravity=[0.0, -9.81, -6.0],
        iterations=120,
        tolerance_n=1e-3,
        backend="uipc",
        threads=1,
        volumes=cage_vol,
        curtain=soft_cage,
    )
    assert u_rep["solver"]["name"] == "uipc"
    assert u_rep["progress"]["converged"] is True
    assert u_rep["progress"]["residual_n"] <= 1e-3
    assert u_rep["progress"]["newton_steps"] < 60
    assert u_rep["geometry"]["inverted_cells"]["curtain"] == []
    u_pos = u_res["curtain"].arrays["position"].astype(np.float64)
    u_disp = float(np.linalg.norm(u_pos - rest_pos, axis=1).max())
    assert u_disp > 0.075
    assert abs(u_disp - s_disp) < 3e-3
    assert float(np.linalg.norm(u_pos - s_pos, axis=1).max()) < 3e-3

    # 2. Hanging curtain swinging into a frictional rigid wall: converges rapidly without penetration.
    wall = Geometry.polygons(
        [[-0.25, 1.10, -0.19], [0.25, 1.10, -0.19], [0.25, 1.70, -0.19], [-0.25, 1.70, -0.19]],
        [[0, 1, 2], [0, 2, 3]],
    )
    c_res, c_rep = simulate.soft_solve(
        bodies={
            "curtain": {"fixed": top_ids, "density_kg_m3": 300.0, "thickness_m": 0.001},
            "wall": {"thickness_m": 0.001},
        },
        contacts=[["curtain", "wall"]],
        pair_friction=[0.2],
        gravity=[0.0, -9.81, -6.0],
        backend="uipc",
        iterations=120,
        tolerance_n=1e-3,
        threads=1,
        volumes=cage_vol,
        curtain=soft_cage,
        wall=wall,
    )
    assert c_rep["solver"]["name"] == "uipc"
    assert c_rep["progress"]["converged"] is True
    assert c_rep["progress"]["residual_n"] <= 1e-3
    assert c_rep["progress"]["newton_steps"] < 60
    assert c_rep["geometry"]["crossing_free"] is True
    assert float(c_res["curtain"].arrays["position"][:, 2].min()) > -0.19


@pytest.mark.solver
def test_soft_solve_backend_param_ignores_env_and_enters_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kata.core.asset import Library  # noqa: PLC0415
    from kata.core.character import Character  # noqa: PLC0415

    # Setting removed KATA_PHYSICS_BACKEND env var must have zero effect on soft_solve.
    monkeypatch.setenv("KATA_PHYSICS_BACKEND", "nonexistent_env_backend")
    sheet = Geometry.polygons([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], [[0, 1, 2]])
    soft = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    _, rep = simulate.soft_solve(
        bodies={"film": {"fixed": [0, 1]}},
        iterations=30,
        tolerance_n=1e-5,
        backend="stark",
        film=soft,
    )
    assert rep["solver"]["name"] == "stark"
    assert rep["solver"]["requested_backend"] == "stark"

    with pytest.raises(ValueError, match=r"'backend' of .* must be one of"):
        simulate.soft_solve(
            bodies={"film": {"fixed": [0, 1]}},
            iterations=10,
            tolerance_n=1e-5,
            backend="bogus",
            film=soft,
        )

    # Backend enters the Character step fingerprint so switching backend invalidates cache cleanly.
    lib = Library(tmp_path / "lib")
    soft_asset = lib.add("film", soft, kind="geometry", source="test", author="test", license="MIT")
    base = Character(lib).apply(source.load, "film", value=soft_asset)
    c_auto = base.apply(
        simulate.soft_solve,
        {"film": "state"},
        bodies={"film": {"fixed": [0, 1]}},
        iterations=20,
        tolerance_n=1e-5,
        backend="auto",
        film="film",
    )
    c_stark = base.apply(
        simulate.soft_solve,
        {"film": "state"},
        bodies={"film": {"fixed": [0, 1]}},
        iterations=20,
        tolerance_n=1e-5,
        backend="stark",
        film="film",
    )
    assert c_auto._evaluation.fingerprint("soft_solve") != c_stark._evaluation.fingerprint("soft_solve")  # noqa: SLF001
    stark_rep = c_stark.report("soft_solve")
    assert stark_rep is not None
    assert stark_rep["solver"]["requested_backend"] == "stark"


def _named_pad() -> Geometry:
    base = _pad().replace(
        face={"region/bottom": np.array([True, False, False, False])},
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "region/base_edge": np.array([True, False]),
            "region/side_edge": np.array([False, True]),
        },
        whole={"landmarks": {"apex": {"face": 1, "triangle": 0, "barycentric": [0.0, 0.0, 1.0]}}},
    )
    soft: Geometry = simulate.soften(base, material=SOLID)
    return soft


def test_soft_diagnostics_and_soft_solve_named_selection_validation() -> None:
    pad = _named_pad()
    vol = _pad_volume(pad, subdivided=True)
    moved_pos = pad.point["position"].copy()
    moved_pos[3] += np.array([0.0, 0.0, 0.01], dtype=np.float32)
    state = Data(
        value={"body": "pad"},
        arrays={
            "id": pad.point["id"],
            "position": moved_pos,
            "interior": np.array([CENTRE], dtype=np.float64),
        },
    )

    # soft_diagnostics: bare face region, prefixed face region, nested edge+landmark, and pin groups match explicit IDs.
    diag_ids = simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[0, 1, 2])
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins="bottom") == diag_ids
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins="region/bottom") == diag_ids
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[["base_edge"], [2]]) == diag_ids
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[{"points": "bottom"}]) == diag_ids

    # Uniform target broadcast matches explicit per-point uniform targets.
    uniform_tgt = [[0.0, 0.0, 0.02]]
    diag_u_ids = simulate.soft_diagnostics(
        pad, volume=vol, state=state, pins=[{"points": [0, 1, 2], "targets": uniform_tgt * 3}]
    )
    assert (
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[{"points": "bottom", "targets": uniform_tgt}])
        == diag_u_ids
    )
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins="bottom", targets=uniform_tgt) == diag_u_ids

    # Non-uniform and wrong-length uniform targets with named pins raise ValueError.
    distinct_tgts = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]
    with pytest.raises(ValueError, match="does not say in which order"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins="bottom", targets=distinct_tgts)
    with pytest.raises(ValueError, match="does not say in which order"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[{"points": "bottom", "targets": distinct_tgts}])
    with pytest.raises(ValueError, match=r"expected 1 target or 3 targets"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins="bottom", targets=uniform_tgt * 2)
    with pytest.raises(ValueError, match=r"expected 1 value or 3 values"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[{"points": "bottom", "targets": uniform_tgt * 2}])

    # Object/Unicode/bytes/0D ndarray handling in soft_diagnostics pins.
    obj_pins = np.array(["base_edge", 2], dtype=object)
    assert simulate.soft_diagnostics(pad, volume=vol, state=state, pins=obj_pins) == diag_ids
    with pytest.raises(TypeError):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=np.array([b"bottom"]))
    with pytest.raises(ValueError, match="1D"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=np.array("bottom"))
    with pytest.raises(ValueError, match="1D"):
        simulate.soft_diagnostics(pad, volume=vol, state=state, pins=[np.array("bottom")])

    # soft_solve validation before invoking solver: unknown ID range, typo suggestion, order & length guards.
    with pytest.raises(ValueError, match=r"unknown point ID\(s\): \[999\].*range \[0\.\.3\]"):
        simulate.soft_solve(bodies={"pad": {"fixed": [999]}}, volumes=vol, iterations=10, tolerance_n=1e-5, pad=pad)
    with pytest.raises(ValueError, match=r"did you mean 'bottom'\?"):
        simulate.soft_solve(bodies={"pad": {"fixed": "bottomx"}}, volumes=vol, iterations=10, tolerance_n=1e-5, pad=pad)
    with pytest.raises(ValueError, match="does not say in which order"):
        simulate.soft_solve(
            bodies={"pad": {"pins": [{"points": "bottom", "targets": distinct_tgts, "stiffness_n_m": 100.0}]}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-5,
            pad=pad,
        )
    with pytest.raises(ValueError, match=r"expected 1 value or 3 values"):
        simulate.soft_solve(
            bodies={"pad": {"pins": [{"points": "bottom", "targets": uniform_tgt * 2, "stiffness_n_m": 100.0}]}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-5,
            pad=pad,
        )
    empty_reg_pad = pad.replace(face={"region/empty": np.zeros(4, dtype=bool)})
    with pytest.raises(ValueError, match="has no faces"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": "bottom", "contact_faces": "empty"}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-5,
            pad=empty_reg_pad,
        )
    with pytest.raises(TypeError, match="triangle indices or region names"):
        simulate.soft_solve(
            bodies={"pad": {"fixed": "bottom", "contact_faces": ["bottom", True]}},
            volumes=vol,
            iterations=10,
            tolerance_n=1e-5,
            pad=pad,
        )


@pytest.mark.solver
def test_soft_solve_named_selection_parity_and_non_mutation() -> None:
    pad = _named_pad()
    vol = _pad_volume(pad, subdivided=True)
    bodies_named: dict[str, Any] = {
        "pad": {
            "fixed": "region/bottom",
            "loads_n": {"3": [0.0, 0.0, -0.2]},
            "contact_faces": "region/bottom",
            "contact_regions": ["region/bottom"],
            "thickness_m": 0.002,
        }
    }
    bodies_ids: dict[str, Any] = {
        "pad": {
            "fixed": [0, 1, 2],
            "loads_n": {"3": [0.0, 0.0, -0.2]},
            "contact_faces": [0],
            "contact_regions": ["bottom"],
            "thickness_m": 0.002,
        }
    }
    res_named, rep_named = simulate.soft_solve(
        bodies=bodies_named, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    res_ids, rep_ids = simulate.soft_solve(
        bodies=bodies_ids, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    assert bodies_named["pad"]["fixed"] == "region/bottom"
    assert bodies_named["pad"]["contact_faces"] == "region/bottom"
    assert bodies_named["pad"]["contact_regions"] == ["region/bottom"]
    np.testing.assert_array_equal(res_named["pad"].arrays["position"], res_ids["pad"].arrays["position"])
    assert rep_named["progress"]["converged"] is True
    assert rep_ids["progress"]["converged"] is True

    # Named pins group with omitted targets and uniform targets match explicit IDs bit-for-bit.
    pin_named = {"pad": {"pins": [{"points": "bottom", "stiffness_n_m": 500.0, "tolerance_m": 1e-4}]}}
    pin_ids = {"pad": {"pins": [{"points": [0, 1, 2], "stiffness_n_m": 500.0, "tolerance_m": 1e-4}]}}
    p_res_named, _ = simulate.soft_solve(
        bodies=pin_named, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    p_res_ids, _ = simulate.soft_solve(
        bodies=pin_ids, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    assert pin_named["pad"]["pins"][0]["points"] == "bottom"
    np.testing.assert_array_equal(p_res_named["pad"].arrays["position"], p_res_ids["pad"].arrays["position"])

    # Uniform target broadcast on named pin group and exclude_contact_faces/regions prefix normalization.
    uniform_target = [[0.0, 0.0, 0.01]]
    excl_named: dict[str, Any] = {
        "pad": {
            "pins": [{"points": "bottom", "targets": uniform_target, "stiffness_n_m": 500.0}],
            "exclude_contact_faces": "region/bottom",
            "exclude_contact_regions": ["region/bottom"],
            "thickness_m": 0.002,
        }
    }
    excl_ids: dict[str, Any] = {
        "pad": {
            "pins": [{"points": [0, 1, 2], "targets": uniform_target * 3, "stiffness_n_m": 500.0}],
            "exclude_contact_faces": [0],
            "exclude_contact_regions": ["bottom"],
            "thickness_m": 0.002,
        }
    }
    e_res_named, _ = simulate.soft_solve(
        bodies=excl_named, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    e_res_ids, _ = simulate.soft_solve(
        bodies=excl_ids, volumes=vol, iterations=80, tolerance_n=1e-6, backend="stark", pad=pad
    )
    np.testing.assert_array_equal(e_res_named["pad"].arrays["position"], e_res_ids["pad"].arrays["position"])


@pytest.mark.solver
def test_soft_solve_contact_faces_named_region_uses_triangle_indices_on_quad_mesh() -> None:
    # Two-quad strip with non-0-based face_ids [10, 20]: quad 0 -> triangles [0, 1], quad 1 -> triangles [2, 3].
    sheet = Geometry.polygons(
        [
            [0.0, 0.0, 0.01],
            [0.1, 0.0, 0.01],
            [0.2, 0.0, 0.01],
            [0.0, 0.1, 0.01],
            [0.1, 0.1, 0.01],
            [0.2, 0.1, 0.01],
        ],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[100, 101, 102, 103, 104, 105],
        face_ids=[10, 20],
    ).replace(face={"region/left_quad": np.array([True, False]), "region/right_quad": np.array([False, True])})
    cloth = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    # Rigid floor under the right quad only (x in [0.09, 0.25], z = 0.0).
    floor = Geometry.polygons(
        [[0.09, -0.05, 0.0], [0.25, -0.05, 0.0], [0.25, 0.15, 0.0], [0.09, 0.15, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    base_cloth: dict[str, Any] = {
        "fixed": [100, 103],
        "thickness_m": 0.002,
        "guide_n_m": 1.0,
        "bending_nm": 1e-2,
        "loads_n": {"102": [0.0, 0.0, -0.5], "105": [0.0, 0.0, -0.5]},
    }
    floor_cfg = {"thickness_m": 0.002}

    def run(cloth_override: dict[str, Any]) -> np.ndarray[Any, Any]:
        res, rep = simulate.soft_solve(
            bodies={"cloth": base_cloth | cloth_override, "floor": floor_cfg},
            contacts=[["floor", "cloth"]],
            iterations=100,
            tolerance_n=1e-5,
            backend="stark",
            cloth=cloth,
            floor=floor,
        )
        assert rep["progress"]["converged"] is True
        return np.asarray(res["cloth"].arrays["position"], dtype=np.float32)

    pos_by_faces = run({"contact_faces": "right_quad"})
    pos_by_pref = run({"contact_faces": "region/right_quad"})
    pos_by_regions = run({"contact_regions": ["right_quad"]})
    pos_by_tris = run({"contact_faces": [2, 3]})
    pos_no_right = run({"exclude_contact_faces": "right_quad"})
    pos_no_right_reg = run({"exclude_contact_regions": ["right_quad"]})

    # Right quad stays supported above z=0 when active, and drops below z=0 when excluded.
    assert float(pos_by_faces[[2, 5], 2].min()) > 0.0
    assert float(pos_no_right[[2, 5], 2].min()) < -0.002
    np.testing.assert_array_equal(pos_by_faces, pos_by_regions)
    np.testing.assert_array_equal(pos_by_pref, pos_by_regions)
    np.testing.assert_array_equal(pos_by_faces, pos_by_tris)
    np.testing.assert_array_equal(pos_no_right, pos_no_right_reg)
