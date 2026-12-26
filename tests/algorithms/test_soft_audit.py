"""Stable polygon witnesses and point identities at the soft solver boundary."""

import numpy as np
import pytest

from kata import Data, Geometry
from kata.algorithms import mesh, simulate
from kata.kernels import native

HORIZONTAL = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
VERTICAL = [[0, -2, -1], [0, 2, -1], [0, 2, 1], [0, -2, 1]]
A, B = 2**64 - 12, 2**63 + 42
IDS = [B + i for i in range(4)]
FILM = {"kind": "membrane", "tension_n_m": 50.0, "area_n_m": 100.0}


@pytest.mark.solver
@pytest.mark.parametrize("same", [False, True])
def test_polygon_crossings_and_preflight(*, same: bool) -> None:
    if same:
        sheet = Geometry.polygons(HORIZONTAL + VERTICAL, list(range(8)), 4, face_ids=[A, B])
        parts = {"sheet": simulate.soften(sheet, material=FILM)}
        bodies = {"sheet": {"fixed": [0, 1, 2, 4, 5, 6], "thickness_m": 0.001}}
        pair = ["sheet", "sheet"]
    else:
        sheet = Geometry.polygons(HORIZONTAL, list(range(4)), 4, face_ids=[A])
        # Welding drops the first triangle. Both remaining triangles belong to one polygon.
        wall = Geometry.polygons([*VERTICAL, VERTICAL[0]], [0, 1, 4, 0, 1, 2, 3], [3, 4], face_ids=[B + 1, B])
        parts = {"sheet": simulate.soften(sheet, material=FILM), "wall": wall}
        bodies = {"sheet": {"fixed": [0, 1, 2], "thickness_m": 0.001}, "wall": {"thickness_m": 0.001}}
        pair = ["sheet", "wall"]
    _, report = simulate.soft_solve(bodies=bodies, audit_contacts=[pair], iterations=10, tolerance_n=1e-6, **parts)
    audit = report["geometry"]
    (issue,) = audit["issues"]
    (crossing,) = issue["crossing"]
    assert issue["parts"] == pair
    assert crossing == (sorted([A, B]) if same else [A, B])
    assert audit["distances"][0]["witness"] == crossing
    for name, face in zip(pair, crossing, strict=True):
        assert mesh.locate(parts[name], [face])[0]["faces"] == [face]
    with pytest.raises(ValueError, match="crosses at the start in 1 face pairs") as exc:
        simulate.soft_solve(bodies=bodies, contacts=[pair], iterations=10, tolerance_n=1e-6, **parts)
    assert str(crossing) in str(exc.value)


@pytest.mark.solver
def test_filtered_distance_witness_uses_ngon_id() -> None:
    sheet = Geometry.polygons(HORIZONTAL, list(range(4)), 4, face_ids=[A])
    wall = Geometry.polygons(
        [[x, y, 0.1] for x, y, _ in HORIZONTAL] + [[-2, 0, 0.1], [2, 0, 0.1]],
        [1, 5, 2, 0, 1, 2, 3, 4],
        [3, 5],
        face_ids=[B + 1, B],
    )
    _, report = simulate.soft_solve(
        sheet=simulate.soften(sheet, material=FILM),
        wall=wall,
        bodies={"sheet": {"fixed": [0, 1, 2]}, "wall": {"exclude_contact_faces": [0]}},
        audit_contacts=[["sheet", "wall"]],
        iterations=10,
        tolerance_n=1e-6,
    )
    (distance,) = report["geometry"]["distances"]
    assert distance["minimum_m"] == pytest.approx(0.1)
    assert distance["witness"] == [A, B]
    for part, face in zip([sheet, wall], distance["witness"], strict=True):
        assert mesh.locate(part, [face])[0]["faces"] == [face]


def _sheet() -> Geometry:
    sheet = simulate.soften(Geometry.polygons(HORIZONTAL, [0, 1, 2, 3], 4, point_ids=IDS), material=FILM)
    assert isinstance(sheet, Geometry)
    return sheet


def _pin(goal: Geometry, targets: str | list[int]) -> Data:
    pins = [
        {
            "points": IDS[:3],
            "targets": {"geometry": "goal", "points": targets},
            "stiffness_n_m": 1e6,
            "tolerance_m": 1e-6,
        }
    ]
    out, _ = simulate.soft_solve(
        sheet=_sheet(),
        goal=goal,
        bodies={"sheet": {"pins": pins, "bending_nm": 0.001}},
        iterations=80,
        tolerance_n=1e-6,
        backend="stark",
    )
    result = out["sheet"]
    assert isinstance(result, Data)
    return result


def _goal(z: float, row: int) -> Geometry:
    vertices = np.array([*HORIZONTAL[:3], HORIZONTAL[0]], dtype=float)
    vertices[:, 2] = 0.003
    vertices[3 - row, 2] = z
    return Geometry.polygons(vertices, [[row, 1, 2], [3 - row, 2, 1]], point_ids=[*IDS[:3], IDS[0]]).replace(
        face={"region/base": [True, False]}
    )


@pytest.fixture
def reject_before_newton(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid inputs reached the native solver")

    monkeypatch.setattr(native, "soft_solve", unexpected)


@pytest.mark.usefixtures("reject_before_newton")
@pytest.mark.parametrize("row", [0, 3])
@pytest.mark.parametrize("targets", ["base", IDS[:3]])
def test_live_pins_refuse_conflicting_copies(row: int, targets: str | list[int]) -> None:
    with pytest.raises(ValueError, match=rf"sheet.*pins.*goal.*conflicting.*{IDS[0]}"):
        _pin(_goal(0.009, row), targets)


@pytest.mark.solver
@pytest.mark.parametrize("targets", ["base", IDS[:3]])
def test_live_pins_accept_coincident_copies(targets: str | list[int]) -> None:
    result = _pin(_goal(0.003, 3), targets)
    np.testing.assert_allclose(result.arrays["position"][:3, 2], 0.003, atol=1e-6)


@pytest.mark.usefixtures("reject_before_newton")
def test_live_pins_refuse_repeated_target_ids_and_malformed_goals() -> None:
    goal = _goal(0.003, 0)
    with pytest.raises(ValueError, match=r"sheet.*pins.*goal.*duplicate"):
        _pin(goal, [IDS[0]] * 3)
    for bad in [Geometry(), goal.replace(point={"position": np.zeros((2, 3))})]:
        with pytest.raises(ValueError, match=r"sheet.*pins.*goal.*position"):
            _pin(bad, IDS[:3])


@pytest.mark.usefixtures("reject_before_newton")
def test_start_refuses_rounded_high_ids_before_comparison() -> None:
    sheet = _sheet()
    meta = {"body": "sheet", "rest_digest": None}
    arrays = {
        "id": sheet.point["id"][::-1].astype(np.float64),
        "position": sheet.point["position"][[1, 0, 2, 3]],
        "interior": np.empty((0, 3)),
    }
    raw = Data(meta, arrays)
    bundle = Data({"bodies": {"sheet": meta}}, {f"sheet/{k}": v for k, v in arrays.items()})
    with pytest.raises(ValueError, match=r"sheet.*uint64"):
        simulate.soft_state(sheet=raw)
    for start in (raw, bundle):
        with pytest.raises(ValueError, match=r"sheet.*uint64"):
            simulate.soft_solve(sheet=sheet, bodies={"sheet": {}}, start=start, iterations=1, tolerance_n=1e-6)


@pytest.mark.usefixtures("reject_before_newton")
def test_missing_start_metadata_and_arrays_are_contextual() -> None:
    params = {"sheet": _sheet(), "bodies": {"sheet": {}}, "iterations": 1, "tolerance_n": 1e-6}
    meta = {"body": "sheet", "rest_digest": None}
    for bad in [
        Data({"body": "sheet"}),
        Data(meta),
        Data({**meta, "rest_digest": 1}),
        Data(meta, {"position": np.zeros((2, 3)), "interior": np.empty((0, 3))}),
        Data(meta, {"position": np.zeros((4, 3))}),
        Data({"bodies": {"sheet": None}}),
        Data({"bodies": {"sheet": meta}}),
    ]:
        with pytest.raises((ValueError, TypeError), match="sheet"):
            simulate.soft_solve(start=bad, **params)
    with pytest.raises(TypeError, match="bodies"):
        simulate.soft_solve(start=Data({"bodies": None}), **params)
    with pytest.raises(TypeError, match="bodies"):
        simulate.soft_solve(bodies=None, sheet=_sheet(), iterations=1, tolerance_n=1e-6)
    with pytest.raises(ValueError, match="sheet"):
        simulate.soft_state(sheet=Geometry())
