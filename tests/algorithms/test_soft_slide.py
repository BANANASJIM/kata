"""Coupled tangential freedom, signed gaps and pair-local inherited contact."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import connect, deform, simulate, source, surface
from kata.core.value import digest
from kata.io.native import DiskCache

FILM = {"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 30.0}
PULL = {"guide_n_m": 10.0, "loads_n": {str(i): [0.2, 0, 0] for i in range(3)}}
SOLVE: dict[str, Any] = {"threads": 1, "iterations": 180, "tolerance_n": 1e-6}


def _cylinder() -> kata.Geometry:
    angles = np.linspace(-1, 1, 41)
    result: kata.Geometry = surface.subd_cage(
        [[[0.1 * np.sin(a), y, 0.1 * np.cos(a)] for a in angles] for y in [-0.03, 0.03]]
    )
    return result


def _sheet(gap: float) -> kata.Geometry:
    points = [[0.002, y, 0.09995 + gap] for y in [-0.01, 0.01]] + [[0.008, 0, 0.09965 + gap]]
    result: kata.Geometry = simulate.soften(kata.Geometry.polygons(points, [0, 2, 1]), material=FILM)
    return result


def _connection(kind: str = "slide") -> dict[str, Any]:
    return {"id": "link", "support": "wall", "point_ids": [0, 1, 2], "kind": kind}


@pytest.mark.solver
@pytest.mark.parametrize("gap", [-0.001, 0.0, 0.001])
def test_walk_around_cylinder_keeps_signed_gap(gap: float) -> None:
    wall = _cylinder()
    film = _sheet(gap)
    for kind in ("slide", "stick"):
        capture = connect.bind(film, wall=wall, connections=[_connection(kind)])
        bundle, info = simulate.soft_bindings(film=capture)
        out, report = simulate.soft_solve(
            film=film, wall=wall, bodies={"film": PULL, "wall": {}}, bindings=bundle, backend="stark", **SOLVE
        )
        assert report["progress"]["converged"]
        xyz = out["film"].arrays["position"]
        travel = xyz[:, 0] - film.point["position"][:, 0]
        if kind == "slide":
            assert not info["warnings"]
            assert np.min(travel) > 0.018
            # Independent signed distance to the current cylindrical facet, four strips past the seed.
            mid = (np.floor(np.arctan2(xyz[:, 0], xyz[:, 2]) / 0.05) + 0.5) * 0.05
            height = xyz[:, 0] * np.sin(mid) + xyz[:, 2] * np.cos(mid) - 0.1 * np.cos(0.025)
            np.testing.assert_allclose(height, gap, atol=5e-6)
        else:
            assert np.max(np.abs(travel)) < 1e-4


@pytest.mark.solver
def test_slide_transfers_normal_reaction_to_soft_support() -> None:
    wall = simulate.soften(kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [0, 1, 2]), material=FILM)
    film = _sheet(0.0)
    captured = connect.bind(film, wall=wall, connections=[_connection()])
    bundle, _ = simulate.soft_bindings(film=captured)
    out, report = simulate.soft_solve(
        film=film,
        wall=wall,
        bindings=bundle,
        bodies={
            "wall": {"guide_n_m": 10.0},
            "film": {"guide_n_m": 10.0, "loads_n": {i: [0, 0, -0.1] for i in range(3)}},
        },
        continuation_steps=2,
        **SOLVE,
    )
    assert report["progress"]["converged"]
    reaction = out["wall"].arrays["position"][:, 2]
    assert np.all(reaction < 0.0)
    assert reaction.sum() < -0.01
    total = reaction.sum() + (out["film"].arrays["position"] - film.point["position"])[:, 2].sum()
    assert total * 10 == pytest.approx(-0.3, abs=1e-5)


@pytest.mark.solver
def test_slide_stays_on_authored_sheet_across_fold() -> None:
    wall = surface.subd_cage(
        [[[x, y, z] for x, z in [(-0.05, 0.0), (0.05, 0.0), (0.05, 0.002), (-0.05, 0.002)]] for y in [-0.05, 0.05]]
    )
    film = _sheet(0.0).replace(point={"position": [[0, -0.01, 0.0005], [0, 0.01, 0.0005], [0.006, 0, 0.0005]]})
    film = simulate.soften(film, material=FILM, reset=True)
    bundle, _ = simulate.soft_bindings(film=connect.bind(film, wall=wall, connections=[_connection()]))
    # Move the bound sheet down. The opposite side of the fold is now closer.
    shifted = wall.replace(point={"position": wall.point["position"] - [0, 0, 0.0015]})
    out, report = simulate.soft_solve(
        film=film, wall=shifted, bindings=bundle, bodies={"film": PULL, "wall": {}}, **SOLVE
    )
    assert report["progress"]["converged"]
    np.testing.assert_allclose(out["film"].arrays["position"][:, 2], -0.001, atol=1e-6)


@pytest.mark.solver
def test_slide_recipe_disk_replay(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "assets")
    c = kata.Character(lib)
    for name, part in (("film", _sheet(0.001)), ("wall", _cylinder())):
        asset = lib.add(name, part, kind="geometry", source="test", author="test", license="MIT")
        c = c.apply(source.load, name, value=asset)
    c = (
        c.apply(connect.bind, "capture", driven="film", wall="wall", connections=[_connection()])
        .apply(simulate.soft_bindings, "bundle", film="capture")
        .apply(deform.cage_bind, "embedded", geometry="film", cage="film", method="surface")
        .apply(
            simulate.soft_solve,
            {"wall": "fixed", "film": "solved"},
            film="film",
            wall="wall",
            bindings="bundle",
            bodies={"film": PULL, "wall": {}},
            **SOLVE,
        )
        .apply(deform.cage_deform, "fine", geometry="film", binding="embedded", cage="solved")
    )
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(c.store.cache)
    reopened = kata.Character(lib, c.recipe, cache=disk)
    assert reopened.plan(reopened.recipe) == []
    for slot in ("bundle", "embedded", "solved", "fine"):
        assert digest(reopened[slot]) == digest(c[slot])
    assert not reopened.store.computed


def test_slide_rejects_missing_reference_or_invalid_support() -> None:
    wall = _cylinder()
    film = _sheet(0.0)
    raw = kata.Data({"connections": [{**_connection(), "points": [[0, {}]]}]})
    with pytest.raises(TypeError, match="surface reference"):
        simulate.soft_bindings(film=raw)
    capture = connect.bind(film, wall=wall, connections=[_connection()])
    with pytest.raises(ValueError, match="distinct support"):
        simulate.soft_bindings(wall=capture)
    bundle, _ = simulate.soft_bindings(film=capture)
    entry = bundle.value["attachments"][0]
    args = dict(film=film, wall=wall, bodies={"film": PULL, "wall": {}}, **SOLVE)
    changes: dict[str, Any]
    for changes in ({"gaps_m": []}, {"targets": [t[::-1] for t in entry["targets"]]}, {"points": [0, 0, 1]}):
        with pytest.raises((ValueError, RuntimeError), match="slide"):
            simulate.soft_solve(attachments=[{**entry, **changes}], **args)
    with pytest.raises((ValueError, RuntimeError), match="surface_slide"):
        simulate.soft_solve(bindings=bundle, backend="uipc", **args)


@pytest.mark.parametrize("bad", [True, False, None, "ignore", 1])
def test_contact_mode_is_strictly_typed(bad: object) -> None:
    with pytest.raises(ValueError, match="cross_contact_mode"):
        simulate.soft_solve(bodies={}, cross_contact_mode=bad, **SOLVE)


def _contact_parts() -> tuple[kata.Geometry, kata.Geometry]:
    sheet = kata.Geometry.polygons(
        [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0, 0.01, 0], [0.04, -0.01, 0], [0.06, -0.01, 0], [0.05, 0.01, 0]],
        [[0, 1, 2], [3, 4, 5]],
        face_ids=[100, 101],
    )
    wall = kata.Geometry.polygons(
        [
            [-0.02, 0, -0.01],
            [0.02, 0, -0.01],
            [0, 0, 0.02],
            [0.03, -0.02, -0.005],
            [0.07, -0.02, -0.005],
            [0.05, 0.03, -0.005],
        ],
        [[0, 1, 2], [3, 4, 5]],
        face_ids=[30, 31],
    )
    return simulate.soften(sheet, material=FILM), wall


@pytest.mark.solver
def test_rest_exemption_is_triangle_local_and_new_crossings_are_rejected() -> None:
    film, wall = _contact_parts()
    bodies = {
        "film": {"thickness_m": 0.001, "guide_n_m": 10.0, "loads_n": {i: [0, 0, -0.12] for i in range(3, 6)}},
        "wall": {"thickness_m": 0.001},
    }
    args = dict(bodies=bodies, wall=wall, backend="stark", **SOLVE)
    pairs = [["film", "wall"]]
    with pytest.raises(ValueError, match="crosses at the start"):
        simulate.soft_solve(film=film, contacts=pairs, **args)
    out, report = simulate.soft_solve(film=film, contacts=pairs, cross_contact_mode="ignore_rest_overlap", **args)
    with pytest.raises((ValueError, RuntimeError), match="contact_pair_exclusions"):
        simulate.soft_solve(
            film=film, contacts=pairs, cross_contact_mode="ignore_rest_overlap", **{**args, "backend": "uipc"}
        )
    audit = report["geometry"]
    assert report["progress"]["converged"]
    assert audit["crossing_free"]
    assert audit["inherited_rest_overlaps"] == [{"parts": pairs[0], "rest": [[100, 30]], "crossing": [[100, 30]]}]
    assert audit["distances"][0]["active_pairs"] == 1
    assert np.all(out["film"].arrays["position"][3:, 2] > -0.005)
    moved = film.point["position"].copy()
    moved[5, 2] = -0.012
    crossed = film.replace(point={"position": moved})
    with pytest.raises(ValueError, match=r"101, 31"):
        simulate.soft_solve(film=crossed, contacts=pairs, cross_contact_mode="ignore_rest_overlap", **args)
    _, report = simulate.soft_solve(
        film=crossed,
        audit_contacts=pairs,
        cross_contact_mode="ignore_rest_overlap",
        wall=wall,
        bodies={"film": {"fixed": [0, 1, 3, 4, 5]}, "wall": {}},
        **SOLVE,
    )
    assert not report["geometry"]["crossing_free"]
    assert report["geometry"]["issues"] == [{"parts": pairs[0], "crossing": [[101, 31]]}]


def test_weighted_slide_retains_triangles_at_corners_and_the_signed_offset() -> None:
    wall = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    film = wall.replace(point={"position": wall.point["position"] - [0, 0, 0.002]})
    spec = {**_connection(), "weight": [1, 0, 0.5]}
    bundle, report = simulate.soft_bindings(film=connect.bind(film, wall=wall, connections=[spec]), stiffness_n_m=200.0)
    assert report["count"] == 2
    groups = bundle.value["attachments"]
    assert [a["stiffness_n_m"] for a in groups] == [200.0, 100.0]
    for entry in groups:
        assert entry["kind"] == "slide"
        assert entry["targets"] == ((0, 1, 2),)
        assert entry["gaps_m"][0] == pytest.approx(-0.002)


@pytest.mark.solver
def test_rest_touch_does_not_hide_a_new_crossing_during_motion() -> None:
    wall = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [0, 1, 2])
    points = [[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0]]
    film = simulate.soften(kata.Geometry.polygons(points, [0, 1, 2]), material=FILM)
    settings = {
        "film": {"guide_n_m": 10.0, "loads_n": {0: [0, 0, 0.1], 1: [0, 0, -0.1]}, "thickness_m": 0.001},
        "wall": {"thickness_m": 0.001},
    }
    _, report = simulate.soft_solve(
        film=film,
        wall=wall,
        bodies=settings,
        contacts=[["film", "wall"]],
        cross_contact_mode="ignore_rest_overlap",
        **SOLVE,
    )
    audit = report["geometry"]
    assert not audit["crossing_free"]
    assert audit["issues"] == [{"parts": ["film", "wall"], "crossing": [[0, 0]]}]
    assert audit["inherited_rest_overlaps"][0]["crossing"] == []


def _sphere(cols: int, rows: int, radius: float, *, support: bool, latitude: float = 0.0) -> kata.Geometry:
    span, height = (0.85, 0.45) if support else (0.13, 0.11)
    meridians = np.linspace(-span, span, cols)
    parallels = np.linspace(-height, height, rows) + latitude
    mesh: kata.Geometry = surface.subd_cage(
        [
            [[radius * np.sin(u) * np.cos(v), radius * np.sin(v), radius * np.cos(u) * np.cos(v)] for u in meridians]
            for v in parallels
        ]
    )
    return mesh


@pytest.mark.solver
@pytest.mark.parametrize(("cols", "rows"), [(2, 3), (7, 5)])
@pytest.mark.parametrize("gap", [0.002, 0.0, -0.001])
def test_centered_spherical_slide_crosses_shared_edges(cols: int, rows: int, gap: float) -> None:
    _check_spherical_slide(_sphere(17, 13, 0.1, support=True), _sphere(cols, rows, 0.1 + gap, support=False), gap, 0.09)


@pytest.mark.solver
def test_flush_slide_starting_exactly_at_a_support_vertex() -> None:
    _check_spherical_slide(_sphere(69, 37, 0.1, support=True), _sphere(7, 5, 0.1, support=False), 0.0, 0.09)


@pytest.mark.solver
def test_spherical_slide_near_two_competing_edges() -> None:
    _check_spherical_slide(
        _sphere(69, 37, 0.1, support=True), _sphere(7, 5, 0.102, support=False, latitude=0.003), 0.002, 0.15
    )


def _check_spherical_slide(wall: kata.Geometry, patch: kata.Geometry, gap: float, force: float) -> None:
    film = simulate.soften(patch, material=FILM)
    ids = film.point["id"].tolist()
    capture = connect.bind(film, wall=wall, connections=[{**_connection(), "point_ids": ids}])
    bindings, _ = simulate.soft_bindings(film=capture)
    loads = {i: [force, 0, 0] for i in ids}
    out, report = simulate.soft_solve(
        film=film,
        wall=wall,
        bindings=bindings,
        bodies={"film": {"guide_n_m": 10.0, "loads_n": loads}, "wall": {}},
        **SOLVE,
    )
    assert report["progress"]["converged"]
    assert report["progress"]["residual_n"] <= SOLVE["tolerance_n"]
    after = out["film"].arrays["position"]
    assert np.min(after[:, 0] - film.point["position"][:, 0]) > 0.008
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 0.1 + gap, atol=1e-4, rtol=0)


@pytest.mark.solver
def test_rigid_contact_reference_ignores_unused_rest_but_pinned_soft_keeps_it() -> None:
    film, wall = _contact_parts()
    shift = np.array([0.0, 0.0, 0.1])
    raised = film.replace(point={"position": film.point["position"] + shift})
    stale = wall.replace(point={"position": wall.point["position"] + shift, "rest": wall.point["position"]})
    bodies: dict[str, Any] = {"film": {"thickness_m": 0.001, "fixed": [0, 1, 3, 4]}, "wall": {"thickness_m": 0.001}}
    opts = dict(
        film=raised, bodies=bodies, contacts=[["film", "wall"]], cross_contact_mode="ignore_rest_overlap", **SOLVE
    )
    with pytest.raises(ValueError, match="crosses at the start"):
        simulate.soft_solve(wall=stale, **opts)
    bodies["wall"]["fixed"] = wall.point["id"].tolist()
    _, report = simulate.soft_solve(wall=simulate.soften(stale, material=FILM), **opts)
    assert report["progress"]["converged"]
    assert report["geometry"]["inherited_rest_overlaps"][0]["rest"] == [[100, 30]]


def test_incomplete_slide_connections_name_the_invalid_field() -> None:
    for key in ("id", "support", "points"):
        entry = {**_connection(), "points": [[0, None]]}
        del entry[key]
        with pytest.raises((ValueError, TypeError), match=key):
            simulate.soft_bindings(film=kata.Data({"connections": [entry]}))
    with pytest.raises(TypeError, match=r"slide point 0.*sample"):
        simulate.soft_bindings(film=kata.Data({"connections": [{**_connection(), "points": [[0, None]]}]}))
    for bad in (kata.Data(), kata.Data({"connections": None})):
        with pytest.raises(TypeError, match="connections"):
            simulate.soft_bindings(film=bad)


@pytest.mark.parametrize(
    ("field", "vector"),
    [
        ("offset", [False, False, True]),
        ("normal", [False, False, True]),
        ("offset", [0.0, False, 1.0]),
        ("normal", [0.0, 0.0, True]),
        ("bary", [True, 0.0, 0.0]),
        ("bary", [0.5, 0.5, False]),
        ("bary", ["1", "0", "0"]),
    ],
)
def test_slide_vectors_reject_coercion(field: str, vector: list[object]) -> None:
    capture = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[_connection()])
    raw = capture.to_plain()
    raw["connections"][0]["points"][0][1]["landed"][field] = vector
    with pytest.raises(TypeError, match=f"slide point 0 {field}"):
        simulate.soft_bindings(film=kata.Data(raw))


@pytest.mark.parametrize("field", ["stiffness_n_m", "tolerance_m"])
@pytest.mark.parametrize("bad", ["0.1", True, np.bool_(1), 0.1 + 0j])
def test_binding_parameters_require_real_scalars(field: str, bad: object) -> None:
    capture = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[_connection()])
    with pytest.raises(TypeError, match=field):
        simulate.soft_bindings(film=capture, **{field: bad})
    with pytest.raises(TypeError, match=field):
        simulate.soft_bindings(film=capture, groups={"film": {"link": {field: bad}}})


def test_slide_samples_require_integer_point_ids() -> None:
    capture = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[_connection()])
    for pid in (True, "0", 0.0):
        raw = capture.to_plain()
        raw["connections"][0]["points"][0][0] = pid
        with pytest.raises(TypeError, match="slide point IDs"):
            simulate.soft_bindings(film=kata.Data(raw))


@pytest.mark.parametrize("bad", [False, True, 0.0, "0", None, -1, 1 << 64])
def test_weight_ids_require_uint64_before_lookup(bad: object) -> None:
    raw = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[_connection()]).to_plain()
    raw["connections"][0]["weight"] = [[bad, 0.1], [1, 1.0], [2, 1.0]]
    with pytest.raises((TypeError, ValueError), match="slide weight IDs"):
        simulate.soft_bindings(film=kata.Data(raw))


@pytest.mark.parametrize("first", [0.0, 1.0])
def test_slide_weights_reject_duplicate_ids_in_either_order(first: float) -> None:
    raw = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[_connection()]).to_plain()
    raw["connections"][0]["weight"] = [[0, first], [0, 1 - first], [1, 1.0], [2, 1.0]]
    with pytest.raises(ValueError, match="duplicate point IDs"):
        simulate.soft_bindings(film=kata.Data(raw))


def test_unordered_slide_weights_preserve_sparse_high_ids() -> None:
    ids = [2**64 - 1, 2**63 + 1, 0]
    film = _sheet(0.001).replace(point={"id": ids})
    raw = connect.bind(film, wall=_cylinder(), connections=[{**_connection(), "point_ids": ids}]).to_plain()
    raw["connections"][0]["weight"] = [[ids[1], 0.5], [0, 0.0], [ids[0], 1.0]]
    bundle, report = simulate.soft_bindings(film=kata.Data(raw), stiffness_n_m=100.0)
    assert report["count"] == 2
    assert {g["points"][0]: g["stiffness_n_m"] for g in bundle.value["attachments"]} == {ids[0]: 100.0, ids[1]: 50.0}


@pytest.mark.parametrize("weight", [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], 1.0, 0.0])
def test_slide_samples_reject_duplicate_driven_ids_before_dropping_zero_weights(weight: object) -> None:
    raw = connect.bind(_sheet(0.001), wall=_cylinder(), connections=[{**_connection(), "weight": weight}]).to_plain()
    rows = raw["connections"][0]["points"]
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="duplicate point ID"):
        simulate.soft_bindings(film=kata.Data(raw))
