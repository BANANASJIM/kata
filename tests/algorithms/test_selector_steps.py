"""Live named selectors are resolved against the geometry each step sees."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import body, deform, garment, mesh, sculpt, shape, source, surface
from kata.core.algorithm import registered
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def _grid() -> kata.Geometry:
    points = [[x, y, 0.0] for y in range(4) for x in range(4)]
    points[5] = [1.3, 1.0, 0.2]
    points[10] = [1.8, 2.0, 0.1]
    faces = [[i, i + 1, i + 5, i + 4] for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)]
    return kata.Geometry.polygons(points, faces, 4)


def test_dynamic_exclusions_survive_open_and_follow_retagging(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    grid = _grid()
    asset = lib.add("grid", grid, kind="geometry", **toy.ABOUT)
    plane = kata.Geometry.polygons([[-1, -1, 0], [4, -1, 0], [4, 4, 0], [-1, 4, 0]], [0, 1, 2, 3], 4)
    target = lib.add("target", plane, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(source.load, "grid", value=asset)
    c = c.apply(mesh.tag_region, "grid", id="tag", name="rim", line=[4, 5, 6, 7])
    inside = {"exclude": ["rim"]}
    c = c.apply(shape.fair, "fair", geometry="grid", ids=inside, mode="uniform", preserve_volume=0.0)
    settings = {"vertices": inside, "fair": 0.2, "hinge": 0.1, "max_move_m": 0.05}
    c = c.apply(surface.subd_fair, "smooth", cage="grid", settings=settings)
    c = c.apply(deform.surface_relax, "relax", geometry="grid", target=target, ids=inside, iterations=1)
    kata.save(c, tmp_path / "saved", cache="none")
    recipe = json.loads((tmp_path / "saved" / "recipe.json").read_text(encoding="utf-8"))
    assert recipe["entries"][-1]["parameters"]["ids"] == inside
    opened = kata.open(tmp_path / "saved", lib)
    moved = opened.revise("tag", line=[8, 9, 10, 11])
    for seen, fixed, free in ((c, 5, 10), (opened, 5, 10), (moved, 10, 5)):
        for slot in ("fair", "smooth", "relax"):
            out = seen[slot]
            assert isinstance(out, kata.Geometry)
            np.testing.assert_array_equal(out.point["position"][fixed], grid.point["position"][fixed])
            assert not np.array_equal(out.point["position"][free], grid.point["position"][free]), slot


def test_fair_accepts_face_regions_in_set_expressions() -> None:
    grid = _grid().replace(face={"region/corner": [True] + [False] * 8})
    selected, _ = shape.fair(grid, ids={"exclude": ["corner"]}, mode="uniform", preserve_volume=0.0)
    np.testing.assert_array_equal(selected.point["position"][5], grid.point["position"][5])
    assert not np.array_equal(selected.point["position"][10], grid.point["position"][10])


def test_sculpt_pins_and_selection_weights_accept_expressions() -> None:
    grid = _grid()
    selected = sculpt.soft_select(grid, pin={"exclude": [5, 10]})
    assert set(selected["ids"]) == {5, 10}
    grabbed, report = sculpt.sculpt(grid, selection={"union": [5, 10]}, brush={"grab": [0, 0, 0.05]})
    assert report["moved"] == 2
    np.testing.assert_allclose(grabbed.point["position"][[5, 10], 2], [0.25, 0.15])
    line = [[0, 1, 0], [3, 1, 0]]
    out, _ = sculpt.stroke(grid, curve=line, radius_m=1.5, depth_m=0.05, pin={"ids": {"union": [5]}})
    np.testing.assert_array_equal(out.point["position"][5], grid.point["position"][5])
    assert not np.array_equal(out.point["position"], grid.point["position"])


def test_subd_fair_schema_matches_required_and_optional_fields() -> None:
    schemas = registered("subd_fair").spec["schemas"]
    fields = schemas["SubdFairSettings"]
    required = {"vertices", "fair", "hinge", "max_move_m"}
    assert fields.keys() == required | {"keep", "mirror"}
    assert {key for key, info in fields.items() if info["required"]} == required
    assert "Selector" in fields["vertices"]["type"]
    assert schemas["Selector"].keys() == {"union", "intersect", "exclude"}
    grid = _grid()
    options = {"vertices": [5, 10], "fair": 0.2, "hinge": 0, "max_move_m": 0.01}
    for field in required:
        with pytest.raises(ValueError, match=field):
            surface.subd_fair(grid, settings={k: v for k, v in options.items() if k != field})
    with pytest.raises(ValueError, match="keep_morphs"):
        surface.subd_fair(grid, settings={**options, "keep_morphs": True})
    for key in required - {"vertices"}:
        with pytest.raises(TypeError, match=key):
            surface.subd_fair(grid, settings={**options, key: False})
    with pytest.raises(ValueError, match="movable vertices"):
        surface.subd_fair(grid, settings={**options, "vertices": {"intersect": [5, 10]}})


@pytest.mark.parametrize("bad", [np.timedelta64(1, "ns"), True, np.bool_(1), np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["fair", "hinge", "max_move_m"])
def test_fair_requires_finite_real_settings(field: str, bad: object) -> None:
    options = {"vertices": [5, 10], "fair": 0.2, "hinge": 0.1, "max_move_m": 0.01, field: bad}
    with pytest.raises((TypeError, ValueError), match=field):
        surface.subd_fair(_grid(), settings=options)


@pytest.mark.parametrize("bad", [{"r": None}, {}, "r", b"r", None, True])
def test_fair_keep_requires_a_sequence_of_chains(bad: object) -> None:
    grid = _grid().replace(edge={"point": [[4, 5]], "region/r": [True]})
    with pytest.raises((TypeError, ValueError), match="keep"):
        surface.subd_fair(
            grid, settings={"vertices": [5, 10], "fair": 0.2, "hinge": 0.1, "max_move_m": 0.01, "keep": bad}
        )


def test_recipe_does_not_turn_time_deltas_into_numeric_limits(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    grid = lib.add("grid", _grid(), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(source.load, "grid", value=grid)
    options = {"vertices": [5], "fair": 0.2, "hinge": 0.1, "max_move_m": np.timedelta64(1, "ns")}
    with pytest.raises(kata.Refused, match=r"settings\.max_move_m.*timedelta"):
        c.apply(surface.subd_fair, "grid", settings=options)


@pytest.mark.parametrize(
    "line", [{4: False, 5: -1, 6: "x", 7: 0}, {4, 5, 6, 7}, bytes([4, 5, 6, 7]), bytearray([4, 5])]
)
def test_fair_rejects_non_sequence_chains_inside_keep(line: object) -> None:
    settings = {"vertices": [5, 10], "fair": 0.2, "hinge": 0.1, "max_move_m": 0.04}
    with pytest.raises((TypeError, ValueError), match=r"keep\[0\]"):
        surface.subd_fair(_grid(), settings={**settings, "keep": [line]})


def test_domain_selectors_follow_live_retagging_across_mesh_surface_garment_body(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    sheet = kata.Geometry.polygons(
        [[x * 0.1, y * 0.1, 0.0] for y in range(4) for x in range(4)],
        [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)],
        4,
        point_ids=list(range(10, 26)),
        face_ids=list(range(100, 109)),
    )
    cover = kata.Geometry.polygons(
        [[-0.05, -0.05, 0.02], [0.35, -0.05, 0.02], [0.35, 0.35, 0.02], [-0.05, 0.35, 0.02]],
        [[0, 1, 2, 3]],
        4,
    )
    fabric = lib.add(
        "fabric",
        kata.Data(
            {
                "stretch_n_m": [100, 120],
                "shear_n_m": 40,
                "bend_nm": 0.001,
                "density_kg_m2": 0.2,
                "thickness_m": 0.001,
            }
        ),
        kind="fabric",
        **toy.ABOUT,
    )
    sheet_asset = lib.add("sheet", sheet, kind="geometry", **toy.ABOUT)
    cover_asset = lib.add("cover", cover, kind="geometry", **toy.ABOUT)

    c = kata.Character(lib).apply(source.load, "base", value=sheet_asset)
    c = c.apply(source.load, "cover", value=cover_asset)
    c = c.apply(mesh.tag_region, "base", id="tag_faces", name="keep_band", faces=[100, 101, 102])
    c = c.apply(mesh.tag_region, "base", id="tag_line", name="pin_line", line=[10, 11, 12, 13])
    c = c.apply(
        mesh.cull_faces, "culled", geometry="base", cover="cover", mode="rays", protect={"union": ["keep_band"]}
    )
    c = c.apply(
        surface.clearance,
        "cleared",
        geometry="base",
        surface="cover",
        clearance_m=0.05,
        ids={"union": ["pin_line"]},
    )
    c = c.apply(
        garment.garment_prepare_soft,
        {"geometry": "cloth", "body": "cloth_cfg"},
        geometry="base",
        fabric=fabric,
        fixed={"union": ["pin_line"]},
    )
    c = c.apply(
        body.muscle_profile,
        "muscled",
        geometry="base",
        profile={"long_axis": [0, 1, 0], "width_axis": [1, 0, 0], "fixed": {"union": ["pin_line"]}, "width_scale": 1.3},
    )

    kata.save(c, tmp_path / "domain_live", cache="none")
    opened = kata.open(tmp_path / "domain_live", lib)
    retagged = opened.revise("tag_faces", faces=[106, 107, 108]).revise("tag_line", line=[22, 23, 24, 25])

    culled_before, culled_after = opened["culled"], retagged["culled"]
    assert isinstance(culled_before, kata.Geometry)
    assert isinstance(culled_after, kata.Geometry)
    assert sorted(culled_before.face["id"].tolist()) == [100, 101, 102]
    assert sorted(culled_after.face["id"].tolist()) == [106, 107, 108]
    cfg_before, cfg_after = opened["cloth_cfg"], retagged["cloth_cfg"]
    assert isinstance(cfg_before, kata.Data)
    assert isinstance(cfg_after, kata.Data)
    assert cfg_before.value["fixed"] == (10, 11, 12, 13)
    assert cfg_after.value["fixed"] == (22, 23, 24, 25)
    for slot in ("cleared", "muscled"):
        before_val, after_val = opened[slot], retagged[slot]
        assert isinstance(before_val, kata.Geometry)
        assert isinstance(after_val, kata.Geometry)
        assert not np.array_equal(before_val.point["position"], after_val.point["position"]), slot
