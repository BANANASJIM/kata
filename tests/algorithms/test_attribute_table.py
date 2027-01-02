"""Every column of the attribute table goes along with every edit of a mesh, by its own rule.

The meshes hold all columns at once. In one kind of test a column has one value everywhere, so that whatever an edit
blends must give that value again. In the other each row has its own, which tells from which place it comes. A new line
in `attributes.json` is covered without a change here.
"""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Geometry
from kata.algorithms import mesh, texture, topology
from kata.core import standard
from kata.kernels import normals

type Array = NDArray[Any]
_STRUCTURE = {"topology", "derive"}
_APART = np.array([0.0, 0.0, 0.5])


def _columns() -> Iterator[tuple[str, str, dict[str, Any]]]:
    for element in standard.ELEMENTS:
        for key, rule in standard.GEOMETRY[element].items():
            if rule["transfer"] not in _STRUCTURE and key != "position":
                yield element, key.replace("*", "probe"), rule


def _is_uv(name: str) -> bool:
    return name.startswith("uv")


def _is_place(rule: dict[str, Any]) -> bool:
    return rule.get("space") == "position"


def _row(name: str, rule: dict[str, Any]) -> list[float] | float:
    """One value that the column may hold and that no element has by itself."""
    if name == "skin_joint":
        return [1, 0]
    if name == "skin_weight":
        return [0.75, 0.25]
    if rule.get("unit") == "xyz":
        return [0.6, 0.0, 0.8, 1.0]
    if rule.get("unit"):
        return [0.6, 0.0, 0.8]
    value = {"b": True, "i": 3, "u": 1, "f": 0.5}[np.dtype(rule["type"]).kind]
    return [value] * rule["width"] if "width" in rule else value


def _full(g: Geometry) -> Geometry:
    """The geometry with every column of the table, and a second UV set."""
    g, _ = topology.crease(g, edges=[g.point["id"][pair].tolist() for pair in _pairs(g)], sharpness=0.5)
    counts = {element: len(next(iter(getattr(g, element).values()))) for element in standard.ELEMENTS}
    changes: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
    for element, name, rule in _columns():
        if not _is_uv(name):
            changes[element][name] = np.array([_row(name, rule)] * counts[element], dtype=rule["type"])
            if _is_place(rule):
                changes[element][name] = g.point["position"] + _APART
    changes["corner"]["uv1"] = 0.5 * g.corner["uv"]
    return g.replace(**changes, whole={"joints": ("a", "b"), "materials": ("skin", "cloth")})


def _pairs(g: Geometry) -> list[list[int]]:
    faces = np.split(g.corner["point"], np.cumsum(g.face["size"])[:-1])
    return [[int(a), int(b)] for face in faces for a, b in zip(face, np.roll(face, -1), strict=True) if a < b]


def _grid(cells: int = 4, *, first: int = 0) -> Geometry:
    size = cells + 1
    xy = np.array([[x, y] for y in range(size) for x in range(size)], dtype=np.float32)
    faces = np.array(
        [[r * size + c, r * size + c + 1, (r + 1) * size + c + 1, (r + 1) * size + c]
         for r in range(cells) for c in range(cells)]
    )  # fmt: skip
    ids = np.arange(first, first + len(xy), dtype=np.uint64)
    g = Geometry.polygons(np.column_stack([xy, np.zeros(len(xy))]), faces, 4, point_ids=ids)
    return g.replace(corner={"uv": xy[faces.ravel()] / cells})


def _tube(y: float = 0.0, *, sides: int = 8, first: int = 0) -> Geometry:
    turn = 2 * np.pi * np.arange(sides) / sides
    ring = np.column_stack([np.cos(turn), np.zeros(sides), -np.sin(turn)])
    positions = np.concatenate([ring + np.array([0, y + 0.5 * k, 0]) for k in range(3)])
    faces, uv = [], []
    for k in range(2):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append([k * sides + i, k * sides + j, (k + 1) * sides + j, (k + 1) * sides + i])
            uv += [[(i + a) / sides, 0.2 * (y + 0.5 * (k + b))] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    ids = np.arange(first, first + len(positions), dtype=np.uint64)
    return Geometry.polygons(positions, faces, 4, point_ids=ids).replace(corner={"uv": uv})


def _patch() -> Geometry:
    """A pyramid over the middle four cells of the grid."""
    rim = [[1, 1], [2, 1], [3, 1], [3, 2], [3, 3], [2, 3], [1, 3], [1, 2]]
    return Geometry.polygons([*([x, y, 0] for x, y in rim), [2, 2, 0.5]], [[i, (i + 1) % 8, 8] for i in range(8)], 3)


def _wide_patch() -> Geometry:
    return Geometry.polygons([[1.5, 1.5, 0], [2.5, 1.5, 0], [2.5, 2.5, 0], [1.5, 2.5, 0]], range(4), 4)


_MIDDLE = [5, 6, 9, 10]
EDITS: dict[str, Callable[[], tuple[Geometry, Any]]] = {
    "cap_holes": lambda: mesh.cap_holes(_full(_tube())),
    "bridge_loops": lambda: topology.bridge_loops(_full(_tube()), _full(_tube(2.0, first=100)), rows=3),
    "patch_replace.stitch": lambda: topology.patch_replace(_full(_grid()), faces=_MIDDLE, patch=_patch()),
    "patch_replace.bridge": lambda: topology.patch_replace(_full(_grid()), faces=_MIDDLE, patch=_wide_patch()),
    "inset": lambda: topology.inset(_full(_grid()), faces=_MIDDLE, thickness_m=0.2),
    "subdivide_region": lambda: topology.subdivide_region(_full(_grid()), ids=_MIDDLE),
    "ring_insert": lambda: topology.ring_insert(_full(_grid()), edge=[0, 1]),
    "combine": lambda: mesh.combine(a=_full(_grid()), b=_full(_grid(first=100))),
    "combine.stitch": lambda: mesh.combine(a=_full(_tube()), b=_full(_tube(1.1)), stitch="a"),
    "weld": lambda: (mesh.weld(_full(_grid()))[0], None),
    "extract_faces": lambda: mesh.extract_faces(_full(_grid()), faces=_MIDDLE),
    "extract_faces.plane": lambda: mesh.extract_faces(
        _full(_grid()), plane={"origin": [2.25, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}, cut_line="cut"
    ),
}


def _nothing(rule: dict[str, Any]) -> float:
    return float(rule.get("default", rule.get("fill", 0)))


def _check(g: Geometry, element: str, name: str, rule: dict[str, Any], given: Array | None) -> None:
    rows = getattr(g, element)[name]
    if given is None:
        assert np.isfinite(rows).all()
        assert len(np.unique(rows.round(4), axis=0)) > 1
    elif _is_place(rule):
        np.testing.assert_allclose(rows - g.point["position"], np.tile(given, (len(rows), 1)), atol=1e-5)
    elif rule.get("transform") and (rule.get("sided") or rule["transform"] == "tangent"):
        np.testing.assert_allclose(np.linalg.norm(rows[:, :3], axis=1), 1, atol=1e-5)
        assert rows.shape[1] == len(given)
    else:
        has = np.isclose(rows, given, atol=1e-5).reshape(len(rows), -1).all(axis=1)
        if rule.get("merge") == "offset":
            # Where two parts come together, the numbers of the second one move on.
            has |= rows == given + 1
        # An element that comes from nowhere on the old line, region or point has nothing, and never something else.
        may_lack = rule["transfer"] in {"edge_split", "keep_id"} or name.startswith("region/")
        assert has.any()
        assert has.all() or may_lack
        assert (rows[~has] == _nothing(rule)).all()


@pytest.mark.parametrize("edit", EDITS)
def test_every_column_goes_along(edit: str) -> None:
    out, _ = EDITS[edit]()
    for element, name, rule in _columns():
        given = _APART if _is_place(rule) else None if _is_uv(name) else np.array(_row(name, rule))
        try:
            _check(out, element, name, rule, given)
        except (AssertionError, KeyError) as error:
            message = f"{edit}: {element}.{name}"
            raise AssertionError(message) from error
    assert np.ptp(out.corner["uv1"], axis=0).min() > 0


def test_a_part_without_a_column_gets_what_its_rule_says() -> None:
    bare = _grid(first=100)
    out, _ = mesh.combine(a=_full(_grid()), b=Geometry.polygons(bare.point["position"], bare.corner["point"], 4))
    counts = {"point": len(bare.point["id"]), "corner": len(bare.corner["point"]), "face": len(bare.face["id"])}
    for element, name, rule in _columns():
        if element == "edge" or rule["transfer"] == "weights" or name == "material":
            continue
        rows = getattr(out, element)[name][-counts[element] :]
        if _is_place(rule):
            np.testing.assert_array_equal(rows, bare.point["position"])
        elif rule.get("transform") and (rule.get("sided") or rule["transform"] == "tangent"):
            np.testing.assert_allclose(np.linalg.norm(rows[:, :3], axis=1), 1, atol=1e-5)
        else:
            assert (rows == _nothing(rule)).all(), (element, name)


def test_an_edge_that_becomes_a_seam_has_nothing_in_the_other_columns() -> None:
    grid = _full(_grid())
    listed = grid.replace(edge={name: column[:1] for name, column in grid.edge.items()})
    out, _ = texture.uv_unwrap(listed, seams=[[5, 6], [6, 7]])
    assert out.edge["point"].tolist() == [*listed.edge["point"].tolist(), [5, 6], [6, 7]]
    for element, name, rule in _columns():
        if element == "edge" and name != "seam":
            np.testing.assert_array_equal(out.edge[name][0], listed.edge[name][0], err_msg=name)
            assert (out.edge[name][1:] == _nothing(rule)).all(), name


def test_a_column_of_the_patch_alone_stays_when_the_rest_can_have_nothing() -> None:
    patch = _patch()
    patch = _full(patch.replace(corner={"uv": patch.point["position"][patch.corner["point"], :2]}))
    grid = _grid()
    out, report = topology.patch_replace(grid, faces=_MIDDLE, patch=patch)
    old = {"point": len(grid.point["id"]) - 1, "face": len(grid.face["id"]) - len(_MIDDLE)}
    for element, name, rule in _columns():
        if element in old and "default" in rule:
            rows = getattr(out, element)[name]
            assert (rows[: old[element]] == _nothing(rule)).all(), (element, name)
            assert (rows[old[element] :] == np.array(_row(name, rule))).all(), (element, name)
        elif element != "edge" and not _is_uv(name):
            assert f"{element}.{name}" in report["dropped_attributes"]


def test_mirror_and_flip_turn_every_column_back_when_done_twice() -> None:
    g = _full(_grid())
    for turn in (mesh.mirror, mesh.flip_faces):
        once = turn(g)[0]
        assert isinstance(once, Geometry)
        assert once.point.keys() == g.point.keys()
        twice = turn(once)[0]
        for element, name, rule in _columns():
            before, after = getattr(g, element)[name], getattr(twice, element)[name]
            np.testing.assert_allclose(after.astype(float), before.astype(float), atol=1e-6, err_msg=name)
            if turn is mesh.flip_faces and rule.get("sided"):
                np.testing.assert_array_equal(getattr(once, element)[name], -before, err_msg=name)
            if turn is mesh.flip_faces and rule.get("transform") == "tangent":
                np.testing.assert_array_equal(getattr(once, element)[name][:, 3], -before[:, 3])
            if "space" in rule or rule.get("transform") == "normal":
                mirrored = getattr(mesh.mirror(g)[0], element)[name]
                assert (mirrored[:, 0] <= 0).all(), name


@pytest.mark.parametrize("edit", EDITS)
def test_a_new_entry_is_all_that_a_new_column_needs(edit: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for element in standard.ELEMENTS:
        numbers = {"type": "int32", "transfer": "edge_split" if element == "edge" else "majority", "default": -1}
        monkeypatch.setitem(standard.GEOMETRY[element], "probe_number", numbers)
    for element in ("point", "corner"):
        lengths = {"type": "float32", "width": 2, "transfer": "linear"}
        monkeypatch.setitem(standard.GEOMETRY[element], "probe_length", lengths)
    place = {"type": "float32", "width": 3, "transfer": "linear", "space": "position"}
    monkeypatch.setitem(standard.GEOMETRY["point"], "probe_place", place)
    test_every_column_goes_along(edit)


def _slopes(name: str) -> Array:
    """How the values of a column change with X, Y and Z, different for each column."""
    return 0.02 + 0.02 * np.random.default_rng(sum(map(ord, name))).random(3)


def _spread(g: Geometry, *, first: int = 0) -> Geometry:
    """The geometry with a different value in each row: numbers count the rows, and lengths lie on a slope in space."""
    g = _full(g)
    at = {"point": g.point["position"], "corner": g.point["position"][g.corner["point"]]}
    changes: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
    for element, name, rule in _columns():
        column = getattr(g, element)[name]
        if name == "skin_weight":
            share = 0.5 + at["point"] @ _slopes(name)
            changes["point"][name] = np.column_stack([share, 1 - share])
        elif column.dtype.kind == "f" and element in at and not ({"unit", "space"} & rule.keys() or _is_uv(name)):
            slope = 0.3 + at[element] @ _slopes(name)
            changes[element][name] = np.broadcast_to(slope.reshape(-1, *[1] * (column.ndim - 1)), column.shape)
        elif column.dtype.kind in "iu":
            changes[element][name] = (first + np.arange(len(column))).reshape(-1, *[1] * (column.ndim - 1))
    changes["point"]["skin_joint"] = np.tile([0, 1], (len(g.point["id"]), 1))
    return g.replace(**changes, whole={"materials": [f"m{k}" for k in range(first + len(g.face["id"]))]})


def _middles(g: Geometry) -> dict[str, Array]:
    """Where the rows of each element are."""
    at = g.point["position"].astype(float)
    corners = np.split(at[g.corner["point"]], np.cumsum(g.face["size"])[:-1])
    middles = {"point": at, "corner": at[g.corner["point"]], "face": np.array([c.mean(axis=0) for c in corners])}
    return middles | {"edge": at[g.edge["point"]].mean(axis=1)}


# How far new points and edges may be from the old ones that they take their numbers from, how far new faces, and how
# far lengths from the slope. All faces of a cap take one number, as do those of a bridge, whose points are smoothed.
SPREADS: dict[str, tuple[Callable[[], tuple[list[Geometry], Geometry]], float, float, float]] = {
    "cap_holes": (lambda: _done(mesh.cap_holes, _spread(_tube())), 1.0, 1.6, 1e-5),
    "bridge_loops": (
        lambda: _done(topology.bridge_loops, _spread(_tube()), _spread(_tube(2.0, first=100), first=1000), rows=3),
        1.0,
        2.1,
        1.5e-2,
    ),
    "patch_replace.stitch": (
        lambda: _done(topology.patch_replace, _spread(_grid()), faces=_MIDDLE, patch=_flat(_patch())),
        1.0,
        0.5,
        1e-5,
    ),
    "patch_replace.bridge": (
        lambda: _done(topology.patch_replace, _spread(_grid()), faces=_MIDDLE, patch=_wide_patch()),
        1.0,
        1.3,
        1e-5,
    ),
    "inset": (lambda: _done(topology.inset, _spread(_grid()), faces=_MIDDLE, thickness_m=0.2), 1.0, 0.5, 1e-5),
    "subdivide_region": (lambda: _done(topology.subdivide_region, _spread(_grid()), ids=_MIDDLE), 1.0, 0.5, 1e-5),
    "ring_insert": (lambda: _done(topology.ring_insert, _spread(_grid()), edge=[0, 1]), 0.5, 0.5, 1e-5),
    "extract_faces": (lambda: _done(mesh.extract_faces, _spread(_grid()), faces=_MIDDLE), 0.0, 0.0, 1e-5),
    "extract_faces.plane": (
        lambda: _done(
            mesh.extract_faces,
            _spread(_grid()),
            plane={"origin": [2.25, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        ),
        0.75,
        0.5,
        1e-5,
    ),
}


def _done(
    edit: Callable[..., tuple[Geometry, Any]], *given: Geometry, **params: object
) -> tuple[list[Geometry], Geometry]:
    return list(given), edit(*given, **params)[0]


def _flat(g: Geometry) -> Geometry:
    return g.replace(point={"position": g.point["position"] * [1, 1, 0]})


@pytest.mark.parametrize("edit", SPREADS)
def test_every_row_comes_from_its_own_place(edit: str) -> None:
    run, reach, reach_face, off = SPREADS[edit]
    given, out = run()
    now = _middles(out)
    for element, name, rule in _columns():
        rows = getattr(out, element)[name]
        label = f"{edit}: {element}.{name}"
        if rows.dtype.kind in "iu" and name != "skin_joint":
            numbers = np.concatenate([getattr(g, element)[name] for g in given]).tolist()
            places = np.concatenate([_middles(g)[element] for g in given])
            has = rows != _nothing(rule) if "default" in rule else np.ones(len(rows), dtype=bool)
            assert has.all() or element == "edge", label
            came = places[[numbers.index(value) for value in rows[has].tolist()]]
            assert (
                np.linalg.norm(came - now[element][has], axis=1).max()
                <= (reach_face if element == "face" else reach) + 1e-5
            ), label
        elif name == "skin_weight":
            share = (rows * (out.point["skin_joint"] == 0)).sum(axis=1)
            np.testing.assert_allclose(share, 0.5 + now["point"] @ _slopes(name), atol=off, err_msg=label)
        elif name == "corner_sharpness":
            old = {i: v for g in given for i, v in zip(g.point["id"].tolist(), g.point[name].tolist(), strict=True)}
            assert rows.tolist() == [old.get(i, 0.0) for i in out.point["id"].tolist()], label
        elif rows.dtype.kind == "f" and element != "edge" and not ({"unit", "space"} & rule.keys() or _is_uv(name)):
            expected = 0.3 + now[element] @ _slopes(name)
            np.testing.assert_allclose(rows.reshape(len(rows), -1)[:, 0], expected, atol=off, err_msg=label)


def test_a_cap_takes_each_corner_from_the_face_across_its_edge() -> None:
    tube = _tube()
    face_of = np.repeat(np.arange(16), 4)
    tube = tube.replace(corner={"color": face_of.astype(np.float32)}, face={"material": np.arange(16) // 8})
    out, _ = mesh.cap_holes(tube)
    corners, colors = (out.corner[name][64:].reshape(-1, 3) for name in ("point", "color"))
    for ends, color in zip(corners, colors, strict=True):
        across = [f for f in range(16) if set(ends[:2]) <= set(tube.corner["point"][face_of == f])]
        assert [*color[:2]] == across * 2
        # The middle of a cap has the mean of its rim, which runs along the first eight faces or the last.
        assert color[2] == pytest.approx(3.5 + 8 * (across[0] // 8))
    np.testing.assert_array_equal(out.face["material"][16:], colors[:, 0] // 8)


def _hole() -> Geometry:
    ring: Geometry = mesh.extract_faces(_full(_grid()), faces=[k for k in range(16) if k not in _MIDDLE])[0]
    return ring


@pytest.mark.parametrize(
    ("edit", "old"),
    [
        (lambda: mesh.cap_holes(_hole()), 48),
        (EDITS["bridge_loops"], 128),
        (EDITS["patch_replace.stitch"], 48),
    ],
    ids=["cap_holes", "bridge_loops", "patch_replace"],
)
def test_tangents_of_new_faces_follow_their_uvs(edit: Callable[[], tuple[Geometry, Any]], old: int) -> None:
    out, _ = edit()
    along, across = normals.uv_corner_basis(
        out.point["position"].astype(float),
        out.corner["point"].astype(np.intp),
        out.face["size"].astype(np.int64),
        out.corner["uv"].astype(float),
    )
    tangent = out.corner["tangent"].astype(float)
    side = np.cross(out.corner["normal"], tangent[:, :3]) * tangent[:, 3:]
    assert np.einsum("ij,ij->i", tangent[:, :3], along)[old:].min() > 0
    assert np.einsum("ij,ij->i", side, across)[old:].min() > 0


def _turned_uv1(g: Geometry, by: int) -> Geometry:
    """A second UV set whose cut is `by` sides further round the tube."""
    side = (np.arange(16) - by) % 8
    u = (side[:, None] + [0, 1, 1, 0]).ravel() / 8
    return g.replace(corner={"uv1": np.column_stack([u, g.corner["uv"][:, 1]])})


def test_uv1_cuts_that_do_not_meet_leave_the_bridge_and_a_warning() -> None:
    a, b = _turned_uv1(_tube(), 0), _turned_uv1(_tube(2.0, first=100), 2)
    out, report = topology.bridge_loops(a, b, rows=1)
    assert len(report["warnings"]) == 1
    assert "corner['uv1']" in report["warnings"][0]
    assert "rows=2" in report["warnings"][0]
    points = np.concatenate([a.corner["point"], b.corner["point"] + 24])
    old = np.concatenate([a.corner["uv1"], b.corner["uv1"]])
    for point, uv in zip(out.corner["point"][128:], out.corner["uv1"][128:], strict=True):
        np.testing.assert_allclose(uv, old[points == point].mean(axis=0), atol=1e-6)
    out, report = topology.bridge_loops(a, b, rows=2)
    assert report["warnings"] == []
    # With a row to spare each side of a cut keeps its own value.
    new = zip(out.corner["point"][128:], out.corner["uv1"][128:], strict=True)
    rim = [(old[points == point], uv) for point, uv in new if point in points]
    assert all(np.abs(held - uv).sum(axis=1).min() < 1e-6 for held, uv in rim)
    assert any(np.abs(held.mean(axis=0) - uv).max() > 0.1 for held, uv in rim)


def test_a_column_that_only_an_id_can_give_does_not_pass_for_one_of_corners() -> None:
    stray = {"corner_sharpness": np.ones(64), "id": np.arange(64), "ao": np.full(64, 0.5)}
    out, report = topology.inset(_grid().replace(corner=stray), faces=_MIDDLE, thickness_m=0.2)
    assert {"corner.corner_sharpness", "corner.id"} <= set(report["dropped_attributes"])
    np.testing.assert_allclose(out.corner["ao"], 0.5)


def test_numbers_of_lines_tell_none_from_zero() -> None:
    g = _grid().replace(edge={"point": [[7, 12], [11, 12]], "curve_group": [0, 5]})
    # Two lines end at the inner corner of an L. The edge from there to where it was comes from both and is on neither.
    out, report = topology.inset(g, faces=[5, 6, 9], thickness_m=0.2)
    new = np.isin(out.point["id"], report["new_vertices"])
    spokes = new[out.edge["point"]].sum(axis=1) == 1
    at_corner = (out.point["id"][out.edge["point"]] == 12).any(axis=1)
    assert out.edge["curve_group"][spokes & at_corner].tolist() == [-1]
    assert {0, 5} <= set(out.edge["curve_group"].tolist())
    named, _ = mesh.tag_region(g, "rim", line=[0, 1, 2])
    assert sorted(named.edge["curve_group"].tolist()) == [-1, -1, 0, 5]


def test_an_edge_that_two_parts_share_takes_the_number_of_either() -> None:
    a = _grid().replace(edge={"point": [[4, 9], [9, 14]], "curve_group": [-1, 2]})
    b = _grid(first=100)
    b = b.replace(point={"position": b.point["position"] + [4, 0, 0]})
    b = b.replace(edge={"point": [[0, 5], [5, 10]], "curve_group": [5, 5]})
    out, report = mesh.combine(a=a, b=b, weld_tolerance_m=1e-4)
    assert out.edge["curve_group"].tolist() == [5, 2]
    assert report["differing"]["edge/curve_group"] == 1


def test_numbers_of_two_parts_stay_apart() -> None:
    out, _ = mesh.combine(a=_full(_grid()), b=_full(_grid(first=100)))
    for element, name, rule in _columns():
        if rule.get("merge") == "offset":
            first, second = np.split(getattr(out, element)[name], 2)
            assert (first == 3).all(), (element, name)
            assert (second == 4).all(), (element, name)


def test_combine_tells_of_every_column_that_it_had_to_make_up() -> None:
    _, report = mesh.combine(a=_full(_grid()), b=_grid(first=100).replace(corner={"uv": None}))
    for element, name, rule in _columns():
        if "fill" in rule:
            assert any(f"no {element}[{name!r}]" in warning for warning in report["warnings"]), (element, name)
