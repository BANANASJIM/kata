"""Every column of the attribute table goes along with every edit of a mesh, by its own rule.

The meshes hold all columns at once, each with one value everywhere, so that whatever an edit blends must give that
value again. A new line in `attributes.json` is covered without a change here.
"""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Geometry
from kata.algorithms import mesh, topology
from kata.core import standard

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
    changes["point"]["rest"] = g.point["position"] + _APART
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
    "weld": lambda: (mesh.weld(_full(_grid()))[0], None),
    "extract_faces": lambda: mesh.extract_faces(_full(_grid()), faces=_MIDDLE),
}


def _nothing(rule: dict[str, Any]) -> float:
    return float(rule.get("default", rule.get("fill", 0)))


def _check(g: Geometry, element: str, name: str, rule: dict[str, Any], given: Array | None) -> None:
    rows = getattr(g, element)[name]
    if given is None:
        assert np.isfinite(rows).all()
        assert len(np.unique(rows.round(4), axis=0)) > 1
    elif name == "rest":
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
        given = _APART if name == "rest" else None if _is_uv(name) else np.array(_row(name, rule))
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
        if name == "rest":
            np.testing.assert_array_equal(rows, bare.point["position"])
        elif rule.get("transform") and (rule.get("sided") or rule["transform"] == "tangent"):
            np.testing.assert_allclose(np.linalg.norm(rows[:, :3], axis=1), 1, atol=1e-5)
        else:
            assert (rows == _nothing(rule)).all(), (element, name)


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
    test_every_column_goes_along(edit)
