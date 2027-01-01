"""Pure-array coordinate-plane reflection, winding reversal, and side-token swapping."""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.kernels.mesh import carry
from kata.kernels.mesh.topology import TRIANGLE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

AXES = {"x": 0, "y": 1, "z": 2}
UV_MODES = frozenset({"flip", "offset_u", "keep"})
_NDIM_2D = 2
_TANGENT4_DIM = 4
_SIDE_SWAP = {
    "L": "R",
    "R": "L",
    "l": "r",
    "r": "l",
    "left": "right",
    "right": "left",
    "Left": "Right",
    "Right": "Left",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}
# Fields of a selection that hold a number and not a point.
_COUNTS = frozenset({"rows"})
_REGION_PREFIX = "region/"
_MORPH_PREFIX = "morph/"
_SIDE_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:left|right|Left|Right|LEFT|RIGHT)(?![A-Za-z])"
    r"|(?<=[ ._/-])[LlRr](?=[ ._/-]|$)"
    r"|^[LlRr](?=[ ._/-])"
    r"|(?<![A-Za-z])(?:Left|Right|left|right)(?=[A-Z])"
    r"|(?<=[a-z0-9])(?:Left|Right)(?![a-z])"
)


# Ways to write a side that `_SIDE_TOKEN` does not take, such as handL, hand:L, lf_arm, or CJK left/right markers.
_LIKE_A_SIDE = re.compile(
    r"\u5de6|\u53f3|(?<![A-Za-z])(?:[Ll]eft|[Rr]ight|LEFT|RIGHT)|(?<=[a-z0-9])[LR](?![A-Za-z])"
    r"|(?<![A-Za-z])(?:[Ll][TtFf]?|[Rr][TtFf]?|[Ll][Ff][Tt]|[Rr][Gg][Tt])(?![A-Za-z])"
)


def unread_sides(names: Iterable[str]) -> list[str]:
    """Names that look like they say a side and that `swap_side_name` leaves as they are."""
    return [name for name in names if swap_side_name(name) == name and _LIKE_A_SIDE.search(name)]


def _column(axis: str) -> int:
    if axis not in AXES:
        message = f"axis must be one of {sorted(AXES)}, got {axis!r}"
        raise ValueError(message)
    return AXES[axis]


def reverse_face_corner_order(sizes: NDArray[Any]) -> NDArray[np.intp]:
    """Per-polygon corner permutation keeping corner 0 fixed and reversing the remaining corners."""
    counts = sizes.astype(np.intp)
    ends = np.cumsum(counts, dtype=np.intp)
    starts = ends - counts
    face_of_corner = np.repeat(np.arange(len(counts), dtype=np.intp), counts)
    idx = np.arange(int(ends[-1]), dtype=np.intp)
    local = idx - starts[face_of_corner]
    return np.asarray(np.where(local == 0, idx, starts[face_of_corner] + ends[face_of_corner] - idx), dtype=np.intp)


def swap_side_name(name: str) -> str:
    """Swap left/right tokens in a joint or landmark name."""
    return _SIDE_TOKEN.sub(lambda match: _SIDE_SWAP[match.group(0)], name)


def swap_sides(value: Any) -> Any:
    """The same value with the sides swapped in every name in it, in the keys of mappings as well.

    Refuses point IDs, which name points of one side only.
    """
    if isinstance(value, str):
        return swap_side_name(value)
    if isinstance(value, Mapping):
        return {swap_side_name(key): item if key in _COUNTS else swap_sides(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [swap_sides(item) for item in value]
    if isinstance(value, int) and not isinstance(value, bool):
        message = f"mirror: point ID {value} is on one side; name a line or a landmark with .L or .R, or do each side"
        raise ValueError(message)  # noqa: TRY004
    return value


def turns_of_both_sides(turns: Mapping[str, Any]) -> dict[str, Any]:
    """Turns about model axes with those of the other side too, mirrored at x = 0. A joint with turns keeps them.

    Each is an axis, as a name or a vector, with degrees, or angles about x, y and z.
    """
    need_sides(turns)

    def image(turn: Any) -> Any:
        if not isinstance(turn, Mapping):
            return turn
        axis = turn.get("axis")
        flips = ("y", "z", "degrees") if isinstance(axis, str) and axis != "x" else ("y", "z")
        out = {key: -value if key in flips else value for key, value in turn.items()}
        return (
            out
            if axis is None or isinstance(axis, str)
            else out | {"axis": [-v if i else v for i, v in enumerate(axis)]}
        )

    return {swap_side_name(name): image(turn) for name, turn in turns.items()} | dict(turns)


def need_sides(names: Iterable[str]) -> None:
    """Refuse names of which none says a side, for then there is nothing to mirror."""
    if all(swap_side_name(name) == name for name in names):
        message = f"mirror: no name says a side, such as ear.L, so there is nothing to mirror: {', '.join(names)}"
        raise ValueError(message)


class Sides(NamedTuple):
    """What was made of items that are written for one side: the items of both, and where each comes from.

    `mirrored` are the names of plain mirror images, `own` what the others that follow a mirror image give themselves,
    and `left_out` the names that None stands for.
    """

    items: dict[str, dict[str, Any]]
    mirrored: list[str]
    own: dict[str, list[str]]
    left_out: list[str]

    def report(self) -> dict[str, Any]:
        """Where the items come from, as a step tells it."""
        return {"mirrored": self.mirrored, "own": self.own, "left_out": self.left_out}

    def told(self, error: ValueError) -> ValueError:
        """The error with a word on the items in it that nobody wrote."""
        text = str(error)
        made = [name for name in self.mirrored if name in text]
        notes = [f"{name!r} is the mirror image of {swap_side_name(name)!r}" for name in made]
        return ValueError(f"{text} ({'; '.join(notes)})") if notes else error


def _is_left(name: str) -> bool:
    found = _SIDE_TOKEN.search(name)
    return found is not None and found.group(0).lower().startswith("l")


def _over(image: Mapping[str, Any], own: Mapping[str, Any], *, inside: bool) -> dict[str, Any]:
    """A mirror image with what the item gives itself, where None is the usual value.

    With `inside`, a mapping changes only its own keys.
    """
    out = dict(image)
    for key, value in own.items():
        given = out.get(key)
        out[key] = {**given, **value} if inside and isinstance(given, Mapping) and isinstance(value, Mapping) else value
    return {key: value for key, value in out.items() if value is not None}


def _nothing_to_follow(name: str, names: Iterable[str], what: str) -> ValueError:
    made = [swap_side_name(other) for other in names if name not in {other, swap_side_name(other)}]
    near = difflib.get_close_matches(name, made, n=1)
    meant = f"; did you mean {near[0]!r}?" if near else ""
    return ValueError(f"{name!r} {what}, and there is no {swap_side_name(name)!r} that it could follow{meant}")


def both_sides(
    items: Mapping[str, Mapping[str, Any] | None],
    key: str,
    flip: Callable[[Mapping[str, Any], str], dict[str, Any]],
) -> Sides:
    """Named items with those of the other side. `flip` makes the mirror image of an item, given the item and its name.

    The right one follows the left one: it is the mirror image but for the keys it gives itself. If only the right one
    has `key`, which says where an item is, the left one follows. None leaves a side out.
    """
    if unread := unread_sides(items):
        message = f"mirror: cannot tell the side of {unread[0]!r}; write it like ear.L or ear_L"
        raise ValueError(message)
    made = Sides({}, [], {}, [])
    middle = {name: item for name, item in items.items() if swap_side_name(name) == name}
    made.items.update(one_by_one(middle, key).items)
    for name, item in items.items():
        if name in middle:
            continue
        other = swap_side_name(name)
        pair = items.get(other)
        has_place, pair_has = (each is not None and each.get(key) is not None for each in (item, pair))
        if item is None:
            if other not in items:
                raise _nothing_to_follow(name, items, "is None, which leaves out a mirror image")
            made.left_out.append(name)
        elif has_place and (_is_left(name) or not pair_has):
            made.items[name] = _over({}, item, inside=False)
            if other not in items:
                made.items[other] = flip(made.items[name], name)
                made.mirrored.append(other)
        elif pair is not None and pair_has:
            made.items[name] = _over(flip(_over({}, pair, inside=False), other), item, inside=not has_place)
            made.own[name] = sorted(item)
        else:
            raise _nothing_to_follow(name, items, f"gives no `{key}`")
    return made


def one_by_one(items: Mapping[str, Mapping[str, Any] | None], key: str) -> Sides:
    """Named items as they are, each of which has to give `key`."""
    for name, item in items.items():
        if item is None or item.get(key) is None:
            other = swap_side_name(name)
            message = f"{name!r} is None, which leaves out a mirror image, and it has none"
            message = message if item is None else f"{name!r} gives no `{key}`"
            if other in items and other != name:
                message += f"; with mirror=True it would follow {other!r}"
            raise ValueError(message)
    return Sides({name: _over({}, item or {}, inside=False) for name, item in items.items()}, [], {}, [])


def _reflect_tangent(array: NDArray[Any], col: int, *, uv_mode: str) -> NDArray[Any]:
    reflected = array.copy()
    if uv_mode == "flip":
        # u' = 1 - u negates du while dv is preserved, so T' = dP'/du' = -M T and handedness w' = +w.
        for axis_idx in range(TRIANGLE):
            if axis_idx != col:
                reflected[:, axis_idx] = -reflected[:, axis_idx]
    else:
        reflected[:, col] = -reflected[:, col]
        if reflected.ndim == _NDIM_2D and reflected.shape[1] == _TANGENT4_DIM:
            reflected[:, 3] = -reflected[:, 3]
    return reflected


def _turned_outlines(array: NDArray[Any]) -> NDArray[Any]:
    """Outlines of ends from their other side: pairs of a share of the width and one of the length, 0 past the last."""
    pairs = array.reshape(len(array), -1, 2)
    count = np.count_nonzero(pairs[..., 1] > 0, axis=1)[:, None]
    column = np.arange(pairs.shape[1])
    turned = np.take_along_axis(pairs, np.where(column < count, count - 1 - column, column)[..., None], axis=1)
    turned[..., 0] = np.where(column < count, 1 - turned[..., 0], turned[..., 0])
    return np.asarray(turned.reshape(array.shape))


def _mirrored(name: str, array: NDArray[Any], rule: Mapping[str, Any], col: int, *, uv_mode: str) -> NDArray[Any]:
    """A column of points or corners as a reflection turns it."""
    if rule.get("transform") == "tangent":
        return _reflect_tangent(array, col, uv_mode=uv_mode)
    if name == "curve_cut":
        return _turned_outlines(array)
    out = array.copy()
    if rule.get("transform") == "normal" or "space" in rule:
        out[:, col] *= -1
    elif name == "curve_twist":
        out *= -1
    elif name == "flow" and uv_mode == "flip":
        out[:, 0] *= -1
    elif carry.is_uv(name) and uv_mode != "keep":
        out[:, 0] = 1.0 - out[:, 0] if uv_mode == "flip" else out[:, 0] + 1.0
    else:
        return array
    return out


def _swap_key(key: str, prefix: str) -> str:
    suffix = key.removeprefix(prefix)
    if suffix in {"L", "R", "l", "r"}:
        return f"{prefix}{_SIDE_SWAP[suffix]}"
    return f"{prefix}{swap_side_name(suffix)}"


def _swap_columns(table: Mapping[str, Any], prefix: str = _REGION_PREFIX, *, swap_sides: bool) -> dict[str, Any]:
    """The changes that give each `<prefix><name>` column the name of the other side."""
    if not swap_sides:
        return {}
    updates: dict[str, Any] = {}
    removed: set[str] = set()
    for key, array in table.items():
        if not key.startswith(prefix):
            continue
        swapped = _swap_key(key, prefix)
        if swapped == key:
            continue
        updates[swapped] = array
        removed.add(key)
    for key in removed:
        updates.setdefault(key, None)
    return updates


def _mirror_landmarks(
    face_table: Mapping[str, Any],
    whole_table: Mapping[str, Any],
    *,
    swap_sides: bool,
) -> dict[str, dict[str, Any]]:
    marks: Mapping[str, Mapping[str, Any]] = whole_table["landmarks"]
    size_by_id = {int(fid): int(size) for fid, size in zip(face_table["id"], face_table["size"], strict=True)}
    remapped: dict[str, dict[str, Any]] = {}
    for name, anchor in marks.items():
        face_id = int(anchor["face"])
        if face_id not in size_by_id:
            message = f"landmark {name!r} references unknown face ID {face_id}"
            raise ValueError(message)
        face_size = size_by_id[face_id]
        tri = int(anchor["triangle"])
        max_tri = face_size - TRIANGLE
        if not 0 <= tri <= max_tri:
            message = f"landmark {name!r} triangle index {tri} out of range for face {face_id} of size {face_size}"
            raise ValueError(message)
        w0, w1, w2 = anchor["barycentric"]
        key = swap_side_name(str(name)) if swap_sides else str(name)
        remapped[key] = {
            **anchor,
            "face": face_id,
            "triangle": max_tri - tri,
            "barycentric": [float(w0), float(w2), float(w1)],
        }
    return remapped


def mirror_joints(joint: Mapping[str, Any], *, axis: str = "x") -> dict[str, Any]:
    """The joint columns reflected across a coordinate plane. Every frame stays right-handed."""
    col = _column(axis)
    sides = np.ones(TRIANGLE)
    sides[col] = -1.0
    # A turn is a pseudovector: its part along the plane's normal stays and the rest turns the other way.
    turn = np.append(-sides, 1.0)
    whole = np.append(sides, 1.0)
    signs = {"translation": sides, "rotation": turn, "inverse_bind": np.outer(whole, whole)}
    return {name: values * signs[name].astype(values.dtype) for name, values in joint.items() if name in signs}


def _mirror_whole(
    face_table: Mapping[str, Any],
    whole_table: Mapping[str, Any],
    *,
    swap_sides: bool,
) -> dict[str, Any]:
    whole: dict[str, Any] = {}
    if swap_sides and "joints" in whole_table:
        whole["joints"] = [swap_side_name(str(name)) for name in whole_table["joints"]]
    if whole_table.get("landmarks"):
        whole["landmarks"] = _mirror_landmarks(face_table, whole_table, swap_sides=swap_sides)
    return whole


def flip_tables(tables: MeshTables, turned: NDArray[np.bool_]) -> dict[str, Mapping[str, Any]]:
    """Replacement point, corner and whole tables for a mesh whose `turned` faces look the other way."""
    sizes = tables.face["size"]
    corners = np.repeat(turned, sizes)
    order = np.where(corners, reverse_face_corner_order(sizes), np.arange(len(corners)))
    corner = {name: array[order].copy() for name, array in tables.corner.items()}
    for name, column in corner.items():
        rule = tables.rule("corner", name)
        if rule.get("sided"):
            column[corners] *= -1
        elif rule.get("transform") == "tangent" and column.shape[1] == _TANGENT4_DIM:
            column[corners, 3] *= -1
    # A point between a turned and an unturned face has no side of its own.
    held = np.zeros(len(tables.point["id"]), dtype=bool)
    held[tables.corner["point"][~corners]] = True
    held[np.setdiff1d(np.arange(len(held)), tables.corner["point"])] = True
    point = {name: column.copy() for name, column in tables.point.items() if tables.rule("point", name).get("sided")}
    for signed in point.values():
        signed[~held] *= -1
    changes: dict[str, Mapping[str, Any]] = {"corner": corner, "point": point}
    if marks := tables.whole.get("landmarks"):
        over = set(np.asarray(tables.face["id"])[turned].tolist())
        remapped = _mirror_landmarks(tables.face, tables.whole, swap_sides=False)
        changes["whole"] = {
            "landmarks": {name: remapped[name] if int(mark["face"]) in over else mark for name, mark in marks.items()}
        }
    return changes


def mirror_tables(
    tables: MeshTables,
    *,
    axis: str = "x",
    uv_mode: str = "flip",
    swap_sides: bool = True,
) -> dict[str, Mapping[str, Any]]:
    """Compute replacement point, corner, face, edge, and whole tables for a mirrored polygon mesh."""
    col = _column(axis)
    if uv_mode not in UV_MODES:
        message = f"uv_mode must be one of {sorted(UV_MODES)}, got {uv_mode!r}"
        raise ValueError(message)
    changes: dict[str, Mapping[str, Any]] = {}
    point = {
        name: _mirrored(name, column, tables.rule("point", name), col, uv_mode=uv_mode)
        for name, column in tables.point.items()
    }
    changes["point"] = point | _swap_columns(point, _MORPH_PREFIX, swap_sides=swap_sides)
    if len(tables.face.get("size", ())):
        order = reverse_face_corner_order(tables.face["size"])
        changes["corner"] = {
            name: _mirrored(name, column[order], tables.rule("corner", name), col, uv_mode=uv_mode)
            for name, column in tables.corner.items()
        }
    face = _swap_columns(tables.face, swap_sides=swap_sides)
    if face:
        changes["face"] = face
    edge = _swap_columns(tables.edge, swap_sides=swap_sides)
    if edge:
        changes["edge"] = edge
    whole = _mirror_whole(tables.face, tables.whole, swap_sides=swap_sides)
    if whole:
        changes["whole"] = whole
    return changes
