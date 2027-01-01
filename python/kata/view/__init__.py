"""Pictures of values: draw geometry from a camera and look, and trace a pixel back to what it shows."""

from __future__ import annotations

import difflib
import fnmatch
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal
from xml.sax.saxutils import escape

import numpy as np

from kata.core import events, packing
from kata.core.value import Data, Geometry, Image, only_values
from kata.kernels import native
from kata.kernels.camera import CameraPlane, solve_perspective_pnp
from kata.kernels.mesh import locate
from kata.kernels.symmetry import validate_finite_float
from kata.view import clip, named, overlay
from kata.view.colorize import (
    COLORMAPS,
    Scale,
    apply_attribute_colors,
    apply_component_colors,
    apply_glob_mask_colors,
    apply_part_colors,
    attribute_span,
    is_faceless_curves,
)
from kata.view.places import Sight, crossing
from kata.view.plane import PicturePlane

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Protocol

    from numpy.typing import ArrayLike, NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


_MESH_FIELDS = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs")
_NATIVE_LOOK_KEYS = (
    "only",
    "hide",
    "cull",
    "clip",
    "shader",
    "uv_set",
    "checker_tiles",
    "normals",
    "lighting",
    "outline",
    "shadows",
    "msaa",
    "present",
    "frames",
    "base",
    "background",
    "backend",
)
_LOOK_KEYS = (
    *_NATIVE_LOOK_KEYS,
    "cage",
    "names",
    "wireframe",
    "poles",
    "grid",
    "attribute",
    "group_by",
    "colormap",
    "range",
    "morphs",
    "materials",
    "images",
    "assign",
    "backdrop",
)
# The faces that are left to draw, by what `look["cull"]` leaves out.
_DRAWN_WITHOUT: dict[str | None, Literal["front", "back"] | None] = {None: None, "back": "front", "front": "back"}
_DISPLAY_CHANNELS = frozenset({"color", "present"})
_GROUP_BY_MODES = frozenset({"part", "regions", "component"})
_PAIR = 2
# Two parts fill one box when its corners agree within this share of its diagonal.
_SAME_BOX = 0.1
_REGION_GLOB = "region/*"
_BACKDROP_KEYS = frozenset({"image", "camera", "mode", "opacity"})
_BACKDROP_ARRAY_NAME = "__backdrop"
_BACKDROP_ARRAY_KEY = f"srgb:{_BACKDROP_ARRAY_NAME}"
_BACKDROP_ASPECT_TOL = 0.01
_BACKDROP_DEFAULT_OPACITY = 0.5


def _is_renderable_mesh(geometry: Geometry) -> bool:
    return (
        len(geometry.face.get("size", ())) > 0 and "position" in geometry.point and len(geometry.point["position"]) > 0
    )


def _is_renderable(geometry: Geometry) -> bool:
    return _is_renderable_mesh(geometry) or is_faceless_curves(geometry)


def _pattern_list(raw: Any) -> list[str] | None:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    if not all(isinstance(item, str) for item in raw):
        return None
    return list(raw)


def _without_absent(look_dict: Mapping[str, Any], meshes: Iterable[str], absent: set[str]) -> dict[str, Any]:
    """Remove patterns matching only skipped parts. An empty `only` must still select nothing."""
    native_look = dict(look_dict)
    for key in ("only", "hide"):
        if absent and (patterns := _pattern_list(look_dict.get(key))):
            native_look[key] = [
                pat
                for pat in patterns
                if any(named.matches_slot(pat, slot) for slot in meshes)
                or not any(named.matches_slot(pat, slot) for slot in absent)
            ]
    return native_look


def _is_slot_excluded(slot: str, look_dict: Mapping[str, Any]) -> bool:
    hide = _pattern_list(look_dict.get("hide")) or []
    if any(named.matches_slot(pat, slot) for pat in hide):
        return True
    raw_only = look_dict.get("only")
    if raw_only is None:
        return False
    only = _pattern_list(raw_only)
    if only is None:
        return False
    return not any(named.matches_slot(pat, slot) for pat in only)


def _visible_slots(slots: list[str], look_dict: Mapping[str, Any]) -> list[str] | None:
    hide = _pattern_list(look_dict.get("hide"))
    raw_only = look_dict.get("only")
    only = None if raw_only is None else _pattern_list(raw_only)
    if hide is None or (raw_only is not None and only is None):
        return None
    # Defer unknown patterns to native.render so kata-view reports its canonical pattern error.
    patterns = [*hide, *(only or ())]
    if any(not any(named.matches_slot(pat, slot) for slot in slots) for pat in patterns):
        return None
    return [slot for slot in slots if not _is_slot_excluded(slot, look_dict)]


def pick_point(slot: str, geometry: Geometry, prim: int, position: list[float], depth: float) -> dict[str, Any]:
    """Resolve one rendered primitive against the geometry that was drawn."""
    if is_faceless_curves(geometry):
        u, v = geometry.edge["point"][prim]
        return {
            "slot": slot,
            "face": None,
            "points": [int(geometry.point["id"][u]), int(geometry.point["id"][v])],
            "position": position,
            "depth": depth,
            "regions": [],
            "lines": {},
        }
    triangles = packing.triangles(geometry)
    faces = packing.triangle_faces(geometry)
    face = faces[prim]
    return {
        "slot": slot,
        "face": int(geometry.face["id"][face]),
        "points": [int(point) for point in geometry.point["id"][triangles[prim]]],
        "position": position,
        "depth": depth,
        **locate.names(
            locate.Surface(
                geometry.point["position"],
                geometry.face,
                geometry.edge,
                triangles,
                faces,
            ),
            np.array([face]),
        ),
    }


@dataclass(frozen=True, eq=False)
class Picture:
    """What a render contains: the image, depth, normals and IDs of one drawing, its camera, look and report.

    `images` holds `color` (`uint8` RGBA composited onto the opaque `background`, so alpha is always 255),
    `mask` (`bool` `(H, W)`, True on foreground geometry and False on background), `id` (`int32` `[part, prim]`,
    `-1` on background), `depth` (`float32`, `inf` on background), `normal` (signed world-space XYZ, `float32`),
    `position` (`float32`, `NaN` on background), and `present` when configured.
    """

    images: Mapping[str, Image]
    camera: Data
    look: Data
    shown: Mapping[str, Geometry]
    png: bytes
    report: Data

    def save(self, file: str | Path) -> None:
        """Write a render to a PNG file, its captions below it (`present` when configured, else `color`)."""
        with open(file, "wb") as out:  # noqa: PTH123
            out.write(self.png)

    def pick(self, x: int, y: int) -> dict[str, Any] | None:
        """Tell what you clicked in a render: slot, face ID (None for curves), point IDs, position and depth at a pixel.

        `regions` has the names of the face regions there and `lines` the nearest named lines, with how far they are in
        metres. None where the pixel shows no geometry. See also: `mesh.locate`, which looks up faces by their IDs.
        """
        row, prim = self.images["id"].pixels[y, x]
        if row < 0:
            return None
        slot = list(self.shown)[row]
        geometry = self.shown[slot]
        position = self.images["position"].pixels[y, x].tolist()
        depth = float(self.images["depth"].pixels[y, x])
        return pick_point(slot, geometry, prim, position, depth)

    def points_at(
        self, mm: ArrayLike, *, edge: bool = False, also: tuple[Picture, ArrayLike] | None = None
    ) -> NDArray[np.float64]:
        """Get 3D points from places read off a render: `(right, up)` millimetres of the grid of `look={"grid": True}`.

        Read places off such a picture and give one pair or many, as `picture.points_at([(34, 77), (28, 70)])`: the
        result has a world point for each, ready for `surface.curve_trace`, `curve_fit` or `surface_rings`.
        Exact rays reach even outside the frame. They pass through hidden parts, culled faces and surfaces cut
        away by `clip`. With parallel rays, which `[yaw, pitch]` and `orbit_camera(height_m=...)` give, the front
        view reads x and y. Read a line that goes round a corner in two pictures, as in
        `[*front.points_at(...), *side.points_at(...)]`.

        - `edge=True` is for what ends in the picture: the rim of an opening, a lid, the outline of a nose, an ear or a
          finger. Each point goes to the nearest place, within a quarter of a cell of the grid, where one thing passes
          before another, and onto the one in front. Without it a place a hair beside the rim lies on what is behind;
          a warning says so where that is in doubt. Look closely before you read an edge: with cells of 10 mm, as in a
          picture of a whole head, a point may move 2.5 mm, and lashes, lid and eye are nearer together than that. A
          warning names a place with two edges about as near, and `parts_at` tells whose edge each place is on.
        - `also=(other, places)` is for what no ray reaches, as the slit between lips or a joint inside a finger. Give
          the same places, one for one, as read in another picture from further round. Each point is where the two
          sight lines cross, on a surface or not, and a warning names readings that do not meet. It cannot see
          everything: from the front and from the side two places at one height can be swapped unnoticed, since only
          their heights are read twice. Draw the points back into both pictures.
        """
        places = self._places(mm)
        rows = places.reshape(-1, 2)
        if also is not None:
            if edge:
                message = "give edge=True or also=..., not both: an edge has its depth from the part it belongs to"
                raise ValueError(message)
            if not (isinstance(also, Sequence) and len(also) == _PAIR and isinstance(also[0], Picture)):
                message = (
                    "also needs another picture and the same places as read in it: also=(side, [(48, 65), (47, 60)])"
                )
                raise TypeError(message)
            points = self._crossed(rows, *also)
        elif edge:
            points = self._on_edges(rows)
        else:
            points = self._on_surfaces(rows)
        return points.reshape(*places.shape[:-1], 3)

    def parts_at(self, mm: ArrayLike, *, edge: bool = False) -> list[str | None]:
        """Tell which part is at places read off a render with a grid, as `points_at` takes them, or None.

        With `edge=True` these are the parts whose edges they are, such as the lashes or the lid.
        """
        places, slots = self._places(mm).reshape(-1, 2), list(self._sight.surfaces)
        if edge:
            edges = self._sight.edges(places, self._sight.edge_reach_mm)
            part, there = edges.part, np.isfinite(edges.away_mm)
        else:
            _, depth, part = self._sight.meet(places)
            there = np.isfinite(depth)
        return [slots[row] if found else None for row, found in zip(part.tolist(), there.tolist(), strict=True)]

    @staticmethod
    def _places(mm: ArrayLike) -> NDArray[np.float64]:
        places = np.asarray(mm, dtype=np.float64)
        if places.shape[-1:] != (2,) or not np.isfinite(places).all():
            message = f"points_at needs (right, up) pairs in millimetres, got shape {places.shape}"
            raise ValueError(message)
        return places

    @cached_property
    def _sight(self) -> Sight:
        height, width = self.images["depth"].pixels.shape
        return Sight(
            PicturePlane(self.camera.value, (width, height)),
            {slot: geometry for slot, geometry in self.shown.items() if not is_faceless_curves(geometry)},
            _DRAWN_WITHOUT[self.look.value.get("cull")],
            clip.plane(self.look.value.get("clip")),
        )

    def _on_surfaces(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        sight = self._sight
        points, depth, part = sight.meet(places)
        missed = np.isinf(depth)
        slots = list(sight.surfaces)
        if missed.any():
            beside = np.isfinite(sight.edges(places[missed], sight.edge_reach_mm).away_mm) if slots else np.zeros(1)
            advice = (
                f"{beside.sum()} of them lie just outside an outline, where edge=True takes the outline"
                if beside.any()
                else "draw it with look={'grid': True} to see where they are"
            )
            message = f"no surface at {_named(places, missed)} in this view; {advice}"
            raise ValueError(message)
        edges = sight.edges(places, sight.in_doubt_mm)
        if (doubt := edges.beyond & np.isfinite(edges.away_mm)).any():
            behind = depth - sight.meet(edges.mm)[1]
            told = [
                f"place {row} at {_pair(places[row])} mm: {edges.away_mm[row]:.2f} mm beside an edge of "
                f"{slots[edges.part[row]]!r}, so it is on {slots[part[row]]!r} {behind[row]:.1f} mm behind"
                for row in np.flatnonzero(doubt)
            ]
            told.append("where the edge itself is meant, take those places with edge=True")
            warnings.warn("\n  ".join(told), stacklevel=3)
        return points

    def _on_edges(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        sight = self._sight
        edges = sight.edges(places, sight.edge_reach_mm)
        if (lost := np.isinf(edges.away_mm)).any():
            message = (
                f"nothing ends within {sight.edge_reach_mm:g} mm, a quarter of a cell of the grid, of "
                f"{_named(places, lost)}; read them again in a closer picture, or leave edge out where the surface "
                "goes on. A slit or a crease is no edge: read it in two pictures with also=..., or trace it with "
                "surface.curve_trace(..., follow='groove')"
            )
            raise ValueError(message)
        slots = list(sight.surfaces)
        told = [
            f"place {row} at {_pair(places[row])} mm: {edges.away_mm[row]:.2f} mm from an edge of "
            f"{slots[edges.part[row]]!r}, where the point is, and {away:.2f} mm from one of {slots[part]!r} "
            f"{abs(deeper):.1f} mm {'behind' if deeper > 0 else 'before'} it"
            for row, (part, away, deeper) in sorted(edges.rival.items())
        ]
        if told:
            told.append(
                "read those in a closer picture, or leave out the part that is not meant with look={'hide': ...}"
            )
            warnings.warn("\n  ".join(told), stacklevel=3)
        return sight.meet(edges.mm)[0]

    def _crossed(self, places: NDArray[np.float64], other: Picture, mm: ArrayLike) -> NDArray[np.float64]:
        there = self._places(mm).reshape(-1, 2)
        if len(there) != len(places):
            message = (
                f"also needs the same places one for one, got {len(places)} here and {len(there)} in the other picture"
            )
            raise ValueError(message)
        one, two = self._sight, other._sight
        points, apart = crossing(one.rays(places), two.rays(there))
        if (off := apart > one.in_doubt_mm + two.in_doubt_mm).any():
            told = [
                f"place {row}, {_pair(places[row])} mm here and {_pair(there[row])} mm there: the sight lines pass "
                f"{apart[row]:.2f} mm apart"
                for row in np.flatnonzero(off)
            ]
            told.append("so these are not one place of the scene; the point is midway. Read them again")
            warnings.warn("\n  ".join(told), stacklevel=3)
        return points


def _pair(place: NDArray[np.float64]) -> str:
    return f"({place[0]:g}, {place[1]:g})"


def _named(places: NDArray[np.float64], chosen: NDArray[np.bool_]) -> str:
    """The chosen places by number and reading."""
    return ", ".join(f"place {row} at {_pair(places[row])} mm" for row in np.flatnonzero(chosen))


def _curve_mesh(slot: str, geometry: Geometry, assign: Mapping[str, str]) -> dict[str, Any]:
    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    edges = np.asarray(geometry.edge["point"], dtype=np.uint32).reshape(-1, 2)
    mesh: dict[str, Any] = {
        "positions": positions,
        "indices": np.empty((0, 3), dtype=np.uint32),
        "edges": edges,
    }
    if "id" in geometry.point:
        mesh["point_ids"] = np.asarray(geometry.point["id"], dtype=np.uint64)
    curve_attrs = {
        name: np.asarray(arr).astype(np.float32, copy=False)
        for name, arr in geometry.point.items()
        if name not in ("id", "position", "rest")
        and np.asarray(arr).dtype.kind == "f"
        and np.asarray(arr).ndim in (1, 2)
    }
    if curve_attrs:
        mesh["attributes"] = curve_attrs
    if slot in assign:
        mesh["materials"] = [assign[slot]]
    elif mats := tuple(geometry.whole.get("materials", ())):
        mesh["materials"] = [mats[0]]
    return mesh


def _checker_column(slot: str, geometry: Geometry, look: Mapping[str, Any]) -> str | None:
    name = look.get("uv_set")
    if name is None or name not in geometry.corner or _is_slot_excluded(slot, look):
        return None
    column = geometry.corner[name]
    if column.shape != (len(geometry.corner["point"]), _PAIR) or column.dtype.kind not in "fiu":
        message = f"look['uv_set'] {name!r} needs two coordinates per corner in {slot!r}"
        raise ValueError(message)
    return name if name != "uv" else None


def _mesh(slot: str, geometry: Geometry, parsed: _ParsedLook) -> dict[str, Any]:
    assign = parsed.assign
    if is_faceless_curves(geometry):
        return _curve_mesh(slot, geometry, assign)

    packed = packing.from_geometry(geometry)
    mesh: dict[str, Any] = {key: packed[key] for key in _MESH_FIELDS if key in packed}
    attributes = packing.vertex_floats(packed)
    attributes.pop("rest", None)
    if uv_set := _checker_column(slot, geometry, parsed.look_dict):
        attributes[uv_set] = packing.column(packed, "corner", uv_set)["values"]
        mesh["corner_attributes"] = {uv_set}
    if attributes:
        mesh["attributes"] = attributes
    if slot in assign:
        mesh["materials"] = [assign[slot]]
        mesh["triangle_materials"] = [0] * len(mesh["indices"])
    elif "material" in geometry.face:
        mesh["materials"] = geometry.whole["materials"]
        mesh["triangle_materials"] = geometry.face["material"][packing.triangle_faces(geometry)].tolist()
    if "smooth_grazing" in geometry.whole:
        mesh["smooth_grazing"] = bool(geometry.whole["smooth_grazing"])
    return mesh


def _image_entry(image: Any) -> tuple[Any, str]:
    if isinstance(image, Image):
        return (image.pixels, image.colorspace)
    pixels = np.asarray(image)
    return (pixels, "linear" if pixels.dtype.kind == "f" else "srgb")


def resolve_values(values: Mapping[str, Any] | _HasValues) -> Mapping[str, Any]:
    if isinstance(values, Mapping):
        return only_values(values)
    resolved = getattr(values, "values", None)
    if isinstance(resolved, Mapping):
        return resolved
    message = f"render expects a value mapping or Character, got {type(values).__name__}"
    raise TypeError(message)


def covered_parts(target: Mapping[str, Any] | _HasValues) -> dict[str, str]:
    """The meshes of a character that share their box with one made from them, as a cage does with its smooth skin."""
    values = resolve_values(target)
    boxes = {
        slot: np.stack([part.point["position"].min(axis=0), part.point["position"].max(axis=0)])
        for slot, part in values.items()
        if isinstance(part, Geometry) and _is_renderable_mesh(part)
    }
    return {
        slot: later
        for slot, made in getattr(target, "made_into", {}).items()
        for later in made
        if slot in boxes
        and later in boxes
        and np.abs(boxes[slot] - boxes[later]).max() <= _SAME_BOX * np.linalg.norm(np.ptp(boxes[slot], axis=0))
    }


def _tell_covered(covered: Mapping[str, str], drawn: Iterable[str]) -> list[str]:
    here = {slot: later for slot, later in covered.items() if {slot, later} <= {*drawn}}
    last = sorted({*here.values()} - here.keys())
    if not last:
        return []
    pairs = ", ".join(f"{slot} with {later}" for slot, later in here.items())
    return [f"parts are drawn over what was made from them: {pairs}; look={{'only': {last}}} shows the last ones alone"]


@dataclass(frozen=True, slots=True)
class _BackdropSpec:
    source: Image | str
    camera: dict[str, Any] | None
    mode: Literal["behind", "blend", "contour"]
    opacity: float


@dataclass(frozen=True, slots=True)
class _ParsedLook:
    look_dict: dict[str, Any]
    look_materials: dict[str, Any]
    extra_images: dict[str, tuple[Any, str]]
    assign: dict[str, str]
    attribute: str | None
    group_by: str | None
    colormap: str | None
    value_range: tuple[float, float] | None
    cage: list[str]
    names: list[str]
    wireframe: bool
    poles: bool
    grid: bool
    morphs: dict[str, float]
    backdrop: _BackdropSpec | None


def _require_attribute_name(attribute: Any, message: str) -> str:
    if not isinstance(attribute, str) or not attribute.strip():
        raise ValueError(message)
    return attribute


def _validate_colormap(colormap: Any) -> str | None:
    if colormap is None:
        return None
    if not isinstance(colormap, str) or colormap not in COLORMAPS:
        allowed = ", ".join(repr(name) for name in sorted(COLORMAPS))
        message = f"unknown look['colormap'] {colormap!r}; expected one of {allowed}"
        raise ValueError(message)
    return colormap


def _validate_range(raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or len(raw) != 2:  # noqa: PLR2004
            message = "look['range'] must be a 2-element [lo, hi] sequence or 1D array of finite numbers"
            raise ValueError(message)
        lo_raw, hi_raw = raw[0], raw[1]
    elif isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 2:  # noqa: PLR2004
        message = "look['range'] must be a 2-element [lo, hi] sequence or 1D array of finite numbers"
        raise ValueError(message)
    else:
        lo_raw, hi_raw = raw[0], raw[1]
    if isinstance(lo_raw, bool | np.bool_) or isinstance(hi_raw, bool | np.bool_):
        message = "look['range'] bounds must be finite real numbers, not booleans"
        raise TypeError(message)
    if not isinstance(lo_raw, int | float | np.integer | np.floating) or not isinstance(
        hi_raw, int | float | np.integer | np.floating
    ):
        message = "look['range'] bounds must be finite real numbers"
        raise TypeError(message)
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        message = f"look['range'] requires finite bounds with lo < hi; got [{lo!r}, {hi!r}]"
        raise ValueError(message)
    return (lo, hi)


def _validate_polygroup_mode(attribute: Any, group_by: Any) -> tuple[str | None, str | None]:
    if attribute is not None and group_by is not None:
        message = "look['attribute'] and look['group_by'] are mutually exclusive"
        raise ValueError(message)
    if attribute is not None:
        name = _require_attribute_name(attribute, "look['attribute'] must be a non-empty column name or mask glob")
        return name, None
    resolved_group = "part" if group_by is None else group_by
    if not isinstance(resolved_group, str) or resolved_group not in _GROUP_BY_MODES:
        allowed = ", ".join(repr(mode) for mode in sorted(_GROUP_BY_MODES))
        message = f"unknown look['group_by'] {group_by!r}; expected one of {allowed}"
        raise ValueError(message)
    return None, resolved_group


def _validate_color_mode(
    shader: Any,
    attribute: Any,
    group_by: Any,
    colormap: Any,
    value_range: Any,
) -> tuple[str | None, str | None, str | None, tuple[float, float] | None]:
    if shader != "attribute":
        if colormap is not None:
            message = "look['colormap'] requires look['shader'] == 'attribute'"
            raise ValueError(message)
        if value_range is not None:
            message = "look['range'] requires look['shader'] == 'attribute'"
            raise ValueError(message)
    if shader == "polygroup":
        attr, group = _validate_polygroup_mode(attribute, group_by)
        return attr, group, None, None
    if group_by is not None:
        message = "look['group_by'] requires look['shader'] == 'polygroup'"
        raise ValueError(message)
    if shader == "attribute":
        name = _require_attribute_name(
            attribute,
            "look['shader'] == 'attribute' requires look['attribute'] naming a scalar column or boolean mask glob",
        )
        return name, None, _validate_colormap(colormap), _validate_range(value_range)
    if attribute is not None:
        message = "look['attribute'] requires look['shader'] to be 'attribute' or 'polygroup'"
        raise ValueError(message)
    return None, None, None, None


def _validate_morphs(raw: Any) -> dict[str, float]:
    given = {} if raw is None else raw
    if not isinstance(given, Mapping) or not all(isinstance(w, int | float | np.number) for w in given.values()):
        message = f"look['morphs'] maps names to weights, as {{'mouth.aa': 1.0}}, got {raw!r}"
        raise ValueError(message)
    if not all(map(math.isfinite, given.values())):
        message = f"look['morphs'] needs a finite weight for each name, got {given}"
        raise ValueError(message)
    return {str(name): float(weight) for name, weight in given.items()}


def _parts_to_mark(look_dict: dict[str, Any], key: str) -> list[str]:
    raw = look_dict.pop(key, None)
    parts = [raw] if isinstance(raw, str) else _pattern_list(raw)
    if parts is None:
        message = f"look[{key!r}] must name a part, or list several, got {raw!r}"
        raise ValueError(message)
    return parts


def _plain_data(item: Any) -> Any:
    if isinstance(item, Data):
        item = item.to_plain()
    if isinstance(item, Mapping):
        return {str(key): _plain_data(val) for key, val in item.items()}
    if isinstance(item, np.ndarray | np.generic):
        return item.tolist()
    if isinstance(item, (list, tuple)):
        return [_plain_data(val) for val in item]
    return item


def _validate_backdrop_opacity(raw: Any) -> float:
    if isinstance(raw, bool | np.bool_) or not isinstance(raw, int | float | np.integer | np.floating):
        message = f"look['backdrop']['opacity'] must be a number in [0, 1], got {type(raw).__name__}"
        raise TypeError(message)
    val = float(raw)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        message = f"look['backdrop']['opacity'] must be in [0, 1], got {raw!r}"
        raise ValueError(message)
    return val


def _parse_backdrop_camera(raw_cam: Any) -> dict[str, Any] | None:
    if raw_cam is None:
        return None
    cam_obj = raw_cam.to_plain() if isinstance(raw_cam, Data) else raw_cam
    if not isinstance(cam_obj, Mapping):
        message = f"look['backdrop']['camera'] must be a camera dict or Data, got {type(raw_cam).__name__}"
        raise TypeError(message)
    plain: dict[str, Any] = _plain_data(cam_obj)
    return plain


def _parse_backdrop(raw: Any) -> _BackdropSpec | None:
    if raw is None:
        return None
    if isinstance(raw, Image | str):
        return _BackdropSpec(raw, None, "behind", _BACKDROP_DEFAULT_OPACITY)
    given = raw.to_plain() if isinstance(raw, Data) else raw
    if not isinstance(given, Mapping):
        message = f"look['backdrop'] must be an Image, 'image/<slot>' name, or dict; got {type(raw).__name__}"
        raise TypeError(message)
    if unknown := sorted(set(given) - _BACKDROP_KEYS):
        message = (
            f"look['backdrop'] has unknown key(s): {', '.join(unknown)}; expected {', '.join(sorted(_BACKDROP_KEYS))}"
        )
        raise ValueError(message)
    source = given.get("image")
    if not isinstance(source, Image | str) or (isinstance(source, str) and not source.strip()):
        message = "look['backdrop']['image'] must be an Image or a non-empty 'image/<slot>' name"
        raise ValueError(message)
    mode_raw = given.get("mode", "behind")
    if not isinstance(mode_raw, str) or mode_raw not in overlay.BACKDROP_MODES:
        allowed = ", ".join(repr(m) for m in sorted(overlay.BACKDROP_MODES))
        message = f"unknown look['backdrop']['mode'] {mode_raw!r}; expected one of {allowed}"
        raise ValueError(message)
    mode: Literal["behind", "blend", "contour"] = mode_raw  # type: ignore[assignment]
    opacity = _validate_backdrop_opacity(given.get("opacity", _BACKDROP_DEFAULT_OPACITY))
    return _BackdropSpec(source, _parse_backdrop_camera(given.get("camera")), mode, opacity)


def _resolve_backdrop(
    spec: _BackdropSpec | None,
    values: Mapping[str, Any],
    extra_images: Mapping[str, tuple[Any, str]],
) -> overlay.Backdrop | None:
    if spec is None:
        return None
    if isinstance(spec.source, Image):
        pixels, colorspace = spec.source.pixels, spec.source.colorspace
    elif spec.source in extra_images:
        pixels, colorspace = extra_images[spec.source]
    elif spec.source in values:
        held = values[spec.source]
        if not isinstance(held, Image):
            message = f"look['backdrop'] slot {spec.source!r} holds {type(held).__name__}, not an Image"
            raise TypeError(message)
        pixels, colorspace = held.pixels, held.colorspace
    else:
        available = sorted({slot for slot, val in values.items() if isinstance(val, Image)} | set(extra_images))
        known = ", ".join(available) if available else "none"
        message = f"look['backdrop'] image slot {spec.source!r} not found; available image slots: {known}"
        raise ValueError(message)
    rgba = overlay.pixels_to_rgba_u8(pixels, colorspace, encode_linear=True, name="look['backdrop'] image")
    return overlay.Backdrop(pixels=rgba, camera=spec.camera, mode=spec.mode, opacity=spec.opacity)


def _size_pair(size: Any) -> tuple[int, int] | None:
    if isinstance(size, np.ndarray):
        if size.ndim != 1 or len(size) != _PAIR:
            return None
        dims: Sequence[Any] = size.tolist()
    elif isinstance(size, str | bytes) or not isinstance(size, Sequence) or len(size) != _PAIR:
        return None
    else:
        dims = size
    if any(isinstance(dim, bool | np.bool_) or not isinstance(dim, int | np.integer) or int(dim) < 1 for dim in dims):
        return None
    return (int(dims[0]), int(dims[1]))


def _resolve_backdrop_size(
    backdrop: overlay.Backdrop | None,
    size: tuple[int, int] | None,
) -> tuple[tuple[int, int] | None, list[str]]:
    if backdrop is None or backdrop.camera is not None:
        return size, []
    img_h, img_w = backdrop.pixels.shape[:2]
    if size is None:
        return (img_w, img_h), [f"backdrop: defaulted render size to ({img_w}, {img_h}) to match the backdrop image"]
    parsed_size = _size_pair(size)
    if parsed_size is None:
        return size, []
    width, height = parsed_size
    img_aspect = img_w / img_h
    render_aspect = width / height
    mismatch = max(render_aspect / img_aspect, img_aspect / render_aspect) - 1.0
    if mismatch > _BACKDROP_ASPECT_TOL + 1e-9:
        message = (
            f"backdrop image aspect ({img_w}x{img_h}, {img_aspect:.4f}) differs from render size "
            f"({width}x{height}, {render_aspect:.4f}) by {mismatch * 100:.1f}% (limit 1%); omit size, match the "
            "image aspect ratio, or pass look['backdrop']['camera'] to warp the backdrop"
        )
        raise ValueError(message)
    return parsed_size, []


def _validate_checker(look_dict: dict[str, Any]) -> None:
    if "uv_set" in look_dict:
        _require_attribute_name(look_dict["uv_set"], "look['uv_set'] must name a corner UV column")
    if "checker_tiles" in look_dict:
        look_dict["checker_tiles"] = validate_finite_float(
            look_dict["checker_tiles"], "look['checker_tiles']", positive=True
        )


def _toggle(look: dict[str, Any], key: str) -> bool:
    flag = look.pop(key, False)
    if not isinstance(flag, bool):
        message = f"look[{key!r}] must be True or False, got {flag!r}"
        raise TypeError(message)
    return flag


def look_fields(look: Data | Mapping[str, Any] | None) -> dict[str, Any]:
    """The fields of a look, with the images that an earlier `picture.look` holds beside its data in their places."""
    if not isinstance(look, Data):
        given = dict(look or {})
        if "clip" in given:
            given["clip"] = _plain_data(given["clip"])
        return given
    fields: dict[str, Any] = look.to_plain() or {}
    images = {}
    for key, pixels in look.arrays.items():
        colorspace, name = key.split(":", 1)
        images[name] = Image(pixels, colorspace)
    if (backdrop := images.pop(_BACKDROP_ARRAY_NAME, None)) is not None:
        fields["backdrop"] = {**fields["backdrop"], "image": backdrop}
    return {**fields, "images": images | fields.get("images", {})} if images else fields


def _parse_look(look: Data | Mapping[str, Any] | None) -> _ParsedLook:
    look_dict = look_fields(look)
    for key in look_dict:
        if key not in _LOOK_KEYS:
            close = difflib.get_close_matches(str(key), _LOOK_KEYS, n=1)
            meant = f"; did you mean {close[0]!r}?" if close else "."
            message = f"look has no {key!r}{meant} Its keys: {', '.join(_LOOK_KEYS)}"
            raise ValueError(message)
    look_dict |= {key: [raw] for key in ("only", "hide") if isinstance(raw := look_dict.get(key), str)}
    if isinstance(cull := look_dict.get("cull"), str) and cull == "none":
        look_dict.pop("cull")
    elif not isinstance(cull, str | None) or cull not in _DRAWN_WITHOUT:
        message = f"look['cull'] must be 'back', 'front' or 'none', got {cull!r}"
        raise ValueError(message)
    explicit_materials = look_dict.pop("materials", None) or {}
    explicit_images = look_dict.pop("images", None) or {}
    assign: dict[str, str] = dict(look_dict.pop("assign", None) or {})
    cage, names = (_parts_to_mark(look_dict, key) for key in ("cage", "names"))
    _validate_checker(look_dict)
    backdrop = _parse_backdrop(look_dict.pop("backdrop", None))
    morphs = _validate_morphs(look_dict.pop("morphs", None))
    raw_attribute = look_dict.pop("attribute", None)
    raw_group_by = look_dict.pop("group_by", None)
    raw_colormap = look_dict.pop("colormap", None)
    raw_range = look_dict.pop("range", None)
    attribute, group_by, colormap, value_range = _validate_color_mode(
        look_dict.get("shader"), raw_attribute, raw_group_by, raw_colormap, raw_range
    )

    look_materials = {
        name: (item.value if isinstance(item, Data) else item) for name, item in explicit_materials.items()
    }
    extra_images = {name: _image_entry(image) for name, image in explicit_images.items()}
    return _ParsedLook(
        look_dict,
        look_materials,
        extra_images,
        assign,
        attribute,
        group_by,
        colormap,
        value_range,
        cage,
        names,
        _toggle(look_dict, "wireframe"),
        _toggle(look_dict, "poles"),
        _toggle(look_dict, "grid"),
        morphs,
        backdrop,
    )


def _apply_diagnostic_colors(
    parsed: _ParsedLook,
    geometries: Mapping[str, Geometry],
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
) -> tuple[list[str], list[str], Scale | None]:
    is_polygroup = parsed.look_dict.get("shader") == "polygroup"
    if parsed.attribute is not None:
        return apply_attribute_colors(
            parsed.attribute,
            geometries,
            meshes,
            visible,
            polygroup=is_polygroup,
            colormap=parsed.colormap,
            value_range=parsed.value_range,
        )
    if parsed.group_by == "part":
        return *apply_part_colors(meshes, visible), None
    if parsed.group_by == "regions":
        return *apply_glob_mask_colors(_REGION_GLOB, geometries, meshes, visible, polygroup=True), None
    if parsed.group_by == "component":
        return *apply_component_colors(geometries, meshes, visible), None
    return [], [], None


def _require_attribute_off_cages(
    attribute: str | None, cages: Mapping[str, tuple[Geometry, Geometry]], surfaces: Iterable[Geometry]
) -> None:
    def has(geometry: Geometry) -> bool:
        return any(attribute in table for table in (geometry.point, geometry.face, geometry.corner, geometry.edge))

    holders = [slot for slot, (cage, _) in cages.items() if has(cage)]
    if holders and not any(has(surface) for surface in surfaces):
        message = (
            f"attribute {attribute!r} is on {holders[0]!r}, which look['cage'] draws as lines; give the smooth surface "
            f"as another part, with a {attribute!r} for each of its own points"
        )
        raise ValueError(message)


def _build_picture(
    drawn: Mapping[str, Any],
    geometries: Mapping[str, Geometry],
    parsed: _ParsedLook,
    backdrop: overlay.Backdrop | None,
    extras: tuple[list[str], list[str]],
) -> Picture:
    extra_warnings, extra_defaults = extras
    shown = {slot: geometries[slot] for slot in drawn["parts"]}
    channel_names = (*native.CHANNELS, "id", *(("present",) if "present" in drawn else ()))
    channel_images = {
        name: Image(drawn[name], "srgb" if name in _DISPLAY_CHANNELS else "linear") for name in channel_names
    }
    channel_images["mask"] = Image(drawn["id"][..., 0] >= 0, "linear")
    backdrop_meta = (
        None
        if backdrop is None
        else {
            "image": _BACKDROP_ARRAY_NAME,
            "mode": backdrop.mode,
            "opacity": backdrop.opacity,
            **({"camera": backdrop.camera} if backdrop.camera is not None else {}),
        }
    )
    here = {
        "materials": parsed.look_materials,
        "assign": parsed.assign,
        "attribute": parsed.attribute,
        "group_by": parsed.group_by,
        "colormap": parsed.colormap,
        "range": parsed.value_range and list(parsed.value_range),
        "cage": parsed.cage,
        "names": parsed.names,
        "grid": parsed.grid,
        "wireframe": parsed.wireframe,
        "poles": parsed.poles,
        "backdrop": backdrop_meta,
        "morphs": parsed.morphs,
    }
    effective_look = drawn["look"] | {key: value for key, value in here.items() if value}
    effective_look.update({key: parsed.look_dict[key] for key in ("only", "hide", "clip") if key in parsed.look_dict})
    look_image_arrays = {f"{colorspace}:{name}": pixels for name, (pixels, colorspace) in parsed.extra_images.items()}
    if backdrop is not None:
        look_image_arrays[_BACKDROP_ARRAY_KEY] = backdrop.pixels
    report = dict(drawn["report"])
    if extra_warnings:
        report["warnings"] = [*report.get("warnings", ()), *extra_warnings]
    if extra_defaults:
        report["defaults"] = [*report.get("defaults", ()), *extra_defaults]
    return Picture(
        images=channel_images,
        camera=Data(drawn["camera"]),
        look=Data(effective_look, look_image_arrays),
        shown=shown,
        png=drawn["png"],
        report=Data(report),
    )


def _morphed(geometry: Geometry, weights: Mapping[str, float]) -> Geometry:
    here = {name: weight for name, weight in weights.items() if weight and packing.MORPH + name in geometry.point}
    if not here:
        return geometry
    plain = geometry.replace(point={key: None for key in ("skin_joint", "skin_weight") if key in geometry.point})
    moved = native.pose_skin(packing.from_geometry(plain), np.empty((0, 4, 4), dtype=np.float32), here, bake=False)
    return packing.to_geometry(moved, geometry.whole)


def _scene_geometry(
    values: Mapping[str, Any], parsed: _ParsedLook
) -> tuple[dict[str, Geometry], dict[str, Geometry], dict[str, Any]]:
    given = {slot: _morphed(value, parsed.morphs) for slot, value in values.items() if isinstance(value, Geometry)}
    geometries, look_dict = named.picked(given, parsed.look_dict)
    return given, geometries, look_dict


def visible_geometry(
    values: Mapping[str, Any], look: Data | Mapping[str, Any] | None
) -> Iterable[tuple[str, Geometry]]:
    """Non-empty parts selected by a look, for framing before drawing."""
    _, geometries, look_dict = _scene_geometry(values, _parse_look(look))
    for slot, geometry in geometries.items():
        if not _is_slot_excluded(slot, look_dict) and _is_renderable(geometry):
            yield slot, geometry


def _normalize_patterns(name: str, raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes) and all(isinstance(x, str) for x in raw):
        items = list(raw)
    else:
        message = f"{name} must be a str or sequence of str, got {type(raw).__name__}"
        raise TypeError(message)
    if not items or any(not item for item in items):
        message = f"{name} must be non-empty"
        raise ValueError(message)
    return items


def _geometry_points(geometry: Geometry, equation: NDArray[np.float32] | None) -> NDArray[np.float64]:
    if equation is not None:
        elements = geometry.edge["point"] if is_faceless_curves(geometry) else packing.triangles(geometry)
        return native.clipped_points(geometry.point["position"], elements, equation).astype(np.float64)
    table = geometry.edge if is_faceless_curves(geometry) else geometry.corner
    return np.asarray(geometry.point["position"][np.unique(table["point"])], dtype=np.float64)


def _resolve_landmark_points(geometries: Mapping[str, Geometry], patterns: Sequence[str]) -> NDArray[np.float64]:
    all_names = sorted({key for geom in geometries.values() for key in geom.whole.get("landmarks", {})})
    chunks: list[NDArray[np.float64]] = []
    for pattern in patterns:
        matched: list[NDArray[np.float64]] = []
        prefix = f"{pattern}."
        for geom in geometries.values():
            marks = geom.whole.get("landmarks", {})
            if not isinstance(marks, Mapping) or not marks:
                continue
            if pattern in marks:
                anchors = [marks[pattern]]
            else:
                anchors = [
                    anchor
                    for key, anchor in marks.items()
                    if fnmatch.fnmatchcase(key, pattern) or (key.startswith(prefix) and "." not in key[len(prefix) :])
                ]
            if not anchors:
                continue
            positions = np.asarray(geom.point["position"], dtype=np.float64)
            tris = packing.triangles(geom)
            matched.extend(
                np.asarray(row["barycentric"], dtype=np.float64) @ positions[tris[row["face"]]]
                for row in packing.anchor_rows(geom, anchors)
            )
        if not matched:
            known = ", ".join(all_names) if all_names else "none"
            message = f"landmark {pattern!r} matched no anchor in selected geometry; landmarks: {known}"
            raise ValueError(message)
        chunks.append(np.asarray(matched, dtype=np.float64))
    return np.concatenate(chunks, axis=0)


def focus_points(
    values: Mapping[str, Any],
    *,
    focus: str | Sequence[str] | None = None,
    landmarks: str | Sequence[str] | None = None,
    look: Data | Mapping[str, Any] | None = None,
    allow_empty: bool = False,
) -> NDArray[np.float64]:
    """Resolve world-space 3D points for semantic framing from slot/region patterns and/or landmarks."""
    _, geometries, look_dict = _scene_geometry(values, _parse_look(look))
    visible = {
        slot: geometry
        for slot, geometry in geometries.items()
        if not _is_slot_excluded(slot, look_dict) and _is_renderable(geometry)
    }
    if focus is not None:
        patterns = _normalize_patterns("focus", focus)
        selected, rest = named.picked(visible, {"only": patterns})
        if "only" in rest:
            keep = set(named.slots_of("only", rest["only"], selected))
            selected = {slot: geom for slot, geom in selected.items() if slot in keep}
        visible = {slot: geom for slot, geom in selected.items() if _is_renderable(geom)}
    if not visible:
        if allow_empty:
            return np.empty((0, 3), dtype=np.float64)
        message = "frame_camera requires at least one visible non-empty Geometry matching focus/look"
        raise ValueError(message)
    if landmarks is not None:
        lm_patterns = _normalize_patterns("landmarks", landmarks)
        return _resolve_landmark_points(visible, lm_patterns)
    equation = clip.plane(look_dict.get("clip"))
    points = np.concatenate([_geometry_points(geom, equation) for geom in visible.values()])
    if not len(points) and not allow_empty:
        message = "clip leaves no visible points to frame"
        raise ValueError(message)
    return points


def camera_plane(camera: Mapping[str, Any], size: tuple[int, int]) -> CameraPlane:
    """Construct a `CameraPlane` for projection and scale queries."""
    return CameraPlane(camera, size)


def solve_perspective_camera(
    pixels: ArrayLike,
    world: ArrayLike,
    size: tuple[int, int],
    *,
    fov_deg: float | None = None,
    principal_point: tuple[float, float] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    tuple[float, float] | None,
    NDArray[np.float64],
]:
    """Forwarder to `kata.kernels.camera.solve_perspective_pnp` for `kata.inspect`."""
    return solve_perspective_pnp(pixels, world, size, fov_deg=fov_deg, principal_point=principal_point)


_ASCII_PRINTABLE_MIN = 0x20
_ASCII_DEL = 0x7F


def render_text_banner(  # noqa: PLR0913
    size: tuple[int, int],
    text: str,
    *,
    background: tuple[int, int, int] = (24, 24, 28),
    color: str = "#f2f2f5",
    font_px: int = 12,
    ruler: tuple[int, str] | None = None,
) -> NDArray[np.uint8]:
    """Rasterize a single-line left-padded text banner to contiguous RGB `uint8` pixels."""
    width, height = size
    ascii_text = text.encode("ascii", "backslashreplace").decode()
    printable = "".join(" " if (ord(ch) < _ASCII_PRINTABLE_MIN or ord(ch) == _ASCII_DEL) else ch for ch in ascii_text)
    safe = escape(printable)
    bg_hex = f"#{background[0]:02x}{background[1]:02x}{background[2]:02x}"
    baseline = min(height - 3, round((height + font_px * 0.72) * 0.5))
    inset = 6
    bar = ""
    if ruler:
        pixels, caption = ruler
        end, middle = width - inset, height // 2
        start = end - pixels
        tick = inset // 2
        bar = (
            f'<text x="{start - inset}" y="{baseline}" text-anchor="end" font-size="{font_px}px" '
            f'fill="{color}">{escape(caption)}</text>'
            f'<path d="M{start} {middle}H{end} M{start} {middle - tick}v{2 * tick} M{end} {middle - tick}v{2 * tick}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="{bg_hex}"/>'
        f'<text x="{inset}" y="{baseline}" font-size="{font_px}px" fill="{color}">{safe}</text>{bar}'
        f"</svg>"
    )
    rgba = native.svg_raster(svg, width, height)
    bg = np.asarray(background, dtype=np.float32).reshape(1, 1, 3)
    alpha = rgba[..., 3:4].astype(np.float32) / np.float32(255.0)
    rgb = rgba[..., :3].astype(np.float32) * alpha + bg * (np.float32(1.0) - alpha)
    return np.ascontiguousarray(np.rint(rgb).astype(np.uint8))


def _unknown_morphs(names: Iterable[str], geometries: Mapping[str, Geometry]) -> list[str]:
    columns = {key for geometry in geometries.values() for key in geometry.point}
    known = sorted(key.removeprefix(packing.MORPH) for key in columns if key.startswith(packing.MORPH))
    warnings = []
    for name in names:
        if name not in known:
            close = difflib.get_close_matches(name.removeprefix(packing.MORPH), known, n=3)
            meant = f"did you mean {' or '.join(map(repr, close))}?" if close else f"they have {known}"
            warnings.append(f"look['morphs'] {name!r}: no part has this morph, so nothing moves; {meant}")
    return warnings


def _pack_scene_meshes(
    geometries: Mapping[str, Geometry],
    parsed: _ParsedLook,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    meshes: dict[str, dict[str, Any]] = {}
    skipped_empty: list[str] = []
    for slot, geometry in geometries.items():
        if _is_renderable(geometry):
            meshes[slot] = _mesh(slot, geometry, parsed)
        else:
            skipped_empty.append(slot)
    return meshes, skipped_empty


def _materials_and_images(
    values: Mapping[str, Any], parsed: _ParsedLook
) -> tuple[dict[str, Any], dict[str, tuple[Any, str]]]:
    materials = {
        slot: value.value for slot, value in values.items() if isinstance(value, Data) and slot.startswith("material/")
    } | parsed.look_materials
    images = {
        slot: (value.pixels, value.colorspace)
        for slot, value in values.items()
        if isinstance(value, Image) and slot.startswith("image/")
    } | parsed.extra_images
    textures = {binding["image"] for binding in packing.image_bindings(materials)}
    return materials, {slot: image for slot, image in images.items() if slot in textures}


def attribute_range(values: Mapping[str, Any], look: Data | Mapping[str, Any] | None) -> tuple[float, float] | None:
    """The numbers that the colours of a continuous `attribute` would span in a picture of this alone."""
    parsed = _parse_look(look)
    if parsed.attribute is None:
        return None
    _, geometries, look_dict = _scene_geometry(values, parsed)
    drawn = {
        slot: part
        for slot, part in geometries.items()
        if not _is_slot_excluded(slot, look_dict) and _is_renderable(part)
    }
    return attribute_span(parsed.attribute, drawn, colormap=parsed.colormap)


def _split_cages(
    geometries: Mapping[str, Geometry], cage_slots: Sequence[str], look_dict: Mapping[str, Any]
) -> tuple[dict[str, tuple[Geometry, Geometry]], dict[str, Geometry]]:
    cages = {slot: (geometries[slot], overlay.smooth_cage(slot, geometries[slot])) for slot in cage_slots}
    others = {slot: geometry for slot, geometry in geometries.items() if slot not in cages}
    if cages and all(
        _is_slot_excluded(slot, look_dict) or not _is_renderable_mesh(geometry) for slot, geometry in others.items()
    ):
        return cages, {**others, **{slot: smooth for slot, (_, smooth) in cages.items()}}
    return cages, others


def _draw_parts(
    values: Mapping[str, Any], parsed: _ParsedLook
) -> tuple[dict[str, Geometry], dict[str, Geometry], dict[str, Any], dict[str, tuple[Geometry, Geometry]]]:
    given, geometries, look_dict = _scene_geometry(values, parsed)
    cage_slots = [slot for slot in named.slots_of("cage", parsed.cage, given) if slot in geometries]
    cages, geometries = _split_cages(geometries, cage_slots, look_dict)
    return given, geometries, look_dict, cages


def pick_geometry(values: Mapping[str, Any], look: Mapping[str, Any]) -> dict[str, Geometry]:
    """Recreate the primitive numbering after morphs, region selection and cage subdivision."""
    return _draw_parts(values, _parse_look(look))[1]


def _draw_native(
    scene: Mapping[str, Any],
    camera_data: Any,
    native_look: dict[str, Any],
    size: tuple[int, int] | None,
    warned_empty: Sequence[str],
) -> dict[str, Any]:
    try:
        return native.render(scene, camera_data, look=native_look or None, size=size)
    except ValueError as err:
        if warned_empty and "no geometry to frame" in str(err):
            detail = ", ".join(warned_empty)
            message = f"{err}; skipped empty geometry slot(s): {detail} (no faces or edges)"
            raise ValueError(message) from err
        raise


def render(
    values: Mapping[str, Any] | _HasValues,
    camera: Any = None,
    *,
    look: Data | Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Picture:
    """Show a model: draw a picture of it from a camera, shaded, as wireframe, or colored by weights, regions or data.

    Draw the Geometry values from `camera` with `look`.

    `values` may be a mapping of slot paths to values or a `Character`. Both polygon meshes and faceless
    edge-curve `Geometry` values (`edge["point"]` non-empty, no faces) are rendered; faceless edge curves expand
    into camera-facing ribbons using `point["curve_width"]` (falling back to a default width recorded in
    `report.defaults`). `camera` is None (front view framing everything drawn), `[yaw, pitch]` in degrees, a
    direction vector, or camera fields (such as an earlier `picture.camera`). `look` is a `Data` or dict holding
    any of `only`, `hide`, `cull`, `clip`, `cage`, `names`, `grid`, `backdrop`, `morphs`, `shader`, `normals`,
    `attribute`, `group_by`, `colormap`, `range`, `lighting`, `outline`, `shadows`, `msaa`, `present`, `frames`, `base`,
    `background`, `backend`, `materials`, `images`, `assign`, `wireframe`, `poles`, `uv_set` and `checker_tiles`.

    `look["shader"]` is one of `"hybrid"` (default), `"clay"`, `"flat"`, `"toon"`, `"cel"`, `"pbr"`, `"mtoon"`,
    `"matcap"`, `"zebra"`, `"backface"`, `"polygroup"`, `"attribute"`, `"uv_checker"` or `"debug.<channel>"`. The end
    of this text says what they show.

    `morphs` draws a shape other than the rest shape: `{"mouth.aa": 1.0, "eye.blink": 0.5}` moves every part that has a
    morph of that name, by that weight, and leaves the others. A name that no part has is in the report's `warnings`.

    Every part of a `Character` is drawn, also those it was made from: one with a start head holds the cage, what it was
    pulled from and the shapes of its morphs, all in one place. Give the finished part, `{"skin": c["head/skin"]}`, or
    `look={"only": "head/skin"}`. `report.defaults` names parts drawn over what was made from them.

    To see where something is and name it in the next call:

    - `clip` cuts the picture along a plane in model coordinates. Give its `origin` in metres and a `normal`
      pointing into the half to keep. For example, `{"clip": {"origin": [0, 0.1, 0], "normal": [0, -1, 0]}}`
      shows y <= 0.1. The cut stays open. The visible surfaces keep their original face and point IDs.
      An automatic camera frames the part that remains, including the edges at the cut.
    - `wireframe: True` draws visible polygon edges without triangulation diagonals or point labels.
      `poles: True` marks interior points by edge count, blue for three, orange for five and pink for six or more.
      Both follow `only` and `hide` and work with any shader.
    - `cage` names a part that is a subdivision cage. It is drawn as the lines its edges make on the smooth surface,
      with its stable ID at each point, as other calls take it: `topology.trace_loop(cage, [117, 118])` gives the whole
      row through the points marked 117 and 118. A point made by a step has an ID too long to show and is marked by its
      row instead, as in #12: its ID is `cage.point["id"][12]`.
      Give the surface as another part, plain or coloured by an `attribute`; with none drawn, the cage brings its own.
      Only what no part covers is drawn: over a reference that lies further out, a cage does not show. The picture
      says how many points are hidden, and by what, and how many numbers had no room: zoom in for those.
    - `names` labels face regions and traces named lines on the given parts. A dot marks the start and an arrow
      follows the order of `topology.trace_loop`. Pass `{"names": "head"}` for all, or
      `{"names": ["head:lip*", "head:mouth_upper.L"]}` to label just those regions without hiding the rest of the part.
      Only single chains and loops are traced. Hidden or cropped starts have no dot. For each requested line left
      out, `picture.report.value["unlabeled_lines"][slot][name]` says why. If names do not fit, zoom in or narrow
      the pattern. Face labels go on larger areas first, skipping regions under 24 visible pixels.
      A slot pattern matches the whole path or a prefix ending before `.` or `/`. Only `*` is a wildcard in
      slot patterns. A region pattern selects only parts with a matching region. One name needs no list.
    - `grid: True` draws a grid in millimetres, right and up from the world origin, and says which world axes these
      are. `Picture.points_at` takes places read off it and gives the surface points there.
    - `backdrop` composites a 2D reference image into the display channels only (never altering `mask`, `id`, `depth`,
      `normal`, `position`, `pick`, or `points_at`): pass an `Image`, an `"image/<slot>"` name, or a dict
      `{"image": ..., "camera": optional_ref_cam, "mode": "behind"|"blend"|"contour", "opacity": 0.5}`. Without
      `camera`, `size=None` defaults to the backdrop's dimensions and >1% aspect mismatches are refused; with `camera`,
      the backdrop is warped from the same ray bundle into zoomed or panned views.
    - `cull: "back"` leaves out faces seen from behind, in `pick` too, so that an opening of a closed model shows no
      inside, as in a reference that is open behind. Use "none" to leave culling to the material.
    - `present` configures display post-processing in `images["present"]` and PNG output without altering measured
      channels: `{"exposure": 0.0, "tint": [r, g, b], "bloom": {"threshold", "sigma", "strength", "redistribute"?},
      "tone_map": "none"|"aces"|"neutral"|"reinhard"}`.

    The lines, numbers and grid are over the displayed image only: `pick` and the measured channels do not see them.
    `images["color"]` (and `present`) is composited over the opaque `background` color, so its alpha channel is always
    255 everywhere; use `images["mask"].pixels` (bool `(H, W)`), `images["id"].pixels[..., 0] >= 0`, or finite
    `images["position"]` / `images["depth"]` for a foreground mask.
    What they mean, and for a continuous `attribute` its colour scale with the least and greatest value, stands in a
    strip below the picture in `png` and `save`. `images` have the size asked for and no strip, so `compare_images`
    compares what is drawn; `report.defaults` has the same words.
    For true size give parallel rays, with `[yaw, pitch]` or `orbit_camera(target, azimuth_deg=45, height_m=0.05)`.

    `frames` maps any name but `"camera"` to the world `[right, up, forward]` axes of something posed, which must be
    unit length, perpendicular and right-handed (`right x up = forward`). A light, a shadow layer and a
    material's `kata_toon.reference_frame` refer to a frame by its name; `"camera"` is always there, with forward
    toward the viewer, and stands in for a name `frames` lacks, as `report.defaults` then tells.
    With `{"shader": "uv_checker"}`, each UV unit spans `checker_tiles` squares (a positive finite number, default
    16). The long orange arm points along +U and the short green arm along +V. Set `uv_set` to a corner column name
    (default `"uv"`). Parts without that column appear gray.

    What the shaders show: `"backface"` (triangle
    winding and normal-inversion diagnostic: front faces cool blue, back faces crimson, front faces whose stored
    shading normal opposes geometric normal amber), `"zebra"` (reflection-stripe
    continuity diagnostic), `"matcap"` (procedural view-space glossy studio MatCap for surface continuity and normal
    inspection), `"polygroup"` (studio-lit matte pastel clay per discrete group: defaults to `group_by="part"`, or set
    `group_by="regions"` for `region/*` boolean mask combinations, `group_by="component"` for topological connected
    components, or `attribute=<column|glob>` for scalar IDs / `region/*` masks with neutral matte gray `#D6D8DB` on
    unassigned elements), `"attribute"` (unlit scalar `point`/`face`/`corner`/`edge` column or boolean mask glob
    visualization via `look["attribute"]`, where `"weight/<joint>"` is the skin weight on a joint by name,
    `"weight_count"` is active influences per point, `"weight_sum"` is total weight per point, and
    `"dominant_joint"` is the top-weighted joint index per point, with
    `colormap="viridis"` (default) or `"diverging"` (Blue `-` -> White `0`
    -> Red `+`, anchoring `0` at neutral white even for asymmetric or single-sign ranges), optional fixed
    `range=[lo, hi]` for identical cross-mesh comparison scales, and high-contrast categorical colors for ints/bools),
    hybrid variants `"cel"`, `"pbr"`, `"mtoon"`, and `"debug.<channel>"` (`color`, `shadow`, `specular`, `matcap`,
    `rim`, `diffuse`, `outline`, `cast`, `subsurface`, `fuzz`, `ramp`, `coat`, `emitted`, `anisotropy`, `ao`). Built-in
    `look["lighting"]` presets: `"studio"` (default) and `"character"`.
    `look["normals"]` says what is shaded. `"shape"`, the default of `"clay"`, `"matcap"`, `"zebra"`, `"uv_checker"` and
    `"polygroup"`, works normals out from the points and keeps the hard edges the mesh has, so the picture shows the
    form that is there. A part whose faces are all wound against its own normals is lit from inside, and the
    report's `warnings` name it, as they do a closed part whose faces all turn inward. Faces reversed in only some of a
    part do not show: look for those with `"stored"`, the default of every other shader, which takes
    `corner["shading_normal"]`, else `corner["normal"]`. That is the finished look, in which the smoothed normals of a
    game face hide its nose and mouth. Ask `"clay"` or `"matcap"` for it to inspect
    proxy or edited normals. An earlier `picture.look` holds `normals` only if it was given, so another shader brings
    its own.
    Materials under `material/<name>` (`Data`) and images under `image/<name>` (`Image`) in `values` are
    collected automatically and can be overridden in `look`. Only images referenced by materials are loaded
    as textures. A backdrop can use grayscale with alpha even though material textures require 1, 3 or 4 channels.
    """
    picture = draw(values, camera, look=look, size=size)
    if events.has_listeners():
        payload = {
            "camera": picture.camera.to_plain(),
            "size": picture.images["mask"].pixels.shape[::-1],
            "png": picture.png,
            "values": resolve_values(values),
        }
        events.emit("view.rendered", payload)
    return picture


def draw(
    values: Mapping[str, Any] | _HasValues,
    camera: Any = None,
    *,
    look: Data | Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Picture:
    """The picture of `render`, without an event: for a caller that shows many pictures as one."""
    covered = covered_parts(values)
    values = resolve_values(values)
    camera_data = camera.value if isinstance(camera, Data) else camera
    parsed = _parse_look(look)
    given, geometries, look_dict, cages = _draw_parts(values, parsed)
    missing = sorted(parsed.assign.keys() - given.keys())
    if missing:
        known = ", ".join(sorted(given))
        message = f"look.assign names unknown geometry slot(s): {', '.join(missing)}; geometry slots: {known}"
        raise ValueError(message)

    materials, images = _materials_and_images(values, parsed)
    backdrop = _resolve_backdrop(parsed.backdrop, values, parsed.extra_images)
    render_size, extra_defaults = _resolve_backdrop_size(backdrop, size)
    named_slots = named.labels(parsed.names, given | {slot: smooth for slot, (_, smooth) in cages.items()})
    meshes, skipped_empty = _pack_scene_meshes(geometries, parsed)
    warned_empty = [slot for slot in skipped_empty if not _is_slot_excluded(slot, look_dict)]
    extra_warnings = [
        *(f"skipped empty geometry slot {slot!r} (no faces or edges)" for slot in warned_empty),
        *_unknown_morphs(parsed.morphs, {k: v for k, v in values.items() if isinstance(v, Geometry)}),
    ]
    native_look = _without_absent(look_dict, meshes, given.keys() - meshes.keys())
    equation = clip.plane(native_look.get("clip"))
    if equation is not None:
        native_look["clip"] = equation.tolist()
    scale = None
    if (parsed.attribute is not None or parsed.group_by is not None) and (
        visible := _visible_slots(list(meshes), native_look)
    ):
        _require_attribute_off_cages(parsed.attribute, cages, [geometries[slot] for slot in visible])
        color_warnings, color_defaults, scale = _apply_diagnostic_colors(parsed, geometries, meshes, visible)
        extra_warnings.extend(color_warnings)
        extra_defaults.extend(color_defaults)

    drawn = _draw_native(
        {"meshes": meshes, "materials": materials, "images": images},
        camera_data,
        native_look,
        render_size,
        warned_empty,
    )
    if cages or named_slots or parsed.grid or parsed.wireframe or parsed.poles or scale or backdrop is not None:
        extra_defaults += overlay.mark(
            drawn,
            geometries,
            overlay.Marks(
                cages,
                grid=parsed.grid,
                wireframe=parsed.wireframe,
                poles=parsed.poles,
                scale=scale,
                drawn=_DRAWN_WITHOUT[parsed.look_dict.get("cull")],
                names=named_slots,
                clip=equation,
                backdrop=backdrop,
            ),
        )
    extra_defaults += _tell_covered(covered, drawn["parts"])
    return _build_picture(drawn, geometries, parsed, backdrop, (extra_warnings, extra_defaults))


__all__ = ["Picture", "render"]
