"""Several models from several views in one labelled picture, and the places where a model changed."""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

from kata.core import events
from kata.core.value import Data, Image
from kata.inspect import orbit_camera
from kata.kernels import native
from kata.kernels.camera import MM_PER_M
from kata.sheets import deviations
from kata.sheets.pictures import SETTINGS, Drawing, Model, read_model, silhouettes
from kata.sheets.rows import Row, RowSettings, length
from kata.sheets.since import close_in
from kata.view import (
    attribute_range,
    camera_plane,
    focus_points,
    look_fields,
    pick_geometry,
    pick_point,
    render_text_banner,
)
from kata.view import draw as draw

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Geometry
    from kata.sheets.changes import Shot
    from kata.sheets.pictures import Given

_LAYOUT = SETTINGS["layout"]
_ANGLES = 2
# How wide a letter of the bundled font is, by its size.
_LETTER = 0.61


class Cell(NamedTuple):
    """The place of one picture in the image of a sheet."""

    model: str
    view: str
    x: int
    y: int


@dataclass(frozen=True, eq=False)
class Sheet:
    """What `kata.sheet` gives: a comparison picture of several models in the same views, a row for each.

    `views` has the shared camera and look of each column. Use `kata.sheet(models, sheet.views, size=sheet.size,
    look={})` with the same `rows` to repeat the framing and lighting. `size` is that of one picture, and `cells`
    tell where in `image` each has its top left corner.

    `report.value["cells"][model][view]` says `"drawn"` or `"cached"` for each picture on the sheet. The totals
    `drawn` and `cached` include the extra `checks` counted separately with `since`. The report also gives the
    renderer's `warnings`, `losses` and `defaults`, and with `since` the places that `changed`. For an `overlay`,
    `report.value["overlay"]` has the surface measurements and the top left of each overlay in `cells` by view.
    Only the original model cells support `pick` and `mask`.
    """

    image: Image
    views: Mapping[str, Mapping[str, Any]]
    size: tuple[int, int]
    cells: Sequence[Cell] = field(repr=False)
    report: Data
    png: bytes = field(repr=False)
    _models: Mapping[str, Model] = field(repr=False)
    _pictures: Mapping[Cell, Shot] = field(default_factory=dict, repr=False)
    _shown: dict[Cell, dict[str, Geometry]] = field(default_factory=dict, init=False, repr=False)

    def save(self, file: str | Path) -> None:
        """Write a comparison sheet to a PNG file."""
        Path(file).write_bytes(self.png)

    def mask(self, cell: Cell) -> NDArray[np.bool_]:
        """Get the silhouette mask of one picture of a sheet: true or false per pixel, for one of `sheet.cells`."""
        return self._pictures[cell].part >= 0

    def pick(self, x: int, y: int) -> dict[str, Any] | None:
        """Tell which model and place is at a pixel of a comparison: its `model`, `view`, and what `Picture.pick` tells.

        None on a label, and where a picture shows no geometry. Picking uses the cached depth and primitive
        of that pixel and never draws a picture again.
        """
        width, height = self.size
        for cell in self.cells:
            col, row = x - cell.x, y - cell.y
            if not (0 <= col < width and 0 <= row < height):
                continue
            shot = self._pictures[cell]
            part, primitive = shot.ids[row, col]
            if part < 0:
                return None
            if cell not in self._shown:
                self._shown[cell] = pick_geometry(self._models[cell.model].values, shot.selection)
            slot = shot.parts[part]
            depth = float(shot.depth[row, col])
            plane = camera_plane(shot.camera, self.size)
            point = plane.unproject([col + 0.5, row + 0.5], depth).astype(np.float32)
            found = pick_point(slot, self._shown[cell][slot], int(primitive), point.tolist(), depth)
            return {"model": cell.model, "view": cell.view, **found}
        return None


def _named(name: str, given: Any) -> dict[str, Any]:
    if not isinstance(given, Mapping) or not given:
        message = f"{name} maps names to what to show, as {{'mine': head}}, got {given!r:.80}"
        raise TypeError(message)
    for label in given:
        if not (isinstance(label, str) and label.isascii() and label.isprintable()):
            message = f"{name} has {label!r}; the labels are drawn in a font that has printable ASCII only"
            raise ValueError(message)
    return dict(given)


def _round_up(length: float, step: float) -> float:
    return round(math.ceil(length / step - 1e-6) * step, 9)


class _Frame(NamedTuple):
    """What the views given as angles all show: the middle, and its size in metres. An edit seldom changes it."""

    target: Sequence[float]
    width: float
    height: float

    @classmethod
    def around(cls, points: NDArray[np.float64], angles: Sequence[Any], target: Sequence[float] | None) -> _Frame:
        low, high = points.min(axis=0), points.max(axis=0)
        step = 10.0 ** (math.floor(math.log10(max((high - low).max(), 1e-6))) - 1)
        middle = (np.round((low + high) / 2 / step) * step).round(9).tolist() if target is None else target
        wide = tall = step
        for azimuth, elevation in angles:
            camera = orbit_camera(middle, azimuth_deg=azimuth, elevation_deg=elevation)
            up, toward = np.array(camera["up"]), np.subtract(camera["position"], camera["look_at"])
            right = np.cross(up, toward / np.linalg.norm(toward))
            away = np.abs((points - middle) @ np.stack((right, up), axis=1)).max(axis=0)
            wide, tall = np.maximum((wide, tall), 2 * SETTINGS["margin"] * away)
        return cls(middle, _round_up(wide, step), _round_up(tall, step))


def _share_ranges(models: Sequence[Model], views: Mapping[str, dict[str, Any]]) -> None:
    """Give a continuous attribute the same colours for the same numbers in all models."""
    for look in (view["look"] for view in views.values()):
        if look.get("shader") != "attribute" or "range" in look:
            continue
        spans = [span for model in models if (span := attribute_range(model.values, look)) is not None]
        if spans and (low := min(span[0] for span in spans)) < (high := max(span[1] for span in spans)):
            look["range"] = [low, high]


def _base_look(look: Data | Mapping[str, Any] | None) -> dict[str, Any]:
    return look_fields(SETTINGS["look"] if look is None else look)


def _read_views(views: Mapping[str, Any], look: Data | Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The camera, or the angles, and the look of each view."""
    base = _base_look(look)
    full: dict[str, dict[str, Any]] = {}
    for name, view in views.items():
        with_look = view if isinstance(view, Mapping) and "camera" in view else {"camera": view}
        if unknown := with_look.keys() - {"camera", "look"}:
            message = f"view {name!r} has {sorted(unknown)}; a view is (azimuth, elevation), a camera, or a dict of "
            raise ValueError(message + "'camera' and 'look'")
        full[name] = {"camera": with_look["camera"], "look": {**base, **look_fields(with_look.get("look"))}}
    return full


def _frame_points(models: Sequence[Model], looks: Sequence[Mapping[str, Any]]) -> NDArray[np.float64]:
    """Frame each selection once, even when many views use it with different lighting."""
    selections = []
    for look in looks:
        selection = {key: look[key] for key in ("only", "hide", "morphs", "clip") if key in look}
        if selection not in selections:
            selections.append(selection)
    points = np.concatenate(
        [
            model.row.placed(focus_points(model.values, look=model.row.look(sel), allow_empty=True))
            for model in models
            for sel in selections
        ]
    )
    if not len(points):
        message = "sheet needs visible geometry in at least one cell to frame the angle views"
        raise ValueError(message)
    return points


def _cameras(
    models: Sequence[Model],
    views: Mapping[str, Any],
    look: Data | Mapping[str, Any] | None,
    frame: tuple[Sequence[float] | None, float | None],
    size: tuple[int, int] | None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """The camera and look of each view, and the shape of the pictures, width to height."""
    full = _read_views(views, look)
    angles = {name: view["camera"] for name, view in full.items() if not isinstance(view["camera"], Mapping | Data)}
    if wrong := [name for name, given in angles.items() if np.shape(given) != (_ANGLES,)]:
        message = f"view {wrong[0]!r} needs (azimuth, elevation) in degrees or a camera, got {angles[wrong[0]]!r}"
        raise ValueError(message)
    _share_ranges(models, full)
    target, height = frame
    shape = 1.0 if size is None else size[0] / size[1]
    if angles and (target is None or height is None):
        points = _frame_points(models, [full[name]["look"] for name in angles])
        seen = _Frame.around(points, list(angles.values()), target)
        target = seen.target
        if height is None:
            shape = seen.width / seen.height if size is None else shape
            height = max(seen.height, seen.width / shape)
    for name, view in full.items():
        if name in angles:
            azimuth, elevation = angles[name]
            view["camera"] = orbit_camera(
                cast("Sequence[float]", target),
                azimuth_deg=azimuth,
                elevation_deg=elevation,
                height_m=height,
                aspect=shape,
            )
        elif isinstance(view["camera"], Data):
            view["camera"] = view["camera"].to_plain()
    if not angles and size is None:
        shape = next((view["camera"]["aspect"] for view in full.values() if "aspect" in view["camera"]), 1.0)
    return full, shape


def _columns(views: int, rows: int, shape: float) -> int:
    """How many views stand side by side so that the pictures are largest when the whole sheet is seen."""

    def reach(columns: int) -> tuple[float, int]:
        bands = math.ceil(views / columns)
        return max(columns * shape, bands * rows), bands

    return min(range(1, views + 1), key=reach)


def _fitting(views: int, rows: int, shape: float) -> tuple[int, int]:
    """The size of each picture with which the whole sheet is as long as the layout allows."""
    columns = _columns(views, rows, shape)
    lines = math.ceil(views / columns) * rows
    gap = _LAYOUT["gap_px"]
    longest = _LAYOUT["longest_px"] - gap
    across = (longest - columns * gap) / columns
    down = (longest - lines * (gap + _LAYOUT["label_px"] + _LAYOUT["band_gap_px"] / rows)) / lines
    height = max(int(min(across / shape, down, _LAYOUT["largest_cell_px"] / max(shape, 1))), 1)
    return max(int(height * shape), 1), height


def _filled(views: Mapping[str, dict[str, Any]], size: tuple[int, int]) -> dict[str, dict[str, Any]]:
    """The views with the exact shape of the pictures, where only whole pixels keep a camera from filling them."""
    width, height = size
    full = {}
    for name, view in views.items():
        camera = view["camera"]
        if abs(camera.get("aspect", math.inf) * height - width) < 1:
            camera = {**camera, "aspect": width / height}
        full[name] = {**view, "camera": camera}
    return full


def _banner(width: int, text: str, row: int, ruler: int = 0, units: str = "") -> NDArray[np.uint8]:
    letters = len(text) + (len(units) + 2 if ruler else 0)
    font = max(min(_LAYOUT["font_px"], int((width - 2 * _LAYOUT["gap_px"] - ruler) / (_LETTER * letters))), 1)
    return render_text_banner(
        (width, _LAYOUT["label_px"]),
        text,
        background=tuple(_LAYOUT["paper"]),
        color=_LAYOUT["rows"][row % len(_LAYOUT["rows"])],
        font_px=font,
        ruler=(ruler, units) if ruler else None,
    )


def _compose(
    models: Mapping[str, Model],
    views: Mapping[str, dict[str, Any]],
    drawing: Drawing,
    columns: int,
    comparison: dict[str, Any] | None,
) -> tuple[NDArray[np.uint8], dict[Cell, Shot]]:
    width, height = drawing.size
    gap, bar, between = _LAYOUT["gap_px"], _LAYOUT["label_px"], _LAYOUT["band_gap_px"]
    bands = [list(views)[first : first + columns] for first in range(0, len(views), columns)]
    stride = bar + height + gap
    band = (len(models) + (comparison is not None)) * stride + between
    paper = np.full((len(bands) * band - between + gap, columns * (width + gap) + gap, 3), _LAYOUT["paper"], np.uint8)
    pictures = {}
    ruler = (
        round(width * _LAYOUT["scale_bar_fraction"]) if any(model.row.scale != 1 for model in models.values()) else 0
    )
    for up, names in enumerate(bands):
        shots: dict[str, dict[str, Shot]] = {view: {} for view in names}
        for (row, name), (column, view) in itertools.product(enumerate(models), enumerate(names)):
            x, y = gap + column * (width + gap), gap + up * band + row * stride
            picture = drawing(models[name], views[view])
            units = length(picture.camera, drawing.size, ruler) if ruler else ""
            paper[y : y + bar, x : x + width] = _banner(width, f"{name} / {view}", row, ruler, units)
            paper[y + bar : y + bar + height, x : x + width] = picture.color
            pictures[Cell(name, view, x, y + bar)] = shots[view][name] = picture
        if comparison:
            for column, view in enumerate(names):
                x, y = gap + column * (width + gap), gap + up * band + len(models) * stride
                legend = f"red {comparison['reference']} / cyan {comparison['result']} / {view}"
                if (tolerance := comparison["tolerance_m"]) is not None:
                    legend += f" / rings >{tolerance * MM_PER_M:g} mm"
                paper[y : y + bar, x : x + width] = _banner(width, legend, len(models))
                paper[y + bar : y + bar + height, x : x + width] = silhouettes(
                    shots[view], comparison, views[view]["camera"]
                )
                comparison["cells"][view] = [x, y + bar]
    return paper, pictures


def sheet(  # noqa: PLR0913
    models: Mapping[str, Given],
    views: Mapping[str, Any] | None = None,
    *,
    rows: Mapping[str, RowSettings] | None = None,
    since: Mapping[str, Given] | None = None,
    overlay: tuple[str, str] | None = None,
    regions: Mapping[str, Any] | None = None,
    segments: Mapping[str, Any] | None = None,
    tolerance_m: float | None = None,
    look: Data | Mapping[str, Any] | None = None,
    target: Sequence[float] | None = None,
    height_m: float | None = None,
    size: tuple[int, int] | None = None,
) -> Sheet:
    """See a model from many sides in one picture, or compare several side by side, such as yours and a reference.

    `kata.sheet({"game": reference, "mine": character}).save("all.png")` is a whole comparison. Each model is a
    `Character`, a mapping of slots, or one `Geometry`. A `Character` shows every part it holds, also those it was made
    from and, once it has a rig, the poses of its correctives: give the finished part, such as `c["body/skin"]`. Rows
    share cameras, scale and light by default. A picture whose model, camera, look and size did not change is taken from
    the cache, in a later process too. Picking a cached cell does not redraw it.

    `board = kata.sheet({"ref": ref, "mine": skin}, overlay=("ref", "mine"), tolerance_m=0.001)` adds a row
    made from the same part IDs. Red is reference alone, cyan result alone, white their shared outline.
    `board.mask(cell)` gives the foreground of any model cell. Yellow rings project the worst points over the
    optional tolerance for the whole and each region, even through an intervening surface.

    Each row can hold several visible polygon surfaces. Distances use the nearest of all those surfaces.
    With several parts, `regions` names each slot and its `slot:region` faces. Reported IDs stay local
    to the original slot. Use `look={"only": "coat"}` to work with one part's point IDs or named lines.
    Multipart region names are exact (no wildcards). Avoid colons in slot names. A boolean point mask
    follows visible slots in input order, then each slot's point order. Distances are not restricted to
    a matching slot, so isolate a layer with `only` to check a narrow gap between overlapping parts.
    `board.report.value["overlay"]` gives
    `whole` and `regions` in common-frame metres. Each has `forward` (result vertices to reference triangles),
    `reverse` (reference vertices and three interior samples per triangle to the result), the larger `max_m`
    and its direction `worst`. These are sampled distances. Each direction gives `samples`, `p95_m`, `max_m`,
    the worst position `at`, its `nearest` point, stable `face_id` and `nearest_face_id`, their `regions` and
    `nearest_regions`, and with a tolerance the count `over`. A vertex gives `point_id` and one incident face.
    Samples beyond an open rim appear separately in `uncovered`. With no covered samples the maximum is None.
    The shared look selects and morphs the surfaces.
    A shared or row clip limits the source samples in each direction. View overrides affect only pictures.

    By default each named face region on the result gets a report. Group faces with
    `regions={"index": ["finger_index.L", "nail_index.L"]}`, or separate measured and inferred points with
    `regions={"measured": visible, "inferred": ~visible}` for a NumPy boolean mask per result point.
    Point IDs, lines and point selectors work too. Reverse samples follow the hit face, or its triangle corner
    with the largest barycentric weight for point selections.

    To check direction as well, give `segments={"middle": {"along": [a, b], "region": "index"}}`.
    `a` and `b` are the first and last section centres inside both surfaces, in the common frame. A pair alone
    omits the branch check. Each entry in `segments` reports `angle_deg` between lines fitted to area centres on
    the same perpendicular planes, the number `used`, and both distances at their ray hits. `excluded` lists open,
    clipped, unusually wide or off-branch sections with radial `lengths_m` and `face_ids` (None for misses).
    A reference ring votes for a branch by its nearest result faces. Too few shared sections give None for the
    angle. `over_angle` names every segment exceeding `angle_limit_deg`. The sheet's `warnings` name segments
    without a measured angle and uncovered samples exceeding the tolerance (any uncovered if none is given).

    To align models, give settings by model name, e.g. `rows={"mine": {"origin": [0, 0.2, 0], "scale": 2}}`.
    A row shows `(point - origin) * scale` in the common frame. The origin defaults to zero metres, the positive
    scale to one. When any row changes scale, each picture has a bar giving the length on that model. Picks
    still give original model coordinates. Cameras, `target` and the places found by `since` use the common frame.
    A row's `clip` overrides the plane in the view's look. Both use model coordinates, as in `kata.render`.
    The row settings apply to both states of a model in `since`.

    `views` maps a name to `(azimuth, elevation)` in degrees, or to a camera as `kata.render` takes it. The angles share
    one frame with parallel rays: `target` in the middle and `height_m` from top to bottom, by default all the models.
    Without `views` they are seen from all round. A view can override the shared look. For example,
    `{"camera": (30, 5), "look": {"only": "hand:thumb.L", "wireframe": True}}` isolates a thumb and shows its edges.
    Automatic framing includes the parts visible in at least one angle view. For a detail at its own scale, give
    that view a `kata.orbit_camera` with its own target and `height_m`.

    A `Character` is drawn with all its parts, as by `kata.render`: of one with a start head, give `c["head/skin"]`.

    `since` closes in on what an edit changed: `kata.sheet({"game": reference, "mine": new}, since={"mine": old})`
    compares the pictures of both states from `views`, and shows each place that differs closely, from one camera in
    every row and from several sides where there is room. The names in `since` are rows, each with the model as it was;
    add that as a row to see it as well. `report.value["changed"]` has the places, the greatest change first, with where
    each is and its `pictures`, or without one a `camera` for the next call, and `more_spots` counts what a wide one has
    beside those shown. `"unseen"` has the slots that changed without a trace in the pictures. A warning tells of these,
    of a change all over, and of one outside the views.

    `look` is that of `kata.render`. Omitting it uses `clay`, back-face culling and antialiasing. Giving a look
    replaces those defaults. Give `{"msaa": True}` for the materials. `size` is (width, height) in pixels per picture.
    By default the whole sheet is about 2000 pixels long. Numbers of an `attribute` have the same colours in all rows.
    `sheet.pick(x, y)` leads from a pixel back to the model, the view and the point.
    """
    named = _named("models", models)
    settings = {} if rows is None else rows
    if not isinstance(settings, Mapping):
        message = "rows maps model names to origin, scale or clip"
        raise TypeError(message)
    if unknown := settings.keys() - named.keys():
        message = f"rows has unknown model names {sorted(unknown)}. Models are {list(named)}"
        raise ValueError(message)
    models_by_name = {name: read_model(given, Row.read(name, settings.get(name, {}))) for name, given in named.items()}
    comparison = deviations.compare(
        models_by_name, _base_look(look), overlay, regions=regions, segments=segments, tolerance_m=tolerance_m
    )
    row_count = len(models_by_name) + (comparison is not None)
    asked = _named("views", SETTINGS["views"] if views is None else views)
    before = {} if since is None else _named("since", since)
    if lost := before.keys() - models_by_name.keys():
        message = f"since has {sorted(lost)}, which is no row; the rows are {list(models_by_name)}"
        raise ValueError(message)
    pairs = [(read_model(old, models_by_name[name].row), models_by_name[name]) for name, old in before.items()]
    # A frame that holds the models as they were as well shows what was taken away.
    cameras, shape = _cameras(
        [*models_by_name.values(), *(old for old, _ in pairs)], asked, look, (target, height_m), size
    )
    drawing = Drawing(size or _fitting(len(cameras), row_count, shape))
    cameras = _filled(cameras, drawing.size)
    told: dict[str, Any] = {}
    notes: list[str] = []
    if pairs:
        closer, told, notes = close_in(pairs, cameras, drawing)
        told["checks"] = {"drawn": drawing.drawn, "cached": drawing.cached}
        if closer:
            drawing.size = size or _fitting(len(closer), row_count, shape)
            cameras = _filled(closer, drawing.size)
        if notes:
            warnings.warn("since: " + "\n  ".join(notes), stacklevel=2)
    paper, pictures = _compose(models_by_name, cameras, drawing, _columns(len(cameras), row_count, shape), comparison)
    if comparison:
        told["overlay"] = comparison
        drawing.told["warnings"].extend(deviations.warnings(comparison))
    states: dict[str, dict[str, str]] = {}
    for cell, picture in pictures.items():
        states.setdefault(cell.model, {})[cell.view] = "cached" if picture.cached else "drawn"
    told["cells"] = states
    png = native.encode_image(paper, "png")
    drawing.told["warnings"] += [f"since: {note}" for note in notes]
    report = Data({"drawn": drawing.drawn, "cached": drawing.cached, **drawing.told, **told})
    if events.has_listeners():
        args = {"views": list(cameras), "size": list(drawing.size), "drawn": drawing.drawn, "cached": drawing.cached}
        events.emit("view.sheet", {"models": [row.values for row in models_by_name.values()], "args": args, "png": png})
    return Sheet(Image(paper, "srgb"), cameras, drawing.size, list(pictures), report, png, models_by_name, pictures)


__all__ = ["Sheet", "sheet"]
