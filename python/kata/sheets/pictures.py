"""The models of a sheet and their pictures, each drawn once."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

from kata.core import store
from kata.core.value import Data, Geometry, Image, digest, digests
from kata.sheets.changes import Shot
from kata.view import covered_parts, draw, resolve_values

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping
    from typing import Protocol

    from kata.sheets.rows import Row

    class HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...

    type Given = Geometry | Mapping[str, Any] | HasValues

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf-8"))


class Model(NamedTuple):
    given: Mapping[str, Any] | HasValues
    values: Mapping[str, Any]
    content: str
    row: Row


def read_model(given: Given, row: Row) -> Model:
    target = {"geometry": given} if isinstance(given, Geometry) else given
    values = dict(resolve_values(target))
    # What a picture tells also depends on which part was made from which.
    return Model(target, values, f"{digests(values)}{sorted(covered_parts(target).items())}", row)


@functools.cache
def _cache() -> MutableMapping[str, store.Entry]:
    return store.make_cache("auto")


def _plain(item: Any) -> Any:
    return digest(item) if isinstance(item, Geometry | Image | Data) else np.asarray(item).tolist()


class Drawing:
    """Draws each picture once for the content of its model, its camera, its look and its size."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size
        self.drawn = self.cached = 0
        self.told: dict[str, list[str]] = {"warnings": [], "losses": [], "defaults": []}

    def __call__(self, model: Model, view: Mapping[str, Any]) -> Shot:
        view = model.row.view(view, self.size)
        asked = json.dumps(["sheet", model.content, view, self.size], sort_keys=True, default=_plain)
        key = hashlib.sha256(asked.encode()).hexdigest()
        entry = _cache().get(key)
        cached = entry is not None
        self.cached += cached
        if entry is None:
            self.drawn += 1
            picture = draw(model.given, **view, size=self.size)
            shown = picture.images.get("present") or picture.images["color"]
            images = {
                "color": Image(shown.pixels[..., :3]),
                "depth": picture.images["depth"],
                "id": picture.images["id"],
            }
            told = {kind: list(picture.report.value.get(kind, ())) for kind in self.told}
            # A caller may reuse a mutable look before the first pick. Keep the actual primitive numbering inputs.
            selection = {
                key: val for key, val in picture.look.value.items() if key in ("only", "hide", "morphs", "cage")
            }
            entry = _cache()[key] = store.Entry(
                images,
                {**told, "parts": list(picture.shown), "camera": picture.camera.to_plain(), "selection": selection},
            )
        for kind, all_told in self.told.items():
            all_told.extend(text for text in entry.report[kind] if text not in all_told)
        images = {name: cast("Image", image) for name, image in entry.outputs.items()}
        return Shot(
            images["color"].pixels,
            images["depth"].pixels,
            images["id"].pixels,
            entry.report["parts"],
            entry.report["camera"],
            entry.report["selection"],
            cached,
        )
