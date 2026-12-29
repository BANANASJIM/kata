"""Textured toon shadows and look-level cull='none' deferring culling to the material."""

from typing import Any

import numpy as np
import pytest

import kata
from tests.view.test_view import _key, _quad

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("shader", ["toon", "hybrid", "mtoon"])
def test_flat_shade_tints_a_textured_iris_in_grazing_light(shader: str) -> None:
    iris = np.zeros((8, 8, 3), np.uint8)
    iris[:, :4, 0] = 255
    iris[:, 4:, 2] = 255
    lighting = _key(1)
    lighting["lights"] = [{"frame": "camera", "direction": [1, 0, 0], "color": [1, 1, 1], "intensity": 1}]

    def render(shade: object | None) -> np.ndarray[Any, Any]:
        toon: dict[str, Any] = {"shading_shift": -0.8, "shading_toony": 1.0}
        if shade is not None:
            toon["shade_color"] = shade
        material = kata.Data({"open_pbr": {"base_color": {"image": "image/iris"}}, "kata_toon": toon})
        picture = kata.render(
            {
                "eye/iris": _quad(material="material/m", with_uv=True),
                "material/m": material,
                "image/iris": kata.Image(iris),
                "image/shade": kata.Image(np.full_like(iris, [0, 255, 0])),
            },
            [0, 0],
            look={"shader": shader, "lighting": lighting, "cull": "none"},
            size=(48, 48),
        )
        return picture.images["color"].pixels[24, [16, 32], :3].astype(int)

    left, right = render([0.5, 0.5, 0.5])
    lit_left, lit_right = render([1.0, 1.0, 1.0])
    assert left[2] < left[0] < lit_left[0]
    assert right[0] < right[2] < lit_right[2]
    # Omitted shade_color must still preserve base texture detail instead of white-washing.
    omitted_left, omitted_right = render(None)
    assert omitted_left[0] > omitted_left[2]
    assert omitted_right[2] > omitted_right[0]
    green = render({"image": "image/shade"})
    assert np.all(green[:, 1] > green[:, [0, 2]].max(axis=1))


def test_no_cull_leaves_culling_to_material_for_picking_and_color() -> None:
    panel = {"panel": _quad()}
    default = kata.render(panel, [180, 0], size=(32, 32))
    deferred = kata.render(panel, [180, 0], look={"cull": "none"}, size=(32, 32))
    np.testing.assert_array_equal(deferred.images["color"].pixels, default.images["color"].pixels)
    hit = deferred.pick(16, 16)
    assert hit is not None
    assert hit["slot"] == "panel"
