import numpy as np
import pytest

import kata
from tests.test_tissue_drape import SITES, panel

FAN = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]


def test_bending_integrates_interior_curvature_and_cross_terms() -> None:
    sites = SITES[:5]
    body = kata.Character().with_part("skin", kata.Part(sites, FAN))
    before = kata.recipe(body, "skin")
    fields = np.zeros((5, 3, 5), dtype="f")
    fields[:, :, 0] = sites
    fields[:, 2, 1] = 1
    fields[0, 2, 2:] = [0.01, -0.02, 0.0]
    fields[0, 1, 4] = 0.01
    gram, report = kata.surface_bending(body, "skin", fields)
    assert report["device"]
    assert report["samples"] == 1
    assert report["area_m2"] == pytest.approx(2e-4 / 3)
    assert gram.shape == (5, 5)
    np.testing.assert_allclose(gram[:2], 0, atol=1e-6)
    np.testing.assert_allclose(gram[2:, 2:], [[24, -48, 0], [-48, 96, 0], [0, 0, 24]], rtol=1e-5)
    assert kata.recipe(body, "skin") == before


def test_bending_preserves_scale_and_uses_triangle_incidence() -> None:
    fields = np.zeros((5, 3, 1), dtype="f")
    fields[0, 2] = 1
    body = kata.Character().with_part("skin", kata.Part(SITES[:5] * 100, FAN))
    gram, report = kata.surface_bending(body, "skin", fields)
    assert report["area_m2"] == pytest.approx(2 / 3)
    assert gram.item() == pytest.approx(24)


def test_bending_omits_split_rings_and_nonmanifold_edges() -> None:
    split = panel()
    extra = kata.Character().with_part("skin", kata.Part(SITES, [*FAN, [0, 1, 3]]))
    for body in (split, extra):
        gram, report = kata.surface_bending(body, "skin", np.ones((6, 3, 1), dtype="f"))
        assert report["samples"] == report["area_m2"] == 0
        assert gram.item() == 0


@pytest.mark.parametrize("shape", [(6, 3), (6, 2, 1), (5, 3, 1), (6, 3, 0)])
def test_bending_checks_field_dimensions(shape: tuple[int, ...]) -> None:
    with pytest.raises(kata.KataError):
        kata.surface_bending(panel(), "skin", np.zeros(shape, dtype="f"))


def test_degenerate_triangle_invalidates_its_stencil() -> None:
    sites = SITES[:5].copy()
    sites[2] = -sites[1]
    patch = kata.Character().with_part("skin", kata.Part(sites, FAN))
    _, coverage = kata.surface_bending(patch, "skin", sites[:, :, None])
    assert coverage["samples"] == 0
