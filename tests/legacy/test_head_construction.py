import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import head_design
from tests.legacy.test_head_surface import FACE


def test_profile_and_volume_rows_predict_nose_revision() -> None:
    spec = kata.data("head_surface")
    base = kata.head_surface(kata.Character(), FACE, derivatives=True, design=head_design())
    basis = base.receipt["basis"]
    uv = [[abs(u), v] for u, v in basis["uv"]]
    grid = spec["fields"]["profile"]
    rows = kata.surface_basis(**grid, points=uv)
    first = basis["names"].index("profile.0.0")
    width = len(grid["u"])
    contacts = set(base.receipt["vault_contacts"])
    for j, row in enumerate(rows):
        actual = [(i - first, w) for i, w in basis["rows"][j] if first <= i < first + width * len(grid["v"])]
        assert actual == ([] if j in contacts else list(map(tuple, row)))

    features = {name: spec["relief"][name] for name in ("nose.tip", "nose.wing")}
    weights = kata.surface_relief(features, uv)
    w = np.asarray(weights["nose.tip"]) + np.asarray(weights["nose.wing"])
    w += [sum(x for i, x in row if i == 12 * width) for row in rows]
    w[list(contacts)] = 0
    controls = dict.fromkeys([*features, "profile.12.0"], 1)
    updated = kata.revise(base, FACE, "head_surface#0", {"design": {"controls": controls}})
    skin, changed = (kata.subd_evaluate(head.part(FACE), 1)[0] for head in (base, updated))
    expected = w[:, None] * basis["rays"] * spec["controls"]["scale"] / 1000
    np.testing.assert_allclose((changed.positions - skin.positions)[: len(w)], expected, atol=4e-8)


@pytest.mark.parametrize("crown", [False, True])
def test_ear_sections_rebuild_the_welded_sleeve(*, crown: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design({"ears": {"crown": crown}}), derivatives=True)
    cage = head.part(FACE)
    skin = kata.subd_evaluate(cage, 1)[0]
    for side, data in head.receipt["construction"].items():
        patch = data["loft"]
        ring = head.receipt["rings"][side]
        assert patch["ruled"]
        assert len(ring) > len(patch["sections"])
        loft = kata.surface_loft(kata.Character(), side, patch).part(side)
        shape = (len(ring), len(ring[0]), 3)
        local = loft.positions.reshape(shape)
        root = kata.curve_sample(patch["curves"]["root"], t=patch["columns"])
        np.testing.assert_allclose(local[0], [p["point"] for p in root["samples"]], atol=1e-8)
        points = local * np.asarray(data["row_scale"])[:, None, None] + data["center_m"]
        np.testing.assert_allclose(points[0], skin.positions[ring[0]], atol=1e-7)
        np.testing.assert_allclose(points[1:], cage.positions[ring[1:]], atol=2e-8)
        assert loft.polygon_sizes is not None
        assert len(loft.polygon_sizes) == (len(ring) - 1) * len(ring[0])


def test_ridge_field_controls_the_ear_cup() -> None:
    spec = kata.data("head_surface")["ears"]
    head = kata.head_surface(kata.Character(), FACE, design=head_design({"ears": {}}))
    control = "tragus"
    patch = head.receipt["ears"]["ear.L"]
    weights = kata.surface_relief(spec["relief"], patch["uv"])[control]
    gain = spec["temple"]["controls"][control]
    design = {"ears": {"controls": {control: gain + 1}}}
    update = kata.revise(head, FACE, "head_surface#0", {"design": design})
    delta = update.part(FACE).positions - head.part(FACE).positions
    start = head.receipt["rings"]["ear.L"][-1][0]
    stop = patch["first"] + len(weights)
    observed = np.linalg.norm(delta[start:stop], axis=1)
    assert np.any(observed)
    scale = head.receipt["design"]["controls"]["scale"]
    expected = np.asarray(weights[start - patch["first"] :]) * scale / 1000
    np.testing.assert_allclose(observed, expected, atol=2e-8)
