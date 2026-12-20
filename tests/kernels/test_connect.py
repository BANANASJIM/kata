import json

import numpy as np
import pytest

from kata import _kata as native
from tests.kernels.test_native import triangle

LINK = {"id": "joint", "support": "base", "point_ids": [17]}


@pytest.mark.parametrize("kind", ["stick", "pivot", "slide"])
@pytest.mark.parametrize("mode", ["soft", "rigid", "translate"])
def test_follow_has_no_history(kind: str, mode: str) -> None:
    mesh = triangle()
    spec = {"connections": [LINK | {"kind": kind}], "policy": {"mode": mode}}
    binding = native.kernel_connect_bind(mesh, {"base": mesh}, spec)
    saved = json.dumps(binding)
    raised = {"base": triangle(0.25)}
    first, report = native.kernel_connect_follow(mesh, raised, binding)
    native.kernel_connect_follow(mesh, {"base": triangle(-0.5)}, binding)
    again, notes = native.kernel_connect_follow(mesh, raised, json.loads(saved))
    assert json.dumps(binding) == saved
    assert report == notes
    np.testing.assert_array_equal(first.positions, again.positions)
    np.testing.assert_allclose(first.positions[0], [0, 0, 0.25], atol=1e-6)


@pytest.mark.parametrize("mode", ["soft", "rigid", "translate"])
def test_partial_and_morph(mode: str) -> None:
    mesh = triangle()
    spec = {"policy": {"mode": mode}, "connections": [LINK | {"weight": 0.5, "morphs": {"lift": 1.0}}]}
    binding = native.kernel_connect_bind(mesh, {"base": mesh}, spec)
    support = native.Part(
        triangle(1).positions, mesh.indices, point_ids=mesh.point_ids, morphs={"lift": native.Morph([[0, 0, 0.25]] * 3)}
    )
    out, _ = native.kernel_connect_follow(mesh, {"base": support}, binding)
    assert out.positions[0, 2] == pytest.approx(0.5)
    assert out.morphs["lift"].positions[0, 2] > 0


def test_meet() -> None:
    mesh = native.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]], point_ids=[1, 2, 3, 4])
    binding = native.kernel_connect_bind(mesh, {}, {"policy": {"meets": [{"a": [1, 2], "b": [3, 4]}]}})
    out, _ = native.kernel_connect_follow(mesh, {}, binding)
    np.testing.assert_allclose(out.positions[:, 1], 0.5)


def test_cover_with_explicit_anchor() -> None:
    mesh = triangle(0.1)
    spec = {"connections": [LINK], "cover": {"supports": ["surface"], "reach_m": 0.2}}
    supports = {"base": triangle(), "surface": triangle()}
    binding = native.kernel_connect_bind(mesh, supports, spec)
    assert "held" not in binding["cover"][1]
    assert "origin" not in binding["cover"][1]
    out, _ = native.kernel_connect_follow(mesh, supports | {"surface": triangle(0.25)}, binding)
    np.testing.assert_allclose(out.positions[:, 2], [0.1, 0.35, 0.35])


@pytest.mark.parametrize(("kind", "x"), [("stick", 0.35), ("slide", 0.25)])
def test_tangential_motion(kind: str, x: float) -> None:
    base = triangle()
    mesh = native.Part(base.positions + np.array([0.25, 0.25, 0.0]), base.indices, point_ids=base.point_ids)
    binding = native.kernel_connect_bind(mesh, {"base": base}, {"connections": [LINK | {"kind": kind}]})
    shifted = native.Part(base.positions + np.array([0.1, 0.0, 0.0]), base.indices, point_ids=base.point_ids)
    out, _ = native.kernel_connect_follow(mesh, {"base": shifted}, binding)
    assert out.positions[0, 0] == pytest.approx(x)


@pytest.mark.parametrize("mode", ["rigid", "translate"])
def test_primary(mode: str) -> None:
    mesh = triangle()
    other = {"id": "second", "support": "other", "point_ids": [42]}
    spec = {"connections": [LINK, other], "policy": {"mode": mode, "primary": "joint"}}
    saved = native.kernel_connect_bind(mesh, {"base": mesh, "other": mesh}, spec)
    out, _ = native.kernel_connect_follow(mesh, {"base": triangle(1), "other": triangle(-1)}, saved)
    np.testing.assert_allclose(out.positions, triangle(1).positions)


def test_binding_contains_only_capture_and_policy() -> None:
    mesh = triangle()
    spec = {"connections": [LINK], "policy": {"meets": [{"id": "rim", "a": [17, 42], "b": [42, 91]}]}}
    binding = native.kernel_connect_bind(mesh, {"base": mesh}, spec)
    [attachment] = binding["connections"]
    assert set(attachment) == {"id", "support", "kind", "points"}
    assert binding["policy"]["meets"][0]["id"] == "rim"
    assert json.dumps(binding).count('"meets"') == 1
    attachment["state"] = "Paused"
    with pytest.raises(ValueError, match="state"):
        native.kernel_connect_follow(mesh, {"base": mesh}, binding)


def test_bind_rejects_ambiguous_or_missing_targets() -> None:
    mesh = triangle()
    for policy in (
        {"mode": "rigid", "primary": "absent"},
        {"meets": [{"id": "joint", "a": [17, 42], "b": [42, 91]}]},
        {"meets": [{"id": "rim", "a": [17, 42], "b": [42, 91]}] * 2},
        {"meets": [{"a": [17, 42], "b": [42, 1234]}]},
    ):
        with pytest.raises(ValueError, match=r"absent|joint|rim|1234"):
            native.kernel_connect_bind(mesh, {"base": mesh}, {"connections": [LINK], "policy": policy})
    with pytest.raises(ValueError, match="cover"):
        native.kernel_connect_bind(
            mesh,
            {"base": mesh},
            {"connections": [LINK | {"id": "cover"}], "cover": {"supports": ["base"], "reach_m": 0.2}},
        )
