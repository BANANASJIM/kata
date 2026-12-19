"""Contact contracts apply independently to CPU and every Vulkan adapter."""

from typing import Any

import numpy as np
import pytest
from examples import cloth_motion
from numpy.typing import NDArray

from kata import legacy as kata
from kata.kernels import native

pytestmark = pytest.mark.gpu

FACES = np.array([[0, 1, 2], [2, 1, 3]])
BACKENDS = ("cpu", "gpu")


def sheet(z: float, radius: float = 0.1) -> NDArray[np.float32]:
    r = radius
    return np.array([[-r, -r, z], [r, -r, z], [-r, r, z], [r, r, z]], dtype=np.float32)


def assert_backend(backend: str, report: dict[str, Any]) -> None:
    if backend == "gpu":
        assert report["backend"].startswith("vulkan:")
    else:
        assert report["backend"] == "cpu"


@pytest.mark.parametrize("backend", BACKENDS)
def test_moving_obstacle_transmits_load_across_layers(backend: str) -> None:
    # At peak the body is still below the outer layer. With no self contact
    # the inner layer would advance to within 1 mm of that layer.
    initial = np.vstack([sheet(0), sheet(0.02)])
    faces = np.vstack([FACES, FACES + 4])
    track = [sheet(z, 0.25) for z in [-0.04, 0.014, 0.014, -0.02]]
    opts = {
        "backend": backend,
        "substeps": 2,
        "cache_substeps": True,
        "projection_passes": 12,
        "clearance": 0.005,
        "self_gap": 0.006,
        "gravity": [0, 0, 0],
        "damping": 0,
    }
    frames, report = kata.cloth_motion(initial, faces, track, FACES, opts)
    assert_backend(backend, report)
    assert report["steps"] == 6
    assert report["sample_every"] == 1
    assert frames.shape == (7, 8, 3)
    np.testing.assert_array_equal(frames[0], initial)
    assert np.isfinite(frames).all()
    assert frames[2, 4:, 2].min() > 0.024
    gaps = frames[:, 4:, 2].min(axis=1) - frames[:, :4, 2].max(axis=1)
    heights = np.interp(np.arange(7), [0, 2, 4, 6], [p[0, 2] for p in track])
    body_gaps = frames[:, :4, 2].min(axis=1) - heights
    assert gaps.min() > 0.0059
    assert body_gaps.min() > 0.0048
    assert 0.0059 < report["self_lower_bound_m"] <= 0.006
    assert 0.0048 < report["body_lower_bound_m"] <= 0.005
    for frame in frames:
        assert not len(native.intersecting_faces(frame, faces, touch=0)["crossing"])
    sampled, info = kata.cloth_motion(initial, faces, track, FACES, {**opts, "cache_substeps": False})
    assert info["sample_every"] == 2
    np.testing.assert_array_equal(sampled, frames[::2])


@pytest.mark.parametrize("backend", BACKENDS)
def test_swept_crossing_edges_with_no_vertex_above_either_face(backend: str) -> None:
    # The two thin triangles cross only in their interiors in projection.
    # Body travel is 40 times the clearance in just one substep.
    cloth = np.array([[-1, 0, 0], [1, 0, 0], [1, 0.01, 0]])
    body = np.array([[0, -1, 0], [0, 1, 0], [0.01, 1, 0]])
    offset = np.array([0, 0, 0.04])
    track = [body - offset, body + offset]
    tri = [[0, 1, 2]]
    opts = {"backend": backend, "clearance": 0.002, "substeps": 1, "gravity": [0, 0, 0]}
    frames, report = kata.cloth_motion(cloth, tri, track, tri, opts)
    assert_backend(backend, report)
    assert frames[1, :, 2].min() >= 0.04199
    assert report["body_lower_bound_m"] > 0.00199
    # Even though the endpoints do not intersect, fixed cloth would tunnel.
    with pytest.raises(kata.KataError, match="unresolved swept contact at substep 1"):
        kata.cloth_motion(cloth, tri, track, tri, {**opts, "pins": [0, 1, 2]})


@pytest.mark.parametrize("backend", BACKENDS)
def test_folded_connected_sheet_stays_separated_at_the_free_edge(backend: str) -> None:
    # A U cross section. The upper lip must be lifted even though the
    # moving body only comes into contact with the lower lip.
    profile = [(0, 0), (0.08, 0), (0.16, 0), (0.16, 0.02), (0.08, 0.02), (0, 0.02)]
    cloth = np.array([[x, y, z] for x, z in profile for y in [-0.04, 0.04]])
    faces = np.vstack([FACES + 2 * i for i in range(len(profile) - 1)])
    obstacle = [sheet(z, 0.03) for z in [-0.02, 0.015]]
    settings = {
        "backend": backend,
        "gravity": [0, 0, 0],
        "substeps": 1,
        "projection_passes": 16,
        "clearance": 0.004,
        "self_gap": 0.005,
        "pins": [4, 5, 6, 7],
    }
    frames, report = kata.cloth_motion(cloth, faces, obstacle, FACES, settings)
    assert_backend(backend, report)
    np.testing.assert_array_equal(frames[-1, 4:8], frames[0, 4:8])
    assert frames[-1, :2, 2].min() > 0.0189
    assert frames[-1, -2:, 2].min() > 0.0239
    assert report["self_lower_bound_m"] > 0.0049
    assert not len(native.intersecting_faces(frames[-1], faces, touch=0)["crossing"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_directed_static_contact_and_reach(backend: str) -> None:
    body = kata.Part(sheet(0, 0.5), FACES)
    c = kata.Character().with_part("body", body)
    cut = {"rest": [0.2, 0.2], "rows": sheet(-0.01).reshape(2, 2, 3).tolist(), "resolution": [7, 7]}
    for reach, expected in [(0.05, 0.002), (0.005, -0.01)]:
        pattern = {
            "panels": {"test": cut},
            "solve": {"backend": backend, "steps": 8, "gravity": [0, 0, 0]},
            "contacts": [{"part": "body", "side": "normal", "reach": reach, "clearance": 0.002}],
        }
        edit = kata.garment_drape(c, "sheet", pattern)
        assert_backend(backend, edit.receipt.to_dict())
        np.testing.assert_allclose(edit.part("sheet").positions[:, 2], expected, atol=1e-6)


def test_motion_requires_valid_samples_and_pins() -> None:
    with pytest.raises(ValueError, match="at least two"):
        kata.cloth_motion(sheet(0), FACES, [sheet(-1)], FACES, {})
    with pytest.raises(ValueError, match="pin outside"):
        kata.cloth_motion(sheet(0), FACES, [sheet(-1)] * 2, FACES, {"pins": [4]})
    with pytest.raises(ValueError, match="substeps"):
        kata.cloth_motion(sheet(0), FACES, [sheet(-1)] * 2, FACES, {"substeps": 0})


@pytest.mark.parametrize("backend", BACKENDS)
def test_passive_swing_clears_the_body_and_lifts_the_outer_skirt(backend: str) -> None:
    track, faces, body, surface, report = cloth_motion.bake(backend)
    assert_backend(backend, report)
    assert track.shape == (97, 360, 3)
    assert report["body_lower_bound_m"] >= 0.003
    assert report["self_lower_bound_m"] >= 0.002
    # Reproduce the passive failure first. Check each backend against
    # independent predicates and physical response through the whole clip.
    assert len(native.intersecting_faces(track[0], faces, body[12], surface, touch=0)["crossing"]) > 0
    pins = track[0, :, 1] == 0
    assert np.all(track[:, pins] == track[0, pins])
    assert (track[48, 180:, 2] - track[0, 180:, 2]).max() > 0.05
    assert np.abs(track[-1] - track[0]).max() < 0.03
    for step, cloth in enumerate(track):
        frame, substep = divmod(step, 4)
        skin = body[frame] if not substep else body[frame] + (body[frame + 1] - body[frame]) * (substep / 4)
        assert not len(native.intersecting_faces(cloth, faces, skin, surface, touch=0)["crossing"])
        assert not len(native.intersecting_faces(cloth, faces, touch=0)["crossing"])
