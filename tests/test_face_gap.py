"""Analytic shells only. The same tests run without a local reference library."""

import json
from pathlib import Path

import numpy as np
import pytest

import kata
from kata import face_gap
from kata.face_gap._surface import _bands
from tests.test_anatomy import ORIGIN, SCALE, face


@pytest.fixture(scope="module")
def reference() -> face_gap.Face:
    return face_gap.sample(face())


def test_identical_and_unobserved(reference: face_gap.Face) -> None:
    gap = face_gap.compare(reference, reference)
    for metric in ("z", "normal", "ripple", "turn"):
        assert gap.report["regions"]["face"][metric]["mae"] == 0
        assert not gap.report["hotspots"][metric]
    assert gap.at(0.3, 1)["delta"]["z"] is None  # open eye
    assert gap.at(0.3, 1)["candidate"]["anchor"] is None
    profile = gap.report["curves"]["profile"]
    cut = profile["t"].index(0.34)
    assert profile["delta"][cut] is None  # open mouth
    assert profile["slope_deg"]["candidate"][cut - 2] is None
    assert profile["delta"][profile["t"].index(0.7)] == 0
    assert gap.report["openings"]["mouth"]["candidate"]["centre_y"] == pytest.approx(34, abs=0.001)
    with pytest.raises(ValueError, match="Outside"):
        gap.at(0.3, 2)
    with pytest.raises(ValueError, match="eye openings"):
        face_gap.sample(face(open_holes=False))


def test_invariant_to_scale_translation_and_authored_normals(reference: face_gap.Face) -> None:
    c = face(morphs=False)
    p = c.part("head.face")
    scaled = p.replace(positions=p.positions * 2 - [0, 2, 0], normals=np.tile([1.0, 0, 0], (len(p.positions), 1)))
    changed = face_gap.sample(c.with_part("head.face", scaled))
    gap = face_gap.compare(changed, reference)
    assert changed.anatomy["scale"]["e"] == pytest.approx(2 * SCALE, abs=1e-6)
    for metric in ("z", "normal", "ripple", "turn"):
        assert gap.report["regions"]["face"][metric]["mae"] < 1e-5
    assert gap.report["landmarks"]["nose.tip"]["delta"] == pytest.approx([0, 0, 0], abs=1e-5)


def _bump(size: float) -> kata.Character:
    c = face()
    p = c.part("head.face")
    pts = p.positions.copy()
    x, t, _ = ((pts - ORIGIN) / SCALE).T
    pts[:, 2] += size * SCALE * np.clip(2 - np.hypot(x - 0.34, t - 0.58) / 0.065, 0, 1)
    return c.with_part("head.face", p.replace(positions=pts))


def test_signed_depth_anchor_and_paired_progress(reference: face_gap.Face, tmp_path: Path) -> None:
    previous = face_gap.sample(_bump(-0.04))
    edited = _bump(0.02)
    gap = face_gap.compare(face_gap.sample(edited), reference, before=previous)
    probe = gap.at(0.34, 0.58)
    assert probe["delta"]["z"] == pytest.approx(2, abs=0.001)
    assert probe["before"]["z"] - probe["reference"]["z"] == pytest.approx(-4, abs=0.001)
    assert gap.report["regions"]["cheek.L"]["z"]["change_mae"] < 0
    assert gap.report["regions"]["cheek.R"]["z"]["mae"] == 0
    assert gap.report["hotspots"]["z"][0]["patch_delta"] == pytest.approx(2, abs=0.001)
    anchor = probe["candidate"]["anchor"]
    p = edited.part(anchor["part"])
    assert np.array(anchor["barycentric"]) @ p.positions[p.indices[anchor["face"]]] == pytest.approx(
        anchor["position"], abs=1e-6
    )
    gap.write(tmp_path, title="A & <B>")
    assert json.loads((tmp_path / "gap.json").read_text())["regions"] == gap.report["regions"]
    for name in ("clay", "lines-L", "lines-R", "overview", "locate", "change"):
        svg = (tmp_path / f"{name}.svg").read_text()
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")
        assert "A &amp; &lt;B&gt;" in svg


@pytest.mark.parametrize("caged", [False, True])
def test_island_keeps_original_face_indices(reference: face_gap.Face, *, caged: bool) -> None:
    part = face().part("head.face")
    other = np.array([[-1, -1, -1], [0, -1, -1], [0, 0, -1]])
    positions = np.vstack((part.positions, other))
    indices = np.vstack([len(part.positions) + np.arange(3), part.indices])
    mesh = kata.Part(positions, indices)
    if caged:
        sizes = [3] + [4] * (len(part.indices) // 2)
        mesh = mesh.replace(polygon_sizes=sizes, point_ids=np.arange(len(positions)))
    imported = kata.Character().with_part("skin", mesh)
    skin = face_gap.sample(imported, parts=["skin"], largest=True)
    if caged:
        np.testing.assert_array_equal(imported.part("skin").polygon_sizes, sizes)
    assert len(skin.source_faces["skin"]) == len(part.indices)
    probe = face_gap.compare(skin, reference).at(0.35, 0.6)
    assert probe["candidate"]["anchor"]["face"] == probe["reference"]["anchor"]["face"] + 1
    anchor = probe["candidate"]["anchor"]
    assert anchor["part"] == "skin"
    frame = kata.render(imported, "front", size=(64, 64), backend="cpu")
    sample = kata.explain(frame, sample=anchor)["sample"]
    assert sample["face_id"] == int(mesh.face_ids[sample["polygon"]])
    assert sample["bind_point"] == pytest.approx(anchor["position"], abs=1e-6)


def test_even_turn_wobble_and_flattening() -> None:
    # An arc turning one degree per pixel. Add a short alternating deviation,
    # then erase all structure. Only the arc is both smooth and strongly shaped.
    y, x = np.indices((120, 120))
    phase = np.radians(x - 60)

    def bands(a: np.ndarray) -> tuple[float, float]:
        n = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], axis=-1)
        _, ripple, turn = _bands(n, y >= 0)
        return float(ripple[60, 60, 1]), float(turn[60, 60, 1])

    arc = bands(phase)
    waves = bands(phase + 0.12 * np.cos(np.pi * (x - 60) / 8))
    flat = bands(phase * 0)
    assert arc == pytest.approx((0, 24), abs=1e-6)
    assert waves[0] > 5
    assert waves[1] == pytest.approx(24, abs=1)
    assert flat == pytest.approx((0, 0), abs=1e-6)


def test_change_never_scores_a_missing_patch_as_flat(reference: face_gap.Face) -> None:
    c = face()
    p = c.part("head.face")
    points = (p.positions - ORIGIN) / SCALE
    centres = points[p.indices].mean(axis=1)
    keep = np.hypot(centres[:, 0] - 0.34, centres[:, 1] - 0.58) > 0.045
    cut = face_gap.sample(c.with_part("head.face", p.replace(indices=p.indices[keep])))
    gap = face_gap.compare(cut, reference, before=reference)
    stats = gap.report["regions"]["cheek.L"]
    assert stats["lost_rays"] > 100
    assert stats["gained_rays"] == 0
    assert stats["z"]["samples"] == stats["valid_pixels"]["candidate"]
    assert gap.at(0.34, 0.58)["before"]["z"] is None
    assert gap.at(0.34, 0.58)["candidate"]["anchor"] is None
