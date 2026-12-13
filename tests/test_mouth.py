import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

import kata
from kata import mouth
from tests.synthetic import face


def test_fit_sheet_and_replay() -> None:
    prior = mouth.Design(wrap=0.15, lower_roll=0.04)
    d = mouth.fit_front([(40, 53), (90, 51), (140, 54)], source=(91, 50, 125), stroke_px=3, prior=prior)
    assert d.width == 0.8
    assert d.up == d.right == -0.008
    assert d.line == ((0, -0.02), (0.5, 0), (1, -0.03))
    assert d.stroke == 0.03
    assert d.wrap == prior.wrap
    d = mouth.fit_side([(40, 25, 25), (49, 30, 28), (53, 30, 28), (70, 40, 40)], crease_y=51, width_px=100, prior=d)
    assert d.profile == ((-0.19, 0), (-0.02, 0.02), (0.02, 0.02), (0.11, 0))
    assert mouth.Design(**json.loads(json.dumps(asdict(d)))) == d
    p = mouth.shape(face().part("head.face"), d)
    m = mouth.measure(p)
    assert m["width_mm"] == pytest.approx(32)
    assert m["center_mm"] == pytest.approx([-0.32, 1347.68, 60.64], abs=0.001)
    assert m["corners_up_mm"] == pytest.approx([-0.64, -0.96], abs=0.001)


def test_local_shape_preserves_indices_and_distant_geometry() -> None:
    p = face().part("head.face")
    o = mouth.opening(p)
    d = mouth.Design(corners=-0.02, upper_roll=0.06, lower_roll=0.02, rounding=0.7, outline_fade=1)
    q = mouth.shape(p, d)
    assert np.array_equal(p.indices, q.indices)
    assert p.landmarks == q.landmarks
    assert mouth.measure(q)["corners_up_mm"] == pytest.approx([-0.8, -0.8], abs=0.001)
    assert np.array_equal(p.morphs["mouth.aa"].positions, q.morphs["mouth.aa"].positions)
    far = np.abs(p.positions[:, 1] - 1.348) > 0.04
    assert np.array_equal(p.positions[far], q.positions[far])
    widths = q.attributes["_KATA_OUTLINE_WIDTH"]
    assert (widths[far] == 1).all()
    assert (widths[o.ring] == 0).all()
    assert not p.attributes
    # Increasing the upper roll leaves the lower crest in place.
    r = mouth.shape(p, replace(d, upper_roll=0.08))
    higher = r.positions[:, 2] > q.positions[:, 2]
    assert higher.any()
    assert (p.positions[higher, 1] > 1.348).all()


def test_unequal_reversed_and_folded_arcs_without_markers() -> None:
    # One returning edge on the top lip, seven vertices and no skeleton.
    rim = np.array([[-4, 0, 0], [-2, 1, 1], [-2.1, 1, 2], [2, 1, 2], [4, 0, 0], [1, -1, 2], [-2, -1, 1]])
    n = len(rim)
    i = np.arange(n)
    j = (i + 1) % n
    p = kata.Part(np.vstack((rim, rim * [2, 3, 1])) / 1000, np.vstack((np.c_[i, j, i + n], np.c_[i + n, j, j + n])))
    ids = np.roll(i[::-1], 3)
    c = kata.Character().with_part("skin", p)
    q = mouth.build(c, path="skin", ring=ids)
    assert mouth.measure(q.part("skin"), ring=ids)["vertices"] == [5, 4]
    assert not any(mouth.seal(q, path="skin", ring=ids).values())
    strip = q.part("mouth.lining")
    assert strip.weights is None
    assert strip.uvs is not None
    assert np.isfinite(strip.positions).all()
    assert len(strip.indices) == n + 2 * (5 - 3)


def test_touching_and_overlapping_lips_use_surrounding_tissue() -> None:
    p = face().part("head.face")
    o = mouth.opening(p)
    for height in (0, -0.0001):
        xyz = p.positions.copy()
        xyz[o.upper[1:-1], 1] = xyz[o.lower[1:-1], 1] + height
        q = p.replace(positions=xyz)
        assert np.array_equal(mouth.opening(q).upper, o.upper)
        assert mouth.measure(mouth.shape(q))["overlap_mm"] == 0


def test_split_uv_edge_keeps_both_skin_copies_together() -> None:
    p = face().part("head.face")
    o = mouth.opening(p)
    mid = o.upper[len(o.upper) // 2]
    tris = p.indices.copy()
    tri = np.flatnonzero((tris == mid).any(1))[0]
    tris[tri, tris[tri] == mid] = len(p.positions)
    split = kata.Part(np.vstack((p.positions, p.positions[mid])), tris, landmarks=p.landmarks)
    q = mouth.shape(split, mouth.Design(forward=0.08))
    assert np.array_equal(q.positions[mid], q.positions[-1])
    assert not np.array_equal(split.positions[mid], q.positions[mid])


def test_seam_is_exact_after_skinning_save_and_reload(tmp_path: Path) -> None:
    c = face()
    p = c.part("head.face")
    assert p.weights is not None
    w = p.weights.copy()
    w[mouth.opening(p).lower[1:-1], 0] = np.nextafter(np.float32(1), np.float32(0))
    c = c.with_part("head.face", p.replace(weights=w))
    d = mouth.Design(width=0.87, outline_fade=1, wrap=0.14)
    built = mouth.build(c, d)
    assert "mouth.lining" not in c.parts()
    assert not any(mouth.seal(built).values())
    for name in ("first", "second"):
        mouth.build(c, d).save(tmp_path / f"{name}.glb")
    assert (tmp_path / "first.glb").read_bytes() == (tmp_path / "second.glb").read_bytes()
    loaded, _ = kata.load(tmp_path / "first.glb")
    strip = loaded.part("mouth.lining")
    assert strip.source
    assert mouth.Design(**strip.source["params"]["design"]) == d
    assert not any(mouth.seal(loaded).values())
    assert set(strip.morphs) == {"mouth.aa"}
    again = mouth.build(loaded)
    assert [b["part"] for b in again.mapping["expressions"]["mouth.aa"]] == ["head.face", "mouth.lining"]
    torn = loaded.with_part("mouth.lining", strip.replace(indices=strip.indices[:-1]))
    assert mouth.seal(torn)["rest_unpaired"] > 0


def test_custom_material_and_missing_evidence() -> None:
    c = face().with_material("ink", {"doubleSided": True})
    assert mouth.build(c, material="ink").part("mouth.lining").material == "ink"
    with pytest.raises(ValueError, match="with_material"):
        mouth.build(c, material="other")
    p = c.part("head.face")
    with pytest.raises(ValueError, match="ring="):
        mouth.opening(p.replace(landmarks={}))
    with pytest.raises(ValueError, match="cycle"):
        mouth.opening(p, [0, -1])
    with pytest.raises(ValueError, match="increasing"):
        mouth.fit_front([(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="finite"):
        mouth.Design(upper_roll=np.inf)
    with pytest.raises(ValueError, match="clearance"):
        mouth.Design(clearance=-0.01)
    with pytest.raises(ValueError, match="normal_blend"):
        mouth.Design(outline_fade=1.1)
    with pytest.raises(ValueError, match="displacement"):
        mouth.fit_side([(0, 0, 0), (3, 2, 1)], crease_y=1, width_px=80)
    assert mouth.Design(width=0.5).warnings()


def test_crossings_identify_both_triangles_independently_of_contact() -> None:
    face_part = kata.Part([[-2, -1, 0], [2, -1, 0], [0, 1, 0]], [[0, 1, 2]])
    strip = kata.Part([[0, 0, 0], [1, 0, 1], [-1, 0, 1], [0, 0, -1]], [[0, 1, 2], [1, 2, 3]])
    c = kata.Character().with_part("head.face", face_part)
    assert mouth.crossings(c) == {"face": []}
    assert mouth.crossings(c.with_part("mouth.lining", strip)) == {"face": [], "lining": [], "face_lining": [[0, 1]]}


def test_recess_moves_the_existing_assembly_together_and_can_be_disabled() -> None:
    p = kata.Part([[0, 1.35, 0.06], [0.01, 1.35, 0.05], [0, 1.34, 0.04]], [[0, 1, 2]])
    paths = ["mouth.teeth.upper", "mouth.tongue", "mouth.interior"]
    base = face()
    for name in paths:
        base = base.with_part(name, p)
    seated = mouth.build(base)
    keep = mouth.build(base, mouth.Design(clearance=None))
    for name in paths:
        assert np.array_equal(keep.part(name).positions, p.positions)
        assert np.allclose(seated.part(name).positions - p.positions, [0, 0, -0.04 * 0.045])
    assert np.allclose(mouth.recess(seated, 0.045).part(paths[0]).positions, seated.part(paths[0]).positions)


def test_marked_interior_region_and_compatible_material() -> None:
    p = face().part("head.face")
    o = mouth.opening(p)
    # A connected cavity can be isolated by region, with no open boundary in the full mesh.
    cap = np.c_[np.full(len(o.ring) - 2, o.ring[0]), o.ring[1:-1], o.ring[2:]]
    f = np.vstack((p.indices, cap))
    region = np.arange(len(p.indices), len(f))
    p = p.replace(indices=f, regions={"mouth_interior": region})
    assert np.array_equal(mouth.opening(p).ring, o.ring)
    c = face().with_material("mouth.crease", {"doubleSided": True})
    c = c.with_part("head.face", p.replace(material="mouth.crease"))
    after = mouth.build(c)
    assert after.part("mouth.lining").material != "mouth.crease"
    assert after.materials["mouth.crease"] == c.materials["mouth.crease"]
