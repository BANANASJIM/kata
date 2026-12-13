import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

import kata
from kata import eyes
from tests.synthetic import face


def test_fit_normalizes_both_sides_without_mirroring_light() -> None:
    prior = eyes.Design(iris_depth=0.13)
    for sign in (-1, 1):
        x = 100 + sign * 50
        center = 100 - sign * 5
        design = eyes.fit_front(
            [(200 - x, 50), (100, 21), (x, 49)],
            [(200 - x, 50), (95, 76), (x, 49)],
            iris=(70, 20, 130, 80),
            pupil=(center - 6, 39, center + 6, 57),
            glints=[(center - 18, 44, center - 12, 48)],
            prior=prior,
        )
        assert design.iris_depth == prior.iris_depth
        assert design.iris_out == pytest.approx(-0.05)
        assert design.iris_up == pytest.approx(0.005)
        assert design.iris_width == design.iris_height == 0.6
        assert design.pupil_height == 0.18
        assert design.glints[0].x == -0.5
        assert eyes.Design.from_dict(json.loads(json.dumps(asdict(design)))) == design


def test_solo_geometry_supports_unequal_arcs_and_signed_sag() -> None:
    top = np.array([[0, 0, 0], [0.012, 0.01, 0], [0.03, 0, 0]])
    lower = np.array([[0, 0, 0], [0.01, -0.008, 0], [0.02, -0.008, 0], [0.03, 0, 0]])
    for side, sign in (("L", 1), ("R", -1)):
        scale = [sign, 1, 1]
        parts = eyes.generate(top * scale, lower * scale, eyes.Design(concavity=-0.02), side=side)
        assert np.allclose(parts["lid"].positions[:3], top * scale)
        iris = parts["iris"]
        assert iris.normals is not None
        assert np.all(iris.normals[:, 2] > 0)
        assert np.ptp(iris.positions[:, 2]) == pytest.approx(0.02 * 0.03)
        assert iris.positions[0, 2] > iris.positions[-1, 2]
        assert parts["pupil"].positions[0, 2] > iris.positions[0, 2]
        for mesh in parts.values():
            assert mesh.uvs is not None
            assert np.isfinite(mesh.uvs).all()
            assert np.isfinite(mesh.positions).all()
            assert mesh.indices.max() < len(mesh.positions)


def test_build_preserves_input_and_round_trips_controls(tmp_path: Path) -> None:
    base = face()
    design = eyes.Design(glints=(eyes.Glint(), eyes.Glint(0.55, -0.4, 0.04, 0.05)))
    built = eyes.build(base, design)
    assert "eye.pupil" not in base.parts()
    assert "eye.pupil" in built.parts()
    assert not built.relations.get("rigid_attachments")
    assert np.array_equal(base.part("head.face").positions, built.part("head.face").positions)
    assert not kata.face_measure(built)["unclosed"]
    for role in ("sclera", "lid", "lid_shadow", "line", "lashes"):
        part = built.part("eye." + role)
        assert "eye.blink" in part.morphs
        assert part.weights is not None
        assert np.allclose(part.weights.sum(1), 1)
    built.save(tmp_path / "one.glb")
    eyes.build(base, design).save(tmp_path / "two.glb")
    assert (tmp_path / "one.glb").read_bytes() == (tmp_path / "two.glb").read_bytes()
    disk, _ = kata.load(tmp_path / "one.glb")
    source = disk.part("eye.iris").source
    assert source
    assert eyes.Design.from_dict(source["params"]["design"]) == design
    for data in eyes.measure(disk).values():
        for name in ("iris_depth", "iris_width", "iris_height", "iris_out", "iris_up"):
            assert data[name] == pytest.approx(getattr(design, name), abs=2e-6)
    assert disk.mapping == built.mapping
    assert disk.part("eye.pupil").material == "eyes.pupil"


def test_optics_alone_keeps_hand_edits_and_binds() -> None:
    base = eyes.build(face())
    ink = base.part("eye.lashes")
    base = base.with_part("eye.lashes", ink.replace(positions=ink.positions + 0.0001))
    base = base.with_material("violet", {"pbrMetallicRoughness": {"baseColorFactor": [0.4, 0.1, 0.6, 1]}})
    new = eyes.build(base, eyes.Design(glints=(), outer_depth=0.05), groups=["optics"], materials={"iris": "violet"})
    assert "eye.highlight" not in new.parts()
    assert new.materials["eyes.iris"]["pbrMetallicRoughness"] == base.materials["violet"]["pbrMetallicRoughness"]
    for key in ("head.face", "eye.lashes", "eye.sclera"):
        assert np.array_equal(base.part(key).positions, new.part(key).positions)
    assert not kata.face_measure(new)["unclosed"]
    assert not any(b["part"] == "eye.highlight" for binds in new.mapping["expressions"].values() for b in binds)


def test_corners_alone_recover_the_boundary_and_drive_a_local_field() -> None:
    base = face()
    part = base.part("head.face")
    design = eyes.Design(outer_depth=0.033)
    field = eyes.socket_field(base, design)
    preview = kata.deform_displace(base, part.positions, field=field, path="head.face")
    after = eyes.build(base, design)
    assert np.allclose(preview, after.part("head.face").positions)
    assert eyes.measure(after)["L"]["corner_recess"] == pytest.approx(0.033, abs=0.002)
    assert not kata.face_measure(after)["unclosed"]
    marks = {k: v for k, v in part.landmarks.items() if k.endswith(("inner", "outer"))}
    sparse = eyes.build(base.with_part("head.face", part.replace(landmarks=marks)))
    assert np.array_equal(sparse.part("eye.lid").positions, eyes.build(base).part("eye.lid").positions)


def test_radius_changes_travel_without_moving_rest() -> None:
    built = eyes.build(face())
    wide = eyes.with_radius(built, 1.1)
    assert np.isclose(eyes.measure(wide)["R"]["radius"], 1.1)
    rest = kata.evaluate(wide)
    for path, original in kata.evaluate(built).items():
        assert np.allclose(rest[path], original, atol=1e-6)
    for ch in (built, wide):
        posed, _ = kata.pose(ch, eyes.gaze(ch, 8))
        moved = kata.evaluate(posed)
        assert np.allclose(moved["eye.sclera"], rest["eye.sclera"], atol=1e-6)
        assert (moved["eye.pupil"][:, 0] - rest["eye.pupil"][:, 0]).min() > 0
    pupil, _ = kata.pose(wide, {"name": "constrict", "expressions": {"eye.pupil_small": 1}})
    assert np.ptp(kata.evaluate(pupil)["eye.pupil"][:, 1]) == pytest.approx(
        np.ptp(rest["eye.pupil"][:, 1]) * 0.55, abs=1e-6
    )


def test_lid_correctives_and_visible_closure() -> None:
    ch = eyes.build(face(), eyes.Design(blink_arc=0.01, lower_lift=0.012))
    assert eyes.gaze(ch, blink=0.5)["expressions"]["eye.blink_arc"] == 1
    assert "eye.lower_lift" in eyes.gaze(ch, pitch=8)["expressions"]
    assert eyes.gaze(ch, pitch=8, blink=1)["expressions"] == {"eye.blink": 1}
    assert any(
        b["part"] == "eye.lashes" and b["morph"] == "eye.blink_arc" for b in ch.mapping["expressions"]["eye.half"]
    )
    for blink in (0, 1):
        render = kata.render(
            ch,
            "front",
            pose=eyes.gaze(ch, blink=blink),
            at=ch.part("eye.iris").positions.mean(0).tolist(),
            radius=0.076,
            size=(512, 512),
            channels=["id"],
        )
        counts = eyes.visible_pixels(ch, render)
        for side, stats in eyes.projection(ch, render).items():
            assert stats["iris_px"] == sum(counts[f"eye.{side}.{role}"] for role in ("iris", "pupil", "highlight"))
            if blink:
                assert stats["iris_px"] == stats["sclera_px"] == 0
                assert stats["upper_white_px"] is None
            else:
                assert stats["iris_px"]
                assert stats["width_px"]


def test_projection_reads_sided_parts_with_custom_subregions() -> None:
    built = eyes.build(face(), eyes.Design(glints=()))
    iris = built.part("eye.iris")
    ch = built.without_part("eye.iris").without_part("eye.pupil")
    for side in ("L", "R"):
        path = f"eye.{side}.iris"
        indices = iris.indices[iris.regions[path]]
        part = iris.replace(indices=indices, regions={"detail": np.arange(len(indices))}, landmarks={})
        ch = ch.with_part(path, part)
    render = kata.render(ch, "front", at=iris.positions.mean(0).tolist(), radius=0.076, channels=["id"])
    visible = eyes.projection(ch, render)
    assert all(data["iris_px"] for data in visible.values())
    assert eyes.visible_pixels(ch, render)["detail"] == sum(data["iris_px"] or 0 for data in visible.values())


def test_structural_errors_and_visual_warnings() -> None:
    with pytest.raises(ValueError, match=r"head\.face landmark"):
        eyes.build(face().with_part("head.face", face().part("head.face").replace(landmarks={})))
    with pytest.raises(ValueError, match="iris_width"):
        eyes.Design(iris_width=0)
    with pytest.raises(ValueError, match="two finite"):
        eyes.generate([], [])
    with pytest.raises(ValueError, match="lid"):
        eyes.fit_front([], [])
    with pytest.raises(ValueError, match="eye groups"):
        eyes.build(face(), groups=["lashes"])
    design = replace(eyes.Design(), iris_depth=0.4)
    assert "sclera" in design.warnings()[0]
    assert eyes.build(face(), design).part("eye.iris")
