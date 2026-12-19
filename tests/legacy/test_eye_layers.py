import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import eye_design, face, head_design

FACE = "head.face"
OPTICS = ("cornea", "iris", "pupil", "highlight", "sclera")
FOLLOWERS = ("lid", "lid_shadow", "lashes", "line")


def test_optics_and_lids_share_bindings_with_their_drivers() -> None:
    built = kata.eye_layers(face(), design={"anatomy": None, "lower_wing": 0.03})
    for role in (*OPTICS, *FOLLOWERS):
        layer = built.part(f"eye.{role}")
        assert layer.uvs is not None
        assert layer.weights is not None
        assert layer.joints is not None
        assert np.isfinite(layer.positions).all()
        np.testing.assert_allclose(layer.weights.sum(axis=1), 1, atol=1e-6)
        assert np.min(layer.weights) >= 0
        assert set(layer.regions) == {f"eye.L.{role}", f"eye.R.{role}"}
        if role in OPTICS:
            assert "retract.L" in layer.morphs
            assert "retract.R" in layer.morphs
        else:
            assert {"eye.blink", "eye.look_down", "eye.look_up"}.issubset(layer.morphs)
    for bindings in built.mapping["expressions"].values():
        assert len(bindings) == len({(b["part"], b["morph"]) for b in bindings})
    assert "eye.pupil_small" in built.mapping["expressions"]


def test_both_irises_share_one_front_image() -> None:
    iris = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).part(
        "eye.iris"
    )
    assert iris.uvs is not None
    for xyz, uv in zip(np.split(iris.positions, 2), np.split(iris.uvs, 2), strict=True):
        xy = xyz[:, :2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        unit_disk = 2 * (xy - low) / (high - low) - 1
        np.testing.assert_allclose(uv, 0.5 + unit_disk * [0.48, -0.48], atol=1e-6)


@pytest.mark.gpu
def test_limbus_seals_iris_cornea_and_sclera_even_in_a_side_glance() -> None:
    built = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design={"anatomy": None})
    sclera = built.part("eye.sclera")
    assert sclera.joints is not None
    assert sclera.weights is not None
    assert not sclera.joints[sclera.weights == 0].any()
    iris = built.part("eye.iris")
    center = iris.positions[0]
    cornea = built.part("eye.cornea")
    assert center[2] < built.part("eye.pupil").positions[0, 2] < cornea.positions[0, 2]
    n = len(iris.positions) // 2
    fan = iris.indices[iris.indices[:, 0] == 0]
    steps = len(fan)
    assert center[2] < iris.positions[n - steps : n, 2].mean()
    assert cornea.positions[0, 2] > cornea.positions[n - steps : n, 2].mean()
    for yaw in (0, 15, -15):
        posed = kata.pose(built, kata.eye_gaze(built, yaw=yaw, pitch=8, blink=0.25))
        xyz = kata.evaluate(posed)
        for role in ["eye.iris", "eye.cornea"]:
            np.testing.assert_allclose(xyz[role][n - steps : n], xyz["eye.sclera"][:steps], atol=1e-7)


@pytest.mark.gpu
def test_revise_shared_rig_updates_pose_pivots_and_depth_once() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    built = kata.eye_layers(head, design={"anatomy": None})
    assert kata.face_measure(built)["unclosed"] == []
    assert kata.face_measure(built)["eyes"]["L"]["sclera_band_down"] == 0
    design = {
        "anatomy": None,
        "socket_depth": 0.03,
        "ball_depth": 0.43,
        "lid_follow": {"upper": 0.0},
        "iris_width": 0.55,
    }
    revised = kata.revise(built, FACE, "eye_rig#1", {"design": design})
    fresh = kata.eye_layers(head, design=design)
    assert revised.receipt["orphans"] == 0
    assert kata.face_measure(revised)["eyes"]["L"]["sclera_band_down"] > 0
    np.testing.assert_allclose(kata.world_matrices(revised), kata.world_matrices(fresh), atol=1e-7)
    pose = kata.eye_gaze(fresh, pitch=-15)
    a, b = [kata.evaluate(kata.pose(c, pose)) for c in (revised, fresh)]
    for part, points in a.items():
        np.testing.assert_allclose(points, b[part], atol=1e-7)
    for name, binds in revised.mapping["expressions"].items():
        assert len(binds) == len(fresh.mapping["expressions"][name])


@pytest.mark.parametrize("anatomy", [None, {"lid_radius": 0.86, "iris_slope": [0, 0]}])
@pytest.mark.gpu
def test_bound_structure_rim_drives_density_without_moving_pins_or_losing_lid_edits(
    anatomy: dict[str, object] | None,
) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    ring = head.receipt["rings"]["eye.L"][-1]
    mesh = head.part(FACE)
    points = kata.subd_evaluate(mesh, 1)[0].positions[ring].tolist()
    fit = kata.curve_fit(points, [str(v) for v in ring], closed=True)
    settings = {"marks": {"inner": 0, "outer": len(ring) // 2}, "pins": ["inner", "outer"], "t": fit["t"]}
    bound = kata.curve_bind(head, FACE, "rim.L", ring, fit["curve"], settings=settings)
    built = kata.eye_layers(bound, design={"anatomy": anatomy})
    assert built.receipt["bound_rims"] == {"L": "rim.L"}
    np.testing.assert_array_equal(built.part(FACE).positions[ring], bound.part(FACE).positions[ring])
    lid = built.part("eye.lid")
    xyz = lid.positions.copy()
    xyz[3, 2] += 0.0001
    edited = built.with_part("eye.lid", lid.replace(positions=xyz))
    result = kata.revise(edited, FACE, "rim.L", {"divisions": 2})
    assert not result.receipt["warnings"]
    assert result.receipt["orphans"] == 0
    assert result.receipt["constraints"][FACE + ":rim.L"]["groups"]["pins"]["violated"] == 0
    assert kata.face_measure(result)["unclosed"] == []
    dense = result.part("eye.lid")
    assert len(dense.positions) > len(lid.positions)
    at = np.flatnonzero(dense.point_ids == lid.point_ids[3]).item()
    plain = kata.revise(built, FACE, "rim.L", {"divisions": 2})
    assert np.linalg.norm(dense.positions[at] - plain.part("eye.lid").positions[at]) == pytest.approx(0.0001, rel=0.01)
    arc = built.receipt["curves"]["eye.L.upper"]
    start, end = kata.curve_sample(arc, t=[0, 1])["samples"]
    assert start["point"][0] < end["point"][0]


def test_a_revised_design_keeps_a_hand_edit_on_the_layer() -> None:
    edit = kata.eye_layers(face(), groups=["ink"], design=eye_design())
    ink = edit.part("eye.lashes")
    nudged = edit.with_part("eye.lashes", ink.replace(positions=ink.positions + 0.0001))
    names = [row["step"] for row in kata.recipe(nudged, "eye.lashes")["steps"]]
    assert len(names) == 2
    assert kata.recipe(nudged, "eye.lashes")["steps"][0]["reads"] == ["head.face"]
    revised = kata.revise(nudged, "eye.lashes", names[0], {"design": {"liner": 0.05}})
    plain = kata.eye_layers(face(), groups=["ink"], design=eye_design({"liner": 0.05})).part("eye.lashes")
    # An edit moves in each point's local frame, so the length of its offset is what survives a changed shape.
    offset = np.linalg.norm(revised.part("eye.lashes").positions - plain.positions, axis=1)
    np.testing.assert_allclose(offset, 0.0001 * np.sqrt(3), rtol=0.02)


def test_a_group_leaves_the_other_layers_alone() -> None:
    base = kata.eye_layers(face(), design=eye_design())
    optics = kata.eye_layers(base, groups=["optics"], design={"glints": []})
    assert "eye.highlight" not in optics.parts()
    np.testing.assert_array_equal(optics.part("eye.lid").positions, base.part("eye.lid").positions)


def test_regenerating_layers_keeps_offsets_once_and_names_replaced_materials() -> None:
    path = "eye.iris"
    name = "eyes.iris"
    base = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).value
    iris = base.part(path)
    points = iris.positions.copy()
    points[0, 2] += 0.0001
    paint = base.materials[name]
    paint["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 0.0, 0.0, 1.0]
    hand = base.with_part(path, iris.replace(positions=points)).with_material(name, paint)

    rebuilt = kata.eye_layers(hand, groups=["optics"])
    np.testing.assert_array_equal(rebuilt.part(path).positions, points)
    assert rebuilt.materials[name] != paint
    assert any(name in loss for loss in rebuilt.receipt.losses)
    again = kata.eye_layers(rebuilt)
    np.testing.assert_array_equal(again.part(path).positions, points)
    assert not again.receipt.losses
    removed = kata.eye_layers(again, groups=["optics"], design={"glints": []})
    assert any("eye.highlight" in loss for loss in removed.receipt.losses)


def test_requested_material_is_not_a_loss() -> None:
    base = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).value
    paint = base.materials["eyes.iris"]
    paint["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 0.0, 0.0, 1.0]
    result = kata.eye_layers(base.with_material("red", paint), materials={"iris": "red"})
    assert result.materials["eyes.iris"] == paint
    assert not result.receipt.losses


def test_only_an_edited_highlight_reports_removed_edits() -> None:
    base = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).value
    highlight = base.part("eye.highlight")
    hand = base.with_part("eye.highlight", highlight.replace(positions=highlight.positions + 0.0001))
    for model, edited in ((base, False), (hand, True)):
        removed = kata.eye_layers(model, design={"glints": []})
        loss = next(item for item in removed.receipt.losses if "eye.highlight" in item)
        assert ("edits" in loss) == edited


def test_bad_input_is_named() -> None:
    with pytest.raises(ValueError, match="iris_width"):
        kata.eye_layers(face(), design=eye_design({"iris_width": -1}))
    base = face()
    head = base.part("head.face")
    marks = {k: v for k, v in head.landmarks.items() if k != "eye.L.outer"}
    with pytest.raises(ValueError, match=r"eye\.L\.outer"):
        kata.eye_layers(base.with_part("head.face", head.replace(landmarks=marks)), design=eye_design())


@pytest.mark.gpu
def test_half_closure_replaces_the_previous_face_binding() -> None:
    built = kata.eye_layers(face(), design=eye_design())
    half = kata.pose(built, {"name": "half", "expressions": {"eye.half": 1}})
    mixed = kata.pose(built, kata.eye_gaze(built, blink=0.5))
    expected = kata.evaluate(mixed)
    for path, points in kata.evaluate(half).items():
        np.testing.assert_allclose(points, expected[path], atol=1e-7)


@pytest.mark.gpu
def test_new_head_bone_moves_the_skin_and_lids_together() -> None:
    built = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design())
    posed = kata.pose(built, {"name": "turn", "bones": {"head": {"axis": [0, 1, 0], "degrees": 35}}})
    xyz = kata.evaluate(posed)
    assert not np.allclose(xyz[FACE], built.part(FACE).positions)
    for curve in ["eye.L.upper", "eye.R.lower"]:
        arc = built.receipt["curves"][curve]
        key = int(arc["order"][0])
        index = np.flatnonzero(built.part(FACE).point_ids == key).item()
        assert np.linalg.norm(xyz["eye.lid"] - xyz[FACE][index], axis=1).min() < 1e-7


def test_invalid_optical_frame_names_the_dimension() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    for name, invalid in [
        ("toe_out", 90),
        ("ball_depth", 0.01),
        ("ball_flatten", 1.01),
    ]:
        with pytest.raises(ValueError, match=name):
            kata.eye_rig(head, design={"anatomy": None, name: invalid})


def test_installing_a_rig_on_a_replacement_head_moves_the_existing_layers_once() -> None:
    old = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).value
    design = kata.eye_rig(old).receipt["design"]
    new = kata.head_surface(old.without_part(FACE), FACE, design=head_design({"controls": {"eye.width": 44}}))
    first = kata.eye_rig(new, design=design)
    again = kata.eye_rig(first, design={})
    for path in ("eye.iris", "eye.lid", "brow"):
        assert not np.array_equal(first.part(path).positions, old.part(path).positions)
        np.testing.assert_array_equal(first.part(path).positions, again.part(path).positions)
        assert f"{path}:eye_layers#0" in first.receipt["scope"]["rebuilt"]
