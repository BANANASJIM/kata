import json
from pathlib import Path

import numpy as np
import pytest
from examples import eyes

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.synthetic import eye_design, face, head_design

FACE = "head.face"
ANATOMY = {
    "lid_radius": 1.2,
    "lid_pitch": 0,
    "corner_forward": 0,
    "lid_flare": 0,
    "iris_flatten": 0,
    "iris_side_wrap": [0, 0],
    "iris_slope": [-0.2, 0.04],
    "pivot": [-0.04, 0.02, -0.72],
}


def test_new_eyes_share_the_example_geometry_and_keep_unpainted_layers() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    plain = kata.eye_layers(head, design=eye_design())
    example = eyes.build(style)
    rig = kata.eye_rig(head, design=eye_design())
    for name in (FACE, "eye.sclera", "eye.lid", "eye.iris", "eye.pupil", "eye.cornea"):
        np.testing.assert_array_equal(plain.part(name).positions, example.part(name).positions)
    assert {"eye.highlight", "eye.lid_shadow"}.issubset(plain.parts())
    for name in ("eyes.lashes", "eyes.line"):
        np.testing.assert_allclose(plain.materials[name]["toon"]["channels"]["shade"]["baseTint"], style["ink_shade"])
    assert rig.receipt["design"] == plain.receipt["resolved"]["design"]
    assert set(style["design"]) == {"glints", "lid_shadow"}
    fit = kata.eye_fit([(0, 0), (50, -20), (100, 0)], [(0, 0), (50, 20), (100, 0)], prior=eye_design())
    assert fit["design"]["anatomy"] == eye_design()["anatomy"]
    patch = {"anatomy": {"iris_flatten": 0.5}}
    changed = kata.eye_rig(plain, design=patch)
    fresh = kata.eye_layers(head, design=eye_design(patch))
    np.testing.assert_array_equal(changed.part("eye.iris").positions, fresh.part("eye.iris").positions)


def test_a_fit_on_the_moving_white_preset_keeps_it_through_saving(tmp_path: Path) -> None:
    moving = kata.data("eye_presets")["eyes/moving"]["design"]
    fit = kata.eye_fit([(0, 0), (50, -20), (100, 0)], [(0, 0), (50, 20), (100, 0)], prior=moving)
    design = fit["design"]
    assert design["anatomy"] is None
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    built = kata.eye_layers(head, design=design)
    path = tmp_path / "moving.glb"
    built.save(path)
    loaded, _ = kata.load(path)
    revised = kata.eye_rig(loaded, design={"iris_width": 0.58})
    assert "retract.L" in revised.part("eye.sclera").morphs
    direct = kata.eye_layers(head, design={**design, "iris_width": 0.58, "anatomy": None})
    for name in ("eye.sclera", "eye.iris", "eye.lid"):
        np.testing.assert_array_equal(revised.part(name).positions, direct.part(name).positions)


@pytest.mark.parametrize("fixed", [True, False])
def test_replaced_face_keeps_the_layer_construction_on_replay(tmp_path: Path, *, fixed: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    original = kata.eye_layers(head, design=eye_design() if fixed else {"anatomy": None})
    detached = kata.head_surface(original, FACE, design=head_design())
    path = tmp_path / "replaced.glb"
    detached.save(path)
    loaded, _ = kata.load(path)
    edited = kata.revise(loaded, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 44}}})
    with pytest.raises(ValueError, match="eye_presets"):
        kata.eye_layers(loaded)
    design = original.receipt["resolved"]["design"]
    rebuilt = kata.eye_layers(loaded, design=design)
    for model in (edited, rebuilt, kata.eye_rig(loaded, design={**design, "iris_width": 0.5})):
        assert model.receipt["orphans"] == 0
        assert ("retract.L" in model.part("eye.sclera").morphs) != fixed
        np.testing.assert_array_equal(model.part("eye.sclera").indices, original.part("eye.sclera").indices)
    assert (rebuilt.receipt["resolved"]["design"]["anatomy"] is not None) == fixed
    np.testing.assert_array_equal(rebuilt.part("eye.iris").positions, original.part("eye.iris").positions)


def test_lid_material_tracks_construction_and_respects_paint() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    fixed = kata.eye_layers(head, design=eye_design())
    moving = kata.eye_rig(fixed, design={"anatomy": None})
    pink = kata.eye_layers(head, design={"anatomy": None}).materials["eyes.lid"]
    assert moving.materials["eyes.lid"] == pink != fixed.materials["eyes.lid"]
    design = {"anatomy": fixed.receipt["resolved"]["design"]["anatomy"]}
    assert kata.eye_rig(moving, design=design).materials["eyes.lid"] == fixed.materials["eyes.lid"]
    old = fixed.with_material("eyes.lid", pink)
    assert kata.eye_layers(old).materials["eyes.lid"] == pink
    painted = moving.with_material("eyes.lid", moving.materials["eyes.iris"])
    assert kata.eye_rig(painted, design=design).materials["eyes.lid"] == painted.materials["eyes.lid"]


def test_iris_behind_the_white_is_reported_on_build_and_replay() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    patch = {"iris_recess": 0.03}
    deep = kata.eye_layers(head, design=eye_design(patch))
    plain = kata.eye_layers(head, design=eye_design())
    for model in (deep, kata.eye_rig(plain, design=patch), kata.eye_layers(plain, groups=["optics"], design=patch)):
        assert any("pupil" in w and "sclera_depth" in w for w in model.receipt["warnings"])
    assert not kata.eye_rig(deep, design={"sclera_depth": 0.12}).receipt["warnings"]
    moving = kata.eye_layers(head, design={"anatomy": None})
    with pytest.raises(ValueError, match=r"switching.*eye_rig"):
        kata.eye_rig(moving, design={"anatomy": {"iris_flatten": 1}})


@pytest.mark.gpu
def test_iris_sides_turn_back_without_bending_the_pupil_or_shifting_the_gaze() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    curved = kata.eye_layers(head, design=eye_design())
    flat = kata.eye_rig(curved, design={"anatomy": {"iris_side_wrap": [0, 0]}})
    for name in ("eye.pupil", "eye.sclera", "eye.lid"):
        np.testing.assert_array_equal(curved.part(name).positions, flat.part(name).positions)
    np.testing.assert_allclose(kata.world_matrices(curved), kata.world_matrices(flat), atol=1e-7)
    for yaw in (-15, 0, 15):
        pose = kata.evaluate(kata.pose(curved, kata.eye_gaze(curved, yaw=yaw)))
        for points in np.split(pose["eye.iris"], 2):
            # Looking along the horizontal tangent is the thinnest view of the artwork.
            x, y, z = points.T
            slope = np.linalg.lstsq(np.c_[x, y, np.ones_like(x)], z, rcond=None)[0]
            depth = z - slope[0] * x - slope[1] * y
            mid = np.abs(y - y[0]) < 0.03 * np.ptp(y)
            assert np.ptp(depth[mid]) > 0.05 * np.ptp(x)
            assert depth[0] < depth[mid].max()


def test_iris_tilt_changes_only_optical_depth_and_mirrors_toward_the_temples() -> None:
    base = kata.eye_layers(face(), design={"anatomy": ANATOMY})
    tilted = kata.eye_rig(base, design={"anatomy": {"iris_slope": [0.1, -0.06]}})
    np.testing.assert_array_equal(kata.world_matrices(base), kata.world_matrices(tilted))
    for name in [FACE, "eye.lid", "eye.lashes", "eye.sclera"]:
        np.testing.assert_array_equal(base.part(name).positions, tilted.part(name).positions)
    for name in ["eye.iris", "eye.cornea", "eye.pupil", "eye.highlight"]:
        a, b = (c.part(name).positions for c in (base, tilted))
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        center = base.part("eye.iris").positions[0]
        expected = 0.3 * (np.abs(a[:, 0]) - center[0]) - 0.1 * (a[:, 1] - center[1])
        np.testing.assert_allclose(b[:, 2] - a[:, 2], expected, atol=1e-7)


@pytest.mark.gpu
def test_depth_and_pivot_are_independent_through_blink_and_gaze() -> None:
    base = kata.eye_layers(face(), design={"anatomy": ANATOMY})
    recessed = kata.eye_rig(base, design={"sclera_depth": 0.4})
    pivot = kata.eye_rig(base, design={"anatomy": {"pivot": [0, 0, -0.5]}})
    np.testing.assert_array_equal(kata.world_matrices(base), kata.world_matrices(recessed))
    assert not np.allclose(kata.world_matrices(base), kata.world_matrices(pivot))
    for name in base.parts():
        np.testing.assert_array_equal(base.part(name).positions, pivot.part(name).positions)
    gaze = kata.eye_gaze(base, yaw=15, pitch=-9, blink=0.5)
    a, b, c = [kata.evaluate(kata.pose(model, gaze)) for model in (base, recessed, pivot)]
    for name in a:
        if name == "eye.lid":
            assert b[name][:, 2].min() < a[name][:, 2].min()
        elif name == "eye.sclera":
            assert b[name][0, 2] < a[name][0, 2]
        else:
            np.testing.assert_allclose(a[name], b[name], atol=1e-7)
    for name in [FACE, "eye.lid", "eye.lashes", "eye.sclera"]:
        np.testing.assert_allclose(a[name], c[name], atol=1e-7)
    assert not np.allclose(a["eye.iris"], c["eye.iris"])


@pytest.mark.gpu
def test_example_replays_with_paint_meeting_corners_and_a_turning_lash(tmp_path: Path) -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    path = tmp_path / "eyes.glb"
    eyes.build(style).save(path)
    saved, _ = kata.load(path)
    built = kata.eye_rig(saved, design={"anatomy": {"lid_radius": 1.1}})
    assert built.receipt["orphans"] == 0
    assert saved.images == built.images
    assert saved.materials == built.materials
    for name in ("lashes", "line"):
        np.testing.assert_allclose(built.materials[name]["toon"]["channels"]["shade"]["baseTint"], style["ink_shade"])
    mat = built.materials["eyes.iris"]
    channels = mat["toon"]["channels"]
    assert mat["pbrMetallicRoughness"]["baseColorTexture"]["image"] == "iris"
    assert channels["iris_height"]["texture"]["image"] == "iris.height"
    assert channels["eye.highlight"]["texture"]["image"] == "iris.shine"
    assert {"iris", "white", "waterline", "iris.height", "iris.shine"} <= built.images.keys()
    assert not np.allclose(saved.part("eye.lid").positions, built.part("eye.lid").positions)
    half = kata.evaluate(kata.pose(built, {"name": "half", "expressions": {"eye.half": 1}}))
    mixed = kata.evaluate(kata.pose(built, kata.eye_gaze(built, blink=0.5)))
    closed = kata.evaluate(kata.pose(built, kata.eye_gaze(built, yaw=15, blink=1)))
    for name in half:
        np.testing.assert_allclose(half[name], mixed[name], atol=1e-7)
    lids = closed["eye.lid"].reshape(2, 3, -1, 3)
    corner = lids.shape[2] // 2
    np.testing.assert_allclose(lids[:, :, 1:corner], lids[:, :, :corner:-1], atol=1e-7)
    for pose in (mixed, closed):
        for side in "LR":
            lashes = pose[f"eye.{side}.lashes"].reshape(2, -1, 3)
            liner = pose[f"eye.{side}.line"].reshape(2, -1, 3)
            np.testing.assert_allclose(lashes[:, [0, -1]], liner[::-1, [0, -1]], atol=1e-7)
    for side in "LR":
        name = f"eye.{side}.lashes"
        edge, root = np.split(built.part(name).positions, 2)
        tip, base = np.split(closed[name], 2)
        assert not np.allclose(tip - base, edge - root)
        np.testing.assert_allclose(np.linalg.norm(tip - base, axis=1), np.linalg.norm(edge - root, axis=1), atol=1e-7)


@pytest.mark.gpu
def test_lid_flare_opens_an_oblique_sightline_and_folds_on_each_blink() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    straight = kata.eye_rig(head, design={"anatomy": {"lid_flare": 0}})
    for part in (FACE, "eye.sclera", "eye.iris"):
        np.testing.assert_array_equal(head.part(part).positions, straight.part(part).positions)
    opened, baseline = [c.part("eye.lid").positions.reshape(2, 3, -1, 3) for c in (head, straight)]
    corner = opened.shape[2] // 2
    np.testing.assert_array_equal(opened[:, :2], baseline[:, :2])
    np.testing.assert_array_equal(opened[:, 2, [0, corner]], baseline[:, 2, [0, corner]])
    # Near the nose the return used to project across the iris in profile.
    # The back now rises away from the opening faster than it recedes.
    offset = opened[:, 2] - opened[:, 1]
    inner = slice(corner // 4, corner // 2)
    assert np.all(offset[:, inner, 1] > -offset[:, inner, 2])
    assert np.all(offset[:, corner + 1 :, 1] < 0)
    closed = kata.evaluate(kata.pose(straight, kata.eye_gaze(straight, blink=1)))["eye.lid"].reshape(opened.shape)
    for i, side in enumerate("LR"):
        wink = kata.evaluate(kata.pose(head, {"name": "wink", "expressions": {f"eye.blink.{side}": 1}}))
        rows = wink["eye.lid"].reshape(opened.shape)
        np.testing.assert_allclose(rows[i], closed[i], atol=1e-7)
        np.testing.assert_allclose(rows[1 - i], opened[1 - i], atol=1e-7)


def test_a_custom_wink_folds_the_wall_only_on_the_moving_side() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    face_part = head.part(FACE)
    # Raise the closed seam, keeping both halves of the left rim together.
    blink = face_part.morphs["eye.blink.L"].positions.copy()
    blink[face_part.positions[:, 0] > 0, 1] += 0.001
    changed = face_part.replace(morphs={**face_part.morphs, "smile": kata.Morph(blink)})
    rebuilt = kata.eye_layers(head.with_part(FACE, changed), groups=["socket"])
    strokes = rebuilt.part("eye.L.lashes")
    assert strokes.material == head.part("eye.L.lashes").material
    assert np.max(np.abs(strokes.morphs["smile"].positions)) > 0.001
    wall = rebuilt.part("eye.lid")
    rest = wall.positions.reshape(2, 3, -1, 3)
    smile = (wall.positions + wall.morphs["smile"].positions).reshape(rest.shape)
    np.testing.assert_allclose(smile[1], rest[1], atol=1e-7)
    offsets = smile[0, 2] - smile[0, 1]
    np.testing.assert_allclose(offsets, np.broadcast_to(offsets[0], offsets.shape), atol=1e-7)
    assert smile[0, 0, 0, 1] > rest[0, 0, 0, 1]


def test_flatten_preserves_iris_center_lids_white_and_joint() -> None:
    design = {"anatomy": {**ANATOMY, "lid_pitch": 10}, "iris_recess": 0, "concavity": 0}
    curved = kata.eye_layers(face(), design=design)
    flat = kata.eye_rig(curved, design={"anatomy": {"iris_flatten": 1}})
    mixed = kata.eye_rig(curved, design={"anatomy": {"iris_flatten": 0.5}})
    np.testing.assert_array_equal(kata.world_matrices(curved), kata.world_matrices(flat))
    for name in (FACE, "eye.lid", "eye.sclera"):
        np.testing.assert_array_equal(curved.part(name).positions, flat.part(name).positions)
    for role in ("iris", "pupil", "cornea", "highlight"):
        a, b, c = (head.part(f"eye.{role}").positions for head in (curved, flat, mixed))
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        np.testing.assert_allclose(c, (a + b) / 2, atol=1e-7)
        assert np.max(b[:, 2] - a[:, 2]) > 0
    for a, b in zip(*[np.split(c.part("eye.iris").positions, 2) for c in (curved, flat)], strict=True):
        np.testing.assert_array_equal(a[0], b[0])
        assert np.linalg.svd(b - b[0], compute_uv=False)[-1] < 1e-6


@pytest.mark.parametrize("concentric", [True, False])
@pytest.mark.gpu
def test_example_white_bows_forward_and_lies_between_the_lid_edges_through_gaze(*, concentric: bool) -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    if concentric:
        # Replay the original example without either of the new anatomy fields.
        previous = json.loads(Path("assets/eyes.json").read_text())["design"]
        style["design"] = previous | eyes.design(style)
        style["design"].update(
            iris_width=0.63,
            iris_height=0.674,
            iris_up=0.094,
            iris_depth=0.023,
            iris_recess=0.001,
            concavity=0.001,
            sclera_depth=0.032,
            sclera_flare=1.1,
            anatomy={"lid_radius": 0.86, "corner_forward": 0.05, "lid_flare": 2, "iris_slope": [0, 0]},
        )
    head = eyes.build(style)
    whites = head.part("eye.sclera")
    # A return wall from the rim to a recessed disk doubles back in projection.
    a, b, c = whites.positions[whites.indices].transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
    rim = head.part("eye.lid").positions.reshape(2, 3, -1, 3)[:, 0]
    white = whites.positions.reshape(2, -1, 3)
    iris = head.part("eye.iris").positions.reshape(2, -1, 3)
    for side, lid, disk in zip(white, rim, iris, strict=True):
        center = side[0]
        corner = len(lid) // 2
        depths = []
        for arc in (lid[: corner + 1], lid[corner:]):
            ordered = arc[arc[:, 0].argsort()]
            depths.append(np.interp(center[0], ordered[:, 0], ordered[:, 2]))
        if concentric:
            assert center[2] > max(depths)
        else:
            width = np.ptp(lid[:, 0])
            assert np.mean(depths) - center[2] < 0.07 * width
            # Diametrically opposite vertices cancel the tilt of each surface.
            assert center[2] - side[:, 2].mean() > 0.05 * width
            assert 0.002 * width < disk[:, 2].mean() - disk[0, 2] < 0.01 * width
    pivots = kata.world_matrices(head)[1:, :3, 3]
    radius = np.linalg.norm(white - pivots[:, None], axis=2)
    for yaw, pitch, blink in [(0, 0, 0), (15, 15, 0), (-15, -15, 0), (-15, 15, 0.5), (15, -15, 0.85), (0, 0, 1)]:
        pose = kata.evaluate(kata.pose(head, kata.eye_gaze(head, yaw=yaw, pitch=pitch, blink=blink)))
        np.testing.assert_allclose(pose["eye.sclera"], whites.positions, atol=1e-7)
        lid = pose["eye.lid"].reshape(2, 3, -1, 3)
        distance = np.linalg.norm(lid - pivots[:, None, None], axis=3)
        assert np.all(distance[:, -1].max(axis=1) < radius.min(axis=1))
        for part in ("iris", "pupil", "cornea"):
            points = pose[f"eye.{part}"].reshape(2, -1, 3)
            optic = np.linalg.norm(points - pivots[:, None], axis=2)
            assert np.all(radius.max(axis=1) < optic.min(axis=1))
            assert np.all(optic.max(axis=1) < distance[:, 0].min(axis=1))
            crossing = native.intersecting_faces(
                pose[FACE], head.part(FACE).indices, pose[f"eye.{part}"], head.part(f"eye.{part}").indices, touch=0
            )
            assert not len(crossing["crossing"])


@pytest.mark.parametrize("controls", [{}, {"face.depth": 5}, {"eye.center": 49}])
@pytest.mark.gpu
def test_flat_optics_clear_the_skin_through_diagonal_gaze_and_partial_blinks(controls: dict[str, int]) -> None:
    fit = kata.eye_fit(
        [(20, 50), (75, 25), (120, 45)],
        [(20, 50), (40, 65), (75, 75), (120, 45)],
        iris=(42, 28, 98, 90),
        profile={"width_px": 120, "rim_px": {"upper": [40, 36, 66], "lower": [40, 39, 48, 66]}},
        prior=eye_design(),
    )
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    built = kata.eye_layers(head, design=fit["design"])
    assert not any("lid_pitch" in w for w in built.receipt["warnings"])
    assert set(built.receipt["traced_depth_overrides"]) == {
        "corner_recess",
        "lid_overhang",
        "anatomy.corner_forward",
        "anatomy.lid_pitch",
    }
    changed = kata.eye_rig(built, design={"corner_recess": 0.3, "anatomy": {"lid_pitch": 9}})
    assert any("corner_recess" in w and "lid_pitch" in w for w in changed.receipt["warnings"])
    if controls:
        built = kata.revise(built, FACE, "head_surface#0", {"design": {"controls": controls}})
    for yaw, pitch, blink in [(15, 12, 0.5), (15, 12, 0.8), (-15, 15, 0.3), (15, -15, 1)]:
        pose = kata.evaluate(kata.pose(built, kata.eye_gaze(built, yaw=yaw, pitch=pitch, blink=blink)))
        for name in ("eye.iris", "eye.cornea", "eye.sclera"):
            hits = native.intersecting_faces(
                pose[FACE], built.part(FACE).indices, pose[name], built.part(name).indices, touch=0
            )
            assert not len(hits["crossing"])


@pytest.mark.parametrize("radius", [0.86, 1.2])
@pytest.mark.gpu
def test_measured_lids_constrain_the_whole_support_without_moving_the_trace(radius: float) -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    design = kata.eye_fit(
        [(20, 50), (75, 25), (120, 45)],
        [(20, 50), (40, 65), (75, 75), (120, 45)],
        iris=(42, 28, 98, 90),
        profile={"width_px": 120, "rim_px": {"upper": [40, 36, 66], "lower": [40, 39, 48, 66]}},
        prior=eyes.design(style),
    )["design"]
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design["anatomy"]["lid_radius"] = radius
    built = kata.eye_layers(head, design=design)
    assert "anatomy.corner_forward" in built.receipt["traced_depth_overrides"]
    original = kata.eye_layers(head, design={**design, "anatomy": None})
    np.testing.assert_array_equal(built.part(FACE).positions, original.part(FACE).positions)
    pivots = kata.world_matrices(built)[1:, :3, 3]
    for blink in (0, 0.5, 1):
        pose = kata.evaluate(kata.pose(built, kata.eye_gaze(built, blink=blink)))
        rim = pose["eye.lid"].reshape(2, 3, -1, 3)[:, 0]
        crossing = native.intersecting_faces(
            pose[FACE], built.part(FACE).indices, pose["eye.sclera"], built.part("eye.sclera").indices, touch=0
        )
        assert not len(crossing["crossing"])
        nearest = np.linalg.norm(rim - pivots[:, None], axis=2).min(axis=1)
        for name in ("eye.sclera", "eye.iris", "eye.cornea"):
            points = pose[name].reshape(2, -1, 3)
            assert np.all(np.linalg.norm(points - pivots[:, None], axis=2).max(axis=1) < nearest)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("lid_radius", 0),
        ("lid_pitch", -90),
        ("lid_pitch", 90),
        ("iris_side_wrap", [-0.1, 0]),
        ("iris_side_wrap", [0, 1.1]),
        ("iris_flatten", -0.1),
        ("iris_flatten", 1.1),
        ("lid_flare", -1),
        ("pivot", [0, 0, 1]),
    ],
)
def test_invalid_support_names_the_field(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        kata.eye_rig(face(), design={"anatomy": {**ANATOMY, name: value}})


@pytest.mark.gpu
def test_lids_share_a_curved_path_to_the_closed_seam() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = {
        "anatomy": {"lid_radius": 1.25, "iris_slope": [0, 0], "corner_forward": 0},
        "blink_arc": 0.0,
        "lower_blink_arc": 0.0,
        "blink_corners": [0, 0],
        "lid_overhang": 0.0,
    }
    built = kata.eye_layers(head, design=design)
    start, half, end = [
        kata.evaluate(kata.pose(built, kata.eye_gaze(built, blink=b)))["eye.lid"].reshape(2, 3, -1, 3)[:, 0]
        for b in (0, 0.5, 1)
    ]
    corner = end.shape[1] // 2
    np.testing.assert_allclose(end[:, 1:corner], end[:, :corner:-1], atol=1e-7)
    pivots = kata.world_matrices(built)[1:, :3, 3]
    for rim in (start, half, end):
        radii = np.linalg.norm(rim - pivots[:, None], axis=2)
        np.testing.assert_allclose(np.ptp(radii, axis=1), 0.0, atol=1e-7)


def test_cap_needs_room_for_both_corners_and_layers() -> None:
    for radius in (0.4, 0.1):
        with pytest.raises(ValueError, match="lid_radius"):
            kata.eye_rig(face(), design={"anatomy": {"lid_radius": radius, "iris_slope": [0, 0]}})


def test_cap_allows_separate_artwork_tilt_and_pivot_overrides() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    tilted = kata.eye_rig(head, design={"anatomy": {"iris_slope": [0.02, 0]}})
    pivot = kata.eye_rig(tilted, design={"anatomy": {"pivot": [-0.15, 0, -0.7]}})
    reset = kata.eye_rig(pivot, design={"anatomy": {"pivot": None}})
    np.testing.assert_allclose(kata.world_matrices(head), kata.world_matrices(reset), atol=1e-7)
    assert not np.allclose(kata.world_matrices(pivot), kata.world_matrices(reset))
    before, after = (c.part("eye.iris").positions for c in (head, tilted))
    assert not np.allclose(before[:, 2], after[:, 2])
    np.testing.assert_array_equal(before[:, :2], after[:, :2])
    np.testing.assert_array_equal(pivot.part("eye.iris").positions, after)
    for part in ("eye.lid", "eye.sclera"):
        np.testing.assert_array_equal(head.part(part).positions, pivot.part(part).positions)


@pytest.mark.gpu
def test_the_iris_hits_a_world_target_after_moving_the_pivot_or_the_head() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    changed = kata.revise(head, FACE, "head_surface#0", {"design": {"controls": {"eye.center": 43}}})
    assert not np.allclose(head.part("eye.iris").positions, changed.part("eye.iris").positions)
    override = kata.eye_rig(changed, design={"anatomy": {"pivot": [-0.12, -0.04, -0.9]}})
    target = np.array([0.02, 0.12, 0.34])
    for model in (head, changed, override):
        posed = kata.evaluate(kata.pose(model, kata.eye_gaze(model, target=target.tolist())))
        pivots = kata.world_matrices(model)[1:, :3, 3]
        sight = posed["eye.iris"].reshape(2, -1, 3)[:, 0] - pivots
        aim = target - pivots
        np.testing.assert_allclose(
            sight / np.linalg.norm(sight, axis=1)[:, None], aim / np.linalg.norm(aim, axis=1)[:, None], atol=1e-6
        )


def test_support_is_shared_and_can_be_replaced_as_a_unit() -> None:
    built = kata.eye_layers(face(), design={"anatomy": ANATOMY, "ball_depth": 0.61})
    assert any("ball_depth" in w for w in built.receipt["warnings"])
    unused = {"ball_flatten": 0.91, "sclera_bulge": 0.05, "iris_wrap": 0.9, "toe_out": 3}
    warnings = kata.eye_rig(built, design=unused).receipt["warnings"]
    for field in unused:
        assert any(field in w for w in warnings)
    with pytest.raises(ValueError, match="eye_rig"):
        kata.eye_layers(built, groups=["optics"], design={"anatomy": None})
    globe = kata.eye_rig(built, design={"anatomy": None})
    assert "retract.L" in globe.part("eye.sclera").morphs
    with pytest.raises(ValueError, match="eye_rig"):
        kata.eye_layers(globe, groups=["socket"], design={"anatomy": ANATOMY})
    rebuilt = kata.eye_rig(globe, design={"anatomy": ANATOMY})
    for part in ("eye.sclera", "eye.lid", "eye.iris"):
        np.testing.assert_array_equal(rebuilt.part(part).positions, built.part(part).positions)
    np.testing.assert_array_equal(kata.world_matrices(rebuilt), kata.world_matrices(built))


@pytest.mark.gpu
def test_lid_follow_uses_the_fitted_radius() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    for radius in (0.6, 2.0):
        built = kata.eye_rig(
            head, design={"anatomy": {"lid_radius": radius}, "lid_follow": {"upper": 1, "lower": 1}, "lower_lift": 0}
        )
        up = kata.evaluate(kata.pose(built, kata.eye_gaze(built, pitch=15)))
        rest = built.part("eye.lid").positions.reshape(2, 3, -1, 3)[0, 0]
        mid = len(rest) // 4
        y, z = (rest[mid] - kata.world_matrices(built)[1, :3, 3])[1:]
        theta = np.deg2rad(15)
        expected = z * np.sin(theta) + y * (np.cos(theta) - 1)
        moved = up["eye.lid"].reshape(2, 3, -1, 3)[0, 0, mid]
        assert moved[1] - rest[mid, 1] == pytest.approx(expected, abs=1e-7)


@pytest.mark.gpu
def test_corner_projection_and_each_lid_path_are_independent() -> None:
    style = json.loads(Path(eyes.__file__).with_suffix(".json").read_text())
    head = eyes.build(style)
    plain = kata.eye_rig(head, design={"anatomy": {"corner_forward": 0.0}})
    before, after = [m.part("eye.lid").positions.reshape(2, 3, -1, 3)[:, 0] for m in (plain, head)]
    width = np.ptp(before[:, :, 0], axis=1)
    mid = after.shape[1] // 4
    tips = [0, 2 * mid]
    np.testing.assert_array_equal(before[:, :, :2], after[:, :, :2])
    np.testing.assert_allclose(
        (after - before)[:, tips, 2] / width[:, None], eyes.design(style)["anatomy"]["corner_forward"], atol=1e-6
    )
    # The closest sampled station can be just off the exact mid-width.
    iris_shift = (head.part("eye.iris").positions - plain.part("eye.iris").positions).reshape(2, -1, 3)
    nearest = (after - before)[:, :, 2].min(axis=1)
    np.testing.assert_allclose(iris_shift - nearest[:, None, None] * [0, 0, 1], 0.0, atol=1e-7)
    half, closed = [
        kata.evaluate(kata.pose(head, kata.eye_gaze(head, blink=b)))["eye.lid"].reshape(2, 3, -1, 3)[:, 0]
        for b in (0.5, 1)
    ]
    delta = (closed - after)[:, :, 1] / width[:, None]
    np.testing.assert_allclose(delta[:, tips], [eyes.design(style)["blink_corners"]] * 2, atol=1e-6)
    arc = (half - (after + closed) * 0.5)[:, :, 1] / width[:, None]
    for i, key in ((mid, "blink_arc"), (-mid, "lower_blink_arc")):
        np.testing.assert_allclose(arc[:, i], eyes.design(style)[key], atol=1e-6)


@pytest.mark.parametrize("disk", [False, True])
def test_switching_support_parks_white_edits_until_the_original_mesh_returns(tmp_path: Path, *, disk: bool) -> None:
    start, other = (ANATOMY, None) if disk else (None, ANATOMY)
    base = kata.eye_layers(face(), groups=["socket"], design={"anatomy": start})
    path = "eye.sclera"
    white = base.part(path)
    points = white.positions.copy()
    middle = len(points) // 2
    points[middle : middle + 20, 2] += 0.001
    edited = base.with_part(path, white.replace(positions=points))
    saved = tmp_path / "edited.glb"
    edited.save(saved)
    loaded, _ = kata.load(saved)
    changed = kata.eye_rig(loaded, design={"anatomy": other})
    clean = kata.eye_rig(base, design={"anatomy": other})
    np.testing.assert_array_equal(changed.part(path).positions, clean.part(path).positions)
    assert changed.receipt["orphans"] == 20
    assert changed.receipt["warnings"]
    changed.save(saved)
    reopened, _ = kata.load(saved)
    restored = kata.eye_rig(reopened, design={"anatomy": start})
    np.testing.assert_array_equal(restored.part(path).positions, points)
    assert restored.receipt["orphans"] == 0


def test_group_edits_do_not_pin_the_shared_design(tmp_path: Path) -> None:
    design = eyes.design(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    base = kata.eye_layers(
        kata.head_surface(kata.Character(), FACE, design=head_design()), groups=["socket", "optics"], design=design
    )
    again = kata.eye_layers(base, groups=["socket", "optics"], design=design)
    patch = {"anatomy": {"lid_radius": 1.0, "corner_forward": 0.1}, "iris_width": 0.4}
    changed = kata.eye_rig(again, design=patch)
    expected = kata.eye_rig(base, design=patch)
    for path in ("eye.sclera", "eye.iris", "eye.lid"):
        np.testing.assert_array_equal(changed.part(path).positions, expected.part(path).positions)
    tilt = {"anatomy": {"iris_slope": [0.02, 0.0]}}
    local = kata.eye_layers(again, groups=["optics"], design=tilt)
    assert kata.recipe(local, "eye.iris")["steps"][0]["params"]["design"] == tilt
    saved = tmp_path / "tilted.glb"
    local.save(saved)
    loaded, _ = kata.load(saved)
    globe = kata.eye_rig(loaded, design={"anatomy": None})
    plain = kata.eye_rig(base, design={"anatomy": None})
    np.testing.assert_array_equal(globe.part("eye.iris").positions, plain.part("eye.iris").positions)
    restored = kata.eye_rig(globe, design={"anatomy": design["anatomy"]})
    np.testing.assert_array_equal(restored.part("eye.iris").positions, local.part("eye.iris").positions)


def test_rig_changes_on_a_single_layer_name_the_shared_op() -> None:
    base = kata.eye_layers(face(), groups=["socket"], design={"anatomy": ANATOMY})
    for change in (
        {"blink_corners": [-0.1, -0.1]},
        {"lower_blink_arc": 0.05},
        {"anatomy": {"iris_flatten": 0.4}},
        {"anatomy": {"iris_side_wrap": [0, 0.4]}},
        {"anatomy": {"lid_pitch": 8}},
        {"anatomy": None},
    ):
        with pytest.raises(ValueError, match="eye_rig"):
            kata.eye_layers(base, groups=["socket"], design=change)
        with pytest.raises(ValueError, match="eye_rig"):
            kata.revise(base, "eye.lid", "eye_layers#0", {"design": change})


def test_skin_setback_reports_the_extra_shift_per_eye_on_build_and_replay() -> None:
    design = eyes.design(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    plain = kata.eye_layers(head, groups=["socket", "optics"], design=design)
    assert not plain.receipt["warnings"]
    flat = kata.eye_layers(head, groups=["socket", "optics"], design={**design, "corner_recess": 0})
    rig = kata.eye_rig(plain, design={"corner_recess": 0})
    wider = kata.revise(rig, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 44}}})
    for model in (flat, rig, wider):
        # A deeper white clears the same skin without changing the rim or the iris design.
        clear = kata.eye_rig(model, design={"sclera_depth": 0.25})
        assert not clear.receipt["warnings"]
        np.testing.assert_array_equal(clear.part(FACE).positions, model.part(FACE).positions)
        delta = (clear.part("eye.iris").positions - model.part("eye.iris").positions).reshape(2, -1, 3)
        warnings = [w for w in model.receipt["warnings"] if "skin clearance" in w]
        assert len(warnings) == 2
        for side, movement in zip("LR", delta, strict=True):
            name = f"eye.{side} skin setback"
            [effect] = [row for row in model.receipt["effects"] if row["name"] == name]
            assert effect["unit"] == "mm"
            mm = effect["actual"]
            assert mm > 0
            np.testing.assert_allclose(movement[:, 2] * 1000, mm, atol=1e-4)
            assert any(f"eye.{side}" in w and f"{mm:.3f} mm" in w for w in warnings)


def test_local_white_reports_missing_clearance_without_moving_the_shared_eye() -> None:
    design = eyes.design(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    base = kata.eye_layers(head, groups=["socket", "optics"], design=design)
    shallow = {"sclera_depth": 0.0}
    shared = kata.eye_rig(base, design=shallow)
    local = kata.eye_layers(base, groups=["socket"], design=shallow)
    revised = kata.revise(base, "eye.sclera", "eye_layers#0", {"design": shallow})
    for model in (local, revised):
        np.testing.assert_array_equal(model.part("eye.iris").positions, base.part("eye.iris").positions)
        assert any("eye_rig" in w for w in model.receipt["warnings"])
        for side in "LR":
            name = f"eye.{side} skin clearance shortfall"
            [check] = [row for row in model.receipt["checks"] if row["name"] == name]
            [effect] = [row for row in shared.receipt["effects"] if row["name"] == f"eye.{side} skin setback"]
            assert check["status"] == "fail"
            assert check["actual"] == pytest.approx(effect["actual"], abs=1e-4)
