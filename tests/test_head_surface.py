from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from tests.synthetic import head_design

FACE = "head.face"


def test_head_limit_stations_and_radial_basis() -> None:
    spec = kata.data("head_surface")
    design = {"version": spec["version"], "controls": {"scale": 0.9}, "layers": [{"nose.tip": 1}, {"nose.tip": 2}]}
    edit = kata.head_surface(kata.Character(), FACE, design=design, derivatives=True)
    rec = edit.receipt
    assert rec["overlap"] == {"nose.tip": [1, 2]}
    controls = rec["design"]["controls"]
    assert controls == spec["controls"] | {"scale": 0.9, "nose.tip": 2}
    assert rec["interpolation_max_m"] < 1e-7
    cage = edit.part(FACE)
    assert np.all(cage.polygon_sizes == 4)
    assert sum(map(len, cage.regions.values())) == len(cage.indices)
    assert kata.intersecting_faces(cage.positions, cage.indices, touch=0)["crossing"].size == 0
    skin, _ = kata.subd_evaluate(cage, 1)
    for name, (face, weights) in cage.landmarks.items():
        p = weights @ skin.positions[cage.indices[face]]
        np.testing.assert_allclose(p * 1000, rec["landmarks_mm"][name], atol=3e-5)
    rings = rec["rings"]
    left, right = (skin.positions[rings[side][-1]] for side in ("eye.L", "eye.R"))
    mirror = (len(left) // 2 - np.arange(len(left))) % len(left)
    np.testing.assert_allclose(right[mirror] * [-1, 1, 1], left, atol=1e-7)

    basis = rec["basis"]
    for name in ("loft.8.1", "eye.r.1.0", "mouth.r.1.0"):
        col = basis["names"].index(name)
        w = np.array([sum(x for i, x in row if i == col) for row in basis["rows"]])
        assert np.any(w)
        updated = kata.head_surface(kata.Character(), FACE, design=head_design({"controls": controls | {name: 1}}))
        view, _ = kata.subd_evaluate(updated.part(FACE), 1)
        expected = w[:, None] * np.asarray(basis["rays"]) * controls["scale"] / 1000
        np.testing.assert_allclose((view.positions - skin.positions)[: len(w)], expected, atol=4e-8)


def test_head_recipe_preserves_fine_controls_and_last_edit(tmp_path: Path) -> None:
    base = kata.head_surface(
        kata.Character(), FACE, design=head_design({"controls": {"eye.width": 41, "eye.v.1": 0.4}})
    )
    part = base.part(FACE)
    xyz = part.positions.copy()
    i = base.receipt["rings"]["eye.L"][-1][0]
    xyz[i, 2] += 0.0003
    edited = base.value.with_part(FACE, part.replace(positions=xyz))
    file = tmp_path / "edited.glb"
    edited.save(file)
    loaded, _ = kata.load(file)
    revised = kata.revise(loaded, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 43}}})
    assert revised.receipt["orphans"] == 0
    clean = kata.head_surface(
        kata.Character(), FACE, design=head_design({"controls": {"eye.width": 43, "eye.v.1": 0.4}})
    )
    delta = revised.part(FACE).positions - clean.part(FACE).positions
    assert np.linalg.norm(delta[i]) == pytest.approx(0.0003, abs=1e-8)
    assert not np.delete(delta, i, axis=0).any()


@pytest.mark.parametrize("bad", [{"version": "old"}, {"controls": {"unknown": 1}}, {"controls": {"scale": 0}}])
def test_invalid_design(bad: dict[str, object]) -> None:
    with pytest.raises(kata.KataError):
        kata.head_surface(kata.Character(), FACE, design=head_design(bad))


def test_a_head_names_its_version_and_the_start_head_is_data() -> None:
    with pytest.raises(TypeError, match="design"):
        kata.head_surface(kata.Character(), FACE)  # type: ignore[call-arg]
    for given in (None, {}, {"controls": {"nose.tip": 1}}):
        with pytest.raises(kata.KataError, match="head_presets") as caught:
            kata.head_surface(kata.Character(), FACE, design=given)  # type: ignore[arg-type]
        assert caught.value.suggestion == "kata.data('head_presets')['heads/start']['design']"
    start = kata.data("head_presets")["heads/start"]
    assert isinstance(start["version"], int)
    assert start["version"] == 2
    assert start["design"]["version"] == kata.data("head_surface")["version"]
    head = kata.head_surface(kata.Character(), FACE, design=start["design"])
    assert head.receipt["design"]["controls"] == kata.data("head_surface")["controls"] | start["design"]["controls"]


def test_start_mouth_layers_follow_the_edited_head_and_open_independently(tmp_path: Path) -> None:
    start = kata.data("head_presets")["heads/start"]
    head = kata.head_surface(kata.Character(), FACE, design=start["design"])
    opening = {"curves": {"mouth.lower": {"offsets": [[0, 0, 0], [0, -0.006, 0], [0, 0, 0]]}}}
    face = kata.expression_bind(head, FACE, {"iterations": 8, "controls": {"open": opening}}).value
    for path, layer in start["mouth"].items():
        face = kata.layer_bind(face, path, layer).value
    file = tmp_path / "head.json"
    face.save(file)
    file.with_suffix(".cache.glb").unlink()
    rebuilt, _ = kata.load(file)
    patch = {"design": {"controls": {"mouth.width": 28}}}
    wider = kata.revise(rebuilt, FACE, "head_surface#0", patch).value
    opened = kata.pose(wider, {"name": "open", "expressions": {"open": 1}})
    for path in ("mouth.lining", "mouth.teeth", "mouth.tongue"):
        neutral = wider.part(path).positions
        np.testing.assert_array_equal(rebuilt.part(path).positions, face.part(path).positions)
        assert np.ptp(neutral[:, 0]) > np.ptp(face.part(path).positions[:, 0])
        motion = opened.part(path).positions - neutral
        if path == "mouth.teeth":
            assert not motion.any()
        else:
            assert motion[:, 1].min() < -0.005


@pytest.mark.parametrize("scale", [0.8, 1.0, 1.25])
@pytest.mark.parametrize(("amount", "smile"), [(0, 0), (0, 1), (0.5, 0), (0.5, 1), (1, 0), (1, 1)])
def test_start_mouth_clears_the_skin_and_shows_teeth_from_below(scale: float, amount: float, smile: float) -> None:
    start = kata.data("head_presets")["heads/start"]
    head = kata.head_surface(kata.Character(), FACE, design=head_design({"controls": {"scale": scale}}))
    rim = np.asarray(head.receipt["rings"]["mouth"][-1])
    u = np.linspace(-1, 1, len(rim) // 2 + 1)

    def rise(height: NDArray[np.float64]) -> dict[str, list[list[float]]]:
        return {"offsets": (np.outer(height, [0, scale * 0.001, 0])).tolist()}

    opening = np.cos(u * np.pi / 2)
    controls = {
        "open": {"curves": {"mouth.upper": rise(3.65 * opening), "mouth.lower": rise(-7.5 * opening)}},
        "smile": {"curves": {lip: rise(1.7 * u**2) for lip in ("mouth.upper", "mouth.lower")}},
    }
    face = kata.expression_bind(head, FACE, {"iterations": 24, "controls": controls}).value
    for path, layer in start["mouth"].items():
        face = kata.layer_bind(face, path, layer).value
    pose = {"name": "mouth", "expressions": {"open": amount, "smile": smile}}
    posed = kata.evaluate(kata.pose(face, pose))
    if not amount:
        pair = np.arange(1, len(rim) // 2)
        np.testing.assert_allclose(posed[FACE][rim[pair]], posed[FACE][rim[-pair]], atol=1e-8, rtol=0)

    # Upper and lower returns meet along both sides of the mouth, including in an open smile.
    lining = "mouth.lining"
    rows = posed[lining].reshape(-1, len(u), 3)
    np.testing.assert_allclose(rows[:, [0, -1]], rows[::-1, [0, -1]], atol=1e-8, rtol=0)
    surface = face.part(FACE).indices
    triangles = np.vstack([surface, face.part(lining).indices + len(posed[FACE])])
    points = np.vstack([posed[FACE], posed[lining]])
    assert kata.intersecting_faces(points, triangles, touch=0)["crossing"].size == 0
    # The fixed tooth roots must stay inside the moving upper wall.
    roots = kata.intersecting_faces(
        posed[lining], face.part(lining).indices, posed["mouth.teeth"], face.part("mouth.teeth").indices, touch=0
    )
    assert roots["crossing"].size == 0

    teeth = face.parts().index("mouth.teeth")
    skin = face.parts().index(FACE)
    for yaw, pitch in [(0, -25), (0, -50), (45, -25), (-45, -25), (60, -35), (-60, -35)]:
        camera = kata.frame(face, [yaw, pitch], at=[0, 0.030 * scale, 0.018 * scale], radius=0.018 * scale, margin=0)
        image = kata.render(face, camera, size=[384, 384], pose=pose, channels=["id", "position"])
        ids = image.id[..., 0]
        if not amount:
            assert not (ids == teeth).any(), (yaw, pitch)
            continue
        # A hole in the corner shows the far side of the head as a skin-coloured triangle.
        if abs(yaw) == 45:
            assert (image.position[..., 2][ids == skin] > -0.010 * scale).all(), (yaw, pitch)
        columns = np.flatnonzero((ids == teeth).any(axis=0))
        assert len(columns) > 0
        top = (ids[:, columns] == teeth).argmax(axis=0)
        assert (top > 0).all()
        assert (ids[top - 1, columns] == skin).all(), (yaw, pitch)


def test_head_chains_feed_the_face_rig() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design({"controls": {"eye.tilt": 2, "mouth.gap": 1}}))
    rig = kata.data("face_rig")
    rig["features"] = {k: v for k, v in rig["features"].items() if not k.startswith("brow")}
    rig["measured"] = list(rig["features"])
    data = kata.face_measure(head, {"neutral": {}}, rig)
    features = data["expressions"]["neutral"]["features"]
    for side in ("eye.L", "eye.R"):
        assert features[side]["tilt"] > 0
        assert features[side]["opening"] > 0
    assert features["mouth"]["width"] > features["mouth"]["opening"] > 0


@pytest.mark.parametrize("crown", [True, False])
def test_welded_ears_preserve_openings_and_ids(tmp_path: Path, *, crown: bool) -> None:
    controls = {"height": 130} if crown else {"point": 36, "rise": 9, "sweep": 15}
    design = head_design({"ears": {"crown": crown, "controls": controls}})
    base = kata.head_surface(kata.Character(), FACE, design=head_design())
    head = kata.head_surface(kata.Character(), FACE, design=design)
    cage = head.part(FACE)
    src = head.receipt["source_indices"]
    np.testing.assert_array_equal(cage.point_ids[: len(src)], base.part(FACE).point_ids[src])
    assert len(set(cage.point_ids)) == len(cage.positions)
    assert cage.polygon_sizes is not None
    assert len(set(cage.face_ids)) == len(cage.polygon_sizes)
    assert np.all(cage.polygon_sizes == 4)
    directed = {(a, b) for face in cage.indices for a, b in zip(face, np.roll(face, -1), strict=True)}
    assert len(directed) == 3 * len(cage.indices)
    boundary = {a for a, b in directed if (b, a) not in directed}
    openings = head.receipt["rings"]
    assert boundary == set(head.receipt["neck"]).union(*(openings[k][-1] for k in ("eye.L", "eye.R", "mouth")))
    skin, _ = kata.subd_evaluate(cage, 1)
    for mesh in [cage, skin]:
        assert kata.intersecting_faces(mesh.positions, mesh.indices, touch=0)["crossing"].size == 0
    for key in ("helix", "antihelix", "concha", "tragus", "lobe"):
        marks = head.receipt["landmarks_mm"]
        np.testing.assert_allclose(np.array(marks[f"ear.L.{key}"]) * [-1, 1, 1], marks[f"ear.R.{key}"], atol=1e-4)
    file = tmp_path / "head.glb"
    head.value.save(file)
    loaded, _ = kata.load(file)
    change = {"ears": {"controls": {"helix": 4}}}
    revised = kata.revise(loaded, FACE, "head_surface#0", {"design": change})
    assert revised.receipt["orphans"] == 0
    assert not np.array_equal(revised.part(FACE).positions, cage.positions)


def test_skull_contact_and_legacy_design() -> None:
    old = kata.head_surface(kata.Character(), FACE, design={"version": "kata.head@1"})
    spec = kata.data("head_surface")
    assert spec["skull"]["shifts"].keys().isdisjoint(spec["volumes"])
    assert "temple.arc" not in old.receipt["design"]["controls"]
    design = head_design({"controls": {"parietal.lateral": -35}})
    head = kata.head_surface(kata.Character(), FACE, design=design, derivatives=True)
    assert head.receipt["vault_contacts"]
    for i in head.receipt["vault_contacts"]:
        assert not head.receipt["basis"]["rows"][i]
    for bad in ({"detail": [[0, 0, 0]]}, {"controls": {"width": 0}}, {"controls": {"abc": 4}}):
        with pytest.raises(kata.KataError):
            kata.head_surface(kata.Character(), FACE, design=head_design({"ears": bad}))


def test_the_head_moves_alone_and_keeps_its_smooth_grazing(tmp_path: Path) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    skin, _ = kata.subd_evaluate(head.part(FACE), 1)
    for part in (head.part(FACE), skin):
        moved = kata.Character().with_skeleton(None, parts={"skull": part}).with_material("skin", {})
        moved = moved.with_part("skull", part.replace(material="skin"))
        edited = kata.sculpt(moved, "skull", "lift", {"grab": [0, 0.001, 0]}, {})
        edited.save(tmp_path / "moved.glb")
        assert kata.load(tmp_path / "moved.glb")[0].part("skull").smooth_grazing
    revised = kata.revise(head, FACE, "head_surface#0", {"design": {"controls": {"nose.tip": 1}}})
    assert revised.part(FACE).smooth_grazing
    off = head.with_part(FACE, head.part(FACE).replace(smooth_grazing=False))
    assert kata.diff(head, off).changed == [f"{FACE}/smooth_grazing"]
    assert not kata.revise(off, FACE, "head_surface#0").part(FACE).smooth_grazing
