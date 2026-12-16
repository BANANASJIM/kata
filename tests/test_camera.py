"""Cameras set by values and by matrices, checked against rays cast in numpy."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from tests.test_video import pixels

type Floats = NDArray[np.float64]

SIZE = (64, 48)
EYE = [0.9, 1.4, 2.1]
POINT = [0.05, 1.0, 0.0]
Z_FROM_GL = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1]], np.float64)
REVERSED = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]], np.float64)


def boxes(**spans: tuple[list[float], list[float]]) -> kata.Character:
    unit = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = np.array([[q[0], q[i], q[i + 1]] for q in quads for i in (1, 2)], np.uint32)
    character = kata.Character()
    for name, (low, high) in spans.items():
        points = np.array(low, np.float32) + unit * (np.array(high, np.float32) - np.array(low, np.float32))
        character = character.with_part(name, kata.Part(points, faces))
    return character


@pytest.fixture(scope="module")
def stack() -> kata.Character:
    return boxes(
        body=([-0.3, 0.5, -0.2], [0.35, 1.5, 0.15]),
        chest=([-0.2, 1.0, 0.13], [0.2, 1.3, 0.3]),
        button=([0.0, 1.1, 0.3001], [0.06, 1.16, 0.3003]),
        sleeve=([0.3, 0.6, -0.1], [0.7, 0.75, 0.5]),
    )


def look(eye: list[float], point: list[float]) -> Floats:
    back = np.subtract(eye, point)
    back /= np.linalg.norm(back)
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    turn = np.stack([right, np.cross(back, right), back])
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = turn, -turn @ eye
    return view


def perspective(fov: float, aspect: float, near: float, far: float) -> Floats:
    up = 1 / np.tan(np.radians(fov) / 2)
    out = np.zeros((4, 4))
    out[0, 0], out[1, 1], out[3, 2] = up / aspect, up, -1
    out[2, 2], out[2, 3] = far / (near - far), near * far / (near - far)
    return out


def orthographic(height: float, aspect: float, near: float, far: float) -> Floats:
    out = np.diag([2 / height / aspect, 2 / height, 1 / (near - far), 1.0])
    out[2, 3] = near / (near - far)
    return out


def edited(matrix: Floats, *cells: tuple[int, int, float]) -> Floats:
    matrix = matrix.copy()
    for row, column, value in cells:
        matrix[row, column] = value
    return matrix


VIEW = look(EYE, POINT)
WIDE = SIZE[0] / SIZE[1]
LENS = perspective(40, WIDE, 0.05, 20)
FLAT = orthographic(1.6, WIDE, -5, 5)
FRONT = LENS @ VIEW
NARROW = edited(FLAT, (3, 0, 0.3), (3, 1, -0.2))
KINDS: dict[str, dict[str, Any]] = {
    "perspective": {"view": VIEW, "projection": LENS},
    "orthographic": {"view": VIEW, "projection": FLAT},
    "off centre": {"view": VIEW, "projection": edited(LENS, (0, 2, 0.4), (1, 2, -0.2))},
    "skewed": {"view": VIEW, "projection": edited(LENS, (0, 1, 0.5))},
    "turned": {"view": VIEW, "projection": edited(LENS, (0, 1, 0.5), (1, 0, -0.9), (0, 0, 1.2)), "aspect": WIDE},
    "tilted near plane": {
        "view": VIEW,
        "projection": edited(LENS, (2, 0, 0.3), (2, 1, -0.2), (2, 2, -1), (2, 3, -2.1)),
    },
    "oblique rays": {"view": VIEW, "projection": edited(FLAT, (0, 2, 0.3), (1, 2, 0.2))},
    "oblique rays that end at the near plane": {
        "view": VIEW,
        "projection": edited(FLAT, (0, 2, 0.8), (0, 3, 1.9), (2, 0, -0.2)),
        "aspect": WIDE,
    },
    "stretched": {"view": VIEW, "projection": edited(LENS, (0, 0, 1.0)), "aspect": WIDE},
    "mirrored": {"view": VIEW, "projection": edited(LENS, (0, 0, -LENS[0, 0]))},
    "without far": {"view": VIEW, "projection": edited(LENS, (2, 2, -1), (2, 3, -0.05))},
    "near and far cut": {"view": VIEW, "projection": perspective(40, WIDE, 2.2, 2.6)},
    "from afar": {"view": look([400, 300, 900], POINT), "projection": perspective(0.08, WIDE, 0.05, 5000)},
    "gl": {"view": VIEW, "projection": np.linalg.inv(Z_FROM_GL) @ LENS, "clip": "gl"},
    "reversed": {"view": VIEW, "projection": REVERSED @ LENS, "clip": "reversed"},
    "product": {"matrix": FRONT},
    "orthographic product": {"matrix": -3 * FLAT @ VIEW},
    "scaled view": {"view": np.diag([2, 2, 2, 1]) @ VIEW, "projection": LENS},
    "tilted near plane from afar": {
        "view": look([90, 70, 220], POINT),
        "projection": edited(perspective(0.4, WIDE, 0.05, 1e9), (2, 0, 0.3), (2, 1, -0.2)),
    },
    "parallel rays that narrow": {"view": VIEW, "projection": NARROW},
    "product of parallel rays that narrow": {"matrix": NARROW @ VIEW},
}
# What a given matrix means, where that is not the product of the given two.
MEANT = {"gl": FRONT, "reversed": FRONT, "product": FRONT, "orthographic product": FLAT @ VIEW}
MEANT["product of parallel rays that narrow"] = NARROW @ VIEW


def cast(character: kata.Character, matrix: Floats) -> tuple[Floats, NDArray[np.int64], NDArray[np.bool]]:
    """Per pixel the first point in the clip box, its part and face, and whether every edge and plane is well away."""
    width, height = SIZE
    x, y = np.meshgrid((np.arange(width) + 0.5) * 2 / width - 1, 1 - (np.arange(height) + 0.5) * 2 / height)
    inverse = np.linalg.inv(matrix)

    def at(depth: float) -> Floats:
        points = np.stack([x, y, np.full_like(x, depth), np.ones_like(x)], -1) @ inverse.T
        return np.asarray(points[..., :3] / points[..., 3:])

    start, ray = at(0.0), at(0.5) - at(0.0)
    best = np.full(x.shape, np.inf)
    points = np.full((*x.shape, 3), np.nan)
    ids = np.full((*x.shape, 2), -1)
    inside = np.ones(x.shape, bool)
    for part, path in enumerate(character.parts()):
        mesh = character.part(path)
        for face, corners in enumerate(mesh.positions[mesh.indices].astype(np.float64)):
            a, ab, ac = corners[0], corners[1] - corners[0], corners[2] - corners[0]
            p = np.cross(ray, ac)
            det = p @ ab
            with np.errstate(divide="ignore", invalid="ignore"):
                u = ((start - a) * p).sum(-1) / det
                q = np.cross(start - a, ab)
                v = (ray * q).sum(-1) / det
                hit = start + ray * ((q @ ac) / det)[..., None]
                clip = np.concatenate([hit, np.ones((*x.shape, 1))], -1) @ matrix.T
                depth = clip[..., 2] / clip[..., 3]
            edge = np.minimum(np.minimum(u, v), 1 - u - v)
            to_plane = np.minimum(np.abs(clip[..., 2]), np.abs(clip[..., 3] - clip[..., 2]))
            inside &= (np.abs(edge) > 2e-2) & ((edge < 0) | (to_plane > 1e-3))
            on = (edge >= 0) & (clip[..., 3] > 0) & (depth >= 0) & (depth <= 1) & (depth < best)
            best[on], points[on], ids[on] = depth[on], hit[on], [part, face]
    return points, ids, inside


def camera_away(camera: kata.Camera) -> float:
    """How far single precision has to reach for a depth."""
    return float(np.linalg.norm(camera.position))


@pytest.mark.parametrize("kind", KINDS)
def test_any_matrix_shows_measures_and_picks_what_its_rays_meet(stack: kata.Character, kind: str) -> None:
    given = KINDS[kind]
    matrix = MEANT[kind] if kind in MEANT else given["projection"] @ given["view"]
    camera = kata.camera(**given)
    largest = np.abs(matrix).max()
    same = camera.matrix / np.abs(camera.matrix).max()
    np.testing.assert_allclose(same, matrix / largest, atol=1e-12)
    np.testing.assert_allclose(camera.projection @ camera.view, camera.matrix, atol=1e-12 * largest)
    image = kata.render(stack, camera, size=SIZE, channels=["id", "depth", "position"])
    points, ids, sure = cast(stack, matrix)
    hit = sure & (ids[..., 0] >= 0)
    assert hit.sum() > 60
    np.testing.assert_array_equal(image.channels["id"][sure], ids[sure])
    rows, columns = np.nonzero(hit)
    picked = kata.pick(image, np.stack([columns, rows], -1).tolist())["hits"]
    np.testing.assert_allclose([one["point"] for one in picked], points[hit], atol=2e-6)
    np.testing.assert_allclose(image.channels["position"][hit], points[hit], atol=1e-6 + 1e-7 * camera_away(camera))
    depth = (points[hit] - camera.position) @ -camera.view[2, :3]
    np.testing.assert_allclose(image.channels["depth"][hit], depth, atol=1e-6 + 1e-7 * camera_away(camera))
    pixels = image.project(points[hit])
    np.testing.assert_allclose(pixels[:, :2], np.stack([columns, rows], -1) + 0.5, atol=1e-2)


def test_the_stretched_and_the_filled_picture_show_the_whole_camera(stack: kata.Character) -> None:
    camera = kata.camera(view=VIEW, projection=perspective(40, 1, 0.05, 20))
    assert camera.aspect == pytest.approx(1)
    for size, across, up in ((64, 64), 1, 1), ((128, 64), 2, 1), ((64, 128), 1, 2):
        image = kata.render(stack, camera, size=size)
        assert image.camera.aspect == size[0] / size[1]
        corner = kata.camera(view=VIEW, projection=image.camera.projection)
        np.testing.assert_allclose(corner.projection[0, 0] * across, camera.projection[0, 0])
        np.testing.assert_allclose(corner.projection[1, 1] * up, camera.projection[1, 1])
        assert any("fill a picture" in note for note in image.summary["defaults"]) == (across * up > 1)


def test_values_read_back_and_one_change_keeps_the_rest() -> None:
    camera = kata.camera(
        position=EYE, look_at=POINT, fov=40, offset=[0.25, -0.5], near=0.2, far=9, aspect=1.5, up=[0.1, 1, 0]
    )
    assert camera.position == pytest.approx(EYE)
    assert camera.look_at == POINT
    assert camera.fov == pytest.approx(40)
    assert camera.height is None
    assert camera.offset == pytest.approx([0.25, -0.5])
    assert [camera.near, camera.far, camera.aspect] == pytest.approx([0.2, 9, 1.5])
    assert camera.notes == []
    changes: dict[str, Any] = {
        "fov": 25.0, "offset": [0.1, 0.0], "near": 0.3, "far": 5.0, "aspect": 0.5, "position": [0.0, 1.0, 3.0],
        "look_at": [0.0, 0.5, 0.0],
    }  # fmt: skip
    kept = ["position", "look_at", "fov", "offset", "near", "far", "aspect"]
    for name, value in changes.items():
        changed = camera.replace(**{name: value})
        assert getattr(changed, name) == pytest.approx(value), name
        for other in kept:
            # What it is to look at comes to the middle.
            if other != name and (name, other) != ("look_at", "offset"):
                assert getattr(changed, other) == pytest.approx(getattr(camera, other)), (name, other)
        x, y, _, w = changed.matrix @ [*(changed.look_at or []), 1]
        assert (x / w, y / w) == pytest.approx(tuple(changed.offset))
    assert kata.camera(position=EYE, direction=[30, -20]).direction == pytest.approx([30, -20])
    level = kata.camera(position=EYE, look_at=POINT)
    assert level.replace(position=[2, 3, 1]).view[0, 1] == pytest.approx(0)


def test_matrices_read_back_as_given_and_hand_edits_stay() -> None:
    camera = kata.camera(position=EYE, look_at=POINT, fov=30)
    shifted = camera.projection.copy()
    shifted[0, 2] = 0.3
    moved = camera.replace(projection=shifted)
    np.testing.assert_array_equal(moved.projection, shifted)
    np.testing.assert_array_equal(moved.view, camera.view)
    assert moved.offset == pytest.approx([-0.3, 0])
    assert moved.look_at == POINT
    closer = moved.replace(fov=15, position=[0.5, 1.2, 1.0])
    assert closer.offset == pytest.approx([-0.3, 0])
    skewed = camera.replace(projection=edited(camera.projection, (0, 1, 0.5), (2, 0, 0.3)))
    assert (skewed.near, skewed.far) == (None, None)
    assert any("skewed" in note for note in skewed.notes)
    assert any("near_plane" in note for note in skewed.notes)
    plane = np.array(skewed.near_plane)
    assert np.linalg.norm(plane[:3]) == pytest.approx(1)
    on = np.linalg.inv(skewed.matrix) @ [0.2, -0.4, 0, 1]
    assert plane @ (on / on[3]) == pytest.approx(0, abs=1e-9)


def test_a_saved_camera_is_its_matrices_and_every_edit_of_them_counts(stack: kata.Character) -> None:
    for given in KINDS.values():
        camera = kata.camera(**given)
        image = kata.render(stack, camera, size=SIZE)
        saved = json.loads(json.dumps(image.summary["camera"]))
        assert kata.render(stack, saved, size=SIZE).camera == image.camera
        assert kata.camera(**image.camera.to_dict()) == image.camera
    camera = kata.camera(position=EYE, look_at=POINT, fov=40, aspect=WIDE, near=0.1)
    saved = kata.render(stack, camera, size=SIZE).summary["camera"]
    for name, row, column, value in (
        ("projection", 0, 2, 0.3), ("projection", 1, 1, 1.5), ("projection", 0, 1, 0.4), ("view", 0, 3, -0.4),
        ("view", 2, 3, -3.0),
    ):  # fmt: skip
        changed = json.loads(json.dumps(saved))
        changed[name][row][column] = value
        image = kata.render(stack, changed, size=SIZE)
        np.testing.assert_array_equal(image.camera.view, changed["view"])
        np.testing.assert_array_equal(image.camera.projection, changed["projection"])
        assert (image.channels["id"] != kata.render(stack, saved, size=SIZE).channels["id"]).any()
    assert kata.render(stack, {**saved, "fov": 20}, size=SIZE).camera.fov == pytest.approx(20)
    with pytest.raises(kata.KataError, match="no field zoom"):
        kata.render(stack, {**saved, "zoom": 2}, size=SIZE)


def test_a_camera_from_matrices_turns_about_a_point_and_says_when_it_has_none() -> None:
    camera = kata.camera(position=EYE, look_at=POINT)
    cropped = camera.replace(crop=[0.5, 0, 0.5, 0.5])
    target = [0.2, 0.9, 0.1]
    assert cropped.replace(look_at=target).offset == pytest.approx([0, 0])
    assert cropped.replace(look_at=target, offset=[0.1, 0.2]).offset == pytest.approx([0.1, 0.2])
    side = look([2, 1.2, 0.4], [0.3, 1.1, 0.2])
    turned = camera.replace(view=side)
    np.testing.assert_array_equal(turned.view, side)
    assert turned.look_at == POINT
    assert any("not straight ahead" in note for note in turned.notes)
    np.testing.assert_allclose(turned.replace(position=[1, 1, 1]).view[:3, :3], side[:3, :3], atol=1e-12)
    bare = kata.camera(view=side)
    assert any("give look_at" in note for note in bare.notes)
    with pytest.raises(kata.KataError, match="give look_at"):
        bare.replace(orbit=[30, 0])
    for start in (turned, bare.replace(view=side, look_at=POINT)):
        around = start.replace(orbit=[30, 0])
        for moved in (around, start.replace(direction=around.direction)):
            seen = [each.view @ [*POINT, 1] for each in (start, moved)]
            np.testing.assert_allclose(seen[1], seen[0], atol=1e-9)
        assert around.direction[0] - start.direction[0] == pytest.approx(30)


def test_a_mirrored_picture_is_the_mirror_image(stack: kata.Character) -> None:
    toon = {
        "channels": {"shade": {"value": [0.3, 0.2, 0.5]}, "outline.color": {"value": [0, 0, 0]}},
        "outline": {"mode": "hull", "width": 8, "unit": "world_mm"},
    }
    inked = stack.with_material("ink", {"toon": toon, "doubleSided": True})
    for path in stack.parts():
        inked = inked.with_part(path, stack.part(path).replace(material="ink"))
    inked = inked.with_part("head.face", inked.part("chest")).without_part("chest")
    for kind in ("perspective", "off centre", "orthographic"):
        camera = kata.camera(**KINDS[kind])
        mirrored = camera.replace(projection=np.diag([-1, 1, 1, 1]) @ camera.projection)
        assert "the picture is mirrored" in mirrored.notes
        for recipe in ({}, {"shading": "hybrid", "msaa": True}):
            plain, other = (kata.render(inked, each, size=SIZE, recipe=recipe) for each in (camera, mirrored))
            for name, channel in plain.channels.items():
                np.testing.assert_array_equal(other.channels[name], channel[:, ::-1], err_msg=name)


def test_an_outline_moved_back_stays_at_the_farthest_edge(stack: kata.Character) -> None:
    def ink(recess: float, camera: kata.Camera) -> int:
        channels = {"outline.color": {"value": [0, 0, 0]}, "outline.recess": {"value": recess}}
        toon = {"channels": channels, "outline": {"mode": "hull", "width": 20, "unit": "world_mm"}}
        inked = kata.Character().with_material("ink", {"toon": toon})
        inked = inked.with_part("body", stack.part("body").replace(material="ink"))
        image = kata.render(inked, camera, size=(128, 128))
        outside = image.channels["id"][..., 0] < 0
        return int((image.channels["color"][outside][:, :3].sum(-1) < 30).sum())

    for direction in ([0, 0], [40, 10]):
        for fov in (None, 30):
            camera = kata.frame(stack, direction, part="body", fov=fov)
            assert ink(0, camera) == ink(3, camera) > 200


def test_orbit_and_crop_go_on_from_a_camera(stack: kata.Character) -> None:
    camera = kata.frame(stack, [20, 10], fov=30, aspect=WIDE)
    turned = camera.replace(orbit=[25, -40])
    assert turned.direction == pytest.approx([45, -30])
    assert turned.look_at == camera.look_at
    middle = np.array(camera.look_at)
    assert np.linalg.norm(turned.position - middle) == pytest.approx(np.linalg.norm(camera.position - middle))
    assert camera.replace(direction=[45, -30]).position == pytest.approx(turned.position)
    whole = kata.render(stack, camera, size=SIZE)
    part = kata.render(stack, whole.camera.replace(crop=[0.25, 0.5, 0.5, 0.25]), size=(32, 12))
    np.testing.assert_array_equal(part.channels["id"], whole.channels["id"][24:36, 16:48])
    with pytest.raises(kata.KataError, match="look_at"):
        kata.camera(view=VIEW).replace(orbit=[10, 0])


def test_framing_holds_what_it_names_from_any_side_and_cuts_nothing(stack: kata.Character) -> None:
    sizes = set()
    for direction in ([0, 0], [70, 30], [180, -60], [0, 90], [0, -90], [1, 1, 1]):
        for fov in (None, 35):
            camera = kata.frame(stack, direction, part="button", fov=fov, aspect=WIDE)
            points = kata.render(stack, camera, size=SIZE).project(stack.part("button").positions)
            assert (points[:, :2] >= 0).all()
            assert (points[:, :2] <= SIZE).all()
            if fov is None:
                sizes.add(round(camera.height or 0, 9))
    assert len(sizes) == 1
    whole = [kata.frame(stack, [yaw, 10], aspect=0.4).height or 0 for yaw in (0, 50, 200)]
    assert max(whole) - min(whole) < 1e-9
    slender = boxes(one=([-0.1, 0, -0.1], [0.1, 1, 0.1]))
    assert kata.frame(slender, aspect=0.5, margin=0).height == pytest.approx(1)
    behind = kata.render(stack, kata.frame(stack, [180, 0], part="button"), size=SIZE)
    assert {part["path"] for part in behind.summary["parts"] if part["pixels"]} == {"body"}
    both = kata.frame([stack, boxes(far=([2, 0, 0], [3, 1, 1]))])
    assert (both.height or 0) > 3
    with pytest.raises(kata.KataError, match="parts: body, button"):
        kata.frame(stack, part="cape")


def test_a_picture_is_a_camera_and_saves_in_one_call(stack: kata.Character, tmp_path: Path) -> None:
    first = kata.render(stack, kata.camera(position=EYE, look_at=POINT), size=SIZE)
    again = kata.render(stack, first, size=SIZE)
    assert again.camera == first.camera
    np.testing.assert_array_equal(again.channels["id"], first.channels["id"])
    first.save(tmp_path / "a.png")
    assert (tmp_path / "a.png").read_bytes() == first.png("color")
    first.save(tmp_path / "d.png", "depth")
    with pytest.raises(kata.KataError, match=r"\.png"):
        first.save(tmp_path / "a.jpg")


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ({"view": np.eye(3), "projection": LENS}, r"view\[0\]"),
        ({"view": VIEW, "projection": edited(LENS, (1, 2, np.nan))}, r"projection\[1\]\[2\] is not a finite number"),
        ({"view": VIEW.T, "projection": LENS}, r"view\.T"),
        ({"view": LENS @ VIEW}, "matrix="),
        ({"view": VIEW, "projection": edited(LENS, (2, 2, 1), (2, 3, 0))}, "near equals far"),
        ({"view": VIEW, "projection": edited(LENS, (1, 1, 0))}, "y row 1 is empty"),
        ({"view": VIEW, "projection": REVERSED @ LENS}, 'clip="reversed"'),
        ({"view": VIEW, "projection": edited(FLAT, (3, 0, 1), (3, 3, 0), (0, 3, 0.5), (0, 0, 0))}, "at infinity"),
        ({"view": VIEW, "fov": 180}, "between 0 and 180"),
        ({"view": VIEW, "near": -1}, "above 0"),
        ({"view": VIEW, "near": 2, "far": 1}, "far above near"),
        ({"view": VIEW, "fov": 30, "height": 1}, "fov for a perspective"),
        ({"position": POINT, "look_at": POINT}, "coincide"),
        ({"fov": 30}, r"kata\.frame"),
    ],
)
def test_what_cannot_be_a_camera_is_refused_with_the_way_out(given: dict[str, Any], said: str) -> None:
    with pytest.raises(kata.KataError, match=said):
        kata.camera(**given)


def test_an_empty_picture_says_where_the_model_is_and_how_to_see_it(stack: kata.Character) -> None:
    for given, where in (
        ({"position": [0, 1, 3], "look_at": [0, 1, 6]}, "behind the camera"),
        ({"position": [0, 1, 3], "look_at": [9, 1, 2.9]}, "beside the picture"),
        ({"position": [0, 1, 3], "look_at": [0, 1, 0], "far": 1}, "beyond far"),
    ):
        loss = kata.render(stack, kata.camera(**given), size=SIZE).summary["losses"][-1]
        assert where in loss
        call = loss[loss.index("kata.frame(") : loss.index(")", loss.index("kata.frame(")) + 1]
        camera = eval(call, {"kata": kata, "character": stack})  # noqa: S307
        assert (kata.render(stack, camera, size=SIZE).channels["id"][..., 0] >= 0).any()


def test_what_lies_behind_a_perspective_camera_is_said(stack: kata.Character) -> None:
    def said(camera: kata.Camera) -> list[str]:
        losses: list[str] = kata.render(stack, camera, size=SIZE).summary["losses"]
        return [loss for loss in losses if loss.startswith("camera: ")]

    near = kata.camera(position=[0, 1.1, 0.4], look_at=[0, 1.1, 0])
    (loss,) = said(near)
    assert "1 of 4 parts" in loss
    assert "sleeve" in loss
    assert "0.100 m behind" in loss
    assert said(near.replace(position=[0, 1.1, 0.6])) == []
    assert said(near.replace(height=1)) == []


def test_every_function_looks_through_the_camera_it_is_given(stack: kata.Character, tmp_path: Path) -> None:
    camera = kata.camera(view=VIEW, projection=edited(LENS, (0, 2, 0.4)), look_at=None)
    drawn = kata.render(stack, camera, size=SIZE)
    same = json.loads(json.dumps(drawn.summary["camera"]))
    assert kata.preview(drawn, stack)[0].camera == drawn.camera
    assert kata.explain(drawn, [(30, 20)])["camera"] == same
    views: dict[str, Any] = {"views": [camera], "size": SIZE}
    body = stack.part("body")
    moved = stack.with_part("body", body.replace(positions=np.add(body.positions, [0, 0, 1e-3])))
    features = {"all": ["*"]}
    worst = kata.review_metrics(moved, stack, features=features, **views)["views"][0]["features"]["all"]["worst"]
    row, column = worst["pixel"][::-1]
    np.testing.assert_allclose(worst["point"], kata.pick(drawn, [(column, row)])["hits"][0]["point"], atol=1e-5)
    _, sheet = kata.shading_sheet(stack, stack, [camera], size=SIZE)
    assert sheet["cameras"] == [same]
    _, sweep = kata.light_sweep(stack, "body", camera, size=SIZE, settings={"yaw": [0], "pitch": [0]})
    assert sweep["camera"] == same
    still = tmp_path / "still.png"
    kata.render_video(stack, {"still": {}}, still, size=SIZE, camera=camera, label=False)
    turning = camera.replace(look_at=camera.position + np.array(POINT) - EYE)
    turned = tmp_path / "turned.png"
    table = {"turntable": {"frames": 1, "start": 70}}
    kata.render_video(stack, table, turned, size=SIZE, camera=turning, label=False)
    loose = tmp_path / "loose.png"
    kata.render_video(stack, table, loose, size=SIZE, camera=camera, label=False)
    ends = np.concatenate([stack.part(path).positions for path in stack.parts()])
    middle = kata.camera(view=VIEW, projection=camera.projection, look_at=(ends.min(0) + ends.max(0)) / 2)
    for file, seen in (
        (still, camera), (turned, turning.replace(orbit=[70, 0])), (loose, middle.replace(orbit=[70, 0])),
    ):  # fmt: skip
        tile = kata.render(stack, seen, size=SIZE).channels["color"][..., :3]
        np.testing.assert_array_equal(pixels(file, SIZE), tile)


def test_a_bone_is_framed_by_the_vertices_that_follow_it(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    camera = kata.frame(character, bone="neck", mapping={"bones": {"neck": "head"}})
    assert camera == kata.frame(character, bone="head")
    assert (camera.look_at or [0, 0])[1] > 1.4
    with pytest.raises(ValueError, match="no joint tail for bone tail"):
        kata.frame(character, bone="tail")


def test_the_command_line_prints_cameras_and_takes_them_back(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    character, _ = kata.load(sample_glb)
    framed = cli_json("view", "frame", sample_glb, "--direction=[30,-20]", "--part=hair.tail", "--fov=25")
    camera = kata.frame(character, [30, -20], part="hair.tail", fov=25)
    assert {key: framed[key] for key in framed if key != "derived"} == json.loads(json.dumps(camera.to_dict()))
    assert framed["derived"]["fov"] == pytest.approx(25)
    (tmp_path / "camera.json").write_text(json.dumps(framed | {"fov": 12}))
    out = tmp_path / "view.png"
    render = ("view", "render", sample_glb, out, "--size=[32,32]")
    drawn = cli_json(*render, f"--camera={tmp_path}/camera.json")
    assert drawn["camera"]["projection"] == camera.replace(fov=12).projection.tolist()
    again = cli_json(*render, f"--camera={json.dumps(drawn['camera'])}")
    assert again["camera"] == drawn["camera"]
    made = cli_json("view", "camera", "--position=[0,1,3]", "--look_at=[0,1,0]", "--height=2")
    assert made["view"] == kata.camera(position=[0, 1, 3], look_at=[0, 1, 0]).view.tolist()
    assert made["derived"]["height"] == 2
