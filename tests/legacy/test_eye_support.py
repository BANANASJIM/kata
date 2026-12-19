"""Eye rigs over constructions the caller brings: the lids close over its own parts."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.synthetic import eye_design, head_design

FACE = "head.face"
SIDES = (("L", 1.0), ("R", -1.0))


def head() -> kata.Character:
    return kata.head_surface(kata.Character(), FACE, design=head_design()).value


def rims(c: kata.Character) -> dict[str, np.ndarray]:
    """Each opening's rim: the open boundary of the face through its corner landmarks."""
    face = c.part(FACE)
    loops = native.boundary_loops(face.positions, face.indices)

    def corner(name: str) -> int:
        triangle, weights = face.landmarks[name]
        return int(face.indices[triangle][int(np.argmax(weights))])

    return {
        side: face.positions[next(loop for loop in loops if corner(f"eye.{side}.inner") in loop)] for side, _ in SIDES
    }


def sphere(center: np.ndarray, radius: float, rings: int = 18, segments: int = 36) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0, np.pi, rings + 1)[1:-1]
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    body = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3)
    points = np.vstack([[0, 0, 1], body, [0, 0, -1]]) * radius + center
    faces = [[0, 1 + (j + 1) % segments, 1 + j] for j in range(segments)]
    for i in range(rings - 2):
        for j in range(segments):
            a, b = 1 + i * segments + j, 1 + i * segments + (j + 1) % segments
            faces += [[a, b, b + segments], [a, b + segments, a + segments]]
    last = len(points) - 1
    base = 1 + (rings - 2) * segments
    faces += [[last, base + j, base + (j + 1) % segments] for j in range(segments)]
    return points, np.array(faces)


def disk(center: np.ndarray, radius: float, rings: int = 6, segments: int = 36) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rows = [np.zeros((1, 3))] + [
        np.stack([np.cos(angles), np.sin(angles), np.zeros(segments)], -1) * radius * r / rings
        for r in range(1, rings + 1)
    ]
    points = np.vstack(rows) + center
    faces = [[0, 1 + j, 1 + (j + 1) % segments] for j in range(segments)]
    for r in range(rings - 1):
        for j in range(segments):
            a, b = 1 + r * segments + j, 1 + r * segments + (j + 1) % segments
            faces += [[a, b + segments, b], [a, a + segments, b + segments]]
    return points, np.array(faces)


def behind(rim: np.ndarray, radius: float, gap: float) -> np.ndarray:
    """The center of a ball of this radius whose front clears every rim point by the gap."""
    xy = rim[:, :2].mean(0)
    reach = np.sqrt(np.maximum((radius + gap) ** 2 - ((rim[:, :2] - xy) ** 2).sum(1), 0))
    return np.array([*xy, (rim[:, 2] - reach).min()])


def joints(c: kata.Character) -> list[str]:
    skeleton = c.skeleton
    assert skeleton is not None
    return list(skeleton.names)


def bound(c: kata.Character, path: str, side: str) -> kata.Character:
    joint = joints(c).index(f"eye.{side}")
    part = c.part(path)
    count = len(part.positions)
    return c.with_part(path, part.replace(joints=[[joint, 0, 0, 0]] * count, weights=[[1.0, 0, 0, 0]] * count))


def balls(forward: float = 0.0) -> tuple[kata.Character, dict[str, np.ndarray], float]:
    """Whole eyeballs behind each opening, as many games build them, optionally moved forward by opening widths."""
    c = head()
    rim = rims(c)
    width = np.ptp(rim["L"][:, 0])
    radius = 0.55 * width
    centers = {}
    for side, _ in SIDES:
        centers[side] = behind(rim[side], radius, 0.02 * width) + np.array([0, 0, forward * width])
        points, faces = sphere(centers[side], radius)
        part = kata.Part(
            points,
            faces,
            regions={
                f"eye.{side}.iris": np.flatnonzero(points[faces].mean(1)[:, 2] > centers[side][2] + 0.85 * radius)
            },
        )
        c = c.with_part(f"ball.{side}", part)
    return c, centers, radius


def cards() -> tuple[kata.Character, float]:
    """A flat back wall fixed to the head and an iris card in front of it, as in many games."""
    c = head()
    rim = rims(c)
    width = np.ptp(rim["L"][:, 0])
    for side, _ in SIDES:
        center = np.array([*rim[side][:, :2].mean(0), rim[side][:, 2].min()])
        wall, wall_faces = disk(center - [0, 0, 0.45 * width], 0.75 * width)
        iris, iris_faces = disk(center - [0, 0, 0.3 * width], 0.25 * width)
        c = c.with_part(f"wall.{side}", kata.Part(wall, wall_faces))
        c = c.with_part(f"card.{side}", kata.Part(iris, iris_faces))
    return c, width


BALLS = {"parts": ["ball.L", "ball.R"]}
CARDS = {"parts": ["wall.L", "wall.R", "card.L", "card.R"], "pivot": [0, 0, -1.2]}
POSES = eye_design()["lid_poses"]


def rigged_balls(forward: float = 0.0) -> tuple[kata.Character, dict[str, np.ndarray], float]:
    c, centers, radius = balls(forward)
    c = kata.eye_rig(c, design={"support": BALLS, "lid_poses": POSES}).value
    for side, _ in SIDES:
        c = bound(c, f"ball.{side}", side)
    return kata.eye_rig(c, design={}).value, centers, radius


def crossings(c: kata.Character, parts: list[str], yaw: float = 0, pitch: float = 0, blink: float = 0) -> int:
    pose = kata.evaluate(kata.pose(c, kata.eye_gaze(c, yaw=yaw, pitch=pitch, blink=blink)))
    total = 0
    for name in parts:
        hits = native.intersecting_faces(pose[FACE], c.part(FACE).indices, pose[name], c.part(name).indices, touch=0)
        total += len(hits["crossing"])
    return total


@pytest.mark.gpu
def test_lids_close_over_whole_eyeballs_that_turn_with_their_joints() -> None:
    c, centers, radius = rigged_balls()
    world = kata.world_matrices(c)
    names = joints(c)
    for side, _ in SIDES:
        pivot = world[names.index(f"eye.{side}"), :3, 3]
        assert np.linalg.norm(pivot - centers[side]) < 0.1 * radius
    receipt = kata.eye_rig(c, design={}).receipt
    assert not any("protrude" in w for w in receipt["warnings"])
    assert {f"eye.{side} support surface deviation" for side, _ in SIDES} <= {row["name"] for row in receipt["effects"]}
    parts = ["ball.L", "ball.R"]
    for gaze in ({}, {"blink": 0.5}, {"blink": 1.0}, {"yaw": 15, "blink": 0.7}, {"pitch": -15, "blink": 1.0}):
        assert crossings(c, parts, **gaze) == 0, gaze
    turned = kata.evaluate(kata.pose(c, kata.eye_gaze(c, yaw=15)))
    rest = kata.evaluate(c)
    for side, _ in SIDES:
        part = c.part(f"ball.{side}")
        front = np.unique(part.indices[part.regions[f"eye.{side}.iris"]])
        assert (turned[f"ball.{side}"][front] - rest[f"ball.{side}"][front])[:, 0].mean() > 0
    travel = kata.face_measure(c)["eyes"]["L"]["iris_travel"]
    assert travel["left"][0] > 0 > travel["right"][0]
    shut = kata.evaluate(kata.pose(c, kata.eye_gaze(c, blink=1)))[FACE]
    assert not np.allclose(shut, rest[FACE])
    for pose in ("eye.wide", "eye.smile.L", "eye.wink.R"):
        assert pose in c.part(FACE).morphs


@pytest.mark.gpu
def test_a_card_eye_turns_about_the_given_pivot_and_keeps_joints_it_is_told_to(tmp_path: Path) -> None:
    c, width = cards()
    c = kata.eye_rig(c, design={"support": CARDS, "lid_poses": POSES}).value
    for side, _ in SIDES:
        c = bound(c, f"card.{side}", side)
    built = kata.eye_rig(c, design={})
    c = built.value
    assert not any("protrude" in w for w in built.receipt["warnings"])
    parts = ["wall.L", "wall.R", "card.L", "card.R"]
    for gaze in ({"blink": 1.0}, {"yaw": -15, "blink": 0.6}, {"pitch": 15, "blink": 0.4}):
        assert crossings(c, parts, **gaze) == 0, gaze
    names = joints(c)
    pivot = kata.world_matrices(c)[names.index("eye.L"), :3, 3]
    up, down = (kata.evaluate(kata.pose(c, kata.eye_gaze(c, pitch=p)))["card.L"][0] for p in (15, -15))
    assert up[1] - down[1] == pytest.approx(
        2 * np.sin(np.radians(15)) * (c.part("card.L").positions[0, 2] - pivot[2]), rel=0.05
    )
    deeper = kata.eye_rig(c, design={"support": {**CARDS, "pivot": [0, 0, -1.4]}}).value
    moved = kata.world_matrices(deeper)[names.index("eye.L"), :3, 3] - pivot
    np.testing.assert_allclose(moved, [0, 0, -0.2 * width], atol=0.01 * width)
    kept = kata.eye_rig(c, design={"support": {**CARDS, "pivot": "joint"}}).value
    np.testing.assert_array_equal(kata.world_matrices(kept), kata.world_matrices(c))
    ink = kata.eye_layers(c, groups=["ink"])
    assert {"eye.lashes", "eye.line"} <= set(ink.parts())
    path = tmp_path / "cards.glb"
    ink.value.save(path)
    loaded, _ = kata.load(path)
    again = kata.eye_rig(loaded, design={})
    np.testing.assert_allclose(
        again.part(FACE).morphs["eye.blink"].positions, c.part(FACE).morphs["eye.blink"].positions, atol=1e-7
    )


def test_editing_the_head_refits_the_lids_over_the_same_parts() -> None:
    c, _, _ = rigged_balls()
    wider = kata.revise(c, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 44}}})
    assert not np.allclose(wider.part(FACE).morphs["eye.blink"].positions, c.part(FACE).morphs["eye.blink"].positions)
    assert wider.receipt["orphans"] == 0


def test_requests_that_cannot_build_name_what_to_give() -> None:
    c, _, _ = balls()
    with pytest.raises(ValueError, match="eye_presets"):
        kata.eye_rig(c)
    with pytest.raises(ValueError, match="eye_presets"):
        kata.eye_layers(c, design={"iris_width": 0.6})
    with pytest.raises(ValueError, match="not the face"):
        kata.eye_rig(c, design={"support": {"parts": [FACE]}})
    with pytest.raises(ValueError, match="anatomy"):
        kata.eye_rig(c, design={"support": BALLS, "anatomy": eye_design()["anatomy"]})
    with pytest.raises(ValueError, match="joint"):
        kata.eye_rig(c, design={"support": {**BALLS, "pivot": "joint"}})
    with pytest.raises(ValueError, match="cover"):
        kata.eye_rig(c, design={"support": {"parts": ["ball.R"]}})
    flat, _ = cards()
    with pytest.raises(ValueError, match="flat"):
        kata.eye_rig(flat, design={"support": {"parts": ["wall.L", "wall.R"]}})
    built = kata.eye_layers(head(), design=eye_design())
    with pytest.raises(ValueError, match="built from"):
        kata.eye_rig(built, design={"support": {"parts": ["eye.sclera"]}, "anatomy": None})
    rigged = kata.eye_rig(c, design={"support": BALLS}).value
    with pytest.raises(ValueError, match="ink and brows"):
        kata.eye_layers(rigged)


def test_presets_are_data_the_caller_passes() -> None:
    presets = kata.data("eye_presets")
    assert {"eyes/start", "eyes/moving"} <= set(presets)
    for preset in presets.values():
        assert preset["description"]
    start = kata.eye_layers(head(), design=presets["eyes/start"]["design"])
    assert start.receipt["resolved"]["design"]["anatomy"] == presets["eyes/start"]["design"]["anatomy"]
    moving = kata.eye_layers(head(), design=presets["eyes/moving"]["design"])
    assert "retract.L" in moving.part("eye.sclera").morphs


@pytest.mark.parametrize("forward", [0.05, 0.08])
@pytest.mark.gpu
def test_parts_that_show_through_the_closed_lids_are_reported(forward: float) -> None:
    c, _, _ = rigged_balls(forward)
    assert crossings(c, ["ball.L", "ball.R"], blink=1.0) > 0
    warnings = kata.eye_rig(c, design={}).receipt["warnings"]
    for side, _ in SIDES:
        assert any(f"eye.{side}" in w and "protrude" in w and "eye.blink" in w and "mm" in w for w in warnings)


def test_a_preset_or_a_whole_design_takes_the_rig_off_its_support_parts() -> None:
    c, _, _ = rigged_balls()
    moving = kata.eye_rig(c, design=kata.data("eye_presets")["eyes/moving"]["design"])
    assert moving.receipt["design"]["support"] is None
    assert moving.receipt["design"]["anatomy"] is None
    start = kata.data("eye_presets")["eyes/start"]["design"]
    fixed = kata.eye_rig(c, design=start)
    assert fixed.receipt["design"]["support"] is None
    assert fixed.receipt["design"]["anatomy"] == start["anatomy"]
    fit = kata.eye_fit(
        [(0, 0), (50, -20), (100, 0)],
        [(0, 0), (50, 20), (100, 0)],
        prior=kata.data("eye_presets")["eyes/moving"]["design"],
    )["design"]
    assert kata.eye_rig(c, design=fit).receipt["design"]["support"] is None
    back = kata.eye_rig(fixed.value, design={"support": BALLS})
    assert back.receipt["design"]["support"]["parts"] == BALLS["parts"]
    assert back.receipt["design"]["anatomy"] is None
    assert "eye.sclera" not in back.parts()
    with pytest.raises(ValueError, match="support=None"):
        kata.eye_rig(c, design={"support": BALLS, "anatomy": start["anatomy"]})
    with pytest.raises(ValueError, match="joint"):
        kata.eye_rig(c, design={"support": {**BALLS, "pivot": "joints"}})


def test_a_drawn_opening_reshapes_the_rim_over_support_parts() -> None:
    c, _, _ = balls()
    trace = kata.eye_fit([(20, 50), (75, 25), (120, 45)], [(20, 50), (40, 65), (75, 75), (120, 45)])["trace"]
    plain = kata.eye_rig(c, design={"support": BALLS})
    drawn = kata.eye_rig(c, design={"support": BALLS, "contour": trace["contour"]})
    assert not np.allclose(plain.part(FACE).positions, drawn.part(FACE).positions)
    np.testing.assert_array_equal(plain.part(FACE).positions, c.part(FACE).positions)
