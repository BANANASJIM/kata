"""The same final inputs must produce the same geometry through every edit history."""

from pathlib import Path

import numpy as np
import pytest

import kata
from tests.test_freeform_refresh import BASE, CHILD, OTHER, PART, SOURCE, STEP, link, tile


def sample(path: str, z: float, lift: float) -> kata.Part:
    # The two builders need not respond to the driver alike. Even the
    # independent effect of lift depends on the current input.
    return tile(z=0.01 + 2 * z + lift * (1 + z) if path == PART else 0.03 + z + lift)


def scene(route: str) -> kata.Character:
    root = kata.Character().with_part(BASE, tile())
    start = kata.deform(root, displacements={BASE: [[0, 0, 0.001]] * 6})
    source = {**SOURCE, "params": {"lift": 0.0}}
    if route in {"generator", "indirect"}:
        parent = kata.freeform(start, PART, sample(PART, 0.001, 0), source=source)
    else:
        raw = start.with_part(PART, tile(z=0.011))
        parent = kata.layer_bind(raw, PART, {"driver": BASE}) if route == "layer" else link(raw, PART, BASE)
    support = PART
    if route == "indirect":
        parent = link(parent.with_part(OTHER, tile(z=0.020)), OTHER, PART)
        support = OTHER
    return link(kata.freeform(parent, CHILD, sample(CHILD, 0.001, 0), source=source), CHILD, support).value


class History:
    def __init__(self, initial: kata.Character, route: str, seed: int, file: Path) -> None:
        self.rng = np.random.default_rng(seed)
        self.c = initial
        self.route = route
        self.generated = route in {"generator", "indirect"}
        self.seed = seed
        self.file = file
        self.lift = {PART: 0.0, CHILD: 0.0}
        self.edit = 0.0
        self.frozen = False
        self.step = kata.recipe(initial, PART)["steps"][-1]["step"]

    def reopen(self) -> None:
        self.c.save(self.file)
        self.c = kata.load(self.file)[0]

    def answer(self, limit: int) -> None:
        for _ in range(limit):
            jobs = kata.recipe(self.c)["requests"]
            if not jobs:
                break
            job = jobs[self.rng.integers(len(jobs))]
            z = float(self.c.part(BASE).positions[0, 2])
            part = sample(job["path"], z, job["params"]["lift"])
            self.c = kata.freeform(self.c, job["path"], part).value

    def compare(self) -> None:
        # Construct the target directly, without any replay or connections.
        z = float(self.c.part(BASE).positions[0, 2])
        own = self.lift[PART] * (1 + z) if self.generated else 0.0
        parent = sample(PART, z, self.lift[PART]) if self.generated else tile(z=0.01 + z)
        child = sample(CHILD, z, self.lift[CHILD] + own)
        for name, direct in ((PART, parent), (CHILD, child)):
            np.testing.assert_allclose(
                self.c.part(name).positions,
                direct.positions + np.array([0, 0, self.edit]),
                atol=2e-7,
                err_msg=f"{self.route} {self.seed} {name}",
            )

    def change(self, action: str, i: int) -> None:
        delta = float(self.rng.uniform(-0.01, 0.01))
        rows = {BASE: [[0, 0, delta]] * 6}
        c = self.c
        if action == "deform":
            self.c = kata.deform(c, displacements=rows).value
        elif action == "revise":
            self.c = kata.revise(c, BASE, "deform#1", {"displacements": rows}).value
        elif action == "sculpt":
            self.c = kata.sculpt(c, BASE, f"s{i}", {"grab": [0, 0, delta]}, {}).value
        elif action == "freeze":
            self.frozen = not self.frozen
            self.c = kata.revise(c, PART, self.step, freeze=self.frozen).value
        elif action == "edit":
            self.edit += delta
            self.c = kata.sculpt(c, PART, f"e{i}", {"grab": [0, 0, delta]}, {}).value
        elif action != PART or not self.frozen:
            self.lift[action] = delta
            self.c = kata.revise(c, action, STEP, {"params": {"lift": delta}}).value

    def run(self) -> None:
        actions = ["deform", "revise", "sculpt", "freeze", "freeze", "save", "single", "batch", CHILD, "edit"]
        if self.generated:
            actions += [PART, PART]
        actions *= 2
        self.rng.shuffle(actions)
        for i, action in enumerate(actions):
            if action == "save":
                self.reopen()
            elif action == "single":
                self.answer(1)
            elif action == "batch":
                self.answer(10)
                assert not kata.recipe(self.c)["requests"]
                if not self.frozen:
                    self.compare()
            else:
                self.change(action, i)
        assert not self.frozen
        self.answer(10)
        assert not kata.recipe(self.c)["requests"]
        self.compare()
        self.reopen()
        self.compare()


@pytest.mark.parametrize("route", ["layer", "connection", "generator", "indirect"])
def test_edit_histories_match_direct_build(tmp_path: Path, route: str) -> None:
    initial = scene(route)
    for seed in range(40):
        History(initial, route, seed, tmp_path / "history.glb").run()


def test_reference_survives_reopen_and_uses_the_same_input_as_the_requested_shape(tmp_path: Path) -> None:
    c = scene("generator")
    resize = kata.revise(c, PART, STEP, {"params": {"lift": 0.015}})
    moved = kata.deform(resize, displacements={BASE: [[0, 0, 0.02]] * 6})
    primary = kata.freeform(moved, PART, sample(PART, 0.021, 0.015))
    jobs = primary.receipt["requests"]
    assert jobs[0]["reference"]
    assert jobs[0]["params"] == {"lift": 0.0}
    primary.value.save(tmp_path / "pair.glb")
    saved = kata.load(tmp_path / "pair.glb")[0]
    assert kata.recipe(saved)["requests"] == jobs
    pin = kata.freeform(saved, CHILD, sample(CHILD, 0.021, 0))
    done = kata.freeform(pin, PART, sample(PART, 0.021, 0))
    assert not done.receipt["requests"]
    np.testing.assert_allclose(done.part(PART).positions, primary.part(PART).positions)
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.051 + 0.015 * 1.021, atol=1e-7)
    # A new input between answers invalidates both samples.
    again = kata.sculpt(saved, BASE, "move", {"grab": [0, 0, 0.01]}, {})
    first = again.receipt["requests"][0]
    assert first["params"] == {"lift": 0.015}
    assert not first.get("reference")
    back = kata.revise(done, PART, STEP, {"params": {"lift": 0.0}})
    restored = kata.freeform(back, PART, sample(PART, 0.021, 0))
    assert not restored.receipt["requests"]
    np.testing.assert_allclose(restored.part(CHILD).positions[:, 2], 0.051, atol=1e-7)


def test_binding_starts_at_the_visible_support_then_follows_local_changes() -> None:
    start = kata.edit_connection(scene("layer"), CHILD, {"detach": True})
    shaped = kata.sculpt(start, PART, "a", {"grab": [0, 0, 0.004]}, {})
    bound = link(shaped, CHILD, PART)
    np.testing.assert_allclose(bound.part(CHILD).positions, start.part(CHILD).positions)
    moved = kata.deform(bound, displacements={BASE: [[0, 0, 0.02]] * 6})
    edited = kata.revise(moved, PART, "layer_bind#0", {"layer": {"offsets": [[0, 0, 0.015]] * 6}})
    frozen = kata.revise(edited, PART, "layer_bind#0", freeze=True)
    done = kata.freeform(frozen, CHILD, sample(CHILD, 0.021, 0))
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.056, atol=1e-7)


def test_reject_an_opaque_support_with_a_second_unshared_input() -> None:
    start = kata.Character().with_part(BASE, tile()).with_part("wall", tile(z=0.08))
    support = kata.freeform(start, PART, tile(), source={**SOURCE, "reads": [BASE, "wall"]})
    driven = kata.freeform(support, CHILD, tile(z=0.03), source=SOURCE)
    with pytest.raises(ValueError, match="Read the support directly"):
        link(driven, CHILD, PART)


def test_nonuniform_input_and_resize_match_a_single_ordinary_surface_transfer() -> None:
    def surface(c: kata.Character, size: float) -> kata.Part:
        xyz = c.part(BASE).positions.copy()
        xyz[:, 0] *= 1 + size
        xyz[:, 2] = 0.01 + 2 * xyz[:, 2] + size * xyz[:, 0]
        return tile().replace(positions=xyz)

    start = scene("generator")
    resized = kata.revise(start, PART, STEP, {"params": {"lift": 0.1}})
    moved = kata.deform(resized, displacements={BASE: [[0, 0.001 * i, 0.003 * i] for i in range(6)]})
    current = surface(moved, 0.1)
    rest = surface(moved, 0)
    child = tile().replace(positions=moved.part(BASE).positions + np.array([0.0, 0.0, 0.03]))
    a = kata.freeform(moved, CHILD, child)
    b = kata.freeform(a, PART, current)
    done = kata.freeform(b, PART, rest)
    assert not done.receipt["requests"]

    # Direct build at the final driver with only the independent resize left.
    raw = kata.Character().with_part(PART, rest).with_part(CHILD, child)
    # Use the same attachment sites. A new nearest-point search can choose
    # other triangles on a tilted surface.
    site = kata.connections(start, CHILD, details=True)["connections"][0]
    capture = {key: site[key] for key in ("id", "support", "point_ids", "support_ids", "bary")}
    locked = kata.edit_connection(raw, CHILD, {**capture, "keep_offset": True})
    direct = kata.deform(locked, displacements={PART: current.positions - rest.positions})
    np.testing.assert_allclose(done.part(CHILD).positions, direct.part(CHILD).positions, atol=2e-7)
