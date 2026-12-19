"""A part receives motion from its generator or from its surface connection."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.test_freeform_refresh import BASE, CHILD, OTHER, PART, SOURCE, STEP, pair, tile

CONFLICT = r"freeform.*reads.*edit_connection.*detach"


def link(c: kata.Character, path: str, support: str) -> kata.Edit:
    return kata.edit_connection(
        c, path, {"id": "link", "support": support, "point_ids": c.part(path).point_ids.tolist()}
    )


def height(c: kata.Character, path: str) -> float:
    return float(c.part(path).positions[0, 2])


def surface(z: float, lift: float) -> kata.Part:
    return tile(z=0.01 + 2 * z + lift * (1 + z))


def scene(route: str) -> kata.Character:
    root = kata.Character().with_part(BASE, tile())
    start = kata.deform(root, displacements={BASE: [[0, 0, 0.001]] * 6})
    source = {**SOURCE, "params": {"lift": 0.0}}
    if route in {"generator", "indirect"}:
        parent = kata.freeform(start, PART, surface(0.001, 0), source=source)
    else:
        raw = start.with_part(PART, tile(z=0.011))
        parent = kata.layer_bind(raw, PART, {"driver": BASE}) if route == "layer" else link(raw, PART, BASE)
    band = kata.freeform(parent, OTHER, tile(z=0.02))
    reads = [OTHER] if route == "indirect" else []
    child = kata.freeform(band, CHILD, tile(z=0.03), source={**source, "reads": reads})
    return child.value if reads else link(child, CHILD, OTHER).value


def test_pending_sample_does_not_prevent_revising_the_deform() -> None:
    edit = kata.deform(scene("generator"), displacements={BASE: [[0, 0, 0.002]] * 6})
    summary = edit.receipt.summary()
    assert "pending freeform sample" in summary
    assert "cannot be revised later" not in summary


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
        self.target = BASE
        self.held: float | None = 0.02
        self.gap = 0.0

    def reopen(self) -> None:
        self.c.save(self.file)
        self.c = kata.load(self.file)[0]

    def answer(self, limit: int) -> None:
        for _ in range(limit):
            jobs = kata.recipe(self.c)["requests"]
            if not jobs:
                break
            job = jobs[self.rng.integers(len(jobs))]
            assert "reference" not in job
            lift = job["params"]["lift"]
            if job["path"] == PART:
                part = surface(height(self.c, BASE), lift)
            else:
                base = height(self.c, OTHER) if job["reads"] else 0.02
                part = tile(z=base + 0.01 + lift)
            self.c = kata.freeform(self.c, job["path"], part).value

    def band(self) -> float:
        return self.held if self.held is not None else height(self.c, self.target) + self.gap

    def connect(self, action: str) -> None:
        # Keep only the gap at binding or the last held height, independently
        # of how often a driver changes and how many requests are unanswered.
        before = self.band()
        if action in {"add", "retarget"}:
            self.target = PART if self.target == BASE else BASE
            self.held = None
            self.gap = before - height(self.c, self.target)
            self.c = link(self.c, OTHER, self.target).value
        else:
            self.held = None if action == "resume" else before
            patch = {"detach": True} if action == "detach" else {"paused": action == "pause"}
            self.c = kata.edit_connection(self.c, OTHER, {"id": "link", **patch}).value
        if action == "pause":
            with pytest.raises(ValueError, match=CONFLICT):
                kata.revise(self.c, OTHER, STEP, SOURCE)
        np.testing.assert_allclose(self.c.part(OTHER).positions, tile(z=self.band()).positions, atol=2e-7)

    def compare(self) -> None:
        z = height(self.c, BASE)
        parent = surface(z, self.lift[PART]) if self.generated else tile(z=0.01 + z)
        if not self.frozen:
            np.testing.assert_allclose(
                self.c.part(PART).positions, parent.positions + np.array([0, 0, self.edit]), atol=2e-7
            )
        for name, target in ((OTHER, self.band()), (CHILD, self.band() + 0.01 + self.lift[CHILD])):
            np.testing.assert_allclose(
                self.c.part(name).positions,
                tile(z=target).positions,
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
        cycles = [
            ["add", "pause", "resume", "retarget", "detach"],
            ["add", "retarget", "pause", "detach"],
            ["add", "pause", "retarget", "detach"],
        ]
        self.rng.shuffle(cycles)
        links = [action for cycle in cycles for action in cycle]
        actions = actions * 2 + ["connect"] * len(links)
        self.rng.shuffle(actions)
        for i, action in enumerate(actions):
            if action == "connect":
                self.connect(links.pop(0))
            elif action == "save":
                self.reopen()
            elif action == "single":
                self.answer(1)
            elif action == "batch":
                self.answer(10)
                assert not kata.recipe(self.c)["requests"]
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


@pytest.mark.parametrize("support", [BASE, PART, OTHER])
def test_generator_reading_parts_cannot_also_follow_a_surface(support: str) -> None:
    c = link(pair().with_part(OTHER, tile(z=0.02)), OTHER, BASE)
    pin = kata.freeform(c, CHILD, tile(z=0.03), source=SOURCE)
    with pytest.raises(ValueError, match=CONFLICT):
        link(pin, CHILD, support)
    assert not kata.connections(pin, CHILD)["connections"]


@pytest.mark.parametrize("state", ["active", "paused", "frozen"])
def test_attaching_first_cannot_bypass_the_rule(tmp_path: Path, state: str) -> None:
    c = link(kata.freeform(pair(), CHILD, tile(z=0.03)), CHILD, PART)
    if state == "paused":
        c = kata.edit_connection(c, CHILD, {"id": "link", "paused": True})
    if state == "frozen":
        c = kata.revise(c, CHILD, "edit_connection#1", freeze=True)
    c.value.save(tmp_path / "bound.glb")
    saved = kata.load(tmp_path / "bound.glb")[0]
    with pytest.raises(ValueError, match=CONFLICT):
        kata.freeform(saved, CHILD, tile(z=0.03), source=SOURCE)
    with pytest.raises(ValueError, match=CONFLICT):
        kata.revise(saved, CHILD, STEP, SOURCE)
    plan = kata.revise(saved, CHILD, STEP, SOURCE, dry_run=True)
    assert any("detach" in msg for msg in plan.receipt["impact"]["conflicts"])
    assert not plan.receipt["requests"]


def test_one_submission_per_resize_and_explicit_replacement_stays_visible() -> None:
    pin = kata.freeform(pair(), CHILD, tile(z=0.03), source=SOURCE)
    with pytest.raises(ValueError, match=CONFLICT):
        link(pin, CHILD, PART)
    local = kata.freeform(pin, CHILD, tile(z=0.03), source={**SOURCE, "reads": []})
    c = link(local, CHILD, PART)
    changed = kata.revise(c, PART, STEP, {"params": {"size": 0.06}})
    first = kata.freeform(changed, PART, tile(z=0.06))
    assert not first.receipt["requests"]
    again = kata.freeform(first, PART, tile(z=0.06))
    np.testing.assert_allclose(again.part(CHILD).positions[:, 2], 0.08, atol=1e-7)
    source = {**SOURCE, "params": {"size": 0.08}}
    done = kata.freeform(again, PART, tile(z=0.08), source=source)
    assert not done.receipt["requests"]
    assert kata.recipe(done, PART)["steps"][0]["params"]["params"] == source["params"]
    np.testing.assert_allclose(done.part(PART).positions[:, 2], 0.08)
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.10, atol=1e-7)


def test_detach_then_let_the_generator_follow_the_support() -> None:
    band = link(kata.freeform(pair(), OTHER, tile(z=0.02)), OTHER, BASE)
    pin = link(kata.freeform(band, CHILD, tile(z=0.03)), CHILD, OTHER)
    unlinked = kata.edit_connection(pin, CHILD, {"detach": True})
    c = kata.freeform(unlinked, CHILD, tile(z=0.03), source={**SOURCE, "reads": [OTHER]})
    moved = kata.deform(c, displacements={BASE: [[0, 0, 0.02]] * 6})
    d = kata.freeform(moved, CHILD, tile(z=0.05))
    for patch in ({"paused": True}, {"detach": True}):
        edited = kata.edit_connection(d, OTHER, {"id": "link", **patch})
        np.testing.assert_allclose(edited.part(CHILD).positions[:, 2], 0.05, atol=1e-7)
        updated = kata.freeform(edited, CHILD, tile(z=height(edited, OTHER) + 0.01))
        np.testing.assert_allclose(updated.part(CHILD).positions[:, 2], 0.05, atol=1e-7)


def test_switch_after_motion_replaces_detached_placement_but_keeps_later_sculpt(tmp_path: Path) -> None:
    start = kata.Character().with_part(BASE, tile())
    pin = link(kata.freeform(start, CHILD, tile(z=0.03)), CHILD, BASE)
    moved = kata.deform(pin, displacements={BASE: [[0, 0, 0.02]] * 6})
    edited = kata.sculpt(moved, CHILD, "lift", {"grab": [0, 0, 0.004]}, {})
    detached = kata.edit_connection(edited, CHILD, {"detach": True})
    np.testing.assert_allclose(detached.part(CHILD).positions[:, 2], 0.054, atol=1e-7)
    waiting = kata.revise(detached, CHILD, STEP, SOURCE)
    waiting.value.save(tmp_path / "switch.glb")
    saved = kata.load(tmp_path / "switch.glb")[0]
    placed = kata.freeform(saved, CHILD, tile(z=0.05))
    np.testing.assert_allclose(placed.part(CHILD).positions[:, 2], 0.054, atol=1e-7)
    assert any("detached" in w for w in placed.receipt.warnings)
    more = kata.deform(placed, displacements={BASE: [[0, 0, 0.01]] * 6})
    done = kata.freeform(more, CHILD, tile(z=0.06))
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.064, atol=1e-7)
