import json
from pathlib import Path

import numpy as np
import pytest
from examples import whale
from examples.hair import PATH, design, longer
from examples.hair_volume import Frame, fit, hints, measure

import kata


def test_reuse_waves_and_keep_the_crossed_fringe() -> None:
    bob = design(kata.Character(), rose=False)
    waves = design(kata.Character(), rose=True)
    changed = longer(bob, waves)
    assert changed.receipt["rebuilt"]
    assert all(name.startswith(("fall.", "silk.")) for name in changed.receipt["rebuilt"])
    for name, expected in [("sweep", bob), ("fall.0", waves)]:
        part = changed.part(PATH)
        other = expected.part(PATH)
        np.testing.assert_array_equal(
            part.positions[part.indices[part.regions[name]]], other.positions[other.indices[other.regions[name]]]
        )


def test_sheet_parameters_are_advisory_and_measured_from_geometry() -> None:
    frame = Frame.on(kata.Character())
    sheet = json.loads(whale.DRAWING.read_text())
    stats = {"lowest": {"q": [1, 2, 3, 4, 5]}, "guide_aspect": {"q": [0, 0.1, 0.2, 0.3, 0.4]}}
    draft, final = whale.design(kata.Character(), sheet, stats)
    assert "fringe.cross" not in draft.part(PATH).regions
    assert "fringe.cross" in final.part(PATH).regions
    assert draft.part(PATH).source
    first = measure(draft, PATH, frame)
    assert hints(first, stats)["lowest"]["outside"]
    assert first["lowest"] == pytest.approx(sheet["targets"]["lowest"], rel=0.01)
    after = measure(final, PATH, frame)
    assert after.keys() == {"frontR", "sideR", "rearR", "topR", "lowest", "width-4.0"}
    short = fit(final, PATH, frame, {"lowest": after["lowest"] / 2})
    values = measure(short, PATH, frame)
    assert values["lowest"] == pytest.approx(after["lowest"] / 2, rel=0.01)
    assert "width-4.0" not in values
    assert values["topR"] == pytest.approx(after["topR"], rel=0.01)
    assert measure(final, PATH, frame) == after


@pytest.mark.local_resource
def test_draw_and_replay_on_mapped_bases(tmp_path: Path) -> None:
    sheet = json.loads(whale.DRAWING.read_text())
    bases = kata.resources(kind="base")["resources"]
    assert bases
    for entry in bases:
        c = kata.load(entry["path"])[0]
        _, hair = whale.design(c, sheet, {})
        hair.save(tmp_path / "hair.glb")
        loaded = kata.load(tmp_path / "hair.glb")[0]
        assert not kata.diff(loaded, hair).changed
        measurements = measure(loaded, PATH, Frame.on(c))
        assert measurements["lowest"] > 0
        edit = {"id": "fringe.cross", "delta": {"tip": [0.001, 0, 0]}}
        new = kata.hair_edit(loaded, PATH, {"edits": [edit]})
        assert new.receipt["rebuilt"] == ["fringe.cross"]
        src = new.part(PATH).source
        assert src
        replay = kata.hair_layout(new, PATH, src["params"]["style"])
        assert not kata.diff(new, replay).changed
