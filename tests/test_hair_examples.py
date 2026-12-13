import numpy as np
from examples.hair import PATH, design, longer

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
