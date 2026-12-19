"""Skin rows in a saved recipe use the same joint table as the live part."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import sheets_part

PATH = "cloth.a"


def rig() -> kata.Character:
    chain = [(name, [0.0, float(i), 0.0]) for i, name in enumerate(["unused", "neck", "head", "spare"])]
    return kata.append_chains(kata.Character(), None, [chain])


def panel() -> kata.Part:
    return sheets_part({"tile": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]}})


def weighted(part: kata.Part) -> kata.Part:
    return part.replace(joints=[[1, 2]] * 4, weights=[[0.25, 0.75]] * 4)


@pytest.mark.parametrize("kind", ["sample", "hand", "builtin"])
def test_prune_remaps_each_saved_skin(tmp_path: Path, kind: str) -> None:
    if kind == "builtin":
        rows = panel().positions.reshape(2, 2, 3)
        c = kata.surface_panels(rig(), PATH, {"panels": {"a": {"rows": rows}}})
    else:
        c = kata.freeform(
            rig(), PATH, weighted(panel()) if kind == "sample" else panel(), joint=None if kind == "sample" else "head"
        )
    edited = c.value if kind == "sample" else c.with_part(PATH, weighted(c.part(PATH)))
    pruned = kata.prune_joints(edited, ["neck", "head", "spare"])
    pruned.value.save(tmp_path / "pruned.glb")
    saved, _ = kata.load(tmp_path / "pruned.glb")
    if kind == "hand":
        refreshed = kata.freeform(saved, PATH, panel())
    else:
        refreshed = kata.revise(saved, PATH, "surface_panels#0" if kind == "builtin" else "freeform#0")
    np.testing.assert_array_equal(refreshed.part(PATH).joints, pruned.part(PATH).joints)
    np.testing.assert_array_equal(refreshed.part(PATH).weights, pruned.part(PATH).weights)


def test_retarget_merges_influences_in_the_saved_sample_and_local_edit() -> None:
    c = kata.freeform(rig(), PATH, weighted(panel()))
    hand = c.with_part(PATH, c.part(PATH).replace(weights=[[0.5, 0.5]] * 4))
    target = kata.prune_joints(rig(), ["neck", "spare"]).skeleton
    assert target is not None
    moved = kata.retarget(hand, target)
    rebuilt = kata.revise(moved, PATH, "freeform#0")
    np.testing.assert_array_equal(rebuilt.part(PATH).joints, moved.part(PATH).joints)
    np.testing.assert_array_equal(rebuilt.part(PATH).weights, moved.part(PATH).weights)


def test_rigid_sample_keeps_the_surviving_ancestor_on_refresh() -> None:
    c = kata.freeform(rig(), PATH, panel(), joint="head")
    pruned = kata.prune_joints(c, ["neck", "spare"])
    refreshed = kata.freeform(pruned, PATH, panel())
    np.testing.assert_array_equal(refreshed.part(PATH).joints, pruned.part(PATH).joints)


def test_renamed_literal_joint_on_a_reopened_recipe(tmp_path: Path) -> None:
    c = kata.freeform(rig(), PATH, panel(), joint="spare")
    renamed = kata.rename_joints(c, {"spare": "mount"})
    renamed.value.save(tmp_path / "renamed.glb")
    saved, _ = kata.load(tmp_path / "renamed.glb")
    rebuilt = kata.revise(saved, PATH, "freeform#0")
    np.testing.assert_array_equal(rebuilt.part(PATH).joints, c.part(PATH).joints)
    assert kata.recipe(rebuilt, PATH)["steps"][0]["params"]["joint"] == "mount"
