import os
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import crossings, data, drifts, resolved

pytestmark = pytest.mark.local_resource

X = [1, 0, 0]
MAPPING = data("perlica-mapping")
BASE = {"part": "07_Coat_Ribbon", "region": "epaulet_base", "joint": "UpperArm.L", "tolerance": 0.002}


def turn(degrees: float) -> dict[str, Any]:
    return {"axis": X, "degrees": degrees}


def squat(name: str, knee: float, pivot: float, hem: float) -> dict[str, Any]:
    joints = {"Spine": turn(15), "Chest": turn(7), "Neck": turn(-15), "SkirtPivot": turn(pivot)}
    for side in "LR":
        joints |= {
            f"Thigh.{side}": turn(-59 * knee / 89),
            f"Shin.{side}": turn(knee),
            f"Foot.{side}": turn(-30 * knee / 89),
            f"UpperArm.{side}": turn(-39),
            f"LowerArm.{side}": turn(-38),
            f"Tail1.{side}": turn(14),
        }
    joints |= {f"Skirt{i}B": turn(hem) for i in range(8)}
    return {"name": name, "joints": joints}


def arms(name: str, ribbon: float, upper: float) -> dict[str, Any]:
    back = [0, 0, -1]
    return {
        "name": name,
        "joints": {
            "UpperArm.L": {"axis": back, "degrees": upper},
            "Ribbon.L": {"axis": back, "degrees": ribbon},
        },
    }


ARMS = (arms("t_pose", 37, -37), arms("raise", 84, -68))


def between(hits: dict[tuple[str, str, str], np.ndarray], a: str, b: str) -> dict[str, int]:
    """Crossing pairs between parts whose paths hold these words, by pose."""
    found: dict[str, int] = {}
    for (pose, *pair), rows in hits.items():
        if a in pair[0] and b in pair[1]:
            found[pose] = found.get(pose, 0) + len(rows)
    return found


@pytest.fixture(scope="module")
def perlica() -> kata.Character:
    character, _ = kata.load(os.environ["KATA_PERLICA_GLB"])
    ribbon = character.part("07_Coat_Ribbon")
    start = 334
    base = np.nonzero((ribbon.indices >= start).all(axis=1))[0]
    marked = ribbon.replace(regions={"epaulet_base": base})
    return character.with_part("07_Coat_Ribbon", marked).with_relations({"rigid_attachments": [BASE]})


def rebind(character: kata.Character, joint: str) -> kata.Character:
    ribbon = character.part("07_Coat_Ribbon")
    assert character.skeleton is not None
    index = character.skeleton.names.index(joint)
    vertices = np.unique(ribbon.indices[ribbon.regions["epaulet_base"]])
    joints, weights = ribbon.joints.copy(), ribbon.weights.copy()  # type: ignore[union-attr]
    joints[vertices], weights[vertices] = [index, 0, 0, 0], [1, 0, 0, 0]
    return character.with_part("07_Coat_Ribbon", ribbon.replace(joints=joints, weights=weights))


def test_default_poses_resolve_through_the_mapping_except_expressions(perlica: kata.Character) -> None:
    poses = resolved(perlica, MAPPING)
    assert poses == [pose for pose in kata.default_poses()["poses"] if "expressions" not in pose]
    for pose in poses:
        kata.pose(perlica, pose, MAPPING)


def test_skirt_compensation_tuned_at_one_knee_angle_fails_at_the_others(perlica: kata.Character) -> None:
    sweep = [squat(f"knee_{k}", k, -50, 7) for k in (30, 45, 60, 75, 89, 105, 120)]
    failing = between(crossings(perlica, [squat("raw", 89, 0, 0), *sweep]), "Tights", "Pleated")
    print(failing)  # noqa: T201
    assert "raw" in failing
    assert sorted(set(failing) - {"raw"}) == sorted(f"knee_{k}" for k in (30, 45, 60, 75, 105, 120))


def test_a_skirt_turn_that_clears_the_coat_digs_into_the_dress(perlica: kata.Character) -> None:
    raw, tuned = (crossings(perlica, [squat("squat", 89, pivot, 0)]) for pivot in (0, -20))
    shell, pleated = (
        [len(hits.get(("squat", "03_Anatomy_Tights.L", other), ())) for hits in (raw, tuned)]
        for other in ("07_Coat_Shell.L", "04_Dress_Pleated_shell")
    )
    assert shell[1] == 0 < shell[0]
    assert pleated[1] > pleated[0]


def test_epaulet_base_bound_to_the_ribbon_detaches_and_rebinding_fixes_it(perlica: kata.Character) -> None:
    detached = drifts(perlica, ARMS)
    print(detached)  # noqa: T201
    assert {pose for pose, _, _ in detached} == {"t_pose", "raise"}
    assert not drifts(rebind(perlica, "UpperArm.L"), ARMS)


def test_seeded_faults_show_only_at_the_parts_they_touch(perlica: kata.Character) -> None:
    clean = rebind(perlica, "UpperArm.L")
    epaulet = clean.part("07_Coat_Epaulet.L")
    sunk = clean.with_part("07_Coat_Epaulet.L", epaulet.replace(positions=epaulet.positions - [0, 0, 0.03]))
    wrong = rebind(sunk, "Clavicle.R")
    before, after = crossings(clean, ARMS), crossings(wrong, ARMS)
    rose = {at[1:] for at, hits in after.items() if len(hits) > len(before.get(at, ()))}
    print(sorted(rose))  # noqa: T201
    assert all("07_Coat_Epaulet.L" in pair or "07_Coat_Ribbon" in pair for pair in rose)
    assert any("07_Coat_Epaulet.L" in pair for pair in rose)
    assert {at[1:] for at in drifts(wrong, ARMS)} == {("07_Coat_Ribbon", "UpperArm.L")}
