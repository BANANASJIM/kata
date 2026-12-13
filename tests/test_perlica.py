import os
import time
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import data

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


def poses(*items: dict[str, Any]) -> dict[str, Any]:
    return {"schema": 2, "poses": list(items)}


def counts(report: dict[str, Any], a: str, b: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for f in report["findings"]:
        if a in f["a"]["path"] and b in f["b"]["path"]:
            found[f["pose"]] = found.get(f["pose"], 0) + f["count"]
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


def test_default_poses_report(perlica: kata.Character) -> None:
    start = time.perf_counter()
    report = kata.check(perlica, mapping=MAPPING)
    seconds = time.perf_counter() - start
    coverage = report["coverage"]
    print(f"{seconds:.2f}s", len(coverage["poses"]), "poses", len(coverage["parts"]), "parts", report["problems"])  # noqa: T201
    print(coverage["skipped_poses"], report["defaults"])  # noqa: T201
    expressions = [pose["name"] for pose in kata.default_poses()["poses"] if "expressions" in pose]
    assert [skip["what"] for skip in coverage["skipped_poses"]] == expressions
    assert coverage["part_pairs"] == len(coverage["parts"]) * (len(coverage["parts"]) - 1) // 2


def test_skirt_compensation_tuned_at_one_knee_angle_fails_at_the_others(perlica: kata.Character) -> None:
    sweep = [squat(f"knee_{k}", k, -50, 7) for k in (30, 45, 60, 75, 89, 105, 120)]
    report = kata.check(perlica, poses=poses(squat("raw", 89, 0, 0), *sweep), detail=True)
    failing = counts(report, "Tights", "Pleated")
    print(failing)  # noqa: T201
    assert "raw" in failing
    assert sorted(set(failing) - {"raw"}) == sorted(f"knee_{k}" for k in (30, 45, 60, 75, 105, 120))


def test_baseline_delta_flags_a_rise_hidden_by_a_fall(perlica: kata.Character) -> None:
    raw = kata.check(perlica, poses=poses(squat("squat", 89, 0, 0)), top=0)
    tuned = kata.check(perlica, poses=poses(squat("squat", 89, -20, 0)), baseline=raw)
    changes = {(c["a"], c["b"]): (c["before"], c["after"]) for c in tuned["delta"]["changes"]}
    print(changes)  # noqa: T201
    shell = changes[("03_Anatomy_Tights.L", "07_Coat_Shell.L")]
    pleated = changes[("03_Anatomy_Tights.L", "04_Dress_Pleated_shell")]
    assert shell[1] == 0 < shell[0]
    assert pleated[1] > pleated[0]


def test_epaulet_base_bound_to_the_ribbon_detaches_and_rebinding_fixes_it(perlica: kata.Character) -> None:
    assert "Ribbon.L" in kata.check(perlica, mapping=MAPPING)["coverage"]["unturned_joints"]
    shipped = kata.check(perlica, poses=poses(*ARMS), top=0, detail=True)
    detached = [f for f in shipped["findings"] if f["kind"] == "detached"]
    print([(f["pose"], f["count"], round(f["size"] * 1000, 1), f["a"]["joints"]) for f in detached])  # noqa: T201
    assert {f["pose"] for f in detached} == {"t_pose", "raise"}
    assert all(f["a"]["regions"] == ["epaulet_base"] and f["a"]["joints"] == ["Ribbon.L"] for f in detached)
    fixed = kata.check(rebind(perlica, "UpperArm.L"), poses=poses(*ARMS), baseline=shipped, detail=True)
    assert [f for f in fixed["findings"] if f["kind"] == "detached"] == []
    assert fixed["delta"]["decreased"] >= len({(f["a"]["path"], f["b"]["path"]) for f in detached})


def test_seeded_faults_are_localized_and_flagged_against_the_baseline(perlica: kata.Character) -> None:
    clean = rebind(perlica, "UpperArm.L")
    baseline = kata.check(clean, poses=poses(*ARMS), top=0)
    epaulet = clean.part("07_Coat_Epaulet.L")
    sunk = clean.with_part("07_Coat_Epaulet.L", epaulet.replace(positions=epaulet.positions - [0, 0, 0.03]))
    wrong = rebind(sunk, "Clavicle.R")
    report = kata.check(wrong, poses=poses(*ARMS), baseline=baseline, detail=True)
    rose = {(c["kind"], c["a"], c["b"]) for c in report["delta"]["changes"] if c["after"] > c["before"]}
    print(sorted(rose))  # noqa: T201
    assert all("07_Coat_Epaulet.L" in pair or "07_Coat_Ribbon" in pair for pair in rose)
    assert ("detached", "07_Coat_Ribbon", "UpperArm.L") in rose
    assert any(kind == "intersection" and "07_Coat_Epaulet.L" in (a, b) for kind, a, b in rose)
    moved = [f for f in report["findings"] if f["kind"] == "detached"]
    assert all(f["a"]["joints"] == ["Clavicle.R"] for f in moved)
