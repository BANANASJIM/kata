import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import kata
from tests.test_check import POSES, crossed

NOD = {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}}


def test_verify_met_lists_the_claims_made(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    new = kata.pose(old, NOD)
    expect = {"may_change": ["skeleton/*"], "must_change": ["skeleton/rotations"], "problems": {"max": 0}}
    verdict = kata.verify(old, new, expect, kata.check(new, poses=POSES))
    assert verdict == {
        "met": True,
        "claims": ["may_change", "must_change", "problems"],
        "surprises": [],
        "missing": [],
        "problems": {"count": 0, "max": 0},
    }
    assert kata.verify(old, new, {})["claims"] == []
    assert kata.verify(old, new, {})["met"]


def test_verify_names_changes_outside_may_change(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    verdict = kata.verify(old, crossed(sample_glb), {"may_change": ["hair.bangs/*"]})
    assert (verdict["met"], verdict["surprises"]) == (False, [{"path": "hair.tail/positions", "kind": "changed"}])
    assert kata.verify(old, crossed(sample_glb), {"may_change": ["hair.*/positions"]})["met"]
    assert kata.verify(old, crossed(sample_glb), {"must_change": ["hair.tail/positions"]})["met"]


def test_verify_globs_match_the_whole_path(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    verdict = kata.verify(old, crossed(sample_glb), {"may_change": ["hair.*/normals"]})
    assert [surprise["path"] for surprise in verdict["surprises"]] == ["hair.tail/positions"]


def test_verify_sees_created_and_removed_fields(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    new = old.without_part("hair.bangs").with_part("hair.new", old.part("hair.bangs"))
    verdict = kata.verify(old, new, {"may_change": ["hair.tail/*"]})
    kinds = {(surprise["path"], surprise["kind"]) for surprise in verdict["surprises"]}
    assert ("hair.bangs/positions", "removed") in kinds
    assert ("hair.new/positions", "created") in kinds
    assert all(kind in {"created", "removed"} for _, kind in kinds)
    required = kata.verify(old, new, {"must_change": ["hair.new/positions"]})
    assert required["met"]
    allowed = kata.verify(old, new, {"may_change": ["hair.bangs/*"], "must_change": ["hair.new/*"]})
    assert allowed["surprises"] == []


def test_verify_names_must_change_that_matched_nothing(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    verdict = kata.verify(old, kata.pose(old, NOD), {"must_change": ["body/positions", "skeleton/rot*"]})
    assert (verdict["met"], verdict["missing"]) == (False, ["body/positions"])


def test_verify_compares_the_check_report_with_the_claimed_max(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    new = crossed(sample_glb)
    report = kata.check(new, poses=POSES)
    verdict = kata.verify(old, new, {"problems": {"max": 0}}, report)
    assert (verdict["met"], verdict["problems"]) == (False, {"count": report["problems"], "max": 0})
    assert kata.verify(old, new, {"problems": {"max": report["problems"]}}, report)["met"]


@pytest.mark.parametrize(
    ("expect", "message"),
    [
        ({"may_change": "skeleton/*"}, "expect: invalid type: string"),
        ({"may_chnage": []}, "expect: unknown field `may_chnage`"),
        ({"problems": {}}, "expect: missing field `max`"),
        ({"problems": {"max": -1}}, "expect: invalid value: integer `-1`"),
        ({"problems": {"max": 0}}, "expect.problems needs a check report of new"),
    ],
)
def test_verify_rejects_malformed_expect(sample_glb: Path, expect: dict[str, Any], message: str) -> None:
    old, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match=message):
        kata.verify(old, old, expect)


def test_cli_verify_exits_4_when_not_met(sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    crossed(sample_glb).save(tmp_path / "new.glb")

    def run(expect: dict[str, Any], *more: str) -> subprocess.CompletedProcess[str]:
        (tmp_path / "expect.json").write_text(json.dumps(expect))
        args = ["model", "verify", str(sample_glb), "new.glb", "--expect=expect.json", *more]
        return subprocess.run([binary, *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603

    met = run({"may_change": ["hair.*"]})
    assert (met.returncode, json.loads(met.stdout)["met"]) == (0, True)
    unmet = run({"may_change": ["body/*"]})
    assert (unmet.returncode, json.loads(unmet.stdout)["surprises"]) == (
        4,
        [{"path": "hair.tail/positions", "kind": "changed"}],
    )
    (tmp_path / "report.json").write_text(json.dumps(kata.check(kata.load(tmp_path / "new.glb")[0], poses=POSES)))
    over = run({"problems": {"max": 0}}, "--check=report.json")
    assert (over.returncode, json.loads(over.stdout)["problems"]["max"]) == (4, 0)
    assert run({"problems": {"max": 0}}).returncode == 2


def test_cli_refuses_two_stdins_and_formatted_pipes(
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    (tmp_path / "expect.json").write_text("{}")

    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run([binary, *args], input=b"", capture_output=True, check=False, cwd=tmp_path)  # noqa: S603

    for args in (["model", "verify", "-", "-", "--expect=expect.json"], ["model", "diff", "-", "-"]):
        done = run(*args)
        assert (done.returncode, json.loads(done.stderr)["code"]) == (2, "usage")
        assert b"stdin holds only one" in done.stderr
    done = run("model", "convert", str(sample_glb), "-", "--format=csv")
    assert (done.returncode, done.stdout) == (2, b"")
