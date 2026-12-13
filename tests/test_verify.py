import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import kata
from kata_base.build import build
from kata_base.manifest import load, resolve
from tests.test_base import ANIME
from tests.test_check import POSES, crossed

NOD = {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}}


def test_verify_met_lists_the_claims_made(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    new = kata.pose(old, NOD)
    expect = {"may_change": ["skeleton/*"], "must_change": ["skeleton/rotations"], "problems": {"max": 0}}
    verdict = kata.verify(old, new, expect, kata.check(new, poses=POSES))
    assert {key: verdict[key] for key in ("met", "claims", "surprises", "missing", "problems")} == {
        "met": True,
        "claims": ["may_change", "must_change", "problems"],
        "surprises": [],
        "missing": [],
        "problems": {"count": 0, "max": 0},
    }
    assert [(r["claim"], r["status"], r["location"]) for r in verdict["results"]] == [
        ("may_change [skeleton/*]", "pass", []),
        ("must_change skeleton/rotations", "pass", ["skeleton/rotations"]),
        ("problems.max 0", "pass", []),
    ]
    assert verdict["summary"] == "verify: met (3 pass, 0 fail, 0 unknown)"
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
        ({"measures": [{"measure": "waist_width"}]}, "expect.measures waist_width: give min, max or max_change"),
        ({"measures": [{"measure": "waist", "max": 1}]}, "no measure waist in the body set; measures: hip_width"),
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
    unknown = run({"problems": {"max": 0}})
    assert (unknown.returncode, json.loads(unknown.stdout)["results"][0]["status"]) == (4, "unknown")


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


def test_a_problems_claim_is_unknown_without_a_report_or_with_skipped_poses(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    new = kata.pose(old, NOD).value
    (bare,) = kata.verify(old, new, {"problems": {"max": 0}})["results"]
    assert (bare["status"], bare["reason"]) == ("unknown", "no check report of new was given; pass check(new)")
    report = kata.check(new)
    assert report["coverage"]["skipped_poses"]
    verdict = kata.verify(old, new, {"problems": {"max": 0}}, report)
    (skipped,) = verdict["results"]
    assert (verdict["met"], skipped["status"]) == (False, "unknown")
    assert skipped["location"] == [skip["what"] for skip in report["coverage"]["skipped_poses"]]
    assert verdict["summary"].startswith("verify: not met (0 pass, 0 fail, 1 unknown)\n  unknown problems.max 0 = 0")


def test_verify_refuses_a_report_of_another_character(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    with pytest.raises(kata.KataError, match="the check report is of character") as caught:
        kata.verify(old, crossed(sample_glb), {"problems": {"max": 0}}, kata.check(old, poses=POSES))
    assert (caught.value.code, caught.value.target) == ("report_mismatch", "check")
    stale = kata.check(old, poses=POSES)
    del stale["inputs"]["character"]
    (result,) = kata.verify(old, old, {"problems": {"max": 0}}, stale)["results"]
    assert result["status"] == "unknown"


def test_measure_claims_bound_a_value_or_its_change() -> None:
    manifest = load(ANIME)
    old = build(manifest, resolve(manifest, {}))
    new = kata.deform(old, controls={"waist_width": 0.5}).value
    was = kata.verify(old, old, {"measures": [{"measure": "waist_width", "min": 0}]})["results"][0]["actual"]
    expect = {
        "measures": [
            {"measure": "waist_width", "max_change": 0.0},
            {"measure": "waist_width", "min": 0, "max": 10},
            {"measure": {"height": {"joint": "head"}}, "min": 0},
            {"measure": {"height": {"joint": "nope"}}, "min": 0},
        ]
    }
    results = kata.verify(old, new, expect)["results"]
    assert [r["status"] for r in results] == ["fail", "pass", "pass", "unknown"]
    assert results[0]["actual"][0] == was
    assert results[0]["location"]
    assert all("/" in site for site in results[0]["location"])
    assert results[2]["location"] == ["skeleton/head"]
    assert "nope" in results[3]["reason"]


def test_unchecked_rigid_attachments_and_non_finite_measures_are_unknown(sample_glb: Path) -> None:
    old, _ = kata.load(sample_glb)
    rigid = {"part": "nope", "joint": "head", "tolerance": 0.001}
    new = old.with_relations({"allowed_contacts": [], "rigid_attachments": [rigid]})
    (result,) = kata.verify(old, new, {"problems": {"max": 0}}, kata.check(new, poses=POSES))["results"]
    assert (result["status"], result["location"]) == ("unknown", ["rigid attachment of nope to head"])
    regioned = old.with_part("body", old.part("body").replace(regions={"all": [0, 1]}))
    flat = {"width": {"region": ["body", "all"], "at": {"point": [0, 1.55, 0]}, "band": 0.1, "across": [0, 0, 0]}}
    (width,) = kata.verify(regioned, regioned, {"measures": [{"measure": flat, "max": 1}]})["results"]
    assert width["status"] == "unknown"
    assert "not a finite length" in width["reason"]
    with pytest.raises(kata.KataError, match="min 2 is above max 1"):
        kata.verify(old, old, {"measures": [{"measure": "waist_width", "min": 2, "max": 1}]})
