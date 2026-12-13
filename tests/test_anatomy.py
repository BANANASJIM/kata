import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata_base.build import build
from kata_base.manifest import load, resolve
from tests.test_base import ANIME

STANDARD: dict[str, Any] = kata.anatomy_standard()
HEAD: dict[str, Any] = STANDARD["targets"]["head"]
DATA = Path(__file__).parent / "data"
ASTRA: dict[str, Any] = json.loads((DATA / "anatomy-astra.json").read_text())
TOLERANCE = 1e-5

SCALE, ORIGIN = 0.08, np.array([0.0, 1.4, 0.02])
ROWS, COLUMNS = 141, 81
SLOPE, CURVE, FLAT = 0.3, 0.2, 0.9
NOSE = {"level": 0.7, "span": 0.1, "height": 0.12, "width": 0.1}
EYE = (0.2, 0.7, 0.92, 1.08)
MOUTH = (-0.25, 0.25, 0.33, 0.35)
NOSTRIL = (0.05, 0.1, 0.6, 0.62)


def width(t: Any) -> Any:  # noqa: ANN401
    return 0.6 + 0.2 * t


def lift(t: Any) -> Any:  # noqa: ANN401
    return 0.3 - CURVE * (np.minimum(t, FLAT) - 0.6) ** 2


def grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(ROWS) / 100
    u = np.linspace(-1, 1, COLUMNS)
    tt, uu = np.meshgrid(t, u, indexing="ij")
    x = uu * width(tt)
    ridge = np.clip(1 - np.abs(tt - NOSE["level"]) / NOSE["span"], 0, None) * np.clip(
        1 - np.abs(x) / NOSE["width"], 0, None
    )
    z = lift(tt) - SLOPE * x**2 + NOSE["height"] * ridge
    return np.stack([x, tt, z], axis=-1).reshape(-1, 3), tt.ravel(), uu.ravel()


def holes(mirror: bool) -> list[tuple[float, float, float, float]]:  # noqa: FBT001
    eyes = [EYE, (-EYE[1], -EYE[0], EYE[2], EYE[3])]
    nostrils = [NOSTRIL, (-NOSTRIL[1], -NOSTRIL[0], NOSTRIL[2], NOSTRIL[3])]
    return [*eyes, *nostrils, MOUTH] if mirror else []


def inside(box: tuple[float, float, float, float], u: Any, t: Any) -> Any:  # noqa: ANN401
    u0, u1, t0, t1 = box
    eps = 1e-9
    return (u >= u0 - eps) & (u <= u1 + eps) & (t >= t0 - eps) & (t <= t1 + eps)


def rim(box: tuple[float, float, float, float], u: Any, t: Any) -> Any:  # noqa: ANN401
    u0, u1, t0, t1 = box
    eps = 1e-9
    edge = (np.abs(u - u0) < eps) | (np.abs(u - u1) < eps) | (np.abs(t - t0) < eps) | (np.abs(t - t1) < eps)
    return inside(box, u, t) & edge


def face(*, open_holes: bool = True, morphs: bool = True, marks: bool = False) -> kata.Character:
    points, t, u = grid()
    index = np.arange(ROWS * COLUMNS).reshape(ROWS, COLUMNS)
    cells = []
    for i in range(ROWS - 1):
        for j in range(COLUMNS - 1):
            uc, tc = (u[index[i, j]] + u[index[i, j + 1]]) / 2, (t[index[i, j]] + t[index[i + 1, j]]) / 2
            if any(inside(box, uc, tc) for box in holes(open_holes)):
                continue
            a, b, c, d = index[i, j], index[i, j + 1], index[i + 1, j + 1], index[i + 1, j]
            cells += [[a, b, c], [a, c, d]]
    faces = np.array(cells, dtype=np.uint32)
    eyes = [EYE, (-EYE[1], -EYE[0], EYE[2], EYE[3])]
    blink = np.zeros_like(points)
    for box in eyes:
        lid = rim(box, u, t)
        blink[lid, 1] = box[2] - t[lid]
    opened = np.zeros_like(points)
    opened[rim(MOUTH, u, t) & (np.abs(t - MOUTH[2]) < 1e-9), 1] = -0.03
    landmarks: dict[str, tuple[int, tuple[float, float, float]]] = {}
    if marks:
        for side, box in zip("LR", eyes, strict=True):
            for n, vertex in enumerate(np.flatnonzero(rim(box, u, t))):
                tri = int(np.flatnonzero((faces == vertex).any(1))[0])
                a, b, c = (float(corner == vertex) for corner in faces[tri])
                landmarks[f"eye.{side}.{n:02d}"] = (tri, (a, b, c))
    shapes = {"blink": kata.Morph(blink * SCALE), "open": kata.Morph(opened * SCALE)} if morphs else {}
    part = kata.Part(ORIGIN + points * SCALE, faces, morphs=shapes, landmarks=landmarks)
    return kata.Character().with_part("head.face", part)


def support(t: Any) -> Any:  # noqa: ANN401
    edge = width(t)
    return (edge + lift(t) - SLOPE * edge**2) / np.sqrt(2)


def expected() -> dict[str, float]:
    inner, outer = EYE[0] * width(EYE[2]), EYE[1] * width(EYE[3])
    tip = lift(NOSE["level"]) + NOSE["height"]
    chin = lift(0.15)
    levels = np.arange(25, 96) / 100
    chord = support(0.25) + (support(0.95) - support(0.25)) * (levels - 0.25) / 0.7
    return {
        "head.eye_width": outer - inner,
        "head.eye_aspect": (EYE[3] - EYE[2]) / (outer - inner),
        "head.eye_corner_depth": SLOPE * (outer**2 - inner**2),
        "head.mouth_width": (MOUTH[1] - MOUTH[0]) * width(MOUTH[3]),
        "head.eye_to_nose": 1 - NOSE["level"],
        "head.nose_projection": tip - chin,
        "head.nose_root_projection": lift(0.95) - chin,
        "head.brow_projection": lift(1.2) - chin,
        "head.muzzle_projection": lift(0.45) - chin,
        "head.jaw_width": 2 * width(0.25),
        "head.cheek_width": 2 * width(0.6),
        "head.orbit_width": 2 * width(0.95),
        "head.jaw_ratio": width(0.25) / width(0.6),
        "head.cheek_bow": support(0.6) - (support(0.25) + support(0.95)) / 2,
        "head.cheek_peak": float(levels[np.argmax(support(levels) - chord)]),
    }


def values(report: dict[str, Any]) -> dict[str, float]:
    return {name: metric["value"] for name, metric in report["metrics"].items() if "value" in metric}


def test_synthetic_head_reads_known_answers() -> None:
    report = kata.anatomy(face())
    assert report["parts"] == ["head.face"]
    assert report["scale"]["e"] == pytest.approx(SCALE, abs=TOLERANCE * SCALE)
    assert report["metrics"].keys() == HEAD["metrics"].keys()
    assert values(report) == pytest.approx(expected(), abs=TOLERANCE)
    assert report["landmarks"]["nose.tip"]["at"][1] == pytest.approx(NOSE["level"], abs=TOLERANCE)
    assert report["landmarks"]["eye.L.inner"]["at"][0] == pytest.approx(EYE[0] * width(EYE[2]), abs=TOLERANCE)
    assert report["landmarks"]["mouth.L"]["at"][0] > 0 > report["landmarks"]["mouth.R"]["at"][0]
    assert all(
        "unknown" not in item for group in ("landmarks", "curves", "sections") for item in report[group].values()
    )
    assert report["volumes"]["cranium"]["unknown"]


def test_eyes_are_confirmed_by_a_closing_morph_and_decoys_lose() -> None:
    report = kata.anatomy(face())
    assert report["scale"]["confidence"] == "confirmed"
    assert any("morph blink closes both" in line for line in report["scale"]["evidence"])
    assert report["landmarks"]["mouth.L"]["confidence"] == "confirmed"
    bare = kata.anatomy(face(morphs=False))
    assert bare["scale"]["confidence"] == bare["metrics"]["head.eye_width"]["confidence"] == "geometric"
    assert values(bare) == pytest.approx(expected(), abs=TOLERANCE)
    missing = kata.anatomy(face(), hints={"blink": "wink"})
    assert "morph wink" in missing["scale"]["unknown"]


def test_missing_evidence_is_unknown_with_the_reason_and_hints_supply_it() -> None:
    closed = kata.anatomy(face(open_holes=False, morphs=False))
    assert "E needs both eye openings" in closed["scale"]["unknown"]
    assert "hints eyes=" in closed["scale"]["unknown"]
    assert all("unknown" in metric for metric in closed["metrics"].values())
    hinted = kata.anatomy(face(open_holes=False, marks=True), hints={"eyes": {"L": "eye.L", "R": "eye.R"}})
    assert hinted["scale"]["confidence"] == "given"
    eyes = ["head.eye_width", "head.eye_aspect", "head.eye_corner_depth", "head.eye_to_nose", "head.cheek_bow"]
    assert [values(hinted)[name] for name in eyes] == pytest.approx([expected()[name] for name in eyes], abs=TOLERANCE)
    assert "no boundary loop crosses the midline" in hinted["metrics"]["head.mouth_width"]["unknown"]


def test_landmarks_are_surface_anchors_and_reads_are_deterministic() -> None:
    character = face()
    report = kata.anatomy(character)
    for landmark in report["landmarks"].values():
        part = character.part(landmark["part"])
        corners = part.positions[part.indices[landmark["face"]]].astype(float)
        assert np.asarray(landmark["barycentric"]) @ corners == pytest.approx(landmark["position"], abs=1e-6)
    assert json.dumps(kata.anatomy(character)) == json.dumps(report)


def test_bad_inputs_say_what_is_valid() -> None:
    with pytest.raises(ValueError, match="no target body; targets: head"):
        kata.anatomy(face(), target="body")
    with pytest.raises(ValueError, match=r"no part head\.skull; parts: head\.face"):
        kata.anatomy(face(), parts=["head.skull"])
    with pytest.raises(ValueError, match=r"no part at or under head\.face"):
        kata.anatomy(kata.Character().with_part("body", face().part("head.face")))


def test_standard_names_resolve_and_bands_cover_the_head_metrics() -> None:
    kinds = ("landmarks", "curves", "sections", "volumes", "metrics")
    for name, structure in HEAD["structures"].items():
        for kind in kinds:
            assert set(structure.get(kind, [])) <= HEAD[kind].keys(), (name, kind)
    for kind in ("landmarks", "curves", "sections", "volumes"):
        assert {item["structure"] for item in HEAD[kind].values()} <= HEAD["structures"].keys()
    bands = HEAD["bands"]
    assert set(bands["pooled"]["metrics"]) <= HEAD["metrics"].keys()
    assert set(bands["common"]) <= set(bands["pooled"]["metrics"])
    assert {name: style["metrics"].keys() for name, style in bands["styles"].items()} == dict.fromkeys(
        ["genshin", "hsr", "zzz", "hi3", "wuwa"], bands["pooled"]["metrics"].keys()
    )


def test_overlay_draws_every_view_in_a_row() -> None:
    character = face()
    report = kata.anatomy(character)
    png, data = kata.anatomy_overlay(character, report, size=(96, 80), backend="cpu")
    assert png.startswith(b"\x89PNG")
    assert (int.from_bytes(png[16:20]), int.from_bytes(png[20:24])) == (96 * len(STANDARD["overlay"]["views"]), 80)
    assert data["curves"] == sorted(HEAD["curves"])
    assert (data["landmarks"], data["unknown"]) == (len(HEAD["landmarks"]), [])


def test_procedural_base_flags_its_known_failures() -> None:
    manifest = load(ANIME)
    expect = ASTRA["bases"]["procedural"]
    report = kata.anatomy(build(manifest, resolve(manifest, {})), **expect["call"])
    check(report, expect)
    for name, position in expect["flagged"].items():
        assert report["metrics"][name]["band"]["position"] == position, name
    for name in expect["within"]:
        assert report["metrics"][name]["band"]["position"] == "within", name


def check(report: dict[str, Any], expect: dict[str, Any]) -> None:
    assert report["scale"]["e"] * 1000 == pytest.approx(expect["E_mm"], abs=ASTRA["tolerance"]["E_mm"])
    for name, value in expect["metrics"].items():
        metric = report["metrics"][name]
        assert metric["value"] == pytest.approx(value, abs=ASTRA["tolerance"][metric["unit"]]), name


def test_cli_reads_and_draws_like_python(tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    character = face()
    character.save(tmp_path / "face.glb")
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"

    def run(*args: str) -> Any:  # noqa: ANN401
        done = subprocess.run([binary, "anatomy", *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    report = run("extract", "face.glb", '--parts=["head.face"]')
    assert report == kata.anatomy(character)
    (tmp_path / "report.json").write_text(json.dumps(report))
    drawn = run(
        "overlay",
        "face.glb",
        "overlay.png",
        "--report=report.json",
        '--views=["front"]',
        "--size=[64,64]",
        "--backend=cpu",
    )
    assert drawn["unknown"] == []
    assert (tmp_path / "overlay.png").read_bytes().startswith(b"\x89PNG")
    assert run("standard") == STANDARD


MATURE = Path(os.environ["KATA_MATURE_DIR"]) if "KATA_MATURE_DIR" in os.environ else None


@pytest.mark.local_resource
@pytest.mark.parametrize("name", [name for name in ASTRA["bases"] if name != "procedural"])
def test_adapted_bases_agree_with_the_prototype(name: str) -> None:
    assert MATURE, "set KATA_MATURE_DIR to the folder of the adapted bases and their mappings"
    character, _ = kata.load(MATURE / f"{name}.glb")
    expect = ASTRA["bases"][name]
    part = expect["call"]["parts"][0]
    mapping = json.loads((MATURE / f"{name}.mapping.json").read_text())
    blink = next(bind["morph"] for bind in mapping["expressions"]["blink"] if bind["part"] == part)
    report = kata.anatomy(character, parts=[part], hints={"blink": blink})
    assert report["scale"]["confidence"] == "confirmed"
    check(report, expect)
    assert [
        n for group in ("landmarks", "curves", "sections") for n, v in report[group].items() if "unknown" in v
    ] == []
