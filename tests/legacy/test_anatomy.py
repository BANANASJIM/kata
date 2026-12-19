import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.helpers import VRM_FILES, local_data

STANDARD: dict[str, Any] = kata.data("standard")["anatomy"]
HEAD: dict[str, Any] = STANDARD["targets"]["head"]
LOCAL_BASES: dict[str, Any] = local_data("anatomy-bases") or {"bases": {}}
TOLERANCE = 1e-5

SCALE, ORIGIN = 0.08, np.array([0.0, 1.4, 0.02])
ROWS, COLUMNS = 141, 83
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
    u = (np.arange(COLUMNS) - 41) / 40
    tt, uu = np.meshgrid(t, u, indexing="ij")
    x = np.clip(uu, -1, 1) * width(tt)
    ridge = np.clip(1 - np.abs(tt - NOSE["level"]) / NOSE["span"], 0, None) * np.clip(
        1 - np.abs(x) / NOSE["width"], 0, None
    )
    z = lift(tt) - SLOPE * x**2 + NOSE["height"] * ridge
    # Each side extends behind the section plane without changing the support.
    z[np.abs(uu) > 1] -= 0.75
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
            ring = np.flatnonzero(rim(box, u, t))
            angle = np.arctan2(t[ring] - 1, u[ring] - (box[0] + box[1]) / 2)
            for n, vertex in enumerate(ring[np.argsort(angle)]):
                tri = int(np.flatnonzero((faces == vertex).any(1))[0])
                a, b, c = (float(corner == vertex) for corner in faces[tri])
                landmarks[f"eye.{side}.{n:02d}"] = (tri, (a, b, c))
    shapes = {"eye.blink": kata.Morph(blink * SCALE), "mouth.aa": kata.Morph(opened * SCALE)} if morphs else {}
    part = kata.Part(ORIGIN + points * SCALE, faces, morphs=shapes, landmarks=landmarks)
    expressions = {name: [bind(name)] for name in shapes}
    return kata.Character().with_part("head.face", part).with_mapping({"expressions": expressions})


def bind(morph: str, weight: float = 1.0, part: str = "head.face") -> dict[str, Any]:
    return {"part": part, "morph": morph, "weight": weight}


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
    assert report["scale"]["eye_confidence"] == "confirmed"
    assert report["scale"]["confidence"] == "geometric"
    assert any("control eye.blink closes both" in line for line in report["scale"]["evidence"])
    assert report["curves"]["mouth"]["confidence"] == "confirmed"
    assert report["landmarks"]["mouth.L"]["confidence"] == "geometric"
    bare = kata.anatomy(face(morphs=False))
    assert bare["scale"]["confidence"] == bare["metrics"]["head.eye_width"]["confidence"] == "geometric"
    assert values(bare) == pytest.approx(expected(), abs=TOLERANCE)
    missing = kata.anatomy(face(), hints={"blink": "eye.wink.R"})
    assert "control eye.wink.R" in missing["scale"]["unknown"]


def test_mapped_controls_apply_their_weights_and_ignore_unrelated_morphs(tmp_path: Path) -> None:
    part = face().part("head.face")
    lid = part.morphs["eye.blink"]
    shapes = {"lid_a": lid, "lid_b": lid, "jaw": part.morphs["mouth.aa"]}
    character = kata.Character().with_part("head.face", part.replace(morphs=shapes))
    expressions = {
        "eye.blink": [bind("lid_a", 0.45), bind("lid_b", 0.45)],
        "mouth.aa": [bind("jaw", 0.25)],
        "eye.smile": [bind("lid_a")],
    }
    mapped = character.with_mapping({"expressions": expressions})
    mapped.save(tmp_path / "mapped.glb")
    loaded, _ = kata.load(tmp_path / "mapped.glb")
    report = kata.anatomy(loaded)
    assert "eye.blink closes both to 0.100 and 0.100" in report["scale"]["evidence"][1]
    assert report["curves"]["mouth"]["confidence"] == "geometric"
    assert kata.anatomy(loaded, hints={"open": "jaw"})["curves"]["mouth"]["confidence"] == "confirmed"
    expressions["eye.blink"] = [bind("lid_a", 0.45)]
    weak = character.with_mapping({"expressions": expressions})
    assert "each eye" in kata.anatomy(weak)["scale"]["unknown"]
    assert kata.anatomy(weak, hints={"blink": "lid_b"})["scale"]["eye_confidence"] == "confirmed"


def test_expression_binds_are_scoped_to_the_selected_parts() -> None:
    part = face().part("head.face")
    character = kata.Character().with_part("head.face", part).with_part("head.face.2", part)
    character = character.with_mapping({"expressions": {"eye.blink": [bind("eye.blink", part="head.face.2")]}})
    report = kata.anatomy(character)
    assert report["parts"] == ["head.face"]
    assert report["scale"]["eye_confidence"] == "geometric"
    missing = kata.anatomy(character, hints={"blink": "eye.blink"})
    assert "eye.blink" in missing["scale"]["unknown"]
    assert kata.anatomy(character, parts=["head.face.2"])["scale"]["eye_confidence"] == "confirmed"
    assert kata.anatomy(character.without_part("head.face"))["parts"] == ["head.face.2"]


def test_missing_evidence_is_unknown_with_the_reason_and_hints_supply_it() -> None:
    closed = kata.anatomy(face(open_holes=False, morphs=False))
    assert "E needs both eye openings" in closed["scale"]["unknown"]
    assert "hints eyes=" in closed["scale"]["unknown"]
    assert all("unknown" in metric for metric in closed["metrics"].values())
    hinted = kata.anatomy(face(open_holes=False, marks=True), hints={"eyes": {"L": "eye.L", "R": "eye.R"}})
    assert hinted["scale"]["eye_confidence"] == "given"
    assert hinted["scale"]["confidence"] == "geometric"
    assert hinted["landmarks"]["chin.bottom"]["confidence"] == "geometric"
    assert hinted["landmarks"]["nose.tip"]["confidence"] == "geometric"
    assert hinted["sections"]["jaw"]["confidence"] == "geometric"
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
    standard = kata.data("standard")
    assert standard["anatomy"] == STANDARD
    controls = standard["expressions"]["controls"]
    assert set(HEAD["openings"]["closing_expressions"]) <= set(controls["eye"])
    assert set(HEAD["openings"]["opening_expressions"]) <= set(controls["mouth"])
    kinds = ("landmarks", "curves", "sections", "volumes", "metrics")
    for name, structure in HEAD["structures"].items():
        for kind in kinds:
            assert set(structure.get(kind, [])) <= HEAD[kind].keys(), (name, kind)
    for kind in ("landmarks", "curves", "sections", "volumes"):
        assert {item["structure"] for item in HEAD[kind].values()} <= HEAD["structures"].keys()
    bands = HEAD["bands"]
    assert set(bands["pooled"]["metrics"]) <= HEAD["metrics"].keys()
    assert bands["pooled"]["n"] > 0
    assert "styles" not in bands
    assert "common" not in bands


def check(report: dict[str, Any], expect: dict[str, Any]) -> None:
    assert report["scale"]["e"] * 1000 == pytest.approx(expect["E_mm"], abs=LOCAL_BASES["tolerance"]["E_mm"])
    for name, value in expect["metrics"].items():
        metric = report["metrics"][name]
        assert metric["value"] == pytest.approx(value, abs=LOCAL_BASES["tolerance"][metric["unit"]]), name


def indexed_bases() -> dict[str, Path]:
    if "KATA_LOCAL_INDEX" not in os.environ:
        return {}
    return {
        entry["name"]: Path(entry["path"])
        for entry in kata.resources()["resources"]
        if entry["kind"] == "base" and entry["exists"]
    }


LOCAL_BASE_FILES = indexed_bases()


@pytest.mark.local_resource
@pytest.mark.parametrize("name", list(LOCAL_BASES["bases"]))
def test_adapted_bases_agree_with_the_prototype(name: str) -> None:
    path = LOCAL_BASE_FILES.get(name)
    if path is None:
        pytest.skip(f"list base {name} in the KATA_LOCAL_INDEX file")
    character = annotated(path)
    expect = LOCAL_BASES["bases"][name]
    report = kata.anatomy(character)
    assert report["parts"] == ["head.face"]
    assert any(name in report["scale"]["evidence"][1] for name in HEAD["openings"]["closing_expressions"])
    assert report["scale"]["eye_confidence"] == "confirmed"
    assert report["scale"]["confidence"] == "geometric"
    check(report, expect)
    for key in ("eye.L", "eye.R", "mouth"):
        check_loop(character.part("head.face"), report["curves"][key])
    profile = report["curves"]["profile"]["points"]
    assert report["landmarks"]["nose.tip"]["position"] in [point["position"] for point in profile]
    assert [
        n for group in ("landmarks", "curves", "sections") for n, v in report[group].items() if "unknown" in v
    ] == []


def annotated(path: Path) -> kata.Character:
    raw, _ = kata.load(path)
    character = kata.annotate(raw, rest=False).value
    assert "eye.blink" in character.mapping["expressions"]
    return character


def read(part: kata.Part, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    return kata.anatomy(kata.Character().with_part("head.face", part), **kwargs)


def check_loop(part: kata.Part, curve: dict[str, Any]) -> None:
    assert curve["closed"]
    paths = native.boundary_loops(part.positions, part.indices)
    points = [tuple(p["position"]) for p in curve["points"]]
    assert len(points) == len(set(points))
    edges = {frozenset((a, b)) for a, b in zip(points, points[1:] + points[:1], strict=True)}
    assert any(
        {
            frozenset((tuple(part.positions[a]), tuple(part.positions[b])))
            for a, b in zip(loop, np.roll(loop, 1), strict=True)
        }
        == edges
        for loop in paths
    )


def test_welded_rims_are_independent_of_triangle_order() -> None:
    base = face()
    raw = base.part("head.face")
    positions = raw.positions.copy()
    indices = raw.indices.copy()
    blink = raw.morphs["eye.blink"].positions.copy()
    mouth = raw.morphs["mouth.aa"].positions.copy()
    # Split every triangle's vertices into seam duplicates at identical positions so anatomy must weld rims.
    corner_ids = indices.ravel()
    welded = kata.Part(
        positions[corner_ids],
        np.arange(len(corner_ids), dtype=np.uint32).reshape(-1, 3),
        morphs={
            "eye.blink": kata.Morph(blink[corner_ids]),
            "mouth.aa": kata.Morph(mouth[corner_ids]),
        },
    )
    character = (
        kata.Character()
        .with_part("head.face", welded)
        .with_mapping({"expressions": {name: [bind(name)] for name in welded.morphs}})
    )
    reference = kata.anatomy(base)
    for faces in (welded.indices, np.random.default_rng(17).permutation(welded.indices)):
        mesh = welded.replace(indices=faces)
        report = kata.anatomy(character.with_part("head.face", mesh))
        assert report["scale"]["eye_confidence"] == "confirmed"
        assert report["metrics"]["head.eye_width"]["value"] == pytest.approx(
            reference["metrics"]["head.eye_width"]["value"], abs=TOLERANCE
        )
        for side in "LR":
            curve = report["curves"][f"eye.{side}"]
            assert len(curve["points"]) == len(reference["curves"][f"eye.{side}"]["points"])
            check_loop(mesh, curve)


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_reversed_local_vrm_needs_a_turn(file: Path) -> None:
    character, _ = kata.load(file)
    if "eye.blink" not in character.mapping.get("expressions", {}):
        pytest.skip("local VRM lacks eye.blink expression")
    face_parts = [path for path in character.parts() if "face" in path.lower() and "skin" in path.lower()]
    if not face_parts:
        pytest.skip("local VRM has no skin face part")
    parts = [face_parts[0]]
    report = kata.anatomy(character, parts=parts)
    if "turn it to +Z" not in report["scale"].get("unknown", ""):
        pytest.skip("local VRM already faces +Z")
    assert not values(report)
    turned = kata.anatomy(character, parts=parts, hints={"turn": True})
    assert turned["scale"]["eye_confidence"] == "confirmed"
    assert turned["scale"]["axes"][2][2] == pytest.approx(-1)
    assert turned["metrics"]["head.nose_projection"]["value"] > 0


@pytest.mark.local_resource
@pytest.mark.parametrize("name", list(LOCAL_BASES["bases"]))
@pytest.mark.parametrize("degrees", [-10, 10])
def test_base_moved_and_pitched(name: str, degrees: int) -> None:
    path = LOCAL_BASE_FILES.get(name)
    if path is None:
        pytest.skip(f"list base {name} in the KATA_LOCAL_INDEX file")
    character = annotated(path)
    raw = character.part("head.face")
    binds = character.mapping["expressions"]["eye.blink"]
    source = next(b["morph"] for b in binds if b["part"] == "head.face")
    part = kata.Part(raw.positions, raw.indices, morphs={"eye.blink": raw.morphs[source]})
    moved = part.replace(positions=part.positions + np.array([0.005, 0.0, 0.0]))
    check(read(moved), LOCAL_BASES["bases"][name])
    pivot = np.array(read(part)["scale"]["origin"])
    angle = np.radians(degrees)
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, co, -si], [0, si, co]])
    pitched = part.replace(
        positions=pivot + (part.positions - pivot) @ rotation.T,
        morphs={"eye.blink": kata.Morph(part.morphs["eye.blink"].positions @ rotation.T)},
    )
    assert "pitch" in read(pitched)["scale"]["unknown"]
    corrected = read(pitched, hints={"pitch": degrees})
    check(corrected, LOCAL_BASES["bases"][name])
    scale = corrected["scale"]
    for key in ("nose.tip", "chin.bottom", "eye.L.outer"):
        point = corrected["landmarks"][key]
        assert np.array(scale["origin"]) + scale["e"] * (np.array(point["at"]) @ scale["axes"]) == pytest.approx(
            point["position"], abs=1e-7
        )


def test_large_pair_beats_a_better_closing_decoy() -> None:
    part = face().part("head.face")
    points, t, u = grid()
    sniff = np.zeros_like(points)
    for box in holes(mirror=True)[2:4]:
        ring = rim(box, u, t)
        sniff[ring, 1] = box[2] - t[ring]
    blink = part.morphs["eye.blink"].positions * 0.9
    # Allow even nostril-sized holes through the shape filter to exercise ranking.
    standard = copy.deepcopy(STANDARD)
    standard["targets"]["head"]["openings"]["width_fraction"][0] = 0.01
    report = read(
        part.replace(morphs={"eye.blink": kata.Morph(blink), "sniff": kata.Morph(sniff * SCALE)}), standard=standard
    )
    assert report["scale"]["e"] == pytest.approx(SCALE, abs=SCALE * TOLERANCE)
    assert report["scale"]["eye_confidence"] == "confirmed"
    assert "control eye.blink" in report["scale"]["evidence"][1]
    bare = read(part.replace(morphs={}), standard=standard)
    assert "eyes=" in bare["scale"]["unknown"]


def test_independent_winks_and_singular_fit() -> None:
    part = face().part("head.face")
    left = part.morphs["eye.blink"].positions.copy()
    right = left.copy()
    x = part.positions[:, 0]
    left[x < 0] = 0
    right[x > 0] = 0
    one = part.replace(morphs={"eye.wink.L": kata.Morph(left)})
    assert "each eye" in read(one)["scale"]["unknown"]
    both = one.replace(morphs={**one.morphs, "eye.wink.R": kata.Morph(right)})
    mapped = (
        kata.Character()
        .with_part("head.face", both)
        .with_mapping({"expressions": {name: [bind(name)] for name in both.morphs}})
    )
    report = kata.anatomy(mapped)
    assert report["scale"]["eye_confidence"] == "confirmed"
    assert "eye.wink.L and eye.wink.R" in report["scale"]["evidence"][1]
    left[x < 0, 0] = -x[x < 0]
    bad = read(part.replace(morphs={"collapse": kata.Morph(left)}))
    assert "each eye" in bad["scale"]["unknown"]
    assert not values(bad)


def test_translation_and_facing() -> None:
    part = face().part("head.face")
    moved = read(part.replace(positions=part.positions + np.array([0.05, 0.0, -0.03])))
    assert values(moved) == pytest.approx(expected(), abs=TOLERANCE)
    assert "facing checked" in moved["scale"]["evidence"][-1]
    reversed_face = part.replace(positions=part.positions * [-1, 1, -1])
    assert "turn it to +Z" in read(reversed_face)["scale"]["unknown"]
    assert values(read(reversed_face, hints={"turn": True})) == pytest.approx(expected(), abs=TOLERANCE)
    flat = part.positions.copy()
    flat[:, 2] = 0
    assert "facing" in read(part.replace(positions=flat))["scale"]["unknown"]


@pytest.mark.parametrize("height", [1.0, 1.01, 1.1])
def test_missing_chin_never_sets_zero_or_negative_scale(height: float) -> None:
    part = face().part("head.face")
    _, t, _ = grid()
    keep = (np.abs(part.positions[:, 0]) > 0.006) | (t >= height)
    report = read(part.replace(indices=part.indices[keep[part.indices].all(axis=1)]))
    assert "chin" in report["scale"]["unknown"]
    assert not values(report)
    assert all("band" not in m for m in report["metrics"].values())
    json.dumps(report, allow_nan=False)


def test_clipped_chin_requires_evidence_and_explicit_anchor_restores_scale() -> None:
    part = face().part("head.face")
    standard = copy.deepcopy(STANDARD)
    standard["targets"]["head"]["chin"]["reach"] = 0.5
    assert "chin window" in read(part, standard=standard)["scale"]["unknown"]
    chin = read(part)["landmarks"]["chin.bottom"]
    marked = part.replace(landmarks={"bottom": (chin["face"], tuple(chin["barycentric"]))})
    hinted = read(marked, standard=standard, hints={"chin": "bottom"})
    assert hinted["scale"]["e"] == pytest.approx(SCALE, abs=SCALE * TOLERANCE)
    assert hinted["landmarks"]["chin.bottom"]["confidence"] == "given"
    assert hinted["landmarks"]["chin.front"]["confidence"] == "geometric"
    assert hinted["metrics"]["head.jaw_width"]["confidence"] == "geometric"


@pytest.mark.parametrize("both", [True, False])
def test_sections_need_depth_cuts_on_both_sides(*, both: bool) -> None:
    part = face().part("head.face")
    _, _, u = grid()
    keep = (np.abs(u) if both else u) <= 1
    report = read(part.replace(indices=part.indices[keep[part.indices].all(axis=1)]))
    assert "depth limit" in report["sections"]["jaw"]["unknown"]
    assert "depth limit" in report["metrics"]["head.jaw_ratio"]["unknown"]
    assert "depth limit" in report["curves"]["contour.L"]["unknown"]
    assert report["metrics"]["head.eye_width"]["value"] == pytest.approx(expected()["head.eye_width"])


def test_curves_do_not_bridge_missing_levels() -> None:
    part = face().part("head.face")
    _, t, _ = grid()
    gap = (t > 0.38) & (t < 0.57)
    report = read(part.replace(indices=part.indices[~gap[part.indices].any(axis=1)]))
    for name in ("profile", "cheek45.R", "contour.L"):
        assert "unknown" in report["curves"][name]
    assert "unknown" in report["metrics"]["head.cheek_peak"]
    assert "unknown" in report["metrics"]["head.cheek_bow"]
    assert report["scale"]["eye_confidence"] == "confirmed"


def test_ordered_hints_and_renamed_openings() -> None:
    part = face(open_holes=False, marks=True).part("head.face")
    hints = {side: sorted(k for k in part.landmarks if k.startswith(f"eye.{side}.")) for side in "LR"}
    hints["L"].reverse()
    standard = copy.deepcopy(STANDARD)
    head = standard["targets"]["head"]
    head["openings"]["eyes"][0] = "left"
    head["curves"]["eye.L"]["kind"]["opening"] = "left"
    head["landmarks"]["chin"] = head["landmarks"]["nose.tip"]
    report = read(part, hints={"eyes": hints}, standard=standard)
    assert report["landmarks"]["chin"] == report["landmarks"]["nose.tip"]
    curve = report["curves"]["eye.L"]
    assert curve["closed"]
    assert [p["face"] for p in curve["points"]] == [part.landmarks[k][0] for k in hints["L"]]
    assert "no opening" in report["landmarks"]["eye.L.top"]["unknown"]


@pytest.mark.parametrize("step", [-1, 0, 0.05])
def test_invalid_samples_and_empty_metrics_are_unknown(step: float) -> None:
    standard = copy.deepcopy(STANDARD)
    head = standard["targets"]["head"]
    profile = head["curves"]["profile"]["kind"]["profile"]
    profile["step"] = step
    if step > 0:
        profile["to"] = profile["from"]
    head["metrics"]["head.eye_width"]["of"]["opening"]["curves"] = []
    report = kata.anatomy(face(), standard=standard)
    assert "unknown" in report["curves"]["profile"]
    assert "unknown" in report["metrics"]["head.eye_width"]


def test_rest_geometry_ignores_joint_pose() -> None:
    part = face().part("head.face")
    skeleton = kata.Skeleton(["skull"], [-1], [[0, 0, 0]], [[0, 0, 0, 1]], [[1, 1, 1]], [np.eye(4)])
    skinned = part.replace(
        joints=np.zeros((len(part.positions), 4), dtype=np.uint16), weights=[[1, 0, 0, 0]] * len(part.positions)
    )
    character = kata.Character().with_skeleton(skeleton).with_part("head.face", skinned)
    character = character.with_mapping({"bones": {"head": "skull"}})
    posed = kata.pose(character, {"name": "nod", "bones": {"head": {"axis": [1, 0, 0], "degrees": 20}}})
    assert kata.anatomy(character) == kata.anatomy(posed)


def test_off_centre_selection_needs_ordered_eyes() -> None:
    part = face(marks=True).part("head.face")
    positions = part.positions.copy()
    positions[positions[:, 0] > 0.068, 0] += 0.04
    asymmetric = part.replace(positions=positions)
    assert "hints eyes" in read(asymmetric)["scale"]["unknown"]
    report = read(asymmetric, hints={"eyes": {"L": "eye.L", "R": "eye.R"}})
    assert report["scale"]["eye_confidence"] == "given"
    assert report["metrics"]["head.eye_width"]["value"] == pytest.approx(expected()["head.eye_width"])


def test_invalid_section_end_and_colliding_names() -> None:
    standard = copy.deepcopy(STANDARD)
    head = standard["targets"]["head"]
    head["landmarks"]["jaw.L"]["find"]["section"]["end"] = "top"
    character = face()
    with pytest.raises(ValueError, match="top"):
        kata.anatomy(character, standard=standard)
    head["landmarks"]["jaw.L"]["find"]["section"]["end"] = "left"
    head["openings"]["mouth"] = head["openings"]["eyes"][0]
    with pytest.raises(ValueError, match="distinct"):
        kata.anatomy(character, standard=standard)
