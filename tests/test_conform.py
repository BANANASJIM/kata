import json
import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata_base.build import build
from kata_base.manifest import load, resolve
from tests.test_local import gltf_json, vrm_humanoid

DATA = Path(__file__).parent / "data"
STANDARD = kata.default_standard()["geometry"]
ARM = math.radians(40)
SPREAD = math.radians(3)
HEAD = 0.24
STATURE = 1.54
SIDES = (("L", 1.0), ("R", -1.0))


def joint_world() -> dict[str, tuple[str | None, list[float]]]:
    joints: dict[str, tuple[str | None, list[float]]] = {
        "pelvis": (None, [0.0, 0.85, 0.0]),
        "spine": ("pelvis", [0.0, 0.95, 0.0]),
        "chest": ("spine", [0.0, 1.1, 0.0]),
        "neck": ("chest", [0.0, 1.3, 0.0]),
        "head": ("neck", [0.0, 1.36, 0.02]),
        "spring.hair": ("head", [0.0, 1.5, -0.05]),
    }
    for side, sign in SIDES:
        upper = [sign * 0.18, 1.2, 0.0]
        fore = [upper[0] + sign * 0.2 * math.cos(ARM), 1.2 - 0.2 * math.sin(ARM), 0.0]
        hand = [fore[0] + sign * 0.18 * math.cos(ARM), fore[1] - 0.18 * math.sin(ARM), 0.0]
        shin = [sign * (0.08 + 0.38 * math.tan(SPREAD)), 0.42, 0.0]
        joints |= {
            f"eye.{side}": ("head", [sign * 0.03, 1.42, 0.06]),
            f"clavicle.{side}": ("chest", [sign * 0.04, 1.25, 0.0]),
            f"upper_arm.{side}": (f"clavicle.{side}", upper),
            f"forearm.{side}": (f"upper_arm.{side}", fore),
            f"hand.{side}": (f"forearm.{side}", hand),
            f"thigh.{side}": ("pelvis", [sign * 0.08, 0.8, 0.0]),
            f"shin.{side}": (f"thigh.{side}", shin),
            f"foot.{side}": (f"shin.{side}", [shin[0], 0.06, 0.0]),
            f"toes.{side}": (f"foot.{side}", [shin[0], 0.01, 0.1]),
        }
        for digit in ("thumb", "index", "middle", "ring", "little"):
            parent = f"hand.{side}"
            for link in ("01", "02", "03"):
                name = f"finger.{side}.{digit}.{link}"
                joints[name] = (parent, [hand[0] + sign * 0.02 * int(link), hand[1] - 0.01, 0.0])
                parent = name
    return joints


def turned(points: np.ndarray, *, turn: bool) -> np.ndarray:
    return points * np.array([-1.0, 1.0, -1.0]) if turn else points


def skeleton(joints: dict[str, tuple[str | None, list[float]]], *, turn: bool) -> kata.Skeleton:
    names = list(joints)
    parents = [names.index(parent) if parent else -1 for parent, _ in joints.values()]
    world = turned(np.array([position for _, position in joints.values()]), turn=turn)
    local = world - np.where(np.array(parents)[:, None] >= 0, world[parents], 0.0)
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return kata.Skeleton(names, parents, local, [[0.0, 0.0, 0.0, 1.0]] * count, [[1.0, 1.0, 1.0]] * count, binds)


Anchor = tuple[int, tuple[float, float, float]]


def rigid(
    positions: list[list[float]] | list[np.ndarray],
    faces: list[list[int]],
    joint: int,
    *,
    turn: bool,
    landmarks: dict[str, Anchor] | None = None,
) -> kata.Part:
    count = len(positions)
    return kata.Part(
        turned(np.array(positions, dtype=np.float64), turn=turn),
        faces,
        joints=[[joint, 0, 0, 0]] * count,
        weights=[[1.0, 0.0, 0.0, 0.0]] * count,
        landmarks=landmarks,
    )


def grid(
    xs: np.ndarray, ys: np.ndarray, depth: Callable[[float, float], float]
) -> tuple[list[list[float]], list[list[int]]]:
    positions = [[x, y, depth(x, y)] for y in ys for x in xs]
    faces = []
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            a, b = r * len(xs) + c, r * len(xs) + c + 1
            faces += [[a, b, b + len(xs)], [a, b + len(xs), a + len(xs)]]
    return positions, faces


def vertex(faces: list[list[int]], v: int) -> tuple[int, tuple[float, float, float]]:
    face = next(i for i, f in enumerate(faces) if v in f)
    return face, tuple(1.0 if corner == v else 0.0 for corner in faces[face])  # type: ignore[return-value]


def torso(joint: int, *, turn: bool) -> kata.Part:
    def half(y: float) -> float:
        return 0.15 if y < 0.86 else 0.07 if y < 1.0 else 0.1

    rows = np.round(np.arange(0.7, 1.2001, 0.005), 4)
    depths = np.linspace(-0.05, 0.05, 6)
    positions = [[sign * half(y), y, z] for y in rows for sign in (1.0, -1.0) for z in depths]
    faces = []
    per = 2 * len(depths)
    for r in range(len(rows) - 1):
        for s in range(2):
            for c in range(len(depths) - 1):
                a = r * per + s * len(depths) + c
                faces += [[a, a + 1, a + per + 1], [a, a + per + 1, a + per]]
    return rigid(positions, faces, joint, turn=turn)


def proportions(*, turn: bool = False) -> kata.Character:
    joints = joint_world()
    names = list(joints)
    index = names.index
    face_pos, face_faces = grid(
        np.round(np.arange(-0.06, 0.0601, 0.01), 4),
        np.round(np.arange(1.3, 1.5001, 0.01), 4),
        lambda x, _: 0.1 - 5 * x * x,
    )
    mouth = [i for i, p in enumerate(face_pos) if math.isclose(p[1], 1.33) and abs(p[0]) < 0.025]
    marks = {f"mouth.{lip}.{n:02d}": vertex(face_faces, v) for lip in ("upper", "lower") for n, v in enumerate(mouth)}
    hair = [
        [-0.01, 1.54, 0.06],
        [0.01, 1.54, 0.06],
        [0.0, 1.53, 0.06],
        [0.1, 1.58, 0.0],
        [0.11, 1.58, 0.0],
        [0.1, 1.57, 0.0],
    ]
    strand = [[0.0, 1.6, 0.06], [0.01, 1.6, 0.06], [0.0, 1.59, 0.06]]
    hand = np.array(joints["hand.L"][1])
    character = kata.Character().with_skeleton(skeleton(joints, turn=turn))
    parts = {
        "head.face": rigid(face_pos, face_faces, index("head"), turn=turn, landmarks=marks),
        "hair.cap": rigid(hair, [[0, 1, 2], [3, 4, 5]], index("head"), turn=turn),
        "hair.strand": rigid(strand, [[0, 1, 2]], index("spring.hair"), turn=turn),
        "body.skin": torso(index("spine"), turn=turn),
        "body.hand": rigid(
            list(np.add(hand, [[0.15, 0, 0], [0.1, 0.01, 0], [0.1, -0.01, 0]])), [[0, 1, 2]], index("hand.L"), turn=turn
        ),
        "body.finger": rigid(
            list(np.add(hand, [[0.12, 0, 0.01], [0.11, 0, 0], [0.11, 0.01, 0]])),
            [[0, 1, 2]],
            index("finger.L.index.03"),
            turn=turn,
        ),
        "shoe.L": rigid(
            [[0.1, 0.0, -0.04], [0.1, 0.0, 0.16], [0.1, 0.05, 0.0]], [[0, 1, 2]], index("foot.L"), turn=turn
        ),
    }
    for side, sign in SIDES:
        parts[f"eye.{side}.sclera"] = rigid(
            [[sign * 0.02, 1.4, 0.07], [sign * 0.06, 1.4, 0.07], [sign * 0.06, 1.44, 0.07], [sign * 0.02, 1.44, 0.07]],
            [[0, 1, 2], [0, 2, 3]],
            index("head"),
            turn=turn,
        )
    for path, part in parts.items():
        character = character.with_part(path, part)
    return character


def items(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in report["items"]}


def test_proportions_measure_their_known_values() -> None:
    report = kata.conform(proportions(), "female")
    got = {key: item["value"] for key, item in items(report).items()}
    fore = np.array(joint_world()["forearm.L"][1])
    expected = {
        "stature": STATURE,
        "heads_tall": STATURE / HEAD,
        "eye_line": 0.12 / HEAD,
        "mouth_line": 0.03 / HEAD,
        "eye_white_width": 0.04 / HEAD,
        "eye_white_height": 0.04 / HEAD,
        "eye_white_gap": 0.04 / HEAD,
        "jaw_width": 0.12 / HEAD,
        "shoulder_width": 0.36 / HEAD,
        "hip_joint_width": 0.16 / HEAD,
        "chest_width": 0.2 / HEAD,
        "waist_width": 0.14 / HEAD,
        "hip_width": 0.3 / HEAD,
        "leg_length": 0.8 / STATURE,
        "leg_over_torso": 0.8 / 0.5,
        "thigh_over_shin": (0.38 / math.cos(SPREAD)) / math.hypot(0.36, 0.0),
        "upper_arm": np.linalg.norm(fore - np.array(joint_world()["upper_arm.L"][1])) / HEAD,
        "forearm": 0.18 / HEAD,
        "hand": 0.15 / HEAD,
        "foot": 0.2 / HEAD,
        "arm_angle": 40.0,
        "leg_spread": 3.0,
    }
    assert {key: got[key] for key in expected} == pytest.approx(expected, rel=1e-5)
    assert report["frame"]["evidence"]["notes"] == [
        "crown: top of the hair skinned to head in the column above the face"
    ]
    shoulder = items(report)["shoulder_width"]
    assert shoulder["evidence"]["joints"] == {"upper_arm.L": "upper_arm.L", "upper_arm.R": "upper_arm.R"}
    assert shoulder["location"] == pytest.approx([0.0, 1.2, 0.0])


def test_measures_do_not_depend_on_which_way_the_character_faces() -> None:
    front, back = kata.conform(proportions(), "female"), kata.conform(proportions(turn=True), "female")
    for a, b in zip(front["items"], back["items"], strict=True):
        assert (a["id"], a["status"]) == (b["id"], b["status"])
        assert a["value"] == pytest.approx(b["value"], abs=1e-9), a["id"]
    assert "x times -1 and z times -1" in back["frame"]["evidence"]["notes"][-1]
    assert kata.conform(proportions(), "female") == front


def annulus(
    count: int, rings: int, center: tuple[float, float], start: int
) -> tuple[list[list[float]], list[list[int]]]:
    positions = [
        [
            center[0] + (0.01 + 0.005 * r) * math.cos(math.tau * i / count),
            center[1] + (0.01 + 0.005 * r) * math.sin(math.tau * i / count),
            0.1,
        ]
        for r in range(rings + 1)
        for i in range(count)
    ]
    faces = []
    for r in range(rings):
        for i in range(count):
            a, b = r * count + i, r * count + (i + 1) % count
            faces += [[start + a, start + b, start + b + count], [start + a, start + b + count, start + a + count]]
    return positions, faces


def opening(eye: int, eye_rings: int, mouth: int, mouth_rings: int, *, socket: bool) -> kata.Character:
    eye_pos, eye_faces = annulus(eye, eye_rings, (0.03, 1.42), 0)
    mouth_pos, mouth_faces = annulus(mouth, mouth_rings, (0.0, 1.33), len(eye_pos))
    positions, faces = eye_pos + mouth_pos, eye_faces + mouth_faces
    regions = {}
    if socket:
        positions.append([0.03, 1.42, 0.09])
        center = len(positions) - 1
        regions["eye_socket.L"] = list(range(len(faces), len(faces) + eye))
        faces += [[i, center, (i + 1) % eye] for i in range(eye)]
    half = eye // 2
    marks = {f"eye.L.upper.{n:02d}": vertex(faces, v) for n, v in enumerate(range(half + 1))}
    marks |= {f"eye.L.lower.{n:02d}": vertex(faces, v % eye) for n, v in enumerate(range(half, eye + 1))}
    start = len(eye_pos)
    marks |= {f"mouth.upper.{n:02d}": vertex(faces, start + v) for n, v in enumerate(range(mouth // 2 + 1))}
    marks |= {
        f"mouth.lower.{n:02d}": vertex(faces, start + v % mouth) for n, v in enumerate(range(mouth // 2, mouth + 1))
    }
    part = kata.Part(positions, faces, regions=regions, landmarks=marks)
    return kata.Character().with_part("head.face", part)


@pytest.mark.parametrize("socket", [False, True])
def test_topology_counts_loops_rings_and_triangles(*, socket: bool) -> None:
    character = opening(24, 5, 28, 3, socket=socket)
    got = items(kata.conform(character, "female"))
    values = {
        key: got[key]["value"]
        for key in ("eye_loop", "eye_rings", "mouth_loop", "mouth_rings", "face_triangles", "triangles")
    }
    faces = 2 * 24 * 5 + 2 * 28 * 3 + (24 if socket else 0)
    assert values == {
        "eye_loop": 24,
        "eye_rings": 5,
        "mouth_loop": 28,
        "mouth_rings": 3,
        "face_triangles": faces,
        "triangles": faces,
    }
    assert [got[key]["status"] for key in ("eye_loop", "eye_rings", "mouth_loop", "mouth_rings")] == [
        "pass",
        "pass",
        "pass",
        "fail",
    ]
    assert got["eye_rings"]["evidence"]["notes"] == ["ring vertex counts outward: [24, 24, 24, 24, 24, 0]"]


def roled(role: str) -> dict[str, Any]:
    return {"op": "adapt", "params": {"role": role}}


def test_parts_are_found_by_path_role_name_and_region() -> None:
    quad = [[0, 1.4, 0.1], [0.01, 1.4, 0.1], [0, 1.41, 0.1]]
    character = kata.Character()
    for path, role in {"目白": "eye", "瞳光": "eye", "EyeExtra": "eye", "brow.L": None}.items():
        character = character.with_part(path, kata.Part(quad, [[0, 1, 2]], source=roled(role) if role else None))
    skin = kata.Part(quad, [[0, 1, 2]], source=roled("body"), regions={"mouth_interior": [0]})
    character = character.with_part("skin", skin)
    got = items(kata.conform(character, "female"))
    found = {
        key: (got[key]["value"], got[key]["status"], got[key]["evidence"].get("parts"))
        for key in got
        if key.startswith("part.")
    }
    assert found == {
        "part.eye_white": (1, "pass", ["目白"]),
        "part.iris": (1, "pass", ["瞳光"]),
        "part.brow": (1, "pass", ["brow.L"]),
        "part.lash": (0, "fail", None),
        "part.mouth_interior": (1, "pass", ["skin:mouth_interior"]),
    }
    bare = items(kata.conform(kata.Character().with_part("thing", kata.Part(quad, [[0, 1, 2]])), "female"))
    assert bare["part.lash"]["status"] == "unknown"
    assert "part rules" in bare["part.lash"]["missing"][0]


def test_unknown_names_what_is_missing_and_never_passes() -> None:
    character = proportions()
    renamed = kata.rename_joints(character, {"eye.L": "EyeL", "toes.R": "ToesR", "finger.R.little.03": "pinky"})
    got = items(kata.conform(renamed, "female"))
    assert (got["eye_line"]["status"], got["eye_line"]["value"], got["eye_line"]["missing"]) == (
        "unknown",
        None,
        ["joint eye.L"],
    )
    assert got["skeleton.humanoid"]["value"] == pytest.approx(21 / 23)
    assert got["skeleton.humanoid"]["evidence"]["notes"] == ["absent: eye.L, toes.R"]
    assert got["skeleton.fingers"]["value"] == pytest.approx(29 / 30)
    mapped = items(kata.conform(renamed, "female", mapping={"bones": {"leftEye": "EyeL", "rightToes": "ToesR"}}))
    assert mapped["eye_line"]["value"] == pytest.approx(0.5, rel=1e-5)
    assert mapped["eye_line"]["evidence"]["joints"]["eye.L"] == "EyeL"
    assert mapped["skeleton.humanoid"]["value"] == 1
    wrong = items(kata.conform(renamed, "female", mapping={"bones": {"eye.L": "nope"}}))
    assert wrong["eye_line"]["missing"] == ["joint eye.L: the mapping names nope, which the skeleton lacks"]
    empty = kata.conform(kata.Character(), "female")
    counted = {"triangles", "skeleton.humanoid", "skeleton.fingers"}
    assert {item["status"] for item in empty["items"] if item["id"] not in counted} == {"unknown"}
    assert {items(empty)[key]["value"] for key in counted} == {0}
    assert empty["frame"]["missing"]


def test_profiles_inherit_and_drop_items() -> None:
    female, male = (kata.conform(proportions(), name) for name in ("female", "male"))
    assert len(female["items"]) == len(STANDARD["metrics"])
    assert {item["id"] for item in female["items"]} - {item["id"] for item in male["items"]} == {
        "chest_width",
        "waist_width",
        "hip_width",
    }
    assert items(male)["heads_tall"]["band"] == STANDARD["profiles"]["male"]["items"]["heads_tall"]["band"]
    assert items(male)["eye_loop"]["band"] == STANDARD["profiles"]["female"]["items"]["eye_loop"]["band"]
    with pytest.raises(ValueError, match="no profile child; the standard has female, male"):
        kata.conform(proportions(), "child")


def test_cli_reports_items_and_exits_3_unless_everything_passes(tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    proportions().save(tmp_path / "in.glb")
    done = subprocess.run(  # noqa: S603
        [binary, "check", "conform", "in.glb", "--profile=female", "--format=tsv"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 3
    header, *rows = done.stdout.splitlines()
    assert header.split("\t")[:8] == ["id", "family", "unit", "value", "band_min", "band_max", "target", "status"]
    assert [row.split("\t")[0] for row in rows] == list(STANDARD["metrics"])
    standard = subprocess.run([binary, "check", "standard"], capture_output=True, text=True, check=True)  # noqa: S603
    assert json.loads(standard.stdout)["geometry"]["metrics"] == STANDARD["metrics"]


EXPECTED_BASE_FAILURES = {
    "eye_white_width": "the sclera mesh runs behind the lids; the base sized its eye opening to the eye-white band",
    "eye_white_height": "same",
    "eye_white_gap": "same",
    "jaw_width": "0.482 H against the p25 0.484 band floor",
    "leg_spread": "legs nearly straight (about 0.9 degrees)",
}


def test_procedural_base_conforms_except_its_known_gaps() -> None:
    manifest = load(Path(__file__).parents[1] / "assets" / "kata_base" / "bases" / "anime_female.json")
    report = kata.conform(build(manifest, resolve(manifest, {})), "female")
    print(json.dumps([[i["id"], i["value"], i["band"], i["status"]] for i in report["items"]]))  # noqa: T201
    statuses = {item["id"]: item["status"] for item in report["items"]}
    assert {key for key, status in statuses.items() if status != "pass"} == set(EXPECTED_BASE_FAILURES)
    assert report["counts"]["unknown"] == 0


def local_dir(name: str, fallback: str) -> Path:
    return Path(os.environ.get(name) or Path(os.environ["KATA_LOCAL_VRM_DIR"]).parents[1] / fallback)


def table(name: str, report: dict[str, Any]) -> None:
    print(f"\n== {name} {report['counts']}")  # noqa: T201
    for item in report["items"]:
        value = "" if item["value"] is None else f"{item['value']:.4g}"
        print(f"{item['id']:20} {value:>8} {item['band']!s:24} {item['status']:7} {'; '.join(item.get('missing', []))}")  # noqa: T201


def well_formed(report: dict[str, Any], profile: str) -> None:
    assert report["profile"] == profile
    assert sum(report["counts"].values()) == len(report["items"])
    for item in report["items"]:
        assert item["status"] in {"pass", "fail", "unknown"}
        assert (item["value"] is None) == (item["status"] == "unknown"), item
        assert bool(item.get("missing")) == (item["status"] == "unknown"), item


@pytest.mark.local_resource
def test_adapted_bases_conform_and_agree_with_the_research_measurements() -> None:
    research = json.loads((DATA / "conform-research.json").read_text())["models"]
    mature = local_dir("KATA_LOCAL_MATURE_DIR", "mature")
    files = sorted(mature.glob("*.glb"))
    assert {file.stem for file in files} >= set(research)
    agreement = []
    for file in files:
        mapping_file = file.with_suffix(".mapping.json")
        if not mapping_file.exists():
            continue
        character, _ = kata.load(file)
        profile = "male" if research.get(file.stem, {}).get("sex") == "M" else "female"
        report = kata.conform(character, profile, mapping=json.loads(mapping_file.read_text()))
        well_formed(report, profile)
        table(file.stem, report)
        got = items(report)
        for key, theirs in research.get(file.stem, {"values": {}})["values"].items():
            ours = got[key]["value"] if key in got else None
            if ours is not None:
                agreement.append((file.stem, key, ours, theirs, abs(ours - theirs) / abs(theirs)))
    print("\n== agreement with research per_model (model, metric, ours, research, relative difference)")  # noqa: T201
    for row in agreement:
        print("{} {} {:.4f} {:.4f} {:.4f}".format(*row))  # noqa: T201
    close = [row for row in agreement if row[4] <= 0.01]
    assert len(close) / len(agreement) >= 0.9


@pytest.mark.local_resource
def test_raw_vroid_models_report_without_crashing() -> None:
    for file in sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")):
        character, _ = kata.load(file)
        report = kata.conform(character, "female", mapping={"bones": vrm_humanoid(gltf_json(file))})
        well_formed(report, "female")
        table(file.stem, report)
        assert items(report)["skeleton.humanoid"]["status"] == "pass"
