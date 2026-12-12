import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest

import kata
from kata_base import fetch, makehuman
from kata_base.anime.build import mapping
from kata_base.anime.measure import measure
from kata_base.build import build
from kata_base.geometry import heads
from kata_base.manifest import Data, hints, load, resolve
from kata_base.retarget import reshape
from kata_base.vocabulary import annotate
from tests.test_export import validate

BASES = Path(__file__).parents[1] / "assets" / "kata_base" / "bases"
KNOT = {"knots": [[0.0, 0.0], [1.0, 1.0]]}


def chain(names: list[str], heights: list[float]) -> kata.Skeleton:
    world = np.array([[0.0, y, 0.0] for y in heights])
    local = world - np.vstack([[0.0, 0.0, 0.0], world[:-1]])
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return kata.Skeleton(names, list(range(-1, count - 1)), local, [[0, 0, 0, 1]] * count, [[1, 1, 1]] * count, binds)


def ladder(rows: int = 5) -> kata.Character:
    ys = np.linspace(0.0, 1.0, rows)
    ring = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [-0.1, 0.0, 0.0]])
    positions = np.concatenate([ring + np.array([0.0, y, 0.0]) for y in ys])
    faces = []
    for r in range(rows - 1):
        for c in range(3):
            a, b, d, e = 3 * r + c, 3 * r + (c + 1) % 3, 3 * (r + 1) + (c + 1) % 3, 3 * (r + 1) + c
            faces += [[a, b, d], [a, d, e]]
    bone = np.minimum(np.arange(len(positions)) // 3 * 3 // rows, 2)
    joints = np.stack([bone, np.zeros_like(bone), np.zeros_like(bone), np.zeros_like(bone)], 1)
    weights = np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))
    part = kata.Part(positions, faces, joints=joints, weights=weights)
    return kata.Character().with_skeleton(chain(["hips", "spine", "head"], [0.0, 0.4, 0.8])).with_part("body", part)


def spec(**sections: object) -> Data:
    return Data(
        {"params": {"height": {"default": 1.0, "min": 0.5, "max": 2.0}, "stretch": {"default": 1.0}}, **sections}
    )


def test_reshape_scales_bone_lengths_then_fits_the_height() -> None:
    manifest = spec(retarget={"height": "height", "sides": [], "bones": {"hips": {"stretch": {"length": KNOT}}}})
    character = ladder()
    tall = reshape(character, manifest, {"height": 1.0, "stretch": 1.0})
    assert np.isclose(tall.part("body").positions[:, 1].max(), 1.0)
    stretched = reshape(character, manifest, {"height": 2.0, "stretch": 0.5})
    heads = kata.world_matrices(stretched)[:, :3, 3]
    assert np.isclose(stretched.part("body").positions[:, 1].max(), 2.0)
    assert heads[1, 1] < heads[2, 1] - heads[1, 1]
    assert kata.diff(character, stretched).changed == [
        "body/positions",
        "skeleton/inverse_binds",
        "skeleton/translations",
    ]


def test_params_resolve_with_defaults_and_hint_outside_typical_ranges() -> None:
    manifest = spec()
    assert resolve(manifest, {"height": 3.0}) == {"height": 3.0, "stretch": 1.0}
    assert hints(manifest, {"height": 3.0}) == ["height=3.0 is outside the typical range 0.5..2.0"]
    with pytest.raises(ValueError, match="unknown params"):
        resolve(manifest, {"width": 1.0})


def holed() -> kata.Character:
    angle = 2 * np.pi * np.arange(8) / 8
    inner = np.stack([0.3 + 0.05 * np.cos(angle), 1.0 + 0.03 * np.sin(angle), np.zeros(8)], 1)
    outer = np.stack([0.3 + 0.1 * np.cos(angle), 1.05 + 0.1 * np.sin(angle), np.zeros(8)], 1)
    faces = []
    for k in range(8):
        n = (k + 1) % 8
        faces += [[k, 8 + k, 8 + n], [k, 8 + n, n]]
    count = 16
    part = kata.Part(
        np.vstack([inner, outer]),
        faces,
        joints=[[0, 0, 0, 0]] * count,
        weights=[[1, 0, 0, 0]] * count,
    )
    return kata.Character().with_skeleton(chain(["head"], [1.0])).with_part("face", part)


def test_vocabulary_is_data_and_lid_chains_run_inner_to_outer() -> None:
    lid = {"near": "head", "offset": [0.3, 0.0, 0.0], "from": "inner"}
    manifest = Data(
        {
            "vocabulary": {
                "part": "face",
                "regions": {"skin": {"joints": ["head"], "min": 0.5}},
                "landmarks": {"tip": {"near": "head", "offset": [0.4, 0.05, 0.0]}},
                "correspondences": {"lid.upper": {**lid, "side": "upper"}, "lid.lower": {**lid, "side": "lower"}},
            }
        }
    )
    part = annotate(holed(), manifest).part("face")
    assert len(part.regions["skin"]) == len(part.indices)
    tip_face, tip_weights = part.landmarks["tip"]
    assert np.allclose(part.positions[part.indices[tip_face][np.argmax(tip_weights)]], [0.4, 1.05, 0.0])
    upper = [
        part.positions[part.indices[f][np.argmax(w)]]
        for name, (f, w) in sorted(part.landmarks.items())
        if name.startswith("lid.upper")
    ]
    assert len(upper) == 5
    assert upper[0][0] < upper[-1][0]
    assert all(p[1] >= 1.0 - 1e-6 for p in upper)


def write(root: Path, name: str, text: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)


def test_makehuman_loaders_keep_the_body_group_and_bake_targets(tmp_path: Path) -> None:
    write(
        tmp_path,
        "base.obj",
        "v 0 -1 0\nv 1 -1 0\nv 1 0 0\nv 0 0 0\nv 5 5 5\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "g body\nf 1/1 2/2 3/3 4/4\ng helper-x\nf 5/1 1/2 2/3\n",
    )
    write(tmp_path, "up.target", "# header\n0 0 0.5 0\n")
    joints = {"root____head": [0, 1], "arm-1____head": [2]}
    bones = {"root": {"head": "root____head", "parent": None}, "arm-1": {"head": "arm-1____head", "parent": "root"}}
    write(tmp_path, "rig.mhskel", json.dumps({"bones": bones, "joints": joints}))
    write(tmp_path, "w.mhw", json.dumps({"weights": {"root": [[0, 1.0], [1, 1.0], [3, 1.0]], "arm-1": [[2, 1.0]]}}))
    source = {
        "roles": {"mesh": "base.obj", "skeleton": "rig.mhskel", "weights": "w.mhw"},
        "groups": ["body"],
        "part": "body",
        "unit": 0.1,
        "targets": {},
        "driven": {"lift": {"up.target": KNOT}},
    }
    character = makehuman.character(Data({"source": source}), tmp_path, {"lift": 1.0})
    part = character.part("body")
    skeleton = character.skeleton
    assert skeleton is not None
    assert skeleton.names == ["root", "arm-1"]
    assert len(part.positions) == 4
    assert len(part.indices) == 2
    assert np.isclose(part.positions[:, 1].min(), 0.0)
    assert np.isclose(part.positions[:, 1].max(), 0.1)
    assert np.isclose(kata.world_matrices(character)[0, 1, 3], 0.025)


def test_fetch_pins_downloads_by_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"cc0 data"
    monkeypatch.setattr(fetch, "CACHE", tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda _url, timeout: io.BytesIO(payload) if timeout else None)
    good = hashlib.sha256(payload).hexdigest()

    def manifest(digest: str, base: str = "https://example.org/") -> Data:
        return Data(
            {"asset": "a", "source": {"base_url": base, "timeout": 1, "files": {"x/y.bin": {"sha256": digest}}}}
        )

    with pytest.raises(ValueError, match="sha256"):
        fetch.fetch(manifest("0" * 64))
    with pytest.raises(ValueError, match="only https"):
        fetch.fetch(manifest(good, "http://example.org/"))
    assert (fetch.fetch(manifest(good)) / "x" / "y.bin").read_bytes() == payload


def test_base_manifests_name_their_license_and_map_to_vrm_humanoid() -> None:
    for path in BASES.glob("*.json"):
        manifest = load(path)
        source = manifest["source"]
        assert source.s("license")
        assert source.s("provenance")
        assert all(len(source["files"][name].s("sha256")) == 64 for name in source["files"])
        assert {"hips", "head", "leftHand", "rightFoot"} <= set(manifest["humanoid"]["bones"])
        assert resolve(manifest, {}) == {name: manifest["params"][name].f("default") for name in manifest["params"]}


@pytest.mark.local_resource
def test_makehuman_base_is_closed_param_stable_and_exports_to_vrm(tmp_path: Path) -> None:
    manifest = load(BASES / "makehuman_female.json")
    base = build(manifest, resolve(manifest, {}))
    varied = build(manifest, resolve(manifest, {"head_ratio": 5.5, "leg_length": 1.1, "height": 1.75}))
    assert kata.diff(base, varied).changed == [
        "body/normals",
        "body/positions",
        "skeleton/inverse_binds",
        "skeleton/translations",
    ]
    part = base.part("body")
    _, index = np.unique(np.round(part.positions, 6), axis=0, return_inverse=True)
    faces = index.ravel()[part.indices.astype(np.int64)]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    assert set(uses) == {2}
    vrm, _ = kata.export(base, "vrm1", {"bones": manifest["humanoid"]["bones"].raw()}, manifest["export"]["meta"].raw())
    (tmp_path / "base.vrm").write_bytes(vrm)
    validate(tmp_path / "base.vrm")


ANIME = BASES / "anime_female.json"
VRM_PRESETS = {
    "blink",
    "blinkLeft",
    "blinkRight",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
}


@pytest.fixture(scope="module")
def anime() -> tuple[Data, kata.Character]:
    manifest = load(ANIME)
    return manifest, build(manifest, resolve(manifest, {}))


def test_anime_base_is_closed_with_the_standard_loops_and_parts(anime: tuple[Data, kata.Character]) -> None:
    manifest, character = anime
    body = character.part("body")
    _, index = np.unique(np.round(body.positions, 6), axis=0, return_inverse=True)
    faces = index.ravel()[body.indices.astype(np.int64)]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1]) == {2}
    loops = {
        name: sum(1 for mark in body.landmarks if mark.startswith(name)) - 2 for name in ("eye.L", "eye.R", "mouth")
    }
    assert 22 <= loops["eye.L"] == loops["eye.R"] <= 25
    assert 24 <= loops["mouth"] <= 30
    for feature in ("eye", "mouth"):
        assert len(manifest["head"][feature].v("rings")) - 1 >= 4
    regions = manifest["measure"]["regions"].names("face_triangles")
    assert 1645 <= sum(len(body.regions[key]) for key in regions) <= 2152
    for path in character.parts():
        part = character.part(path)
        assert part.material in character.materials
        assert part.normals is not None
        assert np.allclose(np.linalg.norm(part.normals, axis=1), 1.0)
    for side in "LR":
        assert {
            f"eye.{side}.sclera",
            f"eye.{side}.iris",
            f"eye.{side}.highlight",
            f"eye.{side}.lashes",
            f"brow.{side}",
        } <= set(character.parts())
    assert len(body.regions["mouth_interior"]) > 0


def test_anime_base_measures_inside_the_standard_bands(anime: tuple[Data, kata.Character]) -> None:
    manifest, character = anime
    spec = manifest["params"]
    outside = {k: v for k, v in measure(character, manifest).items() if not spec[k].f("min") <= v <= spec[k].f("max")}
    assert outside == {}


def test_expressions_cover_vrm_presets_and_check_finds_exactly_the_known_problems(
    anime: tuple[Data, kata.Character],
) -> None:
    manifest, character = anime
    mapped = mapping(manifest.with_params(resolve(manifest, {})), character)
    assert set(mapped["expressions"]) >= VRM_PRESETS
    blink = {entry["part"] for entry in mapped["expressions"]["blink"]}
    assert {"body", "eye.L.lashes", "eye.L.sclera"} <= blink
    report = kata.check(character, mapping=mapped)
    problems = sorted(
        [f["pose"], f["kind"], f["a"]["path"], f["b"]["path"], f["count"]]
        for f in report["findings"]
        if f["kind"] in {"intersection", "detached"}
    )
    assert problems == json.loads((Path(__file__).parent / "data" / "anime-base-problems.json").read_text())
    assert report["coverage"]["skipped_poses"] == []
    assert set(report["coverage"]["poses"]) >= VRM_PRESETS


def test_individual_morphs_do_not_cross_or_detach(anime: tuple[Data, kata.Character]) -> None:
    _, character = anime
    morphs: dict[str, list[dict[str, str | float]]] = {}
    for path in character.parts():
        for name in character.part(path).morphs:
            morphs.setdefault(name, []).append({"part": path, "morph": name, "weight": 1.0})
    assert len(morphs) >= 50
    assert {name.split(".")[0] for name in morphs} == {"eye", "brow", "mouth"}
    poses = [{"name": name, "morphs": binds} for name, binds in sorted(morphs.items())]
    report = kata.check(character, poses={"schema": 2, "poses": poses})
    assert report["coverage"]["skipped_poses"] == []
    assert report["problems"] == 0, [f for f in report["findings"] if f["kind"] in {"intersection", "detached"}]


def test_finger_joints_drive_each_digit_and_curl_without_folds(anime: tuple[Data, kata.Character]) -> None:
    manifest, character = anime
    body = character.part("body")
    skeleton = character.skeleton
    assert skeleton is not None
    assert body.joints is not None
    assert body.weights is not None
    mapped = manifest["humanoid"]["bones"]
    turns = {}
    for side, sign in (("left", -1), ("right", 1)):
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            parent = mapped.s(side + "Hand")
            links = ("Metacarpal", "Proximal", "Distal") if digit == "Thumb" else ("Proximal", "Intermediate", "Distal")
            for link in links:
                bone = mapped.s(side + digit + link)
                index = skeleton.names.index(bone)
                assert skeleton.names[skeleton.parents[index]] == parent
                assert np.any((body.joints == index) & (body.weights > 0))
                parent = bone
                if digit != "Thumb":
                    turns[bone] = {"axis": [0, 0, sign], "degrees": 55}
    curled = kata.evaluate(kata.pose(character, {"name": "curl", "joints": turns}))["body"]
    assert len(kata.intersecting_faces(curled, body.indices)["crossing"]) == 0


def test_anime_params_regenerate_with_the_same_topology(anime: tuple[Data, kata.Character]) -> None:
    manifest, character = anime
    varied = build(manifest, resolve(manifest, {"heads_tall": 7.0, "eye_width": 0.21, "stature": 1.65, "bust": 0.25}))
    for path in character.parts():
        assert np.array_equal(character.part(path).indices, varied.part(path).indices), path
    assert set(character.part("body").morphs) == set(varied.part("body").morphs)
    assert np.isclose(measure(varied, manifest)["heads_tall"], 7.0, atol=0.25)


def test_anime_base_exports_a_valid_vrm_with_all_presets(anime: tuple[Data, kata.Character], tmp_path: Path) -> None:
    manifest, character = anime
    mapped = mapping(manifest.with_params(resolve(manifest, {})), character)
    vrm, notes = kata.export(character, "vrm1", dict(mapped), manifest["export"]["meta"].raw())
    path = tmp_path / "base.vrm"
    path.write_bytes(vrm)
    issues = validate(path)["issues"]
    assert issues["numErrors"] == 0
    assert issues["numWarnings"] == 0
    restored, _ = kata.load(path)
    joints = heads(restored)
    for side, sign in (("left", 1), ("right", -1)):
        arm = [joints[mapped["bones"][side + bone]] for bone in ("UpperArm", "LowerArm", "Hand")]
        reach = np.diff(arm, axis=0)
        assert np.all(sign * reach[:, 0] > 0)
        assert np.allclose(reach[:, 1:], 0, atol=1e-6)
    assert any(note["subject"] == "morphs" for note in notes)
    assert any(note["subject"] == "rest pose" and "leftUpperArm" in note["note"] for note in notes)


def test_anime_base_builds_the_same_bytes_twice(anime: tuple[Data, kata.Character], tmp_path: Path) -> None:
    manifest, character = anime
    character.save(tmp_path / "first.glb")
    build(manifest, resolve(manifest, {})).save(tmp_path / "second.glb")
    assert (tmp_path / "first.glb").read_bytes() == (tmp_path / "second.glb").read_bytes()
