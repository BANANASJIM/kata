import os
from pathlib import Path

import numpy as np
import pytest

import kata
from kata_base.geometry import heads
from kata_base.mature import Base, adapt
from kata_base.mature.rig import humanoid
from kata_base.mature.vrm import load_vrm
from tests.test_export import BONES, META
from tests.test_export import humanoid as example


def test_humanoid_keeps_source_names_and_prefers_mmd_deform_chain() -> None:
    names = [
        "腰",
        "下半身",
        "上半身",
        "上半身２",
        "左足",
        "左足D",
        "左ひざD",
        "左足首D",
        "左足先EX",
        "右親指０",
        "左人指１",
    ]
    assert humanoid(names) == {
        "hips": "腰",
        "spine": "上半身",
        "chest": "上半身２",
        "leftUpperLeg": "左足D",
        "leftLowerLeg": "左ひざD",
        "leftFoot": "左足首D",
        "leftToes": "左足先EX",
        "rightThumbMetacarpal": "右親指０",
        "leftIndexProximal": "左人指１",
    }
    assert humanoid(["Rig:Bip001 R Hand_079", "Bip001 L Thigh", "LeftLowerArm", "J_Bip_L_Thumb1"]) == {
        "rightHand": "Rig:Bip001 R Hand_079",
        "leftUpperLeg": "Bip001 L Thigh",
        "leftLowerArm": "LeftLowerArm",
        "leftThumbMetacarpal": "J_Bip_L_Thumb1",
    }


def test_adapt_bakes_once_keeps_authored_data_and_supports_overrides(tmp_path: Path) -> None:
    original = example()
    part = original.part("head.face")
    original = original.with_part("lid", part.replace(morphs={"まばたき": part.morphs["blink"]}))
    base = adapt(original, roles={"head.face": "face", "lid": "lash"})
    c = base.character
    assert base.parts("lash") == ["lid"]
    assert base.parts("face") == ["head.face"]
    assert c.part("head.face").regions.keys() == part.regions.keys()
    assert c.materials == original.materials
    assert c.images == original.images
    assert c.part("head.face").attributes.keys() == part.attributes.keys()
    np.testing.assert_array_equal(c.part("head.face").indices, part.indices)
    assert base.mapping["bones"].items() >= BONES.items()
    joints = heads(c)
    assert joints["Hand.L"][1] < joints["LowerArm.L"][1] < joints["UpperArm.L"][1]
    restored = adapt(c, rest="T").character
    np.testing.assert_allclose(heads(restored)["Hand.L"], heads(original)["Hand.L"], atol=1e-6)
    path = tmp_path / "base.glb"
    c.save(path)
    again, _ = kata.load(path)
    assert not kata.diff(c, again).changed
    assert Base(again, base.mapping).parts("face") == ["head.face"]


def test_shared_buffers_compact_without_losing_seams_morphs_or_anchors() -> None:
    c = example()
    p = c.part("head.face")
    data = p.replace(
        indices=[[1, 3, 2]],
        landmarks={"corner": (0, (1.0, 0.0, 0.0))},
        morphs={"まばたき": p.morphs["blink"]},
    )
    base = adapt(c.with_part("head.face", data).with_part("lash", data))
    part = base.character.part("lash")
    np.testing.assert_array_equal(part.indices, [[0, 2, 1]])
    assert p.uvs is not None
    np.testing.assert_array_equal(part.uvs, p.uvs[1:])
    assert part.landmarks == data.landmarks
    posed = kata.pose(base.character, {"name": "blink", "expressions": {"blink": 1}}, base.mapping)
    for k in ["head.face", "lash"]:
        np.testing.assert_allclose(posed.part(k).positions, p.positions[1:] + p.morphs["blink"].positions[1:])


def test_no_skeleton_is_not_a_humanoid_base() -> None:
    with pytest.raises(ValueError, match="skeleton"):
        adapt(kata.Character())


@pytest.fixture(scope="module")
def refs() -> Path:
    path = os.getenv("KATA_ANIME_REFS")
    if not path:
        pytest.skip("set KATA_ANIME_REFS for local bases")
    return Path(path)


def local_file(refs: Path, relative: str) -> Path:
    path = refs / relative
    if not path.is_file():
        pytest.skip(f"no local {relative}")
    return path


@pytest.mark.local_resource
@pytest.mark.parametrize("name", ["Vita", "Sendagaya_Shino", "Vivi", "Sakurada_Fumiriya"])
def test_vroid_base_has_editable_parts_anchors_and_expressions(refs: Path, name: str) -> None:
    path = local_file(refs, f"vroid/{name}.vrm")
    base, _ = load_vrm(path)
    c = base.character
    original, _ = kata.load(path)
    assert c.parts() == original.parts()
    assert c.skeleton is not None
    assert original.skeleton is not None
    assert c.skeleton.names == original.skeleton.names
    assert all(len(c.part(k).indices) == len(original.part(k).indices) for k in c.parts())
    assert all(base.parts(role) for role in ("face", "body", "hair", "mouth", "eye", "brow", "lash", "clothing"))
    regions = {region for k in base.parts("body") for region in c.part(k).regions}
    assert {"torso", "neck", "scalp", "hand.L", "Thumb.R", "foot.R"} <= regions
    assert all("mtoon" in c.materials[c.part(k).material or ""] for k in base.parts("face"))
    assert_face(base)
    assert {p["name"] for p in kata.default_poses()["poses"] if "expressions" in p} <= base.mapping[
        "expressions"
    ].keys()
    assert kata.export(c, "vrm1", base.mapping, META)[0].startswith(b"glTF")


def assert_face(base: Base) -> None:
    c = base.character
    path = next(k for k in base.parts("face") if "nose.tip" in c.part(k).landmarks)
    face = c.part(path)
    assert {"eyelid.L", "eyelid.R", "lips"} <= face.regions.keys()
    assert {"hairline.00", "eye.L.inner", "eye.R.outer", "mouth.R", "mouth.L"} <= face.landmarks.keys()
    for feature in ("eye.L", "eye.R", "mouth"):
        upper, lower = (
            [anchor for key, anchor in face.landmarks.items() if key.startswith(f"{feature}.{side}.")]
            for side in ("upper", "lower")
        )
        assert upper[0] == lower[0]
        assert upper[-1] == lower[-1]
        assert len(upper) > 2
        assert len(lower) > 2
    for preset, region in (("blink", "eyelid.L"), ("aa", "lips")):
        posed = kata.pose(c, {"name": preset, "expressions": {preset: 1}}, base.mapping)
        ids = face.indices[face.regions[region]]
        assert not np.array_equal(posed.part(path).positions[ids], face.positions[ids])


@pytest.mark.local_resource
@pytest.mark.parametrize("name", ["VRM1_Constraint_Twist_Sample", "Seed-san"])
def test_vrm1_preserves_authored_multitarget_bindings(refs: Path, name: str) -> None:
    base, _ = load_vrm(local_file(refs, f"vrmc/{name}.vrm"))
    if name == "Seed-san":
        assert {b["morph"] for b in base.mapping["expressions"]["blink"]} == {"blink_L", "blink_R"}
        assert all(not base.character.part(k).landmarks for k in base.parts("face"))
    else:
        assert_face(base)
    assert kata.export(base.character, "vrm1", base.mapping, META)[0].startswith(b"glTF")


@pytest.mark.local_resource
@pytest.mark.parametrize("folder", ["endfield/kay-abcxyz", "endfield/perlica-abcxyz", "genshin-sketchfab/valeriy"])
def test_game_gltf_keeps_its_own_rig_without_fabricating_expressions(refs: Path, folder: str) -> None:
    original, _ = kata.load(local_file(refs, f"{folder}/scene.gltf"))
    base = adapt(original)
    assert base.parts("face")
    assert base.parts("hair")
    assert base.parts("eye")
    assert not base.mapping["expressions"]
    assert len(set(base.mapping["bones"].values())) == len(base.mapping["bones"])
    assert kata.export(base.character, "vrm1", base.mapping, META)[0].startswith(b"glTF")


def test_exported_single_primitive_does_not_bind_other_paths_under_it(tmp_path: Path) -> None:
    c = example()
    c = c.with_part("head.face.detail", c.part("head.face"))
    blink = [
        {"part": path, "morph": "blink", "weight": weight} for path, weight in zip(c.parts(), [1, 0.5], strict=True)
    ]
    path = tmp_path / "rig.vrm"
    path.write_bytes(kata.export(c, "vrm1", {"bones": BONES, "expressions": {"blink": blink}}, META)[0])
    base, _ = load_vrm(path)
    assert base.mapping["expressions"]["blink"] == blink


def test_open_mouth_orders_the_lips_even_when_neutral_edges_cross() -> None:
    points: list[list[float]] = []
    triangles = []
    for x, y, w, h in [(0, 0, 1, 1), (0.45, 0, 0.2, 0.1), (-0.45, 0, 0.2, 0.1), (0, -0.5, 0.2, -0.001)]:
        start = len(points)
        points.extend([[x - w, y, 0], [x, y + h, 0], [x + w, y, 0], [x, y - h, 0]])
        triangles.extend([[start, start + 1, start + 2], [start, start + 2, start + 3]])
    delta = np.zeros_like(points, dtype=np.float32)
    delta[-3, 1], delta[-1, 1] = 0.1, -0.1
    face = kata.Part(points, triangles, morphs={"あ": kata.Morph(delta)})
    c = kata.append_chains(example(), "Head", [[("左目", [0.45, 0, 0])], [("右目", [-0.45, 0, 0])]])
    base = adapt(c.with_part("顔", face))
    marks = base.character.part("顔").landmarks
    index, weights = marks["mouth.upper.01"]
    assert face.indices[index, np.argmax(weights)] == len(points) - 3
