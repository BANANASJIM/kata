from itertools import chain

import pytest
from examples.anatomy.atlas import inventory, profile, segments


def membership() -> dict[str, set[str]]:
    spec = profile()
    objects = {name: {spec["collections"]["skeleton"]} for name in chain.from_iterable(segments(spec).values())}
    objects.update({group: {group} for group in spec["collections"].values()})
    return objects


def test_skeletal_inventory() -> None:
    spec = profile()
    bones = segments(spec)
    assert "Xiphoid process" in bones["thorax"]
    for side in ("l", "r"):
        hand = bones[f"hand_{side}"]
        foot = bones[f"foot_{side}"]
        assert len(hand) == 27
        assert len(foot) == 27
        assert f"Triquetrum bone.{side}" in hand
        assert f"Sesamoid bones of foot.{side}" in foot
        assert all(name.endswith(f".{side}") for name in hand + foot)
    assert len(set(chain.from_iterable(bones.values()))) == 194
    objects = membership()
    objects["Skeletal system.g"] = {spec["collections"]["skeleton"]}
    assert "Skeletal system.g" not in inventory(spec, objects)["skeleton"]


@pytest.mark.parametrize("missing", ["Triquetrum bone.r", "Xiphoid process", "Sesamoid bones of foot.l"])
def test_missing_atlas_object(missing: str) -> None:
    objects = membership()
    del objects[missing]
    with pytest.raises(ValueError, match="Missing skeletal objects") as error:
        inventory(profile(), objects)
    assert missing in str(error.value)


def test_wrong_layer_or_duplicate_assignment() -> None:
    spec = profile()
    objects = membership()
    objects["Triquetrum bone.l"] = {spec["collections"]["muscles"]}
    with pytest.raises(ValueError, match="Triquetrum"):
        inventory(spec, objects)
    spec["segments"]["thorax"].append("Sacrum")
    with pytest.raises(ValueError, match="more than one segment"):
        inventory(spec, membership())
