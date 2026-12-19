import pytest
from examples.anatomy.atlas import inventory, profile, segments


def test_atlas_requires_every_mapped_bone_once() -> None:
    spec = profile()
    bones = [bone for group in segments(spec).values() for bone in group]
    skeleton = spec["collections"]["skeleton"]
    objects = {bone: {skeleton} for bone in bones}
    objects.update({layer: {layer} for layer in spec["collections"].values() if layer != skeleton})
    assert inventory(spec, objects)["skeleton"] == sorted(bones)
    del objects["Xiphoid process"]
    with pytest.raises(ValueError, match="Missing skeletal objects: Xiphoid process"):
        inventory(spec, objects)
