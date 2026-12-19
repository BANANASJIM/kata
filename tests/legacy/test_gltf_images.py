import errno
import json
from base64 import b64encode
from pathlib import Path
from urllib.parse import quote

import pytest

from kata import legacy as kata
from tests.legacy.helpers import PNG

TGA = bytes([0, 0, 2, *[0] * 9, 1, 0, 1, 0, 24, 0, 10, 20, 30])


def scene(folder: Path, uris: list[str]) -> Path:
    """One material per image, on its normal slot."""
    file = folder / "input.gltf"
    file.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "images": [{"name": f"i{i}", "uri": uri} for i, uri in enumerate(uris)],
                "textures": [{"source": i, "sampler": 0} for i in range(len(uris))],
                "samplers": [{"wrapS": 33071, "minFilter": 9729}],
                "extensionsUsed": ["KHR_texture_transform"],
                "materials": [
                    {
                        "name": f"m{i}",
                        "doubleSided": True,
                        "normalTexture": {
                            "index": i,
                            "scale": 0.5,
                            "texCoord": 1,
                            "extensions": {"KHR_texture_transform": {"offset": [0.25, 0.5]}},
                        },
                    }
                    for i in range(len(uris))
                ],
            }
        )
    )
    return file


def test_load_reads_images_beside_the_file_elsewhere_and_inline(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "a b.png").write_bytes(PNG)
    (tmp_path / "up.png").write_bytes(PNG)
    try:
        (model / "link.png").symlink_to(tmp_path / "up.png")
    except OSError as error:
        # Both paths exist, so these mean the filesystem refuses links (ntfs3 answers ENOENT).
        if error.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOENT}:
            raise
        pytest.skip("the temporary directory's filesystem has no symbolic links")
    inline = [f"data:image/png;base64,{b64encode(PNG).decode()}", f"data:image/png,{quote(PNG)}"]
    absolute = [str(tmp_path / "up.png"), (tmp_path / "up.png").as_uri()]
    uris = ["a%20b.png", "../up.png", "link.png", *absolute, *inline]
    character, report = kata.load(scene(model, uris))
    assert report.losses == []
    assert character.images == {f"i{i}": ("image/png", PNG) for i in range(len(uris))}
    for i in range(len(uris)):
        texture = character.materials[f"m{i}"]["normalTexture"]
        assert (texture["image"], texture["scale"], texture["texCoord"]) == (f"i{i}", 0.5, 1)
        assert texture["extensions"]["KHR_texture_transform"]["offset"] == [0.25, 0.5]
        assert "wrapS" in texture["sampler"]
    character.save(tmp_path / "out.glb")
    again = kata.load(tmp_path / "out.glb")[0]
    assert (again.images, again.materials) == (character.images, character.materials)


def test_load_names_what_it_cannot_read_and_keeps_the_rest(tmp_path: Path) -> None:
    (tmp_path / "ok.png").write_bytes(PNG)
    (tmp_path / "old.tga").write_bytes(TGA)
    (tmp_path / "notes.txt").write_text("not a picture")
    uris = ["ok.png", "old.tga", "missing.png", "notes.txt", "https://example.com/a.png", "data:image/png;base64,!"]
    file = scene(tmp_path, uris)
    character, report = kata.load(file)
    assert set(character.images) == {"i0", "i1"}
    assert character.images["i1"][0] == "image/png"
    assert report.defaults == ['image "i1" converted from TGA to PNG']
    for i, uri in enumerate(uris):
        material = character.materials[f"m{i}"]
        assert material["doubleSided"]
        assert ("normalTexture" in material) == (i < 2)
        about = [note for note in report.losses if f'"i{i}"' in note]
        assert len(about) == (0 if i < 2 else 2)
        if about:
            assert ("inline data" if uri.startswith("data:") else uri) in about[0]
            assert f'material "m{i}": dropped normalTexture' in about[1]
    (tmp_path / "missing.png").write_bytes(PNG)
    assert kata.load(file)[0].materials["m2"]["normalTexture"]["image"] == "i2"


def test_saving_embeds_the_images(tmp_path: Path) -> None:
    (tmp_path / "ok.png").write_bytes(PNG)
    out = tmp_path / "out.glb"
    character, report = kata.load(scene(tmp_path, ["ok.png", "missing.png"]))
    assert any("missing.png" in note for note in report.losses)
    character.save(out)
    assert kata.load(out)[0].images == {"i0": ("image/png", PNG)}
