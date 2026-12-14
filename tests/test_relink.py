import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import kata
from tests.helpers import PNG


def scene(tmp_path: Path) -> Path:
    file = tmp_path / "input.gltf"
    (tmp_path / "a b.png").write_bytes(PNG)
    file.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "images": [{"name": "fabric", "uri": "a%20b.png"}, {"name": "fabric", "uri": "missing.png"}],
                "textures": [{"source": 0, "sampler": 0}, {"source": 1}],
                "samplers": [{"wrapS": 33071, "minFilter": 9729}],
                "extensionsUsed": ["KHR_texture_transform"],
                "materials": [
                    {
                        "name": "m",
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {
                                "index": 0,
                                "texCoord": 1,
                                "extensions": {"KHR_texture_transform": {"offset": [0.25, 0.5]}},
                            }
                        },
                        "normalTexture": {"index": 1, "scale": 0.5},
                    },
                    {"name": "m", "occlusionTexture": {"index": 0, "strength": 0.75}},
                ],
            }
        )
    )
    return file


def test_deferred_bindings_are_executable_and_only_missing_uris_retry(tmp_path: Path) -> None:
    ch, report = kata.load(scene(tmp_path))
    assert not ch.images
    assert report.next is not None
    assert report.texture_manifest == report.next["args"]["manifest"]
    assert report.texture_manifest["images"] == {"fabric": "a%20b.png", "fabric.1": "missing.png"}
    ch = ch.with_material("m", ch.materials["m"] | {"doubleSided": True})
    edit = getattr(kata, report.next["op"])(ch, **report.next["args"])
    assert edit.images["fabric"] == ("image/png", PNG)
    base = edit.materials["m"]["pbrMetallicRoughness"]["baseColorTexture"]
    assert base["texCoord"] == 1
    assert base["extensions"]["KHR_texture_transform"]["offset"] == [0.25, 0.5]
    occ = edit.materials["m.1"]["occlusionTexture"]
    assert occ["image"] == base["image"] == "fabric"
    assert occ["sampler"] == base["sampler"]
    assert "wrapS" in base["sampler"]
    assert occ["strength"] == 0.75
    assert edit.receipt["missing"][0]["uri"] == "missing.png"
    retry = edit.receipt["next"]
    assert retry["args"]["manifest"]["images"] == {"fabric.1": "missing.png"}
    (tmp_path / "a b.png").unlink()
    (tmp_path / "fixed.png").write_bytes(PNG)
    retry["args"]["manifest"]["images"]["fabric.1"] = "fixed.png"
    ready = getattr(kata, retry["op"])(edit, **retry["args"])
    assert not ready.receipt["missing"]
    assert ready.materials["m"]["doubleSided"]
    assert ready.materials["m"]["normalTexture"] == {"image": "fabric.1", "scale": 0.5}
    ready.save(tmp_path / "linked.glb")
    loaded, reread = kata.load(tmp_path / "linked.glb")
    assert reread.next is None
    assert loaded.images == ready.images
    assert loaded.materials == ready.materials


def test_relink_limits_file_reads_to_the_selected_root(tmp_path: Path) -> None:
    root = tmp_path / "textures"
    root.mkdir()
    image = tmp_path / "outside.png"
    image.write_bytes(PNG)
    (root / "link.png").symlink_to(image)
    uris = [str(image), "https://example.com/a.png", "%2e%2e/outside.png", "link.png"]
    manifest = {"images": {str(i): uri for i, uri in enumerate(uris)}, "bindings": {}}
    edit = kata.relink_textures(kata.Character(), manifest, root)
    assert not edit.images
    assert [row["uri"] for row in edit.receipt["missing"]] == uris
    with pytest.raises(kata.KataError, match="unknown texture slot"):
        kata.relink_textures(
            kata.Character().with_material("m", {}), manifest | {"bindings": {"m": {"bad": {"image": "0"}}}}, root
        )


def test_convert_report_relinks_after_relocation(cli_json: Callable[..., Any], tmp_path: Path) -> None:
    source = scene(tmp_path)
    converted = tmp_path / "converted.glb"
    report = cli_json("model", "convert", source, converted)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(report["texture_manifest"]))
    target = tmp_path / "result.glb"
    receipt = cli_json("model", "relink", converted, target, f"--manifest={manifest}", f"--root={tmp_path}")
    assert receipt["linked"] == ["fabric"]
    assert kata.load(target)[0].images["fabric"] == ("image/png", PNG)
