from typing import Any

LAYERS = {
    "kata-model": 0,
    "kata-lib": 1,
    "kata-kernel": 1,
    "kata-view": 1,
    "kata-hair": 2,
    "kata-garment": 2,
    "kata-face": 2,
    "kata-anatomy": 2,
    "kata-param": 2,
    "kata-check": 2,
    "kata-conform": 2,
    "kata-export": 2,
    "kata-rig": 2,
    "kata-annotate": 2,
    "kata-ops": 3,
    "kata-py": 4,
    "kata-cli": 4,
}


def test_crates_depend_only_on_lower_layers(cargo_metadata: dict[str, Any]) -> None:
    packages = cargo_metadata["packages"]
    assert sorted(package["name"] for package in packages) == sorted(LAYERS)
    for package in packages:
        for dependency in package["dependencies"]:
            if dependency["name"] in LAYERS:
                assert LAYERS[dependency["name"]] < LAYERS[package["name"]], (package["name"], dependency["name"])
