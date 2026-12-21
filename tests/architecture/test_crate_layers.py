import json
import subprocess

LAYERS = {
    "kata-model": 0,
    "kata-gpu": 0,
    "kata-lib": 1,
    "kata-kernel": 1,
    "kata-view": 1,
    "kata-stark": 1,
    "kata-geodesic": 1,
    "kata-dembones": 1,
    "kata-connections": 2,
    "kata-hair": 3,
    "kata-garment": 3,
    "kata-face": 3,
    "kata-anatomy": 3,
    "kata-export": 3,
    "kata-rig": 3,
    "kata-annotate": 3,
    "kata-record": 3,
    "kata-py": 4,
}


def test_crates_depend_only_on_lower_layers() -> None:
    output = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    packages = json.loads(output)["packages"]
    assert sorted(package["name"] for package in packages) == sorted(LAYERS)
    for package in packages:
        for dependency in package["dependencies"]:
            if dependency["name"] in LAYERS:
                assert LAYERS[dependency["name"]] < LAYERS[package["name"]], (package["name"], dependency["name"])


def test_gpu_and_spatial_dependencies_stay_in_adapters() -> None:
    output = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    packages = json.loads(output)["packages"]
    allowed = {
        "wgpu": {"kata-gpu", "kata-view"},
        "naga": {"kata-gpu"},
        "pollster": {"kata-gpu"},
        "rstar": set(),
    }
    for dep, owners in allowed.items():
        actual = {
            package["name"] for package in packages if any(entry["name"] == dep for entry in package["dependencies"])
        }
        assert actual == owners, (dep, sorted(actual), sorted(owners))
