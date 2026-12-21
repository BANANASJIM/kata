import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

LAYERS = {
    "kata-model": 0,
    "kata-gpu": 0,
    "kata-physics": 0,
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

# B3 adapter allowlist: each solver, GPU, or heavy external library is confined to its designated adapter crate(s).
ADAPTER_ALLOWLIST: dict[str, set[str]] = {
    "kata-stark": {"kata-anatomy"},
    "kata-dembones": {"kata-py"},
    "kata-geodesic": {"kata-connections", "kata-py"},
    "wgpu": {"kata-gpu", "kata-view"},
    "naga": {"kata-gpu"},
    "pollster": {"kata-gpu"},
    "rstar": set(),
    "ufbx": {"kata-lib"},
    "gltf": {"kata-lib"},
    "gltf-json": {"kata-lib"},
    "parry3d": {"kata-lib"},
    "parry3d-f64": {"kata-lib"},
    "meshopt": {"kata-lib"},
    "spade": {"kata-lib"},
    "robust": {"kata-lib"},
    "resvg": {"kata-lib"},
    "fastnoise-lite": {"kata-lib"},
    "nalgebra": {"kata-kernel"},
    "rustix": {"kata-stark"},
    "pyo3": {"kata-py"},
    "numpy": {"kata-py"},
}


def _workspace_packages() -> list[dict[str, Any]]:
    output = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],  # noqa: S607
        capture_output=True,
        check=True,
        cwd=REPO_ROOT,
        text=True,
    ).stdout
    packages: list[dict[str, Any]] = json.loads(output)["packages"]
    return packages


def test_crates_depend_only_on_lower_layers() -> None:
    packages = _workspace_packages()
    assert sorted(package["name"] for package in packages) == sorted(LAYERS)
    for package in packages:
        for dependency in package["dependencies"]:
            if dependency["name"] in LAYERS:
                assert LAYERS[dependency["name"]] < LAYERS[package["name"]], (package["name"], dependency["name"])


def test_external_and_solver_crate_boundaries() -> None:
    packages = _workspace_packages()
    dependents: dict[str, set[str]] = {}
    for package in packages:
        pkg_name = package["name"]
        for dependency in package["dependencies"]:
            dependents.setdefault(dependency["name"], set()).add(pkg_name)

    for crate, allowed in ADAPTER_ALLOWLIST.items():
        actual = dependents.get(crate, set())
        assert actual <= allowed, f"{crate} must only be used by {sorted(allowed)}, found {sorted(actual)}"

    # L0 kata-physics must remain strictly solver-free with zero workspace crate dependencies.
    physics_pkg = next(pkg for pkg in packages if pkg["name"] == "kata-physics")
    physics_internal = {dep["name"] for dep in physics_pkg["dependencies"] if dep["name"] in LAYERS}
    assert not physics_internal, f"kata-physics must have zero internal dependencies, found {sorted(physics_internal)}"

    # Inside kata-anatomy, kata_stark must be confined strictly to objects/backend.rs.
    anatomy_src = REPO_ROOT / "crates" / "kata-anatomy" / "src"
    allowed_file = anatomy_src / "objects" / "backend.rs"
    assert allowed_file.is_file()
    leaks = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted(anatomy_src.rglob("*.rs"))
        if path != allowed_file and "kata_stark" in path.read_text(encoding="utf-8")
    ]
    assert not leaks, f"kata_stark referenced outside objects/backend.rs: {leaks}"


def test_solver_build_scripts_do_not_reference_stark() -> None:
    files = [
        REPO_ROOT / "crates" / "kata-dembones" / "build.rs",
        REPO_ROOT / "crates" / "kata-dembones" / "cpp" / "CMakeLists.txt",
        REPO_ROOT / "crates" / "kata-geodesic" / "build.rs",
        REPO_ROOT / "crates" / "kata-geodesic" / "cpp" / "CMakeLists.txt",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "third_party/stark" not in text, path
        assert "stark/" not in text, path
