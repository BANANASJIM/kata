import json
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

LAYERS = {
    "kata-system": 0,
    "kata-model": 1,
    "kata-gpu": 1,
    "kata-image": 1,
    "kata-physics": 1,
    "kata-lib": 2,
    "kata-view": 2,
    "kata-stark": 2,
    "kata-uipc": 2,
    "kata-geodesic": 2,
    "kata-dembones": 2,
    "kata-kernel": 3,
    "kata-connections": 4,
    "kata-simulate": 4,
    "kata-hair": 5,
    "kata-garment": 5,
    "kata-face": 5,
    "kata-anatomy": 5,
    "kata-export": 5,
    "kata-rig": 5,
    "kata-annotate": 5,
    "kata-record": 5,
    "kata-py": 6,
}

SOLVER_CRATES = frozenset({"kata-stark", "kata-uipc", "kata-dembones", "kata-geodesic"})

# B3 adapter allowlist: each solver, GPU, or heavy external library is confined to its designated adapter crate(s).
ADAPTER_ALLOWLIST: dict[str, set[str]] = {
    "kata-stark": {"kata-simulate"},
    "kata-uipc": {"kata-simulate"},
    "kata-dembones": {"kata-rig"},
    "kata-geodesic": {"kata-connections"},
    "wgpu": {"kata-gpu", "kata-view"},
    "naga": {"kata-gpu"},
    "pollster": {"kata-gpu"},
    "image": {"kata-image"},
    "faer": {"kata-lib"},
    "png": set(),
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
    "etcetera": {"kata-system"},
    "process-wrap": {"kata-system"},
    "which": {"kata-system"},
    "pyo3": {"kata-py"},
    "numpy": {"kata-py"},
}


INFRA_CRATES = {
    "blake2",
    "bytemuck",
    "cmake",
    "data-url",
    "fs4",
    "glam",
    "half",
    "link-cplusplus",
    "rayon",
    "regex",
    "serde",
    "serde_json",
    "serde_path_to_error",
    "sha2",
    "tempfile",
    "thiserror",
    "unicode-normalization",
    "urlencoding",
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


def test_adapter_ownership_complete() -> None:
    dependencies = {dep["name"] for package in _workspace_packages() for dep in package["dependencies"]}
    assert not INFRA_CRATES.intersection(ADAPTER_ALLOWLIST)
    unclassified = dependencies - LAYERS.keys() - INFRA_CRATES - ADAPTER_ALLOWLIST.keys()
    assert not unclassified, f"Classify each new dependency as an adapter or infrastructure: {sorted(unclassified)}"


def test_view_uses_wgpu_only_in_gpu_backend() -> None:
    # kata-gpu owns the shared device and compute. Only the raster backend builds render pipelines directly.
    view = REPO_ROOT / "crates" / "kata-view"
    backend = view / "src" / "gpu"
    package = next(pkg for pkg in _workspace_packages() if pkg["name"] == "kata-view")
    names = {"wgpu"} | {
        dep["rename"].replace("-", "_") for dep in package["dependencies"] if dep["name"] == "wgpu" and dep["rename"]
    }
    for file in view.rglob("*.rs"):
        if backend not in file.parents:
            assert not names.intersection(re.findall(r"\w+", file.read_text())), file.relative_to(view)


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

    # L4 kata-py must not depend directly on any solver crate; route through L2/L3 owners.
    py_pkg = next(pkg for pkg in packages if pkg["name"] == "kata-py")
    py_solvers = {dep["name"] for dep in py_pkg["dependencies"] if dep["name"] in SOLVER_CRATES}
    assert not py_solvers, f"kata-py must have zero direct solver dependencies, found {sorted(py_solvers)}"

    # L0 kata-physics must remain strictly solver-free with zero workspace crate dependencies.
    physics_pkg = next(pkg for pkg in packages if pkg["name"] == "kata-physics")
    physics_internal = {dep["name"] for dep in physics_pkg["dependencies"] if dep["name"] in LAYERS}
    assert not physics_internal, f"kata-physics must have zero internal dependencies, found {sorted(physics_internal)}"

    # kata_stark and kata_uipc must be confined strictly to crates/kata-simulate/src/backend.rs.
    simulate_src = REPO_ROOT / "crates" / "kata-simulate" / "src"
    allowed_file = simulate_src / "backend.rs"
    assert allowed_file.is_file()
    for crate_ident in ("kata_stark", "kata_uipc"):
        simulate_leaks = [
            str(path.relative_to(REPO_ROOT))
            for path in sorted(simulate_src.rglob("*.rs"))
            if path != allowed_file and crate_ident in path.read_text(encoding="utf-8")
        ]
        assert not simulate_leaks, f"{crate_ident} referenced outside kata-simulate/src/backend.rs: {simulate_leaks}"
        anatomy_src = REPO_ROOT / "crates" / "kata-anatomy" / "src"
        anatomy_leaks = [
            str(path.relative_to(REPO_ROOT))
            for path in sorted(anatomy_src.rglob("*.rs"))
            if crate_ident in path.read_text(encoding="utf-8")
        ]
        assert not anatomy_leaks, f"{crate_ident} must not be referenced inside kata-anatomy: {anatomy_leaks}"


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
