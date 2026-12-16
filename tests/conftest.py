import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

IDENTITY = np.eye(4, dtype=np.float32)


def pytest_configure() -> None:
    # Test runs are not work to watch. A root without a record directory keeps recording off.
    os.environ["KATA_RECORD_ROOT"] = os.devnull


def sample() -> kata.Character:
    skeleton = kata.Skeleton(
        names=["hips", "spine", "head"],
        parents=[-1, 0, 1],
        translations=[[0.0, 1.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.4, 0.0]],
        rotations=[[0, 0, 0, 1]] * 3,
        scales=[[1, 1, 1]] * 3,
        inverse_binds=[IDENTITY] * 3,
    )
    quad = kata.Part(
        positions=[[0, 1.5, 0], [0.1, 1.5, 0], [0, 1.6, 0], [0.1, 1.6, 0]],
        indices=[[0, 1, 2], [2, 1, 3]],
        joints=[[2, 0, 0, 0]] * 4,
        weights=[[1, 0, 0, 0]] * 4,
        morphs={"blink": kata.Morph([[0, -0.01, 0]] * 4)},
    )
    character = kata.Character().with_skeleton(skeleton)
    for path in ["hair.bangs", "hair.tail", "body"]:
        character = character.with_part(path, quad)
    return character


@pytest.fixture
def sample_glb(tmp_path: Path) -> Path:
    path = tmp_path / "in.glb"
    sample().save(path)
    return path


@pytest.fixture(scope="session")
def cargo_metadata() -> dict[str, Any]:
    output = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    metadata: dict[str, Any] = json.loads(output)
    return metadata


@pytest.fixture(scope="session")
def binary(cargo_metadata: dict[str, Any]) -> Path:
    return Path(cargo_metadata["target_directory"]) / "debug" / "kata"


@pytest.fixture
def cli(binary: Path) -> Callable[..., subprocess.CompletedProcess[str]]:
    def call(*args: object, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run([binary, *map(str, args)], capture_output=True, text=True, check=False, cwd=cwd)  # noqa: S603

    return call


@pytest.fixture
def cli_json(cli: Callable[..., subprocess.CompletedProcess[str]]) -> Callable[..., Any]:
    def call(*args: object, cwd: Path | None = None) -> Any:  # noqa: ANN401
        done = cli(*args, cwd=cwd)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return call
