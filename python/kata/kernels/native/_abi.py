"""Check the packaged binding declarations before any wrapper reads a kernel."""

import hashlib
from pathlib import Path

from kata import _kata


def verify() -> None:
    stub = Path(__file__).parents[2] / "_kata.pyi"
    expected = hashlib.sha256(stub.read_text(encoding="utf-8").encode()).hexdigest()
    actual = getattr(_kata, "ABI_FINGERPRINT", None)
    if actual != expected:
        message = (
            f"Kata native ABI mismatch (expected {expected}, found {actual}). "
            "Run 'pixi run develop' to rebuild the extension for this checkout."
        )
        raise ImportError(message)


verify()
