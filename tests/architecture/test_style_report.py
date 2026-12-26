from pathlib import Path
from unittest.mock import patch

import pytest
from tools.dev.style import report


def _clippy_target() -> Path:
    with patch.object(report, "run", return_value="") as run:
        report.clippy_findings()
    return Path(run.call_args.args[1]["CARGO_TARGET_DIR"])


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_style_clippy_defaults_to_checkout_for_blank_target(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    if raw is None:
        monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    else:
        monkeypatch.setenv("CARGO_TARGET_DIR", raw)
    assert _clippy_target() == report.ROOT / "target" / "style"


@pytest.mark.parametrize("padding", ["", "  "])
def test_style_clippy_respects_target(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, padding: str) -> None:
    monkeypatch.setenv("CARGO_TARGET_DIR", f"{padding}{tmp_path}{padding}")
    assert _clippy_target() == tmp_path / "style"
