"""Make individual clay guides, then audit observed pixels in the same cameras."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import kata
from examples import sheets


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(base: Path, config: dict[str, Any], out: Path) -> None:
    profile = config.get("profile", "female")
    t = sheets.targets(profile, **config.get("targets", {}))
    stature = t["stature"]
    frame = sheets.Frame(
        **config.get("frame", {"size": (960, 1200), "center": (0, stature / 2, 0), "px_per_m": 920 / stature})
    )
    ch, _ = kata.load(base)
    marks = config.get("marks", {})
    guides = sheets.scaffold(t) | marks
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", {"config": config, "frame": asdict(frame), "targets": t, "guide_m": guides})
    checks = kata.conform(ch, profile)
    borders = []
    for view in sheets.VIEWS:
        r = frame.clay(ch, view)
        mask = r.channels["id"][..., 0] >= 0
        if not mask.any() or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            borders.append(view)
        (out / f"{view}.png").write_bytes(r.png("color"))
        prompt = sheets.brief(frame, [view], t, config["design"], marks=marks, head_only=config.get("head_only", False))
        (out / f"{view}.txt").write_text(prompt + "\n")
    write(out / "preflight.json", {"base": checks, "empty_or_touching_border": borders})
    write(out / "observed.json", {key: {} for key in sheets.VIEWS})


def audit(out: Path) -> None:
    plan = json.loads((out / "plan.json").read_text())
    pixels = json.loads((out / "observed.json").read_text())
    frame = sheets.Frame(**plan["frame"])
    config, t = plan["config"], plan["targets"]
    drawings = {v: sheets.Drawing(v, frame, pixels[v]) for v in sheets.VIEWS}
    measured = {v: sheets.measure(v, d.pixels, config.get("profile", "female")) for v, d in drawings.items()}
    tolerance = config.get("tolerance_heads", 0.06) * t["stature"] / t["heads_tall"]
    rows = config.get("rows", ["sole", "crown", "eyes", "mouth", "chin"])
    residuals = sheets.compare(drawings, plan["guide_m"], tolerance_m=tolerance, rows=rows)
    write(out / "audit.json", {"ratios": measured, "anchors": residuals, "tolerance_m": tolerance})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    prepare_args = tasks.add_parser("prepare")
    prepare_args.add_argument("base", type=Path)
    prepare_args.add_argument("config", type=Path)
    prepare_args.add_argument("out", type=Path)
    tasks.add_parser("audit").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.base, json.loads(args.config.read_text()), args.out)
    else:
        audit(args.out)


if __name__ == "__main__":
    main()
