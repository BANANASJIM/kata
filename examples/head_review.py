"""Generate a local angle picker for one or more kata.review_head summaries."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote


def write_player(out: Path, videos: Mapping[str, dict[str, Any]]) -> None:
    """Keep the HTML beside or above the videos. Resolve summary paths from the rendering directory."""
    clips = []
    for title, summary in videos.items():
        video = Path(summary["out"]).resolve().relative_to(out.parent.resolve())
        frames = []
        for frame in summary["frames"]:
            values = frame["values"]
            frames.append([frame["index"], values["yaw"], values["pitch"], values["visible_pixels"]])
        clips.append(
            {
                "title": title,
                "src": quote(video.as_posix()),
                "fps": summary["fps"],
                "labels": [cell["label"] for cell in summary["cells"]],
                "frames": frames,
            }
        )
    if not clips:
        msg = "Give at least one head review"
        raise ValueError(msg)
    data = json.dumps(clips, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    out.write_text(template.replace("/*CLIPS*/", data), encoding="utf-8")
