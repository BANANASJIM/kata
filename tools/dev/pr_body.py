"""Check a pull request body against .github/pull_request_template.md: python tools/dev/pr_body.py <body file>."""

import re
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "pull_request_template.md"
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
HEADING = re.compile(r"^#+ +(.+?) *$", re.MULTILINE)
PICTURE = re.compile(
    r"!\[[^\]]*\]\(<?([^)>\s]+)|<(?:img|video)\b[^>]*\bsrc=[\"']([^\"']+)|(https://github\.com/user-attachments/\S+)"
)
MERMAID = re.compile(r"^```mermaid\n.*\S.*?^```", re.MULTILINE | re.DOTALL)
REASON = re.compile(r"^[-*_` ]*none\b[-*_`:.,\s]*\w", re.MULTILINE | re.IGNORECASE)
NOT_CHECKED = re.compile(r"\*\*Not checked:?\*\*:?\s*\S")


def sections(text: str, names: list[str]) -> dict[str, str]:
    """Split the text at the headings in `names`. Other headings stay in the section they are in."""
    found = [m for m in HEADING.finditer(text) if m[1] in names]
    ends = [m.start() for m in found[1:]] + [len(text)]
    return {m[1]: text[m.end() : end].strip() for m, end in zip(found, ends, strict=False)}


def problems(body: str, folder: Path) -> list[str]:
    """What is missing. Pictures are links, or files in `folder` that are still to be uploaded."""
    names = HEADING.findall(COMMENT.sub("", TEMPLATE.read_text()))
    parts = sections(COMMENT.sub("", body), names)
    found = [f'"{name}" is missing or empty' for name in names if not parts.get(name)]
    pictures = [next(filter(None, groups)) for groups in PICTURE.findall(parts.get("Pictures", ""))]
    found += [
        f"The picture {p} is not uploaded: give it to gh with --attach"
        for p in pictures
        if not p.startswith("https://") and not (folder / p).is_file()
    ]
    if parts.get("Pictures") and not pictures and not REASON.search(parts["Pictures"]):
        found.append('"Pictures" needs a picture, or a line "None:" with the reason')
    if parts.get("Diagram") and not MERMAID.search(parts["Diagram"]) and not REASON.search(parts["Diagram"]):
        found.append('"Diagram" needs a mermaid block, or a line "None:" with the reason')
    if parts.get("Checks") and not NOT_CHECKED.search(parts["Checks"]):
        found.append('"Checks" needs something after "**Not checked:**"')
    return found


if __name__ == "__main__":
    path = Path(sys.argv[1])
    sys.exit("\n".join(problems(path.read_text(), path.parent)) or None)
