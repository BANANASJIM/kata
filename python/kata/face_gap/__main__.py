"""Compare neutral face shells, with an optional prior candidate for paired regression maps."""

import argparse
import json
import sys
from pathlib import Path

import kata
from kata.face_gap import Face, compare, sample


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m kata.face_gap", description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--before", type=Path, help="Previous version, using the candidate's selection and hints")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--title", help="Sheet title, defaults to candidate and reference file stems")
    for prefix in ("", "reference-"):
        parser.add_argument(
            f"--{prefix}part", action="append", help="Skin part. Repeat for split skin. Default from anatomy."
        )
        parser.add_argument(
            f"--{prefix}largest", action="store_true", help="Keep the largest indexed island of each selected part"
        )
        parser.add_argument(
            f"--{prefix}hints", type=json.loads, help="Anatomy hints as a JSON object, e.g. '{\"turn\":true}'"
        )

    args = parser.parse_args()

    def read(file: Path, prefix: str = "") -> Face:
        try:
            return sample(
                kata.load(file)[0],
                parts=getattr(args, prefix + "part"),
                largest=getattr(args, prefix + "largest"),
                hints=getattr(args, prefix + "hints"),
            )
        except ValueError as exc:
            parser.error(f"{file}: {exc}")

    gap = compare(
        read(args.candidate), read(args.reference, "reference_"), before=read(args.before) if args.before else None
    )
    gap.write(args.out, title=args.title or f"{args.candidate.stem}  /  {args.reference.stem}")
    sys.stdout.write(
        json.dumps({"overview": str(args.out / "overview.svg"), "face": gap.report["regions"]["face"]}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
