import argparse
import sys
from pathlib import Path

from kata_base.build import build
from kata_base.fetch import fetch
from kata_base.manifest import hints, load, resolve


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kata_base", description="Fetch and build a Kata base model from its manifest"
    )
    parser.add_argument("command", choices=["fetch", "build"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a manifest param")
    args = parser.parse_args()
    manifest = load(args.manifest)
    if args.command == "fetch":
        sys.stdout.write(f"{fetch(manifest)}\n")
        return
    params = resolve(manifest, {name: float(value) for name, value in (item.split("=", 1) for item in args.set)})
    for hint in hints(manifest, params):
        sys.stderr.write(f"hint: {hint}\n")
    build(manifest, params).save(args.out)


main()
