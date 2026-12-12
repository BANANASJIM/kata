import hashlib
import urllib.request
from pathlib import Path

from kata_base.manifest import Data

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "kata_base"


def folder(manifest: Data) -> Path:
    return CACHE / manifest.s("asset")


def fetch(manifest: Data) -> Path:
    source = manifest["source"]
    root = folder(manifest)
    for name in source["files"]:
        target = root / name
        expected = source["files"][name].s("sha256")
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        url = source.s("base_url") + name
        if not url.startswith("https://"):
            msg = f"{url}: only https sources are fetched"
            raise ValueError(msg)
        with urllib.request.urlopen(url, timeout=source.f("timeout")) as response:  # noqa: S310 - scheme checked above
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            msg = f"{url}: sha256 {digest}, manifest pins {expected}"
            raise ValueError(msg)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root
