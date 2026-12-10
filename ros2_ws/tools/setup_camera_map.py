#!/usr/bin/env python3
"""Fetch the pinned small depth model (~100 MB), never system Python packages."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from model_assets import FILES, MODEL, REVISION, digest, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets/depth-anything-small",
    )
    args = parser.parse_args()
    args.path.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = args.path / name
        if path.is_file() and digest(path) == expected:
            continue
        print(f"Downloading pinned {MODEL}: {name}", flush=True)
        temporary = path.with_suffix(path.suffix + ".part")
        with (
            urllib.request.urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=90
            ) as response,
            temporary.open("wb") as out,
        ):
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if digest(temporary) != expected:
            raise RuntimeError("Checksum mismatch: " + name)
        temporary.replace(path)
    validate(args.path)
    (args.path / "manifest.json").write_text(
        json.dumps({"model": MODEL, "revision": REVISION, "sha256": FILES}, indent=2) + "\n"
    )
    print("Camera map model verified: " + str(args.path.resolve()))


if __name__ == "__main__":
    main()
