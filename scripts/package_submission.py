#!/usr/bin/env python3
"""Build a clean submission.zip with agent.yaml at the archive root."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


IGNORED_PARTS = {".DS_Store", "__pycache__"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, default=Path("submissions/01_starter/agent")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("submissions/01_starter/submission.zip")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not (source / "agent.yaml").is_file():
        raise FileNotFoundError(f"Missing required file: {source / 'agent.yaml'}")

    files = [
        path
        for path in source.rglob("*")
        if path.is_file()
        and not any(part in IGNORED_PARTS for part in path.relative_to(source).parts)
        and path.suffix not in IGNORED_SUFFIXES
    ]
    if not files:
        raise RuntimeError("Submission directory contains no files")

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(source).as_posix())

    with zipfile.ZipFile(args.output) as archive:
        names = archive.namelist()
        if "agent.yaml" not in names:
            raise RuntimeError("Archive is invalid: agent.yaml is not at its root")
        if any(name.startswith("submission/") for name in names):
            raise RuntimeError("Archive is invalid: files are nested under submission/")
    print(f"Created {args.output} with {len(files)} files")


if __name__ == "__main__":
    main()
