"""Cloud bootstrap. Executes the bounded worker and publishes one output archive."""

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .worker import run


def snapshot(root: Path):
    """Archive committed versions only; incomplete checkpoint writes remain unreferenced."""
    from .util import read_json

    checkpoints = root / "checkpoints"
    pointer = read_json(checkpoints / "latest.json")
    if not pointer:
        return False
    version = checkpoints / pointer["version"]
    if version.resolve().parent != checkpoints.resolve():
        raise ValueError("Invalid checkpoint pointer")
    manifest = read_json(version / "manifest.json")
    temporary = root / "snapshot.tmp.zip"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("checkpoints/latest.json", json.dumps(pointer))
        for path in [version / "manifest.json", *(version / name for name in manifest["files"])]:
            if not path.resolve().is_relative_to(checkpoints.resolve()) or path.is_symlink():
                raise ValueError("Invalid checkpoint file")
            z.write(path, path.relative_to(root))
    temporary.replace(root / "snapshot.zip")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--no-wait", action="store_true")
    opts = parser.parse_args()
    root = opts.root.resolve()
    requirements = root / "code" / "requirements.txt"
    if requirements.exists():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True, timeout=300
        )
    from .util import read_json

    if read_json(root / "spec.json")["entry"].endswith(".ipynb"):
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "nbclient", "nbformat", "ipykernel"],
            check=True,
            timeout=180,
        )
    try:
        run(root / "spec.json")
    finally:
        with zipfile.ZipFile(root / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("result.json", "progress.jsonl", "train.log", "checkpoints", "outputs"):
                path = root / name
                files = path.rglob("*") if path.is_dir() else [path]
                for file in files:
                    if file.is_file() and not file.is_symlink():
                        archive.write(file, file.relative_to(root))
        (root / "ready").touch()
    if not opts.no_wait:
        # A short bounded collection window; included in Modal's reservation.
        time.sleep(120)


if __name__ == "__main__":
    main()
