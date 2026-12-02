"""One-command source installer. No sudo and no edits to shell startup files."""

import argparse
import os
import shlex
import subprocess
import sys
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefix", type=Path, default=Path.home() / ".local" / "share" / "epochmatic-install"
    )
    parser.add_argument("--no-setup", action="store_true")
    parser.add_argument("--minimal", action="store_true", help="Install only the core CLI")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11+ is required")
    root = Path(__file__).resolve().parent
    environment = args.prefix.resolve() / "venv"
    # Preserve the base-interpreter location for relocatable/uv-managed Python on POSIX.
    venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    requirement = str(root) + ("" if args.minimal else "[all]")
    subprocess.run([str(python), "-m", "pip", "install", requirement], check=True)
    executable = environment / ("Scripts/epochmatic.exe" if os.name == "nt" else "bin/epochmatic")
    launch_dir = args.prefix.resolve() / "bin"
    launch_dir.mkdir(parents=True, exist_ok=True)
    launcher = launch_dir / ("epochmatic.cmd" if os.name == "nt" else "epochmatic")
    if os.name == "nt":
        launcher.write_text(f'@echo off\r\n"{executable}" %*\r\n', encoding="utf-8")
    else:
        launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(str(executable))} "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    print(f"Installed. Add this directory to PATH: {launch_dir}", flush=True)
    print(f"Executable: {executable}", flush=True)
    if not args.no_setup:
        result = subprocess.run([str(executable), "init", "--install-providers"])
        if result.returncode:
            print(
                f"Epochmatic is installed; setup was interrupted. Resume with: {executable} init", flush=True
            )
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
