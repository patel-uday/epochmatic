"""Download the pinned public alpha, install privately, and open account setup.

Only Python's standard library is needed. No shell startup files or system Python
packages are changed. Download this file to inspect it before running if preferred.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import urllib.request
import venv

VERSION = "0.1.0a5"
WHEEL = f"epochmatic-{VERSION}-py3-none-any.whl"
RELEASE = f"https://github.com/patel-uday/epochmatic/releases/download/v{VERSION}"


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read(20 * 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local/share/epochmatic-install")
    parser.add_argument("--no-setup", action="store_true")
    parser.add_argument("--minimal", action="store_true")
    parser.add_argument("--wheel", type=Path, help="Offline release testing: use a local wheel with --sha256")
    parser.add_argument("--sha256", help="Expected SHA-256 for a local test wheel")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11+ is required; use 3.12+ for the optional Colab CLI")
    if args.wheel and not args.sha256:
        parser.error("--wheel requires --sha256")
    data = args.wheel.read_bytes() if args.wheel else fetch(f"{RELEASE}/{WHEEL}")
    if args.wheel:
        expected = args.sha256
    else:
        sums = fetch(f"{RELEASE}/SHA256SUMS").decode()
        expected = next((line.split()[0] for line in sums.splitlines() if line.split()[-1:] == [WHEEL]), "")
    if not expected or hashlib.sha256(data).hexdigest() != expected.lower():
        raise SystemExit("Release checksum mismatch; nothing installed")
    prefix = args.prefix.expanduser().resolve()
    environment = prefix / "venv"
    venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(environment)
    scripts = environment / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    with tempfile.TemporaryDirectory(prefix="epochmatic-release-") as folder:
        wheel = Path(folder) / WHEEL
        wheel.write_bytes(data)
        requirement = f"epochmatic{'' if args.minimal else '[all]'} @ {wheel.as_uri()}"
        subprocess.run([str(python), "-m", "pip", "install", requirement], check=True)
    executable = scripts / ("epochmatic.exe" if os.name == "nt" else "epochmatic")
    launch_dir = prefix / "bin"
    launch_dir.mkdir(exist_ok=True)
    launcher = launch_dir / ("epochmatic.cmd" if os.name == "nt" else "epochmatic")
    if os.name == "nt":
        launcher.write_text(f'@echo off\r\n"{executable}" %*\r\n', encoding="utf-8")
    else:
        launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(str(executable))} "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    print(f"Installed Epochmatic {VERSION}. Add to PATH: {launch_dir}", flush=True)
    print(f"Executable: {executable}", flush=True)
    if not args.no_setup:
        result = subprocess.run([str(executable), "init", "--install-providers"])
        if result.returncode:
            print(f"Installation succeeded; resume setup with: {executable} init", flush=True)
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
