"""Turn an ephemeral tool invocation into a persistent, versioned installation."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import venv

from filelock import FileLock

from . import __version__
from .util import atomic_json, read_json


def install(prefix=None, *, providers=None, storage=None, auth=True, no_setup=False, _package=None):
    prefix = (
        Path(
            prefix
            or os.environ.get("EPOCHMATIC_INSTALL_ROOT", Path.home() / ".local/share/epochmatic-install")
        )
        .expanduser()
        .resolve()
    )
    environment = prefix / "versions" / __version__ / "venv"
    scripts = environment / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    executable = scripts / ("epochmatic.exe" if os.name == "nt" else "epochmatic")
    prefix.mkdir(parents=True, exist_ok=True)
    # Versioned environments avoid modifying a running controller's interpreter.
    # The launcher switches only after a successful installation.
    with FileLock(prefix / ".install.lock", timeout=0):
        marker = environment.parent / "installed.json"
        current = Path(sys.prefix).resolve() == environment.resolve()
        ready = executable.is_file() and read_json(marker, {}).get("version") == __version__
        if not ready and not current:
            venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(environment)
            requirement = _package or f"epochmatic[all]=={__version__}"
            print(f"Installing Epochmatic {__version__} into a persistent environment...", flush=True)
            uv = shutil.which("uv")
            args = (
                [uv, "pip", "install", "--python", str(python)]
                if uv
                else [str(python), "-m", "pip", "install"]
            )
            subprocess.run([*args, "--index-url", "https://pypi.org/simple", requirement], check=True)
            atomic_json(marker, {"version": __version__})
        if not executable.is_file():
            raise RuntimeError("Installation did not produce the Epochmatic executable")
        launch_dir = prefix / "bin"
        launch_dir.mkdir(exist_ok=True)
        launcher = launch_dir / ("epochmatic.cmd" if os.name == "nt" else "epochmatic")
        if os.name == "nt":
            launcher.write_text(f'@echo off\r\n"{executable}" %*\r\n', encoding="utf-8")
        else:
            launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(str(executable))} "$@"\n', encoding="utf-8")
            launcher.chmod(0o755)
    print(f"Epochmatic is installed. Add to PATH if needed: {launch_dir}", flush=True)
    print(f"Executable: {executable}", flush=True)
    if not no_setup:
        args = [str(executable), "init", "--install-providers"]
        if providers:
            args.extend(["--providers", providers])
        if storage:
            args.extend(["--storage", storage])
        if not auth:
            args.append("--no-auth")
        result = subprocess.run(args)
        if result.returncode:
            print(f"Installation succeeded. Resume setup with: {executable} init", flush=True)
            raise SystemExit(result.returncode)
    return executable
