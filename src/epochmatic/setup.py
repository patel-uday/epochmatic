from __future__ import annotations

import os
import math
import re
import shutil
import subprocess
import sys
import platform
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import typer

from . import config
from .ui import banner, console
from .prompts import providers_menu, select
from .util import atomic_json, command


def install_rclone():
    """Install an official release into this user-owned environment, verifying its published digest."""
    system = {"Linux": "linux", "Darwin": "osx", "Windows": "windows"}.get(platform.system())
    arch = {"x86_64": "amd64", "AMD64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine())
    if not system or not arch:
        raise ValueError("Install rclone manually for this operating system/architecture")
    with urllib.request.urlopen("https://downloads.rclone.org/version.txt", timeout=30) as response:
        version = response.read(200).decode().strip().split()[-1]
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        raise ValueError("Unrecognized rclone release version")
    filename = f"rclone-{version}-{system}-{arch}.zip"
    base = f"https://downloads.rclone.org/{version}/"
    with urllib.request.urlopen(base + "SHA256SUMS", timeout=30) as response:
        checksums = response.read(1024 * 1024).decode()
    match = next(
        (
            line.split()[0]
            for line in checksums.splitlines()
            if line.strip() and len(line.split()) >= 2 and line.split()[-1].lstrip("*") == filename
        ),
        None,
    )
    if match is None:
        raise ValueError("No published rclone checksum for this platform")
    binary = "rclone.exe" if system == "windows" else "rclone"
    destination = Path(sys.executable).parent / binary
    with tempfile.TemporaryDirectory(prefix="epochmatic-rclone-") as temporary:
        archive = Path(temporary) / filename
        urllib.request.urlretrieve(base + filename, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != match:
            raise ValueError("rclone checksum verification failed")
        with zipfile.ZipFile(archive) as z:
            member = next((name for name in z.namelist() if name.endswith("/" + binary)), None)
            if member is None:
                raise ValueError("Official rclone archive is missing its executable")
            destination.write_bytes(z.read(member))
        destination.chmod(0o755)
    return destination


def install_extra(extra):
    # Works from an unpublished source/wheel installation without a PyPI Epochmatic release.
    dependencies = {
        "cloud": ["kaggle>=2.2,<3", "six>=1.16,<2", "modal>=1.6,<2"],
        "colab": ["google-colab-cli>=0.8,<1"],
    }
    if extra not in dependencies:
        raise ValueError("Unknown optional integration")
    # uv-managed tool environments may omit pip; use uv's installer in that case.
    import importlib.util

    if importlib.util.find_spec("pip") is None and shutil.which("uv"):
        args = [shutil.which("uv"), "pip", "install", "--python", sys.executable, *dependencies[extra]]
    else:
        args = [sys.executable, "-m", "pip", "install", *dependencies[extra]]
    subprocess.run(args, check=True)


def configure_provider(name, pcfg, *, auth, install):
    """Configure one provider; failures are contained by the resumable wizard."""
    if name == "local":
        return "configured"
    if name == "colab" and (os.name == "nt" or sys.version_info < (3, 12)):
        pcfg["cli_enabled"] = False
        console.print("Colab requires Linux/macOS with Python 3.12+. Use a compatible VPS or WSL.")
        return "unsupported_on_host"
    if install and not shutil.which(name):
        install_extra("colab" if name == "colab" else "cloud")
    if not shutil.which(name):
        raise ValueError(f"{name} CLI is missing. Rerun epochmatic init --install-providers.")
    # A real CLI import smoke check catches incomplete upstream dependencies before login.
    subprocess.run([name, "--help"], capture_output=True, text=True, check=True)
    if not auth:
        return "pending_auth"
    if name == "kaggle":
        subprocess.run(["kaggle", "auth", "login"], check=True)
        pcfg["username"] = typer.prompt("Kaggle username (public account handle)", default=pcfg["username"])
    elif name == "modal":
        subprocess.run(["modal", "token", "new"], check=True)
        console.print(
            "In Modal Usage & Billing, set the OUT-OF-POCKET spend limit to $0. "
            "The software's estimates alone do not guarantee zero charges."
        )
        verified = select(
            "Provider spending protection",
            [
                ("later", "Set this up later ? leave Modal disabled"),
                ("verified", "I verified that the provider's $0 out-of-pocket limit is active"),
            ],
            default="later",
        )
        pcfg["free_spend_limit_verified"] = verified == "verified"
        if verified != "verified":
            return "needs_billing_limit"
        pcfg["credit_allowance"] = typer.prompt(
            "Monthly included compute credit (USD)", default=30.0, type=float
        )
        bound = typer.prompt(
            "Conservative T4 Sandbox hourly cost bound including CPU/RAM (USD)", default=1.5, type=float
        )
        if (
            not math.isfinite(bound)
            or not math.isfinite(pcfg["credit_allowance"])
            or bound <= 0
            or pcfg["credit_allowance"] <= 0
        ):
            raise ValueError("Amounts must be finite positive numbers")
        pcfg["hourly_upper_bound"] = {"T4": bound}
    elif name == "colab":
        console.print("Colab free capacity is dynamic. The official CLI adapter is experimental.")
        enabled = select(
            "Enable Colab integration?",
            [("later", "Set up later"), ("enable", "Enable official CLI for my eligible account")],
            default="later",
        )
        pcfg["cli_enabled"] = enabled == "enable"
        if enabled != "enable":
            return "pending_auth"
        subprocess.run(["colab", "sessions"], check=True)
    return "configured"


def wizard(providers=None, storage=None, auth=True, install=False):
    banner()
    cfg = config.load()
    console.print("Run this on the computer or VPS that will remain on. Credentials stay in provider stores.")
    selected = [v.strip().lower() for v in providers.split(",")] if providers else providers_menu()
    if not selected or any(p not in cfg["providers"] for p in selected):
        raise ValueError("Select one or more known providers")
    for name in cfg["providers"]:
        cfg["providers"][name]["enabled"] = False
    config.save(cfg)
    for name in selected:
        pcfg = cfg["providers"][name]
        while True:
            console.rule(f"Set up {name}")
            try:
                state = configure_provider(name, pcfg, auth=auth, install=install)
                pcfg["setup_status"] = state
                pcfg["enabled"] = state == "configured"
                config.save(cfg)
                break
            except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
                pcfg["enabled"] = False
                pcfg["setup_status"] = "setup_failed"
                config.save(cfg)
                # Never echo captured provider auth/debug output into our logs.
                console.print(
                    f"{name} setup did not finish ({type(exc).__name__}). "
                    "Your installation and completed setup steps are saved.",
                    markup=False,
                )
                action = select(
                    "What would you like to do?",
                    [
                        ("retry", "Retry this provider"),
                        ("skip", "Skip it and continue setup"),
                        ("stop", "Stop setup; resume later with epochmatic init"),
                    ],
                    default="skip",
                )
                if action == "stop":
                    console.print("Setup saved. Resume with epochmatic init.")
                    return
                if action == "skip":
                    pcfg["setup_status"] = "deferred_after_error"
                    config.save(cfg)
                    break
    console.rule("Checkpoint storage")
    console.print("Storage and compute are independent. Google Drive also works with local CPU training.")
    choice = storage or select(
        "Where should checkpoints/results be backed up?",
        [
            ("local", "This computer / VPS ? no extra account needed"),
            ("drive", "Google Drive ? keep a local copy and back up online"),
        ],
        default=cfg["storage"]["kind"],
    )
    if choice not in {"local", "drive"}:
        raise ValueError("Choose local or drive")
    if choice == "drive":
        if (
            not shutil.which("rclone")
            and install
            and typer.confirm("Install official rclone here?", default=True)
        ):
            install_rclone()
        if not shutil.which("rclone"):
            raise ValueError(
                "Drive needs rclone. Provider setup is saved; install it or rerun init --install-providers."
            )
        console.print(
            "Configure a dedicated Google Drive rclone remote. On a headless VPS use its remote authorization flow."
        )
        if auth and typer.confirm("Open rclone configuration?", default=True):
            try:
                subprocess.run(["rclone", "config"], check=True)
            except subprocess.CalledProcessError:
                raise ValueError(
                    "Drive login did not finish. Provider setup is saved; rerun epochmatic init."
                ) from None
        remote = typer.prompt("Dedicated destination, e.g. gdrive:Epochmatic")
        if not re.fullmatch(r"[A-Za-z0-9_-]+:[^\r\n]*", remote):
            raise ValueError("Expected remote:folder")
        cfg["storage"].update(kind="drive", rclone_remote=remote)
    else:
        cfg["storage"].update(kind="local", rclone_remote="")
    config.save(cfg)
    console.rule("Setup saved")
    for name in selected:
        console.print(f"  {name}: {cfg['providers'][name].get('setup_status', 'pending')}")
    console.print(f"  storage: {cfg['storage']['kind']}")
    console.print("No training started. Next: epochmatic doctor, then epochmatic inspect train.py.")


def mcp_files(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(
        destination / "mcp.json",
        {
            "mcpServers": {
                "epochmatic": {
                    "command": sys.executable,
                    "args": ["-m", "epochmatic", "mcp"],
                    "env": {"EPOCHMATIC_HOME": str(config.home())},
                }
            }
        },
    )
    console.print(f"Wrote {destination / 'mcp.json'}. Import the MCP configuration into your client.")


def connect_client(client: str):
    """Register via the client's public CLI, preserving unrelated settings."""
    if client not in {"claude", "codex"}:
        raise ValueError("Choose claude or codex; use mcp-config for other MCP clients")
    executable = shutil.which(client)
    if not executable:
        raise ValueError(f"Install {client}'s CLI on this host first, or use epochmatic mcp-config")
    state_env = f"EPOCHMATIC_HOME={config.home()}"
    invocation = [sys.executable, "-m", "epochmatic", "mcp"]
    if client == "claude":
        args = [
            executable,
            "mcp",
            "add",
            "--scope",
            "user",
            "--env",
            state_env,
            "--transport",
            "stdio",
            "epochmatic",
            "--",
            *invocation,
        ]
    else:
        args = [executable, "mcp", "add", "epochmatic", "--env", state_env, "--", *invocation]
    command(args)
    command([executable, "mcp", "get", "epochmatic"])
    console.print(
        f"Epochmatic MCP registered with {client}. Reload the client and accept its tool permissions. "
        "Use mcp-config to export configuration for other clients."
    )
