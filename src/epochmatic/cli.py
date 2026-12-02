from __future__ import annotations

import json
import os
import subprocess
import shutil
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from . import __version__, config
from .db import Store
from .intake import inspect_source
from .planner import plan as make_plan
from .quota import snapshots
from .service import control, daemon, ensure_daemon, status as job_status, submit
from .ui import console, job_view, quota_table
from .util import read_json

app = typer.Typer(
    no_args_is_help=False,
    pretty_exceptions_enable=False,
    help="Epochmatic — persistent, resumable training on your own provider accounts.",
)


@app.callback(invoke_without_command=True)
def entry(ctx: typer.Context):
    """Start setup with no arguments, or choose a command below."""
    if ctx.invoked_subcommand is None:
        setup_command()


@app.command("setup")
def setup_command(
    prefix: Path | None = None,
    providers: str | None = None,
    storage: str | None = None,
    auth: bool = True,
    no_setup: bool = False,
):
    """Install a persistent copy with all integrations, then open guided setup."""
    from .quickstart import install

    install(prefix, providers=providers, storage=storage, auth=auth, no_setup=no_setup)


def emit(value):
    # Plain print prevents Rich wrapping JSON intended for automation.
    print(json.dumps(value, indent=2, allow_nan=False))


@app.command()
def version():
    print(__version__)


@app.command()
def init(
    providers: str | None = None,
    storage: str | None = None,
    auth: bool = True,
    install_providers: bool = False,
):
    """Guided provider login and independent local/Drive storage setup."""
    from .setup import wizard

    wizard(providers, storage, auth, install_providers)


@app.command("inspect")
def inspect_cmd(source: Path):
    """Inspect code without running it."""
    emit(inspect_source(source))


@app.command()
def plan(
    source: Path,
    provider: str = "auto",
    gpu: str = "auto",
    segment_seconds: int = 39600,
    chain: str | None = None,
    estimated_hours: float | None = None,
):
    """Show current feasible allocations; no training, pilot, or upload is started."""
    inspection = inspect_source(source)
    cfg = config.load()
    emit(
        {
            "inspection": inspection,
            "plan": make_plan(
                {
                    "provider": provider,
                    "gpu": gpu,
                    "segment_seconds": segment_seconds,
                    "chain": chain.split(",") if chain else [],
                    "estimated_seconds": estimated_hours * 3600 if estimated_hours is not None else None,
                },
                cfg,
                snapshots(cfg, Store()),
                Store().segments(),
            ),
        }
    )


@app.command()
def run(
    source: Path,
    provider: str = "auto",
    gpu: str = "auto",
    include: Annotated[list[Path] | None, typer.Option()] = None,
    arg: Annotated[list[str] | None, typer.Option()] = None,
    segment_seconds: int = 39600,
    non_resumable: bool = False,
    foreground: bool = False,
    start_controller: bool = True,
    chain: str | None = None,
    estimated_hours: float | None = None,
):
    """Snapshot selected files and queue a job. auto chooses eligible free allocations."""
    jid = submit(
        str(source),
        provider=provider,
        gpu=gpu,
        includes=include or [],
        args=arg or [],
        segment_seconds=segment_seconds,
        non_resumable=non_resumable,
        chain=[p.strip() for p in chain.split(",")] if chain else [],
        estimated_seconds=estimated_hours * 3600 if estimated_hours is not None else None,
    )
    emit({"job_id": jid, "state": "queued"})
    if foreground:
        daemon()
    elif start_controller:
        ensure_daemon()


@app.command()
def quota(json_output: Annotated[bool, typer.Option("--json")] = False):
    """Weekly Kaggle / dynamic Colab / monthly Modal usage, with readable bars."""
    items = snapshots(config.load(), Store())
    emit(items) if json_output else quota_table(items)


@app.command()
def status(
    job_id: Annotated[str | None, typer.Argument()] = None,
    watch: bool = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Show progress; watching a specific job exits when it completes, fails, or is cancelled."""
    if watch and json_output:
        raise ValueError("Use a single --json snapshot or human --watch")
    while True:
        if watch and console.is_terminal:
            console.clear()
        jobs = [job_status(job_id)] if job_id else [job_status(j["id"]) for j in Store().jobs()]
        if json_output:
            emit(jobs[0] if job_id else jobs)
        else:
            for job in jobs:
                job_view(job)
            if not jobs:
                console.print("No jobs. Start with epochmatic inspect train.py")
        if not watch or (job_id and jobs[0]["state"] in {"complete", "failed", "cancelled"}):
            return
        time.sleep(2)


@app.command()
def logs(job_id: str, lines: int = 40):
    """Show collected/latest segment logs. Training output can contain your own sensitive data."""
    segments = Store().segments(job_id)
    if not segments:
        emit(Store().events(job_id))
        return
    root = config.job_dir(job_id) / "segments" / segments[-1]["id"]
    candidates = [root / "collected" / "train.log", root / "train.log", root / "driver.log"]
    file = next((p for p in candidates if p.exists()), None)
    if file:
        print("\n".join(file.read_text(encoding="utf-8", errors="replace").splitlines()[-max(1, lines) :]))
    else:
        emit(Store().events(job_id))


@app.command()
def pause(job_id: str):
    control(job_id, "pause")
    ensure_daemon()


@app.command()
def resume(job_id: str):
    control(job_id, "resume")
    ensure_daemon()


@app.command()
def cancel(job_id: str):
    control(job_id, "cancel")
    ensure_daemon()


@app.command()
def controller(once: bool = False):
    """Run the single persistent controller (foreground; suitable for systemd)."""
    daemon(once)


@app.command()
def reconcile(job_id: str, ended: bool = False, handle_file: Path | None = None):
    """Attach a recovered provider handle, or confirm an ambiguous remote session has ended."""
    store = Store()
    segments = store.segments(job_id, active=True)
    if len(segments) != 1:
        raise ValueError("Expected one active segment")
    segment = segments[0]
    if handle_file:
        handle = read_json(handle_file)
        store.segment_update(segment["id"], "running", handle=handle)
        store.update(job_id, "running", reason="Operator supplied recovered handle")
    elif ended:
        store.segment_update(segment["id"], "operator_ended")
        store.update(
            job_id, "needs_attention", reason="Operator confirmed worker ended; review artifacts then resume"
        )
    else:
        raise ValueError("Supply --handle-file or --ended only after checking the actual provider session")


@app.command()
def fetch(job_id: str, destination: Path):
    """Copy collected results into a new directory; never overwrite an existing destination."""
    Store().job(job_id)
    source = config.job_dir(job_id) / "outputs"
    if not source.exists():
        raise ValueError("No outputs collected yet")
    shutil.copytree(source, destination)


@app.command()
def doctor():
    """Read-only local readiness checks. No GPU allocation is started."""
    cfg = config.load()
    emit(
        {
            "version": __version__,
            "state_directory": str(config.home()),
            "python": sys.version.split()[0],
            "provider_tools": {
                name: bool(shutil.which(name)) for name in ("kaggle", "modal", "colab", "rclone")
            },
            "enabled": [n for n, c in cfg["providers"].items() if c["enabled"]],
            "storage": cfg["storage"]["kind"],
            "controller": read_json(config.home() / "heartbeat.json"),
            "note": "Cloud adapters require account smoke tests; presence of a CLI is not proof of GPU eligibility.",
        }
    )


@app.command()
def mcp_config(destination: Annotated[Path, typer.Argument()] = Path("epochmatic-mcp")):
    """Export stdio MCP configuration; does not edit client settings."""
    from .setup import mcp_files

    mcp_files(destination.resolve())


@app.command()
def connect(client: str):
    """Register with a local Claude Code or Codex CLI in one command."""
    from .setup import connect_client

    connect_client(client.lower())


@app.command()
def mcp():
    """Serve MCP on stdio; intended for a local agent or an SSH-launched client process."""
    from .mcp_server import main as serve

    serve()


def main():
    # Source installer launches an isolated executable; its provider CLIs share this directory.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    try:
        app()
    except subprocess.CalledProcessError as exc:
        print(
            f"epochmatic: external command failed (exit {exc.returncode}). "
            "Completed setup is saved; rerun epochmatic init to continue.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"epochmatic: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
