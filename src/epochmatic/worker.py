"""Bounded worker shared by local and cloud segments. No provider credentials required."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from .intake import entry_command
from .util import atomic_json, read_json


def kill_tree(process):
    try:
        import psutil

        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        parent.terminate()
        _, alive = psutil.wait_procs([parent, *children], timeout=10)
        for proc in alive:
            proc.kill()
    except (ImportError, ProcessLookupError):
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            process.terminate()


def run(spec_path: Path):
    spec = read_json(spec_path)
    root = spec_path.parent.resolve()
    stop = root / "stop"
    env = dict(
        os.environ,
        EM_CHECKPOINT_DIR=str(root / "checkpoints"),
        EM_OUTPUT_DIR=str(root / "outputs"),
        EM_PROGRESS_FILE=str(root / "progress.jsonl"),
        EM_STOP_FILE=str(stop),
        EM_RESUME_FILE=str(root / "resume.json"),
        EM_EXPECTED_STEP=str(spec.get("expected_step", 0)),
        EM_SEGMENT_ID=spec["segment"],
        EM_CODE_ID=spec["code_id"],
        PYTHONUNBUFFERED="1",
    )
    runtime = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = runtime + os.pathsep + env.get("PYTHONPATH", "")
    if spec.get("require_gpu"):
        # V1 training is single-GPU even on Kaggle's dual-T4 machine. Keep RNG/device
        # topology portable to one-GPU providers and respect the user's first selected device.
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    started = time.monotonic()
    (root / "outputs").mkdir(exist_ok=True)
    process = None
    reason = "failed"
    try:
        if spec.get("require_gpu"):
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Requested GPU is unavailable; refusing CPU fallback")
        args = entry_command(spec["entry"], spec.get("args", []))
        with (root / "train.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                args,
                cwd=root / "code",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=os.name != "nt",
            )
            atomic_json(
                root / "worker.json", {"pid": os.getpid(), "child": process.pid, "started": time.time()}
            )

            def drain():
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)

            thread = threading.Thread(target=drain, daemon=True)
            thread.start()
            deadline = started + spec["seconds"]
            stop_at = None
            while process.poll() is None:
                if stop.exists() or time.monotonic() >= deadline:
                    stop.touch(exist_ok=True)
                    stop_at = stop_at or time.monotonic()
                    if time.monotonic() - stop_at >= spec.get("grace_seconds", 30):
                        kill_tree(process)
                        break
                time.sleep(0.2)
            process.wait(timeout=20)
            thread.join(timeout=10)
        acknowledged = read_json(root / "resume.json", {})
        resume_valid = not spec.get("expected_step") or acknowledged.get("step") == spec["expected_step"]
        reason = (
            "failed"
            if process.returncode != 0 and not stop.exists() or not resume_valid
            else "interrupted"
            if stop.exists()
            else "complete"
        )
        atomic_json(
            root / "result.json",
            {
                "state": reason,
                "exit_code": process.returncode,
                "elapsed": time.monotonic() - started,
                "segment": spec["segment"],
            },
        )
    except BaseException as exc:
        if process and process.poll() is None:
            kill_tree(process)
        atomic_json(
            root / "result.json",
            {
                "state": "failed",
                "error_type": type(exc).__name__,
                "elapsed": time.monotonic() - started,
                "segment": spec["segment"],
            },
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    run(parser.parse_args().spec)
