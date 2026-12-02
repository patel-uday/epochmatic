"""Dependency-free progress/checkpoint protocol; PyTorch imports only when explicitly used."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .util import atomic_json, read_json, sha256


class Session:
    def __init__(self):
        self.started = time.monotonic()
        self.checkpoint_dir = Path(os.environ.get("EM_CHECKPOINT_DIR", "checkpoints"))
        self.output_dir = Path(os.environ.get("EM_OUTPUT_DIR", "outputs"))
        self.progress_file = os.environ.get("EM_PROGRESS_FILE")
        self.stop_file = os.environ.get("EM_STOP_FILE")
        self.segment = os.environ.get("EM_SEGMENT_ID", "standalone")
        self.expected_step = int(os.environ.get("EM_EXPECTED_STEP", "0"))
        self.resumed = self.expected_step == 0
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def should_stop(self) -> bool:
        return bool(self.stop_file and Path(self.stop_file).exists())

    def report(self, step: int, total: int, **metrics):
        if not self.resumed:
            raise RuntimeError(
                "A checkpoint was supplied but restore was not acknowledged; refusing progress"
            )
        if type(step) is not int or type(total) is not int or not 0 <= step <= total or total < 1:
            raise ValueError("Expected 0 <= optimizer step <= total and total > 0")
        event = {
            "step": step,
            "total": total,
            "elapsed": time.monotonic() - self.started,
            "segment": self.segment,
            "metrics": metrics,
            "at": time.time(),
        }
        if self.progress_file:
            with Path(self.progress_file).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        print("EPOCHMATIC_EVENT " + json.dumps(event, allow_nan=False), flush=True)

    def commit(self, payload: dict, step: int, *, code_id: str | None = None):
        """Commit JSON state for lightweight jobs; write files before publishing the manifest."""
        version = self.checkpoint_dir / f"{step:012d}-{uuid.uuid4().hex[:8]}"
        version.mkdir()
        atomic_json(version / "state.json", payload)
        atomic_json(
            version / "manifest.json",
            {
                "schema": 1,
                "step": step,
                "files": {"state.json": sha256(version / "state.json")},
                "code_id": code_id or os.environ.get("EM_CODE_ID"),
            },
        )
        atomic_json(self.checkpoint_dir / "latest.json", {"version": version.name})
        self.prune()

    def prune(self, keep=3):
        """Retain bounded committed versions; never traverse outside the checkpoint root."""
        import shutil

        versions = sorted(
            (
                p
                for p in self.checkpoint_dir.iterdir()
                if p.is_dir() and not p.is_symlink() and (p / "manifest.json").is_file()
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        latest = read_json(self.checkpoint_dir / "latest.json", {}).get("version")
        for version in versions[max(1, keep) :]:
            if version.name != latest and version.resolve().parent == self.checkpoint_dir.resolve():
                shutil.rmtree(version)

    def latest(self) -> Path | None:
        pointer = read_json(self.checkpoint_dir / "latest.json")
        if not pointer:
            return None
        version = (self.checkpoint_dir / pointer["version"]).resolve()
        if version.parent != self.checkpoint_dir.resolve():
            raise ValueError("Invalid checkpoint pointer")
        manifest = read_json(version / "manifest.json")
        if not manifest or manifest.get("schema") != 1:
            raise ValueError("Missing/unsupported checkpoint manifest")
        expected = os.environ.get("EM_CODE_ID")
        if expected and manifest.get("code_id") != expected:
            raise ValueError("Checkpoint belongs to different code")
        for name, digest in manifest["files"].items():
            file = (version / name).resolve()
            if not file.is_relative_to(version) or sha256(file) != digest:
                raise ValueError("Checkpoint integrity check failed")
        return version

    def restore(self) -> tuple[int, dict]:
        version = self.latest()
        if version is None:
            return 0, {}
        manifest = read_json(version / "manifest.json")
        self.acknowledge_resume(manifest["step"])
        return manifest["step"], read_json(version / "state.json")

    def acknowledge_resume(self, step):
        if step != self.expected_step and self.expected_step:
            raise ValueError("Restored step differs from the controller's committed checkpoint")
        self.resumed = True
        resume_file = os.environ.get("EM_RESUME_FILE")
        if resume_file:
            atomic_json(Path(resume_file), {"step": step, "segment": self.segment})

    def save_torch(self, step, model, optimizer, scheduler=None, scaler=None, extra=None):
        import random
        import torch

        version = self.checkpoint_dir / f"{step:012d}-{uuid.uuid4().hex[:8]}"
        version.mkdir()
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict() if scaler else None,
            "random": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "extra": extra,
        }
        if torch.cuda.is_available():
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        try:
            import numpy as np

            state["numpy_rng"] = np.random.get_state()
        except ImportError:
            pass
        torch.save(state, version / "state.pt")
        atomic_json(
            version / "manifest.json",
            {
                "schema": 1,
                "step": step,
                "code_id": os.environ.get("EM_CODE_ID"),
                "files": {"state.pt": sha256(version / "state.pt")},
            },
        )
        atomic_json(self.checkpoint_dir / "latest.json", {"version": version.name})
        self.prune()

    def restore_torch(self, model, optimizer, scheduler=None, scaler=None):
        import random
        import torch

        version = self.latest()
        if version is None:
            return 0, None
        # Only load the user's own, integrity-checked checkpoint; torch pickle is executable data.
        state = torch.load(version / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["torch_rng"])
        if "cuda_rng" in state and torch.cuda.is_available():
            if len(state["cuda_rng"]) != torch.cuda.device_count():
                raise ValueError("GPU count changed; configure a compatible resume")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if "numpy_rng" in state:
            import numpy as np

            np.random.set_state(state["numpy_rng"])
        step = read_json(version / "manifest.json")["step"]
        self.acknowledge_resume(step)
        return step, state.get("extra")
